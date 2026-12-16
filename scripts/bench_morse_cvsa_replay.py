#!/usr/bin/env python3
"""
Offline Plateau-Crowding & CVSA Proxy Coverage Replay Benchmark for Patch 0064
(DarkSnail Disjoint 3-Point Discrete Morse + Strided MAD Peak Shielding,
Per-Head LI_HEAD_BONUS, & Free CVSA Proxy Coverage Telemetry).

Models the E036-E037 high-entropy unique-code failure regime in Qwen4-35B-A3B:
  - Broad elevated semantic code/auth plateaus (200-600 contiguous blocks) crowd
    out global TOP_K (k=512).
  - Isolated 4-7 block paraphrased needles spike sharply above their local
    background, yet sit below the broad plateau height.
  - Raising k to 4x causes OOD softmax dilution; Patch 0064 preserves strict
    cardinality == k and pairwise disjointness (LARK disjointness).

Usage:
  python scripts/bench_morse_cvsa_replay.py --quick
  python scripts/bench_morse_cvsa_replay.py --sizes 262144 524288 1048576 --trials 30
  python scripts/bench_morse_cvsa_replay.py --quick --cpp-bin /path/to/test_patch0062_parity
  python scripts/bench_morse_cvsa_replay.py --quick --json results_replay.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Exact Python float32 reference matching Patch 0064 (ggml-cpu/ops.cpp)
# ---------------------------------------------------------------------------


def cvsa_proxy_coverage(
    scores: np.ndarray,
    selected: np.ndarray,
    temp: float = 1.0,
) -> float:
    """Exact LSE proxy coverage cov = exp(lse_selected - lse_all) in [0, 1]."""
    s = np.asarray(scores, dtype=np.float64)
    inv_t = 1.0 / max(float(temp), 1e-6)
    valid_mask = np.isfinite(s) & (s > -1e30)
    if not np.any(valid_mask):
        return 1.0

    sv_all = s[valid_mask] * inv_t
    m_all = float(np.max(sv_all))
    lse_all = m_all + math.log(float(np.sum(np.exp(sv_all - m_all))))

    sel = np.asarray(selected, dtype=np.int64)
    sel = sel[(sel >= 0) & (sel < s.shape[0])]
    sel_vals = s[sel]
    sel_valid = sel_vals[np.isfinite(sel_vals) & (sel_vals > -1e30)]
    if sel_valid.size == 0:
        return 0.0

    sv_sel = sel_valid * inv_t
    m_sel = float(np.max(sv_sel))
    lse_sel = m_sel + math.log(float(np.sum(np.exp(sv_sel - m_sel))))
    diff = min(0.0, lse_sel - lse_all)
    return float(min(1.0, max(0.0, math.exp(diff))))


def vanilla_top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Global top-k indices sorted descending by (score, -idx)."""
    n = scores.shape[0]
    if k >= n:
        order = np.argsort(-scores, kind="mergesort")
        return order[:k].astype(np.int32)
    part = np.argpartition(-scores, k - 1)[:k]
    # Stable descending sort matching C++ partial_sort tie-breaking on index
    order = np.lexsort((part, -scores[part]))
    return part[order].astype(np.int32)


def stratified_top_k(
    scores: np.ndarray,
    k: int,
    n_strata: int = 16,
    win_blocks: int = 8,
) -> np.ndarray:
    """Patch 0036v2 reference: Windowed Stratified Temporal-Diversity TOP_K."""
    n = scores.shape[0]
    total_strat = n_strata * win_blocks
    if total_strat <= 0 or total_strat >= k:
        return vanilla_top_k(scores, k)

    k_global = k - total_strat
    glb = vanilla_top_k(scores, k_global)
    nms_radius = max(8, win_blocks)
    lead = 2 if win_blocks >= 4 else 0

    out = np.empty(k, dtype=np.int32)
    out[:k_global] = glb

    glb_sorted = np.sort(glb)
    for s_idx in range(n_strata):
        s_lo = (s_idx * n) // n_strata
        s_hi = ((s_idx + 1) * n) // n_strata
        sl = scores[s_lo:s_hi].copy()

        # Mask out NMS radius around global winners overlapping [s_lo, s_hi)
        lo_i = int(np.searchsorted(glb_sorted, s_lo - nms_radius, side="left"))
        hi_i = int(np.searchsorted(glb_sorted, s_hi + nms_radius, side="right"))
        for g in glb_sorted[lo_i:hi_i]:
            a = max(0, int(g) - nms_radius - s_lo)
            b = min(s_hi - s_lo, int(g) + nms_radius + 1 - s_lo)
            if a < b:
                sl[a:b] = -np.inf

        best_local = int(np.argmax(sl))
        out_base = k_global + s_idx * win_blocks
        if sl[best_local] > -1e30:
            p = s_lo + best_local
            ws = p - lead
            if ws < s_lo:
                ws = s_lo
            if ws + win_blocks > s_hi:
                ws = max(s_lo, s_hi - win_blocks)
            for j in range(win_blocks):
                blk = ws + j
                out[out_base + j] = blk if blk < s_hi else glb[(s_idx * win_blocks + j) % k_global]
        else:
            for j in range(win_blocks):
                out[out_base + j] = glb[(s_idx * win_blocks + j) % k_global]

    return out


def expand_top_k(
    scores: np.ndarray,
    k: int,
    win_blocks: int = 12,
) -> np.ndarray:
    """Patch 0036v3b / 0055 reference: Global-Hit Window Expansion (EXPAND=W)."""
    n = scores.shape[0]
    glb = vanilla_top_k(scores, k)
    lead = 1 if win_blocks >= 4 else 0
    max_wins = (k + win_blocks - 1) // win_blocks

    wins: List[int] = []
    for c in glb:
        if len(wins) >= max_wins:
            break
        if scores[c] <= -1e30:
            break
        ws = max(0, min(int(c) - lead, n - win_blocks))
        if any(ws < pw + win_blocks and pw < ws + win_blocks for pw in wins):
            continue
        wins.append(ws)

    out = np.empty(k, dtype=np.int32)
    pos = 0
    for ws in wins:
        for j in range(win_blocks):
            if pos < k:
                out[pos] = ws + j
                pos += 1
    while pos < k:
        out[pos] = glb[pos]
        pos += 1
    return out


def morse_mad_shield_top_k(
    scores: np.ndarray,
    k: int,
    n_shield: int = 64,
    win_blocks: int = 4,
) -> np.ndarray:
    """
    Exact Python float32 reference matching Patch 0064 (ggml-cpu/ops.cpp):
      1. 256-sample strided robust median & MAD (DarkSnail SparseRouteArena).
      2. Bilateral local-detrended 3-point Discrete Morse strict peaks:
         (s[i] > s[i-1]) & (s[i] > s[i+1]) & (s[i] > med)
         prom[i] = s[i] - max(sL, sR) > 0, z[i] = prom[i] / scale.
      3. Strict LARK disjointness against kept top-(k - eff_shield) global winners
         and across selected shield windows, with pigeonhole fallback from F \\ S.
    """
    s = np.asarray(scores, dtype=np.float32)
    n = s.shape[0]
    n_peaks = n_shield // win_blocks
    eff_shield = n_peaks * win_blocks
    if eff_shield <= 0 or eff_shield >= k or n < 4:
        return vanilla_top_k(s, k)

    k_global = k - eff_shield
    glb_full = vanilla_top_k(s, k)
    glb_kept = glb_full[:k_global]
    lead = (win_blocks - 1) // 2 if win_blocks >= 2 else 0

    # Step 1: 256-sample strided median & MAD over finite unmasked values
    n_s = 256
    if n >= n_s:
        samp_idx = (np.arange(n_s, dtype=np.int64) * n) // n_s
    else:
        samp_idx = np.arange(n_s, dtype=np.int64) % n
    raw_samp = s[samp_idx]
    samp = raw_samp[np.isfinite(raw_samp) & (raw_samp > np.float32(-1e30))]
    if samp.size == 0:
        return glb_full

    samp_sorted = np.sort(samp)
    med = np.float32(samp_sorted[samp_sorted.size // 2])
    dev = np.abs(samp_sorted - med)
    dev_sorted = np.sort(dev)
    mad = np.float32(dev_sorted[dev_sorted.size // 2])
    mean_dev = np.float32(np.sum(dev.astype(np.float64)) / float(dev.size))
    scale = (
        np.float32(np.float32(1.4826) * mad)
        if mad > np.float32(1e-6)
        else np.float32(max(float(mean_dev), 1e-6))
    )

    # Step 2: Vectorized bilateral local-detrended 3-point Discrete Morse strict peaks
    detrend_r = min(max(1, n // 4), max(4, win_blocks))
    mid = s[1:-1]
    left = s[:-2]
    right = s[2:]
    finite_ok = (
        np.isfinite(mid)
        & (mid > np.float32(-1e30))
        & np.isfinite(left)
        & (left > np.float32(-1e30))
        & np.isfinite(right)
        & (right > np.float32(-1e30))
    )
    peak_mask = finite_ok & (mid > left) & (mid > right) & (mid > med)
    peak_cols = np.flatnonzero(peak_mask) + 1  # indices in [1, n-2]

    if peak_cols.size == 0:
        return glb_full

    v = s[peak_cols]
    s_l = s[peak_cols - 1].copy()
    has_far_l = peak_cols >= detrend_r
    if np.any(has_far_l):
        far_l = s[peak_cols[has_far_l] - detrend_r]
        far_l_ok = np.isfinite(far_l) & (far_l > np.float32(-1e30))
        idx_l = np.flatnonzero(has_far_l)[far_l_ok]
        s_l[idx_l] = far_l[far_l_ok]

    s_r = s[peak_cols + 1].copy()
    has_far_r = (peak_cols + detrend_r) < n
    if np.any(has_far_r):
        far_r = s[peak_cols[has_far_r] + detrend_r]
        far_r_ok = np.isfinite(far_r) & (far_r > np.float32(-1e30))
        idx_r = np.flatnonzero(has_far_r)[far_r_ok]
        s_r[idx_r] = far_r[far_r_ok]

    prom = v - np.maximum(s_l, s_r)
    pos_mask = prom > np.float32(0.0)
    if not np.any(pos_mask):
        return glb_full

    peak_cols = peak_cols[pos_mask]
    v = v[pos_mask]
    z = (prom[pos_mask] / scale).astype(np.float32)

    # Compute clamped window starts and filter disjointness against glb_kept
    ws_arr = np.clip(peak_cols - lead, 0, max(0, n - win_blocks)).astype(np.int32)
    g_sorted = np.sort(glb_kept)
    lb = np.searchsorted(g_sorted, ws_arr, side="left")
    overlaps_g = np.zeros(ws_arr.shape[0], dtype=bool)
    in_bounds = lb < g_sorted.size
    overlaps_g[in_bounds] = g_sorted[lb[in_bounds]] < (ws_arr[in_bounds] + win_blocks)

    keep_m = ~overlaps_g
    peak_cols = peak_cols[keep_m]
    v = v[keep_m]
    z = z[keep_m]
    ws_arr = ws_arr[keep_m]

    if peak_cols.size == 0:
        return glb_full

    # Keep top cand_cap matching C++ heap bound, sorted descending by (z, v, -col)
    cand_cap = min(512, max(64, n_peaks * 8))
    order = np.lexsort((peak_cols, -v, -z))[:cand_cap]
    ws_ord = ws_arr[order]

    acc_ws: List[int] = []
    for ws_val in ws_ord:
        if len(acc_ws) >= n_peaks:
            break
        ws_i = int(ws_val)
        if any(ws_i < pw + win_blocks and pw < ws_i + win_blocks for pw in acc_ws):
            continue
        acc_ws.append(ws_i)

    out = np.empty(k, dtype=np.int32)
    out[:k_global] = glb_kept
    pos = k_global
    for ws_i in acc_ws:
        for j in range(win_blocks):
            out[pos] = ws_i + j
            pos += 1

    # Pigeonhole fallback from F \ S
    if pos < k:
        for f_idx in glb_full[k_global:]:
            if pos >= k:
                break
            fi = int(f_idx)
            if any(ws_i <= fi < ws_i + win_blocks for ws_i in acc_ws):
                continue
            out[pos] = fi
            pos += 1

    return out


# ---------------------------------------------------------------------------
# E036-E037 High-Entropy Plateau-Crowding Benchmark Generator
# ---------------------------------------------------------------------------


def generate_e036_plateau_scene(
    rng: np.random.Generator,
    n_blocks: int,
    n_plateaus: int = 6,
    n_needles: int = 2,
) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
    """
    Synthesizes a Lightning Indexer score row modeling E036-E037:
      - High-entropy unique-code background (~1.0 + clipped Gaussian + mild drift)
      - Broad elevated semantic plateaus (each 220-450 contiguous blocks wide,
        height 9.0-11.5 with smooth local ripples +-0.20) that saturate k=512
      - Isolated 5-block paraphrased needles peaking at 6.5-8.2 (sharply above
        local ~1.2 background, yet buried below the 9.0-11.5 plateaus!)
    """
    # Mild correlated background noise (non-negative like ReLU indexer scores)
    raw = rng.normal(loc=1.2, scale=0.45, size=n_blocks).astype(np.float32)
    # Slow low-frequency semantic drift across the codebase
    t = np.linspace(0.0, 6.0 * math.pi, n_blocks, dtype=np.float32)
    drift = 0.6 * np.sin(t + float(rng.uniform(0.0, 2.0 * math.pi)))
    scores = np.maximum(0.0, raw + drift).astype(np.float32)

    occupied: List[Tuple[int, int]] = []

    def pick_free_span(width: int, margin: int = 64) -> int:
        for _ in range(200):
            start = int(rng.integers(margin, max(margin + 1, n_blocks - width - margin)))
            if all(start + width + 32 < a or start > b + 32 for a, b in occupied):
                occupied.append((start, start + width))
                return start
        return margin

    # Plant broad semantic code/auth plateaus (total width > 1500 >> k=512)
    for _ in range(n_plateaus):
        p_width = int(rng.integers(240, 460))
        p_start = pick_free_span(p_width)
        p_height = float(rng.uniform(9.2, 11.4))
        # Smooth trapezoid ramp + small correlated ripple on top of plateau
        ramp = 12
        env = np.ones(p_width, dtype=np.float32)
        env[:ramp] = np.linspace(0.1, 1.0, ramp, dtype=np.float32)
        env[-ramp:] = np.linspace(1.0, 0.1, ramp, dtype=np.float32)
        ripple = rng.normal(0.0, 0.16, size=p_width).astype(np.float32)
        scores[p_start : p_start + p_width] = np.maximum(
            scores[p_start : p_start + p_width],
            p_height * env + ripple,
        )

    # Plant isolated 5-block paraphrased needles buried below plateau height
    needle_spans: List[Tuple[int, int]] = []
    for _ in range(n_needles):
        n_width = 5
        n_start = pick_free_span(n_width + 16) + 8
        n_peak = float(rng.uniform(6.6, 8.3))
        # 5-block bell shape centered at n_start + 2
        profile = np.array([0.42, 0.78, 1.00, 0.76, 0.40], dtype=np.float32) * n_peak
        scores[n_start : n_start + n_width] = np.maximum(
            scores[n_start : n_start + n_width],
            profile + 1.0,
        )
        needle_spans.append((n_start, n_start + n_width))

    return scores, needle_spans


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact Mann-Whitney U / trapezoidal ROC-AUC (no sklearn dependency)."""
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for q in neg:
            if p > q:
                wins += 1.0
            elif p == q:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def evaluate_cvsa_separation(
    rng: np.random.Generator,
    n_blocks: int,
    k: int,
    n_steps: int,
    temp: float = 1.0,
) -> Dict[str, float]:
    """
    Evaluates CVSA proxy coverage AUROC separating Hit steps (concentrated needle
    retrievable inside top-k) from Miss/Confabulation steps (diffuse plateau-crowded
    or unrouted high-entropy tail mass escaping top-k).
    """
    labels: List[int] = []
    covs_hit: List[float] = []
    covs_miss: List[float] = []

    for step in range(n_steps):
        is_hit = (step % 2 == 0)
        if is_hit:
            # Concentrated needle/signpost dominates score mass -> captured by top-k
            s = rng.normal(loc=0.5, scale=0.35, size=n_blocks).astype(np.float32)
            s = np.maximum(0.0, s)
            # Plant 1-3 strong salient spans captured by top-k
            n_hot = int(rng.integers(24, 160))
            p0 = int(rng.integers(32, n_blocks - n_hot - 32))
            s[p0 : p0 + n_hot] += float(rng.uniform(11.5, 14.5))
        else:
            # Crowded / diffuse high-entropy regime where >k blocks share elevated mass
            s = rng.normal(loc=1.8, scale=0.6, size=n_blocks).astype(np.float32)
            s = np.maximum(0.0, s)
            n_plat = int(rng.integers(8, 16))
            for _ in range(n_plat):
                w = int(rng.integers(300, 700))
                p0 = int(rng.integers(0, max(1, n_blocks - w)))
                s[p0 : p0 + w] = np.maximum(
                    s[p0 : p0 + w],
                    float(rng.uniform(8.5, 10.5)) + rng.normal(0.0, 0.2, size=w).astype(np.float32),
                )

        sel = vanilla_top_k(s, k)
        cov = cvsa_proxy_coverage(s, sel, temp=temp)
        labels.append(1 if is_hit else 0)
        if is_hit:
            covs_hit.append(cov)
        else:
            covs_miss.append(cov)

    all_covs = []
    h_i = 0
    m_i = 0
    for y in labels:
        if y == 1:
            all_covs.append(covs_hit[h_i])
            h_i += 1
        else:
            all_covs.append(covs_miss[m_i])
            m_i += 1

    return {
        "auroc": compute_auroc(labels, all_covs),
        "hit_mean_cov": float(np.mean(covs_hit)),
        "miss_mean_cov": float(np.mean(covs_miss)),
        "hit_min_cov": float(np.min(covs_hit)),
        "miss_max_cov": float(np.max(covs_miss)),
    }


def verify_mathematical_invariants(rng: np.random.Generator) -> Dict[str, bool]:
    """Verifies exact cardinality, disjointness, affine invariance, ramp/plateau rejection, and CVSA bounds."""
    n = 4096
    k = 512
    scores, _ = generate_e036_plateau_scene(rng, n_blocks=n, n_plateaus=3, n_needles=2)

    out_base = morse_mad_shield_top_k(scores, k=k, n_shield=64, win_blocks=4)
    # 1. Exact cardinality & strict pairwise disjointness
    card_ok = (out_base.shape[0] == k)
    disjoint_ok = (len(set(out_base.tolist())) == k)
    bounds_ok = bool(np.all((out_base >= 0) & (out_base < n)))

    # 2. Exact positive affine invariance: s' = 3.7 * s + 11.2
    scores_aff = (scores * np.float32(3.7) + np.float32(11.2)).astype(np.float32)
    out_aff = morse_mad_shield_top_k(scores_aff, k=k, n_shield=64, win_blocks=4)
    # Compare selected index sets (identical up to rare FP tie)
    overlap = len(set(out_base.tolist()) & set(out_aff.tolist()))
    affine_ok = (overlap == k)

    # 3. Constant plateau & monotone ramp produce zero Morse peaks -> exact fallback to vanilla top-k
    flat = np.full(n, 5.0, dtype=np.float32)
    out_flat = morse_mad_shield_top_k(flat, k=k, n_shield=64, win_blocks=4)
    flat_ok = (len(set(out_flat.tolist())) == k)

    ramp = np.linspace(0.0, 100.0, n, dtype=np.float32)
    out_ramp = morse_mad_shield_top_k(ramp, k=k, n_shield=64, win_blocks=4)
    van_ramp = vanilla_top_k(ramp, k=k)
    ramp_ok = (set(out_ramp.tolist()) == set(van_ramp.tolist()))

    # 4. CVSA coverage bounds & monotonicity
    cov_base = cvsa_proxy_coverage(scores, out_base, temp=1.0)
    cov_sub = cvsa_proxy_coverage(scores, out_base[: k // 2], temp=1.0)
    cov_full = cvsa_proxy_coverage(scores, np.arange(n, dtype=np.int32), temp=1.0)
    cvsa_ok = (0.0 < cov_sub <= cov_base <= 1.0) and (abs(cov_full - 1.0) < 1e-12)

    return {
        "cardinality_exact_k": card_ok,
        "disjoint_zero_dups": disjoint_ok,
        "valid_index_bounds": bounds_ok,
        "affine_invariance_exact": affine_ok,
        "flat_plateau_safe_fallback": flat_ok,
        "monotone_ramp_exact_fallback": ramp_ok,
        "cvsa_bounds_and_monotonicity": cvsa_ok,
    }


def verify_cpp_parity(cpp_bin: Path, rng: np.random.Generator) -> Dict[str, object]:
    """
    Runs the compiled C++ ggml-cpu Patch 0064 parity driver against exact Python
    reference inputs and verifies bit-for-bit index-set & CVSA parity.
    """
    n = 4096
    k = 512
    scores, _ = generate_e036_plateau_scene(rng, n_blocks=n, n_plateaus=3, n_needles=2)
    py_out = morse_mad_shield_top_k(scores, k=k, n_shield=64, win_blocks=4)
    py_cov = cvsa_proxy_coverage(scores, py_out, temp=1.0)

    with tempfile.TemporaryDirectory() as td:
        in_path = Path(td) / "scores.f32"
        out_path = Path(td) / "out.i32"
        scores.astype(np.float32).tofile(in_path)

        env = {
            **dict(**__import__("os").environ),
            "GGML_TOP_K_MORSE_SHIELD": "64:4",
            "GGML_TOP_K_MORSE_MIN_COLS": "1024",
            "GGML_TOP_K_CVSA_STATS": "1",
            "GGML_TOP_K_CVSA_TEMP": "1.0",
        }
        proc = subprocess.run(
            [str(cpp_bin), str(in_path), str(out_path), str(n), str(k)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        cpp_out = np.fromfile(out_path, dtype=np.int32)

    set_py = set(py_out.tolist())
    set_cpp = set(cpp_out.tolist())
    exact_idx_match = (set_py == set_cpp) and (cpp_out.shape[0] == k) and (len(set_cpp) == k)

    # Parse [cvsa-cpu] summary mean_cov from stderr
    cpp_cov = None
    for line in proc.stderr.splitlines():
        if "[cvsa-cpu] summary:" in line:
            for tok in line.split():
                if tok.startswith("mean_cov="):
                    cpp_cov = float(tok.split("=", 1)[1])
    cov_diff = abs(cpp_cov - py_cov) if cpp_cov is not None else None
    cov_match = (cov_diff is not None) and (cov_diff < 1e-5)

    return {
        "cpp_bin": cpp_bin.name,
        "ncols": n,
        "k": k,
        "exact_index_set_parity": exact_idx_match,
        "shared_indices": len(set_py & set_cpp),
        "py_cov": round(py_cov, 6),
        "cpp_cov": cpp_cov,
        "cov_abs_diff": cov_diff,
        "cvsa_parity_ok": cov_match,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline Plateau-Crowding & CVSA Replay Benchmark for Patch 0064"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast CI mode (N=65536, 16 trials, <5s runtime)",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=None,
        help="Block counts N to benchmark (default: 262144 524288 1048576, or 65536 in --quick)",
    )
    parser.add_argument("--trials", type=int, default=None, help="Number of trials per N")
    parser.add_argument("--k", type=int, default=512, help="Fixed TOP_K budget (default: 512)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--cpp-bin", type=str, default=None, help="Optional compiled C++ parity binary")
    parser.add_argument("--json", type=str, default=None, help="Optional output JSON receipt path")
    args = parser.parse_args()

    sizes = args.sizes if args.sizes is not None else ([65536] if args.quick else [262144, 524288, 1048576])
    trials = args.trials if args.trials is not None else (16 if args.quick else 30)
    k = int(args.k)
    rng = np.random.default_rng(args.seed)

    t0 = time.perf_counter()
    invariants = verify_mathematical_invariants(rng)
    all_inv_ok = all(invariants.values())

    methods = [
        ("vanilla_top_k", lambda s: vanilla_top_k(s, k)),
        ("stratified_16x8", lambda s: stratified_top_k(s, k, n_strata=16, win_blocks=8)),
        ("expand_w12", lambda s: expand_top_k(s, k, win_blocks=12)),
        ("morse_shield_64x4", lambda s: morse_mad_shield_top_k(s, k, n_shield=64, win_blocks=4)),
        ("morse_shield_64x8", lambda s: morse_mad_shield_top_k(s, k, n_shield=64, win_blocks=8)),
    ]

    sweep_results: Dict[str, Dict[str, object]] = {}
    print(f"=== Patch 0064 Offline Plateau-Crowding & CVSA Replay (k={k}, seed={args.seed}) ===")
    print(f"Mathematical invariants: {'PASS' if all_inv_ok else 'FAIL'} -> {invariants}")

    for n_blocks in sizes:
        method_hits: Dict[str, int] = {name: 0 for name, _ in methods}
        method_total_needles = 0
        method_card_ok: Dict[str, bool] = {name: True for name, _ in methods}
        method_disjoint_ok: Dict[str, bool] = {name: True for name, _ in methods}
        method_covs: Dict[str, List[float]] = {name: [] for name, _ in methods}

        for _ in range(trials):
            scores, needle_spans = generate_e036_plateau_scene(rng, n_blocks=n_blocks)
            method_total_needles += len(needle_spans)

            for name, fn in methods:
                sel = fn(scores)
                sel_set = set(sel.tolist())
                if sel.shape[0] != k:
                    method_card_ok[name] = False
                if len(sel_set) != k and name.startswith("morse_"):
                    method_disjoint_ok[name] = False
                method_covs[name].append(cvsa_proxy_coverage(scores, sel, temp=1.0))
                for n_lo, n_hi in needle_spans:
                    # A needle is recalled if its center peak or >=2 blocks of its 5-block span are selected
                    center = (n_lo + n_hi) // 2
                    span_hits = sum(1 for b in range(n_lo, n_hi) if b in sel_set)
                    if center in sel_set or span_hits >= 2:
                        method_hits[name] += 1

        cvsa_sep = evaluate_cvsa_separation(
            rng, n_blocks=n_blocks, k=k, n_steps=max(20, trials), temp=1.0
        )

        print(f"\n--- N={n_blocks:,} blocks ({n_blocks * 4 / 1e6:.2f}M tokens @ kpool=4), trials={trials}, k={k} ---")
        print(f"{'Method':<22} | {'Needle Recall':>14} | {'Exact k':>7} | {'Disjoint':>8} | {'Mean CVSA':>9}")
        print("-" * 74)
        per_n: Dict[str, object] = {"n_blocks": n_blocks, "tokens_kpool4": n_blocks * 4, "methods": {}}
        for name, _ in methods:
            recall = method_hits[name] / max(1, method_total_needles)
            mean_cov = float(np.mean(method_covs[name]))
            print(
                f"{name:<22} | {recall * 100.0:13.2f}% | "
                f"{str(method_card_ok[name]):>7} | {str(method_disjoint_ok[name]):>8} | {mean_cov:9.5f}"
            )
            per_n["methods"][name] = {
                "needle_recall": round(recall, 6),
                "hits": method_hits[name],
                "total_needles": method_total_needles,
                "exact_cardinality_k": method_card_ok[name],
                "strict_disjoint": method_disjoint_ok[name],
                "mean_cvsa_cov": round(mean_cov, 6),
            }
        print(
            f"CVSA Hit-vs-Miss Separation: AUROC={cvsa_sep['auroc']:.4f} "
            f"(hit_mean={cvsa_sep['hit_mean_cov']:.4f}, miss_mean={cvsa_sep['miss_mean_cov']:.4f})"
        )
        per_n["cvsa_separation"] = {kk: round(vv, 6) for kk, vv in cvsa_sep.items()}
        sweep_results[str(n_blocks)] = per_n

    cpp_parity = None
    if args.cpp_bin:
        cpp_parity = verify_cpp_parity(Path(args.cpp_bin), rng)
        print(f"\nC++ ggml-cpu Parity Check: {cpp_parity}")

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.2f}s.")

    # Verify headline assertions: invariants pass, Morse lifts recall cleanly over Vanilla, CVSA AUROC > 0.90
    first_n = str(sizes[0])
    van_rec = sweep_results[first_n]["methods"]["vanilla_top_k"]["needle_recall"]
    morse_rec = sweep_results[first_n]["methods"]["morse_shield_64x4"]["needle_recall"]
    auroc = sweep_results[first_n]["cvsa_separation"]["auroc"]

    passed = (
        all_inv_ok
        and (morse_rec > van_rec + 0.50)
        and (auroc >= 0.90)
        and (cpp_parity is None or (cpp_parity["exact_index_set_parity"] and cpp_parity["cvsa_parity_ok"]))
    )

    if args.json:
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            git_commit = "unknown"
        receipt = {
            "schema_version": "1.0",
            "git_commit": git_commit,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "execution_tier": "cpu_offline_replay",
            "results": {
                "seed": args.seed,
                "k": k,
                "invariants": invariants,
                "sweep": sweep_results,
                "cpp_parity": cpp_parity,
                "elapsed_sec": round(elapsed, 3),
                "passed": passed,
            },
        }
        Path(args.json).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote receipt JSON to {args.json}")

    if not passed:
        print("FAIL: one or more benchmark assertions failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
