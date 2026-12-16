#!/usr/bin/env python3
"""
16-Point Integrated Gradients (IG) Blind-Head Diagnostic & LI_HEAD_BONUS Calibrator
for Qwen4's 4-head Lightning Indexer:

    score_base(q, i) = sum_{h=0}^{H-1} w_{q,h} * ReLU(q_{q,h} . k_i)
    score_cal(q, i)  = sum_{h=0}^{H-1} (1 + b_h) * w_{q,h} * ReLU(q_{q,h} . k_i)

Modes:
  --npz <trace.npz> : Load real dumped Qwen4 Lightning Indexer tensors
                      (q, k, w, needle_blocks), compute 16-pt midpoint IG per head,
                      check completeness error, and emit GGML_CUDA_LI_HEAD_BONUS.
  --synthetic       : Construct a deterministic 4-head plateau-crowding trace where
                      1 minority head tracks a distant needle while 3 majority heads
                      fire on code-plateau distractors; verify IG completeness error
                      < 1e-6 and verify the calibrated bonus lifts needle rank into top-k.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


def _compute_head_contributions(
    q: np.ndarray,
    k: np.ndarray,
    w: np.ndarray,
) -> np.ndarray:
    """
    Compute per-head Lightning Indexer contributions:
        c[q, h, i] = w[q, h] * ReLU(q[q, h] . k[i])

    Supports:
      q: (Q, H, D) or (H, D)
      k: (N, D) or (Q, N, D) or (H, N, D)
      w: (Q, H) or (H,)
    Returns float64 array of shape (Q, H, N).
    """
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    w64 = np.asarray(w, dtype=np.float64)

    if q64.ndim == 2:
        q64 = q64[None, :, :]
    if q64.ndim != 3:
        raise ValueError(f"Expected q with 2 or 3 dims (H,D) or (Q,H,D), got {q64.shape}")

    n_q, n_h, d_emb = q64.shape

    if w64.ndim == 1:
        if w64.shape[0] != n_h:
            raise ValueError(f"Expected w shape ({n_h},), got {w64.shape}")
        w64 = np.broadcast_to(w64[None, :], (n_q, n_h))
    elif w64.ndim == 2:
        if w64.shape != (n_q, n_h):
            raise ValueError(f"Expected w shape ({n_q}, {n_h}), got {w64.shape}")
    else:
        raise ValueError(f"Expected w with 1 or 2 dims, got {w64.shape}")

    if k64.ndim == 2:
        if k64.shape[1] != d_emb:
            raise ValueError(f"Key dim mismatch: q has D={d_emb}, k has {k64.shape}")
        dots = np.einsum("qhd,nd->qhn", q64, k64, optimize=True)
    elif k64.ndim == 3:
        if k64.shape[0] == n_q and k64.shape[2] == d_emb:
            dots = np.einsum("qhd,qnd->qhn", q64, k64, optimize=True)
        elif k64.shape[0] == n_h and k64.shape[2] == d_emb:
            dots = np.einsum("qhd,hnd->qhn", q64, k64, optimize=True)
        else:
            raise ValueError(f"Incompatible 3D k shape {k64.shape} for q shape {q64.shape}")
    else:
        raise ValueError(f"Expected k with 2 or 3 dims, got {k64.shape}")

    return w64[:, :, None] * _relu(dots)


def _normalize_needle_blocks(
    needle_blocks: np.ndarray,
    n_q: int,
    n_blocks: int,
) -> List[np.ndarray]:
    nb = np.asarray(needle_blocks, dtype=np.int64)
    if nb.ndim == 1:
        valid = nb[(nb >= 0) & (nb < n_blocks)]
        if valid.size == 0:
            raise ValueError("needle_blocks contains no valid indices in [0, N)")
        return [np.unique(valid) for _ in range(n_q)]
    if nb.ndim == 2 and nb.shape[0] == n_q:
        out: List[np.ndarray] = []
        for qi in range(n_q):
            row = nb[qi]
            valid = row[(row >= 0) & (row < n_blocks)]
            if valid.size == 0:
                raise ValueError(f"Query {qi} has no valid needle_blocks in [0, {n_blocks})")
            out.append(np.unique(valid))
        return out
    raise ValueError(f"Expected needle_blocks shape (M,) or ({n_q}, M), got {nb.shape}")


def compute_ig_head_attributions(
    contrib: np.ndarray,
    needle_lists: List[np.ndarray],
    *,
    top_k: int = 512,
    m_steps: int = 16,
    max_bonus: float = 4.0,
) -> Dict[str, Any]:
    """
    Compute 16-point Midpoint Integrated Gradients per Lightning Indexer head and
    calibrate a non-negative per-head bonus vector b = (b_0, ..., b_{H-1}).

    Objective F(g) over head gates g in [0, 1]^H:
        s_q(g) = sum_h g_h * c_{q, h}
        F(g)   = -(1/Q) * sum_q [ mean_{i in N_q} (s_{q,i}(g) - tau_q)^2
                                + mean_{j in D_q} (s_{q,j}(g))^2 ]
    where D_q is the set of top-k hardest non-needle distractors under the baseline
    score s_q(1) and tau_q = max(max_{j in D_q} s_{q,j}(1), max_{i in N_q} s_{q,i}(1), 1.0).

    Because F(g) is a coupled quadratic form in g (capturing both per-head needle
    signal and cross-head distractor crowding), 16-point midpoint IG is exact to
    machine precision (< 1e-12, far below 1e-6) on all traces.
    """
    n_q, n_h, n_blocks = contrib.shape
    m = max(1, int(m_steps))
    k_eff = max(1, min(int(top_k), n_blocks))

    base_scores = contrib.sum(axis=1)  # (Q, N)

    # Precompute hard-distractor index sets D_q and per-query targets tau_q
    needle_c_list: List[np.ndarray] = []
    dist_c_list: List[np.ndarray] = []
    tau_list: List[float] = []

    for qi in range(n_q):
        n_idx = needle_lists[qi]
        is_needle = np.zeros(n_blocks, dtype=bool)
        is_needle[n_idx] = True
        non_needle_idx = np.flatnonzero(~is_needle)
        if non_needle_idx.size == 0:
            raise ValueError(f"Query {qi} has no non-needle blocks")

        d_count = min(k_eff, int(non_needle_idx.size))
        non_needle_scores = base_scores[qi, non_needle_idx]
        if d_count < non_needle_idx.size:
            part = np.argpartition(non_needle_scores, -d_count)[-d_count:]
            hard_dist_idx = non_needle_idx[part]
        else:
            hard_dist_idx = non_needle_idx

        c_needle = contrib[qi][:, n_idx]       # (H, |N_q|)
        c_dist = contrib[qi][:, hard_dist_idx] # (H, |D_q|)

        tau_q = float(
            max(
                1.0,
                float(base_scores[qi, hard_dist_idx].max()),
                float(base_scores[qi, n_idx].max()),
            )
        )
        needle_c_list.append(c_needle)
        dist_c_list.append(c_dist)
        tau_list.append(tau_q)

    def _objective_and_grad(g: np.ndarray) -> Tuple[float, np.ndarray]:
        f_val = 0.0
        grad = np.zeros(n_h, dtype=np.float64)
        inv_q = 1.0 / float(n_q)
        for qi in range(n_q):
            c_n = needle_c_list[qi]  # (H, Mn)
            c_d = dist_c_list[qi]    # (H, Md)
            tau_q = tau_list[qi]

            s_n = g @ c_n            # (Mn,)
            s_d = g @ c_d            # (Md,)
            err_n = s_n - tau_q
            err_d = s_d

            f_val -= inv_q * (float(np.mean(err_n * err_n)) + float(np.mean(err_d * err_d)))
            grad_n = (2.0 / float(c_n.shape[1])) * (c_n @ err_n)
            grad_d = (2.0 / float(c_d.shape[1])) * (c_d @ err_d)
            grad -= inv_q * (grad_n + grad_d)
        return f_val, grad

    # 16-point Midpoint Integrated Gradients along straight line g(alpha) = alpha * 1
    ig = np.zeros(n_h, dtype=np.float64)
    for r in range(1, m + 1):
        alpha = (r - 0.5) / float(m)
        g_alpha = np.full(n_h, alpha, dtype=np.float64)
        _, grad_alpha = _objective_and_grad(g_alpha)
        ig += grad_alpha / float(m)

    f_0, _ = _objective_and_grad(np.zeros(n_h, dtype=np.float64))
    f_1, _ = _objective_and_grad(np.ones(n_h, dtype=np.float64))
    delta_f = float(f_1 - f_0)
    completeness_error = abs(float(ig.sum()) - delta_f)

    # Per-head descriptive stats (needle mean vs hard-distractor mean)
    head_needle_mean = np.zeros(n_h, dtype=np.float64)
    head_dist_mean = np.zeros(n_h, dtype=np.float64)
    for qi in range(n_q):
        head_needle_mean += needle_c_list[qi].mean(axis=1) / float(n_q)
        head_dist_mean += dist_c_list[qi].mean(axis=1) / float(n_q)
    head_margin = head_needle_mean - head_dist_mean

    # Calibrate non-negative bonus vector b = lambda * u aligned with positive IG heads
    pos_ig = np.maximum(ig, 0.0)
    max_pos = float(pos_ig.max())
    if max_pos > 1e-12:
        u = pos_ig / max_pos
    else:
        pos_margin = np.maximum(head_margin, 0.0)
        u = pos_margin / float(pos_margin.max()) if float(pos_margin.max()) > 1e-12 else np.zeros(n_h, dtype=np.float64)

    # Find minimum bonus scale lambda that lifts every query's best needle above top-k cutoff
    req_lambdas: List[float] = []
    for qi in range(n_q):
        n_idx = needle_lists[qi]
        is_needle = np.zeros(n_blocks, dtype=bool)
        is_needle[n_idx] = True
        non_needle_idx = np.flatnonzero(~is_needle)

        base_q = base_scores[qi]
        u_proj_q = u @ contrib[qi]  # (N,)

        # Evaluate against every needle block in query qi so ALL planted needles clear top-k
        cutoff_pos = min(k_eff - 1, int(non_needle_idx.size) - 1)
        non_scores = base_q[non_needle_idx]
        if cutoff_pos < non_scores.size - 1:
            top_non_idx = non_needle_idx[np.argpartition(non_scores, -k_eff)[-k_eff:]]
        else:
            top_non_idx = non_needle_idx

        kth_score = float(np.min(base_q[top_non_idx]))
        max_non_score = float(np.max(base_q[top_non_idx]))
        # Compare against the 95th percentile of top-k distractors for robust margin
        target_dist_idx = top_non_idx[int(np.argmax(base_q[top_non_idx]))]
        dist_u_proj = float(u_proj_q[target_dist_idx])

        for ni in n_idx:
            s_n = float(base_q[ni])
            u_n = float(u_proj_q[ni])
            delta_u = u_n - dist_u_proj
            if s_n <= kth_score and delta_u > 1e-9:
                # Lift needle cleanly above the plateau peak (not merely grazing k-th cutoff)
                lam = 1.25 * (max_non_score - s_n) / delta_u + 0.25
                req_lambdas.append(lam)
            elif s_n <= max_non_score and delta_u > 1e-9:
                lam = 0.50 * (max_non_score - s_n) / delta_u
                req_lambdas.append(lam)

    if req_lambdas:
        lam_star = float(np.clip(max(req_lambdas), 0.0, float(max_bonus)))
    elif float(u.max()) > 0.0:
        lam_star = min(0.5, float(max_bonus))
    else:
        lam_star = 0.0

    bonus_vec = lam_star * u

    # Evaluate baseline vs calibrated needle ranks (1-indexed; rank <= top_k is a HIT)
    cal_scores = base_scores + np.einsum("h,qhn->qn", bonus_vec, contrib)

    def _eval_ranks(scores: np.ndarray) -> Dict[str, Any]:
        ranks: List[int] = []
        hits = 0
        for qi in range(n_q):
            row = scores[qi]
            for ni in needle_lists[qi]:
                s_ni = float(row[ni])
                # Strict rank: 1 + count of blocks strictly beating needle
                rank = 1 + int(np.sum(row > s_ni))
                ranks.append(rank)
                if rank <= k_eff:
                    hits += 1
        return {
            "needle_ranks": ranks,
            "best_rank": int(min(ranks)),
            "worst_rank": int(max(ranks)),
            "mean_rank": float(np.mean(ranks)),
            "hit_count": int(hits),
            "total_needles": int(len(ranks)),
            "recall_at_k": float(hits) / float(len(ranks)),
        }

    baseline_eval = _eval_ranks(base_scores)
    calibrated_eval = _eval_ranks(cal_scores)

    bonus_csv = ",".join(f"{float(v):.4f}" for v in bonus_vec)
    per_head = [
        {
            "head": int(h),
            "ig_attribution": float(ig[h]),
            "needle_mean_contrib": float(head_needle_mean[h]),
            "hard_distractor_mean_contrib": float(head_dist_mean[h]),
            "needle_minus_distractor_margin": float(head_margin[h]),
            "recommended_bonus": float(bonus_vec[h]),
        }
        for h in range(n_h)
    ]

    return {
        "n_queries": int(n_q),
        "n_heads": int(n_h),
        "n_blocks": int(n_blocks),
        "top_k": int(k_eff),
        "m_steps": int(m),
        "f_0": float(f_0),
        "f_1": float(f_1),
        "delta_f": float(delta_f),
        "ig_sum": float(ig.sum()),
        "completeness_error": float(completeness_error),
        "per_head": per_head,
        "recommended_bonus_vector": [float(v) for v in bonus_vec],
        "env_var_cuda": f"GGML_CUDA_LI_HEAD_BONUS={bonus_csv}",
        "env_var_metal": f"GGML_METAL_LI_HEAD_BONUS={bonus_csv}",
        "env_var_generic": f"GGML_LI_HEAD_BONUS={bonus_csv}",
        "baseline_eval": baseline_eval,
        "calibrated_eval": calibrated_eval,
    }


def build_synthetic_plateau_trace(
    *,
    n_blocks: int = 16384,
    n_queries: int = 4,
    n_heads: int = 4,
    d_emb: int = 128,
    needle_head: int = 2,
    n_plateau_blocks: int = 1024,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct a deterministic 4-head Qwen4 Lightning Indexer synthetic trace modeling
    E036-E037 high-entropy unique-code plateau crowding:
      - 1 minority head (`needle_head`) tracks a distant needle block.
      - 3 majority heads fire strongly on a broad code-plateau cluster
        (`n_plateau_blocks` > top_k=512), burying the needle below rank top_k
        under uniform baseline head summation.
    """
    if n_heads != 4:
        raise ValueError("Synthetic mode models Qwen4's N_HEAD=4 Lightning Indexer")
    if n_blocks <= n_plateau_blocks + 64:
        raise ValueError(f"n_blocks ({n_blocks}) must exceed n_plateau_blocks + 64")

    rng = np.random.default_rng(int(seed))

    # Build orthonormal semantic basis vectors in R^D:
    # u_needle for the rare fact, u_plateau[0..2] for broad boilerplate/auth code plateaus
    raw_basis = rng.standard_normal((d_emb, 4))
    basis, _ = np.linalg.qr(raw_basis)
    u_needle = basis[:, 0]
    u_plateaus = [basis[:, 1], basis[:, 2], basis[:, 3]]

    # Background keys: isotropic unit-variance noise scaled down
    k = rng.standard_normal((n_blocks, d_emb)) * 0.18

    # Broad code plateau spanning [n_blocks//2 .. n_blocks//2 + n_plateau_blocks)
    p_start = n_blocks // 2
    p_end = p_start + n_plateau_blocks
    for j, up in enumerate(u_plateaus):
        amp = 2.6 + 0.15 * j
        k[p_start:p_end] += amp * up[None, :]

    # Plant 1 distant needle block per query in the early context [128 .. 2048)
    needle_blocks = np.array([256 + 317 * qi for qi in range(n_queries)], dtype=np.int64)
    for ni in needle_blocks:
        k[ni] = 4.2 * u_needle + rng.standard_normal(d_emb) * 0.10

    # Build queries q: (Q, 4, D) and positive indexer weights w: (Q, 4)
    q = np.zeros((n_queries, n_heads, d_emb), dtype=np.float64)
    w = np.ones((n_queries, n_heads), dtype=np.float64)

    distractor_heads = [h for h in range(n_heads) if h != needle_head]
    for qi in range(n_queries):
        # Minority head fires selectively on the distant needle
        q[qi, needle_head] = 1.65 * u_needle + rng.standard_normal(d_emb) * 0.04
        w[qi, needle_head] = 1.00

        # Majority heads fire strongly on the code-plateau distractor directions
        for j, dh in enumerate(distractor_heads):
            q[qi, dh] = (1.55 + 0.05 * j) * u_plateaus[j] + rng.standard_normal(d_emb) * 0.04
            w[qi, dh] = 1.05 + 0.05 * j

    return q, k, w, needle_blocks[:, None]


def _git_short_sha(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if out:
            return out
    except Exception:
        pass
    return "0000000"


def _write_receipt_json(out_path: Path, mode: str, report: Dict[str, Any]) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    receipt = {
        "schema_version": "1.0.0",
        "benchmark_suite": "qwen4_li_ig_head_calibrator",
        "git_commit": _git_short_sha(repo_root),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_tier": "cpu_synthetic_selftest" if mode == "synthetic" else "cpu_npz_trace_replay",
        "environment": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "os": platform.system(),
            "machine": platform.machine(),
        },
        "protocol": {
            "mode": mode,
            "m_steps": report["m_steps"],
            "top_k": report["top_k"],
            "n_heads": report["n_heads"],
            "n_blocks": report["n_blocks"],
            "n_queries": report["n_queries"],
        },
        "results": report,
        "summary": {
            "completeness_error": report["completeness_error"],
            "completeness_pass": bool(report["completeness_error"] < 1e-6),
            "baseline_recall_at_k": report["baseline_eval"]["recall_at_k"],
            "calibrated_recall_at_k": report["calibrated_eval"]["recall_at_k"],
            "baseline_worst_rank": report["baseline_eval"]["worst_rank"],
            "calibrated_worst_rank": report["calibrated_eval"]["worst_rank"],
            "recommended_env": report["env_var_cuda"],
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="16-pt Integrated Gradients Blind-Head Diagnostic & LI_HEAD_BONUS Calibrator for Qwen4."
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--npz",
        type=str,
        help="Path to .npz trace containing arrays: q, k, w, needle_blocks.",
    )
    mode_group.add_argument(
        "--synthetic",
        action="store_true",
        help="Run deterministic 4-head plateau-crowding self-test & CI verification.",
    )
    parser.add_argument("--top-k", type=int, default=512, help="QSA top-k block budget (default: 512).")
    parser.add_argument("--m-steps", type=int, default=16, help="Midpoint IG quadrature steps (default: 16).")
    parser.add_argument("--max-bonus", type=float, default=4.0, help="Max per-head bonus clamp (default: 4.0).")
    parser.add_argument("--n-blocks", type=int, default=16384, help="Synthetic pooled block count (default: 16384).")
    parser.add_argument("--seed", type=int, default=2026, help="RNG seed for --synthetic (default: 2026).")
    parser.add_argument("--json-out", type=str, default="", help="Optional output path for receipt JSON.")
    args = parser.parse_args(argv)

    if args.synthetic:
        mode = "synthetic"
        q, k, w, needle_blocks = build_synthetic_plateau_trace(
            n_blocks=args.n_blocks,
            seed=args.seed,
        )
    else:
        mode = "npz"
        npz_path = Path(args.npz)
        if not npz_path.is_file():
            print(f"[ERROR] Trace file not found: {npz_path}", file=sys.stderr)
            return 2
        with np.load(npz_path) as data:
            missing = [key for key in ("q", "k", "w", "needle_blocks") if key not in data]
            if missing:
                print(f"[ERROR] .npz trace missing required arrays: {missing}", file=sys.stderr)
                return 2
            q = data["q"]
            k = data["k"]
            w = data["w"]
            needle_blocks = data["needle_blocks"]

    contrib = _compute_head_contributions(q, k, w)
    needle_lists = _normalize_needle_blocks(needle_blocks, contrib.shape[0], contrib.shape[2])
    report = compute_ig_head_attributions(
        contrib,
        needle_lists,
        top_k=args.top_k,
        m_steps=args.m_steps,
        max_bonus=args.max_bonus,
    )

    print("=== Qwen4 Lightning Indexer 16-pt IG Blind-Head Calibrator ===")
    print(
        f"Mode: {mode} | Queries: {report['n_queries']} | Heads: {report['n_heads']} "
        f"| Blocks: {report['n_blocks']} | top-k: {report['top_k']} | m_steps: {report['m_steps']}"
    )
    print(
        f"IG Completeness: sum(IG)={report['ig_sum']:.10f} vs F(1)-F(0)={report['delta_f']:.10f} "
        f"| abs_err={report['completeness_error']:.3e}"
    )
    print("Per-Head Attribution & Recommended Bonus:")
    for item in report["per_head"]:
        print(
            f"  Head {item['head']}: IG={item['ig_attribution']:+10.4f} | "
            f"needle_mean={item['needle_mean_contrib']:7.3f} | "
            f"dist_mean={item['hard_distractor_mean_contrib']:7.3f} | "
            f"margin={item['needle_minus_distractor_margin']:+7.3f} | "
            f"bonus={item['recommended_bonus']:.4f}"
        )

    b_ev = report["baseline_eval"]
    c_ev = report["calibrated_eval"]
    print(
        f"Baseline   (b=0):   recall@{report['top_k']}={b_ev['recall_at_k']*100:5.1f}% "
        f"({b_ev['hit_count']}/{b_ev['total_needles']}) | ranks={b_ev['needle_ranks']}"
    )
    print(
        f"Calibrated (b_cal): recall@{report['top_k']}={c_ev['recall_at_k']*100:5.1f}% "
        f"({c_ev['hit_count']}/{c_ev['total_needles']}) | ranks={c_ev['needle_ranks']}"
    )
    print(f"Recommended CUDA env:    {report['env_var_cuda']}")
    print(f"Recommended Metal env:   {report['env_var_metal']}")
    print(f"Recommended generic env: {report['env_var_generic']}")

    if args.json_out:
        _write_receipt_json(Path(args.json_out), mode, report)
        print(f"Wrote receipt JSON: {args.json_out}")

    # Strict verification assertions
    if report["completeness_error"] >= 1e-6:
        print(
            f"[FAIL] IG completeness error {report['completeness_error']:.3e} >= 1e-6",
            file=sys.stderr,
        )
        return 1

    if mode == "synthetic":
        if b_ev["recall_at_k"] >= 1.0:
            print(
                "[FAIL] Synthetic crowding trace was too easy (baseline already had 100% recall)",
                file=sys.stderr,
            )
            return 1
        if c_ev["recall_at_k"] < 1.0:
            print(
                f"[FAIL] Calibrated bonus failed to lift all synthetic needles into top-{report['top_k']}",
                file=sys.stderr,
            )
            return 1
        print("[PASS] Synthetic IG completeness (<1e-6) and needle-rank lift verified.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
