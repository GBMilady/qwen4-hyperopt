#!/usr/bin/env python3
"""Universal GGUF Inspector & Hardware Roofline Calculator.

Inspects any local GGUF file (or split GGUF) and computes:
  - Exact architecture hyperparameters & quantization mix
  - Per-subsystem byte breakdown (MoE routed vs shared, Attn/SSM, PLE/ngram, Embed/LMHead, HC)
  - GPU-wired vs CPU-mmap working set recommendation for target unified-memory / VRAM budget
  - Exact single-token autoregressive bandwidth roofline (tok/s) for a target memory bandwidth
  - Estimated speculative-decoding dense-amortization headroom
"""

import argparse
import collections
import json
import struct
import sys
from pathlib import Path

GGML_TYPES = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
}

SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class GGUFHeaderReader:
    def __init__(self, f):
        self.f = f

    def read_exact(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError(f"Expected {n} bytes, got {len(b)}")
        return b

    def read_str(self):
        n = struct.unpack("<Q", self.read_exact(8))[0]
        return self.read_exact(n).decode("utf-8", errors="replace")

    def read_val(self, t, skip_large=True):
        if t in SCALAR_SIZES:
            b = self.read_exact(SCALAR_SIZES[t])
            if t == 0: return b[0]
            if t == 1: return struct.unpack("<b", b)[0]
            if t == 2: return struct.unpack("<H", b)[0]
            if t == 3: return struct.unpack("<h", b)[0]
            if t == 4: return struct.unpack("<I", b)[0]
            if t == 5: return struct.unpack("<i", b)[0]
            if t == 6: return struct.unpack("<f", b)[0]
            if t == 7: return bool(b[0])
            if t == 10: return struct.unpack("<Q", b)[0]
            if t == 11: return struct.unpack("<q", b)[0]
            if t == 12: return struct.unpack("<d", b)[0]
        elif t == 8:
            return self.read_str()
        elif t == 9:
            et, n = struct.unpack("<IQ", self.read_exact(12))
            if skip_large and et in SCALAR_SIZES and n > 64:
                self.f.seek(SCALAR_SIZES[et] * n, 1)
                return f"<array len={n} type={et}>"
            if skip_large and et == 8 and n > 64:
                for _ in range(n):
                    ln = struct.unpack("<Q", self.read_exact(8))[0]
                    self.f.seek(ln, 1)
                return f"<str_array len={n}>"
            return [self.read_val(et, skip_large=skip_large) for _ in range(n)]
        raise ValueError(f"Unknown GGUF value type: {t}")


def categorize_tensor(name: str) -> str:
    if "per_layer_token_embd" in name or "ngram" in name:
        return "PLE_table_sparse"
    if "token_embd" in name:
        return "TokenEmbed_sparse"
    if name == "output.weight":
        return "LMHead_dense"
    if "exps" in name:
        return "MoE_routed_experts"
    if "shexp" in name:
        return "MoE_shared_expert"
    if "hc_" in name or "output_hc" in name:
        return "HyperConnections"
    if "ple_" in name:
        return "PLE_projections"
    if "ssm" in name or "attn" in name:
        return "Attn_and_SSM"
    if "nextn" in name or "mtp" in name:
        return "MTP_head"
    return "Other_dense"


def inspect_gguf(path: Path, bw_gbps: float = 150.0, as_json: bool = False):
    with open(path, "rb") as f:
        r = GGUFHeaderReader(f)
        magic = r.read_exact(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {magic!r}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", r.read_exact(20))

        kvs = {}
        for _ in range(n_kv):
            k = r.read_str()
            t = struct.unpack("<I", r.read_exact(4))[0]
            v = r.read_val(t)
            if not k.startswith("tokenizer."):
                kvs[k] = v

        arch = kvs.get("general.architecture", "unknown")
        n_exp = kvs.get(f"{arch}.expert_count", 0) or 0
        n_exp_used = kvs.get(f"{arch}.expert_used_count", 0) or 0

        cats = collections.Counter()
        cat_types = collections.defaultdict(set)
        type_bytes = collections.Counter()
        tensors = []

        for _ in range(n_tensors):
            name = r.read_str()
            nd = struct.unpack("<I", r.read_exact(4))[0]
            dims = struct.unpack(f"<{nd}Q", r.read_exact(8 * nd))
            tt, toff = struct.unpack("<IQ", r.read_exact(12))
            tname, bs, bpb = GGML_TYPES.get(tt, (f"TYPE_{tt}", 1, 2))
            ne = 1
            for d in dims:
                ne *= d
            nbytes = (ne // bs) * bpb
            cat = categorize_tensor(name)
            cats[cat] += nbytes
            cat_types[cat].add(tname)
            type_bytes[tname] += nbytes
            tensors.append({"name": name, "dims": list(dims), "type": tname, "bytes": nbytes, "category": cat})

    total_bytes = sum(cats.values())
    sparse_bytes = cats["PLE_table_sparse"] + cats["TokenEmbed_sparse"]
    gpu_hot_bytes = total_bytes - sparse_bytes

    # Active bytes per generated token (batch=1)
    moe_active = (cats["MoE_routed_experts"] * (n_exp_used / n_exp)) if (n_exp > 0 and n_exp_used > 0) else cats["MoE_routed_experts"]
    dense_active = (
        cats["Attn_and_SSM"]
        + cats["LMHead_dense"]
        + cats["HyperConnections"]
        + cats["MoE_shared_expert"]
        + cats["PLE_projections"]
        + cats["Other_dense"]
    )
    active_bytes = dense_active + moe_active
    roofline_tps = (bw_gbps * 1e9) / active_bytes if active_bytes > 0 else 0.0
    dense_share_pct = (dense_active / active_bytes * 100.0) if active_bytes > 0 else 0.0

    report = {
        "file": str(path),
        "gguf_version": ver,
        "architecture": arch,
        "n_tensors": n_tensors,
        "expert_count": n_exp,
        "expert_used_count": n_exp_used,
        "total_gb": round(total_bytes / 1e9, 3),
        "total_gib": round(total_bytes / 1024**3, 3),
        "sparse_cpu_offloadable_gib": round(sparse_bytes / 1024**3, 3),
        "gpu_hot_working_set_gib": round(gpu_hot_bytes / 1024**3, 3),
        "active_gb_per_token": round(active_bytes / 1e9, 4),
        "dense_active_gb_per_token": round(dense_active / 1e9, 4),
        "moe_active_gb_per_token": round(moe_active / 1e9, 4),
        "dense_traffic_share_pct": round(dense_share_pct, 1),
        "target_bandwidth_gbps": bw_gbps,
        "single_token_roofline_tps": round(roofline_tps, 2),
        "categories": {
            k: {"gb": round(v / 1e9, 3), "gib": round(v / 1024**3, 3), "types": sorted(cat_types[k])}
            for k, v in cats.most_common()
        },
        "quant_types_gb": {k: round(v / 1e9, 3) for k, v in type_bytes.most_common()},
        "metadata": kvs,
    }

    if as_json:
        print(json.dumps(report, indent=2, default=str))
        return

    print(f"=== GGUF Audit: {path.name} ===")
    print(f"Architecture : {arch} (GGUF v{ver}, {n_tensors} tensors)")
    if n_exp:
        print(f"MoE Routing  : {n_exp_used} active / {n_exp} total experts ({n_exp_used/n_exp*100:.2f}% active)")
    print(f"Total Size   : {report['total_gb']:.2f} GB ({report['total_gib']:.2f} GiB)")
    print(f"Sparse Tables: {report['sparse_cpu_offloadable_gib']:.2f} GiB (CPU/mmap-safe: PLE + token_embd)")
    print(f"GPU Hot Set  : {report['gpu_hot_working_set_gib']:.2f} GiB")
    print("\n--- Subsystem Breakdown ---")
    for k, info in report["categories"].items():
        print(f"  {k:22s}: {info['gb']:6.2f} GB ({info['gib']:5.2f} GiB)  types={info['types']}")
    print("\n--- Quantization Mix ---")
    for qt, gb in report["quant_types_gb"].items():
        print(f"  {qt:10s}: {gb:6.2f} GB ({gb/report['total_gb']*100:5.1f}%)")
    print(f"\n--- Hardware Roofline @ {bw_gbps:.0f} GB/s ---")
    print(f"  Active weights / tok : {report['active_gb_per_token']:.3f} GB (Dense: {report['dense_active_gb_per_token']:.3f} GB [{dense_share_pct:.1f}%], MoE: {report['moe_active_gb_per_token']:.3f} GB)")
    print(f"  Single-token ceiling : {report['single_token_roofline_tps']:.2f} tok/s (100% BW utilization, 0 KV cost)")
    if dense_share_pct > 50:
        print(f"  Spec-decode leverage : HIGH ({dense_share_pct:.1f}% dense traffic amortizes across K draft tokens!)")


def main():
    ap = argparse.ArgumentParser(description="Inspect a GGUF file and compute hardware roofline metrics.")
    ap.add_argument("gguf_path", type=Path)
    ap.add_argument("--bw", type=float, default=150.0, help="Target memory bandwidth in GB/s (default: 150 for M3 Pro)")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    args = ap.parse_args()
    inspect_gguf(args.gguf_path, bw_gbps=args.bw, as_json=args.json)


if __name__ == "__main__":
    main()
