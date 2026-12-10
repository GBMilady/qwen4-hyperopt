#!/usr/bin/env python3
"""Reproducible Benchmark & Lossless Verification Suite.

Runs:
  1. llama-bench (pp512, pp2048, tg128) with configurable flags and repetitions
  2. Greedy generation (--temp 0 --seed 42) on a canonical multi-domain prompt suite
     to produce deterministic SHA-256 verification hashes (proving 100% lossless behavior)
  3. Saves structured JSON artifact into benchmarks/<timestamp>_<tag>.json
"""

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/Volumes/External NVMe/Models")
LLAMA_BIN = ROOT / "llama.cpp" / "build" / "bin"

CANONICAL_PROMPTS = {
    "code_c": (
        "Write a concise, lock-free single-producer single-consumer ring buffer in C11 "
        "using stdatomic.h with acquire-release memory ordering. Output code only."
    ),
    "reasoning_math": (
        "A 256-expert MoE model activates 8 experts uniformly at random per token. "
        "What is the exact expected number of distinct experts activated across a batch of 8 tokens? "
        "Show the formula and numeric value to 4 decimal places."
    ),
    "structured_json": (
        "Return a valid JSON object summarizing Apple M3 Pro specs with keys: "
        "cpu_p_cores, cpu_e_cores, gpu_cores, memory_gb, bandwidth_gbps."
    ),
}


def run_cmd(cmd, env=None, timeout=600):
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        timeout=timeout,
    )
    dt = time.perf_counter() - t0
    return proc.returncode, proc.stdout, proc.stderr, dt


def run_llama_bench(bin_dir: Path, model: Path, extra_args: list[str], env: dict, reps: int = 3, pp: str = "512,2048", tg: str = "128"):
    cmd = [
        str(bin_dir / "llama-bench"),
        "-m", str(model),
        "-p", pp,
        "-n", tg,
        "-r", str(reps),
        "-o", "json",
    ] + extra_args
    rc, out, err, dt = run_cmd(cmd, env=env)
    if rc != 0:
        return {"error": err[-2000:], "rc": rc, "cmd": cmd}
    try:
        rows = json.loads(out)
    except json.JSONDecodeError:
        return {"error": f"JSON parse failed: {out[:500]}", "stderr": err[-1000:], "cmd": cmd}
    return {"rows": rows, "elapsed_s": round(dt, 2), "cmd": cmd}


def run_greedy_verify(bin_dir: Path, model: Path, extra_args: list[str], env: dict, n_predict: int = 128, draft_args: list[str] | None = None):
    results = {}
    for name, prompt in CANONICAL_PROMPTS.items():
        cmd = [
            str(bin_dir / "llama-cli"),
            "-m", str(model),
            "-p", prompt,
            "-n", str(n_predict),
            "-c", "4096",
            "--temp", "0",
            "--seed", "42",
            "--no-display-prompt",
            "--simple-io",
            "-st",
            "--no-warmup",
        ] + extra_args + (draft_args or [])
        rc, out, err, dt = run_cmd(cmd, env=env)
        combined = out + "\n" + err
        # Parse both classic eval-time and modern Prompt/Generation summary lines
        eval_m = re.search(r"eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*runs.*?\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)", combined)
        pp_m = re.search(r"prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*([\d.]+)\s*ms per token,\s*([\d.]+)\s*tokens per second\)", combined)
        gen_m = re.search(r"Generation:\s*([\d.]+)\s*t/s", combined)
        pr_m = re.search(r"Prompt:\s*([\d.]+)\s*t/s", combined)
        accept_m = re.search(r"accept(?:ance|ed).*?([\d.]+)\s*%", combined, re.IGNORECASE)
        draft_m = re.search(r"drafted\s*=\s*(\d+).*?accepted\s*=\s*(\d+)", combined, re.IGNORECASE)
        # Extract ONLY generated tokens (strip CLI banner before "> <prompt>" and timing footer)
        clean_out = out
        marker = f"> {prompt}"
        if marker in clean_out:
            clean_out = clean_out.split(marker, 1)[1]
        clean_out = re.sub(r"\[\s*Prompt:.*?\]\s*(?:Exiting\.\.\.\s*)?$", "", clean_out, flags=re.DOTALL).strip()
        tg_tps = float(gen_m.group(1)) if gen_m else (float(eval_m.group(3)) if eval_m else None)
        pp_tps = float(pr_m.group(1)) if pr_m else (float(pp_m.group(3)) if pp_m else None)
        accept_rate = float(accept_m.group(1)) if accept_m else None
        if accept_rate is None and draft_m and int(draft_m.group(1)) > 0:
            accept_rate = round(100.0 * int(draft_m.group(2)) / int(draft_m.group(1)), 2)
        results[name] = {
            "rc": rc,
            "sha256": hashlib.sha256(clean_out.encode("utf-8")).hexdigest(),
            "output_preview": clean_out[:240],
            "output_len_chars": len(clean_out),
            "tg_tps": tg_tps,
            "pp_tps": pp_tps,
            "draft_accept_pct": accept_rate,
            "wall_s": round(dt, 2),
        }
        if rc != 0:
            results[name]["stderr_tail"] = err[-1000:]
    return results


def main():
    ap = argparse.ArgumentParser(description="Benchmark & lossless verification runner.")
    ap.add_argument("--tag", required=True, help="Experiment tag (e.g. E001_baseline)")
    ap.add_argument("--model", type=Path, required=True, help="Path to target GGUF")
    ap.add_argument("--bin-dir", type=Path, default=LLAMA_BIN, help="Directory containing llama-bench / llama-cli")
    ap.add_argument("--active-gb", type=float, default=3.267, help="Active GB/token for bandwidth utilization calc")
    ap.add_argument("--bw-gbps", type=float, default=150.0, help="Hardware peak DRAM bandwidth (GB/s)")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--pp", default="512")
    ap.add_argument("--tg", default="128")
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-verify", action="store_true")
    ap.add_argument("--bench-arg", action="append", default=[], help="Extra args for llama-bench")
    ap.add_argument("--cli-arg", action="append", default=[], help="Extra args for llama-cli")
    ap.add_argument("--env", action="append", default=[], help="KEY=VAL env vars")
    args = ap.parse_args()

    env = os.environ.copy()
    env["DYLD_LIBRARY_PATH"] = str(args.bin_dir.resolve())
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    artifact = {
        "tag": args.tag,
        "timestamp": ts,
        "model": str(args.model),
        "active_gb_per_tok": args.active_gb,
        "hw_bw_gbps": args.bw_gbps,
        "env_overrides": args.env,
    }

    if not args.skip_bench:
        print(f"[{args.tag}] Running llama-bench ({args.bin_dir})...")
        artifact["llama_bench"] = run_llama_bench(args.bin_dir, args.model, args.bench_arg, env, reps=args.reps, pp=args.pp, tg=args.tg)
        if "rows" in artifact["llama_bench"]:
            for r in artifact["llama_bench"]["rows"]:
                n_p, n_g, avg_ts = r.get("n_prompt", 0), r.get("n_gen", 0), r.get("avg_ts", 0.0)
                if n_g > 0:
                    eff_bw = avg_ts * args.active_gb
                    print(f"  tg{n_g}: {avg_ts:.2f} ± {r.get('stddev_ts', 0):.2f} tok/s  |  eff BW: {eff_bw:.1f} GB/s ({eff_bw/args.bw_gbps*100:.1f}% roofline)")
                else:
                    print(f"  pp{n_p}: {avg_ts:.2f} ± {r.get('stddev_ts', 0):.2f} tok/s")
        else:
            print("  llama-bench error:", artifact["llama_bench"].get("error", ""))

    if not args.skip_verify:
        print(f"[{args.tag}] Running greedy lossless verification ({args.bin_dir})...")
        artifact["greedy_verify"] = run_greedy_verify(args.bin_dir, args.model, args.cli_arg, env)
        for k, v in artifact["greedy_verify"].items():
            print(f"  [{k}] sha256={v['sha256'][:16]}  tg={v['tg_tps']} t/s  pp={v['pp_tps']} t/s  rc={v['rc']}")

    out_path = ROOT / "benchmarks" / f"{ts}_{args.tag}.json"
    out_path.write_text(json.dumps(artifact, indent=2))
    print(f"Saved artifact: {out_path}")


if __name__ == "__main__":
    main()
