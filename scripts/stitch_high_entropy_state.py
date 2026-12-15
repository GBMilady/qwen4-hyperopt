#!/usr/bin/env python3
"""
High-entropy 2M / 4M / 6M real-codebase corpus builder & streaming chunk-state stitcher
for Qwen4-35B-A3B (`qwen4exp`: mem_attn + mem_recr + mem_idx).

Workflow (zero weight reloads, < 400 MB peak chunk overhead):
  1. --make-corpus --out corpus.txt --target-bytes 30000000
     Gathers 100% unique real source files from llama.cpp + installed Python/CUDA/system
     libraries (zero tiled repetition!) and injects 5 unique AUDIT-BEACON-01..05 needles
     at exact 0.5% / 25% / 50% / 75% / 95% positions of the target token span.
  2. --ingest <shard_dir> <chunk.state> <chunk_idx>
     Called via LLAMA_BENCH_CHUNK_POSTCMD after each 32K chunk is prefilled at its exact
     global YaRN positions [c*32768 .. (c+1)*32768-1]. Appends per-layer K/V/idx/meta
     shards and unlinks <chunk.state> immediately.
  3. --finalize <shard_dir> --out final.state [--delete-shards]
     Concatenates shards into a valid llama_state_seq_save_file (.state) and cleans up.
"""
import argparse
import json
import os
import shutil
import struct
import sys

BEACONS = [
    (0.005, "AUDIT-BEACON-01", "ORION-4821-SIGMA",    "core-allocator-v4",   "CRITICAL-P0", "Immediate page to platform-oncall & halt rollout"),
    (0.250, "AUDIT-BEACON-02", "KESTREL-7392-DELTA",  "cuda-graph-scheduler","HIGH-P1",     "Escalate to kernel-team within 15 minutes"),
    (0.500, "AUDIT-BEACON-03", "VALKYRIE-6105-THETA", "qsa-cold-kv-tiering", "HIGH-P1",     "Freeze cold slab compaction & dump telemetry"),
    (0.750, "AUDIT-BEACON-04", "HYPERION-2948-KAPPA", "dflash2-spec-verify", "CRITICAL-P0", "Disable speculative draft fallback & verify checksums"),
    (0.950, "AUDIT-BEACON-05", "ZENITH-8517-LAMBDA",  "yarn-rope-extender",  "CRITICAL-P0", "Trigger full multi-region quorum audit & rollback"),
]


def format_beacon(bid, code, subsys, prio, esc):
    return (
        f"\n/* =========================================================================\n"
        f" * {bid} :: CLASSIFIED ARCHIVE VERIFICATION RECORD\n"
        f" * Authorization Code : {code}\n"
        f" * Subsystem Tag      : {subsys}\n"
        f" * Priority           : {prio}\n"
        f" * Escalation Policy  : {esc}\n"
        f" * ========================================================================= */\n\n"
    )


def collect_unique_source_files(roots):
    exts = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".metal", ".py", ".md", ".txt", ".sh", ".cmake", ".rs", ".go", ".js", ".ts"}
    seen_real = set()
    files = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in sorted(dirnames)
                if d not in {".git", "__pycache__", "build", "node_modules", ".cache", "dist", "egg-info", "tests_cache"}
                and not d.endswith(".dist-info")
            ]
            for fn in sorted(filenames):
                _, ext = os.path.splitext(fn)
                if ext.lower() not in exts:
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    rp = os.path.realpath(fp)
                    if rp in seen_real:
                        continue
                    st = os.stat(rp)
                    if st.st_size < 256 or st.st_size > 2 * 1024 * 1024:
                        continue
                    seen_real.add(rp)
                    files.append((rp, st.st_size))
                except OSError:
                    continue
    return files


def make_corpus(out_path, target_bytes, roots):
    files = collect_unique_source_files(roots)
    if not files:
        raise RuntimeError(f"No source files found under {roots}")
    chunks = []
    total = 0
    for fp, _ in files:
        try:
            with open(fp, "rb") as f:
                raw = f.read()
            text = raw.decode("utf-8", errors="ignore")
            if len(text) < 200:
                continue
            block = f"\n// ===== FILE: {fp} =====\n" + text + "\n"
            chunks.append(block)
            total += len(block)
            if total >= target_bytes:
                break
        except OSError:
            continue

    print(f"[corpus] Collected {len(chunks)} unique real source files totaling {total / (1024*1024):.2f} MiB (target {target_bytes / (1024*1024):.2f} MiB)")
    if total < target_bytes:
        print(f"[corpus] WARNING: unique pool is {total/(1024*1024):.2f} MiB < target {target_bytes/(1024*1024):.2f} MiB")

    # Concatenate and splice the 5 unique AUDIT-BEACONs at exact byte fractions of target_bytes
    full = "".join(chunks)
    if len(full) > target_bytes:
        full = full[:target_bytes]
    span = len(full)

    # Inject from back to front so byte offsets stay exact
    parts = list(full)
    # Faster slice-based splicing
    pieces = []
    prev = 0
    for frac, bid, code, subsys, prio, esc in BEACONS:
        pos = int(span * frac)
        # Snap to nearest newline so we don't split a line in half
        nl = full.find("\n", pos)
        if nl != -1 and nl - pos < 512:
            pos = nl + 1
        pieces.append(full[prev:pos])
        pieces.append(format_beacon(bid, code, subsys, prio, esc))
        print(f"[corpus] Injected {bid} ({code}) at byte {pos:,} / {span:,} ({100.0*pos/span:.2f}%)")
        prev = pos
    pieces.append(full[prev:])

    with open(out_path, "w", encoding="utf-8") as fout:
        for p in pieces:
            fout.write(p)
    final_sz = os.path.getsize(out_path)
    print(f"[corpus] Wrote {out_path} ({final_sz / (1024*1024):.2f} MiB)")


def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"Expected {n} bytes, got {len(b)}")
    return b


def parse_kv_section(fin, has_v):
    n_stream, = struct.unpack("<I", read_exact(fin, 4))
    assert n_stream == 1, f"Expected n_stream=1, got {n_stream}"
    cell_count, = struct.unpack("<I", read_exact(fin, 4))
    meta_start = fin.tell()
    first_pos = None
    last_pos = None
    for i in range(cell_count):
        pos, n_seq, ex, ey, etok = struct.unpack("<iIiii", read_exact(fin, 20))
        _ = read_exact(fin, 4 * n_seq)
        if i == 0:
            first_pos = pos
        last_pos = pos
    meta_len = fin.tell() - meta_start
    fin.seek(meta_start)
    meta_raw = read_exact(fin, meta_len)

    v_trans, n_layer, n_rot_k, n_rot_v = struct.unpack("<IIII", read_exact(fin, 16))
    assert v_trans == 0, f"Expected v_trans=0, got {v_trans}"
    k_layers = []
    for _ in range(n_layer):
        k_type, k_row = struct.unpack("<iQ", read_exact(fin, 12))
        k_data = read_exact(fin, cell_count * k_row)
        k_layers.append((k_type, k_row, k_data))
    v_layers = []
    if has_v:
        for _ in range(n_layer):
            v_type, v_row = struct.unpack("<iQ", read_exact(fin, 12))
            v_data = read_exact(fin, cell_count * v_row)
            v_layers.append((v_type, v_row, v_data))
    return {
        "n_stream": n_stream,
        "cell_count": cell_count,
        "first_pos": first_pos,
        "last_pos": last_pos,
        "meta_raw": meta_raw,
        "header": (v_trans, n_layer, n_rot_k, n_rot_v),
        "k_layers": k_layers,
        "v_layers": v_layers,
    }


def parse_recr_section(fin, n_tokens, first_pos, file_size):
    start = fin.tell()
    cell_count, = struct.unpack("<I", read_exact(fin, 4))
    assert cell_count == 1, f"Expected recr cell_count=1, got {cell_count}"
    marker = struct.pack("<IIiI", 1, n_tokens, first_pos, 1)
    rest = fin.read(file_size - start - 4)
    idx_rel = rest.find(marker)
    assert idx_rel > 0, f"Could not locate mem_idx section (n_tokens={n_tokens}, first_pos={first_pos})"
    recr_len = 4 + idx_rel
    fin.seek(start)
    return read_exact(fin, recr_len)


def ingest_chunk(shard_dir, chunk_path, chunk_idx):
    os.makedirs(shard_dir, exist_ok=True)
    file_size = os.path.getsize(chunk_path)
    with open(chunk_path, "rb") as fin:
        magic, version, n_tokens = struct.unpack("<III", read_exact(fin, 12))
        tokens = read_exact(fin, n_tokens * 4)
        attn = parse_kv_section(fin, has_v=True)
        recr_raw = parse_recr_section(fin, n_tokens, attn["first_pos"], file_size)
        idx = parse_kv_section(fin, has_v=False)
        assert fin.tell() == file_size, f"Trailing bytes: {fin.tell()} != {file_size}"

    assert attn["cell_count"] == n_tokens and idx["cell_count"] == n_tokens
    assert attn["first_pos"] == idx["first_pos"] and attn["last_pos"] == idx["last_pos"]

    meta_json_path = os.path.join(shard_dir, "manifest.json")
    if chunk_idx == 0:
        manifest = {
            "magic": magic,
            "version": version,
            "total_tokens": n_tokens,
            "n_chunks": 1,
            "last_pos": attn["last_pos"],
            "attn_n_stream": attn["n_stream"],
            "attn_header": list(attn["header"]),
            "attn_k_meta": [(kt, kr) for kt, kr, _ in attn["k_layers"]],
            "attn_v_meta": [(vt, vr) for vt, vr, _ in attn["v_layers"]],
            "idx_n_stream": idx["n_stream"],
            "idx_header": list(idx["header"]),
            "idx_k_meta": [(kt, kr) for kt, kr, _ in idx["k_layers"]],
        }
        mode = "wb"
    else:
        with open(meta_json_path, "r") as mf:
            manifest = json.load(mf)
        assert attn["first_pos"] == manifest["last_pos"] + 1, (
            f"Non-contiguous chunk {chunk_idx}: first_pos={attn['first_pos']} != prev_last+1={manifest['last_pos']+1}"
        )
        manifest["total_tokens"] += n_tokens
        manifest["n_chunks"] += 1
        manifest["last_pos"] = attn["last_pos"]
        mode = "ab"

    with open(os.path.join(shard_dir, "tokens.bin"), mode) as f:
        f.write(tokens)
    with open(os.path.join(shard_dir, "attn_meta.bin"), mode) as f:
        f.write(attn["meta_raw"])
    for li, (_, _, kdata) in enumerate(attn["k_layers"]):
        with open(os.path.join(shard_dir, f"attn_k_{li:02d}.bin"), mode) as f:
            f.write(kdata)
    for li, (_, _, vdata) in enumerate(attn["v_layers"]):
        with open(os.path.join(shard_dir, f"attn_v_{li:02d}.bin"), mode) as f:
            f.write(vdata)
    with open(os.path.join(shard_dir, "idx_meta.bin"), mode) as f:
        f.write(idx["meta_raw"])
    for li, (_, _, kdata) in enumerate(idx["k_layers"]):
        with open(os.path.join(shard_dir, f"idx_k_{li:02d}.bin"), mode) as f:
            f.write(kdata)
    # Always keep the latest chunk's recurrent state (exact end-of-sequence GDN state!)
    with open(os.path.join(shard_dir, "recr_last.bin"), "wb") as f:
        f.write(recr_raw)

    with open(meta_json_path, "w") as mf:
        json.dump(manifest, mf)

    os.unlink(chunk_path)


def copy_and_optionally_unlink(src_path, fout, delete_shards):
    with open(src_path, "rb") as fin:
        shutil.copyfileobj(fin, fout, length=16 * 1024 * 1024)
    if delete_shards:
        os.unlink(src_path)


def extract_recr_from_seed(seed_path, target_last_pos):
    file_size = os.path.getsize(seed_path)
    with open(seed_path, "rb") as fin:
        magic, version, n_tokens = struct.unpack("<III", read_exact(fin, 12))
        _ = read_exact(fin, n_tokens * 4)
        attn = parse_kv_section(fin, has_v=True)
        recr_raw = bytearray(parse_recr_section(fin, n_tokens, attn["first_pos"], file_size))
    # Patch cell.pos (immediately after cell_count:u32) to target_last_pos
    struct.pack_into("<i", recr_raw, 4, target_last_pos)
    return bytes(recr_raw)


def patch_state_recr(in_path, seed_rs_path, out_path):
    file_size = os.path.getsize(in_path)
    with open(in_path, "rb") as fin:
        magic, version, n_tokens = struct.unpack("<III", read_exact(fin, 12))
        tokens_end = 12 + n_tokens * 4
        fin.seek(tokens_end)
        # Skip mem_attn efficiently without loading 25 GiB into RAM!
        n_stream, cell_count = struct.unpack("<II", read_exact(fin, 8))
        assert n_stream == 1 and cell_count == n_tokens
        for _ in range(cell_count):
            _, n_seq, _, _, _ = struct.unpack("<iIiii", read_exact(fin, 20))
            fin.seek(4 * n_seq, os.SEEK_CUR)
        v_trans, n_layer, _, _ = struct.unpack("<IIII", read_exact(fin, 16))
        for _ in range(n_layer):
            _, k_row = struct.unpack("<iQ", read_exact(fin, 12))
            fin.seek(cell_count * k_row, os.SEEK_CUR)
        for _ in range(n_layer):
            _, v_row = struct.unpack("<iQ", read_exact(fin, 12))
            fin.seek(cell_count * v_row, os.SEEK_CUR)
        recr_start = fin.tell()
        # Find mem_idx start (within next 256 MiB window)
        marker = struct.pack("<IIiI", 1, n_tokens, 0, 1)
        win = fin.read(min(256 * 1024 * 1024, file_size - recr_start))
        idx_rel = win.find(marker)
        assert idx_rel > 0, f"Could not locate mem_idx in {in_path}"
        idx_start = recr_start + idx_rel

    recr_rs = extract_recr_from_seed(seed_rs_path, n_tokens - 1)
    print(f"[patch-recr] {in_path}: n_tokens={n_tokens:,}, old_recr={idx_start - recr_start:,} B -> rs_recr={len(recr_rs):,} B")

    def copy_bytes(fin, fout, nbytes):
        rem = nbytes
        while rem > 0:
            chunk = fin.read(min(16 * 1024 * 1024, rem))
            if not chunk:
                raise EOFError("Unexpected EOF")
            fout.write(chunk)
            rem -= len(chunk)

    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        copy_bytes(fin, fout, recr_start)
        fout.write(recr_rs)
        fin.seek(idx_start)
        copy_bytes(fin, fout, file_size - idx_start)
    print(f"[patch-recr] Wrote {out_path} ({os.path.getsize(out_path)/(1024**3):.2f} GiB)")


def finalize_state(shard_dir, out_path, delete_shards, rs_recr_from=None):
    with open(os.path.join(shard_dir, "manifest.json"), "r") as mf:
        m = json.load(mf)
    total_tokens = m["total_tokens"]
    recr_override = extract_recr_from_seed(rs_recr_from, total_tokens - 1) if rs_recr_from else None
    with open(out_path, "wb") as fout:
        fout.write(struct.pack("<III", m["magic"], m["version"], total_tokens))
        copy_and_optionally_unlink(os.path.join(shard_dir, "tokens.bin"), fout, delete_shards)

        # mem_attn
        fout.write(struct.pack("<II", m["attn_n_stream"], total_tokens))
        copy_and_optionally_unlink(os.path.join(shard_dir, "attn_meta.bin"), fout, delete_shards)
        fout.write(struct.pack("<IIII", *m["attn_header"]))
        for li, (kt, kr) in enumerate(m["attn_k_meta"]):
            fout.write(struct.pack("<iQ", kt, kr))
            copy_and_optionally_unlink(os.path.join(shard_dir, f"attn_k_{li:02d}.bin"), fout, delete_shards)
        for li, (vt, vr) in enumerate(m["attn_v_meta"]):
            fout.write(struct.pack("<iQ", vt, vr))
            copy_and_optionally_unlink(os.path.join(shard_dir, f"attn_v_{li:02d}.bin"), fout, delete_shards)

        # mem_recr (use rs_replay-compatible recr block when --rs-recr-from is supplied)
        if recr_override is not None:
            fout.write(recr_override)
            if delete_shards and os.path.exists(os.path.join(shard_dir, "recr_last.bin")):
                os.unlink(os.path.join(shard_dir, "recr_last.bin"))
        else:
            copy_and_optionally_unlink(os.path.join(shard_dir, "recr_last.bin"), fout, delete_shards)

        # mem_idx
        fout.write(struct.pack("<II", m["idx_n_stream"], total_tokens))
        copy_and_optionally_unlink(os.path.join(shard_dir, "idx_meta.bin"), fout, delete_shards)
        fout.write(struct.pack("<IIII", *m["idx_header"]))
        for li, (kt, kr) in enumerate(m["idx_k_meta"]):
            fout.write(struct.pack("<iQ", kt, kr))
            copy_and_optionally_unlink(os.path.join(shard_dir, f"idx_k_{li:02d}.bin"), fout, delete_shards)

    if delete_shards:
        shutil.rmtree(shard_dir, ignore_errors=True)
    sz_gb = os.path.getsize(out_path) / (1024 ** 3)
    print(f"[stitch] Finalized {out_path}: total_tokens={total_tokens:,} ({m['n_chunks']} unique chunks, {sz_gb:.2f} GiB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-corpus", action="store_true")
    ap.add_argument("--roots", nargs="*", default=["/content/llama.cpp", "/usr/local/lib/python3.13/dist-packages", "/usr/local/lib/python3.12/dist-packages", "/usr/local/lib/python3.11/dist-packages", "/usr/lib/python3.13", "/usr/lib/python3.12", "/usr/lib/python3.11", "/usr/include", "/usr/local/cuda/include"])
    ap.add_argument("--target-bytes", type=int, default=28_000_000)
    ap.add_argument("--ingest", nargs=3, metavar=("SHARD_DIR", "CHUNK_STATE", "CHUNK_IDX"))
    ap.add_argument("--finalize", metavar="SHARD_DIR")
    ap.add_argument("--rs-recr-from", help="Seed .state with rs_replay=true to supply mem_recr for DFlash2 compatibility")
    ap.add_argument("--patch-recr", nargs=3, metavar=("IN_STATE", "SEED_RS_STATE", "OUT_STATE"))
    ap.add_argument("--out", help="Output path")
    ap.add_argument("--delete-shards", action="store_true")
    args = ap.parse_args()

    if args.make_corpus:
        assert args.out, "--out required"
        make_corpus(args.out, args.target_bytes, args.roots)
    elif args.ingest:
        ingest_chunk(args.ingest[0], args.ingest[1], int(args.ingest[2]))
    elif args.finalize:
        assert args.out, "--out required"
        finalize_state(args.finalize, args.out, args.delete_shards, rs_recr_from=args.rs_recr_from)
    elif args.patch_recr:
        patch_state_recr(args.patch_recr[0], args.patch_recr[1], args.patch_recr[2])
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
