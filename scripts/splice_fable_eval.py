#!/usr/bin/env python3
"""
O(1) surgical in-place pwrite() splicer (with bit-exact backup & restore)
for Qwen4-35B-A3B (`qwen4exp`: mem_attn + mem_recr + mem_idx) .state files.

Allows planting authentically global-YaRN-prefilled mini-needle .state files
(e.g. Fact A @ pos=400,000, Decoy 1 @ pos=8,000,000, Decoy 2 @ pos=13,500,000,
Fact B @ pos=19,500,000) into a 142 GiB 20.97M .state file in ~0.05 seconds
with ZERO 142 GiB rewrite and ZERO downstream token contamination.
"""
import argparse
import json
import os
import struct
import sys


def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"Expected {n} bytes, got {len(b)}")
    return b


def parse_small_state(path):
    file_size = os.path.getsize(path)
    with open(path, "rb") as fin:
        magic, version, n_tokens = struct.unpack("<III", read_exact(fin, 12))
        tokens = read_exact(fin, n_tokens * 4)

        def read_kv(has_v):
            n_stream, cell_count = struct.unpack("<II", read_exact(fin, 8))
            assert n_stream == 1 and cell_count == n_tokens
            first_pos = None
            last_pos = None
            for i in range(cell_count):
                pos, n_seq, ex, ey, etok = struct.unpack("<iIiii", read_exact(fin, 20))
                assert n_seq == 1
                _ = read_exact(fin, 4)
                if i == 0:
                    first_pos = pos
                last_pos = pos
            v_trans, n_layer, n_rot_k, n_rot_v = struct.unpack("<IIII", read_exact(fin, 16))
            assert v_trans == 0
            k_layers = []
            for _ in range(n_layer):
                kt, kr = struct.unpack("<iQ", read_exact(fin, 12))
                k_layers.append((kt, kr, read_exact(fin, cell_count * kr)))
            v_layers = []
            if has_v:
                for _ in range(n_layer):
                    vt, vr = struct.unpack("<iQ", read_exact(fin, 12))
                    v_layers.append((vt, vr, read_exact(fin, cell_count * vr)))
            return {
                "first_pos": first_pos,
                "last_pos": last_pos,
                "n_layer": n_layer,
                "k_layers": k_layers,
                "v_layers": v_layers,
            }

        attn = read_kv(has_v=True)
        # Skip mem_recr by finding mem_idx marker
        recr_start = fin.tell()
        cell_count_r, = struct.unpack("<I", read_exact(fin, 4))
        assert cell_count_r == 1
        marker = struct.pack("<IIiI", 1, n_tokens, attn["first_pos"], 1)
        rest = fin.read(file_size - recr_start - 4)
        idx_rel = rest.find(marker)
        assert idx_rel > 0, f"Cannot locate mem_idx in {path}"
        fin.seek(recr_start + 4 + idx_rel)
        idx = read_kv(has_v=False)
        assert fin.tell() == file_size, f"Trailing bytes in {path}: {fin.tell()} != {file_size}"

    assert attn["first_pos"] == idx["first_pos"]
    assert attn["last_pos"] == attn["first_pos"] + n_tokens - 1
    return {
        "n_tokens": n_tokens,
        "first_pos": attn["first_pos"],
        "last_pos": attn["last_pos"],
        "tokens": tokens,
        "attn": attn,
        "idx": idx,
    }


def scan_target_layout(path):
    """Scan a huge (e.g. 142 GiB) .state file in O(1) seeks without reading bulk tensors."""
    file_size = os.path.getsize(path)
    with open(path, "rb") as fin:
        magic, version, n_tokens = struct.unpack("<III", read_exact(fin, 12))
        tokens_off = 12
        fin.seek(tokens_off + n_tokens * 4)

        def scan_kv(has_v, compact_idx_ok=False):
            n_stream, cell_count = struct.unpack("<II", read_exact(fin, 8))
            assert n_stream == 1 and cell_count == n_tokens, f"Mismatch {n_stream}, {cell_count} vs {n_tokens}"
            meta_off = fin.tell()
            # Verify first and last meta entries have n_seq == 1 (24 bytes/cell)
            p0, ns0, _, _, _ = struct.unpack("<iIiii", read_exact(fin, 20))
            assert p0 == 0 and ns0 == 1, f"Expected first cell pos=0 n_seq=1, got {p0}, {ns0}"
            fin.seek(meta_off + (cell_count - 1) * 24)
            pl, nsl, _, _, _ = struct.unpack("<iIiii", read_exact(fin, 20))
            assert pl == cell_count - 1 and nsl == 1, f"Expected last cell pos={cell_count-1} n_seq=1, got {pl}, {nsl}"
            fin.seek(meta_off + cell_count * 24)

            v_trans, n_layer, n_rot_k, n_rot_v = struct.unpack("<IIII", read_exact(fin, 16))
            assert v_trans == 0
            # Detect compact pooled-only indexer K layout (Patch 0037): kr == 136 (half_row), (cell_count/4 + 4096) rows/layer
            sec_start = fin.tell()
            compact_mode = False
            if compact_idx_ok and n_layer > 0:
                kt0, kr0 = struct.unpack("<iQ", read_exact(fin, 12))
                fin.seek(sec_start)
                compact_end = sec_start + n_layer * (12 + ((cell_count // 4) + 4096) * kr0)
                if compact_end == file_size:
                    compact_mode = True
            k_layers = []
            for _ in range(n_layer):
                kt, kr = struct.unpack("<iQ", read_exact(fin, 12))
                off = fin.tell()
                if compact_mode:
                    fin.seek(off + ((cell_count // 4) + 4096) * kr)
                else:
                    fin.seek(off + cell_count * kr)
                k_layers.append((kt, kr, off))
            v_layers = []
            if has_v:
                for _ in range(n_layer):
                    vt, vr = struct.unpack("<iQ", read_exact(fin, 12))
                    off = fin.tell()
                    fin.seek(off + cell_count * vr)
                    v_layers.append((vt, vr, off))
            return {"n_layer": n_layer, "k_layers": k_layers, "v_layers": v_layers, "compact_idx": compact_mode}

        attn = scan_kv(has_v=True)
        recr_start = fin.tell()
        cell_count_r, = struct.unpack("<I", read_exact(fin, 4))
        assert cell_count_r == 1
        marker = struct.pack("<IIiI", 1, n_tokens, 0, 1)
        # mem_recr is ~76.7 MB; search up to 160 MB window
        probe = fin.read(160 * 1024 * 1024)
        idx_rel = probe.find(marker)
        assert idx_rel > 0, f"Cannot locate mem_idx marker in {path}"
        fin.seek(recr_start + 4 + idx_rel)
        idx = scan_kv(has_v=False, compact_idx_ok=True)
        assert fin.tell() == file_size, f"Target EOF mismatch: {fin.tell()} != {file_size}"

    return {
        "file_size": file_size,
        "n_tokens": n_tokens,
        "tokens_off": tokens_off,
        "attn": attn,
        "idx": idx,
    }


def apply_splice(target_path, needle_paths, backup_dir):
    os.makedirs(backup_dir, exist_ok=True)
    layout = scan_target_layout(target_path)
    fd = os.open(target_path, os.O_RDWR)
    try:
        for np in needle_paths:
            nd = parse_small_state(np)
            pos = nd["first_pos"]
            m = nd["n_tokens"]
            assert pos % 4 == 0 and m % 4 == 0, f"Unaligned needle pos={pos} m={m}"
            assert pos + m <= layout["n_tokens"], f"Out of bounds: {pos}+{m} > {layout['n_tokens']}"
            assert nd["attn"]["n_layer"] == layout["attn"]["n_layer"]
            assert nd["idx"]["n_layer"] == layout["idx"]["n_layer"]

            # Build list of (offset, new_bytes) patches
            writes = [(layout["tokens_off"] + pos * 4, nd["tokens"])]
            for li, ((nkt, nkr, nkd), (tkt, tkr, toff)) in enumerate(zip(nd["attn"]["k_layers"], layout["attn"]["k_layers"])):
                assert (nkt, nkr) == (tkt, tkr), f"attn K layer {li} mismatch: {(nkt,nkr)} vs {(tkt,tkr)}"
                writes.append((toff + pos * tkr, nkd))
            for li, ((nvt, nvr, nvd), (tvt, tvr, toff)) in enumerate(zip(nd["attn"]["v_layers"], layout["attn"]["v_layers"])):
                assert (nvt, nvr) == (tvt, tvr), f"attn V layer {li} mismatch: {(nvt,nvr)} vs {(tvt,tvr)}"
                writes.append((toff + pos * tvr, nvd))
            for li, ((nkt, nkr, nkd), (tkt, tkr, toff)) in enumerate(zip(nd["idx"]["k_layers"], layout["idx"]["k_layers"])):
                if layout["idx"].get("compact_idx", False) and nkt == tkt and nkr == 2 * tkr:
                    # Extract pooled rows (second half of every c % 4 == 3 row) for --compact-idx targets (Patch 0038)
                    pooled = bytearray()
                    for c in range(3, m, 4):
                        off_c = c * nkr + tkr
                        pooled.extend(nkd[off_c : off_c + tkr])
                    writes.append((toff + (pos // 4) * tkr, bytes(pooled)))
                else:
                    assert (nkt, nkr) == (tkt, tkr), f"idx K layer {li} mismatch: {(nkt,nkr)} vs {(tkt,tkr)}"
                    writes.append((toff + pos * tkr, nkd))

            # Save original bytes once (never overwrite an existing original backup!)
            bak_path = os.path.join(backup_dir, f"orig_pos_{pos:09d}_len_{m}.bin")
            if not os.path.exists(bak_path):
                with open(bak_path, "wb") as bf:
                    bf.write(struct.pack("<I", len(writes)))
                    for off, data in writes:
                        orig = os.pread(fd, len(data), off)
                        assert len(orig) == len(data)
                        bf.write(struct.pack("<QQ", off, len(orig)))
                        bf.write(orig)
                print(f"[splice] Backed up original {m} toks @ pos={pos} -> {bak_path}")

            total_b = 0
            for off, data in writes:
                nw = os.pwrite(fd, data, off)
                assert nw == len(data)
                total_b += nw
            print(f"[splice] Spliced {np} ({m} toks @ exact global pos={pos:,}..{pos+m-1:,}, {total_b:,} B) into {target_path}")
        os.fsync(fd)
    finally:
        os.close(fd)


def restore_backups(target_path, backup_dir):
    if not os.path.isdir(backup_dir):
        print(f"[restore] No backup dir {backup_dir}, nothing to do.")
        return
    baks = sorted(f for f in os.listdir(backup_dir) if f.startswith("orig_pos_") and f.endswith(".bin"))
    if not baks:
        print(f"[restore] No backup files in {backup_dir}.")
        return
    fd = os.open(target_path, os.O_RDWR)
    try:
        for fn in baks:
            bp = os.path.join(backup_dir, fn)
            with open(bp, "rb") as bf:
                count, = struct.unpack("<I", read_exact(bf, 4))
                total_b = 0
                for _ in range(count):
                    off, sz = struct.unpack("<QQ", read_exact(bf, 16))
                    orig = read_exact(bf, sz)
                    nw = os.pwrite(fd, orig, off)
                    assert nw == sz
                    total_b += nw
            print(f"[restore] Restored {fn} ({count} chunks, {total_b:,} B) into {target_path}")
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True, help="Path to huge target .state file")
    ap.add_argument("--backup-dir", required=True, help="Directory for original slice backups")
    ap.add_argument("--splice", nargs="*", help="Mini-needle .state files to splice in-place")
    ap.add_argument("--restore", action="store_true", help="Restore all backed-up slices bit-for-bit")
    args = ap.parse_args()

    if args.restore:
        restore_backups(args.target, args.backup_dir)
    if args.splice:
        apply_splice(args.target, args.splice, args.backup_dir)


if __name__ == "__main__":
    main()
