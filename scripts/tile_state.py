#!/usr/bin/env python3
"""
Stream-tiles a real 4K llama_state_seq_save_file (.state) from qwen4exp (hybrid_idx:
mem_attn + mem_recr + mem_idx) up to 1M / 2M / 28M / 33.55M+ tokens, keeping pos [0..keep-1]
(containing the real needle) verbatim and tiling real filler blocks [keep..N_seed-1]
on exact kpool=4 boundaries with 8 MiB streaming I/O.

With --compact-idx (Patch 0037): writes only the (target/4) pooled indexer K rows
(half_row bytes each) + trailing 4096 raw ring rows, cutting indexer disk size 8x
so 33.55M (32x native!) fits in 192 GiB on disk and loads in ~25s!
"""
import argparse
import os
import struct

COMPACT_RAW_RING = 4096

def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise EOFError(f"Expected {n} bytes, got {len(b)}")
    return b

def write_tiled_rows(fout, buf_keep, buf_tile, row_bytes, keep_cells, target_cells):
    fout.write(buf_keep)
    rem = target_cells - keep_cells
    tile_cells = len(buf_tile) // row_bytes
    assert len(buf_tile) == tile_cells * row_bytes
    reps_per_chunk = max(1, (8 * 1024 * 1024) // max(1, len(buf_tile)))
    chunk_cells = tile_cells * reps_per_chunk
    chunk_bytes = buf_tile * reps_per_chunk
    while rem >= chunk_cells:
        fout.write(chunk_bytes)
        rem -= chunk_cells
    while rem >= tile_cells:
        fout.write(buf_tile)
        rem -= tile_cells
    if rem > 0:
        fout.write(buf_tile[: rem * row_bytes])

def parse_kv_section(fin, has_v):
    n_stream, = struct.unpack("<I", read_exact(fin, 4))
    assert n_stream == 1, f"Expected n_stream=1, got {n_stream}"
    cell_count, = struct.unpack("<I", read_exact(fin, 4))
    meta_entries = []
    for _ in range(cell_count):
        pos, n_seq, ex, ey, etok = struct.unpack("<iIiii", read_exact(fin, 20))
        seq_ids = struct.unpack(f"<{n_seq}i", read_exact(fin, 4 * n_seq))
        meta_entries.append((pos, (ex, ey, etok), seq_ids))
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
        "meta_entries": meta_entries,
        "header": (v_trans, n_layer, n_rot_k, n_rot_v),
        "k_layers": k_layers,
        "v_layers": v_layers,
    }

def write_kv_section(fout, sec, keep_cells, target_cells, compact_idx=False):
    fout.write(struct.pack("<II", sec["n_stream"], target_cells))
    exts = [e[1] for e in sec["meta_entries"]]
    tile_len = len(exts) - keep_cells
    batch = 65536
    p = 0
    while p < target_cells:
        n = min(batch, target_cells - p)
        arr = bytearray(n * 24)
        for i in range(n):
            idx = p + i
            ex, ey, etok = exts[idx] if idx < keep_cells else exts[keep_cells + ((idx - keep_cells) % tile_len)]
            struct.pack_into("<iIiiii", arr, i * 24, idx, 1, ex, ey, etok, 0)
        fout.write(arr)
        p += n
    fout.write(struct.pack("<IIII", *sec["header"]))
    for k_type, k_row, k_data in sec["k_layers"]:
        if compact_idx:
            assert k_row % 2 == 0 and keep_cells % 4 == 0 and target_cells % 4 == 0
            half_row = k_row // 2
            n_src = sec["cell_count"]
            assert (n_src - keep_cells) % 4 == 0
            # Extract pooled rows (second half of every c % 4 == 3 row)
            keep_pools = bytearray()
            for c in range(3, keep_cells, 4):
                off = c * k_row + half_row
                keep_pools.extend(k_data[off : off + half_row])
            tile_pools = bytearray()
            for c in range(keep_cells + 3, n_src, 4):
                off = c * k_row + half_row
                tile_pools.extend(k_data[off : off + half_row])
            fout.write(struct.pack("<iQ", k_type, half_row))
            write_tiled_rows(fout, bytes(keep_pools), bytes(tile_pools), half_row, keep_cells // 4, target_cells // 4)
            # Trailing COMPACT_RAW_RING raw rows matching (c & 4095) at target_cells
            raw_ring = bytearray(COMPACT_RAW_RING * half_row)
            start_c = max(0, target_cells - COMPACT_RAW_RING)
            for c in range(start_c, target_cells):
                src_c = c if c < keep_cells else keep_cells + ((c - keep_cells) % (n_src - keep_cells))
                src_off = src_c * k_row
                dst_off = (c & (COMPACT_RAW_RING - 1)) * half_row
                raw_ring[dst_off : dst_off + half_row] = k_data[src_off : src_off + half_row]
            fout.write(raw_ring)
        else:
            fout.write(struct.pack("<iQ", k_type, k_row))
            write_tiled_rows(fout, k_data[: keep_cells * k_row], k_data[keep_cells * k_row :], k_row, keep_cells, target_cells)
    for v_type, v_row, v_data in sec["v_layers"]:
        fout.write(struct.pack("<iQ", v_type, v_row))
        write_tiled_rows(fout, v_data[: keep_cells * v_row], v_data[keep_cells * v_row :], v_row, keep_cells, target_cells)

def parse_recr_section(fin, n_tokens, file_size):
    start = fin.tell()
    cell_count, = struct.unpack("<I", read_exact(fin, 4))
    assert cell_count == 1, f"Expected recr cell_count=1, got {cell_count}"
    pos_off = 4
    marker = struct.pack("<IIiI", 1, n_tokens, 0, 1)
    rest = fin.read(file_size - start - 4)
    idx_rel = rest.find(marker)
    assert idx_rel > 0, "Could not locate mem_idx section after mem_recr"
    recr_len = 4 + idx_rel
    fin.seek(start)
    raw = bytearray(read_exact(fin, recr_len))
    return raw, pos_off

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--target", type=int, required=True, help="Target depth in tokens (multiple of 4)")
    ap.add_argument("--keep", type=int, default=512, help="Prefix tokens to keep verbatim (multiple of 4)")
    ap.add_argument("--compact-idx", action="store_true", help="Write 8x smaller compact pooled-only indexer K (Patch 0037)")
    args = ap.parse_args()

    assert args.target % 4 == 0 and args.keep % 4 == 0
    file_size = os.path.getsize(args.inp)
    with open(args.inp, "rb") as fin:
        magic, version, n_tokens = struct.unpack("<III", read_exact(fin, 12))
        tokens = read_exact(fin, n_tokens * 4)
        attn = parse_kv_section(fin, has_v=True)
        recr_raw, recr_pos_off = parse_recr_section(fin, n_tokens, file_size)
        idx = parse_kv_section(fin, has_v=False)
        pos_end = fin.tell()
        assert pos_end == file_size, f"Trailing bytes: parsed {pos_end} != file_size {file_size}"

    print(f"Parsed seed {args.inp}: n_tokens={n_tokens}, attn_cells={attn['cell_count']}, idx_cells={idx['cell_count']}, recr={len(recr_raw)} B, compact_idx={args.compact_idx}")
    assert attn["cell_count"] == n_tokens and idx["cell_count"] == n_tokens
    assert args.keep < n_tokens and args.target > args.keep

    struct.pack_into("<i", recr_raw, recr_pos_off, args.target - 1)

    with open(args.out, "wb") as fout:
        fout.write(struct.pack("<III", magic, version, args.target))
        write_tiled_rows(fout, tokens[: args.keep * 4], tokens[args.keep * 4 :], 4, args.keep, args.target)
        write_kv_section(fout, attn, args.keep, args.target, compact_idx=False)
        fout.write(recr_raw)
        write_kv_section(fout, idx, args.keep, args.target, compact_idx=args.compact_idx)

    out_gb = os.path.getsize(args.out) / (1024 ** 3)
    print(f"Wrote {args.out}: target={args.target} tokens ({out_gb:.2f} GiB)")

if __name__ == "__main__":
    main()
