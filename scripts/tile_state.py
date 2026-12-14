#!/usr/bin/env python3
"""
Stream-tiles a real 4K llama_state_seq_save_file (.state) from qwen4exp (hybrid_idx:
mem_attn + mem_recr + mem_idx) up to 1M / 2M / 4M+ tokens, keeping pos [0..keep-1]
(containing the real needle) verbatim and tiling real filler blocks [keep..N_seed-1]
on exact kpool=4 boundaries with 8 MiB streaming I/O.
"""
import argparse
import os
import struct
import sys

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
    # Build an ~8 MiB super-tile for fast sequential writes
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
    # Meta: per cell (pos:i32, n_seq_id:u32, ext:{x:i32,y:i32,tok:i32}, seq_ids:i32[n_seq_id])
    # qwen4exp has ple_n_heads > 0 => has_cell_ext() == true (12 bytes ext per cell!)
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

def write_kv_section(fout, sec, keep_cells, target_cells):
    fout.write(struct.pack("<II", sec["n_stream"], target_cells))
    exts = [e[1] for e in sec["meta_entries"]]
    tile_len = len(exts) - keep_cells
    # Stream meta in 64K-cell batches: (pos:i32, n_seq_id=1:u32, x:i32, y:i32, tok:i32, seq_id=0:i32) = 24 B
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
        fout.write(struct.pack("<iQ", k_type, k_row))
        write_tiled_rows(fout, k_data[: keep_cells * k_row], k_data[keep_cells * k_row :], k_row, keep_cells, target_cells)
    for v_type, v_row, v_data in sec["v_layers"]:
        fout.write(struct.pack("<iQ", v_type, v_row))
        write_tiled_rows(fout, v_data[: keep_cells * v_row], v_data[keep_cells * v_row :], v_row, keep_cells, target_cells)

def parse_recr_section(fin, n_tokens, file_size):
    start = fin.tell()
    cell_count, = struct.unpack("<I", read_exact(fin, 4))
    assert cell_count == 1, f"Expected recr cell_count=1, got {cell_count}"
    pos_off = 4  # immediately after cell_count:u32 is cell.pos:i32
    # Locate the mem_idx suffix by its exact header: n_stream=1, cell_count=n_tokens, pos=0, n_seq_id=1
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

    print(f"Parsed seed {args.inp}: n_tokens={n_tokens}, attn_cells={attn['cell_count']}, idx_cells={idx['cell_count']}, recr={len(recr_raw)} B")
    assert attn["cell_count"] == n_tokens and idx["cell_count"] == n_tokens
    assert args.keep < n_tokens and args.target > args.keep

    # Patch recr cell pos to target - 1
    struct.pack_into("<i", recr_raw, recr_pos_off, args.target - 1)

    with open(args.out, "wb") as fout:
        fout.write(struct.pack("<III", magic, version, args.target))
        write_tiled_rows(fout, tokens[: args.keep * 4], tokens[args.keep * 4 :], 4, args.keep, args.target)
        write_kv_section(fout, attn, args.keep, args.target)
        fout.write(recr_raw)
        write_kv_section(fout, idx, args.keep, args.target)

    out_gb = os.path.getsize(args.out) / (1024 ** 3)
    print(f"Wrote {args.out}: target={args.target} tokens ({out_gb:.2f} GiB)")

if __name__ == "__main__":
    main()
