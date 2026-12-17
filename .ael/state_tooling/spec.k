"""State Tooling subsystem specification.

Models multi-million-token qwen4exp .state tiling, high-entropy 32K chunk
stitching, and O(1) surgical in-place pwrite needle splicing with backups.
"""
import ael
import ael.impl
import ael.ref

# =============================================================================
# STATES & CONFIGS
# =============================================================================

ael.State(ref.component("state_tooling"), "qwen4_state_file") {
    title = "Qwen4 hybrid_idx .state file"
    statement = "Durable binary file storing tokens, mem_attn K/V, mem_recr GDN state, and full or 8x compact pooled mem_idx."
    form = "store"
    persistence = "disk"
    access = "shared_read"
    concurrency = "single_owner"
    consistency = "Atomic per-section rewrite for tiling/stitching; fsync-backed pwrite slices with backup for splicing."
    phases = ["pristine", "spliced"]
    transitions = [
        ael.Transition {
            from = "pristine"
            to = "spliced"
            via = [ref.component("state_tooling").operation("apply_splice")]
            condition = "Original slice backup orig_pos_*.bin is written and kpool=4 alignment checks pass."
        }
        ael.Transition {
            from = "spliced"
            to = "pristine"
            via = [ref.component("state_tooling").operation("restore_backups")]
            condition = "All orig_pos_*.bin backup files are replayed via pwrite and fsynced."
        }
    ]
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.State(ref.component("state_tooling"), "splice_backup_store") {
    title = "Immutable splice backup directory"
    statement = "Write-once orig_pos_<pos>_len_<m>.bin slice snapshots preserving original target bytes before any in-place pwrite."
    form = "store"
    persistence = "disk"
    access = "owner_only"
    concurrency = "single_owner"
    consistency = "Write-once per (pos, len); never overwritten on repeated splices so original state survives retries."
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.State(ref.component("state_tooling"), "chunk_shard_spool") {
    title = "Streaming 32K chunk shard spool"
    statement = "Temporary directory holding manifest.json and append-only per-layer binary shards accumulated across 32K prefill chunks."
    form = "log"
    persistence = "disk"
    access = "owner_only"
    concurrency = "single_owner"
    phases = ["ingesting", "finalized"]
    transitions = [
        ael.Transition {
            from = "ingesting"
            to = "finalized"
            via = [ref.component("state_tooling").operation("finalize_state")]
            condition = "All sequential chunks are ingested and concatenated into final .state (optionally unlinking shards)."
        }
    ]
}

ael.Config(ref.component("state_tooling"), "compact_idx_layout") {
    title = "Compact pooled indexer disk layout"
    statement = "Selects whether mem_idx writes full per-token rows or 8x smaller pooled-only rows plus a 4096-row raw ring."
    set_at = "boot"
    values = ["full", "compact"]
    default = "full"
}

# =============================================================================
# OPERATIONS
# =============================================================================

ael.Operation(ref.component("state_tooling"), "tile_state") {
    title = "Stream-tile seed .state file"
    statement = "Expands a 4K seed .state to multi-million token depth on kpool=4 boundaries with optional 8x compact pooled mem_idx."
    description = "Preserves prefix [0..keep-1] verbatim, tiles [keep..n_tokens-1] in 8 MiB chunks, and updates mem_recr cell.pos to target-1. Retains seed-position RoPE; use tile_state_rope.cpp for exact YaRN filler rotation."
    interface = ref.interface("llama_state_format")
    effects = ["io", "allocates"]
    reads = [ref.component("state_tooling").state("qwen4_state_file")]
    writes = [ref.component("state_tooling").state("qwen4_state_file")]
    pre = ["target and keep are multiples of 4, keep < n_tokens < target, and seed has n_stream == 1 and v_trans == 0."]
    post = ["Output .state has exact target cell count and updated mem_recr pos; compact mode writes target/4 pooled rows plus 4096 raw ring rows."]
    errors = {
        eof_or_alignment = "Aborts via EOFError or AssertionError before completing output; caller must discard partial output file."
        missing_idx_marker = "Raises AssertionError if mem_idx marker cannot be located after mem_recr."
    }
    satisfies = [ref.requirement("extreme_state_construction")]
}

ael.Operation(ref.component("state_tooling"), "make_corpus") {
    title = "Build unique real-code corpus"
    statement = "Walks real source trees without repetition and injects five AUDIT-BEACON needles at 0.5/25/50/75/95% byte positions."
    effects = ["io", "allocates"]
    pre = ["At least one root directory contains eligible source files between 256 B and 2 MiB."]
    post = ["Writes UTF-8 corpus file with five newline-aligned AUDIT-BEACON records."]
    errors = {
        empty_source_pool = "Raises RuntimeError if no eligible source files exist under roots."
    }
    satisfies = [ref.requirement("extreme_state_construction")]
}

ael.Operation(ref.component("state_tooling"), "ingest_chunk") {
    title = "Ingest 32K prefill chunk .state"
    statement = "Validates contiguous chunk positions, appends per-layer binary shards and manifest.json, and unlinks the temporary chunk file."
    interface = ref.interface("llama_state_format")
    effects = ["io", "allocates"]
    writes = [ref.component("state_tooling").state("chunk_shard_spool")]
    pre = ["Chunk 0 initializes manifest.json; subsequent chunks satisfy first_pos == manifest.last_pos + 1."]
    post = ["Per-layer shards and recr_last.bin advance atomically in order and source chunk_path is unlinked."]
    errors = {
        non_contiguous_chunk = "Raises AssertionError before appending shards if first_pos != last_pos + 1; chunk_path remains intact."
        partial_append_crash = "A crash mid-append leaves shards out of sync with manifest.json; operator must restart chunk spool from chunk 0."
    }
    satisfies = [ref.requirement("extreme_state_construction")]
}

ael.Operation(ref.component("state_tooling"), "finalize_state") {
    title = "Finalize stitched .state file"
    statement = "Concatenates token, mem_attn, mem_recr (with optional rs_replay seed override), and mem_idx shards into a valid .state file."
    interface = ref.interface("llama_state_format")
    effects = ["io"]
    reads = [ref.component("state_tooling").state("chunk_shard_spool")]
    writes = [ref.component("state_tooling").state("qwen4_state_file"), ref.component("state_tooling").state("chunk_shard_spool")]
    pre = ["shard_dir contains a consistent manifest.json and all referenced layer shard files."]
    post = ["Writes complete stitched .state file and removes shard_dir when --delete-shards is enabled."]
    errors = {
        missing_shard = "Raises FileNotFoundError and leaves partial output file; omit --delete-shards if retryability is required."
    }
    satisfies = [ref.requirement("extreme_state_construction")]
}

ael.Operation(ref.component("state_tooling"), "patch_state_recr") {
    title = "Patch mem_recr for rs_replay"
    statement = "Replaces only the mem_recr section of an existing multi-GB .state file using an rs_replay-compatible seed without loading mem_attn."
    interface = ref.interface("llama_state_format")
    effects = ["io"]
    reads = [ref.component("state_tooling").state("qwen4_state_file")]
    writes = [ref.component("state_tooling").state("qwen4_state_file")]
    post = ["Copies prefix and mem_idx in 16 MiB streams around the patched mem_recr with cell.pos = n_tokens - 1."]
    errors = {
        missing_idx_marker = "Raises AssertionError if mem_idx marker is not found within 256 MiB after recr_start."
    }
    satisfies = [ref.requirement("extreme_state_construction")]
}

ael.Operation(ref.component("state_tooling"), "scan_target_layout") {
    title = "Scan target .state offsets in O(1)"
    statement = "Seeks across headers to discover mem_attn, mem_recr, and full or compact mem_idx layer byte offsets without reading bulk tensors."
    interface = ref.interface("llama_state_format")
    effects = ["io"]
    reads = [ref.component("state_tooling").state("qwen4_state_file")]
    post = ["Returns exact file_size, n_tokens, layer byte offsets, and auto-detected compact_idx boolean verified against EOF."]
    errors = {
        layout_mismatch = "Raises AssertionError on non-unit n_stream, non-zero v_trans, non-contiguous pos, or EOF mismatch."
    }
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.Operation(ref.component("state_tooling"), "apply_splice") {
    title = "Splice mini-needles in-place with backup"
    statement = "Saves original bytes once to backup_dir, pwrites kpool=4-aligned mini-needle tokens and KV/idx slices, and fsyncs the target .state."
    interface = ref.interface("llama_state_format")
    calls = [ref.component("state_tooling").operation("scan_target_layout")]
    effects = ["io", "blocking"]
    reads = [ref.component("state_tooling").state("qwen4_state_file")]
    writes = [ref.component("state_tooling").state("splice_backup_store"), ref.component("state_tooling").state("qwen4_state_file")]
    pre = ["Every mini-needle has first_pos % 4 == 0, n_tokens % 4 == 0, matching layer count/types, and fits inside target n_tokens."]
    post = ["Original byte slices exist in backup_dir and spliced bytes are fsynced into target_path; compact_idx targets receive pooled c%4==3 rows."]
    errors = {
        validation_mismatch = "Fails before any pwrite on alignment, bounds, or layer-type mismatch, leaving target_path unchanged."
        mid_splice_io_error = "A write failure after backup creation leaves partial needle bytes on disk; invoke restore_backups to recover bit-exact original state."
    }
    satisfies = [ref.requirement("extreme_state_construction")]
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.Operation(ref.component("state_tooling"), "restore_backups") {
    title = "Restore spliced slices bit-for-bit"
    statement = "Replays every orig_pos_*.bin backup chunk via pwrite and fsync to restore the target .state file bit-identically."
    interface = ref.interface("llama_state_format")
    effects = ["io", "blocking"]
    reads = [ref.component("state_tooling").state("splice_backup_store")]
    writes = [ref.component("state_tooling").state("qwen4_state_file")]
    post = ["All recorded offset-length slices are restored and fsynced; safe to retry idempotently."]
    errors = {
        truncated_backup = "Raises EOFError or AssertionError if a backup file is truncated; target may be partially restored."
    }
    preserves = [ref.invariant("reversible_state_splicing")]
}

# =============================================================================
# IMPLEMENTATION BINDINGS
# =============================================================================

impl.Bind(ref.component("state_tooling")) {
    owns = [
        impl.glob("scripts/tile_state.py", purpose = "Legacy byte-copy .state stream tiler with --compact-idx support.")
        impl.glob("scripts/stitch_high_entropy_state.py", purpose = "100% unique real-codebase corpus builder and 32K chunk .state stitcher.")
        impl.glob("scripts/splice_fable_eval.py", purpose = "O(1) reversible pwrite .state needle splicer and backup restorer.")
    ]
    code = [
        impl.file("scripts/tile_state_rope.cpp", purpose = "Multithreaded exact YaRN + H_256 FWHT .state tiler eliminating seed-RoPE aliasing at 0.000 ms/step decode overhead.")
        impl.file("scripts/eval_heldout_suite.cpp", purpose = "Warm-prefix contextual prebaker and 0.002s pwrite splice/restore harness for isolated NIAH20 and Two-Hop5.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("tile_state")) {
    code = [
        impl.symbol("main", file = "scripts/tile_state.py", purpose = "CLI entrypoint orchestrating seed parsing, recr pos update, and tiled streaming writes.")
        impl.symbol("write_kv_section", file = "scripts/tile_state.py", purpose = "Writes full or 8x compact pooled indexer K layers plus 4096-row raw ring.")
        impl.symbol("write_tiled_rows", file = "scripts/tile_state.py", purpose = "Streams verbatim prefix and 8 MiB tiled filler chunks.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("make_corpus")) {
    code = [
        impl.symbol("make_corpus", file = "scripts/stitch_high_entropy_state.py", purpose = "Builds unique source corpus and splices 5 AUDIT-BEACON needles.")
        impl.symbol("collect_unique_source_files", file = "scripts/stitch_high_entropy_state.py", purpose = "Deduplicates source files by realpath and filters size/extension bounds.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("ingest_chunk")) {
    code = [
        impl.symbol("ingest_chunk", file = "scripts/stitch_high_entropy_state.py", purpose = "Verifies contiguous chunk positions, appends layer shards, updates manifest.json, and unlinks chunk.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("finalize_state")) {
    code = [
        impl.symbol("finalize_state", file = "scripts/stitch_high_entropy_state.py", purpose = "Concatenates binary shards into a valid .state with optional rs_replay recr override.")
        impl.symbol("extract_recr_from_seed", file = "scripts/stitch_high_entropy_state.py", purpose = "Extracts rs_replay-compatible mem_recr and patches cell.pos.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("patch_state_recr")) {
    code = [
        impl.symbol("patch_state_recr", file = "scripts/stitch_high_entropy_state.py", purpose = "Streaming mem_recr replacement without loading bulk mem_attn into RAM.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("scan_target_layout")) {
    code = [
        impl.symbol("scan_target_layout", file = "scripts/splice_fable_eval.py", purpose = "O(1) seek layout scanner with automatic Patch 0037 compact_idx EOF detection.")
    ]
}

impl.Bind(ref.component("state_tooling").operation("apply_splice")) {
    code = [
        impl.symbol("apply_splice", file = "scripts/splice_fable_eval.py", purpose = "Write-once backup capture followed by aligned pwrite and fsync of mini-needle slices.")
        impl.symbol("parse_small_state", file = "scripts/splice_fable_eval.py", purpose = "Parses mini-needle .state files and validates contiguous global positions.")
    ]
    unverified = [
        impl.Gap {
            reason = "No automated CI test performs an apply_splice + restore_backups round-trip on a fixture .state to catch offset drift or partial-write regressions."
        }
    ]
}

impl.Bind(ref.component("state_tooling").operation("restore_backups")) {
    code = [
        impl.symbol("restore_backups", file = "scripts/splice_fable_eval.py", purpose = "Replays orig_pos_*.bin backup chunks via pwrite and fsync.")
    ]
}

impl.Bind(ref.invariant("reversible_state_splicing")) {
    unverified = [
        impl.Gap {
            reason = "Backup-before-pwrite ordering and bit-exact restore are verified manually during A100/M3 Pro eval runs but have no automated unit test in CI."
        }
    ]
}
