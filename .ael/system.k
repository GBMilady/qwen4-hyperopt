"""System-level AEL specification for Qwen4-Hyperopt.

Models intent, top-level component boundaries, shared interfaces, cross-subsystem
workflows, and architectural reasoning for GBMilady/qwen4-hyperopt.
"""
import ael
import ael.impl
import ael.ref

# =============================================================================
# INTENT — Requirements, Constraints, Invariants, Measures
# =============================================================================

ael.Requirement("extreme_context_inference") {
    title = "Extreme-context QSA inference"
    statement = "The hyperopt stack serves exact long-context Qwen4 inference up to 33.55M tokens on A100-80GB and 16.78M tokens on M3 Pro."
    description = "Combines 8x compact pooled mem_idx, GPU CLOCK LRU cold-KV slab, read-only mmap state backing, and fused exact LIGHTNING_INDEXER + TOP_K."
    bounds = [
        ael.Bound {
            measure = ref.measure("a100_max_context")
            op = ">="
            limit = 33551947
            workload = "A100-SXM4-80GB 32x YaRN Q4_0 compact mmap lossless"
        }
        ael.Bound {
            measure = ref.measure("m3pro_max_context")
            op = ">="
            limit = 16777249
            workload = "Apple M3 Pro 36 GB 16x YaRN Q4_0 compact mmap lossless"
        }
    ]
}

ael.Requirement("lossless_speculative_decoding") {
    title = "Lossless DFlash2 speculative decoding"
    statement = "The engine accelerates Qwen4 decoding via DFlash2 drafting and 2-stage bit-plane LM head without altering greedy output tokens."
    description = "Delivers up to 427.31 t/s peak on A100-80GB and 82.59 t/s peak on M3 Pro while matching feature-off greedy baselines."
}

ael.Requirement("roofline_gguf_audit") {
    title = "GGUF byte and roofline audit"
    statement = "Engineers inspect any GGUF checkpoint to compute per-subsystem active bytes per token and theoretical memory-bandwidth decode ceilings."
}

ael.Requirement("reproducible_greedy_verification") {
    title = "Reproducible greedy equivalence verification"
    statement = "The benchmark runner records llama-bench throughput and deterministic SHA-256 greedy outputs across canonical prompts for every experiment."
}

ael.Requirement("extreme_state_construction") {
    title = "Multi-million state construction and splicing"
    statement = "State tooling builds multi-million-token qwen4exp .state artifacts and plants reversible multi-hop needles without full-file rewrites."
    description = "Covers legacy byte-copy tiling, exact YaRN FWHT tiling, 100% unique 32K-chunk real-codebase stitching, and O(1) pwrite needle splicing."
}

ael.Requirement("morse_cvsa_retrieval_diagnostics") {
    title = "Morse-MAD shielding and CVSA diagnostics"
    statement = "Offline retrieval tools verify disjoint Morse-MAD peak shielding, 16-pt IG per-head bonus calibration, and CVSA hit-vs-miss coverage separation."
    bounds = [
        ael.Bound {
            measure = ref.measure("ig_completeness_error")
            op = "<"
            limit = 0.000001
            workload = "16-point midpoint IG completeness audit on 4-head traces"
        }
        ael.Bound {
            measure = ref.measure("cvsa_separation_auroc")
            op = ">="
            limit = 0.90
            workload = "Offline plateau-crowding hit-vs-miss replay benchmark"
        }
    ]
}

ael.Requirement("pr_hygiene_and_proof_gate") {
    title = "Automated PR hygiene and proof gate"
    statement = "CI verifies patch formatting, zero-sorry Lean 4 proofs with standard axioms, strict RFC-8259 receipt JSONs, and zero local path leaks."
}

ael.Requirement("remote_a100_live_monitoring") {
    title = "Live Colab A100 telemetry monitoring"
    statement = "Operators monitor remote Colab A100 GPU telemetry, truncation-safe token streams, and historical gauntlet runs over one persistent SSH pipe."
}

ael.Constraint("zero_ssd_wear") {
    title = "Zero SSD write wear"
    statement = "Cold-KV inference over multi-million-token states must perform zero bytes of SSD writes during decoding."
    category = "resource"
    scope = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    bounds = [
        ael.Bound {
            measure = ref.measure("ssd_write_bytes")
            op = "=="
            limit = 0
            workload = "LLAMA_QSA_COLD_MMAP_STATE=1 read-only mmap decode"
        }
    ]
}

ael.Constraint("zero_extra_weight_quantization") {
    title = "Zero further weight quantization"
    statement = "All optimizations preserve target Q4_K_M MoE, Q8_0 dense, and BF16 HyperConnection weights without additional lossy quantization."
    category = "policy"
    scope = [ref.component("patch_overlay"), ref.component("benchmark_roofline")]
}

ael.Constraint("m3pro_iogpu_wired_ceiling") {
    title = "Apple M3 Pro IOGPU wired limit"
    statement = "Metal allocations on a 36 GB Apple M3 Pro must remain below macOS's 27 GiB IOGPU wired memory ceiling."
    category = "platform"
    scope = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    bounds = [
        ael.Bound {
            measure = ref.measure("m3pro_gpu_memory_gib")
            op = "<="
            limit = 27.0
            workload = "16.78M context Q4_0 compact_idx cold-QSA on 36 GB M3 Pro"
        }
    ]
}

ael.Constraint("clean_upstream_overlay") {
    title = "Clean upstream llama.cpp patch overlay"
    statement = "Upstream llama.cpp commit 03ab4fa remains unmodified outside sequentially numbered git patch files under patches/."
    category = "compatibility"
    scope = [ref.component("patch_overlay"), ref.component("ci_governance")]
}

ael.Constraint("zero_local_path_leaks") {
    title = "Zero local filesystem path leaks"
    statement = "PR-added or modified text files and receipt JSON payloads must never expose local user, home, or volume filesystem paths."
    category = "security"
    scope = [ref.component("ci_governance"), ref.component("retrieval_lab"), ref.component("benchmark_roofline")]
}

ael.Invariant("bitplane_exact_argmax") {
    title = "Exact bit-plane LM head argmax"
    statement = "Two-stage bit-plane Q8_0 LM head pruning always recovers the exact first-index greedy argmax including ties."
    category = "safety"
    scope = [ref.component("lean_formalization"), ref.component("patch_overlay"), ref.component("benchmark_roofline")]
    assumes = [ref.assumption("fp_rounding_absorbed_by_slack")]
}

ael.Invariant("fused_li_topk_exactness") {
    title = "Exact fused indexer top-k selection"
    statement = "In-register fused LIGHTNING_INDEXER plus TOP_K lower-bound pruning and lowest-kv_pos tie-breaking equal full-buffer exact top-k."
    category = "safety"
    scope = [ref.component("lean_formalization"), ref.component("patch_overlay")]
    assumes = [ref.assumption("fp_rounding_absorbed_by_slack"), ref.assumption("cuda_p0062_p0064_parity_pending_gpu")]
}

ael.Invariant("morse_shield_budget_conservation") {
    title = "Disjoint Morse-MAD budget conservation"
    statement = "Morse-MAD peak shielding preserves exact cardinality k, pairwise disjointness, valid index bounds, and positive affine score invariance."
    category = "safety"
    scope = [ref.component("lean_formalization"), ref.component("retrieval_lab"), ref.component("patch_overlay")]
    when = [
        ael.ConfigGate {
            config = ref.component("retrieval_lab").config("morse_shield_mode")
            any_of = ["enabled"]
        }
    ]
}

ael.Invariant("cvsa_coverage_contraction") {
    title = "CVSA coverage bounds and contraction"
    statement = "CVSA proxy coverage stays in (0, 1], increases monotonically under block addition, and upper-bounds sparse attention residual error."
    category = "safety"
    scope = [ref.component("lean_formalization"), ref.component("retrieval_lab")]
}

ael.Invariant("reversible_state_splicing") {
    title = "Reversible in-place .state splicing"
    statement = "In-place needle splicing writes an immutable original-slice backup before mutating kpool=4-aligned offsets so restoration is bit-exact."
    category = "consistency"
    scope = [ref.component("state_tooling")]
    assumes = [ref.assumption("single_stream_untransposed_state_layout")]
}

ael.Invariant("lean_zero_sorry_standard_axioms") {
    title = "Zero-sorry standard-axiom Lean proofs"
    statement = "Every Lean 4 module under formalization/ compiles with zero sorry, zero admit, zero custom axioms, and standard kernel axioms only."
    category = "safety"
    scope = [ref.component("lean_formalization"), ref.component("ci_governance")]
}

ael.Invariant("strict_receipt_json_integrity") {
    title = "Strict RFC-8259 receipt JSON integrity"
    statement = "Every validated receipt JSON rejects UTF-8 BOM, NaN/Inf, duplicate keys, missing schema keys, malformed git SHAs, and local path leaks."
    category = "security"
    scope = [ref.component("ci_governance"), ref.interface("receipt_json_schema")]
}

ael.Measure("a100_max_context") {
    title = "A100 verified lossless context depth"
    statement = "Maximum token depth verified with exact recall on a single NVIDIA A100-SXM4-80GB."
    scope = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    unit = "tokens"
}

ael.Measure("m3pro_max_context") {
    title = "M3 Pro verified lossless context depth"
    statement = "Maximum token depth verified with exact recall on a 36 GB Apple M3 Pro laptop."
    scope = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    unit = "tokens"
}

ael.Measure("ssd_write_bytes") {
    title = "Inference SSD bytes written"
    statement = "Total bytes written to local SSD storage during read-only mmap cold-KV decoding."
    scope = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    unit = "bytes"
}

ael.Measure("m3pro_gpu_memory_gib") {
    title = "M3 Pro Metal GPU memory footprint"
    statement = "Total Metal GPU working-set allocation on 36 GB Apple M3 Pro during extreme-context decode."
    scope = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    unit = "GiB"
}

ael.Measure("ig_completeness_error") {
    title = "Integrated Gradients completeness error"
    statement = "Absolute discrepancy between summed per-head 16-pt midpoint IG attributions and exact objective change F(1) - F(0)."
    scope = [ref.component("retrieval_lab")]
    unit = "abs_err"
}

ael.Measure("cvsa_separation_auroc") {
    title = "CVSA hit-vs-miss separation AUROC"
    statement = "Mann-Whitney ROC-AUC separating concentrated-needle hit steps from plateau-crowded miss steps using CVSA proxy coverage."
    scope = [ref.component("retrieval_lab")]
    unit = "auroc"
}

# =============================================================================
# ARCHITECTURE — Shared Interfaces & Top-Level Components
# =============================================================================

ael.Interface("llama_state_format") {
    title = "Qwen4 hybrid_idx .state binary format"
    statement = "Binary serialization contract for qwen4exp mem_attn, mem_recr, and full or 8x compact pooled mem_idx state files."
    mechanism = "format"
    compatibility = "Backward-compatible with upstream llama_state_seq_save_file; Patch 0037 adds --compact-idx layout detected by exact EOF size match."
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.Interface("receipt_json_schema") {
    title = "Strict RFC-8259 receipt JSON schema"
    statement = "Unified machine-readable JSON contract requiring schema_version, hex git_commit, execution_tier, and non-empty results with zero path leaks."
    mechanism = "format"
    compatibility = "Wave 2 receipt schema v1.0; legacy benchmarks/20261210_*.json files are exempted unless --strict-all-json is set."
    preserves = [ref.invariant("strict_receipt_json_integrity")]
}

ael.Interface("patch_overlay_contract") {
    title = "Sequential git patch overlay contract"
    statement = "Four-digit numbered git patch series (0001..0065) replaying cleanly via git am/apply over upstream llama.cpp commit 03ab4fa."
    mechanism = "format"
    compatibility = "Base pinned to upstream ggml-org/llama.cpp 03ab4fa on branch m3pro-hyperopt."
}

ael.Interface("li_env_control_surface") {
    title = "Opt-in QSA and indexer env surface"
    statement = "Environment-variable control plane enabling cold-KV mmap, compact_idx, Morse-MAD shielding, per-head LI_HEAD_BONUS, and CVSA telemetry."
    mechanism = "api"
    compatibility = "100% opt-in; unset variables preserve baseline behavior with zero performance overhead."
}

ael.Interface("colab_ssh_telemetry_wire") {
    title = "Bidirectional Colab SSH telemetry stream"
    statement = "Line-delimited marker protocol (__STAT__, __STAGE__, __WL__, __TOK__, __DETAIL_*) multiplexed with stdin FETCH commands over colab ssh."
    mechanism = "stream"
    delivery = "Best-effort ordered line stream with automatic reconnect and truncation-safe inode/size tailing."
}

ael.Component("patch_overlay") {
    title = "Llama.cpp hyperopt patch overlay"
    statement = "Owns the 0001..0065 git patch series and macOS/Linux build scripts that produce the patched Metal and CUDA engine."
    runtime = "git_patch_overlay_and_shell_builders"
    implements = [ref.interface("patch_overlay_contract"), ref.interface("li_env_control_surface")]
    forbids = [
        ael.Forbid(ref.component("mission_control")) {
            per = [ref.decision("clean_patch_overlay_over_fork_monorepo")]
            reason = "Patch overlay and builders must not depend on remote monitoring UI."
        }
        ael.Forbid(ref.component("state_tooling")) {
            per = [ref.decision("clean_patch_overlay_over_fork_monorepo")]
            reason = "Engine patch overlay must stay decoupled from offline .state manipulation scripts."
        }
    ]
    satisfies = [ref.requirement("extreme_context_inference"), ref.requirement("lossless_speculative_decoding")]
    preserves = [ref.invariant("bitplane_exact_argmax"), ref.invariant("fused_li_topk_exactness"), ref.invariant("morse_shield_budget_conservation")]
}

ael.Component("lean_formalization") {
    title = "Lean 4 exactness proof suite"
    statement = "Machine-checks 72 theorems (28 headline) proving bit-plane argmax, fused indexer top-k, Morse-MAD budget, and CVSA contraction invariants."
    runtime = "lean4_v4_36_0_core"
    forbids = [
        ael.Forbid(ref.component("llama_cpp_engine")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "Lean 4 proofs depend strictly on Lean core Init/Std with zero external runtime bindings."
        }
        ael.Forbid(ref.component("retrieval_lab")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "Formalization must remain self-contained and independent of Python scripts."
        }
        ael.Forbid(ref.component("state_tooling")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "Formalization must remain independent of state tooling."
        }
        ael.Forbid(ref.component("mission_control")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "Formalization must remain independent of interactive TUI code."
        }
    ]
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
    preserves = [
        ref.invariant("bitplane_exact_argmax")
        ref.invariant("fused_li_topk_exactness")
        ref.invariant("morse_shield_budget_conservation")
        ref.invariant("cvsa_coverage_contraction")
        ref.invariant("lean_zero_sorry_standard_axioms")
    ]
}

ael.Component("state_tooling") {
    title = "Extreme-context state tooling"
    statement = "Constructs, stitches, and surgically splices multi-million-token qwen4exp .state binary files with reversible backups."
    runtime = "python3_cli_and_cpp_tools"
    implements = [ref.interface("llama_state_format")]
    forbids = [
        ael.Forbid(ref.component("mission_control")) {
            per = [ref.decision("surgical_pwrite_splice_with_backup")]
            reason = "Offline binary .state tools must remain standalone CLI utilities without curses or SSH dependencies."
        }
    ]
    satisfies = [ref.requirement("extreme_state_construction")]
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.Component("retrieval_lab") {
    title = "Retrieval and indexer calibration lab"
    statement = "Runs offline Morse-MAD plateau-crowding replays, CVSA separation benchmarks, C++ parity checks, and 16-pt IG per-head calibration."
    runtime = "python3_numpy_cli"
    uses = [
        ael.Use(ref.component("llama_cpp_engine")) {
            purpose = "Optionally invokes compiled ggml-cpu Patch 0064 parity binary to verify bit-exact index-set and CVSA parity."
            via = [ref.interface("li_env_control_surface")]
        }
    ]
    forbids = [
        ael.Forbid(ref.component("mission_control")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "CI-run retrieval diagnostics must stay headless and free of interactive TUI dependencies."
        }
        ael.Forbid(ref.component("state_tooling")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "Offline score-replay and IG calibration operate on score arrays or .npz traces without mutating .state files."
        }
    ]
    implements = [ref.interface("receipt_json_schema")]
    consumes = [ref.interface("li_env_control_surface")]
    satisfies = [ref.requirement("morse_cvsa_retrieval_diagnostics")]
    preserves = [ref.invariant("morse_shield_budget_conservation"), ref.invariant("cvsa_coverage_contraction")]
}

ael.Component("benchmark_roofline") {
    title = "GGUF roofline and benchmark harness"
    statement = "Audits GGUF active-byte rooflines and executes reproducible llama-bench and deterministic greedy SHA-256 verification suites."
    runtime = "python3_cli_and_cpp_harnesses"
    uses = [
        ael.Use(ref.component("llama_cpp_engine")) {
            purpose = "Invokes compiled llama-bench and llama-cli binaries for throughput and deterministic greedy SHA-256 verification."
            via = [ref.interface("li_env_control_surface")]
        }
    ]
    forbids = [
        ael.Forbid(ref.component("mission_control")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "Benchmark and GGUF audit tools must stay scriptable and independent of interactive SSH TUI state."
        }
    ]
    satisfies = [ref.requirement("roofline_gguf_audit"), ref.requirement("reproducible_greedy_verification")]
    preserves = [ref.invariant("bitplane_exact_argmax")]
}

ael.Component("ci_governance") {
    title = "PR hygiene and receipt verifier"
    statement = "Enforces git patch formatting, optional git-apply replay, Lean 4 static zero-sorry checks, strict receipt schemas, and zero path leaks."
    runtime = "python3_stdlib_ci_gate"
    uses = [
        ael.Use(ref.component("patch_overlay")) {
            purpose = "Validates patches/*.patch naming, headers, non-empty hunks, and optional git apply --check replay."
            via = [ref.interface("patch_overlay_contract")]
        }
        ael.Use(ref.component("lean_formalization")) {
            purpose = "Strips nested Lean comments and verifies zero sorry, admit, or custom axiom declarations."
        }
        ael.Use(ref.component("llama_cpp_engine")) {
            purpose = "Optionally runs git apply --check against a local llama.cpp git checkout during CI replay verification."
        }
    ]
    forbids = [
        ael.Forbid(ref.component("mission_control")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "CI verifier must remain pure Python stdlib with zero TUI or third-party dependencies."
        }
        ael.Forbid(ref.component("state_tooling")) {
            per = [ref.decision("zero_dep_lean4_and_stdlib_ci_gate")]
            reason = "PR verifier inspects text, patches, and JSON receipts read-only and never writes .state files."
        }
    ]
    implements = [ref.interface("receipt_json_schema")]
    consumes = [ref.interface("patch_overlay_contract")]
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
    preserves = [ref.invariant("lean_zero_sorry_standard_axioms"), ref.invariant("strict_receipt_json_integrity")]
}

ael.Component("mission_control") {
    title = "Colab A100 Mission-Control TUI"
    statement = "Streams live GPU telemetry, workload scoreboards, token outputs, and cached run histories from a remote Colab A100 over curses."
    runtime = "python3_curses_ssh_tui"
    uses = [
        ael.Use(ref.component("colab_ssh_host")) {
            purpose = "Maintains one persistent bidirectional colab ssh session for live telemetry and on-demand run detail FETCH requests."
            via = [ref.interface("colab_ssh_telemetry_wire")]
        }
    ]
    forbids = [
        ael.Forbid(ref.component("state_tooling")) {
            per = [ref.decision("surgical_pwrite_splice_with_backup")]
            reason = "Monitoring TUI is strictly observational and never modifies local or remote .state artifacts."
        }
    ]
    consumes = [ref.interface("colab_ssh_telemetry_wire")]
    satisfies = [ref.requirement("remote_a100_live_monitoring")]
}

ael.Component("llama_cpp_engine") {
    title = "Patched GBMilady llama.cpp runtime"
    statement = "External gitignored llama.cpp fork built with patches 0001..0065 providing Metal and CUDA inference, bench, and backend-ops binaries."
    external = True
    runtime = "native_metal_and_cuda_binaries"
    implements = [ref.interface("li_env_control_surface"), ref.interface("llama_state_format")]
}

ael.Component("colab_ssh_host") {
    title = "Remote Colab A100 node"
    statement = "External Google Colab A100 execution node accessed over colab ssh running long-context gauntlets and writing /content/a100_results logs."
    external = True
    runtime = "remote_linux_cuda_host"
    implements = [ref.interface("colab_ssh_telemetry_wire")]
}

# =============================================================================
# BEHAVIOR — Cross-Subsystem Flows
# =============================================================================

ael.Flow("ci_verification_pipeline") {
    title = "GitHub Actions CI verification pipeline"
    statement = "Runs PR hygiene, synthetic IG calibration, offline Morse-MAD replay, Lean 4 axiom audit, and CPU Patch 0064 test-backend-ops."
    mode = "pipeline"
    trigger = "GitHub push, pull_request, or workflow_dispatch on main"
    steps = [
        ael.Step(ref.component("ci_governance").operation("verify_pr_gate")) {
            action = "Validates patch headers, Lean static zero-sorry, receipt JSON schemas, and zero local path leaks."
        }
        ael.Step(ref.component("retrieval_lab").operation("calibrate_ig_heads")) {
            action = "Runs --synthetic 4-head crowding self-test asserting IG completeness error < 1e-6 and 100% needle lift."
        }
        ael.Step(ref.component("retrieval_lab").operation("run_morse_cvsa_replay")) {
            action = "Runs --quick plateau-crowding replay asserting exact k, disjointness, affine invariance, and CVSA AUROC >= 0.90."
        }
        ael.Step(ref.component("lean_formalization")) {
            action = "Compiles HyperoptExactness.lean via lake build and audits all 28 headline theorems for standard Lean axioms only."
        }
        ael.Step(ref.component("llama_cpp_engine")) {
            action = "Replays Patch 0064 on CPU and passes test-backend-ops for TOP_K and LIGHTNING_INDEXER both unset and opt-in."
        }
    ]
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate"), ref.requirement("morse_cvsa_retrieval_diagnostics")]
    preserves = [
        ref.invariant("lean_zero_sorry_standard_axioms")
        ref.invariant("strict_receipt_json_integrity")
        ref.invariant("morse_shield_budget_conservation")
    ]
}

ael.Flow("fable_twohop_splice_eval_flow") {
    title = "Fable 31.1M-gap Two-Hop evaluation flow"
    statement = "Backs up original bytes, splices Fact A, decoys, and Fact B in-place, runs evaluation, and restores the state bit-for-bit."
    mode = "pipeline"
    trigger = ref.component("state_tooling").operation("apply_splice")
    steps = [
        ael.Step(ref.component("state_tooling").operation("scan_target_layout")) {
            action = "Locates mem_attn, mem_recr, and full or compact mem_idx layer offsets in O(1) seeks."
        }
        ael.Step(ref.component("state_tooling").operation("apply_splice")) {
            action = "Persists orig_pos_*.bin backups once, pwrites kpool=4-aligned mini-needles, and fsyncs target .state."
            on_error = ref.flow("splice_recovery_flow")
        }
        ael.Step(ref.component("llama_cpp_engine")) {
            action = "Runs bench_longctx_dflash2 with LLAMA_BENCH_FABLE_TWOHOP=1 over read-only mmap target .state."
            on_error = ref.flow("splice_recovery_flow")
        }
        ael.Step(ref.component("state_tooling").operation("restore_backups")) {
            action = "Restores every orig_pos_*.bin slice via pwrite and fsync to leave the target .state bit-identical."
        }
    ]
    satisfies = [ref.requirement("extreme_state_construction"), ref.requirement("extreme_context_inference")]
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.Flow("splice_recovery_flow") {
    title = "Interrupted splice state recovery"
    statement = "Restores backed-up original byte ranges into the target .state file after an aborted splice or evaluation run."
    mode = "recovery"
    recovers = [ref.component("state_tooling").state("qwen4_state_file")]
    steps = [
        ael.Step(ref.component("state_tooling").operation("restore_backups")) {
            action = "Replays all saved orig_pos_*.bin offset-length chunks via pwrite and fsyncs the target descriptor."
        }
    ]
    preserves = [ref.invariant("reversible_state_splicing")]
}

ael.Flow("high_entropy_corpus_stitch_flow") {
    title = "High-entropy unique codebase stitching flow"
    statement = "Builds a 100% unique real-code corpus with 5 audit beacons, ingests 32K prefill chunks, and finalizes one contiguous .state."
    mode = "pipeline"
    trigger = ref.component("state_tooling").operation("make_corpus")
    steps = [
        ael.Step(ref.component("state_tooling").operation("make_corpus")) {
            action = "Walks real source trees without repetition and injects AUDIT-BEACON-01..05 at 0.5/25/50/75/95% byte offsets."
        }
        ael.Step(ref.component("llama_cpp_engine")) {
            action = "Prefills independent 32K chunks at authentic global YaRN positions and triggers chunk post-command."
        }
        ael.Step(ref.component("state_tooling").operation("ingest_chunk")) {
            action = "Verifies contiguous position progression, appends per-layer shard binaries, updates manifest.json, and unlinks chunk .state."
        }
        ael.Step(ref.component("state_tooling").operation("finalize_state")) {
            action = "Concatenates token, mem_attn, mem_recr (optional rs_replay override), and mem_idx shards into a valid .state file."
        }
    ]
    satisfies = [ref.requirement("extreme_state_construction")]
}

ael.Flow("patch_overlay_build_flow") {
    title = "Clean patch replay and verification build"
    statement = "Replays patches 0001..0065 onto upstream llama.cpp 03ab4fa, builds Release binaries, and runs backend and greedy checks."
    mode = "pipeline"
    trigger = "Developer invokes scripts/apply_patches.sh or scripts/colab_a100_setup.sh"
    steps = [
        ael.Step(ref.component("patch_overlay")) {
            action = "Resets branch to 03ab4fa when REAPPLY=1, applies patches/*.patch with git am --3way, and compiles Ninja Release targets."
        }
        ael.Step(ref.component("llama_cpp_engine")) {
            action = "Executes test-backend-ops across SSM_CONV, Q8_0/Q4_K MUL_MAT, MUL_MAT_ID, TOP_K, and LIGHTNING_INDEXER."
        }
        ael.Step(ref.component("benchmark_roofline").operation("run_greedy_verify")) {
            action = "Verifies deterministic SHA-256 greedy outputs across canonical prompts against the baseline."
        }
    ]
    satisfies = [ref.requirement("lossless_speculative_decoding"), ref.requirement("reproducible_greedy_verification")]
}

# =============================================================================
# REASONING — Decisions, Tradeoffs, Assumptions
# =============================================================================

ael.Decision("clean_patch_overlay_over_fork_monorepo") {
    title = "Sequential git patch overlay over vendoring"
    statement = "Maintain all llama.cpp kernel and QSA changes as sequentially numbered git patches over upstream commit 03ab4fa."
    rationale = "Keeping llama.cpp gitignored and replaying patches/*.patch preserves auditable per-milestone diffs, enables clean CI replay checks, and keeps the R&D repo lightweight."
    motivated_by = [ref.constraint("clean_upstream_overlay"), ref.requirement("pr_hygiene_and_proof_gate")]
    governs = [ref.component("patch_overlay"), ref.component("ci_governance"), ref.interface("patch_overlay_contract")]
    rejected_alternatives = {
        vendor_llama_cpp = "Vendoring the full llama.cpp tree obscures minimal patch provenance and breaks lightweight git apply --check verification."
    }
}

ael.Decision("compact_pooled_idx_and_ro_mmap_cold_kv") {
    title = "Compact pooled mem_idx and RO mmap cold KV"
    statement = "Keep an 8x compacted pooled-only mem_idx resident in GPU memory while serving cold KV from read-only mmap .state files via a fixed GPU CLOCK LRU slab."
    rationale = "33.55M pooled indexer keys fit in 6.04 GiB HBM2e at Q4_0 and 16.78M fits inside M3 Pro's 27 GiB wired limit while guaranteeing 0 B SSD write wear."
    motivated_by = [ref.requirement("extreme_context_inference"), ref.constraint("zero_ssd_wear"), ref.constraint("m3pro_iogpu_wired_ceiling")]
    governs = [ref.component("patch_overlay"), ref.component("state_tooling"), ref.interface("llama_state_format")]
    assumes = [ref.assumption("os_page_cache_residency_for_mmap")]
    rejected_alternatives = {
        full_vram_kv = "Full 33.55M KV exceeds 80 GB HBM2e and 36 GB M3 Pro unified RAM by an order of magnitude."
        writable_nvme_swap = "Writable KV swap files incur destructive SSD wear and severe APFS/NVMe write amplification."
        uncompacted_raw_idx = "Retaining dead raw indexer rows inflates mem_idx 8x on disk and in VRAM, hitting macOS's 27 GiB IOGPU cliff at 8.39M."
    }
}

ael.Decision("exact_fused_li_topk_over_approx_hier") {
    title = "Exact fused LI+TOP_K over approximate LI_HIER"
    statement = "Eliminate the 2.68 GB/step indexer score buffer via exact in-register lower-bound pruning fused with TOP_K and EXPAND=12 rather than approximate hierarchical pruning."
    rationale = "In-register exact pruning matches full-buffer top-k mathematically (proved in Lean 4) while recovering 100% lossless 33.55M speed and deterministic lowest-kv_pos tie-breaking."
    motivated_by = [ref.requirement("extreme_context_inference"), ref.invariant("fused_li_topk_exactness")]
    governs = [ref.component("patch_overlay"), ref.component("lean_formalization")]
    assumes = [ref.assumption("fp_rounding_absorbed_by_slack"), ref.assumption("cuda_p0062_p0064_parity_pending_gpu")]
    rejected_alternatives = {
        materialized_score_buffer = "Writing 8.39M float scores for 8 tokens consumes 2.68 GB/step of HBM2e bandwidth only to discard 99.994% of entries."
        approximate_li_hier = "Two-level approximate LI_HIER pruning risks silently dropping isolated multi-hop needles buried beneath broad plateaus."
    }
}

ael.Decision("morse_shield_strict_k_conservation") {
    title = "Fixed-k disjoint Morse-MAD peak shielding"
    statement = "Inject disjoint 3-point discrete Morse plus MAD peak windows by replacing bottom global slots inside fixed k=512 with pigeonhole fallback."
    rationale = "Preserving exact cardinality k avoids OOD softmax dilution observed in E037 while rescuing isolated paraphrased needles buried below broad semantic code plateaus."
    motivated_by = [ref.requirement("morse_cvsa_retrieval_diagnostics"), ref.invariant("morse_shield_budget_conservation")]
    governs = [ref.component("retrieval_lab"), ref.component("patch_overlay"), ref.component("lean_formalization")]
    rejected_alternatives = {
        raise_top_k_4x = "Patch 0046 (E037) proved raising QSA top-k to 2048 causes OOD softmax entropy dilution without beating plateau crowding."
        overlap_without_disjointness = "Admitting overlapping shield and global indices creates duplicate KV rows and reduces effective unique block budget below k."
    }
}

ael.Decision("linear_dflash2_default_over_dual_tree") {
    title = "Linear 1x8 DFlash2 default over 2x8 tree"
    statement = "Keep linear 1x8 (n_max=7) DFlash2 verification as the default path and gate 2x8=16 dual-seq tree verification behind opt-in LLAMA_DFLASH2_TREE=1."
    rationale = "E045 demonstrated that verifying 16 tokens on Qwen4-35B-A3B costs +32.7% step latency while lifting accepted tokens by only +12-17%, leaving linear 1x8 faster wall-clock."
    motivated_by = [ref.requirement("lossless_speculative_decoding")]
    governs = [ref.component("patch_overlay"), ref.interface("li_env_control_surface")]
    rejected_alternatives = {
        default_dual_seq_tree = "Defaulting to 2x8 tree verification degrades steady-state decode throughput from 268 t/s to 177 t/s at 4K on A100-80GB."
    }
}

ael.Decision("surgical_pwrite_splice_with_backup") {
    title = "O(1) pwrite splicing with immutable backups"
    statement = "Splice multi-hop evaluation needles in-place using O(1) offset seeks and pwrite() only after saving original byte ranges once into orig_pos_*.bin."
    rationale = "Eliminates multi-minute 142-192 GiB file rewrites per cognitive evaluation trial while preserving bit-exact restoration of the base state."
    motivated_by = [ref.requirement("extreme_state_construction"), ref.invariant("reversible_state_splicing")]
    governs = [ref.component("state_tooling"), ref.flow("fable_twohop_splice_eval_flow")]
    assumes = [ref.assumption("single_stream_untransposed_state_layout")]
    rejected_alternatives = {
        full_state_rewrite = "Copying 142-192 GiB per needle trial wastes minutes of disk I/O and induces heavy SSD write wear."
    }
}

ael.Decision("zero_dep_lean4_and_stdlib_ci_gate") {
    title = "Zero-dependency Lean 4 and stdlib CI gate"
    statement = "Author formal proofs strictly on Lean 4 core (Init/Std) and implement PR hygiene verification in pure Python stdlib isolated from TUI tooling."
    rationale = "Zero-Mathlib proofs compile cleanly in ~3.5s locally and <30s in CI, and stdlib-only PR verification runs reliably on headless runners with zero dependency drift."
    motivated_by = [ref.requirement("pr_hygiene_and_proof_gate"), ref.invariant("lean_zero_sorry_standard_axioms")]
    governs = [ref.component("lean_formalization"), ref.component("ci_governance"), ref.component("retrieval_lab")]
    rejected_alternatives = {
        mathlib_dependency = "Pulling Mathlib adds heavy cache bloat and upgrade churn for finite rational/integer proofs already proved cleanly on Lean core."
        bundled_tui_deps = "Coupling curses or colab CLI dependencies into CI verification breaks headless GitHub Actions jobs."
    }
}

ael.Tradeoff("shared_idx_speed_vs_lossless_parity") {
    title = "Shared indexer speed vs lossless fidelity"
    statement = "Opt-in LLAMA_QSA_SHARED_IDX=1 shares one 512-block QSA selection across DFlash2 draft tokens for 1.5-1.6x speedup at 8M-33M, trading strict per-token exactness."
    rationale = "Users needing maximum extreme-context throughput can opt into shared selection, while default lossless mode preserves exact per-token indexing and avoids Shared repetition loops."
    via = [ref.component("patch_overlay"), ref.interface("li_env_control_surface")]
    sides = [
        ael.TradeoffSide {
            item = ref.requirement("extreme_context_inference")
            direction = "improves"
            explanation = "Reduces indexer and cold-KV fetch work across draft steps, reaching 208.32 t/s peak at 33.55M on A100 and 23.62 t/s at 16.78M on M3 Pro."
            measures = [ref.measure("a100_max_context"), ref.measure("m3pro_max_context")]
        }
        ael.TradeoffSide {
            item = ref.invariant("fused_li_topk_exactness")
            direction = "degrades"
            explanation = "Draft tokens share historical block selections instead of independent exact per-token top-k, risking boilerplate loops at 4.19M-16.78M unless paired with Morse shielding."
        }
    ]
}

ael.Tradeoff("expand_window_width_vs_attribution_bleed") {
    title = "Expansion window width vs attribution bleed"
    statement = "Contiguous TOP_K sentence expansion (EXPAND=12) eliminates split-sentence failures and slashes NVMe tail latency, but over-wide expansion bleeds nearby decoy context."
    rationale = "EXPAND=12 (48 tokens) or rank-tiered 16:8:4 hits the sweet spot between contiguous DMA bursts and avoiding decoy attribution bleed observed at EXPAND=16."
    via = [ref.component("patch_overlay"), ref.component("retrieval_lab")]
    sides = [
        ael.TradeoffSide {
            item = ref.requirement("morse_cvsa_retrieval_diagnostics")
            direction = "improves"
            explanation = "Captures full multi-token payloads adjacent to retrieved signposts and produces contiguous DMA bursts cutting hostile NVMe tail latency 39.7x."
        }
        ael.TradeoffSide {
            item = ref.invariant("morse_shield_budget_conservation")
            direction = "degrades"
            explanation = "Wider contiguous windows consume more of the fixed k=512 slot budget per peak, reducing distinct peaks covered and risking decoy attribution bleed at W>=16."
        }
    ]
}

ael.Tradeoff("ro_mmap_zero_wear_vs_cold_nvme_tail") {
    title = "Zero-wear RO mmap vs NVMe page-fault tails"
    statement = "Backing cold KV with read-only mmap eliminates SSD write wear and caps RSS, while exposing page-cache misses to NVMe read tail latency."
    rationale = "Preserving flash longevity and breaking the 167 GiB RAM wall outweighs cold-miss p95 tails, which are mitigated via GPU CLOCK LRU slab and QD=8 parallel faulting."
    via = [ref.component("patch_overlay"), ref.component("llama_cpp_engine")]
    assumes = [ref.assumption("os_page_cache_residency_for_mmap")]
    sides = [
        ael.TradeoffSide {
            item = ref.constraint("zero_ssd_wear")
            direction = "improves"
            explanation = "Read-only mmap performs strictly 0 bytes of SSD writes and caps process RSS to ~2.9 GiB at 33.55M context."
            measures = [ref.measure("ssd_write_bytes")]
        }
        ael.TradeoffSide {
            item = ref.requirement("extreme_context_inference")
            direction = "degrades"
            explanation = "Unaliased true-YaRN access patterns exceeding OS page cache fall back to QD=8 NVMe reads, raising p95 latency and lowering uncached M3 Pro floors."
        }
    ]
}

ael.Assumption("fp_rounding_absorbed_by_slack") {
    title = "Hardware FP rounding within kernel slack"
    statement = "Directed FP16 round-up and additive 1e-3f safety margins in CUDA and Metal kernels absorb IEEE-754 rounding relative to Lean 4 rational proofs."
    if_broken = "Bit-plane Stage 1 or fused indexer Stage 3 could falsely prune the true argmax or top-k row on adversarial near-tie floating-point inputs."
}

ael.Assumption("os_page_cache_residency_for_mmap") {
    title = "OS page cache backs hot mmap KV"
    statement = "Host OS page cache keeps frequently accessed cold-KV pages resident in RAM during steady-state 28M-33.55M decode on A100 hosts."
    if_broken = "Cold-KV fetches devolve from DDR4 memcpy to NVMe QD=8 reads, inflating step p50 and p95 latencies by 4x-10x."
}

ael.Assumption("single_stream_untransposed_state_layout") {
    title = "Single-stream untransposed .state layout"
    statement = "qwen4exp .state artifacts parsed by offline Python tools use n_stream=1, v_trans=0, one mem_recr cell, and kpool=4 alignment."
    if_broken = "Tiling, stitching, or in-place splicing assertions fail immediately or miscompute layer byte offsets if llama.cpp changes its state serialization layout."
}

ael.Assumption("cuda_p0062_p0064_parity_pending_gpu") {
    title = "CUDA Patches 0062/0064 match Metal/CPU"
    statement = "CUDA tie-break (Patch 0062) and Morse-MAD/CVSA (Patch 0064) changes authored post-Colab release compile and pass CUDA0 test-backend-ops on Ampere sm_80+."
    if_broken = "Next NVIDIA A100 build could fail nvcc compilation or fail CUDA0 parity assertions for TOP_K or LIGHTNING_INDEXER until fixed."
}

# =============================================================================
# IMPLEMENTATION BINDINGS — Non-Python Repo Assets & Verifiers
# =============================================================================

impl.Bind(ref.component("patch_overlay")) {
    code = [
        impl.file("scripts/apply_patches.sh", purpose = "macOS Metal patch-replay and Ninja Release build script over upstream 03ab4fa.")
        impl.file("scripts/colab_a100_setup.sh", purpose = "Linux/CUDA A100 automated patch-overlay apply and Ninja builder.")
        impl.file("patches/0064-darksnail-morse-mad-shield-perhead-li-cvsa-telemetry.patch", purpose = "Patch 0064 implementing disjoint Morse-MAD peak shielding, per-head LI_HEAD_BONUS, and CVSA telemetry.")
        impl.file("patches/0065-streaming-write-through-cold-state-checkpoint-resume.patch", purpose = "Latest patch implementing streaming write-through cold-state checkpoint and resume.")
    ]
}

impl.Bind(ref.component("lean_formalization")) {
    code = [
        impl.file("formalization/HyperoptExactness.lean", purpose = "Self-contained Lean 4 proof suite with 72 theorems (28 headline) across 4 exactness families.")
        impl.file("formalization/lakefile.toml", purpose = "Zero-Mathlib Lean 4 Lake manifest compiling HyperoptExactness on Lean core Init/Std.")
    ]
}

impl.Bind(ref.interface("patch_overlay_contract")) {
    code = [
        impl.file("scripts/apply_patches.sh", purpose = "Enforces replay from BASE_COMMIT=03ab4fa using git am --3way across patches/*.patch.")
        impl.file("docs/architecture/darksnail-morse-cvsa-design.md", purpose = "Architecture and mathematical specification for Patch 0064 invariants.")
    ]
}

impl.Bind(ref.invariant("bitplane_exact_argmax")) {
    verified_by = [
        impl.file("formalization/HyperoptExactness.lean", purpose = "Machine-checks bitplane_v1_argmax_exact, bitplane_v2_argmax_exact, and Patch 0061 FP16 slack constant 724.08^2 > 524288.")
        impl.file("scripts/bench_bitplane_lmhead.mm", purpose = "Standalone Metal/CPU bit-plane Q8_0 LM head mathematical exactness verifier.")
        impl.symbol("run_greedy_verify", file = "scripts/bench_suite.py", purpose = "Verifies deterministic SHA-256 greedy outputs across 3 canonical prompts.")
    ]
    unverified = [
        impl.Gap {
            reason = "Lean 4 proves exact rational arithmetic; runtime IEEE-754 FP16/FP32 rounding relies on empirical test-backend-ops and 3-prompt greedy checks rather than formal FP verification."
        }
    ]
}

impl.Bind(ref.invariant("fused_li_topk_exactness")) {
    verified_by = [
        impl.file("formalization/HyperoptExactness.lean", purpose = "Proves li_topk_lower_bound_pruning_exact, li_fused_survivor_topk_equiv, and li_multihead_early_exit_sound.")
        impl.file("benchmarks/logs/a100-80gb/p0058_33m_lossless.log", purpose = "Primary verbatim A100-80GB 33.55M 100% lossless exact-hit log with fused LI+TOP_K.")
    ]
    unverified = [
        impl.Gap {
            reason = "CUDA Patches 0062 (deterministic tie-break) and 0064 were authored after releasing the Colab A100 and await nvcc compilation and test-backend-ops -b CUDA0 verification."
        }
    ]
}

impl.Bind(ref.invariant("morse_shield_budget_conservation")) {
    verified_by = [
        impl.file("formalization/HyperoptExactness.lean", purpose = "Proves lark_morse_shield_budget_conservation, ramp/plateau rejection, and morse_mad_gate_affine_invariance.")
        impl.symbol("verify_mathematical_invariants", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Tests exact cardinality k, zero duplicates, valid index bounds, affine invariance, and ramp/plateau fallback in float32.")
        impl.symbol("verify_cpp_parity", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Verifies bit-for-bit index-set and CVSA parity against compiled ggml-cpu Patch 0064 driver when --cpp-bin is supplied.")
    ]
    unverified = [
        impl.Gap {
            reason = "CI runs bench_morse_cvsa_replay.py --quick without --cpp-bin, so Python-vs-C++ exact parity is only exercised when a compiled parity binary is passed manually."
        }
    ]
}

impl.Bind(ref.invariant("cvsa_coverage_contraction")) {
    verified_by = [
        impl.file("formalization/HyperoptExactness.lean", purpose = "Proves cvsa_coverage_bounds, cvsa_coverage_strict_mono_add, cvsa_residual_error_identity, and cvsa_residual_error_diam_bound.")
        impl.symbol("verify_mathematical_invariants", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Asserts 0 < cov_sub <= cov_base <= 1 and cov_full == 1.0 in float64.")
        impl.symbol("evaluate_cvsa_separation", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Verifies CVSA hit-vs-miss AUROC >= 0.90 under plateau-crowding workloads.")
    ]
}

impl.Bind(ref.invariant("lean_zero_sorry_standard_axioms")) {
    verified_by = [
        impl.symbol("check_formalization", file = "scripts/verify_pr_receipts.py", purpose = "Strips nested Lean comments and rejects sorry, admit, custom axioms, or empty modules.")
        impl.file(".github/workflows/ci.yml", purpose = "Runs lake build and asserts all 28 headline theorems depend only on propext, Classical.choice, and Quot.sound.")
    ]
}

impl.Bind(ref.constraint("zero_local_path_leaks")) {
    verified_by = [
        impl.symbol("check_local_path_leaks", file = "scripts/verify_pr_receipts.py", purpose = "Scans PR-owned, modified, and base-ref diff text files for Windows/macOS/Linux local path prefixes.")
        impl.symbol("check_receipt_jsons", file = "scripts/verify_pr_receipts.py", purpose = "Rejects any receipt JSON payload matching LOCAL_PATH_LEAK_RE.")
    ]
}

impl.Bind(ref.invariant("strict_receipt_json_integrity")) {
    verified_by = [
        impl.symbol("check_receipt_jsons", file = "scripts/verify_pr_receipts.py", purpose = "Enforces RFC-8259 parsing, required schema keys, hex git_commit, non-empty results, and zero path leaks on receipt JSONs.")
        impl.symbol("strict_json_loads", file = "scripts/verify_pr_receipts.py", purpose = "Rejects UTF-8 BOM, NaN/Infinity constants, and duplicate object keys.")
    ]
    unverified = [
        impl.Gap {
            reason = "No dedicated negative unit test suite feeds malformed JSONs, nested Lean comment edge cases, or crafted path leaks into verify_pr_receipts.py."
        }
    ]
}

impl.Bind(ref.measure("a100_max_context")) {
    verified_by = [
        impl.file("benchmarks/logs/a100-80gb/p0058_33m_lossless.log", purpose = "Verbatim A100-80GB log proving 33,551,947 tokens lossless 5/5 exact hit.")
        impl.file("benchmarks/logs/a100-80gb/p0055_33m_twohop_lossless_fused_exp12.log", purpose = "Verbatim A100-80GB log proving 31.1M-gap Two-Hop CLEAN PASS inside 33.55M context.")
    ]
}

impl.Bind(ref.measure("m3pro_max_context")) {
    verified_by = [
        impl.file("benchmarks/logs/m3pro/p0064_16m_trueyarn_lossless.log", purpose = "Verbatim Apple M3 Pro 36 GB log proving live 16,777,249 tokens True-16x-YaRN lossless exact hit.")
    ]
}

impl.Bind(ref.measure("ssd_write_bytes")) {
    verified_by = [
        impl.file("benchmarks/logs/a100-80gb/p0058_33m_lossless.log", purpose = "Verbatim read-only mmap run with 0 B SSD write wear.")
        impl.file("benchmarks/logs/m3pro/p0064_16m_trueyarn_lossless.log", purpose = "Verbatim M3 Pro read-only mmap 16.78M run with 0 B SSD write wear.")
    ]
}

impl.Bind(ref.measure("m3pro_gpu_memory_gib")) {
    verified_by = [
        impl.file("benchmarks/logs/m3pro/p0064_16m_trueyarn_lossless.log", purpose = "Verbatim M3 Pro 16.78M lossless log staying at 25.01 GiB below macOS's 27 GiB IOGPU ceiling.")
    ]
}

impl.Bind(ref.measure("ig_completeness_error")) {
    verified_by = [
        impl.symbol("compute_ig_head_attributions", file = "scripts/ig_head_calibrate.py", purpose = "Computes exact abs(sum(IG) - (F(1) - F(0))) across 16 midpoint steps.")
        impl.symbol("main", file = "scripts/ig_head_calibrate.py", purpose = "Fails with exit code 1 whenever completeness_error >= 1e-6 during CI --synthetic self-test.")
    ]
}

impl.Bind(ref.measure("cvsa_separation_auroc")) {
    verified_by = [
        impl.symbol("evaluate_cvsa_separation", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Computes Mann-Whitney U AUROC between concentrated-needle hit steps and plateau-crowded miss steps.")
        impl.symbol("main", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Fails with exit code 1 whenever AUROC < 0.90 during CI --quick replay.")
    ]
}
