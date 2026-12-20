"""GGUF Roofline and Benchmark Harness subsystem specification.

Models byte-exact GGUF header inspection, theoretical memory-bandwidth roofline
calculation, and reproducible llama-bench plus greedy SHA-256 verification.
"""
import ael
import ael.impl
import ael.ref

# =============================================================================
# STATES
# =============================================================================

ael.State(ref.component("benchmark_roofline"), "benchmark_artifacts") {
    title = "Timestamped benchmark JSON artifacts"
    statement = "Per-experiment JSON records under benchmarks/<timestamp>_<tag>.json storing llama-bench rows and canonical greedy SHA-256 hashes."
    form = "log"
    persistence = "disk"
    access = "shared_read"
    concurrency = "append_only"
}

# =============================================================================
# OPERATIONS
# =============================================================================

ael.Operation(ref.component("benchmark_roofline"), "inspect_gguf") {
    title = "Audit GGUF bytes and roofline"
    statement = "Parses GGUF v2/v3 headers without loading weights to report subsystem byte breakdowns, quantization mix, and single-token bandwidth ceilings."
    effects = ["io", "allocates"]
    pre = ["gguf_path points to a readable binary file beginning with the 4-byte GGUF magic header."]
    post = ["Prints human-readable or --json audit with GPU hot working set, active GB/token, and theoretical tok/s at target bandwidth."]
    errors = {
        invalid_magic_or_type = "Raises ValueError if file lacks GGUF magic or contains an unknown GGUF scalar value type."
        truncated_header = "Raises EOFError if header or tensor table ends prematurely."
    }
    satisfies = [ref.requirement("roofline_gguf_audit")]
}

ael.Operation(ref.component("benchmark_roofline"), "run_llama_bench") {
    title = "Execute llama-bench throughput sweep"
    statement = "Runs llama-bench with configured prompt/generation lengths and repetitions, returning parsed JSON rows or structured error diagnostics."
    effects = ["io", "blocking"]
    pre = ["bin_dir contains compiled llama-bench binary and model points to a readable GGUF."]
    post = ["Returns parsed JSON rows and elapsed seconds; failures return an error dict without aborting greedy verification."]
    errors = {
        nonzero_exit = "Returns {error, rc, cmd} containing trailing stderr."
        invalid_json = "Returns {error, stderr, cmd} when llama-bench stdout is not valid JSON."
        timeout = "Raises subprocess.TimeoutExpired after 600 seconds."
    }
    satisfies = [ref.requirement("reproducible_greedy_verification")]
}

ael.Operation(ref.component("benchmark_roofline"), "run_greedy_verify") {
    title = "Verify deterministic greedy SHA-256 outputs"
    statement = "Runs llama-cli with --temp 0 --seed 42 across three canonical prompts and hashes cleaned generated tokens with SHA-256."
    effects = ["io", "blocking"]
    writes = [ref.component("benchmark_roofline").state("benchmark_artifacts")]
    pre = ["bin_dir contains compiled llama-cli binary and model points to a readable GGUF."]
    post = ["Records per-prompt SHA-256 digest, throughput metrics, draft acceptance rate, and exit status into benchmarks/<ts>_<tag>.json."]
    errors = {
        cli_failure = "Captures non-zero rc and stderr_tail per prompt while continuing remaining canonical prompts."
        timeout = "Raises subprocess.TimeoutExpired if a single prompt exceeds 600 seconds."
    }
    satisfies = [ref.requirement("reproducible_greedy_verification"), ref.requirement("lossless_speculative_decoding")]
    preserves = [ref.invariant("bitplane_exact_argmax")]
}

# =============================================================================
# IMPLEMENTATION BINDINGS
# =============================================================================

impl.Bind(ref.component("benchmark_roofline")) {
    owns = [
        impl.glob("scripts/inspect_gguf.py", purpose = "Universal GGUF header parser and hardware memory-bandwidth roofline calculator.")
        impl.glob("scripts/bench_suite.py", purpose = "Reproducible llama-bench and canonical 3-prompt greedy SHA-256 verification runner.")
        impl.glob("scripts/train_dflash2_lora.py", purpose = "PyTorch CUDA/MPS DFlash2 LoRA retuner (joint selector_hidden + gamma=0.85 + full-vocab top-K KL + conf_temp calibration + GGUF v3 LoRA export).")
    ]
    code = [
        impl.file("scripts/bench_longctx_dflash2.cpp", purpose = "C++ extreme-context 0K-33.55M W1-W5, unique-code, Two-Hop, and Dual-Seq Tree benchmark harness.")
        impl.file("scripts/run_qwen4_m3pro.sh", purpose = "Turnkey macOS Apple Silicon launcher for 0K/1M/8M/16M lossless CLI, server, and vision runs.")
        impl.file("scripts/colab_a100_gauntlet.sh", purpose = "Automated multi-depth NVIDIA A100 gauntlet execution driver.")
        impl.file("scripts/bench_metal_kernels.cpp", purpose = "Exact-shape Apple9 Metal kernel microbenchmark and CPU numerical verifier.")
        impl.file("scripts/harvest_dflash2_data.cpp", purpose = "C++ libllama teacher hc_mixed feature and top-K logit harvester for DFlash2 LoRA retuning.")
        impl.file("scripts/export_gguf_tensors.cpp", purpose = "C++ libggml exact dequantizing GGUF tensor exporter for DFlash2 LoRA retuning.")
    ]
}

impl.Bind(ref.component("benchmark_roofline").operation("inspect_gguf")) {
    code = [
        impl.symbol("inspect_gguf", file = "scripts/inspect_gguf.py", purpose = "Computes subsystem byte breakdown, active weights/tok, and bandwidth roofline.")
        impl.symbol("GGUFHeaderReader", file = "scripts/inspect_gguf.py", purpose = "Streaming binary GGUF header reader skipping large tokenizer arrays.")
        impl.symbol("categorize_tensor", file = "scripts/inspect_gguf.py", purpose = "Classifies tensors into MoE routed/shared, Attn/SSM, HyperConnections, LM head, and sparse tables.")
    ]
    unverified = [
        impl.Gap {
            reason = "No automated unit test verifies GGUFHeaderReader against synthetic GGUF headers or new GGML quantization type IDs."
        }
    ]
}

impl.Bind(ref.component("benchmark_roofline").operation("run_llama_bench")) {
    code = [
        impl.symbol("run_llama_bench", file = "scripts/bench_suite.py", purpose = "Subprocess wrapper running llama-bench -o json.")
    ]
}

impl.Bind(ref.component("benchmark_roofline").operation("run_greedy_verify")) {
    code = [
        impl.symbol("run_greedy_verify", file = "scripts/bench_suite.py", purpose = "Runs canonical C/math/JSON prompts at temp=0 seed=42 and hashes cleaned outputs.")
        impl.symbol("main", file = "scripts/bench_suite.py", purpose = "Orchestrates bench + greedy verify and writes timestamped benchmark artifact JSON.")
    ]
    unverified = [
        impl.Gap {
            reason = "bench_suite.py hardcodes ROOT to the local external-volume mount path and writes legacy-schema JSON rather than Wave 2 receipt schema; no CI test exercises it."
        }
    ]
}
