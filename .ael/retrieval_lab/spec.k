"""Retrieval and Indexer Calibration Lab subsystem specification.

Models offline Patch 0064 DarkSnail disjoint Morse-MAD peak shielding, CVSA
proxy coverage separation, C++ parity checks, and 16-pt IG head calibration.
"""
import ael
import ael.impl
import ael.ref

# =============================================================================
# CONFIGS
# =============================================================================

ael.Config(ref.component("retrieval_lab"), "morse_shield_mode") {
    title = "Morse-MAD peak shielding mode"
    statement = "Controls whether Patch 0064 disjoint 3-point discrete Morse plus strided MAD peak shielding is active."
    set_at = "boot"
    values = ["off", "enabled"]
    default = "off"
}

ael.Config(ref.component("retrieval_lab"), "cvsa_stats_mode") {
    title = "CVSA proxy coverage telemetry"
    statement = "Controls whether zero-extra-pass LSE proxy coverage statistics are computed and logged during TOP_K."
    set_at = "boot"
    values = ["off", "enabled"]
    default = "off"
}

# =============================================================================
# OPERATIONS
# =============================================================================

ael.Operation(ref.component("retrieval_lab"), "morse_mad_shield_select") {
    title = "Select top-k with Morse-MAD shield"
    statement = "Computes 256-sample strided median/MAD and bilateral 3-point Morse peaks, replacing bottom global slots disjointly inside fixed k."
    description = "Exact Python float32 reference matching Patch 0064 ggml-cpu/ops.cpp; falls back from F\\S by pigeonhole principle to guarantee exact cardinality k."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    pre = ["scores is a 1D numeric array and k >= 1."]
    post = ["Returns exactly k pairwise-distinct valid indices in [0, N) invariant under positive affine score rescalings."]
    when = [
        ael.ConfigGate {
            config = ref.component("retrieval_lab").config("morse_shield_mode")
            any_of = ["enabled"]
        }
    ]
    satisfies = [ref.requirement("morse_cvsa_retrieval_diagnostics")]
    preserves = [ref.invariant("morse_shield_budget_conservation")]
}

ael.Operation(ref.component("retrieval_lab"), "compute_cvsa_coverage") {
    title = "Compute CVSA LSE proxy coverage"
    statement = "Computes numerically stabilized exp(lse_selected - lse_all) in [0, 1] over finite unmasked scores above -1e30."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    post = ["Returns 1.0 when no valid unmasked scores exist, 0.0 when no selected index is valid, else a value strictly in [0, 1]."]
    satisfies = [ref.requirement("morse_cvsa_retrieval_diagnostics")]
    preserves = [ref.invariant("cvsa_coverage_contraction")]
}

ael.Operation(ref.component("retrieval_lab"), "run_morse_cvsa_replay") {
    title = "Run plateau-crowding replay suite"
    statement = "Verifies Morse-MAD invariants, sweeps plateau-crowding recall and CVSA AUROC, checks optional C++ parity, and emits an RFC-8259 receipt."
    interface = ref.interface("receipt_json_schema")
    calls = [
        ref.component("retrieval_lab").operation("morse_mad_shield_select")
        ref.component("retrieval_lab").operation("compute_cvsa_coverage")
    ]
    effects = ["allocates", "io"]
    post = ["Exits 0 only if all 7 mathematical invariants pass, Morse lifts recall by >50 pp over vanilla, CVSA AUROC >= 0.90, and optional C++ parity passes."]
    errors = {
        assertion_failure = "Prints failure diagnostics to stderr and exits 1 (still writing --json receipt if requested)."
        cpp_parity_error = "Raises CalledProcessError if --cpp-bin crashes or exits non-zero."
    }
    satisfies = [ref.requirement("morse_cvsa_retrieval_diagnostics")]
    preserves = [ref.invariant("morse_shield_budget_conservation"), ref.invariant("cvsa_coverage_contraction")]
}

ael.Operation(ref.component("retrieval_lab"), "calibrate_ig_heads") {
    title = "Calibrate 4-head LI bonus via 16-pt IG"
    statement = "Computes 16-point midpoint Integrated Gradients on synthetic or .npz indexer traces and emits non-negative per-head LI_HEAD_BONUS env vars."
    interface = ref.interface("receipt_json_schema")
    effects = ["allocates", "io"]
    pre = ["Either --synthetic is passed or --npz points to a file containing q, k, w, and valid needle_blocks arrays."]
    post = ["Verifies IG completeness error < 1e-6; in --synthetic mode asserts baseline recall < 100% and calibrated recall == 100%."]
    errors = {
        missing_or_invalid_npz = "Prints error to stderr and exits 2 when --npz file is missing or lacks required arrays."
        completeness_or_lift_failure = "Exits 1 if IG completeness error >= 1e-6 or synthetic needle lift assertion fails."
    }
    satisfies = [ref.requirement("morse_cvsa_retrieval_diagnostics")]
}

# =============================================================================
# IMPLEMENTATION BINDINGS
# =============================================================================

impl.Bind(ref.component("retrieval_lab")) {
    owns = [
        impl.glob("scripts/bench_morse_cvsa_replay.py", purpose = "Offline Patch 0064 Morse-MAD, CVSA coverage AUROC, invariant, and C++ parity replay benchmark.")
        impl.glob("scripts/ig_head_calibrate.py", purpose = "16-point midpoint Integrated Gradients blind-head diagnostic and LI_HEAD_BONUS calibrator.")
    ]
    code = [
        impl.file("docs/architecture/darksnail-morse-cvsa-design.md", purpose = "Mathematical specification for Morse-MAD shielding, per-head LI_HEAD_BONUS, and CVSA telemetry.")
    ]
}

impl.Bind(ref.component("retrieval_lab").operation("morse_mad_shield_select")) {
    code = [
        impl.symbol("morse_mad_shield_top_k", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Exact float32 reference implementation of Patch 0064 Morse-MAD shielding with pigeonhole fallback.")
    ]
    verified_by = [
        impl.symbol("verify_mathematical_invariants", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Verifies exact k, disjointness, bounds, positive affine invariance, and flat/ramp fallback.")
        impl.symbol("verify_cpp_parity", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Checks exact index-set and CVSA parity against compiled C++ driver.")
    ]
}

impl.Bind(ref.component("retrieval_lab").operation("compute_cvsa_coverage")) {
    code = [
        impl.symbol("cvsa_proxy_coverage", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Numerically stable log-sum-exp proxy coverage computation.")
    ]
    verified_by = [
        impl.symbol("verify_mathematical_invariants", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Asserts subset monotonicity and full-set unity for CVSA coverage.")
    ]
}

impl.Bind(ref.component("retrieval_lab").operation("run_morse_cvsa_replay")) {
    code = [
        impl.symbol("main", file = "scripts/bench_morse_cvsa_replay.py", purpose = "CLI replay runner enforcing recall, AUROC, invariant, and optional C++ parity gates.")
        impl.symbol("generate_e036_plateau_scene", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Synthetic E036-E037 plateau-crowding scene generator.")
        impl.symbol("evaluate_cvsa_separation", file = "scripts/bench_morse_cvsa_replay.py", purpose = "Evaluates Mann-Whitney AUROC separating hit and miss steps.")
    ]
    verified_by = [
        impl.file(".github/workflows/ci.yml", purpose = "Executes python scripts/bench_morse_cvsa_replay.py --quick on every push and PR.")
    ]
}

impl.Bind(ref.component("retrieval_lab").operation("calibrate_ig_heads")) {
    code = [
        impl.symbol("compute_ig_head_attributions", file = "scripts/ig_head_calibrate.py", purpose = "16-point midpoint IG attribution and minimum-lambda per-head bonus calibrator.")
        impl.symbol("build_synthetic_plateau_trace", file = "scripts/ig_head_calibrate.py", purpose = "Deterministic 4-head crowding self-test trace builder.")
        impl.symbol("main", file = "scripts/ig_head_calibrate.py", purpose = "CLI calibrator asserting IG completeness < 1e-6 and synthetic needle lift.")
    ]
    verified_by = [
        impl.file(".github/workflows/ci.yml", purpose = "Executes python scripts/ig_head_calibrate.py --synthetic on every push and PR.")
    ]
    unverified = [
        impl.Gap {
            reason = "CI exercises --synthetic mode only; real dumped Qwen4 --npz trace loading and schema error paths are not covered by an automated fixture test."
        }
    ]
}
