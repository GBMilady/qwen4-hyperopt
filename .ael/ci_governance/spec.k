"""CI Governance subsystem specification.

Models the automated PR hygiene, git patch integrity, Lean 4 static zero-sorry,
strict RFC-8259 receipt JSON schema, and zero local path-leak gatekeeper.
"""
import ael
import ael.impl
import ael.ref

# =============================================================================
# OPERATIONS
# =============================================================================

ael.Operation(ref.component("ci_governance"), "strict_json_parse") {
    title = "Parse strict RFC-8259 JSON"
    statement = "Parses receipt JSON while rejecting UTF-8 BOM, NaN/Infinity numeric constants, and duplicate object keys."
    interface = ref.interface("receipt_json_schema")
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    post = ["Returns decoded Python value guaranteed free of BOM, non-standard float constants, and duplicate keys."]
    errors = {
        StrictJSONError = "Raised on UTF-8 BOM, NaN/Infinity/-Infinity constant, duplicate key, or syntax error."
    }
    preserves = [ref.invariant("strict_receipt_json_integrity")]
}

ael.Operation(ref.component("ci_governance"), "strip_lean_comments") {
    title = "Strip nested Lean 4 comments"
    statement = "Removes Lean 4 line comments and arbitrarily nested block comments while preserving double-quoted string literals and line count."
    effects = ael.EffectSpec {
        has = ["allocates"]
        forbids = ["io", "blocking"]
    }
    post = ["Returns comment-free Lean source ready for static sorry/admit/axiom token scanning."]
    preserves = [ref.invariant("lean_zero_sorry_standard_axioms")]
}

ael.Operation(ref.component("ci_governance"), "check_patches") {
    title = "Verify patch headers and replay"
    statement = "Validates four-digit patch filenames, non-empty git diff headers and hunks, and optional git apply --check replay."
    interface = ref.interface("patch_overlay_contract")
    effects = ["io", "blocking"]
    post = ["Returns (True, []) only when every patches/*.patch file is well-formed and optional --check-replay applies cleanly."]
    errors = {
        malformed_patch = "Returns (False, errors) listing invalid filenames, empty files, or missing diff/header/hunk markers."
        replay_conflict = "Returns (False, errors) with git apply --check diagnostics when --check-replay fails."
    }
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
}

ael.Operation(ref.component("ci_governance"), "check_formalization") {
    title = "Audit Lean 4 modules statically"
    statement = "Scans all formalization/**/*.lean files after comment stripping and rejects any sorry, admit, custom axiom, or empty module."
    calls = [ref.component("ci_governance").operation("strip_lean_comments")]
    effects = ["io", "allocates"]
    post = ["Returns (True, []) only when every Lean file has >=1 declaration and zero sorry/admit/axiom tokens outside comments."]
    errors = {
        forbidden_proof_token = "Returns (False, errors) enumerating sorry, admit, or custom axiom violations."
        missing_formalization = "Fails unless --allow-missing-formalization is explicitly enabled."
    }
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
    preserves = [ref.invariant("lean_zero_sorry_standard_axioms")]
}

ael.Operation(ref.component("ci_governance"), "check_receipt_jsons") {
    title = "Validate Wave 2 receipt JSONs"
    statement = "Validates all non-legacy benchmark and extra receipt JSONs for strict RFC-8259 syntax, required schema fields, hex SHA, and zero path leaks."
    interface = ref.interface("receipt_json_schema")
    calls = [ref.component("ci_governance").operation("strict_json_parse")]
    effects = ["io", "allocates"]
    post = ["Returns (True, []) only when every candidate receipt has valid schema_version, 7-40 hex git_commit, execution_tier, non-empty results, and no local paths."]
    errors = {
        schema_or_leak_violation = "Returns (False, errors) detailing missing files, StrictJSONError, missing keys, invalid SHA, or path leak match."
    }
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
    preserves = [ref.invariant("strict_receipt_json_integrity")]
}

ael.Operation(ref.component("ci_governance"), "check_local_path_leaks") {
    title = "Scan PR files for local path leaks"
    statement = "Collects PR-owned, git-modified, and base-ref diff text files and fails on any Windows drive or OS user/volume path prefix."
    effects = ["io", "blocking"]
    post = ["Returns (True, []) when zero scanned non-binary files match LOCAL_PATH_LEAK_RE."]
    errors = {
        path_leak_detected = "Returns (False, errors) with file:line and snippet of the first leaked path per offending file."
    }
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
}

ael.Operation(ref.component("ci_governance"), "verify_pr_gate") {
    title = "Run full PR hygiene verification gate"
    statement = "Executes patch integrity, Lean static audit, receipt schema validation, and local path-leak scanning, exiting non-zero on any failure."
    calls = [
        ref.component("ci_governance").operation("check_patches")
        ref.component("ci_governance").operation("check_formalization")
        ref.component("ci_governance").operation("check_receipt_jsons")
        ref.component("ci_governance").operation("check_local_path_leaks")
    ]
    effects = ["io", "blocking"]
    post = ["Returns exit code 0 iff all four independent hygiene gates succeed; never mutates repository files."]
    errors = {
        gate_failure = "Prints aggregated diagnostics from all failed checks to stderr and returns exit code 1."
    }
    satisfies = [ref.requirement("pr_hygiene_and_proof_gate")]
    preserves = [ref.invariant("lean_zero_sorry_standard_axioms"), ref.invariant("strict_receipt_json_integrity")]
}

# =============================================================================
# IMPLEMENTATION BINDINGS
# =============================================================================

impl.Bind(ref.component("ci_governance")) {
    owns = [
        impl.glob("scripts/verify_pr_receipts.py", purpose = "Automated PR hygiene, patch replay, Lean 4 static zero-sorry, receipt schema, and path-leak verifier.")
    ]
    code = [
        impl.file(".github/workflows/ci.yml", purpose = "GitHub Actions workflow wiring hygiene-and-python, lean4-exactness, and cpu-patch-replay CI jobs.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("strict_json_parse")) {
    code = [
        impl.symbol("strict_json_loads", file = "scripts/verify_pr_receipts.py", purpose = "Strict RFC-8259 JSON parser rejecting BOM, NaN/Inf, and duplicate keys.")
        impl.symbol("StrictJSONError", file = "scripts/verify_pr_receipts.py", purpose = "Typed exception raised on strict JSON violations.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("strip_lean_comments")) {
    code = [
        impl.symbol("strip_lean_comments", file = "scripts/verify_pr_receipts.py", purpose = "State-machine stripper handling Lean -- line comments, nested /- -/ blocks, and string escapes.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("check_patches")) {
    code = [
        impl.symbol("check_patches", file = "scripts/verify_pr_receipts.py", purpose = "Validates patches/*.patch naming, headers, hunks, and optional git apply --check replay.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("check_formalization")) {
    code = [
        impl.symbol("check_formalization", file = "scripts/verify_pr_receipts.py", purpose = "Audits formalization/**/*.lean for zero sorry, admit, and custom axioms.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("check_receipt_jsons")) {
    code = [
        impl.symbol("check_receipt_jsons", file = "scripts/verify_pr_receipts.py", purpose = "Validates non-legacy receipt JSONs against REQUIRED_RECEIPT_KEYS and path-leak rules.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("check_local_path_leaks")) {
    code = [
        impl.symbol("check_local_path_leaks", file = "scripts/verify_pr_receipts.py", purpose = "Scans PR-scoped non-binary files for local filesystem path leaks.")
        impl.symbol("_collect_pr_files", file = "scripts/verify_pr_receipts.py", purpose = "Collects explicit PR globs, formalization files, git status entries, and base-ref diffs.")
    ]
}

impl.Bind(ref.component("ci_governance").operation("verify_pr_gate")) {
    code = [
        impl.symbol("main", file = "scripts/verify_pr_receipts.py", purpose = "CLI entrypoint aggregating all four verification gates into a single exit status.")
    ]
    verified_by = [
        impl.file(".github/workflows/ci.yml", purpose = "Runs python scripts/verify_pr_receipts.py in hygiene-and-python, lean4-exactness, and cpu-patch-replay jobs.")
    ]
    unverified = [
        impl.Gap {
            reason = "CI runs verify_pr_receipts.py on the clean repository (positive path only); negative unit tests for rejected patches, BOM/duplicate JSON, and path leaks are absent."
        }
    ]
}
