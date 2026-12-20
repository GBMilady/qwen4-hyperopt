#!/usr/bin/env python3
"""
Automated PR Hygiene, Patch Integrity, Lean 4 Zero-Sorry & Receipt Schema Verifier
for qwen4-hyperopt (adapted from DarkSnail Wave 2 CI gatekeeping).

Checks:
  1. patches/*.patch : Naming convention, non-empty diff, valid git patch headers,
                       and optional --check-replay <llama.cpp-dir> verification.
  2. formalization/*.lean : Zero `sorry`, zero `admit`, zero `axiom ` declarations
                            outside Lean 4 line/nested-block comments.
  3. New benchmark/receipt JSON files : Strict RFC-8259 parsing (no NaN/Inf/dup keys)
                                        and required schema keys (`schema_version`,
                                        `git_commit`, `execution_tier`, `results`).
  4. Zero local filesystem path leaks across PR-added/modified text files
     (Windows drive paths, macOS user/volume mounts, Linux user home prefixes).

Exit codes:
  0 : All checks passed.
  1 : One or more checks failed (diagnostics printed to stdout/stderr).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

PATCH_NAME_RE = re.compile(r"^\d{4}-[A-Za-z0-9._-]+\.patch$")
HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")

# Matches local filesystem path leaks without false-positiving on URLs (https://...)
# and without embedding literal forbidden prefixes in this file.
LOCAL_PATH_LEAK_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])[A-Za-z]:[/\\]"
    r"|(?<![A-Za-z0-9_])/(?:Users|Volumes|home)/)"
)

REQUIRED_RECEIPT_KEYS: Tuple[str, ...] = (
    "schema_version",
    "git_commit",
    "execution_tier",
    "results",
)

IGNORED_DIRS: Set[str] = {
    ".git",
    ".gen",
    ".lake",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    "venv",
    "llama.cpp",
}

BINARY_SUFFIXES: Set[str] = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".ico",
    ".pdf",
    ".olean",
    ".ilean",
    ".ltar",
    ".o",
    ".a",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".npz",
    ".npy",
    ".state",
    ".gguf",
    ".safetensors",
    ".tar",
    ".gz",
    ".zip",
}


class StrictJSONError(ValueError):
    """Raised when a JSON payload violates strict RFC-8259 rules."""


def strict_json_loads(raw: str) -> Any:
    if raw.startswith("\ufeff"):
        raise StrictJSONError("UTF-8 BOM is not permitted in receipt JSON")

    def _reject_constant(val: str) -> Any:
        raise StrictJSONError(f"Non-RFC-8259 numeric constant not allowed: {val}")

    def _no_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        obj: Dict[str, Any] = {}
        for k, v in pairs:
            if k in obj:
                raise StrictJSONError(f"Duplicate JSON key detected: {k!r}")
            obj[k] = v
        return obj

    try:
        return json.loads(
            raw,
            parse_constant=_reject_constant,
            object_pairs_hook=_no_duplicate_keys,
        )
    except StrictJSONError:
        raise
    except json.JSONDecodeError as exc:
        raise StrictJSONError(f"Invalid JSON: {exc}") from exc


def strip_lean_comments(source: str) -> str:
    """
    Strip Lean 4 line comments (`-- ...`) and arbitrarily nested block comments
    (`/- ... -/`) while respecting double-quoted string literals.
    """
    out: List[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    in_string = False

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                i += 2
            else:
                if ch == "\n":
                    out.append("\n")
                i += 1
            continue

        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            else:
                if ch == '"':
                    in_string = False
                i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "-":
            block_depth = 1
            i += 2
        elif ch == "-" and nxt == "-":
            # Skip to end of line
            while i < n and source[i] != "\n":
                i += 1
        else:
            out.append(ch)
            i += 1

    return "".join(out)


def check_patches(
    repo_root: Path,
    check_replay_dir: Optional[Path] = None,
    replay_glob: str = "0064-*.patch",
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    patches_dir = repo_root / "patches"
    if not patches_dir.is_dir():
        return False, ["Missing patches/ directory"]

    patch_files = sorted(patches_dir.glob("*.patch"))
    if not patch_files:
        return False, ["No *.patch files found in patches/"]

    for p in patch_files:
        if not PATCH_NAME_RE.match(p.name):
            errors.append(f"Invalid patch filename format: patches/{p.name}")
            continue
        raw = p.read_text(encoding="utf-8", errors="replace")
        if not raw.strip():
            errors.append(f"Empty patch file: patches/{p.name}")
            continue
        has_diff_git = "diff --git " in raw
        has_hunk = re.search(r"^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@", raw, flags=re.M) is not None
        has_headers = ("--- " in raw) and ("+++ " in raw)
        has_from_or_diff = raw.startswith("From ") or has_diff_git
        if not (has_from_or_diff and has_diff_git and has_headers and has_hunk):
            errors.append(
                f"Malformed git patch headers/hunks in patches/{p.name} "
                f"(from_or_diff={has_from_or_diff}, diff_git={has_diff_git}, "
                f"headers={has_headers}, hunk={has_hunk})"
            )

    if check_replay_dir is not None:
        if not (check_replay_dir / ".git").exists():
            errors.append(f"--check-replay target is not a git repo: {check_replay_dir}")
        else:
            replay_files = sorted(patches_dir.glob(replay_glob))
            if not replay_files:
                errors.append(f"No patches matched --replay-glob={replay_glob!r} for replay check")
            for p in replay_files:
                proc = subprocess.run(
                    ["git", "-C", str(check_replay_dir), "apply", "--check", str(p.resolve())],
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    msg = (proc.stderr or proc.stdout).strip().splitlines()[:4]
                    errors.append(
                        f"git apply --check failed for patches/{p.name}: {' | '.join(msg)}"
                    )

    print(
        f"[{'PASS' if not errors else 'FAIL'}] Patch integrity: checked {len(patch_files)} patch(es)"
        + (f" + replay({replay_glob})" if check_replay_dir is not None else "")
    )
    return len(errors) == 0, errors


def check_formalization(
    repo_root: Path,
    require_formalization: bool = True,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    form_dir = repo_root / "formalization"
    if not form_dir.is_dir():
        if require_formalization:
            print("[FAIL] Lean 4 formalization: missing formalization/ directory")
            return False, ["Missing formalization/ directory"]
        print("[SKIP] Lean 4 formalization: formalization/ not present (--allow-missing-formalization)")
        return True, []

    lean_files = sorted(
        p for p in form_dir.rglob("*.lean")
        if not any(part in IGNORED_DIRS for part in p.relative_to(form_dir).parts)
    )
    if not lean_files:
        if require_formalization:
            print("[FAIL] Lean 4 formalization: no .lean files found under formalization/")
            return False, ["No .lean files found under formalization/"]
        print("[SKIP] Lean 4 formalization: no .lean files yet (--allow-missing-formalization)")
        return True, []

    total_decls = 0
    for lf in lean_files:
        rel = lf.relative_to(repo_root).as_posix()
        raw = lf.read_text(encoding="utf-8")
        clean = strip_lean_comments(raw)

        sorry_hits = re.findall(r"\bsorry\b", clean)
        admit_hits = re.findall(r"\badmit\b", clean)
        axiom_hits = re.findall(r"^\s*(?:private\s+|protected\s+)?axiom\s+\S+", clean, flags=re.M)
        decls = re.findall(
            r"^\s*(?:private\s+|protected\s+|noncomputable\s+)?(?:theorem|lemma|def|structure|inductive)\s+\w+",
            clean,
            flags=re.M,
        )
        total_decls += len(decls)

        if sorry_hits:
            errors.append(f"{rel}: found {len(sorry_hits)} forbidden `sorry` token(s)")
        if admit_hits:
            errors.append(f"{rel}: found {len(admit_hits)} forbidden `admit` token(s)")
        if axiom_hits:
            errors.append(f"{rel}: found {len(axiom_hits)} forbidden custom `axiom` declaration(s)")
        if len(decls) == 0:
            errors.append(f"{rel}: contains 0 theorem/lemma/def/structure declarations")

    print(
        f"[{'PASS' if not errors else 'FAIL'}] Lean 4 static audit: {len(lean_files)} file(s), "
        f"{total_decls} declarations, 0 sorry/admit/axiom"
        if not errors
        else f"[FAIL] Lean 4 static audit: {len(errors)} violation(s) across {len(lean_files)} file(s)"
    )
    return len(errors) == 0, errors


def _is_legacy_benchmark_json(rel_posix: str) -> bool:
    return bool(re.match(r"^benchmarks/20261210_.*\.json$", rel_posix))


def check_receipt_jsons(
    repo_root: Path,
    extra_receipts: Sequence[Path] = (),
    strict_all_json: bool = False,
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    candidates: List[Path] = []

    for subdir in ("benchmarks", "results"):
        d = repo_root / subdir
        if d.is_dir():
            for jf in sorted(d.rglob("*.json")):
                rel = jf.relative_to(repo_root).as_posix()
                if not strict_all_json and _is_legacy_benchmark_json(rel):
                    continue
                candidates.append(jf)

    for p in extra_receipts:
        if p not in candidates:
            candidates.append(p)

    for jf in candidates:
        rel = jf.relative_to(repo_root).as_posix() if jf.is_relative_to(repo_root) else jf.name
        if not jf.is_file():
            errors.append(f"Receipt JSON not found: {rel}")
            continue
        raw = jf.read_text(encoding="utf-8")
        try:
            data = strict_json_loads(raw)
        except StrictJSONError as exc:
            errors.append(f"{rel}: {exc}")
            continue

        if not isinstance(data, dict):
            errors.append(f"{rel}: root JSON value must be an object")
            continue

        missing = [k for k in REQUIRED_RECEIPT_KEYS if k not in data]
        if missing:
            errors.append(f"{rel}: missing required receipt schema key(s): {missing}")
            continue

        for sk in ("schema_version", "git_commit", "execution_tier"):
            val = data[sk]
            if not isinstance(val, str) or not val.strip():
                errors.append(f"{rel}: field '{sk}' must be a non-empty string")
        if isinstance(data["git_commit"], str) and not HEX_SHA_RE.fullmatch(data["git_commit"].strip()):
            errors.append(f"{rel}: field 'git_commit' must be a 7-40 hex SHA, got {data['git_commit']!r}")
        if not isinstance(data["results"], (dict, list)) or len(data["results"]) == 0:
            errors.append(f"{rel}: field 'results' must be a non-empty object or array")

        leak = LOCAL_PATH_LEAK_RE.search(raw)
        if leak is not None:
            errors.append(f"{rel}: local filesystem path leak detected near {leak.group(0)!r}")

    print(
        f"[{'PASS' if not errors else 'FAIL'}] Receipt JSON schema check: validated {len(candidates)} new receipt(s)"
    )
    return len(errors) == 0, errors


def _collect_pr_files(repo_root: Path, base_ref: Optional[str]) -> List[Path]:
    found: Set[Path] = set()

    # 1. Always include PR-introduced / PR-owned paths when present
    explicit_globs = [
        "PR_DESCRIPTION.md",
        ".github/workflows/*.yml",
        ".github/workflows/*.yaml",
        "patches/0062-*.patch",
        "docs/architecture/darksnail-*.md",
        "scripts/bench_morse_cvsa_replay.py",
        "scripts/ig_head_calibrate.py",
        "scripts/verify_pr_receipts.py",
    ]
    for pattern in explicit_globs:
        for p in repo_root.glob(pattern):
            if p.is_file():
                found.add(p.resolve())

    form_dir = repo_root / "formalization"
    if form_dir.is_dir():
        for p in form_dir.rglob("*"):
            if p.is_file() and not any(part in IGNORED_DIRS for part in p.relative_to(form_dir).parts):
                found.add(p.resolve())

    # 2. Include all currently modified / untracked files from git status
    try:
        st = subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for line in st.splitlines():
            if len(line) < 4:
                continue
            rel = line[3:].strip()
            if " -> " in rel:
                rel = rel.split(" -> ", 1)[1].strip()
            rel = rel.strip('"')
            p = repo_root / rel
            if p.is_file():
                found.add(p.resolve())
            elif p.is_dir():
                for child in p.rglob("*"):
                    if child.is_file() and not any(
                        part in IGNORED_DIRS for part in child.relative_to(repo_root).parts
                    ):
                        found.add(child.resolve())
    except Exception:
        pass

    # 3. Include files changed since base_ref if supplied
    if base_ref:
        try:
            diff_out = subprocess.check_output(
                ["git", "-C", str(repo_root), "diff", "--name-only", base_ref],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            for rel in diff_out.splitlines():
                p = repo_root / rel.strip()
                if p.is_file():
                    found.add(p.resolve())
        except Exception:
            pass

    out: List[Path] = []
    for p in sorted(found):
        if p.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            rel_parts = p.relative_to(repo_root.resolve()).parts
            if any(part in IGNORED_DIRS for part in rel_parts):
                continue
        except ValueError:
            pass
        out.append(p)
    return out


def check_local_path_leaks(repo_root: Path, base_ref: Optional[str] = None) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    files = _collect_pr_files(repo_root, base_ref=base_ref)
    for fpath in files:
        rel = (
            fpath.relative_to(repo_root.resolve()).as_posix()
            if fpath.is_relative_to(repo_root.resolve())
            else fpath.name
        )
        raw = fpath.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(raw.splitlines(), start=1):
            m = LOCAL_PATH_LEAK_RE.search(line)
            if m is not None:
                snippet = line.strip()[:100]
                errors.append(f"{rel}:{lineno}: local path leak ({m.group(0)!r}) in `{snippet}`")
                break

    print(
        f"[{'PASS' if not errors else 'FAIL'}] Zero local path leaks: scanned {len(files)} PR file(s)"
    )
    return len(errors) == 0, errors


def check_1m_cold_ubatch_guard(repo_root: Path) -> Tuple[bool, List[str]]:
    """Static regression gate: ensure run_qwen4_m3pro.sh auto-unclamps LLAMA_QSA_COLD_MAX_UBATCH=512
    for <=2M cold-KV contexts so Patch 0061's 63-tok ultra-long-ctx clamp cannot silently regress 1M prefill."""
    errors: List[str] = []
    launcher = repo_root / "scripts" / "run_qwen4_m3pro.sh"
    if not launcher.is_file():
        errors.append("scripts/run_qwen4_m3pro.sh missing (cannot verify 1M cold-KV ubatch guard)")
    else:
        text = launcher.read_text(encoding="utf-8", errors="replace")
        if "LLAMA_QSA_COLD_MAX_UBATCH" not in text:
            errors.append(
                "scripts/run_qwen4_m3pro.sh missing LLAMA_QSA_COLD_MAX_UBATCH auto-unclamp "
                "(1M cold-KV prefill silently clamps to 63-tok ubatches without it!)"
            )
        if "--cold-max-ubatch" not in text:
            errors.append("scripts/run_qwen4_m3pro.sh missing --cold-max-ubatch CLI override")
        if "LLAMA_QSA_COLD_MAX_UBATCH:-512" not in text:
            errors.append(
                "scripts/run_qwen4_m3pro.sh must default LLAMA_QSA_COLD_MAX_UBATCH to 512 for <=2M ctx"
            )

    bench = repo_root / "scripts" / "bench_suite.py"
    if bench.is_file():
        btext = bench.read_text(encoding="utf-8", errors="replace")
        if "run_prefill_1m_regression" not in btext or "--prefill-1m-regression" not in btext:
            errors.append("scripts/bench_suite.py missing --prefill-1m-regression live A/B harness")

    print(
        f"[{'PASS' if not errors else 'FAIL'}] 1M cold-KV prefill ubatch regression guard"
    )
    return len(errors) == 0, errors


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify qwen4-hyperopt PR patch hygiene, Lean 4 zero-sorry, receipt JSON schema, and zero local path leaks."
    )
    parser.add_argument(
        "--repo-root",
        type=str,
        default="",
        help="Repository root (default: parent of scripts/).",
    )
    parser.add_argument(
        "--check-replay",
        type=str,
        default="",
        help="Optional path to a llama.cpp git checkout to test `git apply --check`.",
    )
    parser.add_argument(
        "--replay-glob",
        type=str,
        default="0064-*.patch",
        help="Patch filename glob under patches/ for --check-replay (default: 0064-*.patch).",
    )
    parser.add_argument(
        "--receipt",
        action="append",
        default=[],
        help="Additional receipt JSON path(s) to validate against unified schema.",
    )
    parser.add_argument(
        "--base-ref",
        type=str,
        default="",
        help="Optional git base ref (e.g. origin/main) to include diff files in path-leak scan.",
    )
    parser.add_argument(
        "--allow-missing-formalization",
        action="store_true",
        help="Do not fail if formalization/ does not exist yet.",
    )
    parser.add_argument(
        "--strict-all-json",
        action="store_true",
        help="Also enforce Wave 2 schema on legacy benchmarks/20261210_*.json files.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve() if args.repo_root else Path(__file__).resolve().parent.parent
    replay_dir = Path(args.check_replay).resolve() if args.check_replay else None
    extra_receipts = [Path(r).resolve() for r in args.receipt]

    print(f"=== qwen4-hyperopt PR Hygiene & Receipt Integrity Verifier ===")
    all_errors: List[str] = []

    ok1, err1 = check_patches(repo_root, check_replay_dir=replay_dir, replay_glob=args.replay_glob)
    all_errors.extend(err1)

    ok2, err2 = check_formalization(repo_root, require_formalization=not args.allow_missing_formalization)
    all_errors.extend(err2)

    ok3, err3 = check_receipt_jsons(
        repo_root,
        extra_receipts=extra_receipts,
        strict_all_json=args.strict_all_json,
    )
    all_errors.extend(err3)

    ok4, err4 = check_local_path_leaks(repo_root, base_ref=args.base_ref or None)
    all_errors.extend(err4)

    ok5, err5 = check_1m_cold_ubatch_guard(repo_root)
    all_errors.extend(err5)

    if all_errors:
        print("\nVerification FAILED with diagnostics:", file=sys.stderr)
        for e in all_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print("[PASS] All PR hygiene & receipt integrity gates passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
