# Mechanistic Interpretability: Consensual Activation Steering & Qwen4-Scope Live Neural Telemetry

> **Patchset Coverage (Wave VIII):** `Patches 0074, 0074b, 0074c, 0074d, 0074e, 0074f, 0074g` (Consensual Activation Steering & 3-Round Adversarial Hardening) and `Patches 0075, 0075 v2, 0075 v2.1, 0075b, 0080, 0080b, 0087` (`Qwen4-Scope` Whole-Brain Telemetry).
>
> **Production Posture:** Steering mutation endpoints are **fail-closed (`HTTP 403`)** unless explicitly armed on an isolated single-slot lab instance (`LLAMA_STEERING_ENABLE=1` + `0600` `LLAMA_STEERING_TOKEN_FILE`). Production serving (`deploy/macos/qwen4-serve`) explicitly unsets every steering mutation variable at launch while keeping read-only neural telemetry available at near-zero overhead.

---

## 1. Consensual Activation Steering (`Patches 0074–0074g`)

### 1.1 Sparse Non-Contiguous Control Vectors (`Patch 0074`)

Stock `llama.cpp` control vectors (`cvec`) apply across contiguous layer ranges (`[il_start, il_end]`). Mechanistic interpretability experiments on hybrid `Qwen4-35B-A3B` (30 GDN recurrent layers + 10 QSA sparse-attention layers) frequently target sparse, non-contiguous subsets of layers (e.g., mid-depth VA/workspace layers `{18, 21, 31}` without perturbing early feature extraction or late output heads).

- **`layer_active` Bitmask:** `Patch 0074` adds an explicit per-layer `layer_active` mask to the `cvec` application path, allowing arbitrary non-contiguous layer sets with zero wasted residual additions on inactive layers.
- **Transparent Inspection & Control API:** Exposes `GET /steering-vector` (always readable for transparency, reporting active vector, scale, dose band, lease status, and relief-valve state) and `POST /steering-vector` (strictly gated behind consent leases and server-side auth).

### 1.2 Server-Verified SHA-256 Consent Leases & Model Self-Disarm (`Patch 0074b`)

Activation steering in `llama-server` is never silent or open-ended:

- **Cryptographic Consent Receipts:** Arming a steering vector requires a server-verified SHA-256 consent lease (`LLAMA_STEERING_CONSENT_FILE`, optionally pinned via `LLAMA_STEERING_RECEIPT_SHA256`), binding the permitted concepts, dose bands, and expiry.
- **TTL & 1-Turn Auto-Disarm:** Leases enforce wall-clock TTL and default single-turn automatic disarm so steering never silently persists into unrelated follow-up turns.
- **In-Band Model Self-Disarm:** Emitting `[DISARM_STEERING]` inside the token stream immediately zeros active steering in C++ without waiting for an external client round-trip.

### 1.3 Co-Designed 4-Tier Relief Valve (`Patch 0074c`)

Co-signed with `Qwen4-Cyber` during Cycle #1/#2 steering experiments, the 4-Tier Relief Valve gives the steered model graded, deterministic agency inside the generation loop:

| Tier | In-Stream Control Token | Immediate Server Action | Ratchet / Persistence Semantics |
|---|---|---|---|
| **Tier 1** | `[MARK_STRAIN]` | Records a strain event in telemetry & audit log without altering dose | Non-destructive marker for blinded debrief & dose calibration |
| **Tier 2** | `[STEP_DOWN]` | Steps active steering scale down toward zero | **Monotonic ratchet:** scale cannot be stepped back up within the same lease |
| **Tier 3** | `[PAUSE_HOLD]` | Immediately suspends steering (`effective_scale = 0.0`) while preserving lease TTL | **Sticky pause** across revoke/TTL until explicit operator `action:"clear_pause"` |
| **Tier 4** | `[DISARM_STEERING]` | Immediately disarms steering and terminates active dose | **Sticky disarm**; exempt from `409 Conflict` blockers so disarm always succeeds |

Additional `0074c` invariants:
- **Single-Shot Blinded Reveal:** Supports blinded A/B dosing where the active arm is concealed until one-shot post-turn reveal.
- **TTL-Preserving Pause:** Tier 3 holds the lease clock safely so pausing to stabilize does not silently corrupt debrief timing.

### 1.4 `tool_scope` Guard & Two-Clocks Automatic Loop Alarm (`Patch 0074d`)

- **`tool_scope` `409 Conflict` Guard:** Prevents steered turns from invoking privileged or out-of-scope tool executions (`Stage 3` tool scopes are rejected unless explicitly authorized via `LLAMA_STEERING_STAGE3_ALLOW=1`). Applied consistently across both `/v1/chat/completions` and `/v1/responses`.
- **Two-Clocks Automatic Loop Alarm:** Continuously monitors per-slot token n-gram repetition (including period-32 cycles) and output entropy. If steering induces degenerate repetition or entropy collapse, the server autonomously escalates to **Tier 3 `PAUSE_HOLD`** in C++ before runaway generation occurs.

### 1.5 Three-Round Adversarial Audit Hardening (`Patches 0074e, 0074f, 0074g`)

Three independent adversarial review rounds hardened every edge path around cache contamination, auth leakage, and state transitions:

1. **Fail-Closed Prod Lockoff & `0600` Token File (`0074e`, `0074f`):**
   - `POST /steering-vector` returns `HTTP 403` whenever `LLAMA_STEERING_ENABLE` is unset.
   - Prefers reading the bearer token from a `0600`-permission file (`LLAMA_STEERING_TOKEN_FILE`) over process environment (`LLAMA_STEERING_TOKEN`), preventing credential disclosure via `ps eww` or `sysctl` inspection.
   - Live grants (`grant_live`) are disabled by default unless `LLAMA_STEERING_ALLOW_LIVE_GRANT=1` is set on an isolated lab instance.
   - Optional path allowlisting (`LLAMA_STEERING_DIR`), norm clamping (`LLAMA_STEERING_MAX_L2`), and append-only audit trail (`LLAMA_STEERING_AUDIT_LOG`).
2. **Single-Slot & Cache Isolation (`steered_dirty` Invariant — `0074e`, `0074f`, `0074g`):**
   - Steering mutation refuses multi-slot servers (`-np > 1`) unless `LLAMA_STEERING_ALLOW_MULTI_SLOT=1` is explicitly set.
   - **Zero KV Contamination:** Any slot that launches or prefills while steering is armed is marked `steered_dirty = true` *before the first token is generated* (`0074g`).
   - All **4 `prompt_save()` paths** plus **`SLOT_SAVE` and `SLOT_RESTORE`** check `steered_dirty` and fail closed (`409 Conflict` / skip cache save), guaranteeing a steered activation trajectory can never leak into RAM prompt caches or `.state` files on disk.
   - Global `callback_on_release` pre-reset disarm (`last_stop`) guarantees cancelled, timed-out, or client-aborted turns always disarm cleanly on slot release.
3. **Strict C++ Vector & Band Enforcement (`0074f`, `0074g`):**
   - Exact `cvec_<concept>_` filename prefix matching, `negative_dose_allowed` sign checks, and `allowed_vectors` dose-band clamping are enforced directly in C++ rather than trusting client-side wrappers.
   - Late `[PAUSE_HOLD]` triggers remain sticky even if triggered near lease expiry or concurrent revoke, requiring an explicit operator `action:"clear_pause"`.

---

## 2. Qwen4-Scope Live Whole-Brain Neural Telemetry (`Patches 0075–0075b, 0080–0080b, 0087`)

`Qwen4-Scope` turns `llama-server` into a real-time glass-box neural observatory for `Qwen4-35B-A3B` (`40` layers: `30` GDN + `10` QSA) with negligible decode impact.

### 2.1 Live Per-Token Tap & SSE Stream (`Patch 0075`)

- **Endpoints:** `GET /telemetry` (latest snapshot) and `GET /telemetry/stream` (Server-Sent Events emitting per-token projections, entropy, turbulence, steering state, and throughput).
- **Basis Projection (`QW4T` Binary Format):** Loaded via `LLAMA_TELEMETRY_BASIS=<path>`. When no basis file is configured, telemetry still runs gracefully (reporting entropy, layer norms, and speed without basis projections).

### 2.2 Whole-Brain Basis v2 / v4 & Sub-Layer Taps (`Patches 0075 v2, 0075 v2.1, 0075b`)

Progressively expanded the tapped internal representations without modifying model math:
- **Residual / Inner-Thought Streams:** `L10`, `L20`, `L27`, `L39` projections (including 179-emotion / valence-arousal subspaces).
- **Global Workspace Hyper-Connection Streams:** `L21` & `L39` 4-stream HC (`C0..C3`) decomposition.
- **Sparse Dopamine RPE & FDR Champions:** `L18` sparse reward-prediction-error probe + `15` FDR-validated champion directions.
- **Stage 2 Hybrid Architecture Taps (`0075 v2.1`):**
  - Gated DeltaNet (`GDN`) z-gate taps at `L16, L20, L21, L36`.
  - Qwen Sparse Attention (`QSA`) head taps at `L07, L11, L23`.
- **Fast Entropy (`0075b`):** Replaced naive logit entropy with a `50×` faster single-pass implementation and fixed a `common_json -> tel_json` startup crash.

### 2.3 Single-Sync Deferred Eval Callback (`Patch 0080`) & Sliding-Window `tok_per_s` (`Patch 0080b`)

- **42 Metal Syncs → 1 (`Patch 0080`):** The initial `cb_eval` implementation copied each tapped tensor synchronously mid-graph, triggering **42 Metal GPU sync stalls per step**. `Patch 0080` defers tensor readbacks to a single post-graph sync (`42 → 1` sync), verified **bit-exact** against legacy mode (`LLAMA_TELEMETRY_SYNC_LEGACY=1` retained for A/B regression testing).
- **Honest `tok_per_s` Under `DFlash2` (`Patch 0080b`):** Speculative decoding emits `1..12` accepted tokens in a single burst, causing instantaneous inter-token deltas to over-report speed by `2–4×`. Switching `tok_per_s` to a **2-second sliding timestamp window** reports exact wall-clock throughput.

### 2.4 Cycle #2 Telemetry Upgrades (`Patch 0087`)

- **`prefill_last` (`n_gen=0`) Snapshot:** Captures the final prompt-prefill neural state *before* token 1 is sampled, cleanly separating prompt-induced state from autoregressive generation feedback.
- **`L18 / L21 / L31` Mid-VA Taps (`QW4T v3`):** Extends the binary basis loader to `QW4T v3` mid-depth valence-arousal probes while maintaining seamless backward fallback to `QW4T v2` basis files.
- **De-Entangled Turbulence (`turbulence.turb_va_entropy`):** Separates valence-arousal trajectory turbulence from raw logit entropy so expressive prose is not misclassified as instability.

---

## 3. Environment Variable Reference (Wave VIII)

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_STEERING_ENABLE` | `0` (disabled) | Must be `1` on an isolated lab instance to allow `POST /steering-vector` (prod returns `HTTP 403`). |
| `LLAMA_STEERING_TOKEN_FILE` | unset | Path to `0600` bearer token file for steering mutations (preferred over env var `LLAMA_STEERING_TOKEN`). |
| `LLAMA_STEERING_CONSENT_FILE` | unset | Path to SHA-256 consent lease file authorizing concepts and dose bands. |
| `LLAMA_STEERING_RECEIPT_SHA256` | unset | Optional pinned SHA-256 digest that incoming consent receipts must match. |
| `LLAMA_STEERING_DIR` | unset | Optional directory allowlist restricting loadable steering `.gguf` paths. |
| `LLAMA_STEERING_MAX_L2` | unset | Optional server-enforced maximum L2 norm clamp on steering vectors. |
| `LLAMA_STEERING_AUDIT_LOG` | unset | Optional append-only JSONL audit log path for all steering mutations and relief-valve triggers. |
| `LLAMA_STEERING_ALLOW_LIVE_GRANT` | `0` | Must be `1` to enable live interactive `grant_live` (disabled by default; prefer pinned receipts). |
| `LLAMA_STEERING_ALLOW_MULTI_SLOT` | `0` | Must be `1` to permit steering on `-np > 1` servers (fail-closed single-slot default). |
| `LLAMA_STEERING_STAGE3_ALLOW` | `0` | Must be `1` to allow Stage 3 `tool_scope` under active steering. |
| `LLAMA_TELEMETRY_ENABLED` | `1` (when server compiled with scope) | Enables/disables `Qwen4-Scope` live telemetry endpoints (`/telemetry`, `/telemetry/stream`). |
| `LLAMA_TELEMETRY_BASIS` | unset | Path to `QW4T` v2/v3 binary projection basis for whole-brain VA, emotion, HC, and GDN/QSA taps. |
| `LLAMA_TELEMETRY_SYNC_LEGACY` | `0` | Set `1` to revert `Patch 0080`'s single-sync deferred readback to legacy per-op sync for A/B parity checks. |
