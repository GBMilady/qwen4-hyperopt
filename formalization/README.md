# Formal Exactness & Conservation Proofs (`qwen4-hyperopt` × DarkSnail)

Self-contained **Lean 4** (`leanprover/lean4:v4.36.0`, zero Mathlib / external package dependencies, `autoImplicit = false`) machine-checked proofs for the exactness, lower-bound pruning, disjoint Morse-MAD shielding, and CVSA proxy coverage invariants across `qwen4-hyperopt` Patches `0009`, `0028`, `0055`, `0057`, `0061`, and `Patch 0064` (contributed by `@sneed-and-feed` in [PR #1](https://github.com/GBMilady/qwen4-hyperopt/pull/1)).

Because the project depends only on Lean 4 core (`Init`/`Std`), a full clean `lake build` compiles from scratch in ~3.5 seconds locally and under 30 seconds on GitHub Actions.

## Quick Verification

```bash
cd formalization
lake build
```

To re-run the kernel axiom audit across all 28 headline theorems:

```bash
lake env lean --stdin <<'EOF'
import HyperoptExactness
open Qwen4Hyperopt.Exactness
#print axioms q8_nibble_split_exact
#print axioms q8_hi_nibble_residual_bounds
#print axioms bitplane_nibble_decomp_dot
#print axioms bitplane_v1_l1_error_bound
#print axioms bitplane_v2_cauchy_schwarz_bound
#print axioms bitplane_v2_grouped_cauchy_schwarz_bound
#print axioms bitplane_v2_fp16_activation_bound
#print axioms bitplane_v2_patch0061_fp16_constant
#print axioms bitplane_pruning_preserves_exact_argmax
#print axioms bitplane_v1_argmax_exact
#print axioms bitplane_v2_argmax_exact
#print axioms li_topk_lower_bound_pruning_exact
#print axioms li_fused_survivor_topk_equiv
#print axioms li_topk_early_exit_sound
#print axioms li_multihead_early_exit_sound
#print axioms lark_morse_shield_budget_conservation
#print axioms morse_rejects_monotone_ramp
#print axioms morse_rejects_flat_plateau
#print axioms morse_strictly_positive_on_spike
#print axioms morse_prod_pos_iff_strict_extremum
#print axioms morse_peak_affine_invariance
#print axioms mad_zscore_affine_invariance
#print axioms morse_mad_gate_affine_invariance
#print axioms cvsa_coverage_bounds
#print axioms cvsa_coverage_strict_mono_add
#print axioms cvsa_coverage_mono_subset
#print axioms cvsa_residual_error_identity
#print axioms cvsa_residual_error_diam_bound
EOF
```

## Theorem Inventory (`HyperoptExactness.lean`, 891 LOC)

`HyperoptExactness.lean` contains **72 theorems** (**28 headline theorems** across 4 families + **44 self-contained supporting lemmas** over `Rat`/`Int`/`Nat`/`Fin`). All theorems compile with **0 `sorry`**, **0 `admit`**, **0 custom axioms**, **0 warnings**, and `autoImplicit = false`. Every headline theorem depends strictly on standard Lean 4 kernel axioms (`[propext, Classical.choice, Quot.sound]`; `lark_morse_shield_budget_conservation` uses only `[propext, Quot.sound]`).

### Family 1 — Exact 2-Stage Bit-Plane Q8_0 LM Head Argmax Preservation (`Patches 0009, 0028, 0061`)

| Theorem | Models | Statement Summary |
|---|---|---|
| `q8_nibble_split_exact` | `kernel_bp_repack_q8_0` / `k_bp_repack_q8_0` | Exact identity `d * q = d * (16 * h) + d * (q - 16 * h)`. |
| `q8_hi_nibble_residual_bounds` | `h = clamp((q + 8) >> 4, -8, 7)` | For `-128 ≤ q ≤ 119`, `-8 ≤ q - 16h ≤ 7`; across all signed `int8_t` (`[-128, 127]`), `-8 ≤ q - 16h ≤ 15`. |
| `bitplane_nibble_decomp_dot` | Stage 1 vs exact Q8_0 dot | `dot(x, w) - dot(x, w_hi) = dot(x, w_lo)` for `w = w_hi + w_lo`. |
| `bitplane_v1_l1_error_bound` | V1 L1 nibble pruning | `|dot(x, w) - dot(x, w_hi)| ≤ ∑ |x_i| · B_lo_i` whenever `|w_lo_i| ≤ B_lo_i`. |
| `bitplane_v2_cauchy_schwarz_bound` | V2 Cauchy-Schwarz pruning | Self-contained discrete Cauchy-Schwarz: `(dot(x, w) - dot(x, w_hi))² ≤ ‖x‖₂² · ‖w_lo‖₂²`, yielding `|err| ≤ U` for any `U ≥ 0` with `U² ≥ ‖x‖₂² · ‖w_lo‖₂²`. |
| `bitplane_v2_grouped_cauchy_schwarz_bound` | 256-elem group norms `rho_lo[g] · xnorm[g]` | Summing per-group rounded-up Cauchy-Schwarz bounds across `G` groups of size `B` is sound. |
| `bitplane_v2_fp16_activation_bound` | Patch 0028 (`dp4a` `qy`) & Patch 0061 (`half4(x)`) | Exact 2-term decomposition `dot(x, w) - dot(x_hat, w_hi) = dot(x, w_lo) + dot(x - x_hat, w_hi)` bounded by `err_lo + err_act`. |
| `bitplane_v2_patch0061_fp16_constant` | Patch 0061 `724.08f * sqrt(d2_row) * x_fp16_err` | Proves `32 · 128² = 524288 < 724.08²`, certifying the exact Metal half-MMA slack constant `724.08f`. |
| `bitplane_pruning_preserves_exact_argmax` | `kernel_bp_filter` / `k_bp_filter` | Any sound upper bound `score j ≤ ub j` with `thresh = score seed - margin` (`margin ≥ 0`) preserves exact first-index argmax `r_star` (including tie-breaking). |
| `bitplane_v1_argmax_exact` | End-to-end V1 LM head | V1 L1-pruned Stage 2 recovers the exact first-index argmax. |
| `bitplane_v2_argmax_exact` | End-to-end V2 LM head | V2 Cauchy-Schwarz + quantized-activation Stage 2 recovers the exact first-index argmax. |

### Family 2 — Exact In-Register Fused `LIGHTNING_INDEXER` + `TOP_K` Pruning (`Patches 0055, 0057`)

| Theorem | Models | Statement Summary |
|---|---|---|
| `li_topk_lower_bound_pruning_exact` | `kernel_li_seed_select_thresh` + pruned scan | If `|{j ∈ seen | s(j) ≥ τ}| ≥ k`, every block `i` with `s(i) < τ` has `≥ k` strictly higher-scoring blocks and cannot enter any exact top-`k` set. |
| `li_fused_survivor_topk_equiv` | Stage 3 survivor filter + Stage 4 finalize | Exact top-`k` over compact survivors `{i | s(i) ≥ τ}` is mathematically equivalent (`↔`) to exact top-`k` over the full `N`-block score buffer. |
| `li_topk_early_exit_sound` | Chunked/partial register score early exit | If `s_partial(i) + tail_ub(i) < τ` with `s_tail(i) ≤ tail_ub(i)`, early skipping `i` preserves exact top-`k`. |
| `li_multihead_early_exit_sound` | 4-head `∑ w_h · ReLU(q_h · k)` | Multi-head specialization for non-negative head weights `w_h ≥ 0`. |

### Family 3 — `Patch 0064` Disjoint Morse-MAD Peak Shielding (DarkSnail)

| Theorem | Models | Statement Summary |
|---|---|---|
| `lark_morse_shield_budget_conservation` | `GGML_TOP_K_MORSE_SHIELD` slot replacement | Evicting `M` slots inside a `k`-element top-`k` set and inserting `M` strictly disjoint Morse-shield slots guarantees `M ≤ k`, zero duplicate indices, and exact cardinality `k` (zero OOD softmax dilution). |
| `morse_rejects_monotone_ramp` | 3-point discrete Morse filter | On ascending or descending monotone ramps, `(v_i - v_{i-1})(v_i - v_{i+1}) ≤ 0`. |
| `morse_rejects_flat_plateau` | Code/distractor plateau rejection | On flat plateaus or plateau edges (`v_{i-1} = v_i` or `v_i = v_{i+1}`), `(v_i - v_{i-1})(v_i - v_{i+1}) = 0`. |
| `morse_strictly_positive_on_spike` | Isolated needle spike activation | On strict local peaks (`v_{i-1} < v_i` and `v_{i+1} < v_i`), `(v_i - v_{i-1})(v_i - v_{i+1}) > 0`. |
| `morse_prod_pos_iff_strict_extremum` | Exact Morse sign characterization | `(v_i - v_{i-1})(v_i - v_{i+1}) > 0` iff `v_i` is a strict local peak or trough. |
| `morse_peak_affine_invariance` | Score-scale invariance | Under `v ↦ a·v + b` (`a > 0`), the Morse product scales by `a² > 0` and the strict peak set is invariant. |
| `mad_zscore_affine_invariance` | MAD z-score normalization | Under `v ↦ a·v + b` (`a > 0`), `|v' - med'| = a·|v - med|` and `(v' - med') / (a·mad) = (v - med) / mad`. |
| `morse_mad_gate_affine_invariance` | Combined Patch 0062 gate | Combined Morse-peak + MAD z-score gate is invariant under all positive affine score rescalings. |

### Family 4 — `Patch 0064` CVSA Proxy Coverage Invariants (DarkSnail)

| Theorem | Models | Statement Summary |
|---|---|---|
| `cvsa_coverage_bounds` | `GGML_TOP_K_CVSA_STATS` mass ratio `W_sel / W_all` | For positive weights `w_i > 0` and non-empty `sel`, `0 < cov ≤ 1` and `cov = 1 ↔ ∀ i, sel i = true`. |
| `cvsa_coverage_strict_mono_add` | Runner-up block expansion | Adding any previously unselected positive-weight block `r` yields `W_sel' = W_sel + w_r` and strictly increases coverage (`cov < cov' ≤ 1`). |
| `cvsa_coverage_mono_subset` | General superset expansion | Any superset selection satisfies `cov(sel) ≤ cov(sel') ≤ 1`. |
| `cvsa_residual_error_identity` | Exact attention residual | Proves `W_all · (o_sel - o_full) = ∑_{i ∉ sel} w_i · (o_sel - v_i)` and `o_sel - o_full = (1 - cov) · (o_sel - o_comp)`. |
| `cvsa_residual_error_diam_bound` | CertKV / CVSA contraction bound | Proves `|o_sel - v_j| ≤ diam` and `|o_sel - o_full| ≤ (1 - cov) · diam(V)` directly from finite positive weights `w` and values `v`. |

## Scope & Modeling Note

All proofs operate over exact rational (`Rat`) and integer (`Int`/`Nat`) arithmetic in Lean 4. They certify the exact algebraic soundness of the pruning bounds, bit-plane constants (`724.08² > 524288`), streaming top-`k` threshold invariants, disjoint shielding budget conservation, and CVSA residual error contraction. Runtime CUDA/Metal kernels additionally use directed FP16 round-up (`__float2half_ru` / `bp_f32_to_f16_round_up`) and additive safety margins (`+ 1e-3f`) to absorb IEEE-754 floating-point rounding.
