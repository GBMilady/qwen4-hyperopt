/-!
# Qwen4-Hyperopt × DarkSnail: Machine-Checked Exactness & Conservation Theorems

Pure Lean 4 (zero external / Mathlib dependencies, `autoImplicit = false`) formalization
of four exactness, pruning, shielding, and coverage families in `qwen4-hyperopt`
(Patches 0009, 0028, 0055, 0057, 0061) and `Patch 0062` (DarkSnail Morse-MAD + CVSA):

1. **Family 1 — Exact 2-Stage Bit-Plane Q8_0 LM Head Argmax Preservation (Patches 0009, 0028, 0061)**:
   Nibble decomposition, V1 L1 & V2 discrete Cauchy–Schwarz bounds (including grouped 256-elem
   norms, quantized activation slack, and Patch 0061's `724.08f` constant `524288 < 724.08²`),
   and exact first-index argmax preservation.
2. **Family 2 — Exact In-Register Fused `LIGHTNING_INDEXER` + `TOP_K` Pruning (Patches 0055, 0057)**:
   Streaming seed-threshold lower-bound pruning, zero-approximation equivalence to full score
   materialization, and partial-sum / multi-head ReLU upper-bound early-exit soundness.
3. **Family 3 — Patch 0062 Disjoint Morse-MAD Peak Shielding (DarkSnail)**:
   `LARK` zero-dilution budget conservation & disjointness, 3-point discrete Morse rejection of
   monotone ramps and flat plateaus vs. strict positivity on spikes, and positive affine
   invariance of the combined Morse-MAD gate.
4. **Family 4 — Patch 0062 CVSA Proxy Coverage Invariants (DarkSnail)**:
   Finite positive-weight partition-mass coverage `0 < cov ≤ 1`, strict runner-up monotonicity,
   and the exact finite-sum residual attention identity & diameter contraction bound
   `|o_sel - o_full| ≤ (1 - cov) · diam(V)`.
-/

namespace Qwen4Hyperopt.Exactness

-- ============================================================================
-- Section 0: Self-Contained Rational, Summation & Finite-Count Primitives
-- ============================================================================

def rat_abs (x : Rat) : Rat := if 0 ≤ x then x else -x
def rat_max (a b : Rat) : Rat := if a ≤ b then b else a
def rat_relu (x : Rat) : Rat := rat_max 0 x

theorem rat_abs_nonneg (x : Rat) : 0 ≤ rat_abs x := by unfold rat_abs; split <;> grind
theorem rat_abs_neg (x : Rat) : rat_abs (-x) = rat_abs x := by unfold rat_abs; split <;> split <;> grind
theorem rat_abs_zero : rat_abs 0 = 0 := by unfold rat_abs; grind
theorem rat_abs_sq (x : Rat) : rat_abs x * rat_abs x = x * x := by unfold rat_abs; split <;> grind
theorem rat_abs_add_le (x y : Rat) : rat_abs (x + y) ≤ rat_abs x + rat_abs y := by
  unfold rat_abs; split <;> split <;> split <;> grind

theorem rat_sub_le_of_abs_le {a b e : Rat} (h : rat_abs (a - b) ≤ e) :
    a ≤ b + e ∧ b - e ≤ a := by unfold rat_abs at h; split at h <;> grind

theorem rat_mul_le_mul_of_nonneg_left {c a b : Rat} (hc : 0 ≤ c) (hab : a ≤ b) :
    c * a ≤ c * b := by have := Rat.mul_nonneg hc (by grind : 0 ≤ b - a); grind

theorem rat_mul_le_mul_of_nonneg_right {c a b : Rat} (hc : 0 ≤ c) (hab : a ≤ b) :
    a * c ≤ b * c := by have := Rat.mul_nonneg (by grind : 0 ≤ b - a) hc; grind

theorem rat_mul_pos {a b : Rat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  have := Rat.mul_nonneg (by grind : 0 ≤ a) (by grind : 0 ≤ b)
  by_cases h0 : a * b = 0
  · have h1 : (a * b) * (a⁻¹ * b⁻¹) = 1 := by grind
    rw [h0] at h1; grind
  · grind

theorem rat_mul_lt_mul_of_pos_left {c a b : Rat} (hc : 0 < c) (hab : a < b) :
    c * a < c * b := by have := rat_mul_pos hc (by grind : 0 < b - a); grind

theorem rat_sq_nonneg (a : Rat) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Rat.mul_nonneg h h
  · have := Rat.mul_nonneg (by grind : 0 ≤ -a) (by grind : 0 ≤ -a); grind

theorem rat_le_of_sq_le {a b : Rat} (_ha : 0 ≤ a) (hb : 0 ≤ b) (hsq : a * a ≤ b * b) :
    a ≤ b := by
  by_cases hle : a ≤ b
  · exact hle
  · have := rat_mul_pos (by grind : 0 < a - b) (by grind : 0 < a + b); grind

theorem rat_abs_mul_of_nonneg_left {c x : Rat} (hc : 0 ≤ c) :
    rat_abs (c * x) = c * rat_abs x := by
  unfold rat_abs
  by_cases hx : 0 ≤ x
  · have := Rat.mul_nonneg hc hx; grind
  · have := Rat.mul_nonneg hc (by grind : 0 ≤ -x); grind

theorem rat_abs_mul (x y : Rat) : rat_abs (x * y) = rat_abs x * rat_abs y := by
  by_cases hx : 0 ≤ x
  · rw [rat_abs_mul_of_nonneg_left hx]; unfold rat_abs; grind
  · have h1 : rat_abs (x * y) = rat_abs ((-x) * y) := by
      rw [show (-x) * y = -(x * y) by grind, rat_abs_neg]
    rw [h1, rat_abs_mul_of_nonneg_left (by grind : 0 ≤ -x)]; unfold rat_abs; grind

theorem rat_inv_pos {d : Rat} (hd : 0 < d) : 0 < d⁻¹ := by
  by_cases h : 0 < d⁻¹
  · exact h
  · have := Rat.mul_nonneg (by grind : 0 ≤ d) (by grind : 0 ≤ -d⁻¹); grind

theorem rat_div_le_div_of_pos_right {a b d : Rat} (hab : a ≤ b) (hd : 0 < d) :
    a / d ≤ b / d := by
  rw [Rat.div_def, Rat.div_def]
  exact rat_mul_le_mul_of_nonneg_right (by have := rat_inv_pos hd; grind) hab

theorem rat_div_lt_div_of_pos_right {a b d : Rat} (hab : a < b) (hd : 0 < d) :
    a / d < b / d := by
  rw [Rat.div_def, Rat.div_def]
  have := rat_mul_pos (by grind : 0 < b - a) (rat_inv_pos hd); grind

theorem rat_div_pos_of_pos {a d : Rat} (ha : 0 < a) (hd : 0 < d) : 0 < a / d := by
  rw [Rat.div_def]; exact rat_mul_pos ha (rat_inv_pos hd)

theorem rat_mul_div_cancel {d a : Rat} (hd : 0 < d) : d * (a / d) = a := by
  rw [Rat.div_def]; grind

theorem rat_le_div_of_mul_le {d x y : Rat} (hd : 0 < d) (h : d * x ≤ y) : x ≤ y / d := by
  have h1 := rat_div_le_div_of_pos_right h hd
  rw [Rat.div_def, Rat.div_def] at h1; rw [Rat.div_def]; grind

/-- Finite rational summation over `Fin n`. -/
def sum_rat : (n : Nat) → (Fin n → Rat) → Rat
  | 0, _ => 0
  | n + 1, f => sum_rat n (fun i => f i.castSucc) + f (Fin.last n)

theorem sum_rat_congr (n : Nat) (f g : Fin n → Rat) (h : ∀ i, f i = g i) :
    sum_rat n f = sum_rat n g := congrArg (sum_rat n) (funext h)

theorem sum_rat_zero (n : Nat) (f : Fin n → Rat) (hz : ∀ i, f i = 0) : sum_rat n f = 0 := by
  induction n with
  | zero => rfl
  | succ m ih => dsimp [sum_rat]; rw [ih _ (fun i => hz i.castSucc), hz (Fin.last m)]; grind

theorem sum_rat_add (n : Nat) (f g : Fin n → Rat) :
    sum_rat n (fun i => f i + g i) = sum_rat n f + sum_rat n g := by
  induction n with | zero => dsimp [sum_rat]; grind | succ m ih => dsimp [sum_rat]; rw [ih]; grind

theorem sum_rat_sub (n : Nat) (f g : Fin n → Rat) :
    sum_rat n (fun i => f i - g i) = sum_rat n f - sum_rat n g := by
  induction n with | zero => dsimp [sum_rat]; grind | succ m ih => dsimp [sum_rat]; rw [ih]; grind

theorem sum_rat_mul_left (n : Nat) (c : Rat) (f : Fin n → Rat) :
    sum_rat n (fun i => c * f i) = c * sum_rat n f := by
  induction n with | zero => dsimp [sum_rat]; grind | succ m ih => dsimp [sum_rat]; rw [ih]; grind

theorem sum_rat_mul_right (n : Nat) (f : Fin n → Rat) (c : Rat) :
    sum_rat n (fun i => f i * c) = sum_rat n f * c := by
  rw [sum_rat_congr n _ (fun i => c * f i) (fun i => by grind), sum_rat_mul_left]; grind

theorem sum_rat_nonneg (n : Nat) (f : Fin n → Rat) (h : ∀ i, 0 ≤ f i) : 0 ≤ sum_rat n f := by
  induction n with
  | zero => dsimp [sum_rat]; grind
  | succ m ih => dsimp [sum_rat]; have := ih _ (fun i => h i.castSucc); have := h (Fin.last m); grind

theorem sum_rat_le (n : Nat) (f g : Fin n → Rat) (h : ∀ i, f i ≤ g i) :
    sum_rat n f ≤ sum_rat n g := by
  induction n with
  | zero => dsimp [sum_rat]; grind
  | succ m ih => dsimp [sum_rat]; have := ih _ _ (fun i => h i.castSucc); have := h (Fin.last m); grind

theorem sum_rat_abs_le (n : Nat) (f : Fin n → Rat) :
    rat_abs (sum_rat n f) ≤ sum_rat n (fun i => rat_abs (f i)) := by
  induction n with
  | zero => dsimp [sum_rat]; rw [rat_abs_zero]; grind
  | succ m ih =>
    dsimp [sum_rat]; have := rat_abs_add_le (sum_rat m (fun i => f i.castSucc)) (f (Fin.last m))
    have := ih (fun i => f i.castSucc); grind

theorem sum_rat_eq_zero_of_nonneg (n : Nat) (f : Fin n → Rat)
    (hnn : ∀ i, 0 ≤ f i) (hz : sum_rat n f = 0) : ∀ i : Fin n, f i = 0 := by
  induction n with
  | zero => intro i; exact i.elim0
  | succ m ih =>
    dsimp [sum_rat] at hz
    have := sum_rat_nonneg m _ (fun i => hnn i.castSucc)
    have := hnn (Fin.last m)
    intro i; induction i using Fin.lastCases with
    | last => grind
    | cast j => exact ih _ (fun k => hnn k.castSucc) (by grind) j

theorem sum_rat_pos_of_witness (n : Nat) (f : Fin n → Rat)
    (hnn : ∀ i, 0 ≤ f i) (i₀ : Fin n) (hpos : 0 < f i₀) : 0 < sum_rat n f := by
  have := sum_rat_nonneg n f hnn
  by_cases h0 : sum_rat n f = 0
  · have := sum_rat_eq_zero_of_nonneg n f hnn h0 i₀; grind
  · grind

theorem sum_rat_split_mask (n : Nat) (m : Fin n → Bool) (f : Fin n → Rat) :
    sum_rat n f =
      sum_rat n (fun i => if m i then f i else 0) +
      sum_rat n (fun i => if m i then 0 else f i) := by
  rw [← sum_rat_add]; exact sum_rat_congr n _ _ fun i => by cases m i <;> simp <;> grind

theorem sum_rat_update_single (n : Nat) (f : Fin n → Rat) (r : Fin n) (v : Rat) :
    sum_rat n (fun i => if i = r then v else f i) + f r = sum_rat n f + v := by
  induction n with
  | zero => exact r.elim0
  | succ m ih =>
    dsimp [sum_rat]
    induction r using Fin.lastCases with
    | last =>
      rw [sum_rat_congr m _ (fun i => f i.castSucc) (fun i => by simp [Fin.ext_iff, Nat.ne_of_lt i.isLt])]
      simp; grind
    | cast r' =>
      rw [sum_rat_congr m _ (fun i => if i = r' then v else f i.castSucc)
        (fun i => by simp [Fin.castSucc_inj])]
      have := ih (fun i => f i.castSucc) r'
      simp [Fin.ext_iff, Nat.ne_of_gt r'.isLt]; grind

theorem sum_rat_masked_abs_le (n : Nat) (m : Fin n → Bool) (w f : Fin n → Rat) {B : Rat}
    (hw : ∀ i, 0 ≤ w i) (hf : ∀ i, m i = true → rat_abs (f i) ≤ B) :
    rat_abs (sum_rat n (fun i => if m i then w i * f i else 0)) ≤
      sum_rat n (fun i => if m i then w i else 0) * B := by
  have h1 := sum_rat_abs_le n (fun i => if m i then w i * f i else 0)
  have h2 : sum_rat n (fun i => rat_abs (if m i then w i * f i else 0)) ≤
      sum_rat n (fun i => (if m i then w i else 0) * B) :=
    sum_rat_le n _ _ fun i => by
      cases hm : m i
      · simp [rat_abs_zero]
      · simp; rw [rat_abs_mul_of_nonneg_left (hw i)]
        exact rat_mul_le_mul_of_nonneg_left (hw i) (hf i hm)
  rw [sum_rat_mul_right] at h2; grind

/-- Exact finite discrete Cauchy–Schwarz inequality over `Fin n → Rat`. -/
theorem sum_rat_cauchy_schwarz (n : Nat) (a b : Fin n → Rat) :
    sum_rat n (fun i => a i * b i) * sum_rat n (fun i => a i * b i) ≤
    sum_rat n (fun i => a i * a i) * sum_rat n (fun i => b i * b i) := by
  let A := sum_rat n (fun i => a i * a i)
  let B := sum_rat n (fun i => b i * b i)
  let C := sum_rat n (fun i => a i * b i)
  have hB_nn : 0 ≤ B := sum_rat_nonneg n _ (fun i => rat_sq_nonneg (b i))
  by_cases hB0 : B = 0
  · have hb0 := sum_rat_eq_zero_of_nonneg n _ (fun i => rat_sq_nonneg (b i)) hB0
    have hC0 : C = 0 := sum_rat_zero n _ fun i => by have := hb0 i; grind
    show C * C ≤ A * B; rw [hC0, hB0]; grind
  · have hquad := sum_rat_nonneg n (fun i => (B * a i - C * b i) * (B * a i - C * b i))
      (fun i => rat_sq_nonneg _)
    have hexp : sum_rat n (fun i => (B * a i - C * b i) * (B * a i - C * b i)) =
        B * (A * B - C * C) := by
      rw [sum_rat_congr n _ (fun i => (B * B) * (a i * a i) - (2 * B * C) * (a i * b i) +
            (C * C) * (b i * b i)) (fun i => by grind),
          sum_rat_add, sum_rat_sub, sum_rat_mul_left, sum_rat_mul_left, sum_rat_mul_left]
      change (B * B) * A - (2 * B * C) * C + (C * C) * B = B * (A * B - C * C); grind
    rw [hexp] at hquad
    show C * C ≤ A * B
    by_cases hle : C * C ≤ A * B
    · exact hle
    · have := rat_mul_pos (by grind : 0 < B) (by grind : 0 < C * C - A * B); grind

def dot_rat (K : Nat) (x w : Fin K → Rat) : Rat := sum_rat K (fun i => x i * w i)
def norm_sq_rat (K : Nat) (x : Fin K → Rat) : Rat := sum_rat K (fun i => x i * x i)

theorem norm_sq_rat_nonneg (K : Nat) (x : Fin K → Rat) : 0 ≤ norm_sq_rat K x :=
  sum_rat_nonneg K _ (fun i => rat_sq_nonneg (x i))

theorem dot_rat_abs_le_of_sq (K : Nat) (a b : Fin K → Rat) {err : Rat}
    (herr : 0 ≤ err) (hsq : norm_sq_rat K a * norm_sq_rat K b ≤ err * err) :
    rat_abs (dot_rat K a b) ≤ err := by
  have hcs := sum_rat_cauchy_schwarz K a b
  exact rat_le_of_sq_le (rat_abs_nonneg _) herr (by rw [rat_abs_sq]; unfold dot_rat norm_sq_rat at *; grind)

/-- Exact finite cardinality of `{i : Fin n | P i = true}`. -/
def count_fin : (n : Nat) → (Fin n → Bool) → Nat
  | 0, _ => 0
  | n + 1, P => count_fin n (fun i => P i.castSucc) + if P (Fin.last n) then 1 else 0

theorem count_fin_congr (n : Nat) (P Q : Fin n → Bool) (h : ∀ i, P i = Q i) :
    count_fin n P = count_fin n Q := congrArg (count_fin n) (funext h)

theorem count_fin_le (n : Nat) (P Q : Fin n → Bool) (h : ∀ i, P i = true → Q i = true) :
    count_fin n P ≤ count_fin n Q := by
  induction n with
  | zero => simp [count_fin]
  | succ m ih =>
    dsimp [count_fin]
    have := ih _ _ (fun i hi => h i.castSucc hi)
    cases hp : P (Fin.last m)
    · simp; omega
    · simp [h (Fin.last m) hp]; omega

theorem count_fin_strict_mono (n : Nat) (P Q : Fin n → Bool)
    (hle : ∀ i, P i = true → Q i = true)
    (i₀ : Fin n) (hp0 : P i₀ = false) (hq0 : Q i₀ = true) :
    count_fin n P < count_fin n Q := by
  induction n with
  | zero => exact i₀.elim0
  | succ m ih =>
    dsimp [count_fin]
    induction i₀ using Fin.lastCases with
    | last => have := count_fin_le m _ _ (fun i hi => hle i.castSucc hi); simp [hp0, hq0]; omega
    | cast j =>
      have := ih _ _ (fun i hi => hle i.castSucc hi) j hp0 hq0
      cases hp : P (Fin.last m)
      · simp; omega
      · simp [hle (Fin.last m) hp]; omega

theorem count_fin_disjoint_or (n : Nat) (P Q : Fin n → Bool)
    (hdisj : ∀ i, (P i && Q i) = false) :
    count_fin n (fun i => P i || Q i) = count_fin n P + count_fin n Q := by
  induction n with
  | zero => rfl
  | succ m ih =>
    dsimp [count_fin]
    have hlast := hdisj (Fin.last m)
    rw [ih _ _ (fun i => hdisj i.castSucc)]
    by_cases hp : P (Fin.last m) = true <;> by_cases hq : Q (Fin.last m) = true <;> simp_all <;> omega

theorem count_fin_and_not_add (n : Nat) (P Q : Fin n → Bool)
    (hsub : ∀ i, Q i = true → P i = true) :
    count_fin n (fun i => P i && !Q i) + count_fin n Q = count_fin n P := by
  rw [← count_fin_disjoint_or n _ Q (fun i => by cases P i <;> cases Q i <;> rfl)]
  exact count_fin_congr n _ _ fun i => by
    cases hq : Q i
    · cases P i <;> rfl
    · simp [hsub i hq]

-- ============================================================================
-- Section 1: Family 1 — Exact 2-Stage Bit-Plane Q8_0 LM Head Argmax Preservation
--            (Patches 0009, 0028, 0061)
-- ============================================================================

/-- Exact Q8_0 centered 4-bit high-nibble extraction `h = clamp((q + 8) >> 4, -8, 7)`
    (`kernel_bp_repack_q8_0` in Patch 0009, `k_bp_repack_q8_0` in Patch 0028). -/
def q8_hi_nibble (q : Int) : Int :=
  let h := (q + 8) / 16
  if h < -8 then -8 else if 7 < h then 7 else h

theorem q8_nibble_split_exact (d : Rat) (q h : Int) :
    d * (q : Rat) = d * ((16 * h : Int) : Rat) + d * ((q - 16 * h : Int) : Rat) := by
  have : ((16 * h : Int) : Rat) + ((q - 16 * h : Int) : Rat) = (q : Rat) := by
    rw [← Rat.intCast_add]; congr 1; omega
  grind

theorem q8_hi_nibble_residual_bounds (q : Int) (hlo : -128 ≤ q) (hhi : q ≤ 127) :
    (-8 ≤ q - 16 * q8_hi_nibble q ∧ q - 16 * q8_hi_nibble q ≤ 15) ∧
    (q ≤ 119 → -8 ≤ q - 16 * q8_hi_nibble q ∧ q - 16 * q8_hi_nibble q ≤ 7) := by
  unfold q8_hi_nibble; dsimp only
  by_cases h1 : (q + 8) / 16 < -8
  · simp [h1]; omega
  · by_cases h2 : 7 < (q + 8) / 16 <;> simp [h1, h2] <;> omega

theorem bitplane_nibble_decomp_dot (K : Nat) (x w w_hi w_lo : Fin K → Rat)
    (hdecomp : ∀ i : Fin K, w i = w_hi i + w_lo i) :
    dot_rat K x w - dot_rat K x w_hi = dot_rat K x w_lo := by
  unfold dot_rat; rw [← sum_rat_sub]
  exact sum_rat_congr K _ _ fun i => by rw [hdecomp i]; grind

/-- Family 1 (V1 — L1 Nibble-Bound Soundness):
    `|dot(x, w) - dot(x, w_hi)| ≤ ∑_i |x_i| · B_lo_i` whenever `|w_lo_i| ≤ B_lo_i`. -/
theorem bitplane_v1_l1_error_bound (K : Nat) (x w w_hi w_lo B_lo : Fin K → Rat)
    (hdecomp : ∀ i : Fin K, w i = w_hi i + w_lo i)
    (hbound : ∀ i : Fin K, rat_abs (w_lo i) ≤ B_lo i) :
    let err_L1 := sum_rat K (fun i => rat_abs (x i) * B_lo i)
    rat_abs (dot_rat K x w - dot_rat K x w_hi) ≤ err_L1 ∧
    dot_rat K x w ≤ dot_rat K x w_hi + err_L1 := by
  have habs : rat_abs (dot_rat K x w - dot_rat K x w_hi) ≤
      sum_rat K (fun i => rat_abs (x i) * B_lo i) := by
    rw [bitplane_nibble_decomp_dot K x w w_hi w_lo hdecomp]
    have h1 := sum_rat_abs_le K (fun i => x i * w_lo i)
    have h2 := sum_rat_le K (fun i => rat_abs (x i * w_lo i)) (fun i => rat_abs (x i) * B_lo i)
      fun i => by rw [rat_abs_mul]; exact rat_mul_le_mul_of_nonneg_left (rat_abs_nonneg _) (hbound i)
    unfold dot_rat; grind
  exact ⟨habs, (rat_sub_le_of_abs_le habs).1⟩

/-- Family 1 (V2 — Exact Discrete Cauchy–Schwarz Residual Bound, Patches 0009, 0028, 0061). -/
theorem bitplane_v2_cauchy_schwarz_bound (K : Nat) (x w w_hi w_lo : Fin K → Rat)
    (hdecomp : ∀ i : Fin K, w i = w_hi i + w_lo i) :
    (dot_rat K x w - dot_rat K x w_hi) * (dot_rat K x w - dot_rat K x w_hi) ≤
      norm_sq_rat K x * norm_sq_rat K w_lo ∧
    ∀ err : Rat, 0 ≤ err →
      norm_sq_rat K x * norm_sq_rat K w_lo ≤ err * err →
      rat_abs (dot_rat K x w - dot_rat K x w_hi) ≤ err ∧
      dot_rat K x w ≤ dot_rat K x w_hi + err := by
  have hdiff := bitplane_nibble_decomp_dot K x w w_hi w_lo hdecomp
  refine ⟨by rw [hdiff]; exact sum_rat_cauchy_schwarz K x w_lo, fun err herr hsq => ?_⟩
  have habs : rat_abs (dot_rat K x w - dot_rat K x w_hi) ≤ err := by
    rw [hdiff]; exact dot_rat_abs_le_of_sq K x w_lo herr hsq
  exact ⟨habs, (rat_sub_le_of_abs_le habs).1⟩

/-- Family 1 (V2 Grouped 256-Elem Cauchy–Schwarz Soundness, Patches 0009, 0028, 0061):
    Exact per-group error `∑_g rho_lo[g] · xnorm[g]` across `G` groups of size `B`. -/
theorem bitplane_v2_grouped_cauchy_schwarz_bound (G B : Nat)
    (x w w_hi w_lo : Fin G → Fin B → Rat) (rho_lo xnorm : Fin G → Rat)
    (hdecomp : ∀ g b, w g b = w_hi g b + w_lo g b)
    (hrho_nn : ∀ g, 0 ≤ rho_lo g) (hxnorm_nn : ∀ g, 0 ≤ xnorm g)
    (hrho_sq : ∀ g, norm_sq_rat B (w_lo g) ≤ rho_lo g * rho_lo g)
    (hxnorm_sq : ∀ g, norm_sq_rat B (x g) ≤ xnorm g * xnorm g) :
    let full_dot := sum_rat G (fun g => dot_rat B (x g) (w g))
    let hi_dot := sum_rat G (fun g => dot_rat B (x g) (w_hi g))
    let err_grp := sum_rat G (fun g => rho_lo g * xnorm g)
    rat_abs (full_dot - hi_dot) ≤ err_grp ∧ full_dot ≤ hi_dot + err_grp := by
  have habs : rat_abs (sum_rat G (fun g => dot_rat B (x g) (w g)) -
      sum_rat G (fun g => dot_rat B (x g) (w_hi g))) ≤ sum_rat G (fun g => rho_lo g * xnorm g) := by
    rw [← sum_rat_sub]
    have h1 := sum_rat_abs_le G (fun g => dot_rat B (x g) (w g) - dot_rat B (x g) (w_hi g))
    have h2 := sum_rat_le G (fun g => rat_abs (dot_rat B (x g) (w g) - dot_rat B (x g) (w_hi g)))
      (fun g => rho_lo g * xnorm g) fun g => by
        rw [bitplane_nibble_decomp_dot B _ _ _ _ (hdecomp g)]
        have hs1 := rat_mul_le_mul_of_nonneg_right (norm_sq_rat_nonneg B (w_lo g)) (hxnorm_sq g)
        have hs2 := rat_mul_le_mul_of_nonneg_left (rat_sq_nonneg (xnorm g)) (hrho_sq g)
        exact dot_rat_abs_le_of_sq B (x g) (w_lo g) (Rat.mul_nonneg (hrho_nn g) (hxnorm_nn g)) (by grind)
    grind
  exact ⟨habs, (rat_sub_le_of_abs_le habs).1⟩

/-- Family 1 (V2 + Quantized Activation Slack, Patches 0028 `dp4a` & 0061 Metal half-MMA):
    `dot(x, w) - dot(x_hat, w_hi) = dot(x, w_lo) + dot(x - x_hat, w_hi)` bounded by `err_lo + err_act`. -/
theorem bitplane_v2_fp16_activation_bound (K : Nat) (x x_hat w w_hi w_lo : Fin K → Rat)
    (hdecomp : ∀ i : Fin K, w i = w_hi i + w_lo i)
    (err_lo err_act : Rat) (hlo_nn : 0 ≤ err_lo) (hact_nn : 0 ≤ err_act)
    (hlo_sq : norm_sq_rat K x * norm_sq_rat K w_lo ≤ err_lo * err_lo)
    (hact_sq : norm_sq_rat K (fun i => x i - x_hat i) * norm_sq_rat K w_hi ≤ err_act * err_act) :
    rat_abs (dot_rat K x w - dot_rat K x_hat w_hi) ≤ err_lo + err_act ∧
    dot_rat K x w ≤ dot_rat K x_hat w_hi + err_lo + err_act := by
  have hsplit : dot_rat K x w - dot_rat K x_hat w_hi =
      dot_rat K x w_lo + dot_rat K (fun i => x i - x_hat i) w_hi := by
    unfold dot_rat; rw [← sum_rat_sub, ← sum_rat_add]
    exact sum_rat_congr K _ _ fun i => by rw [hdecomp i]; grind
  have habs : rat_abs (dot_rat K x w - dot_rat K x_hat w_hi) ≤ err_lo + err_act := by
    rw [hsplit]
    have := rat_abs_add_le (dot_rat K x w_lo) (dot_rat K (fun i => x i - x_hat i) w_hi)
    have := dot_rat_abs_le_of_sq K x w_lo hlo_nn hlo_sq
    have := dot_rat_abs_le_of_sq K (fun i => x i - x_hat i) w_hi hact_nn hact_sq
    grind
  exact ⟨habs, by have := (rat_sub_le_of_abs_le habs).1; grind⟩

/-- Family 1 (Exact Patch 0061 `724.08f` Metal Half-MMA Constant Soundness):
    `32 * 128² = 524288 < 724.08²`, certifying `err_fp16 = 724.08 · √(∑ d_b²) · ‖x - half(x)‖₂`. -/
theorem bitplane_v2_patch0061_fp16_constant
    (K : Nat) (x x_hat w_hi : Fin K → Rat) (d2_row err_fp16 : Rat)
    (hd2_nn : 0 ≤ d2_row)
    (hwhi_bound : norm_sq_rat K w_hi ≤ (524288 : Rat) * d2_row)
    (herr_nn : 0 ≤ err_fp16)
    (herr_sq : ((72408 / 100 : Rat) * (72408 / 100 : Rat)) * d2_row *
        norm_sq_rat K (fun i => x i - x_hat i) ≤ err_fp16 * err_fp16) :
    (32 * 128 * 128 = 524288) ∧
    (524288 : Rat) < (72408 / 100 : Rat) * (72408 / 100 : Rat) ∧
    rat_abs (dot_rat K (fun i => x i - x_hat i) w_hi) ≤ err_fp16 := by
  have hconst : (524288 : Rat) < (72408 / 100 : Rat) * (72408 / 100 : Rat) := by
    rw [Rat.div_def]; grind
  refine ⟨rfl, hconst, dot_rat_abs_le_of_sq K (fun i => x i - x_hat i) w_hi herr_nn ?_⟩
  have hdx := norm_sq_rat_nonneg K (fun i => x i - x_hat i)
  have h1 := rat_mul_le_mul_of_nonneg_left hdx hwhi_bound
  have h2 := rat_mul_le_mul_of_nonneg_left hdx
    (rat_mul_le_mul_of_nonneg_right hd2_nn (by grind : (524288 : Rat) ≤ (72408 / 100 : Rat) * (72408 / 100 : Rat)))
  grind

def is_first_argmax (V : Nat) (score : Fin V → Rat) (r_star : Fin V) : Prop :=
  (∀ j : Fin V, score j ≤ score r_star) ∧
  (∀ j : Fin V, j.val < r_star.val → score j < score r_star)

def is_first_argmax_on (V : Nat) (score : Fin V → Rat) (surv : Fin V → Bool) (r_star : Fin V) : Prop :=
  surv r_star = true ∧
  (∀ j : Fin V, surv j = true → score j ≤ score r_star) ∧
  (∀ j : Fin V, surv j = true → j.val < r_star.val → score j < score r_star)

theorem is_first_argmax_unique (V : Nat) (score : Fin V → Rat) (r1 r2 : Fin V)
    (h1 : is_first_argmax V score r1) (h2 : is_first_argmax V score r2) : r1 = r2 := by
  have := h1.1 r2; have := h2.1 r1
  apply Fin.ext
  by_cases hlt : r1.val < r2.val
  · have := h2.2 r1 hlt; grind
  · by_cases hgt : r2.val < r1.val
    · have := h1.2 r2 hgt; grind
    · omega

/-- Family 1 (Master Exact 2-Stage Argmax Preservation Theorem — First-Index Tie-Breaking):
    Filtering to `surv j := decide (score seed - margin ≤ ub j)` (`margin ≥ 0`) prunes only
    rows strictly below `score seed`, retains `r_star`, and preserves exact first-index argmax. -/
theorem bitplane_pruning_preserves_exact_argmax (V : Nat)
    (score ub : Fin V → Rat) (seed r_star : Fin V) (margin : Rat)
    (hmargin : 0 ≤ margin)
    (hub : ∀ j : Fin V, score j ≤ ub j)
    (hopt : is_first_argmax V score r_star) :
    let best_exact := score seed
    let thresh := best_exact - margin
    let surv := fun j : Fin V => decide (thresh ≤ ub j)
    (∀ j : Fin V, surv j = false → score j < best_exact) ∧
    surv r_star = true ∧
    is_first_argmax_on V score surv r_star ∧
    (∀ r_surv : Fin V, is_first_argmax_on V score surv r_surv → r_surv = r_star) := by
  dsimp only
  have hpruned : ∀ j : Fin V, decide (score seed - margin ≤ ub j) = false → score j < score seed := by
    intro j hj; rw [decide_eq_false_iff_not] at hj; have := hub j; grind
  have hsurv_star : decide (score seed - margin ≤ ub r_star) = true := by
    rw [decide_eq_true_iff]; have := hopt.1 seed; have := hub r_star; grind
  refine ⟨hpruned, hsurv_star, ⟨hsurv_star, fun j _ => hopt.1 j, fun j _ => hopt.2 j⟩,
    fun r_surv hr => is_first_argmax_unique V score r_surv r_star ⟨?_, ?_⟩ hopt⟩
  · intro j
    cases hsj : decide (score seed - margin ≤ ub j)
    · have := hpruned j hsj; have := hopt.1 seed; have := hr.2.1 r_star hsurv_star; grind
    · exact hr.2.1 j hsj
  · intro j hjlt
    cases hsj : decide (score seed - margin ≤ ub j)
    · have := hpruned j hsj; have := hopt.1 seed; have := hr.2.1 r_star hsurv_star; grind
    · exact hr.2.2 j hsj hjlt

theorem bitplane_v1_argmax_exact (V K : Nat)
    (x : Fin K → Rat) (W W_hi W_lo B_lo : Fin V → Fin K → Rat)
    (seed r_star : Fin V) (margin : Rat) (hmargin : 0 ≤ margin)
    (hdecomp : ∀ j i, W j i = W_hi j i + W_lo j i)
    (hbound : ∀ j i, rat_abs (W_lo j i) ≤ B_lo j i)
    (hopt : is_first_argmax V (fun j => dot_rat K x (W j)) r_star) :
    let score := fun j => dot_rat K x (W j)
    let ub := fun j => dot_rat K x (W_hi j) + sum_rat K (fun i => rat_abs (x i) * B_lo j i)
    let surv := fun j => decide (score seed - margin ≤ ub j)
    surv r_star = true ∧
    (∀ r_surv : Fin V, is_first_argmax_on V score surv r_surv → r_surv = r_star) :=
  have h := bitplane_pruning_preserves_exact_argmax V _ _ seed r_star margin hmargin
    (fun j => (bitplane_v1_l1_error_bound K x (W j) (W_hi j) (W_lo j) (B_lo j) (hdecomp j) (hbound j)).2) hopt
  ⟨h.2.1, h.2.2.2⟩

theorem bitplane_v2_argmax_exact (V K : Nat)
    (x x_hat : Fin K → Rat) (W W_hi W_lo : Fin V → Fin K → Rat)
    (err_lo err_act : Fin V → Rat)
    (seed r_star : Fin V) (margin : Rat) (hmargin : 0 ≤ margin)
    (hdecomp : ∀ j i, W j i = W_hi j i + W_lo j i)
    (hlo_nn : ∀ j, 0 ≤ err_lo j) (hact_nn : ∀ j, 0 ≤ err_act j)
    (hlo_sq : ∀ j, norm_sq_rat K x * norm_sq_rat K (W_lo j) ≤ err_lo j * err_lo j)
    (hact_sq : ∀ j, norm_sq_rat K (fun i => x i - x_hat i) * norm_sq_rat K (W_hi j) ≤
      err_act j * err_act j)
    (hopt : is_first_argmax V (fun j => dot_rat K x (W j)) r_star) :
    let score := fun j => dot_rat K x (W j)
    let ub := fun j => dot_rat K x_hat (W_hi j) + err_lo j + err_act j
    let surv := fun j => decide (score seed - margin ≤ ub j)
    surv r_star = true ∧
    (∀ r_surv : Fin V, is_first_argmax_on V score surv r_surv → r_surv = r_star) :=
  have h := bitplane_pruning_preserves_exact_argmax V _ _ seed r_star margin hmargin
    (fun j => (bitplane_v2_fp16_activation_bound K x x_hat (W j) (W_hi j) (W_lo j)
      (hdecomp j) (err_lo j) (err_act j) (hlo_nn j) (hact_nn j) (hlo_sq j) (hact_sq j)).2) hopt
  ⟨h.2.1, h.2.2.2⟩

-- ============================================================================
-- Section 2: Family 2 — Exact In-Register Fused LIGHTNING_INDEXER + TOP_K
--            Lower-Bound Pruning (Patches 0055, 0057)
-- ============================================================================

def is_exact_topk (N : Nat) (s : Fin N → Rat) (k : Nat) (S : Fin N → Bool) : Prop :=
  count_fin N S = k ∧ ∀ a b : Fin N, S a = true → S b = false → s b ≤ s a

def is_exact_topk_on (N : Nat) (s : Fin N → Rat) (surv : Fin N → Bool) (k : Nat) (S : Fin N → Bool) : Prop :=
  (∀ i : Fin N, S i = true → surv i = true) ∧
  count_fin N S = k ∧
  ∀ a b : Fin N, S a = true → surv b = true → S b = false → s b ≤ s a

/-- Family 2 (Part 1 — Streaming Lower-Bound Pruning Exactness, Patches 0055 & 0057):
    If `|{j ∈ seen | s(j) ≥ τ}| ≥ k`, every block `i` with `s(i) < τ` is strictly dominated
    by ≥ `k` blocks and cannot belong to ANY exact top-`k` selection `S`. -/
theorem li_topk_lower_bound_pruning_exact (N k : Nat)
    (s : Fin N → Rat) (seen : Fin N → Bool) (tau : Rat)
    (h_seed : k ≤ count_fin N (fun j => seen j && decide (tau ≤ s j))) :
    (∀ i : Fin N, s i < tau → k ≤ count_fin N (fun j => decide (s i < s j))) ∧
    (∀ S : Fin N → Bool, is_exact_topk N s k S → ∀ i : Fin N, s i < tau → S i = false) ∧
    (∀ S : Fin N → Bool, is_exact_topk N s k S → ∀ i : Fin N, S i = true → tau ≤ s i) := by
  have hdom : ∀ i : Fin N, s i < tau → k ≤ count_fin N (fun j => decide (s i < s j)) := fun i hi =>
    Nat.le_trans h_seed <| count_fin_le N _ _ fun j hj => by
      simp only [Bool.and_eq_true, decide_eq_true_iff] at hj ⊢; grind
  have hexcl : ∀ S, is_exact_topk N s k S → ∀ i, s i < tau → S i = false := fun S hS i hi => by
    cases hSi : S i
    · rfl
    · exfalso
      have hsub : ∀ j, decide (s i < s j) = true → S j = true := fun j hj => by
        rw [decide_eq_true_iff] at hj
        cases hSj : S j
        · have := hS.2 i j hSi hSj; grind
        · rfl
      have := hdom i hi
      have := count_fin_strict_mono N (fun j => decide (s i < s j)) S hsub i (by simp) hSi
      have := hS.1; omega
  refine ⟨hdom, hexcl, fun S hS i hSi => ?_⟩
  by_cases hge : tau ≤ s i
  · exact hge
  · have := hexcl S hS i (by grind); simp [this] at hSi

/-- Family 2 (Part 2 — Zero-Approximation Equivalence to Full Score Buffer Materialization). -/
theorem li_fused_survivor_topk_equiv (N k : Nat)
    (s : Fin N → Rat) (seen : Fin N → Bool) (tau : Rat)
    (h_seed : k ≤ count_fin N (fun j => seen j && decide (tau ≤ s j)))
    (S : Fin N → Bool) :
    is_exact_topk_on N s (fun i => decide (tau ≤ s i)) k S ↔ is_exact_topk N s k S := by
  constructor
  · intro ⟨hsub, hcard, hord⟩
    refine ⟨hcard, fun a b hSa hSb => ?_⟩
    cases hsurvb : decide (tau ≤ s b)
    · rw [decide_eq_false_iff_not] at hsurvb
      have hsurva := hsub a hSa; rw [decide_eq_true_iff] at hsurva; grind
    · exact hord a b hSa hsurvb hSb
  · intro hfull
    have hsurv := (li_topk_lower_bound_pruning_exact N k s seen tau h_seed).2.2 S hfull
    exact ⟨fun i hSi => by simp [hsurv i hSi], hfull.1, fun a b hSa _ => hfull.2 a b hSa⟩

/-- Family 2 (Part 3 — Upper-Bound Early-Exit Soundness). -/
theorem li_topk_early_exit_sound (N k : Nat)
    (s s_partial s_tail tail_ub : Fin N → Rat) (seen : Fin N → Bool) (tau : Rat)
    (h_seed : k ≤ count_fin N (fun j => seen j && decide (tau ≤ s j)))
    (h_split : ∀ i : Fin N, s i = s_partial i + s_tail i)
    (h_ub : ∀ i : Fin N, s_tail i ≤ tail_ub i)
    (i : Fin N) (h_early : s_partial i + tail_ub i < tau) :
    s i < tau ∧
    k ≤ count_fin N (fun j => decide (s i < s j)) ∧
    ∀ S : Fin N → Bool, is_exact_topk N s k S → S i = false := by
  have hsi : s i < tau := by have := h_split i; have := h_ub i; grind
  have hpr := li_topk_lower_bound_pruning_exact N k s seen tau h_seed
  exact ⟨hsi, hpr.1 i hsi, fun S hS => hpr.2.1 S hS i hsi⟩

def li_multihead_score (H : Nat) (w qk : Fin H → Rat) : Rat :=
  sum_rat H (fun h => w h * rat_relu (qk h))

/-- Family 2 Corollary (Multi-Head ReLU Early-Exit Soundness). -/
theorem li_multihead_early_exit_sound (N k H : Nat)
    (w : Fin H → Rat) (qk : Fin N → Fin H → Rat)
    (done : Fin H → Bool) (B_rem : Fin H → Rat)
    (seen : Fin N → Bool) (tau : Rat)
    (hw_nn : ∀ h : Fin H, 0 ≤ w h)
    (h_seed : k ≤ count_fin N (fun j => seen j && decide (tau ≤ li_multihead_score H w (qk j))))
    (i : Fin N)
    (h_rem_ub : ∀ h : Fin H, done h = false → rat_relu (qk i h) ≤ B_rem h)
    (h_early : sum_rat H (fun h => if done h then w h * rat_relu (qk i h) else 0) +
               sum_rat H (fun h => if done h then 0 else w h * B_rem h) < tau) :
    li_multihead_score H w (qk i) < tau ∧
    ∀ S : Fin N → Bool, is_exact_topk N (fun j => li_multihead_score H w (qk j)) k S → S i = false := by
  have hsplit := sum_rat_split_mask H done (fun h => w h * rat_relu (qk i h))
  have htail := sum_rat_le H (fun h => if done h then 0 else w h * rat_relu (qk i h))
    (fun h => if done h then 0 else w h * B_rem h) fun h => by
      cases hd : done h
      · simp; exact rat_mul_le_mul_of_nonneg_left (hw_nn h) (h_rem_ub h hd)
      · simp
  have hlt : li_multihead_score H w (qk i) < tau := by unfold li_multihead_score; grind
  exact ⟨hlt, fun S hS =>
    (li_topk_lower_bound_pruning_exact N k (fun j => li_multihead_score H w (qk j)) seen tau h_seed).2.1 S hS i hlt⟩

-- ============================================================================
-- Section 3: Family 3 — Patch 0062 Disjoint Morse-MAD Peak Shielding (DarkSnail)
-- ============================================================================

def morse_shield_replace {N : Nat} (base_topk evict shield : Fin N → Bool) (i : Fin N) : Bool :=
  (base_topk i && !evict i) || shield i

/-- Family 3 (Part 1 — LARK Zero-Dilution Budget Conservation & Disjointness):
    Replacing `M` bottom slots of a `k`-element selection with `M` strictly disjoint
    Morse-shield slots guarantees `M ≤ k`, zero duplicate indices, and exact cardinality `k`. -/
theorem lark_morse_shield_budget_conservation (N k M : Nat)
    (base_topk evict shield : Fin N → Bool)
    (hbase_card : count_fin N base_topk = k)
    (hevict_sub : ∀ i : Fin N, evict i = true → base_topk i = true)
    (hevict_card : count_fin N evict = M)
    (hshield_disj : ∀ i : Fin N, shield i = true → base_topk i = false)
    (hshield_card : count_fin N shield = M) :
    let final_sel := morse_shield_replace base_topk evict shield
    M ≤ k ∧
    (∀ i : Fin N, ((base_topk i && !evict i) && shield i) = false) ∧
    count_fin N final_sel = k ∧
    (∀ i : Fin N, shield i = true → final_sel i = true) ∧
    (∀ i : Fin N, base_topk i = true → evict i = false → final_sel i = true) := by
  have hdisj : ∀ i : Fin N, ((base_topk i && !evict i) && shield i) = false := fun i => by
    cases hs : shield i
    · simp
    · simp [hshield_disj i hs]
  have hM_le_k : M ≤ k := by have := count_fin_le N evict base_topk hevict_sub; omega
  have hcard : count_fin N (morse_shield_replace base_topk evict shield) = k := by
    unfold morse_shield_replace
    rw [count_fin_disjoint_or N _ shield hdisj]
    have := count_fin_and_not_add N base_topk evict hevict_sub; omega
  exact ⟨hM_le_k, hdisj, hcard, fun i hs => by simp [morse_shield_replace, hs],
    fun i hb he => by simp [morse_shield_replace, hb, he]⟩

def morse_prod (v_prev v_curr v_next : Rat) : Rat := (v_curr - v_prev) * (v_curr - v_next)
def is_strict_morse_peak (v_prev v_curr v_next : Rat) : Prop := v_prev < v_curr ∧ v_next < v_curr
def mad_zscore (v med mad : Rat) : Rat := (v - med) / mad

theorem morse_rejects_monotone_ramp (v_prev v_curr v_next : Rat)
    (hmono : (v_prev ≤ v_curr ∧ v_curr ≤ v_next) ∨ (v_next ≤ v_curr ∧ v_curr ≤ v_prev)) :
    morse_prod v_prev v_curr v_next ≤ 0 := by
  unfold morse_prod
  rcases hmono with ⟨_, _⟩ | ⟨_, _⟩
  · have := Rat.mul_nonneg (by grind : 0 ≤ v_curr - v_prev) (by grind : 0 ≤ v_next - v_curr); grind
  · have := Rat.mul_nonneg (by grind : 0 ≤ v_prev - v_curr) (by grind : 0 ≤ v_curr - v_next); grind

theorem morse_rejects_flat_plateau (v_prev v_curr v_next : Rat)
    (hflat : v_prev = v_curr ∨ v_curr = v_next) :
    morse_prod v_prev v_curr v_next = 0 := by unfold morse_prod; rcases hflat with _ | _ <;> grind

theorem morse_strictly_positive_on_spike (v_prev v_curr v_next : Rat)
    (hpeak : is_strict_morse_peak v_prev v_curr v_next) :
    0 < morse_prod v_prev v_curr v_next := by
  unfold morse_prod; unfold is_strict_morse_peak at hpeak
  exact rat_mul_pos (by grind : 0 < v_curr - v_prev) (by grind : 0 < v_curr - v_next)

theorem morse_prod_pos_iff_strict_extremum (v_prev v_curr v_next : Rat) :
    0 < morse_prod v_prev v_curr v_next ↔
      (v_prev < v_curr ∧ v_next < v_curr) ∨ (v_curr < v_prev ∧ v_curr < v_next) := by
  constructor
  · intro hpos
    by_cases h1 : v_prev < v_curr
    · by_cases h2 : v_next < v_curr
      · exact Or.inl ⟨h1, h2⟩
      · have := morse_rejects_monotone_ramp v_prev v_curr v_next (Or.inl ⟨by grind, by grind⟩); grind
    · by_cases h1e : v_prev = v_curr
      · have := morse_rejects_flat_plateau v_prev v_curr v_next (Or.inl h1e); grind
      · by_cases h2 : v_curr < v_next
        · exact Or.inr ⟨by grind, h2⟩
        · have := morse_rejects_monotone_ramp v_prev v_curr v_next (Or.inr ⟨by grind, by grind⟩); grind
  · rintro (⟨h1, h2⟩ | ⟨h1, h2⟩)
    · exact morse_strictly_positive_on_spike v_prev v_curr v_next ⟨h1, h2⟩
    · unfold morse_prod
      have := rat_mul_pos (by grind : 0 < v_prev - v_curr) (by grind : 0 < v_next - v_curr); grind

theorem morse_peak_affine_invariance (a b v_prev v_curr v_next : Rat) (ha : 0 < a) :
    morse_prod (a * v_prev + b) (a * v_curr + b) (a * v_next + b) =
      (a * a) * morse_prod v_prev v_curr v_next ∧
    (is_strict_morse_peak (a * v_prev + b) (a * v_curr + b) (a * v_next + b) ↔
      is_strict_morse_peak v_prev v_curr v_next) ∧
    (0 < morse_prod (a * v_prev + b) (a * v_curr + b) (a * v_next + b) ↔
      0 < morse_prod v_prev v_curr v_next) := by
  have hscale : morse_prod (a * v_prev + b) (a * v_curr + b) (a * v_next + b) =
      (a * a) * morse_prod v_prev v_curr v_next := by unfold morse_prod; grind
  have hlt_iff : ∀ u v : Rat, a * u + b < a * v + b ↔ u < v := fun u v =>
    ⟨fun h => by have := rat_mul_lt_mul_of_pos_left (rat_inv_pos ha) (by grind : a * u < a * v); grind,
     fun h => by have := rat_mul_lt_mul_of_pos_left ha h; grind⟩
  have ha2 := rat_mul_pos ha ha
  refine ⟨hscale, by unfold is_strict_morse_peak; rw [hlt_iff, hlt_iff], ?_⟩
  rw [hscale]
  exact ⟨fun h => by have := rat_mul_lt_mul_of_pos_left (rat_inv_pos ha2) h; grind,
         fun h => rat_mul_pos ha2 h⟩

theorem mad_zscore_affine_invariance (a b v med mad : Rat) (ha : 0 < a) (hmad : mad ≠ 0) :
    rat_abs ((a * v + b) - (a * med + b)) = a * rat_abs (v - med) ∧
    mad_zscore (a * v + b) (a * med + b) (a * mad) = mad_zscore v med mad := by
  refine ⟨by rw [show (a * v + b) - (a * med + b) = a * (v - med) by grind,
                 rat_abs_mul_of_nonneg_left (by grind)], ?_⟩
  unfold mad_zscore; rw [Rat.div_def, Rat.div_def]
  have hmul : (a * mad) * (a⁻¹ * mad⁻¹) = 1 := by grind
  have hinv : (a * mad)⁻¹ = a⁻¹ * mad⁻¹ := by
    have hne : a * mad ≠ 0 := fun h0 => by rw [h0] at hmul; grind
    have hc : (a * mad)⁻¹ = (a * mad)⁻¹ * ((a * mad) * (a⁻¹ * mad⁻¹)) := by rw [hmul]; grind
    grind
  rw [hinv]; grind

theorem morse_mad_gate_affine_invariance
    (a b v_prev v_curr v_next med mad z_thresh : Rat) (ha : 0 < a) (hmad : mad ≠ 0) :
    (is_strict_morse_peak (a * v_prev + b) (a * v_curr + b) (a * v_next + b) ∧
      z_thresh ≤ mad_zscore (a * v_curr + b) (a * med + b) (a * mad)) ↔
    (is_strict_morse_peak v_prev v_curr v_next ∧
      z_thresh ≤ mad_zscore v_curr med mad) := by
  rw [(morse_peak_affine_invariance a b v_prev v_curr v_next ha).2.1,
      (mad_zscore_affine_invariance a b v_curr med mad ha hmad).2]

-- ============================================================================
-- Section 4: Family 4 — Patch 0062 CVSA Proxy Coverage Invariants (DarkSnail)
-- ============================================================================

def cvsa_mass_sel (N : Nat) (w : Fin N → Rat) (sel : Fin N → Bool) : Rat :=
  sum_rat N (fun i => if sel i then w i else 0)
def cvsa_mass_comp (N : Nat) (w : Fin N → Rat) (sel : Fin N → Bool) : Rat :=
  sum_rat N (fun i => if sel i then 0 else w i)
def cvsa_mass_all (N : Nat) (w : Fin N → Rat) : Rat := sum_rat N w
def cvsa_cov (N : Nat) (w : Fin N → Rat) (sel : Fin N → Bool) : Rat :=
  cvsa_mass_sel N w sel / cvsa_mass_all N w
def cvsa_out_sel (N : Nat) (w v : Fin N → Rat) (sel : Fin N → Bool) : Rat :=
  sum_rat N (fun i => if sel i then w i * v i else 0) / cvsa_mass_sel N w sel
def cvsa_out_full (N : Nat) (w v : Fin N → Rat) : Rat :=
  sum_rat N (fun i => w i * v i) / cvsa_mass_all N w
def cvsa_out_comp (N : Nat) (w v : Fin N → Rat) (sel : Fin N → Bool) : Rat :=
  sum_rat N (fun i => if sel i then 0 else w i * v i) / cvsa_mass_comp N w sel

theorem cvsa_mass_partition (N : Nat) (w : Fin N → Rat) (sel : Fin N → Bool) :
    cvsa_mass_all N w = cvsa_mass_sel N w sel + cvsa_mass_comp N w sel :=
  sum_rat_split_mask N sel w

/-- Family 4 (Part 1 — Strict Positivity, Unit Upper Bound & Saturation Characterization). -/
theorem cvsa_coverage_bounds (N : Nat) (w : Fin N → Rat) (sel : Fin N → Bool)
    (hw_pos : ∀ i : Fin N, 0 < w i) (i₀ : Fin N) (hsel0 : sel i₀ = true) :
    0 < cvsa_mass_sel N w sel ∧
    0 < cvsa_mass_all N w ∧
    0 < cvsa_cov N w sel ∧
    cvsa_cov N w sel ≤ 1 ∧
    (cvsa_cov N w sel = 1 ↔ ∀ i : Fin N, sel i = true) := by
  have hsel_nn : ∀ i, 0 ≤ if sel i then w i else 0 := fun i => by
    cases sel i <;> simp; exact by have := hw_pos i; grind
  have hcomp_nn : ∀ i, 0 ≤ if sel i then 0 else w i := fun i => by
    cases sel i <;> simp; exact by have := hw_pos i; grind
  have hWsel : 0 < cvsa_mass_sel N w sel :=
    sum_rat_pos_of_witness N _ hsel_nn i₀ (by simp [hsel0]; exact hw_pos i₀)
  have hWcomp : 0 ≤ cvsa_mass_comp N w sel := sum_rat_nonneg N _ hcomp_nn
  have hpart := cvsa_mass_partition N w sel
  have hWall : 0 < cvsa_mass_all N w := by grind
  have hcov_le1 : cvsa_cov N w sel ≤ 1 := by
    have := rat_div_le_div_of_pos_right (by grind : cvsa_mass_sel N w sel ≤ cvsa_mass_all N w) hWall
    unfold cvsa_cov; rw [Rat.div_def] at this ⊢; grind
  refine ⟨hWsel, hWall, rat_div_pos_of_pos hWsel hWall, hcov_le1, ⟨fun h1 i => ?_, fun hall => ?_⟩⟩
  · have hWcomp0 : cvsa_mass_comp N w sel = 0 := by
      unfold cvsa_cov at h1; rw [Rat.div_def] at h1
      have := congrArg (· * cvsa_mass_all N w) h1; grind
    have hi0 := sum_rat_eq_zero_of_nonneg N _ hcomp_nn hWcomp0 i
    cases hsi : sel i
    · simp [hsi] at hi0; have := hw_pos i; grind
    · rfl
  · have := sum_rat_zero N (fun i => if sel i then 0 else w i) (fun i => by simp [hall i])
    unfold cvsa_cov cvsa_mass_comp at *; rw [Rat.div_def]; grind

/-- Family 4 (Part 2a — Strict Monotonicity on Adding Any Positive-Weight Runner-Up Block). -/
theorem cvsa_coverage_strict_mono_add (N : Nat) (w : Fin N → Rat) (sel : Fin N → Bool)
    (hw_pos : ∀ i : Fin N, 0 < w i) (r : Fin N) (hr_not : sel r = false) :
    let sel' := fun i : Fin N => sel i || decide (i = r)
    cvsa_mass_sel N w sel' = cvsa_mass_sel N w sel + w r ∧
    cvsa_cov N w sel < cvsa_cov N w sel' ∧
    cvsa_cov N w sel' ≤ 1 := by
  have hWall := sum_rat_pos_of_witness N w (fun i => by have := hw_pos i; grind) r (hw_pos r)
  have hupd : cvsa_mass_sel N w (fun i => sel i || decide (i = r)) = cvsa_mass_sel N w sel + w r := by
    unfold cvsa_mass_sel
    rw [sum_rat_congr N _ (fun i => if i = r then w r else (if sel i then w i else 0)) fun i => by
      by_cases h : i = r <;> simp [h]]
    have hsum := sum_rat_update_single N (fun i => if sel i then w i else 0) r (w r)
    simp [hr_not] at hsum; grind
  exact ⟨hupd, by unfold cvsa_cov; rw [hupd]; exact rat_div_lt_div_of_pos_right (by have := hw_pos r; grind) hWall,
    (cvsa_coverage_bounds N w _ hw_pos r (by simp)).2.2.2.1⟩

/-- Family 4 (Part 2b — General Subset Monotonicity of CVSA Coverage). -/
theorem cvsa_coverage_mono_subset (N : Nat) (w : Fin N → Rat) (sel sel' : Fin N → Bool)
    (hw_pos : ∀ i : Fin N, 0 < w i) (i₀ : Fin N) (hsel0 : sel i₀ = true)
    (hsub : ∀ i : Fin N, sel i = true → sel' i = true) :
    cvsa_cov N w sel ≤ cvsa_cov N w sel' ∧ cvsa_cov N w sel' ≤ 1 :=
  ⟨rat_div_le_div_of_pos_right
      (sum_rat_le N _ _ fun i => by
        cases hs : sel i
        · cases sel' i <;> simp; exact by have := hw_pos i; grind
        · simp [hsub i hs])
      (sum_rat_pos_of_witness N w (fun i => by have := hw_pos i; grind) i₀ (hw_pos i₀)),
   (cvsa_coverage_bounds N w sel' hw_pos i₀ (hsub i₀ hsel0)).2.2.2.1⟩

/-- Family 4 (Part 3a — Exact Finite-Sum Residual Attention Error Identity). -/
theorem cvsa_residual_error_identity (N : Nat) (w v : Fin N → Rat) (sel : Fin N → Bool)
    (hw_pos : ∀ i : Fin N, 0 < w i) (i₀ : Fin N) (hsel0 : sel i₀ = true) :
    cvsa_mass_all N w * (cvsa_out_sel N w v sel - cvsa_out_full N w v) =
      sum_rat N (fun i => if sel i then 0 else w i * (cvsa_out_sel N w v sel - v i)) ∧
    (0 < cvsa_mass_comp N w sel →
      cvsa_out_sel N w v sel - cvsa_out_full N w v =
        (1 - cvsa_cov N w sel) * (cvsa_out_sel N w v sel - cvsa_out_comp N w v sel)) := by
  have ⟨hWsel, hWall, _⟩ := cvsa_coverage_bounds N w sel hw_pos i₀ hsel0
  have hpart := cvsa_mass_partition N w sel
  have hnum_sel := rat_mul_div_cancel hWsel (a := sum_rat N (fun i => if sel i then w i * v i else 0))
  have hnum_full := rat_mul_div_cancel hWall (a := sum_rat N (fun i => w i * v i))
  have hsplit := sum_rat_split_mask N sel (fun i => w i * v i)
  have hcomp : sum_rat N (fun i => if sel i then 0 else w i * (cvsa_out_sel N w v sel - v i)) =
      cvsa_mass_comp N w sel * cvsa_out_sel N w v sel -
      sum_rat N (fun i => if sel i then 0 else w i * v i) := by
    unfold cvsa_mass_comp; rw [← sum_rat_mul_right, ← sum_rat_sub]
    exact sum_rat_congr N _ _ fun i => by cases sel i <;> simp <;> grind
  have h_id1 : cvsa_mass_all N w * (cvsa_out_sel N w v sel - cvsa_out_full N w v) =
      sum_rat N (fun i => if sel i then 0 else w i * (cvsa_out_sel N w v sel - v i)) := by
    unfold cvsa_out_sel cvsa_out_full at *; rw [hcomp]; grind
  refine ⟨h_id1, fun hWcomp => ?_⟩
  have hnum_comp := rat_mul_div_cancel hWcomp (a := sum_rat N (fun i => if sel i then 0 else w i * v i))
  have hnum_eq : cvsa_mass_all N w * (cvsa_out_sel N w v sel - cvsa_out_full N w v) =
      cvsa_mass_comp N w sel * (cvsa_out_sel N w v sel - cvsa_out_comp N w v sel) := by
    unfold cvsa_out_comp at *; rw [h_id1, hcomp, ← hnum_comp]; grind
  have hdiv := congrArg (· / cvsa_mass_all N w) hnum_eq
  unfold cvsa_cov; rw [Rat.div_def, Rat.div_def] at hdiv; rw [Rat.div_def]; grind

/-- Family 4 (Part 3b — Exact CertKV / CVSA Diameter Contraction Bound):
    `|o_sel - o_full| ≤ (1 - cov) · diam(V)` proved directly from finite positive weights `w`
    and values `v`. -/
theorem cvsa_residual_error_diam_bound (N : Nat) (w v : Fin N → Rat) (sel : Fin N → Bool)
    (diam : Rat) (hw_pos : ∀ i : Fin N, 0 < w i) (i₀ : Fin N) (hsel0 : sel i₀ = true)
    (hdiam : ∀ i j : Fin N, rat_abs (v i - v j) ≤ diam) :
    (∀ j : Fin N, rat_abs (cvsa_out_sel N w v sel - v j) ≤ diam) ∧
    rat_abs (cvsa_out_sel N w v sel - cvsa_out_full N w v) ≤
      (1 - cvsa_cov N w sel) * diam := by
  have ⟨hWsel, hWall, _⟩ := cvsa_coverage_bounds N w sel hw_pos i₀ hsel0
  have hpart := cvsa_mass_partition N w sel
  have hw_nn : ∀ i, 0 ≤ w i := fun i => by have := hw_pos i; grind
  have hsel_diam : ∀ j : Fin N, rat_abs (cvsa_out_sel N w v sel - v j) ≤ diam := fun j => by
    have hnum_sel : cvsa_mass_sel N w sel * cvsa_out_sel N w v sel =
        sum_rat N (fun i => if sel i then w i * v i else 0) := by unfold cvsa_out_sel; rw [Rat.div_def]; grind
    have hsub : sum_rat N (fun i => if sel i then w i * (v i - v j) else 0) =
        sum_rat N (fun i => if sel i then w i * v i else 0) - cvsa_mass_sel N w sel * v j := by
      unfold cvsa_mass_sel; rw [← sum_rat_mul_right, ← sum_rat_sub]
      exact sum_rat_congr N _ _ fun i => by cases sel i <;> simp <;> grind
    have hmul : cvsa_mass_sel N w sel * rat_abs (cvsa_out_sel N w v sel - v j) ≤
        cvsa_mass_sel N w sel * diam := by
      rw [← rat_abs_mul_of_nonneg_left (by grind : 0 ≤ cvsa_mass_sel N w sel),
          show cvsa_mass_sel N w sel * (cvsa_out_sel N w v sel - v j) =
            sum_rat N (fun i => if sel i then w i * (v i - v j) else 0) by grind]
      exact sum_rat_masked_abs_le N sel w (fun i => v i - v j) hw_nn (fun i _ => hdiam i j)
    have := rat_le_div_of_mul_le hWsel hmul; rw [Rat.div_def] at this; grind
  refine ⟨hsel_diam, ?_⟩
  have h_id := (cvsa_residual_error_identity N w v sel hw_pos i₀ hsel0).1
  have habs_all : cvsa_mass_all N w * rat_abs (cvsa_out_sel N w v sel - cvsa_out_full N w v) ≤
      cvsa_mass_comp N w sel * diam := by
    rw [← rat_abs_mul_of_nonneg_left (by grind : 0 ≤ cvsa_mass_all N w), h_id]
    have hpt : (fun i : Fin N => if sel i then 0 else w i * (cvsa_out_sel N w v sel - v i)) =
        (fun i => if !sel i then w i * (cvsa_out_sel N w v sel - v i) else 0) :=
      funext fun i => by cases sel i <;> rfl
    have hcm : cvsa_mass_comp N w sel = sum_rat N (fun i => if !sel i then w i else 0) :=
      sum_rat_congr N _ _ fun i => by cases sel i <;> rfl
    rw [hpt, hcm]
    exact sum_rat_masked_abs_le N (fun i => !sel i) w (fun i => cvsa_out_sel N w v sel - v i)
      hw_nn (fun i _ => hsel_diam i)
  have hdiv := rat_le_div_of_mul_le hWall habs_all
  unfold cvsa_cov; rw [Rat.div_def] at hdiv ⊢; grind

end Qwen4Hyperopt.Exactness
