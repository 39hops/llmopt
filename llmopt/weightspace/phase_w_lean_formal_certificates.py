r"""Phase W Formal Lean 4 Certificate Suite (`PW_CERT_1` through `PW_CERT_8`) + Negative Formal Mutation Rejections.

Implements `phase_w_carbon_relay.md` L30, L164, and L297:
  - Compiles 8 new general mathematical lemmas (`PW_CERT_1..PW_CERT_8`) freshly through `lake env lean`
    (`leanprover/lean4:v4.33.0-rc2`, `0 sorry`, `0 native_decide`, `0 warnings`, `#print axioms` checked),
    reporting each new `PW_CERT_*` theorem explicitly rather than inferring coverage from cumulative counts.
  - Compiles 3 intentionally false/weakened formal mutations (`PW_MUT_1..PW_MUT_3`) and confirms Lean 4
    rejects all 3 (`returncode != 0`).
  - Also live-reverifies the prior 260 Phase E-V propositions (`260 + 8 = 268` cumulative, reported separately).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import resource
import subprocess
import sys
import time
from typing import Any

from llmopt.weightspace.phase_v9_checkable_proof_map import (
    verify_lean_phase_v_and_cumulative_260,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class LeanPhaseWCertSpec:
    cert_id: str
    study_tag: str
    category: str
    theorem_name: str
    hypotheses_and_implementation_gap: str
    claim_summary: str
    lean_block: str


def emit_lean_phase_w_suite() -> tuple[str, list[LeanPhaseWCertSpec]]:
    header = "\n".join([
        "import Mathlib.Algebra.BigOperators.Group.Finset.Basic",
        "import Mathlib.Algebra.BigOperators.Ring.Finset",
        "import Mathlib.Algebra.Order.BigOperators.Group.Finset",
        "import Mathlib.Data.Fin.Basic",
        "import Mathlib.Data.Fintype.BigOperators",
        "import Mathlib.Data.Fintype.Card",
        "import Mathlib.Data.Real.Basic",
        "import Mathlib.Tactic.FieldSimp",
        "import Mathlib.Tactic.Linarith",
        "import Mathlib.Tactic.NormNum",
        "import Mathlib.Tactic.Ring",
        "",
        "open scoped BigOperators",
        "",
        "set_option linter.unusedVariables false",
        "set_option linter.unusedSimpArgs false",
        "set_option maxHeartbeats 2400000",
        "",
        "noncomputable section",
        "namespace LLMOptPhaseWFoundations",
        "",
        "def iterMap {α : Type*} (F : α → α) : ℕ → α → α",
        "  | 0, x => x",
        "  | n + 1, x => F (iterMap F n x)",
        "",
    ])

    specs: list[LeanPhaseWCertSpec] = [
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_1",
            study_tag="W1",
            category="w1_nonlinear_fastforward_geometric_error_propagation",
            theorem_name="pw_cert_1_w1_fastforward_error_propagation",
            hypotheses_and_implementation_gap=(
                "Assumes non-negative real gain bound L >= 0 and per-step defect bound eps >= 0 holding at every "
                "visited trajectory point; deployed floating-point checks require validating domain enclosure first."
            ),
            claim_summary=(
                "If e(k+1) <= L * e(k) + eps for all k with L >= 0, then for every horizon n, "
                "e(n) <= L^n * e(0) + eps * sum_{j < n} L^j."
            ),
            lean_block="\n".join([
                "theorem pw_cert_1_w1_fastforward_error_propagation",
                "    (e : ℕ → ℝ) (L eps : ℝ) (hL : 0 ≤ L)",
                "    (hstep : ∀ k : ℕ, e (k + 1) ≤ L * e k + eps) :",
                "    ∀ n : ℕ, e n ≤ (L ^ n) * e 0 + eps * (∑ j ∈ Finset.range n, L ^ j) := by",
                "  intro n",
                "  induction n with",
                "  | zero => simp",
                "  | succ k ih =>",
                "    have hk : e (k + 1) ≤ L * e k + eps := hstep k",
                "    have hmul : L * e k ≤ L * ((L ^ k) * e 0 + eps * (∑ j ∈ Finset.range k, L ^ j)) := by",
                "      exact mul_le_mul_of_nonneg_left ih hL",
                "    rw [Finset.sum_range_succ, pow_succ']",
                "    have hsum_L : L * (∑ j ∈ Finset.range k, L ^ j) + 1 = (∑ j ∈ Finset.range k, L ^ j) * L + 1 := by ring",
                "    -- Notice sum_{j < k+1} L^j = 1 + L * sum_{j < k} L^j:",
                "    have hgeom : (∑ j ∈ Finset.range k, L ^ j) + L ^ k = 1 + L * (∑ j ∈ Finset.range k, L ^ j) := by",
                "      clear hk hmul ih hstep e eps hL hsum_L",
                "      induction k with",
                "      | zero => simp",
                "      | succ m ihm =>",
                "        rw [Finset.sum_range_succ, pow_succ']",
                "        linarith",
                "    calc e (k + 1) ≤ L * e k + eps := hk",
                "      _ ≤ L * ((L ^ k) * e 0 + eps * (∑ j ∈ Finset.range k, L ^ j)) + eps := by linarith",
                "      _ = (L * L ^ k) * e 0 + eps * (1 + L * (∑ j ∈ Finset.range k, L ^ j)) := by ring",
                "      _ = (L * L ^ k) * e 0 + eps * ((∑ j ∈ Finset.range k, L ^ j) + L ^ k) := by rw [← hgeom]",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_2",
            study_tag="W4a",
            category="w4a_centered_logit_2eps_unique_greedy_winner_invariance",
            theorem_name="pw_cert_2_w4a_centered_logit_2eps_winner_invariance",
            hypotheses_and_implementation_gap=(
                "Applies to real-valued logits with common scalar offset c; certifying greedy argmax under IEEE "
                "fp16/fp32 requires absorbing inner-product roundoff into eps."
            ),
            claim_summary=(
                "If |(l_i - c) - lhat_i| <= eps and |(l_j - c) - lhat_j| <= eps and lhat_i - lhat_j > 2 * eps, "
                "then true logit l_i strictly beats l_j (common offset c cancels identically)."
            ),
            lean_block="\n".join([
                "theorem pw_cert_2_w4a_centered_logit_2eps_winner_invariance",
                "    (li lj lhati lhatj c eps : ℝ)",
                "    (hi : |(li - c) - lhati| ≤ eps)",
                "    (hj : |(lj - c) - lhatj| ≤ eps)",
                "    (hgap : lhati - lhatj > 2 * eps) :",
                "    li > lj := by",
                "  have hi' := abs_le.mp hi",
                "  have hj' := abs_le.mp hj",
                "  linarith",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_3",
            study_tag="W5",
            category="w5_vocab_cluster_upper_lower_argmax_pruning_soundness",
            theorem_name="pw_cert_3_w5_cluster_pruning_soundness",
            hypotheses_and_implementation_gap=(
                "Assumes verified covering radius r_m >= ||w_j - c_m||_2, max bias b_max >= b_j, perturbation "
                "delta >= ||h - h_hat||_2, and float32 rounding margins eta_cand, eta_m."
            ),
            claim_summary=(
                "Proves that whenever a cluster's Cauchy-Schwarz + float32 rounding upper bound lies strictly below "
                "a candidate winner's lower bound, every competitor logit in that cluster is strictly below the winner."
            ),
            lean_block="\n".join([
                "theorem pw_cert_3_w5_cluster_pruning_soundness",
                "    (l_win l_comp lhat_win wnorm_win delta eta_win c_dot r_m h_norm c_norm b_max eta_m : ℝ)",
                "    (h_low : l_win ≥ lhat_win - wnorm_win * delta - eta_win)",
                "    (h_up : l_comp ≤ c_dot + r_m * h_norm + (c_norm + r_m) * delta + b_max + eta_m)",
                "    (h_sep : c_dot + r_m * h_norm + (c_norm + r_m) * delta + b_max + eta_m <",
                "             lhat_win - wnorm_win * delta - eta_win) :",
                "    l_comp < l_win := by",
                "  linarith",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_4",
            study_tag="W8_W10C",
            category="w8_w10c_affine_koopman_observable_induction_and_quadratic_invariant",
            theorem_name="pw_cert_4_w8_w10c_affine_koopman_induction_and_invariant",
            hypotheses_and_implementation_gap=(
                "Exact algebraic induction on any invariant domain where q(F(x)) = q(x) + k holds; finite trace agreement "
                "alone does not establish the hypothesis without symbolic polynomial verification."
            ),
            claim_summary=(
                "Proves (1) q(F(x)) = q(x) + k implies q(F^n(x)) = q(x) + n*k for all n, and (2) for X = x^2 + y, "
                "Y = x^4 + 2*x^2*y + y^2 - x^2 + y + k, the observable q(x,y) = y - x^2 satisfies q(X,Y) = q(x,y) + k."
            ),
            lean_block="\n".join([
                "theorem pw_cert_4_w8_w10c_affine_koopman_induction_and_invariant",
                "    {α : Type*} (F : α → α) (q : α → ℝ) (k : ℝ)",
                "    (hinv : ∀ z : α, q (F z) = q z + k) :",
                "    (∀ n : ℕ, ∀ z : α, q (iterMap F n z) = q z + (n : ℝ) * k) ∧",
                "    (∀ x y : ℝ, ((x ^ 4 + 2 * x ^ 2 * y + y ^ 2 - x ^ 2 + y + k) - (x ^ 2 + y) ^ 2) =",
                "                (y - x ^ 2) + k) := by",
                "  refine ⟨?_, ?_⟩",
                "  · intro n",
                "    induction n with",
                "    | zero => intro z; simp [iterMap]",
                "    | succ m ihm =>",
                "      intro z",
                "      simp only [iterMap]",
                "      rw [hinv, ihm z]",
                "      push_cast",
                "      ring",
                "  · intro x y; ring",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_5",
            study_tag="W6_W10A_W11",
            category="w6_w10a_w11_code_collision_deterministic_decoder_impossibility",
            theorem_name="pw_cert_5_code_collision_decoder_impossibility",
            hypotheses_and_implementation_gap=(
                "Applies unconditionally to any deterministic map (including arbitrary-bandwidth RKHS kernels, KV windows, "
                "or compressed latent summaries) operating solely on the collided representation E(x)."
            ),
            claim_summary=(
                "If two inputs x1, x2 produce the same compressed code E(x1) = E(x2) while requiring different answers "
                "g(x1) != g(x2), no deterministic decoder D can satisfy D(E(x)) = g(x) for all x."
            ),
            lean_block="\n".join([
                "theorem pw_cert_5_code_collision_decoder_impossibility",
                "    {α β γ : Type*} (E : α → γ) (g : α → β) (x1 x2 : α)",
                "    (hcoll : E x1 = E x2) (hne : g x1 ≠ g x2) :",
                "    ¬ ∃ D : γ → β, ∀ x : α, D (E x) = g x := by",
                "  rintro ⟨D, hD⟩",
                "  have h1 : D (E x1) = g x1 := hD x1",
                "  have h2 : D (E x2) = g x2 := hD x2",
                "  rw [hcoll] at h1",
                "  exact hne (h1.symm.trans h2)",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_6",
            study_tag="W12_W16a",
            category="w12_w16a_cyclic_ring_local_potential_telescoping_cancellation",
            theorem_name="pw_cert_6_cyclic_potential_telescoping_zero",
            hypotheses_and_implementation_gap=(
                "Certifies that any local cellular-automaton recurrence residual expressible as Phi(w_{i+1}) - Phi(w_i) "
                "sums to zero on every periodic ring of length L >= 1 (where wrap-around satisfies Phi(L) = Phi(0))."
            ),
            claim_summary=(
                "For any periodic site sequence with Phi(L) = Phi(0), sum_{i < L} (Phi(i + 1) - Phi(i)) = 0."
            ),
            lean_block="\n".join([
                "theorem pw_cert_6_cyclic_potential_telescoping_zero",
                "    (Phi : ℕ → ℝ) (L : ℕ) (hper : Phi L = Phi 0) :",
                "    (∑ i ∈ Finset.range L, (Phi (i + 1) - Phi i)) = 0 := by",
                "  have htel : ∀ n : ℕ, (∑ i ∈ Finset.range n, (Phi (i + 1) - Phi i)) = Phi n - Phi 0 := by",
                "    intro n",
                "    induction n with",
                "    | zero => simp",
                "    | succ m ihm =>",
                "      rw [Finset.sum_range_succ, ihm]",
                "      ring",
                "  rw [htel L, hper, sub_self]",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_7",
            study_tag="W16c",
            category="w16c_rule136_second_difference_run_multiplicity_recovery",
            theorem_name="pw_cert_7_w16c_rule136_second_difference_multiplicity_recovery",
            hypotheses_and_implementation_gap=(
                "Applies to non-all-ones periodic Rule 136 rings where one-run lengths j erode by 1 per step "
                "(N(t) = sum_{j} a_j * max(0, j - t)); all-ones ring has constant N(t) = n with second difference 0."
            ),
            claim_summary=(
                "Proves that for N(t) = sum_{j < M+2} a(j) * max(0, j - t) over integers, the second difference "
                "N(k - 1) - 2*N(k) + N(k + 1) recovers the exact run multiplicity a(k) for every 1 <= k <= M."
            ),
            lean_block="\n".join([
                "def r136Pop (M : ℕ) (a : ℕ → ℤ) (t : ℤ) : ℤ :=",
                "  ∑ j ∈ Finset.range (M + 2), a j * max 0 ((j : ℤ) - t)",
                "",
                "lemma piecewise_ramp_second_diff (j : ℕ) (k : ℕ) (hk : 1 ≤ k) :",
                "    max (0 : ℤ) ((j : ℤ) - ((k : ℤ) - 1)) - 2 * max 0 ((j : ℤ) - (k : ℤ)) +",
                "    max 0 ((j : ℤ) - ((k : ℤ) + 1)) = (if j = k then 1 else 0) := by",
                "  by_cases hjk : j = k",
                "  · subst hjk; omega",
                "  · simp only [hjk, ↓reduceIte]; omega",
                "",
                "theorem pw_cert_7_w16c_rule136_second_difference_multiplicity_recovery",
                "    (M : ℕ) (a : ℕ → ℤ) (k : ℕ) (hk1 : 1 ≤ k) (hkM : k ≤ M) :",
                "    r136Pop M a ((k : ℤ) - 1) - 2 * r136Pop M a (k : ℤ) + r136Pop M a ((k : ℤ) + 1) = a k := by",
                "  unfold r136Pop",
                "  have hlin : (∑ j ∈ Finset.range (M + 2), a j * max 0 ((j : ℤ) - ((k : ℤ) - 1))) -",
                "              2 * (∑ j ∈ Finset.range (M + 2), a j * max 0 ((j : ℤ) - (k : ℤ))) +",
                "              (∑ j ∈ Finset.range (M + 2), a j * max 0 ((j : ℤ) - ((k : ℤ) + 1))) =",
                "              ∑ j ∈ Finset.range (M + 2), a j * (max 0 ((j : ℤ) - ((k : ℤ) - 1)) -",
                "                2 * max 0 ((j : ℤ) - (k : ℤ)) + max 0 ((j : ℤ) - ((k : ℤ) + 1))) := by",
                "    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]",
                "    refine Finset.sum_congr rfl ?_",
                "    intro j _",
                "    ring",
                "  rw [hlin]",
                "  have hrew : ∑ j ∈ Finset.range (M + 2), a j * (max 0 ((j : ℤ) - ((k : ℤ) - 1)) -",
                "                2 * max 0 ((j : ℤ) - (k : ℤ)) + max 0 ((j : ℤ) - ((k : ℤ) + 1))) =",
                "              ∑ j ∈ Finset.range (M + 2), (if j = k then a j else 0) := by",
                "    refine Finset.sum_congr rfl ?_",
                "    intro j _",
                "    rw [piecewise_ramp_second_diff j k hk1]",
                "    by_cases h : j = k <;> simp [h]",
                "  rw [hrew]",
                "  have hmem : k ∈ Finset.range (M + 2) := by simp; omega",
                "  simp [hmem]",
            ]),
        ),
        LeanPhaseWCertSpec(
            cert_id="PW_CERT_8",
            study_tag="W9",
            category="w9_bimodal_z23_quadratic_roots_invalid_rounded_midpoint",
            theorem_name="pw_cert_8_w9_bimodal_z23_invalid_midpoint",
            hypotheses_and_implementation_gap=(
                "Finite algebraic certificate over Z_23 verifying that every bimodal residue pair {r, 23 - r} "
                "for 1 <= r <= 10 has invalid rounded midpoints 11 and 12."
            ),
            claim_summary=(
                "For every r in 1..10, r and 23 - r are distinct valid roots mod 23 ((r^2) % 23 = ((23-r)^2) % 23), "
                "while neither midpoint rounding 11 nor 12 is a valid root."
            ),
            lean_block="\n".join([
                "theorem pw_cert_8_w9_bimodal_z23_invalid_midpoint :",
                "    ∀ r : Fin 11, 0 < r.val →",
                "      ((r.val * r.val) % 23 = ((23 - r.val) * (23 - r.val)) % 23) ∧",
                "      (r.val ≠ 23 - r.val) ∧",
                "      ((11 * 11) % 23 ≠ (r.val * r.val) % 23) ∧",
                "      ((12 * 12) % 23 ≠ (r.val * r.val) % 23) := by",
                "  decide",
            ]),
        ),
    ]

    body_blocks = [sp.lean_block + f"\n#print axioms {sp.theorem_name}\n" for sp in specs]
    footer = "\nend LLMOptPhaseWFoundations\nend\n"
    return header + "\n".join(body_blocks) + footer, specs


def verify_negative_lean_mutations_rejected(leancheck_dir: Path, lake_bin: str, lean_bin: str) -> list[dict[str, Any]]:
    """Compile 3 weakened/false formal mutations and verify Lean 4 rejects all 3 (`returncode != 0`)."""
    mutations = [
        (
            "PW_MUT_1_dropped_eps_accumulation",
            "import Mathlib.Data.Real.Basic\nimport Mathlib.Tactic.Linarith\n"
            "theorem bad1 (e0 e1 L eps : ℝ) (h : e1 ≤ L * e0 + eps) : e1 ≤ L * e0 := by linarith\n",
        ),
        (
            "PW_MUT_2_weakened_2eps_gap_to_1eps",
            "import Mathlib.Data.Real.Basic\nimport Mathlib.Tactic.Linarith\n"
            "theorem bad2 (li lj lhati lhatj eps : ℝ) (hi : |li - lhati| ≤ eps) (hj : |lj - lhatj| ≤ eps) "
            "(hg : lhati - lhatj > eps) : li > lj := by have a := abs_le.mp hi; have b := abs_le.mp hj; linarith\n",
        ),
        (
            "PW_MUT_3_dropped_collision_hypothesis",
            "theorem bad3 {α β γ : Type} (E : α → γ) (g : α → β) (x1 x2 : α) (hne : g x1 ≠ g x2) : "
            "¬ ∃ D : γ → β, ∀ x : α, D (E x) = g x := by rintro ⟨D, hD⟩; exact hne ((hD x1).symm.trans (hD x2))\n",
        ),
    ]
    out: list[dict[str, Any]] = []
    for m_id, m_src in mutations:
        tmp_m = leancheck_dir / f"_tmp_{m_id}.lean"
        tmp_m.write_text(m_src, encoding="utf-8")
        try:
            proc = subprocess.run(
                [lake_bin, "env", lean_bin, tmp_m.name],
                cwd=str(leancheck_dir),
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            out.append({
                "mutation_id": m_id,
                "returncode": proc.returncode,
                "rejected_as_expected": bool(proc.returncode != 0),
            })
        finally:
            if tmp_m.exists():
                tmp_m.unlink()
    return out


def run_phase_w_lean_formal_verification(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    lean_src, specs = emit_lean_phase_w_suite()
    leancheck_dir = REPO_ROOT / "scratch" / "leancheck"
    elan_bin = Path.home() / ".elan" / "bin"
    lake_bin = str(elan_bin / "lake") if (elan_bin / "lake").exists() else "lake"
    lean_bin = str(elan_bin / "lean") if (elan_bin / "lean").exists() else "lean"

    tmp_path = leancheck_dir / "_tmp_phase_w_foundations_certs.lean"
    tmp_path.write_text(lean_src, encoding="utf-8")
    t_w0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [lake_bin, "env", lean_bin, tmp_path.name],
            cwd=str(leancheck_dir),
            capture_output=True,
            text=True,
            timeout=240,
            check=False,
        )
        w_wall_s = time.perf_counter() - t_w0
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    zero_sorry = ("sorry" not in lean_src) and ("declaration uses 'sorry'" not in combined)
    zero_native_decide = ("native_decide" not in lean_src) and ("Lean.ofReduceBool" not in combined)
    zero_warnings = "warning:" not in combined.lower()
    axiom_print_lines = re.findall(r"depends on axioms:\s*\[([^\]]*)\]", combined)
    axiom_no_axioms_lines = re.findall(r"does not depend on any axioms", combined)
    total_axiom_prints = len(axiom_print_lines) + len(axiom_no_axioms_lines)

    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    observed_axioms: set[str] = set()
    for m in axiom_print_lines:
        for tok in m.split(","):
            t_ax = tok.strip()
            if t_ax:
                observed_axioms.add(t_ax)
    nonstandard_axioms = sorted(observed_axioms - allowed_axioms)
    verified_w = (
        proc.returncode == 0
        and zero_sorry
        and zero_native_decide
        and zero_warnings
        and len(nonstandard_axioms) == 0
        and total_axiom_prints == len(specs)
    )
    if not verified_w:
        raise RuntimeError(
            f"Lean Phase W verification failed (rc={proc.returncode}, prints={total_axiom_prints}/{len(specs)}):\n{combined}"
        )

    neg_muts = verify_negative_lean_mutations_rejected(leancheck_dir, lake_bin, lean_bin)
    hist_260 = verify_lean_phase_v_and_cumulative_260(REPO_ROOT)

    verdicts = {
        "all_8_new_pw_cert_theorems_compiled_cleanly": bool(verified_w and len(specs) == 8),
        "all_3_negative_formal_mutations_rejected_by_lean4": all(m["rejected_as_expected"] for m in neg_muts),
        "prior_260_propositions_live_reverified_separately": bool(
            int(hist_260["cumulative_lean_propositions_verified"]) == 260
        ),
        "no_scipy_imported": "scipy" not in sys.modules,
    }

    mod_path = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_w_lean_formal_certificates_2026_12_20w",
        "registered_study": "PHASE-W-LEAN4-FORMAL-CERTIFICATES-PW1-TO-PW8-0",
        "evaluation_module": "llmopt/weightspace/phase_w_lean_formal_certificates.py",
        "evaluation_module_sha256": _sha256_file(mod_path),
        "lean_toolchain": hist_260["lean_toolchain"],
        "scipy_imported": "scipy" in sys.modules,
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
        "new_phase_w_theorems_count": len(specs),
        "new_phase_w_compile_wall_s": round(w_wall_s, 3),
        "new_phase_w_zero_sorry": zero_sorry,
        "new_phase_w_zero_native_decide": zero_native_decide,
        "new_phase_w_zero_warnings": zero_warnings,
        "new_phase_w_observed_axioms": sorted(observed_axioms),
        "new_phase_w_certificates": [
            {
                "cert_id": sp.cert_id,
                "study_tag": sp.study_tag,
                "category": sp.category,
                "theorem_name": sp.theorem_name,
                "claim_summary": sp.claim_summary,
                "hypotheses_and_implementation_gap": sp.hypotheses_and_implementation_gap,
                "status": "VERIFIED",
            }
            for sp in specs
        ],
        "negative_formal_mutations": neg_muts,
        "prior_cumulative_260_reverification": {
            "prior_verified_count": int(hist_260["cumulative_lean_propositions_verified"]),
            "total_with_new_phase_w": int(hist_260["cumulative_lean_propositions_verified"]) + len(specs),
        },
        "verdicts": verdicts,
        "all_verdicts_pass": bool(all(verdicts.values())),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
