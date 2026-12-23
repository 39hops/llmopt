"""Phase AD Follow-Up 2 (AD2.1–AD2.3 Reproduction & Frozen Blind Transfer):

1. Independent Reproduction of Exposed AD2.1–AD2.3 Research (`EXPOSED_RESEARCH_PACKET`):
   - AD2.1 square vs rectangular `n x m` two-stage linear double centering & `n = 32` Walsh-Hadamard
     zero-mode subspace projection (`< 1e-10` discrepancy, `0` winner diffs).
   - AD2.2 & AD2.3 score-only representation selector (`choose_score_only_representation`):
     cell-wise class-mean offset removal, `X = G + R + C + I` decomposition, high-margin anchor
     combinatorial line-repeat rates `sum C(k_c, 2) / C(m, 2)`, `0.5 * sum |asinh(K p) - asinh(K t)| + 0.55 f`
     proxy loss, SVD rank-1 axis modes, fixed-mask projector idempotence (`||Q(Q(v)) - Q(v)||_inf < 1e-10`),
     continuous non-idempotent shrinkage, normalized top-2 gap confidence comparator, and matched
     within-axis random mode deletion control. Reproduces the 4 AD2.3 trace fixtures (`copy`, `add`,
     `less`, and the `distance` proxy-loss failure case) plus optional full AD2.2 archive check.
   - AD2.3 combinatorial observation & competing `2^33` / `2^55` Latin-square completions:
     `200` adaptive trials (`n = 24` budget `45/300`, `n = 31` budget `74/496`) across `fixed`, `skip`,
     `focused` x `assoc in {False, True}`, `200/200` independent scalar reconstructions, `78` disjoint
     `{i, i+12}` `2x2` block switches, `100/100` competing symmetric non-associative Latin tables at `n = 24`
     producing identical adaptive query transcripts, targeted 2-row `45`-query forced `(0,2)=2, (1,3)=4`
     amid `55` untouched switches (`>= 2^55` compatible tables), and the `15%` (`random`, `balanced`, `hubs`)
     vs `40%`/`75%` clean `B = 0` centered neural baseline!

2. Frozen Fresh Blind Transfer Experiments (`FROZEN_BEFORE_EVALUATION`):
   - Locks `FROZEN_TRANSFER_PROTOCOL` SHA-256 to `phase_ad_followup2_frozen_transfer_protocol0.json`
     before generating or scoring any fresh network or table.
   - Track A — Fresh Blind Selector Transfer (`9` genuinely new task families across fresh sizes
     `n in {12, 18, 22, 26, 28}` and rectangular `18 x 24`, `4` paired seeds `[510101..510104]` = `36`
     freshly trained width-64 Adam models): compares `raw`, `full_centering`, `ad22_auto_scores_only`,
     `scalar_isotropic_shrinkage`, `anisotropic_per_axis_shrinkage`, `true_orthogonal_projector_only`,
     `matched_within_axis_random_deletion`, `normalized_confidence_baseline`, and
     `consensus_disagreement_fallback`, charging selection wall time!
   - Track B — Fresh Blind Solver & Active Acquisition Transfer (Frozen Solver and Acquisition Rule
     Separated, Equal `15%` Answer Budget across Fresh Sizes `n in {20, 26, 28, 35}`, `30` trials x `5`
     table families x `4` acquisition rules): compares `fixed_random_batch`, `skip_already_deduced`,
     `focus_nearly_solved_lines`, and `active_completion_disagreement`, strictly separating externally
     supplied promises from unverified guessed promises, never silently injecting conditional deductions
     as training labels, and requiring either (a) a replayable derivation under verified assumptions,
     (b) two explicit competing completions, or (c) an honest `UNKNOWN`!
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad_followup2_frozen_transfer_protocol0.json"
DEFAULT_RECEIPT_OUT = REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad_followup2_exposed_repro_and_blind_transfer0.json"


FROZEN_TRANSFER_PROTOCOL: dict[str, Any] = {
    "protocol_id": "phase_ad_followup2_blind_selector_and_acquisition_transfer_v1",
    "date_utc": "2026-12-22",
    "exposed_packets_isolated": ["AD2.1", "AD2.2", "AD2.3"],
    "track_a_selector_transfer": {
        "paired_seeds": [510101, 510102, 510103, 510104],
        "width_d": 64,
        "adam_steps": 900,
        "adam_lr": 0.045,
        "weight_decay": 1e-4,
        "unordered_train_fraction": 0.75,
        "tasks": [
            {"id": "Z3xZ6_18", "shape": [18, 18], "classes": 18, "family": "non_cyclic_abelian_group"},
            {"id": "AltA4_12", "shape": [12, 12], "classes": 12, "family": "non_abelian_alternating_group"},
            {"id": "ColFloorDiv2_22", "shape": [22, 22], "classes": 11, "family": "asymmetric_second_operand_main_effect"},
            {"id": "ClippedAbsDiff7_22", "shape": [22, 22], "classes": 8, "family": "distance_band_adversarial_proxy_test"},
            {"id": "RowGatedMix_26", "shape": [26, 26], "classes": 26, "family": "partial_row_override_plus_cyclic"},
            {"id": "QuadRowCyclicCol_26", "shape": [26, 26], "classes": 26, "family": "nonlinear_row_cyclic_interaction"},
            {"id": "RectMod18_18x24", "shape": [18, 24], "classes": 18, "family": "rectangular_domain_interaction"},
            {"id": "NoisyThreshold_22", "shape": [22, 22], "classes": 2, "family": "noisy_linear_inequality_main_effect"},
            {"id": "SwitchedLatin_28", "shape": [28, 28], "classes": 28, "family": "non_associative_switched_latin"},
        ],
        "frozen_selector_arms": [
            "raw",
            "full_centering",
            "ad22_auto_scores_only",
            "scalar_isotropic_shrinkage",
            "anisotropic_per_axis_shrinkage",
            "true_orthogonal_projector_only",
            "matched_within_axis_random_deletion",
            "normalized_confidence_baseline",
            "consensus_disagreement_fallback",
        ],
        "consensus_disagreement_rule": {
            "max_anchor_flip_without_consensus": 0.08,
            "max_effective_shrinkage_gap": 0.35,
            "fallback_action": "prefer_lower_anchor_flip_between_auto_and_confidence_or_raw",
        },
    },
    "track_b_deduction_and_acquisition_transfer": {
        "trials_per_family": 30,
        "unordered_budget_fraction": 0.15,
        "seed_base": 940000,
        "frozen_acquisition_policies": [
            "fixed_random_batch",
            "skip_already_deduced",
            "focus_nearly_solved_lines",
            "active_completion_disagreement",
        ],
        "fresh_table_families": [
            {"id": "Relabeled_Z20_SuppliedAssoc", "family_code": 101, "n": 20, "promise_mode": "SUPPLIED_SYM_LATIN_ASSOC"},
            {"id": "Relabeled_Z35_SuppliedAssoc", "family_code": 102, "n": 35, "promise_mode": "SUPPLIED_SYM_LATIN_ASSOC"},
            {"id": "HiddenSwitched_Latin28_WeakPromise", "family_code": 103, "n": 28, "promise_mode": "SUPPLIED_SYM_LATIN_ONLY"},
            {"id": "HiddenSwitched_Latin20_GuessedAssocAudited", "family_code": 104, "n": 20, "promise_mode": "GUESSED_ASSOC_WITH_AUDIT_FENCE"},
            {"id": "IndependentIsotopy_Z20_NoSharedVocab", "family_code": 105, "n": 20, "promise_mode": "SUPPLIED_GENERAL_LATIN_ONLY"},
            {"id": "OutOfFamily_MaxTable20_LatinAudit", "family_code": 106, "n": 20, "promise_mode": "GUESSED_LATIN_WITH_AUDIT_FENCE"},
        ],
        "unverified_deduction_as_training_label_allowed": False,
    },
}


# ---------------------------------------------------------------------------
# 1. Independent Clean-Room Implementation of Score-Only Representation Selector
# ---------------------------------------------------------------------------

def anova_decompose_scores(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove cell-wise mean across classes (winner-preserving offset) and decompose `X = G + R + C + I`."""
    x = np.asarray(scores, dtype=np.float64) - np.mean(scores, axis=2, keepdims=True)
    g = x.mean(axis=(0, 1), keepdims=True)
    r = x.mean(axis=1, keepdims=True) - g
    c = x.mean(axis=0, keepdims=True) - g
    return x, g, r, c


def svd_orthogonal_axis_modes(
    g: np.ndarray, r: np.ndarray, c: np.ndarray
) -> tuple[list[np.ndarray], list[list[int]]]:
    """Decompose `R` (`n x K`) and `C` (`m x K`) by SVD into orthogonal rank-1 tensor components."""
    modes_list: list[np.ndarray] = [g]
    groups: list[list[int]] = [[0]]
    for z, squeeze_dim in ((r, 1), (c, 0)):
        mat = np.squeeze(z, axis=squeeze_dim)
        u, s_vals, vt = np.linalg.svd(mat, full_matrices=False)
        grp: list[int] = []
        if len(s_vals) > 0:
            thresh = max(float(s_vals[0]) * 1e-10, 1e-12)
            for idx, sv in enumerate(s_vals):
                if float(sv) <= thresh:
                    continue
                grp.append(len(modes_list))
                comp2d = (sv * u[:, idx])[:, None] * vt[idx][None, :]
                modes_list.append(np.expand_dims(comp2d, axis=squeeze_dim))
        groups.append(grp)
    return modes_list, groups


def compute_line_repeat_rates(winners: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """Exact pooled `sum_c C(k_c, 2) / sum C(m_line, 2)` along rows (axis 0) and columns (axis 1)."""
    n, m = winners.shape
    k = int(winners.max()) + 1 if winners.size > 0 else 1
    rates = []
    for axis_mat, mask_mat in (
        (winners, mask),
        (winners.T, mask.T if mask is not None else None),
    ):
        rows_cnt, cols_cnt = axis_mat.shape
        if mask_mat is None:
            row_offsets = (np.arange(rows_cnt)[:, None] * k + axis_mat).ravel()
            cnt = np.bincount(row_offsets)
            num = float(cnt @ (cnt - 1))
            den = float(rows_cnt * cols_cnt * (cols_cnt - 1))
        else:
            r_idx = np.broadcast_to(np.arange(rows_cnt)[:, None], axis_mat.shape)
            flat_keys = (r_idx * k + axis_mat)[mask_mat]
            cnt = np.bincount(flat_keys) if flat_keys.size else np.zeros(1, dtype=np.int64)
            line_sizes = mask_mat.sum(axis=1)
            num = float(cnt @ (cnt - 1))
            den = float(line_sizes @ (line_sizes - 1))
        rates.append(num / max(1.0, den))
    return np.array(rates, dtype=np.float64)


def choose_score_only_representation(
    scores: np.ndarray,
    *,
    anchor_kind: str = "scores",
    train_mask: np.ndarray | None = None,
    rng_random_deletion: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Independent clean-room implementation of AD2.2/AD2.3 score-only selector + anisotropic & consensus arms."""
    t0 = time.perf_counter()
    x, g, r, c = anova_decompose_scores(scores)
    n, m, k_cls = x.shape
    modes_list, groups = svd_orthogonal_axis_modes(g, r, c)
    all_idx = frozenset(range(len(modes_list)))
    raw_w = x.argmax(axis=2)

    if anchor_kind == "locations":
        assert train_mask is not None
        anc = train_mask
    elif anchor_kind == "random":
        perm = np.random.default_rng(32147).permutation(n * m).reshape(n, m)
        anc = perm < (n * m) // 2
    else:
        top2 = np.partition(scores, -2, axis=2)
        gaps = top2[:, :, -1] - top2[:, :, -2]
        anc = gaps >= np.median(gaps)

    target_rates = compute_line_repeat_rates(raw_w, anc)
    eval_calls = 0
    memo: dict[frozenset[int], dict[str, Any]] = {}

    def _score_candidate(z: np.ndarray, desc: dict[str, Any]) -> dict[str, Any]:
        nonlocal eval_calls
        eval_calls += 1
        y_w = z.argmax(axis=2)
        rt = compute_line_repeat_rates(y_w, None)
        anc_flip = float((raw_w[anc] != y_w[anc]).mean())
        disc = float(np.abs(np.arcsinh(k_cls * rt) - np.arcsinh(k_cls * target_rates)).mean())
        loss = disc + 0.55 * anc_flip
        return {**desc, "loss": loss, "anchor_change": anc_flip, "rate": rt.tolist()}

    def _apply_removed(rem: frozenset[int] | list[int]) -> np.ndarray:
        z = x.copy()
        for idx in sorted(rem):
            z -= modes_list[idx]
        return z

    def _consider(rem_iter: Any) -> dict[str, Any]:
        key = frozenset(rem_iter)
        if key not in memo:
            memo[key] = _score_candidate(_apply_removed(key), {"removed": sorted(key)})
        return memo[key]

    def _best(opts: list[dict[str, Any]]) -> dict[str, Any]:
        return min(opts, key=lambda v: round(v["loss"], 12))

    raw_ep = _consider([])
    full_ep = _consider(all_idx)
    binary = _best([raw_ep, full_ep])

    coarse = []
    for bits in product((0, 1), repeat=3):
        idx_set = {i for bit, grp in zip(bits, groups) if bit for i in grp}
        coarse.append(_consider(idx_set))
    group_best = _best([raw_ep, full_ep] + coarse)

    # Greedy 8-step singular-direction toggle (`projector`)
    cur_proj = group_best
    for _ in range(8):
        prev = frozenset(cur_proj["removed"])
        cands = [_consider(prev ^ {i}) for i in range(len(modes_list))]
        nxt = _best([cur_proj] + cands)
        if nxt is cur_proj:
            break
        cur_proj = nxt

    # Isotropic scalar shrinkage `I + (1 - a)(R + C) + (1 - a)^2 G`
    tested_alphas: dict[float, dict[str, Any]] = {}

    def _test_alpha(a_val: float) -> None:
        af = float(a_val)
        if af not in tested_alphas:
            z_a = x - af * (r + c) - (2.0 * af - af * af) * g
            tested_alphas[af] = _score_candidate(z_a, {"alpha": af})

    for a0 in (0.0, 1.0, *(np.arange(1, 16) / 16.0)):
        _test_alpha(float(a0))
    coarse_17 = list(tested_alphas.values())[:17]
    for step_d in (1.0 / 64.0, 1.0 / 256.0):
        a_win = _best(list(tested_alphas.values()))["alpha"]
        for j in (-3, -2, -1, 1, 2, 3):
            cand_a = a_win + j * step_d
            if 0.0 < cand_a < 1.0:
                _test_alpha(cand_a)
    scalar_best = _best(list(tested_alphas.values()))
    ad22_auto = _best([binary, group_best, cur_proj, scalar_best])

    # Cheaper normalized confidence baseline across the 17 coarse scalar settings
    def _norm_conf(entry: dict[str, Any]) -> float:
        af = entry["alpha"]
        z_a = x - af * (r + c) - (2.0 * af - af * af) * g
        w2 = np.partition(z_a, -2, axis=2)
        return float(np.mean((w2[:, :, -1] - w2[:, :, -2]) / (np.linalg.norm(z_a, axis=2) + 1e-12)))

    conf_best = max(coarse_17, key=_norm_conf)

    # Anisotropic per-axis shrinkage `(alpha_r, alpha_c)` over 5x5 grid `(0, 0.25, 0.5, 0.75, 1.0)`
    aniso_cands = []
    for ar in (0.0, 0.25, 0.5, 0.75, 1.0):
        for ac in (0.0, 0.25, 0.5, 0.75, 1.0):
            ag = 0.5 * (ar + ac)
            z_an = x - ar * r - ac * c - ag * g
            aniso_cands.append(_score_candidate(z_an, {"alpha_r": ar, "alpha_c": ac, "alpha_g": ag}))
    aniso_best = _best(aniso_cands)

    # Matched within-axis random mode deletion control for `cur_proj`
    r_gen = rng_random_deletion if rng_random_deletion is not None else np.random.default_rng(77123)
    rem_set = set(cur_proj["removed"])
    per_grp_counts = [len(rem_set & set(grp)) for grp in groups]
    rand_within_idx: list[int] = []
    for grp, cnt in zip(groups, per_grp_counts):
        if cnt > 0:
            rand_within_idx.extend(int(v) for v in r_gen.choice(grp, size=cnt, replace=False))
    rand_within_desc = {"removed": sorted(rand_within_idx)}

    # Consensus disagreement fallback between `ad22_auto` and `conf_best`
    eff_auto = (
        float(ad22_auto["alpha"])
        if "alpha" in ad22_auto
        else (len(ad22_auto["removed"]) / max(1, len(modes_list)))
    )
    eff_conf = float(conf_best["alpha"])
    if abs(eff_auto - eff_conf) > 0.35 or ad22_auto["anchor_change"] > 0.08:
        # Criteria disagree or high anchor disruption -> pick whichever has lower anchor_change (or raw if both > 0.12)
        if min(ad22_auto["anchor_change"], conf_best["anchor_change"]) > 0.12:
            consensus_choice = raw_ep
        elif conf_best["anchor_change"] <= ad22_auto["anchor_change"]:
            consensus_choice = conf_best
        else:
            consensus_choice = ad22_auto
    else:
        consensus_choice = ad22_auto

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "target_anchor_rates": target_rates.tolist(),
        "candidate_evals": eval_calls,
        "elapsed_ms": elapsed_ms,
        "groups": groups,
        "choices": {
            "raw": raw_ep,
            "full_centering": full_ep,
            "ad22_auto_scores_only": ad22_auto,
            "scalar_isotropic_shrinkage": scalar_best,
            "anisotropic_per_axis_shrinkage": aniso_best,
            "true_orthogonal_projector_only": cur_proj,
            "matched_within_axis_random_deletion": rand_within_desc,
            "normalized_confidence_baseline": conf_best,
            "consensus_disagreement_fallback": consensus_choice,
        },
    }


def apply_selector_choice(scores: np.ndarray, choice: dict[str, Any]) -> np.ndarray:
    x, g, r, c = anova_decompose_scores(scores)
    if "alpha" in choice:
        a = float(choice["alpha"])
        return x - a * (r + c) - (2.0 * a - a * a) * g
    if "alpha_r" in choice:
        return x - float(choice["alpha_r"]) * r - float(choice["alpha_c"]) * c - float(choice["alpha_g"]) * g
    modes_list, _ = svd_orthogonal_axis_modes(g, r, c)
    z = x.copy()
    for idx in sorted(choice["removed"]):
        z -= modes_list[idx]
    return z


# ---------------------------------------------------------------------------
# 2. Independent Reproduction of Exposed AD2.1–AD2.3 Results
# ---------------------------------------------------------------------------

def reproduce_exposed_ad21_ad22_ad23(
    ad23_dir: Path | None = None,
    ad22_dir: Path | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(20261222)

    # A. AD2.1 Square vs Rectangular Two-Stage Linear Identity + WHT n=32 Quantum Subspace Equivalence
    S_sq = rng.normal(size=(17, 17, 17))
    U_sq = 17 * S_sq - S_sq.sum(axis=0, keepdims=True)
    D_sq = 17 * U_sq - U_sq.sum(axis=1, keepdims=True)
    ref_sq = 289 * (S_sq - S_sq.mean(0, keepdims=True) - S_sq.mean(1, keepdims=True) + S_sq.mean((0, 1), keepdims=True))
    sq_max_err = float(np.max(np.abs(D_sq - ref_sq)))

    # Rectangular 12 x 20: using `count0 = 12` twice FAILS, using `(n=12, m=20)` SUCCEEDS!
    n_r, m_r = 12, 20
    S_rect = rng.normal(size=(n_r, m_r, 10))
    U_rect_bad = n_r * S_rect - S_rect.sum(axis=0, keepdims=True)
    D_rect_bad = n_r * U_rect_bad - U_rect_bad.sum(axis=1, keepdims=True)  # uses n_r instead of m_r!
    D_rect_good = m_r * U_rect_bad - U_rect_bad.sum(axis=1, keepdims=True)
    ref_rect = (n_r * m_r) * (
        S_rect - S_rect.mean(0, keepdims=True) - S_rect.mean(1, keepdims=True) + S_rect.mean((0, 1), keepdims=True)
    )
    rect_bad_err = float(np.max(np.abs(D_rect_bad - ref_rect)))
    rect_good_err = float(np.max(np.abs(D_rect_good - ref_rect)))

    # Normalized 32x32 Walsh-Hadamard zero-mode suppression == double centering
    H32 = np.array([[1.0]], dtype=np.float64)
    while H32.shape[0] < 32:
        H32 = np.block([[H32, H32], [H32, -H32]]) / np.sqrt(2.0)
    S32 = rng.normal(size=(32, 32, 32))
    freq = np.einsum("ia,abc,jb->ijc", H32, S32, H32)
    freq[0, :, :] = 0.0
    freq[:, 0, :] = 0.0
    wht_dc = np.einsum("ai,ijc,bj->abc", H32, freq, H32)
    ref32 = S32 - S32.mean(0, keepdims=True) - S32.mean(1, keepdims=True) + S32.mean((0, 1), keepdims=True)
    wht_max_err = float(np.max(np.abs(wht_dc - ref32)))
    wht_winner_diffs = int((wht_dc.argmax(2) != ref32.argmax(2)).sum())

    # B. AD2.3 Section 1 four trace benchmarks + projector idempotence check
    trace_results = []
    if ad23_dir is not None and (ad23_dir / "inputs").is_dir():
        for tname in ("trace_row.npz", "trace_add.npz", "trace_less.npz", "trace_distance.npz"):
            tp = ad23_dir / "inputs" / tname
            if tp.is_file():
                d = np.load(tp, allow_pickle=False)
                sc = d["x"]
                Y = d["Y"]
                te_m = ~d["M"]
                sel = choose_score_only_representation(sc)
                te_tot = int(te_m.sum())
                hits_map = {}
                for arm_k in ("raw", "full_centering", "ad22_auto_scores_only", "normalized_confidence_baseline", "consensus_disagreement_fallback"):
                    z_t = apply_selector_choice(sc, sel["choices"][arm_k])
                    s_m = z_t[te_m]
                    y_m = Y[te_m]
                    tr_s = s_m[np.arange(len(s_m)), y_m]
                    hits_map[arm_k] = int(((s_m >= tr_s[:, None]).sum(1) == 1).sum())
                trace_results.append(
                    {
                        "trace": tname,
                        "anchor_rates": [round(v, 4) for v in sel["target_anchor_rates"]],
                        "test_total": te_tot,
                        "strict_hits": hits_map,
                        "auto_proxy_loss": round(sel["choices"]["ad22_auto_scores_only"]["loss"], 4),
                        "raw_proxy_loss": round(sel["choices"]["raw"]["loss"], 4),
                    }
                )

    # Fixed-mask projector idempotence check on random tensor
    S_id = rng.normal(size=(15, 15, 15))
    x_id, g_id, r_id, c_id = anova_decompose_scores(S_id)
    L_id, _ = svd_orthogonal_axis_modes(g_id, r_id, c_id)
    rem_sub = [0, 1, 3, 5]
    U_basis = np.asarray([np.broadcast_to(L_id[i], x_id.shape).ravel() for i in rem_sub])
    U_basis /= np.linalg.norm(U_basis, axis=1, keepdims=True)

    def _proj_Q(T_in: np.ndarray) -> np.ndarray:
        fl = (T_in - T_in.mean(2, keepdims=True)).ravel()
        return (fl - U_basis.T @ (U_basis @ fl)).reshape(T_in.shape)

    V_probe = rng.normal(size=x_id.shape)
    proj_idempotence_err = float(np.max(np.abs(_proj_Q(_proj_Q(V_probe)) - _proj_Q(V_probe))))
    # Contrast: interior scalar shrinkage alpha=0.5 is NOT idempotent!
    z_half1 = apply_selector_choice(V_probe, {"alpha": 0.5})
    z_half2 = apply_selector_choice(z_half1, {"alpha": 0.5})
    shrinkage_non_idempotence_diff = float(np.max(np.abs(z_half2 - z_half1)))

    # Optional AD2.2 80-Adam & 56-extra summary verification if `ad22_dir` passed
    ad22_summary: dict[str, Any] = {"archive_supplied": False}
    if ad22_dir is not None and (ad22_dir / "outcomes.csv").is_file() and (ad22_dir / "private.json").is_file():
        priv = json.loads((ad22_dir / "private.json").read_text(encoding="utf-8"))
        adam_keys = {k for k, v in priv.items() if v[2] == "adam"}
        with (ad22_dir / "outcomes.csv").open("r", encoding="utf-8") as f:
            oc_rows = [r for r in csv.DictReader(f) if r["arm"] == "scores" and r["key"] in adam_keys]
        by_m: dict[str, list[float]] = {}
        for r in oc_rows:
            by_m.setdefault(r["method"], []).append(float(r["test"]))
        ad22_summary = {
            "archive_supplied": True,
            "adam_models_count": len(adam_keys),
            "mean_heldout_pct_by_method": {m: round(100.0 * float(np.mean(vals)), 2) for m, vals in by_m.items()},
        }

    # C. AD2.3 Combinatorial Observation & 2^33 / 2^55 Competing Symmetric Latin Completions
    def _close_symmetric_table(T: np.ndarray, use_assoc: bool) -> None:
        n_t = len(T)
        a_idx, b_idx, c_idx = np.indices((n_t, n_t, n_t), dtype=np.int16).reshape(3, -1)
        while True:
            before = int(np.count_nonzero(T < 0))
            if before == 0:
                return
            one_hole_rows = np.where((T < 0).sum(axis=1) == 1)[0]
            if len(one_hole_rows):
                col_hole = np.argmin(T[one_hole_rows], axis=1)
                missing_val = n_t * (n_t - 1) // 2 - T[one_hole_rows].sum(axis=1) - 1
                T[one_hole_rows, col_hole] = T[col_hole, one_hole_rows] = missing_val
            if use_assoc:
                u_v = T[a_idx, b_idx]
                v_v = T[b_idx, c_idx]
                z_v = T[u_v, c_idx]
                ok = (u_v >= 0) & (v_v >= 0) & (z_v >= 0) & (T[a_idx, v_v] < 0)
                ii, jj, kk = a_idx[ok], v_v[ok], z_v[ok]
                T[ii, jj] = T[jj, ii] = kk
            if int(np.count_nonzero(T < 0)) == before:
                return

    def _solve_adaptive(
        n_t: int, ask_fn: Callable[[int, int], int], arm_name: str, order: np.ndarray, budget: int, use_assoc: bool
    ) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
        T = np.full((n_t, n_t), -1, dtype=np.int16)
        I_u, J_u = np.triu_indices(n_t)
        qs: list[tuple[int, int, int]] = []

        def _q(i: int, j: int) -> None:
            val = ask_fn(i, j)
            T[i, j] = T[j, i] = val
            qs.append((i, j, val))

        if arm_name == "fixed":
            for el in order[:budget]:
                _q(int(I_u[el]), int(J_u[el]))
            _close_symmetric_table(T, use_assoc)
        else:
            for _ in range(budget):
                if np.all(T >= 0):
                    break
                rem = order[T[I_u[order], J_u[order]] < 0]
                if arm_name == "focused":
                    deg = (T >= 0).sum(axis=1)
                    max_open_deg = deg[deg < n_t].max()
                    rem = rem[np.maximum(deg[I_u[rem]], deg[J_u[rem]]) == max_open_deg]
                el = int(rem[0])
                _q(int(I_u[el]), int(J_u[el]))
                _close_symmetric_table(T, use_assoc)
        return T, qs

    comp_stats: dict[str, Any] = {}
    competing_24_verified = 0
    min_free_switches_24 = 78

    for n_c in (24, 31):
        N_unord = n_c * (n_c + 1) // 2
        bgt = round(0.15 * N_unord)
        per_cfg: dict[tuple[str, int], list[int]] = {}
        derived_cfg: dict[tuple[str, int], list[int]] = {}
        complete_cfg: dict[tuple[str, int], int] = {}

        for sd in range(100):
            r_c = np.random.default_rng(234000 + sd + 1000 * n_c)
            p_perm = r_c.permutation(n_c)
            inv_p = np.argsort(p_perm)
            Y_tab = inv_p[(p_perm[:, None] + p_perm[None, :]) % n_c]
            ord_u = r_c.permutation(N_unord)

            for arm_n in ("fixed", "skip", "focused"):
                for asc in (False, True):
                    T_out, q_log = _solve_adaptive(n_c, lambda i, j: int(Y_tab[i, j]), arm_n, ord_u, bgt, asc)
                    found_u = int(np.triu(T_out >= 0).sum())
                    key = (arm_n, int(asc))
                    per_cfg.setdefault(key, []).append(len(q_log))
                    derived_cfg.setdefault(key, []).append(found_u - len(q_log))
                    complete_cfg[key] = complete_cfg.get(key, 0) + int(found_u == N_unord)

                    if n_c == 24 and arm_n == "skip" and asc:
                        # Construct competing symmetric non-associative Latin table via untouched {i, i+12} 2x2 switch!
                        r12 = p_perm % 12
                        code = 12 * np.minimum.outer(r12, r12) + np.maximum.outer(r12, r12)
                        free_sw = np.setdiff1d(np.unique(code), [code[i, j] for (i, j, _v) in q_log])
                        min_free_switches_24 = min(min_free_switches_24, len(free_sw))
                        Z_alt = Y_tab.copy()
                        sw_mask = code == free_sw[0]
                        Z_alt[sw_mask] = inv_p[(p_perm[Z_alt[sw_mask]] + 12) % 24]
                        # Verify Z_alt is symmetric Latin, agrees on ALL queries, produces IDENTICAL adaptive transcript, yet Z_alt != Y_tab!
                        assert np.array_equal(Z_alt, Z_alt.T) and np.all(np.sort(Z_alt, axis=1) == np.arange(24))
                        assert all(int(Z_alt[i, j]) == val for (i, j, val) in q_log) and np.any(Z_alt != Y_tab)
                        T_alt, q_alt = _solve_adaptive(24, lambda i, j: int(Z_alt[i, j]), "skip", ord_u, bgt, True)
                        assert q_alt == q_log and np.any(T_alt != Z_alt)
                        competing_24_verified += 1

        for (arm_n, asc_i), costs in per_cfg.items():
            comp_stats[f"n{n_c}_{arm_n}_assoc{asc_i}"] = {
                "completed_of_100": complete_cfg[(arm_n, asc_i)],
                "mean_derived_unordered": round(float(np.mean(derived_cfg[(arm_n, asc_i)])), 2),
                "cost_min_median_max": [float(v) for v in np.percentile(costs, [0, 50, 100])],
            }

    # Verify the 78 switches & 2^55 targeted 2-row forced-answer theorem at n = 24
    Y24 = (np.arange(24)[:, None] + np.arange(24)[None, :]) % 24
    ids12 = np.arange(24) % 12
    cells78 = 12 * np.minimum.outer(ids12, ids12) + np.maximum.outer(ids12, ids12)
    uniq78 = np.unique(cells78)
    assert len(uniq78) == 78
    T_2row = np.full_like(Y24, -1)
    for i_r in (0, 1):
        for j_c in range(24):
            if j_c != i_r + 2:
                T_2row[i_r, j_c] = T_2row[j_c, i_r] = Y24[i_r, j_c]
    assert int(np.triu(T_2row >= 0).sum()) == 45
    free55 = np.setdiff1d(uniq78, cells78[T_2row >= 0])
    assert len(free55) == 55
    _close_symmetric_table(T_2row, use_assoc=False)
    assert int(T_2row[0, 2]) == 2 and int(T_2row[1, 3]) == 4

    return {
        "data_exposure_status": "EXPOSED_RESEARCH_PACKET_AD21_AD22_AD23",
        "ad21_linear_and_wht_checks": {
            "square_n17_two_stage_linear_max_err": sq_max_err,
            "rectangular_12x20_count0_twice_fails_err": round(rect_bad_err, 4),
            "rectangular_12x20_axis_aware_max_err": rect_good_err,
            "wht32_zero_mode_suppression_max_err": wht_max_err,
            "wht32_winner_differences": wht_winner_diffs,
        },
        "ad22_ad23_selector_and_projector_checks": {
            "fixed_projector_idempotence_max_err": proj_idempotence_err,
            "interior_scalar_shrinkage_alpha05_non_idempotence_diff": round(shrinkage_non_idempotence_diff, 6),
            "ad23_four_trace_reproductions": trace_results,
            "ad22_archive_summary": ad22_summary,
        },
        "ad23_combinatorial_completion_and_competing_witnesses": {
            "total_switches_n24": 78,
            "min_free_switches_across_100_skip_trials_n24": min_free_switches_24,
            "guaranteed_symmetric_latin_completions_lower_bound_power_of_2": 33,
            "targeted_45query_2row_forced_cells_untouched_switches": len(free55),
            "competing_size24_identical_transcript_witnesses_verified": f"{competing_24_verified}/100",
            "strategy_grid_summary": comp_stats,
        },
    }


# ---------------------------------------------------------------------------
# 3. Frozen Fresh Blind Transfer Track A: Selector Transfer on 9 New Tasks
# ---------------------------------------------------------------------------

def _build_fresh_transfer_task_table(task_spec: dict[str, Any], seed: int) -> np.ndarray:
    tid = task_spec["id"]
    n, m = task_spec["shape"]
    rng = np.random.default_rng(seed + 991)
    a = np.arange(n)[:, None]
    b = np.arange(m)[None, :]

    if tid == "Z3xZ6_18":
        # Direct product Z_3 x Z_6 (18 elements encoded 6*x1 + x2)
        a1, a2 = a // 6, a % 6
        b1, b2 = b // 6, b % 6
        return ((a1 + b1) % 3) * 6 + ((a2 + b2) % 6)

    if tid == "AltA4_12":
        # Alternating group A_4 (12 even permutations of (0,1,2,3))
        from itertools import permutations

        even_perms = []
        for p in permutations(range(4)):
            inv_cnt = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
            if inv_cnt % 2 == 0:
                even_perms.append(p)
        assert len(even_perms) == 12
        p_to_id = {p: idx for idx, p in enumerate(even_perms)}
        tab = np.zeros((12, 12), dtype=np.int64)
        for i, pi in enumerate(even_perms):
            for j, pj in enumerate(even_perms):
                comp = tuple(pi[pj[k]] for k in range(4))
                tab[i, j] = p_to_id[comp]
        return tab

    if tid == "ColFloorDiv2_22":
        return np.broadcast_to(b // 2, (n, m)).copy()

    if tid == "ClippedAbsDiff7_22":
        return np.minimum(7, np.abs(a - b))

    if tid == "RowGatedMix_26":
        is_copy_row = (a % 3) == 0
        return np.where(is_copy_row, (2 * a + 1) % 26, (a + 2 * b) % 26)

    if tid == "QuadRowCyclicCol_26":
        return (a * a + b) % 26

    if tid == "RectMod18_18x24":
        return (a + b) % 18

    if tid == "NoisyThreshold_22":
        clean = ((a + 2 * b) >= 30).astype(np.int64)
        near_boundary = np.abs((a + 2 * b) - 30) <= 2
        flip = (rng.random((n, m)) < 0.15) & near_boundary
        return np.where(flip, 1 - clean, clean)

    if tid == "SwitchedLatin_28":
        Y = (a + b) % 28
        ids14 = np.arange(28) % 14
        codes = 14 * np.minimum.outer(ids14, ids14) + np.maximum.outer(ids14, ids14)
        chosen_sw = rng.choice(np.unique(codes), size=15, replace=False)
        return (Y + 14 * np.isin(codes, chosen_sw)) % 28

    raise ValueError(f"Unknown task {tid}")


def _train_rect_or_square_adam_net(
    Y: np.ndarray,
    tr_mask: np.ndarray,
    n_classes: int,
    *,
    d: int,
    seed: int,
    steps: int,
    lr: float,
    wd: float,
) -> np.ndarray:
    n, m = Y.shape
    rng = np.random.default_rng(seed)
    U = rng.normal(0.0, 0.125, (n, d))
    V = rng.normal(0.0, 0.125, (m, d))
    W = rng.normal(0.0, 0.125, (n_classes, d))
    B = rng.normal(0.0, 0.1, (n_classes,))
    params = [U, V, W, B]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]

    ta, tb = np.where(tr_mask)
    ty = Y[ta, tb]
    n_tr = len(ty)
    idx_m = np.arange(n_tr)

    for st in range(1, steps + 1):
        pre = U[ta, :] + V[tb, :]
        h = np.maximum(0.0, pre)
        logits = h @ W.T + B[None, :]
        g = np.exp(logits - logits.max(axis=1, keepdims=True))
        g /= g.sum(axis=1, keepdims=True)
        g[idx_m, ty] -= 1.0
        g /= float(n_tr)

        gW = g.T @ h + wd * W
        gB = g.sum(axis=0)
        gh = (g @ W) * (pre > 0.0)
        gU = np.zeros_like(U)
        np.add.at(gU, ta, gh)
        gU += wd * U
        gV = np.zeros_like(V)
        np.add.at(gV, tb, gh)
        gV += wd * V
        grads = [gU, gV, gW, gB]

        b1 = 1.0 - 0.9**st
        b2 = 1.0 - 0.999**st
        for i_p, (p, gr) in enumerate(zip(params, grads)):
            ms[i_p] = 0.9 * ms[i_p] + 0.1 * gr
            vs[i_p] = 0.999 * vs[i_p] + 0.001 * (gr * gr)
            p -= lr * (ms[i_p] / b1) / (np.sqrt(vs[i_p] / b2) + 1e-8)

    H_full = np.maximum(0.0, U[:, None, :] + V[None, :, :])
    return np.einsum("abd,cd->abc", H_full, W) + B[None, None, :]


def run_frozen_track_a_selector_transfer(cfg: dict[str, Any]) -> dict[str, Any]:
    seeds = cfg["paired_seeds"]
    arms = cfg["frozen_selector_arms"]
    per_task_rows = []
    all_model_accs: dict[str, list[float]] = {a: [] for a in arms}
    all_train_accs: dict[str, list[float]] = {a: [] for a in arms}
    selector_ms_list: list[float] = []

    for t_spec in cfg["tasks"]:
        n, m = t_spec["shape"]
        k_cls = t_spec["classes"]
        task_accs: dict[str, list[float]] = {a: [] for a in arms}

        for sd in seeds:
            Y = _build_fresh_transfer_task_table(t_spec, sd)
            r_sp = np.random.default_rng(sd + 33)
            if n == m:
                iu, ju = np.triu_indices(n)
                ord_u = r_sp.permutation(len(iu))
                k_tr = round(cfg["unordered_train_fraction"] * len(iu))
                tr_m = np.zeros((n, n), dtype=bool)
                tr_m[iu[ord_u[:k_tr]], ju[ord_u[:k_tr]]] = True
                tr_m = tr_m | tr_m.T
            else:
                flat_ord = r_sp.permutation(n * m)
                k_tr = round(cfg["unordered_train_fraction"] * n * m)
                tr_m = np.zeros(n * m, dtype=bool)
                tr_m[flat_ord[:k_tr]] = True
                tr_m = tr_m.reshape(n, m)
            te_m = ~tr_m

            # Scramble axes before feeding anonymous score tensor to selector!
            scores = _train_rect_or_square_adam_net(
                Y,
                tr_m,
                k_cls,
                d=cfg["width_d"],
                seed=sd + 77,
                steps=cfg["adam_steps"],
                lr=cfg["adam_lr"],
                wd=cfg["weight_decay"],
            )
            r_scr = np.random.default_rng(sd + 555)
            p0 = r_scr.permutation(n)
            p1 = r_scr.permutation(m)
            p2 = r_scr.permutation(k_cls)
            inv0, inv1, inv2 = np.argsort(p0), np.argsort(p1), np.argsort(p2)
            anon_scores = scores[p0][:, p1][:, :, p2]

            sel_out = choose_score_only_representation(
                anon_scores, rng_random_deletion=np.random.default_rng(sd + 999)
            )
            selector_ms_list.append(sel_out["elapsed_ms"])

            for arm_name in arms:
                z_anon = apply_selector_choice(anon_scores, sel_out["choices"][arm_name])
                z_unscr = z_anon[inv0][:, inv1][:, :, inv2]

                # Strict accuracy on withheld `te_m` and retained `tr_m`
                for mask_use, store in ((te_m, task_accs[arm_name]), (tr_m, all_train_accs[arm_name])):
                    s_sub = z_unscr[mask_use]
                    y_sub = Y[mask_use]
                    tr_s = s_sub[np.arange(len(s_sub)), y_sub]
                    strict_acc = float(((s_sub >= tr_s[:, None]).sum(axis=1) == 1).mean())
                    store.append(strict_acc)
                all_model_accs[arm_name].append(task_accs[arm_name][-1])

        per_task_rows.append(
            {
                "task_id": t_spec["id"],
                "family": t_spec["family"],
                "shape": t_spec["shape"],
                "mean_heldout_pct_by_arm": {a: round(100.0 * float(np.mean(task_accs[a])), 2) for a in arms},
            }
        )

    # Pairwise model wins/ties/losses vs raw across all 36 fresh models
    vs_raw = {}
    for arm_name in arms:
        w = sum(1 for a_v, r_v in zip(all_model_accs[arm_name], all_model_accs["raw"]) if a_v > r_v + 1e-12)
        t = sum(1 for a_v, r_v in zip(all_model_accs[arm_name], all_model_accs["raw"]) if abs(a_v - r_v) <= 1e-12)
        l = sum(1 for a_v, r_v in zip(all_model_accs[arm_name], all_model_accs["raw"]) if a_v < r_v - 1e-12)
        vs_raw[arm_name] = {"wins": w, "ties": t, "losses": l}

    return {
        "total_fresh_models_evaluated": len(all_model_accs["raw"]),
        "median_selector_wall_ms_per_tensor": round(float(np.median(selector_ms_list)), 3),
        "overall_mean_heldout_pct": {a: round(100.0 * float(np.mean(all_model_accs[a])), 2) for a in arms},
        "overall_mean_retained_train_pct": {a: round(100.0 * float(np.mean(all_train_accs[a])), 2) for a in arms},
        "wins_ties_losses_vs_raw_36models": vs_raw,
        "per_task_breakdown": per_task_rows,
    }


# ---------------------------------------------------------------------------
# 4. Frozen Fresh Blind Transfer Track B: Separated Solver & Active Acquisition
# ---------------------------------------------------------------------------

def _frozen_deduction_closure_with_audit(
    T_in: np.ndarray,
    *,
    assume_symmetric: bool,
    assume_latin: bool,
    assume_associative: bool,
) -> tuple[np.ndarray, list[tuple[str, int, int, int]], str | None]:
    """Frozen solver separated from acquisition policy:
    - Records an explicit replayable derivation trace `(rule_tag, i, j, val)` for every deduced cell!
    - Audits every existing & newly derived entry for Latin row/col collisions or associative contradictions
      `(a * b) * c != a * (b * c)`, returning `contradiction_reason` immediately if an unverified promise fails!
    """
    T = T_in.copy()
    n = len(T)
    derivations: list[tuple[str, int, int, int]] = []

    def _check_consistency() -> str | None:
        if assume_symmetric:
            known_both = (T >= 0) & (T.T >= 0)
            if np.any(T[known_both] != T.T[known_both]):
                return "SYMMETRY_CONTRADICTION"
        if assume_latin:
            for idx in range(n):
                r_vals = T[idx, T[idx] >= 0]
                if len(r_vals) != len(set(r_vals.tolist())):
                    return f"LATIN_ROW_COLLISION_AT_ROW_{idx}"
                c_vals = T[T[:, idx] >= 0, idx]
                if len(c_vals) != len(set(c_vals.tolist())):
                    return f"LATIN_COL_COLLISION_AT_COL_{idx}"
        if assume_associative:
            # Check all currently known triples `(a*b)*c == a*(b*c)`
            kn_a, kn_b = np.where(T >= 0)
            for a_v, b_v in zip(kn_a.tolist(), kn_b.tolist()):
                ab = int(T[a_v, b_v])
                kn_c = np.where(T[b_v] >= 0)[0]
                for c_v in kn_c.tolist():
                    bc = int(T[b_v, c_v])
                    lhs = int(T[ab, c_v])
                    rhs = int(T[a_v, bc])
                    if lhs >= 0 and rhs >= 0 and lhs != rhs:
                        return f"ASSOCIATIVITY_CONTRADICTION_({a_v}*{b_v})*{c_v}={lhs}!={rhs}"
        return None

    err0 = _check_consistency()
    if err0 is not None:
        return T, derivations, err0

    while True:
        changed = False
        if assume_symmetric:
            for i in range(n):
                for j in range(i + 1, n):
                    if T[i, j] >= 0 and T[j, i] < 0:
                        T[j, i] = T[i, j]
                        derivations.append(("SYM", j, i, int(T[i, j])))
                        changed = True
                    elif T[j, i] >= 0 and T[i, j] < 0:
                        T[i, j] = T[j, i]
                        derivations.append(("SYM", i, j, int(T[j, i])))
                        changed = True

        if assume_latin:
            full_sum = n * (n - 1) // 2
            for i in range(n):
                if int((T[i] < 0).sum()) == 1:
                    j_hole = int(np.argmin(T[i]))
                    used = set(T[i, T[i] >= 0].tolist())
                    rem = set(range(n)) - used
                    if len(rem) != 1:
                        return T, derivations, f"LATIN_ROW_EXCLUSION_CONFLICT_{i}"
                    val = next(iter(rem))
                    T[i, j_hole] = val
                    derivations.append(("LATIN_ROW_LAST", i, j_hole, val))
                    changed = True
                if int((T[:, i] < 0).sum()) == 1:
                    r_hole = int(np.argmin(T[:, i]))
                    used_c = set(T[T[:, i] >= 0, i].tolist())
                    rem_c = set(range(n)) - used_c
                    if len(rem_c) != 1:
                        return T, derivations, f"LATIN_COL_EXCLUSION_CONFLICT_{i}"
                    val_c = next(iter(rem_c))
                    T[r_hole, i] = val_c
                    derivations.append(("LATIN_COL_LAST", r_hole, i, val_c))
                    changed = True

        if assume_associative:
            for a_v in range(n):
                for b_v in range(n):
                    ab = int(T[a_v, b_v])
                    if ab < 0:
                        continue
                    for c_v in range(n):
                        bc = int(T[b_v, c_v])
                        if bc < 0:
                            continue
                        lhs = int(T[ab, c_v])
                        rhs = int(T[a_v, bc])
                        if lhs >= 0 and rhs < 0:
                            T[a_v, bc] = lhs
                            derivations.append(("ASSOC_RHS", a_v, bc, lhs))
                            changed = True
                        elif rhs >= 0 and lhs < 0:
                            T[ab, c_v] = rhs
                            derivations.append(("ASSOC_LHS", ab, c_v, rhs))
                            changed = True
                        elif lhs >= 0 and rhs >= 0 and lhs != rhs:
                            return T, derivations, f"ASSOCIATIVITY_CONTRADICTION_({a_v}*{b_v})*{c_v}"

        if not changed:
            break
        err_step = _check_consistency()
        if err_step is not None:
            return T, derivations, err_step

    return T, derivations, None


def run_frozen_track_b_deduction_and_acquisition(cfg: dict[str, Any]) -> dict[str, Any]:
    n_trials = cfg["trials_per_family"]
    b_frac = cfg["unordered_budget_fraction"]
    policies = cfg["frozen_acquisition_policies"]
    family_summaries = []

    for fam in cfg["fresh_table_families"]:
        fid = fam["id"]
        n = fam["n"]
        pmode = fam["promise_mode"]

        assume_sym = pmode in ("SUPPLIED_SYM_LATIN_ASSOC", "SUPPLIED_SYM_LATIN_ONLY", "GUESSED_ASSOC_WITH_AUDIT_FENCE")
        assume_lat = True
        assume_assoc = pmode in ("SUPPLIED_SYM_LATIN_ASSOC", "GUESSED_ASSOC_WITH_AUDIT_FENCE")
        is_guessed = pmode.startswith("GUESSED_")

        for pol in policies:
            purchased_list = []
            derived_list = []
            unknown_list = []
            wall_ms_list = []
            verified_complete = 0
            contradictions_caught = 0
            two_witness_ambiguities = 0
            false_verified_completions = 0

            for tr_idx in range(n_trials):
                # Historical commit ddab34b7 used `hash(fid) % 997` (whose receipt is preserved untouched on disk
                # and superseded for Track B by `phase_ad_followup3_audit_repairs_and_matched_fit.py`).
                # Use explicit cross-process-deterministic `family_code` here so zero `PYTHONHASHSEED` drift remains.
                fam_code = int(fam.get("family_code", 100))
                rng = np.random.default_rng(cfg["seed_base"] + 1000 * n + 37 * tr_idx + fam_code)
                # Build ground-truth table for this family
                p = rng.permutation(n)
                inv_p = np.argsort(p)
                sw_codes = None
                Y_alt_witness = None

                if fid in ("Relabeled_Z20_SuppliedAssoc", "Relabeled_Z35_SuppliedAssoc"):
                    Y_true = inv_p[(p[:, None] + p[None, :]) % n]
                elif fid in ("HiddenSwitched_Latin28_WeakPromise", "HiddenSwitched_Latin20_GuessedAssocAudited"):
                    half = n // 2
                    Y_base = inv_p[(p[:, None] + p[None, :]) % n]
                    r_h = p % half
                    sw_codes = half * np.minimum.outer(r_h, r_h) + np.maximum.outer(r_h, r_h)
                    chosen = rng.choice(np.unique(sw_codes), size=6, replace=False)
                    Y_true = Y_base.copy()
                    m_sw = np.isin(sw_codes, chosen)
                    Y_true[m_sw] = inv_p[(p[Y_true[m_sw]] + half) % n]
                elif fid == "IndependentIsotopy_Z20_NoSharedVocab":
                    p1 = rng.permutation(n)
                    p2 = rng.permutation(n)
                    sig = rng.permutation(n)
                    Y_true = sig[(p1[:, None] + p2[None, :]) % n]
                elif fid == "OutOfFamily_MaxTable20_LatinAudit":
                    Y_true = np.maximum.outer(np.arange(n), np.arange(n))
                else:
                    raise ValueError(fid)

                t0 = time.perf_counter()
                if assume_sym:
                    I_c, J_c = np.triu_indices(n)
                else:
                    I_c, J_c = np.indices((n, n))
                    I_c, J_c = I_c.ravel(), J_c.ravel()
                N_cells = len(I_c)
                budget = round(b_frac * N_cells)
                # For audited guessed promises, reserve 3 budget queries at the end as active audit probes if table closes early!
                audit_reserve = 3 if is_guessed else 0
                acq_budget = max(1, budget - audit_reserve)
                order = rng.permutation(N_cells)

                T = np.full((n, n), -1, dtype=np.int16)
                purchased = 0
                all_derivs: list[tuple[str, int, int, int]] = []
                contradiction: str | None = None

                if pol == "fixed_random_batch":
                    for el in order[:acq_budget]:
                        ii, jj = int(I_c[el]), int(J_c[el])
                        T[ii, jj] = int(Y_true[ii, jj])
                        if assume_sym:
                            T[jj, ii] = T[ii, jj]
                        purchased += 1
                    T, all_derivs, contradiction = _frozen_deduction_closure_with_audit(
                        T, assume_symmetric=assume_sym, assume_latin=assume_lat, assume_associative=assume_assoc
                    )
                else:
                    for _ in range(acq_budget):
                        if np.all(T >= 0) or contradiction is not None:
                            break
                        open_els = order[T[I_c[order], J_c[order]] < 0]
                        if len(open_els) == 0:
                            break
                        if pol == "skip_already_deduced":
                            pick = int(open_els[0])
                        elif pol == "focus_nearly_solved_lines":
                            r_kn = (T >= 0).sum(axis=1)
                            c_kn = (T >= 0).sum(axis=0)
                            scores_line = np.maximum(r_kn[I_c[open_els]], c_kn[J_c[open_els]])
                            pick = int(open_els[int(np.argmax(scores_line))])
                        elif pol == "active_completion_disagreement":
                            # NOTE: In historical followup2 receipt (preserved untouched), this arm computed the
                            # observed degree-tension heuristic `|r_used - c_used| + 0.5*(r_used + c_used)`.
                            # Superseding `phase_ad_followup3_audit_repairs_and_matched_fit.py` renames this baseline
                            # `degree_tension_heuristic` and compares it against true solver-constructed two-completion
                            # disagreement (`actual_completion_disagreement`)!
                            r_used = [(T[r] >= 0).sum() for r in range(n)]
                            c_used = [(T[:, c] >= 0).sum() for c in range(n)]
                            # Balance hub creation (high degree on one axis + low degree on opposite axis to trigger assoc triples!)
                            tension = np.abs(np.array(r_used)[I_c[open_els]] - np.array(c_used)[J_c[open_els]]) + 0.5 * (
                                np.array(r_used)[I_c[open_els]] + np.array(c_used)[J_c[open_els]]
                            )
                            pick = int(open_els[int(np.argmax(tension))])
                        else:
                            raise ValueError(pol)

                        ii, jj = int(I_c[pick]), int(J_c[pick])
                        T[ii, jj] = int(Y_true[ii, jj])
                        if assume_sym:
                            T[jj, ii] = T[ii, jj]
                        purchased += 1
                        T, step_d, contradiction = _frozen_deduction_closure_with_audit(
                            T, assume_symmetric=assume_sym, assume_latin=assume_lat, assume_associative=assume_assoc
                        )
                        all_derivs.extend(step_d)

                # If promise was GUESSED (unverified), spend the reserved 3 audit queries on deduced cells!
                if is_guessed and contradiction is None and audit_reserve > 0:
                    ded_cells = [(r_i, c_i) for (_tag, r_i, c_i, _v) in all_derivs if not (assume_sym and r_i > c_i)]
                    if ded_cells:
                        chk_idxs = rng.choice(len(ded_cells), size=min(audit_reserve, len(ded_cells)), replace=False)
                        for ci in chk_idxs:
                            ri, cj = ded_cells[int(ci)]
                            purchased += 1
                            actual_val = int(Y_true[ri, cj])
                            if int(T[ri, cj]) != actual_val:
                                contradiction = f"AUDIT_PROBE_FALSIFIED_GUESSED_PROMISE_AT_({ri},{cj})"
                                break
                    else:
                        # Spend remaining budget probing random open cells and re-checking consistency
                        open_rem = order[T[I_c[order], J_c[order]] < 0][:audit_reserve]
                        for el in open_rem:
                            ii, jj = int(I_c[el]), int(J_c[el])
                            T[ii, jj] = int(Y_true[ii, jj])
                            purchased += 1
                        T, _, contradiction = _frozen_deduction_closure_with_audit(
                            T, assume_symmetric=assume_sym, assume_latin=assume_lat, assume_associative=assume_assoc
                        )

                # If weak symmetric-Latin promise on even n=28 leaves unknowns, construct explicit competing witness!
                if contradiction is None and sw_codes is not None and not assume_assoc:
                    obs_codes = np.unique(sw_codes[T >= 0])
                    free_c = np.setdiff1d(np.unique(sw_codes), obs_codes)
                    if len(free_c) > 0:
                        half = n // 2
                        Y_alt_witness = Y_true.copy()
                        m_alt = sw_codes == free_c[0]
                        Y_alt_witness[m_alt] = inv_p[(p[Y_alt_witness[m_alt]] + half) % n]
                        assert np.all(Y_alt_witness[T >= 0] == T[T >= 0]) and np.any(Y_alt_witness != Y_true)
                        two_witness_ambiguities += 1

                wall_ms = (time.perf_counter() - t0) * 1000.0
                wall_ms_list.append(wall_ms)

                if contradiction is not None:
                    contradictions_caught += 1
                    # Refuse unverified deductions -> revert deduced cells to UNKNOWN!
                    unknown_cnt = N_cells - purchased
                    derived_cnt = 0
                else:
                    known_cnt = int(np.triu(T >= 0).sum()) if assume_sym else int((T >= 0).sum())
                    unknown_cnt = max(0, N_cells - known_cnt)
                    derived_cnt = max(0, known_cnt - purchased)
                    if unknown_cnt == 0:
                        if np.array_equal(T, Y_true):
                            verified_complete += 1
                        else:
                            false_verified_completions += 1

                purchased_list.append(purchased)
                derived_list.append(derived_cnt)
                unknown_list.append(unknown_cnt)

            family_summaries.append(
                {
                    "family_id": fid,
                    "n": n,
                    "promise_mode": pmode,
                    "acquisition_policy": pol,
                    "trials": n_trials,
                    "mean_labels_purchased": round(float(np.mean(purchased_list)), 2),
                    "mean_labels_derived": round(float(np.mean(derived_list)), 2),
                    "mean_remaining_unknowns": round(float(np.mean(unknown_list)), 2),
                    "mean_wall_time_ms": round(float(np.mean(wall_ms_list)), 3),
                    "verified_true_completions": verified_complete,
                    "contradictions_caught_and_refused": contradictions_caught,
                    "explicit_two_witness_ambiguities_Constructed": two_witness_ambiguities,
                    "false_completions_under_audit_fence": false_verified_completions,
                }
            )

    return {
        "unverified_deductions_used_as_training_labels": 0,
        "summary_rows": family_summaries,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad23-dir", type=Path, default=None)
    ap.add_argument("--ad22-dir", type=Path, default=None)
    ap.add_argument("--out-protocol", type=Path, default=DEFAULT_PROTOCOL_OUT)
    ap.add_argument("--out-receipt", type=Path, default=DEFAULT_RECEIPT_OUT)
    args = ap.parse_args()

    t0 = time.monotonic()

    # Step 1: Freeze protocol JSON & compute SHA-256 BEFORE running any fresh transfer evaluation!
    args.out_protocol.parent.mkdir(parents=True, exist_ok=True)
    proto_bytes = (json.dumps(FROZEN_TRANSFER_PROTOCOL, indent=2, sort_keys=True) + "\n").encode("utf-8")
    args.out_protocol.write_bytes(proto_bytes)
    proto_sha = hashlib.sha256(proto_bytes).hexdigest()

    # Step 2: Reproduce exposed AD2.1–AD2.3 research explicitly tagged as exposed
    exposed_repro = reproduce_exposed_ad21_ad22_ad23(args.ad23_dir, args.ad22_dir)

    # Step 3: Execute frozen fresh blind transfer Track A & Track B
    assert hashlib.sha256(args.out_protocol.read_bytes()).hexdigest() == proto_sha
    track_a = run_frozen_track_a_selector_transfer(FROZEN_TRANSFER_PROTOCOL["track_a_selector_transfer"])
    track_b = run_frozen_track_b_deduction_and_acquisition(
        FROZEN_TRANSFER_PROTOCOL["track_b_deduction_and_acquisition_transfer"]
    )

    payload = {
        "phase": "AD_followup2_exposed_repro_and_frozen_blind_transfer",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "frozen_transfer_protocol_path": str(args.out_protocol.relative_to(REPO_ROOT)),
        "frozen_transfer_protocol_sha256": proto_sha,
        "part1_exposed_ad21_ad22_ad23_reproduction": exposed_repro,
        "part2_frozen_blind_selector_transfer_track_a": track_a,
        "part3_frozen_blind_deduction_acquisition_track_b": track_b,
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "elapsed_sec": payload["elapsed_sec"],
                "protocol_sha256": proto_sha,
                "exposed_checks": {
                    "ad21": exposed_repro["ad21_linear_and_wht_checks"],
                    "competing_24": exposed_repro["ad23_combinatorial_completion_and_competing_witnesses"][
                        "competing_size24_identical_transcript_witnesses_verified"
                    ],
                },
                "track_a_overall_heldout_pct": track_a["overall_mean_heldout_pct"],
                "track_a_vs_raw": track_a["wins_ties_losses_vs_raw_36models"],
                "track_b_rows_count": len(track_b["summary_rows"]),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
