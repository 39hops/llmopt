"""Phase AD1: Independent Row/Column Demeaning, Raw Rank, Support, and Exact Integer Logit Analysis.

Implemented independently from first principles BEFORE inspecting `diagnosis/totals.csv`,
`diagnosis/analyze.py`, `diagnosis/exact.py`, or `Mod31_Diagnosis.md`.

Study IDs supported:
- `AC6-PILOT`
- `AC61-DELETION`
- `AC62-OPT`
- `AD-CENTER`

All data inside the supplied catch-up packet is explicitly labeled `EXPOSED_PACKET_DATA`
(zero retrospective blinding claims).

Mathematical core:
For an `n x n x n` class-score tensor `S[a, b, c]` (`a` = row/first input, `b` = col/second input,
`c` = output class), two-way row-and-column interaction centering per class `c` is:
    Center(S)[a, b, c] = S[a, b, c] - R[a, c] - C[b, c] + G[c]
where:
    R[a, c] = (1 / n) * sum_{b'=0}^{n-1} S[a, b', c]
    C[b, c] = (1 / n) * sum_{a'=0}^{n-1} S[a', b, c]
    G[c]    = (1 / n^2) * sum_{a'=0}^{n-1} sum_{b'=0}^{n-1} S[a', b', c]

Division-free exact integer lift:
Every finite IEEE-754 binary64 float `x` is an exact dyadic rational `M * 2^e`. Putting all entries
of `S` over their common minimum exponent `e_min` yields exact Python integers `S_int[a, b, c]`,
so `n^2 * Center(S)[a, b, c]` is evaluated with zero rounding error via:
    n^2 * S_int[a, b, c] - n * sum_{b'} S_int[a, b', c] - n * sum_{a'} S_int[a', b, c] + sum_{a', b'} S_int[a', b', c].
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PRE_INSPECTION_RECEIPT = (
    REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad1_pre_inspection_code_hash0.json"
)
DEFAULT_OUT_RECEIPT = (
    REPO_ROOT / "logs" / "research_2026_12_22ad" / "phase_ad1_independent_replay0.json"
)


def code_sha256(path: Path | None = None) -> str:
    target = path if path is not None else Path(__file__).resolve()
    return hashlib.sha256(target.read_bytes()).hexdigest()


def compute_centered_variants_f64(scores_orig: np.ndarray) -> dict[str, np.ndarray]:
    """Operate on an explicit float64 defensive copy of `scores_orig` (`shape = (n, n, n)`)."""
    S = np.array(scores_orig, dtype=np.float64, copy=True)
    if S.ndim != 3 or S.shape[0] != S.shape[1] or S.shape[0] != S.shape[2]:
        raise ValueError(f"Expected cubic (n, n, n) score array, got {S.shape}")

    R = S.mean(axis=1, keepdims=True)          # (n, 1, n): row-by-class mean
    C = S.mean(axis=0, keepdims=True)          # (1, n, n): col-by-class mean
    G = S.mean(axis=(0, 1), keepdims=True)     # (1, 1, n): grand class mean

    full_rc = S - R - C + G
    full_3way = full_rc - full_rc.mean(axis=2, keepdims=True)

    return {
        "raw": S,
        "class_only": S - G,
        "row_only": S - R,
        "col_only": S - C,
        "full_center": full_rc,
        "full_three_way": full_3way,
    }


def lift_f64_tensor_to_exact_dyadic_ints(scores_orig: np.ndarray) -> tuple[list[list[list[int]]], int]:
    """Convert every IEEE-754 binary64 float in `scores_orig` to an exact integer scaled by `2^(-e_min)`."""
    S = np.array(scores_orig, dtype=np.float64, copy=True)
    n = S.shape[0]
    mant_exp: list[tuple[int, int]] = []
    min_exp: int | None = None
    for val in S.flat:
        vf = float(val)
        if not math.isfinite(vf):
            raise ValueError(f"Non-finite score encountered in exact lift: {vf}")
        if vf == 0.0:
            mant_exp.append((0, 0))
        else:
            m_float, exp = math.frexp(vf)
            m_int = int(math.ldexp(m_float, 53))
            e_int = exp - 53
            # Strip trailing powers of two so common exponent is minimal
            tz = (m_int & -m_int).bit_length() - 1
            if tz > 0:
                m_int >>= tz
                e_int += tz
            mant_exp.append((m_int, e_int))
            if min_exp is None or e_int < min_exp:
                min_exp = e_int

    e0 = 0 if min_exp is None else min_exp
    out = [[[0] * n for _ in range(n)] for _ in range(n)]
    idx = 0
    for a in range(n):
        for b in range(n):
            row_ab = out[a][b]
            for c in range(n):
                m_int, e_int = mant_exp[idx]
                idx += 1
                row_ab[c] = 0 if m_int == 0 else (m_int << (e_int - e0))
    return out, e0


def exact_integer_centered_counts(
    scores_orig: np.ndarray,
    targets: np.ndarray,
    mask: np.ndarray,
) -> dict[str, Any]:
    """Evaluate raw, row-only, col-only, class-only, and full row+col centering in 100% exact Python `int`
    arithmetic (`n^2`-scaled so zero division occurs) and count strict winners (`score[y] > max_{c!=y} score[c]`)
    as well as ties (`score[y] == max_{c!=y} score[c]`).
    """
    S_int, e0 = lift_f64_tensor_to_exact_dyadic_ints(scores_orig)
    n = scores_orig.shape[0]
    n2 = n * n

    row_sum = [[0] * n for _ in range(n)]
    col_sum = [[0] * n for _ in range(n)]
    grand_sum = [0] * n

    for a in range(n):
        for b in range(n):
            sab = S_int[a][b]
            ra = row_sum[a]
            cb = col_sum[b]
            for c in range(n):
                v = sab[c]
                ra[c] += v
                cb[c] += v
                grand_sum[c] += v

    splits = {
        "all": lambda m: True,
        "train": lambda m: m == 0,
        "dev": lambda m: m == 1,
        "test": lambda m: m == 2,
        "unused": lambda m: m == 3,
    }
    modes = ("raw", "class_only", "row_only", "col_only", "full_center")
    counts: dict[str, dict[str, dict[str, int]]] = {
        mode: {sp: {"total": 0, "strict_correct": 0, "argmax_first_correct": 0, "ties_at_top": 0} for sp in splits}
        for mode in modes
    }

    for a in range(n):
        ra = row_sum[a]
        for b in range(n):
            cb = col_sum[b]
            sab = S_int[a][b]
            m_val = int(mask[a, b])
            y = int(targets[a, b])

            mode_vecs = {
                "raw": sab,
                "class_only": [n2 * sab[c] - grand_sum[c] for c in range(n)],
                "row_only": [n * sab[c] - ra[c] for c in range(n)],
                "col_only": [n * sab[c] - cb[c] for c in range(n)],
                "full_center": [n2 * sab[c] - n * ra[c] - n * cb[c] + grand_sum[c] for c in range(n)],
            }

            for mode, vec in mode_vecs.items():
                vy = vec[y]
                max_other = max(vec[c] for c in range(n) if c != y)
                strict_ok = int(vy > max_other)
                tie_top = int(vy == max_other)
                best_val = vy if vy >= max_other else max_other
                first_idx = next(c for c in range(n) if vec[c] == best_val)
                argmax_ok = int(first_idx == y)
                for sp_name, pred in splits.items():
                    if pred(m_val):
                        d_sp = counts[mode][sp_name]
                        d_sp["total"] += 1
                        d_sp["strict_correct"] += strict_ok
                        d_sp["argmax_first_correct"] += argmax_ok
                        d_sp["ties_at_top"] += tie_top

    return {
        "common_dyadic_exponent": e0,
        "counts": counts,
    }


def measure_single_seed_logits(
    scores_orig: np.ndarray,
    mask: np.ndarray,
    targets: np.ndarray | None = None,
) -> dict[str, Any]:
    """Independent float64 + exact-integer analysis of one `(n, n, n)` score tensor."""
    n = scores_orig.shape[0]
    if targets is None:
        a_idx = np.arange(n, dtype=np.int64)[:, None]
        b_idx = np.arange(n, dtype=np.int64)[None, :]
        targets = (a_idx + b_idx) % n
    else:
        targets = np.asarray(targets, dtype=np.int64)
    mask = np.asarray(mask, dtype=np.int64)

    variants = compute_centered_variants_f64(scores_orig)

    # Support diagnostics on training mask (mask == 0)
    train_bool = mask == 0
    row_train_support = train_bool.sum(axis=1)  # (n,)
    col_train_support = train_bool.sum(axis=0)  # (n,)
    class_train_support = np.bincount(targets[train_bool].ravel(), minlength=n)

    # Row-class and col-class training presence tables
    row_has_class = np.zeros((n, n), dtype=bool)
    col_has_class = np.zeros((n, n), dtype=bool)
    tr_a, tr_b = np.where(train_bool)
    for a_i, b_i in zip(tr_a.tolist(), tr_b.tolist()):
        c_i = int(targets[a_i, b_i])
        row_has_class[a_i, c_i] = True
        col_has_class[b_i, c_i] = True

    # Raw rank of true target y at every cell (1 = highest score)
    S_raw = variants["raw"]
    S_full = variants["full_center"]
    y_scores_raw = np.take_along_axis(S_raw, targets[:, :, None], axis=2)[:, :, 0]
    strict_raw_rank = 1 + np.sum(S_raw > y_scores_raw[:, :, None], axis=2)
    weak_raw_rank = 1 + np.sum(S_raw >= y_scores_raw[:, :, None], axis=2) - 1  # exclude y itself -> 1 + #{c!=y: S[c]>=S[y]}
    # Exact check excluding y explicitly:
    c_grid = np.arange(n)[None, None, :]
    not_y = c_grid != targets[:, :, None]
    strict_raw_rank = 1 + np.sum((S_raw > y_scores_raw[:, :, None]) & not_y, axis=2)
    weak_raw_rank = 1 + np.sum((S_raw >= y_scores_raw[:, :, None]) & not_y, axis=2)

    y_scores_full = np.take_along_axis(S_full, targets[:, :, None], axis=2)[:, :, 0]
    strict_full_rank = 1 + np.sum((S_full > y_scores_full[:, :, None]) & not_y, axis=2)
    weak_full_rank = 1 + np.sum((S_full >= y_scores_full[:, :, None]) & not_y, axis=2)

    # Effective numerical matrix rank (SVD singular values > 1e-7 * sigma_max) across classes c
    raw_slice_ranks = []
    centered_slice_ranks = []
    raw_interaction_energy_frac = []
    for c in range(n):
        sv_raw = np.linalg.svd(S_raw[:, :, c], compute_uv=False)
        sv_cnt = np.linalg.svd(S_full[:, :, c], compute_uv=False)
        tol_raw = max(float(sv_raw[0]) * 1e-7, 1e-12)
        tol_cnt = max(float(sv_cnt[0]) * 1e-7, 1e-12) if sv_cnt[0] > 0 else 1e-12
        raw_slice_ranks.append(int(np.sum(sv_raw > tol_raw)))
        centered_slice_ranks.append(int(np.sum(sv_cnt > tol_cnt)))
        denom = float(np.sum(S_raw[:, :, c] ** 2))
        numer = float(np.sum(S_full[:, :, c] ** 2))
        raw_interaction_energy_frac.append(numer / denom if denom > 0 else 0.0)

    flat_raw_sv = np.linalg.svd(S_raw.reshape(n * n, n), compute_uv=False)
    flat_cnt_sv = np.linalg.svd(S_full.reshape(n * n, n), compute_uv=False)
    flat_raw_rank = int(np.sum(flat_raw_sv > max(float(flat_raw_sv[0]) * 1e-7, 1e-12)))
    flat_cnt_rank = int(np.sum(flat_cnt_sv > max(float(flat_cnt_sv[0]) * 1e-7, 1e-12)))

    # Float64 split metrics & rescued/regressed transitions
    split_codes = {"all": None, "train": 0, "dev": 1, "test": 2, "unused": 3}
    f64_summary: dict[str, dict[str, Any]] = {}
    for mode_name, arr in variants.items():
        y_sc = np.take_along_axis(arr, targets[:, :, None], axis=2)[:, :, 0]
        masked_rivals = np.where(not_y, arr, -np.inf)
        max_rival = np.max(masked_rivals, axis=2)
        margins = y_sc - max_rival
        strict_hits = margins > 0.0
        argmax_hits = np.argmax(arr, axis=2) == targets

        mode_splits: dict[str, Any] = {}
        for sp_name, code in split_codes.items():
            sel = np.ones((n, n), dtype=bool) if code is None else (mask == code)
            tot = int(np.sum(sel))
            if tot == 0:
                mode_splits[sp_name] = {"total": 0, "strict_correct": 0, "argmax_correct": 0, "strict_acc": None}
                continue
            sc = int(np.sum(strict_hits[sel]))
            ac = int(np.sum(argmax_hits[sel]))
            mode_splits[sp_name] = {
                "total": tot,
                "strict_correct": sc,
                "argmax_correct": ac,
                "strict_acc": round(sc / tot, 6),
                "argmax_acc": round(ac / tot, 6),
                "min_margin": round(float(np.min(margins[sel])), 6),
                "median_margin": round(float(np.median(margins[sel])), 6),
            }
        f64_summary[mode_name] = mode_splits

    # Test-set raw rank distribution & row/col unseen-target suppression statistics
    test_sel = mask == 2
    n_test = int(np.sum(test_sel))
    raw_strict_ok = weak_raw_rank == 1
    full_strict_ok = weak_full_rank == 1

    rescued_test = test_sel & (~raw_strict_ok) & full_strict_ok
    regressed_test = test_sel & raw_strict_ok & (~full_strict_ok)
    regressed_train = train_bool & raw_strict_ok & (~full_strict_ok)

    # Measure row+col additive bias against true target y on test cells:
    # B_add[a, b, c] = R[a, c] + C[b, c] - G[c]
    R_arr = S_raw.mean(axis=1, keepdims=True)
    C_arr = S_raw.mean(axis=0, keepdims=True)
    G_arr = S_raw.mean(axis=(0, 1), keepdims=True)
    B_add = R_arr + C_arr - G_arr
    b_add_y = np.take_along_axis(B_add, targets[:, :, None], axis=2)[:, :, 0]
    b_add_other_mean = np.sum(np.where(not_y, B_add, 0.0), axis=2) / max(1, n - 1)
    additive_suppression_test = (b_add_y - b_add_other_mean)[test_sel] if n_test > 0 else np.array([0.0])

    te_a, te_b = np.where(test_sel)
    test_target_seen_in_same_row = sum(
        int(row_has_class[a_i, int(targets[a_i, b_i])]) for a_i, b_i in zip(te_a.tolist(), te_b.tolist())
    )
    test_target_seen_in_same_col = sum(
        int(col_has_class[b_i, int(targets[a_i, b_i])]) for a_i, b_i in zip(te_a.tolist(), te_b.tolist())
    )

    exact_int = exact_integer_centered_counts(scores_orig, targets, mask)
    # Verify f64 strict_correct matches exact dyadic integer strict_correct across all modes and splits
    f64_vs_exact_mismatches = 0
    for mode_name in ("raw", "class_only", "row_only", "col_only", "full_center"):
        for sp_name in ("all", "train", "dev", "test", "unused"):
            if f64_summary[mode_name][sp_name]["strict_correct"] != exact_int["counts"][mode_name][sp_name]["strict_correct"]:
                f64_vs_exact_mismatches += 1

    test_weak_ranks = weak_raw_rank[test_sel] if n_test > 0 else np.array([], dtype=np.int64)
    rescued_weak_ranks = weak_raw_rank[rescued_test] if int(np.sum(rescued_test)) > 0 else np.array([], dtype=np.int64)

    return {
        "n": n,
        "f64_splits": f64_summary,
        "exact_integer_check": {
            "common_dyadic_exponent": exact_int["common_dyadic_exponent"],
            "f64_vs_exact_strict_mismatches": f64_vs_exact_mismatches,
            "counts": exact_int["counts"],
        },
        "raw_rank_on_test": {
            "n_test": n_test,
            "raw_top1_strict": int(np.sum(test_weak_ranks == 1)),
            "raw_top2": int(np.sum(test_weak_ranks <= 2)),
            "raw_top3": int(np.sum(test_weak_ranks <= 3)),
            "raw_top5": int(np.sum(test_weak_ranks <= 5)),
            "raw_mean_rank": round(float(np.mean(test_weak_ranks)), 4) if n_test > 0 else None,
            "raw_max_rank": int(np.max(test_weak_ranks)) if n_test > 0 else None,
            "full_center_top1_strict": int(np.sum(weak_full_rank[test_sel] == 1)) if n_test > 0 else 0,
            "rescued_test_cells": int(np.sum(rescued_test)),
            "regressed_test_cells": int(np.sum(regressed_test)),
            "regressed_train_cells": int(np.sum(regressed_train)),
            "rescued_cells_max_raw_rank": int(np.max(rescued_weak_ranks)) if len(rescued_weak_ranks) > 0 else None,
            "rescued_cells_mean_raw_rank": round(float(np.mean(rescued_weak_ranks)), 4) if len(rescued_weak_ranks) > 0 else None,
        },
        "support_and_suppression": {
            "train_ordered_cells": int(np.sum(train_bool)),
            "row_train_support_min": int(np.min(row_train_support)),
            "row_train_support_max": int(np.max(row_train_support)),
            "row_train_support_mean": round(float(np.mean(row_train_support)), 4),
            "col_train_support_min": int(np.min(col_train_support)),
            "col_train_support_max": int(np.max(col_train_support)),
            "class_train_support_min": int(np.min(class_train_support)),
            "class_train_support_max": int(np.max(class_train_support)),
            "test_target_seen_in_same_row_count": test_target_seen_in_same_row,
            "test_target_seen_in_same_col_count": test_target_seen_in_same_col,
            "mean_additive_bias_delta_on_test_target": round(float(np.mean(additive_suppression_test)), 6),
        },
        "matrix_rank_diagnostics": {
            "flat_n2_by_n_raw_rank": flat_raw_rank,
            "flat_n2_by_n_centered_rank": flat_cnt_rank,
            "per_class_slice_raw_rank_mean": round(float(np.mean(raw_slice_ranks)), 3),
            "per_class_slice_centered_rank_mean": round(float(np.mean(centered_slice_ranks)), 3),
            "mean_interaction_energy_fraction": round(float(np.mean(raw_interaction_energy_frac)), 5),
        },
    }


def analyze_npz_archive(npz_path: Path) -> dict[str, Any]:
    with np.load(npz_path, allow_pickle=False) as z:
        scores = np.array(z["scores"], dtype=np.float64, copy=True)
        mask = np.array(z["mask"], dtype=np.int64, copy=True)
        targets = np.array(z["targets"], dtype=np.int64, copy=True) if "targets" in z.files else None
        split_seed = int(z["split_seed"]) if "split_seed" in z.files else None
        init_seed = int(z["init_seed"]) if "init_seed" in z.files else None

    if scores.ndim == 3:
        scores = scores[None, :, :, :]
    seed_reports = [measure_single_seed_logits(scores[s], mask, targets) for s in range(scores.shape[0])]
    return {
        "archive_name": npz_path.name,
        "archive_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "data_exposure_status": "EXPOSED_PACKET_DATA",
        "num_runs_in_archive": int(scores.shape[0]),
        "n": int(scores.shape[1]),
        "split_seed": split_seed,
        "init_seed": init_seed,
        "runs": seed_reports,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase AD1 independent logit demeaning & exact integer analyzer")
    ap.add_argument("--record-pre-inspection-hash", action="store_true")
    ap.add_argument("--pre-hash-out", type=Path, default=DEFAULT_PRE_INSPECTION_RECEIPT)
    ap.add_argument("--diagnosis-dir", type=Path, default=None)
    ap.add_argument("--compare-totals-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_RECEIPT)
    args = ap.parse_args()

    this_hash = code_sha256()
    if args.record_pre_inspection_hash:
        args.pre_hash_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "study_id": "AD-CENTER",
            "module": "llmopt/weightspace/phase_ad1_independent_demeaning.py",
            "pre_inspection_code_sha256": this_hash,
            "diagnostic_reference_counts_viewed_before_implementation": False,
            "data_exposure_policy": "ALL_INCLUDED_PACKET_DATA_TREATED_AS_EXPOSED_NO_RETROSPECTIVE_BLINDING_CLAIM",
        }
        args.pre_hash_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        if args.diagnosis_dir is None:
            return 0

    if args.diagnosis_dir is None:
        return 0

    diag_dir = args.diagnosis_dir
    npz_files = sorted(p for p in diag_dir.glob("*.npz") if p.is_file())
    archive_results = [analyze_npz_archive(p) for p in npz_files]

    comparison_rows: list[dict[str, Any]] = []
    if args.compare_totals_csv is not None and args.compare_totals_csv.exists():
        with args.compare_totals_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                comparison_rows.append(dict(row))

    out_payload = {
        "phase": "AD1_independent_replay",
        "study_ids": ["AC6-PILOT", "AC61-DELETION", "AC62-OPT", "AD-CENTER"],
        "analyzer_code_sha256": this_hash,
        "data_exposure_status": "EXPOSED_PACKET_DATA_NO_RETROSPECTIVE_BLINDING",
        "num_archives_analyzed": len(archive_results),
        "archives": archive_results,
        "reference_totals_csv_raw_rows": comparison_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"analyzer_code_sha256": this_hash, "num_archives": len(archive_results)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
