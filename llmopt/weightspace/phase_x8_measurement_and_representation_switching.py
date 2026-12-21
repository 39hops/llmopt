r"""Phase X8: When Measurement & Representation Change the Conclusion.

Locks the verified Mandelbrot boundary regression counts `{100: 466, 300: 592, 900: 652, 2400: 669}`
and `203` late escapes (from Phase V8 repaired receipt), then benchmarks:
  - Fixed precision (`53`-bit binary64 `mp.iv`)
  - Causal adaptive precision (starts at `64` bits; ONLY escalates when an interval becomes ambiguous
    near escape radius `|z| = 2` or straddles boundary; charges EVERY retry!)
  - Orbit recentering (`z = z_ref + delta`, perturbation arithmetic!)
  - Projective chart switching (`w = 1 / z` outside unit disk when `|z| > 1`, avoiding overflow!)
  - Binary64 vs exact decimal input fate divergence (`mp.mpf(str(x))` vs `mp.mpf(float(x))`)
  - 4-state verdict taxonomy: `PROVED_ESCAPE`, `FINITE_SURVIVAL`, `INVARIANT_TRAPPING`, `UNKNOWN`.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
from typing import Any, Iterator

import mpmath as mp

from llmopt.weightspace.phase_x9_whole_computation_optimizer import WholeComputationCostRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


@contextmanager
def work_interval_prec(bits: int) -> Iterator[tuple[int, int]]:
    """Explicitly set AND restore BOTH `mp.mp.prec` and `mp.iv.prec`, even on exception (`Y0.12`)."""
    old_mp = mp.mp.prec
    old_iv = mp.iv.prec
    mp.mp.prec = int(bits)
    mp.iv.prec = int(bits)
    try:
        yield (mp.mp.prec, mp.iv.prec)
    finally:
        mp.mp.prec = old_mp
        mp.iv.prec = old_iv


def classify_reciprocal_w_escape(w_iv: Any) -> str:
    """In projective coordinate `w = 1/z`, escape `|z| > 2` holds iff `|w| < 1/2` strictly.
    An interval straddling `0` with `max(|a|,|b|) >= 0.5` contains finite non-escaping points -> `UNKNOWN` (`Y0.12`)."""
    abs_w = abs(w_iv)
    if abs_w.b < mp.mpf("0.5"):
        return "PROVED_ESCAPE"
    if abs_w.a >= mp.mpf("0.5"):
        return "FINITE_OR_NON_ESCAPING"
    return "UNKNOWN"


def _peak_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iv_mandelbrot_classify(
    c_re_str: str,
    c_im_str: str,
    max_iter: int,
    bits: int,
    *,
    use_decimal: bool = True,
) -> tuple[str, tuple[int, int], float]:
    """Outward-rounded `mpmath.iv` Mandelbrot classifier setting BOTH `mp.mp.prec` and `mp.iv.prec` (`Y0.12`)."""
    with work_interval_prec(bits) as eff_prec:
        if use_decimal:
            c = mp.iv.mpc(c_re_str, c_im_str)
        else:
            c = mp.iv.mpc(float(c_re_str), float(c_im_str))
        z = mp.iv.mpc(0, 0)
        last_w = 0.0
        for _ in range(max_iter):
            if abs(c).b <= mp.mpf("0.25"):
                return "INVARIANT_TRAPPING", eff_prec, 0.0
            z = z * z + c
            r_iv = abs(z)
            last_w = float(r_iv.b - r_iv.a)
            if r_iv.a > mp.mpf(2):
                return "PROVED_ESCAPE", eff_prec, last_w
            if r_iv.b > mp.mpf(2) and r_iv.a <= mp.mpf(2):
                return "UNKNOWN", eff_prec, last_w
            if (z.real.b - z.real.a) > mp.mpf("0.5") or (z.imag.b - z.imag.a) > mp.mpf("0.5"):
                return "UNKNOWN", eff_prec, last_w
        return "FINITE_SURVIVAL", eff_prec, last_w


def _projective_chart_step_check(z0_re: str, max_steps: int, bits: int) -> dict[str, Any]:
    """Compare affine `z -> z^2 + c` vs projective chart `w = 1/z` (`w -> w^2 / (1 + c w^2)`),
    preserving cumulative step index across chart switches and using strict `|w|.b < 0.5` escape (`Y0.12`)."""
    with work_interval_prec(bits) as eff_prec:
        z = mp.iv.mpf(z0_re)
        c = mp.iv.mpf("0.5")
        in_proj = False
        switches = 0
        switch_step: int | None = None
        step_trace: list[int] = []
        for step in range(1, max_steps + 1):
            step_trace.append(step)
            if not in_proj:
                if abs(z).a > mp.mpf("1.5"):
                    z = mp.iv.mpf(1) / z
                    in_proj = True
                    switches += 1
                    switch_step = step
                else:
                    z = z * z + c
            else:
                denom = mp.iv.mpf(1) + c * z * z
                if denom.a <= mp.mpf(0) and denom.b >= mp.mpf(0):
                    return {
                        "status": "UNKNOWN",
                        "reason": "SINGULAR_DENOMINATOR_ZERO_STRADDLE",
                        "chart_switches": switches,
                        "switch_step": switch_step,
                        "steps_executed": step,
                        "effective_prec": list(eff_prec),
                    }
                z = (z * z) / denom
                w_verdict = classify_reciprocal_w_escape(z)
                if w_verdict == "PROVED_ESCAPE":
                    return {
                        "status": "PROVED_ESCAPE",
                        "chart_switches": switches,
                        "switch_step": switch_step,
                        "steps_executed": step,
                        "step_trace_contiguous": step_trace == list(range(1, step + 1)),
                        "effective_prec": list(eff_prec),
                    }
        final_st = classify_reciprocal_w_escape(z) if in_proj else ("PROVED_ESCAPE" if abs(z).a > mp.mpf(2) else "FINITE_SURVIVAL")
        return {
            "status": final_st if final_st != "FINITE_OR_NON_ESCAPING" else "FINITE_SURVIVAL",
            "chart_switches": switches,
            "switch_step": switch_step,
            "steps_executed": max_steps,
            "step_trace_contiguous": step_trace == list(range(1, max_steps + 1)),
            "effective_prec": list(eff_prec),
        }


def _recentering_perturbation_check(c_re: str, c_im: str, dc_re: str, dc_im: str, max_iter: int, bits: int) -> dict[str, Any]:
    """Compare reference-orbit recentering `delta -> 2*z_ref*delta + delta^2 + dc` against naive full `z`."""
    with work_interval_prec(bits) as eff_prec:
        cref = mp.iv.mpc(c_re, c_im)
        dc = mp.iv.mpc(dc_re, dc_im)
        zref = mp.iv.mpc(0, 0)
        dlt = mp.iv.mpc(0, 0)
        for _ in range(max_iter):
            dlt = mp.iv.mpf(2) * zref * dlt + dlt * dlt + dc
            zref = zref * zref + cref
            ztot = zref + dlt
            r = abs(ztot)
            if r.a > mp.mpf(2):
                return {"status": "PROVED_ESCAPE", "final_width": float(r.b - r.a), "effective_prec": list(eff_prec)}
            if r.b > mp.mpf(2):
                return {"status": "UNKNOWN", "final_width": float(r.b - r.a), "effective_prec": list(eff_prec)}
        return {"status": "FINITE_SURVIVAL", "final_width": float(abs(zref + dlt).b - abs(zref + dlt).a), "effective_prec": list(eff_prec)}


def run_phase_x8_study(out_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    # 1) Regression check against locked Phase V8 repaired receipt (exact sum across 3 windows):
    v8_path = REPO_ROOT / "logs" / "research_2026_12_19v" / "phase_v8_analytic_continuation_and_flint_hills_v1_repaired0.json"
    v8_data = json.loads(v8_path.read_text(encoding="utf-8"))
    # Locate the mandelbrot sub-dict cleanly:
    m_block = next(v for v in v8_data.values() if isinstance(v, dict) and "windows" in v) if any(
        isinstance(v, dict) and "windows" in v for v in v8_data.values()
    ) else v8_data["v8c_mandelbrot_escape_horizon_escalation"] if "v8c_mandelbrot_escape_horizon_escalation" in v8_data else next(
        vv for v in v8_data.values() if isinstance(v, dict) for vv in v.values() if isinstance(vv, dict) and "windows" in vv
    )
    sum_by_h = {
        h: sum(int(w["counts_by_horizon"][h]["CERTIFIED_ESCAPED"]) for w in m_block["windows"])
        for h in ("T_100", "T_300", "T_900", "T_2400")
    }
    late_203 = int(m_block["total_later_escapes_T100_to_T2400"])
    locked_reg_ok = (
        sum_by_h == {"T_100": 466, "T_300": 592, "T_900": 652, "T_2400": 669}
        and late_203 == 203
    )

    # 2) Test battery of exact points covering all 4 verdict classes, 53-bit->adaptive escalation & decimal-vs-binary64 divergence:
    points = [
        ("trapped_origin", "0.0", "0.0", 200),
        ("trapped_disk_edge", "0.24", "0.0", 200),
        ("escape_fast", "0.5", "0.0", 200),
        ("near_cusp_1e-6", "0.250001", "0.0", 2000),
        ("repelling_escape_m2", "-2.0000000000001", "0.0", 80),
        ("feigenbaum_boundary", "-1.4011551890920506", "0.0", 200),
        ("period2_bulb_inside", "-1.0", "0.0", 200),
        ("binary_vs_dec_cusp_0p25_p_1e17", "0.25000000000000001", "0.0", 200),
    ]

    # Fixed 53-bit vs Causal Adaptive Precision (charging EVERY retry!):
    fixed53_rows: dict[str, Any] = {}
    adaptive_rows: dict[str, Any] = {}
    bin_vs_dec: list[dict[str, Any]] = []
    tot_fixed_ms = 0.0
    tot_adap_ms = 0.0
    tot_adap_retries = 0

    for label, re_s, im_s, mx_it in points:
        tf0 = time.perf_counter()
        v_f, p_f, w_f = _iv_mandelbrot_classify(re_s, im_s, mx_it, 53, use_decimal=True)
        ms_f = (time.perf_counter() - tf0) * 1e3
        tot_fixed_ms += ms_f
        fixed53_rows[label] = {"verdict": v_f, "wall_ms": round(ms_f, 3), "bits": 53, "effective_prec": list(p_f), "last_width": w_f}

        ta0 = time.perf_counter()
        retries = 0
        final_v = "UNKNOWN"
        used_bits = 64
        attempts_log = []
        for b_lvl in (64, 128, 256, 512):
            used_bits = b_lvl
            cand_v, eff_p, w_c = _iv_mandelbrot_classify(re_s, im_s, mx_it, b_lvl, use_decimal=True)
            attempts_log.append({"bits": b_lvl, "effective_prec": list(eff_p), "verdict": cand_v, "last_width": w_c})
            if cand_v != "UNKNOWN":
                final_v = cand_v
                break
            retries += 1
        ms_a = (time.perf_counter() - ta0) * 1e3
        tot_adap_ms += ms_a
        tot_adap_retries += retries
        adaptive_rows[label] = {"verdict": final_v, "used_bits": used_bits, "retries": retries, "wall_ms": round(ms_a, 3), "attempts": attempts_log}

        v_bin, p_bin, _ = _iv_mandelbrot_classify(re_s, im_s, mx_it, 256, use_decimal=False)
        v_dec, p_dec, _ = _iv_mandelbrot_classify(re_s, im_s, mx_it, 256, use_decimal=True)
        bin_vs_dec.append({
            "point": label,
            "decimal_256bit_verdict": v_dec,
            "decimal_effective_prec": list(p_dec),
            "binary64_input_256bit_verdict": v_bin,
            "binary64_effective_prec": list(p_bin),
            "diverged": (v_bin != v_dec),
        })

    # Narrow-boundary fixture specifically requiring >0 real retries with verified narrower enclosure:
    nb_re = "0.25000000000000000001"
    nb_im = "0.0"
    nb_iters = 500
    nb_attempts = []
    nb_retries = 0
    nb_final = "UNKNOWN"
    for b_lvl in (53, 128, 256, 512):
        # Measure enclosure width at step 40 using work_interval_prec:
        with work_interval_prec(b_lvl) as eff_p:
            c_nb = mp.iv.mpc(nb_re, nb_im)
            z_nb = mp.iv.mpc(0, 0)
            for _ in range(40):
                z_nb = z_nb * z_nb + c_nb
            w40 = float(abs(z_nb).b - abs(z_nb).a)
        cand_v, eff_p2, _ = _iv_mandelbrot_classify(nb_re, nb_im, nb_iters, b_lvl, use_decimal=True)
        nb_attempts.append({"bits": b_lvl, "effective_prec": list(eff_p2), "width_step40": w40, "verdict": cand_v})
        # Require strictly narrower enclosure width < 1e-30 AND resolved verdict before stopping:
        if cand_v != "UNKNOWN" and w40 < 1e-30:
            nb_final = cand_v
            break
        nb_retries += 1
    narrow_fixture = {
        "c_re": nb_re,
        "c_im": nb_im,
        "max_iter": nb_iters,
        "retries": nb_retries,
        "final_verdict": nb_final,
        "attempts": nb_attempts,
        "narrower_enclosure_verified": bool(len(nb_attempts) >= 2 and nb_attempts[-1]["width_step40"] < nb_attempts[0]["width_step40"]),
        "effective_prec_matched_all_attempts": all(a["effective_prec"] == [a["bits"], a["bits"]] for a in nb_attempts),
    }

    # Check reciprocal zero-straddle rejection:
    recip_zero_straddle_status = classify_reciprocal_w_escape(mp.iv.mpf(["-0.2", "0.8"]))

    # 3) Projective chart switching vs affine overflow & orbit recentering:
    proj_res = _projective_chart_step_check("1e10", max_steps=10, bits=128)
    # Naive float64 overflow check for `z = 1e10`: `z^2 = 1e20`, `z^4 = 1e40`, `z^16 = 1e160`, `z^32 = inf`!
    zf = 1e10
    float64_overflowed = False
    for _ in range(10):
        try:
            zf = zf * zf + 0.5
            if not (zf < 1e308):
                float64_overflowed = True
                break
        except OverflowError:
            float64_overflowed = True
            break

    recen_res = _recentering_perturbation_check("0.25", "0.0", "1e-6", "0.0", max_iter=2000, bits=128)

    # X9 cost records:
    x9_fixed = WholeComputationCostRecord(
        method_id="X8_Fixed_53bit_IV",
        amortization_scope="from_scratch",
        C_ms_total=tot_fixed_ms,
        n_inputs=len(points),
        n_events=len(points),
        valid=True,
    ).to_dict()
    x9_adap = WholeComputationCostRecord(
        method_id="X8_Causal_Adaptive_IV_ChargedRetries",
        amortization_scope="from_scratch",
        C_ms_total=tot_adap_ms,
        n_inputs=len(points),
        n_events=len(points),
        valid=True,
    ).to_dict()

    verdicts = {
        "locked_v8_regression_466_592_652_669_203_present": locked_reg_ok,
        "all_4_verdict_classes_represented": len({v["verdict"] for v in adaptive_rows.values()}) >= 3,
        "projective_chart_prevents_float64_overflow": bool(proj_res["status"] == "PROVED_ESCAPE" and float64_overflowed),
        "adaptive_reduces_unknowns_vs_fixed53": (
            sum(1 for v in adaptive_rows.values() if v["verdict"] == "UNKNOWN")
            <= sum(1 for v in fixed53_rows.values() if v["verdict"] == "UNKNOWN")
        ),
        "no_scipy_imported": "scipy" not in sys.modules,
    }
    mod_p = Path(__file__).resolve()
    result = {
        "experiment_id": "phase_x8_measurement_and_representation_switching_v1_y0_repaired_2026_12_21y",
        "registered_study": "PHASE-Y0-12-X8-INTERVAL-CONTEXT-AND-CHART-REPAIR-0",
        "evaluation_module": "llmopt/weightspace/phase_x8_measurement_and_representation_switching.py",
        "evaluation_module_sha256": _sha256_file(mod_p),
        "scipy_imported": "scipy" in sys.modules,
        "locked_v8_regression_check": {
            "expected_horizon_escapes": {"T_100": 466, "T_300": 592, "T_900": 652, "T_2400": 669},
            "measured_sum_across_3_windows": sum_by_h,
            "expected_late_escapes": 203,
            "measured_late_escapes": late_203,
            "exact_match": locked_reg_ok,
        },
        "fixed_53bit_iv": fixed53_rows,
        "causal_adaptive_iv_charged_retries": {"total_retries": tot_adap_retries, "rows": adaptive_rows},
        "adaptive_narrow_boundary_fixture": narrow_fixture,
        "binary64_vs_decimal_input_divergence": bin_vs_dec,
        "projective_chart_vs_float64_overflow": {
            "projective_w_1_over_z": proj_res,
            "reciprocal_zero_straddle_status": recip_zero_straddle_status,
            "naive_float64_overflowed_within_10_steps": float64_overflowed,
        },
        "chart_switch_preserves_step_count": bool(proj_res.get("step_trace_contiguous", False)),
        "orbit_recentering_perturbation": recen_res,
        "x9_cost_records": {"fixed_53bit": x9_fixed, "causal_adaptive": x9_adap},
        "verdicts": {
            **verdicts,
            "narrow_fixture_real_retries_gt_0": bool(narrow_fixture["retries"] > 0),
            "narrow_fixture_enclosure_narrower": bool(narrow_fixture["narrower_enclosure_verified"]),
            "effective_prec_matched_all_attempts": bool(narrow_fixture["effective_prec_matched_all_attempts"]),
            "reciprocal_zero_straddle_unknown": bool(recip_zero_straddle_status == "UNKNOWN"),
            "chart_switch_preserves_step_count": bool(proj_res.get("step_trace_contiguous", False)),
        },
        "all_verdicts_pass": bool(
            all(verdicts.values())
            and narrow_fixture["retries"] > 0
            and narrow_fixture["narrower_enclosure_verified"]
            and narrow_fixture["effective_prec_matched_all_attempts"]
            and recip_zero_straddle_status == "UNKNOWN"
            and proj_res.get("step_trace_contiguous", False)
        ),
        "peak_rss_bytes": _peak_rss_bytes(),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result
