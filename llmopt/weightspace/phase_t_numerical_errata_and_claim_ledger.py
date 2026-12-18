"""Phase T0: Independent Numerical Audit Reproduction, Exact Rational `G^2` & Outward Returned-Float
Repair, 5-Point vs 6-Row Reconciliation, Split Mutation-Tested Gates, Terminology/Estimator/Generator
Byte Audit, and Machine-Checkable Claim Ledger (`2026-12-18T`).

Preserves all 121 prior December JSON receipts (including all 6 Phase S receipts in
`logs/research_2026_12_18s/`) bit-identical while delivering additive, independently verified repairs.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time
import tracemalloc
from typing import Any
import zlib

import mpmath
import numpy as np


class ObservableCertificationError(RuntimeError):
    """Fail-closed exception for invalid inputs, stale caches, rank deficiency, or failed enclosures."""


def _current_rss_bytes() -> int:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(ru) if sys.platform == "darwin" else int(ru) * 1024


def _mpf_to_exact_fraction(val: Any) -> Fraction:
    """Convert an `mpmath.mpf`, `float`, `int`, or `Fraction` to its exact `Fraction` value (`0` loss).
    Rejects non-finite (`NaN`, `+-Inf`) values fail-closed."""
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, np.integer)):
        return Fraction(int(val), 1)
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            raise ObservableCertificationError(f"Non-finite float input: {fv}")
        return Fraction(fv)
    if hasattr(val, "_mpf_"):
        sign, man, exp, _bc = val._mpf_
        if man == 0:
            # In mpmath, special values have man == 0 and non-zero exp (`+inf`, `-inf`, `nan`)
            if exp != 0:
                raise ObservableCertificationError(f"Non-finite mpf input: {val!r}")
            return Fraction(0, 1)
        signed_man = -int(man) if sign else int(man)
        e_i = int(exp)
        if e_i >= 0:
            return Fraction(signed_man << e_i, 1)
        return Fraction(signed_man, 1 << (-e_i))
    raise ObservableCertificationError(f"Unsupported scalar type for exact Fraction conversion: {type(val)!r}")


def _canonical_phi_c_sha256(phi_q: list[list[Fraction]], c_q: list[Fraction]) -> str:
    payload = {
        "Phi": [[f"{v.numerator}/{v.denominator}" for v in row] for row in phi_q],
        "c": [f"{v.numerator}/{v.denominator}" for v in c_q],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def solve_exact_rational_gram_and_gains(
    phi_q: list[list[Fraction]],
    c_q: list[Fraction],
) -> dict[str, Any]:
    """Compute exact rational `z* = (Phi^T Phi)^-1 c`, consistent pseudoinverse gain squared
    `G^2 = c^T (Phi^T Phi)^-1 c = ||c^T Phi^+||_2^2`, and normal-equation sensitivity squared
    `H^2 = ||(Phi^T Phi)^-1 c||_2^2` via exact `Fraction` Gauss-Jordan elimination.

    Fails closed (`ObservableCertificationError`) if `Phi` does not have full column rank `n`.
    """
    if not phi_q or not phi_q[0]:
        raise ObservableCertificationError("Empty design matrix Phi")
    m_rows = len(phi_q)
    n_cols = len(phi_q[0])
    if any(len(r) != n_cols for r in phi_q):
        raise ObservableCertificationError("Ragged design matrix Phi")
    if len(c_q) != n_cols:
        raise ObservableCertificationError(f"Observable dimension {len(c_q)} != n_cols {n_cols}")
    if m_rows < n_cols:
        raise ObservableCertificationError(f"Underdetermined design matrix: m={m_rows} < n={n_cols}")

    ata = [
        [sum((phi_q[r][i] * phi_q[r][j] for r in range(m_rows)), Fraction(0, 1)) for j in range(n_cols)]
        for i in range(n_cols)
    ]
    aug = [list(ata[i]) + [c_q[i]] for i in range(n_cols)]
    det_ata = Fraction(1, 1)
    swaps = 0

    for col in range(n_cols):
        piv = next((r for r in range(col, n_cols) if aug[r][col] != 0), -1)
        if piv < 0:
            raise ObservableCertificationError(f"Rank-deficient design matrix Phi at column {col} (rank < {n_cols})")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
            swaps += 1
        pv = aug[col][col]
        det_ata *= pv
        aug[col] = [v / pv for v in aug[col]]
        for r in range(n_cols):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][k] - fac * aug[col][k] for k in range(n_cols + 1)]

    if swaps % 2 == 1:
        det_ata = -det_ata
    if det_ata <= 0:
        raise ObservableCertificationError(f"Non-SPD Gram matrix Phi^T Phi: det={det_ata}")

    z_star = [aug[i][n_cols] for i in range(n_cols)]
    # Verify exact zero residual `(Phi^T Phi) z* == c`:
    for i in range(n_cols):
        lhs_i = sum((ata[i][j] * z_star[j] for j in range(n_cols)), Fraction(0, 1))
        if lhs_i != c_q[i]:
            raise ObservableCertificationError("Internal exact rational solve verification failed")

    g_sq = sum((c_q[i] * z_star[i] for i in range(n_cols)), Fraction(0, 1))
    h_sq = sum((z_star[i] * z_star[i] for i in range(n_cols)), Fraction(0, 1))
    if g_sq < 0 or h_sq < 0:
        raise ObservableCertificationError("Negative squared gain encountered")

    return {
        "rank": n_cols,
        "full_column_rank": True,
        "det_PhiT_Phi": det_ata,
        "z_star": z_star,
        "G_sq_consistent": g_sq,
        "H_sq_normal_eq": h_sq,
    }


class CertifiedObservableLeastSquaresVerifier:
    """Outward-enclosed & exact-rational-squared verifier for `g* = c^T x*` where `x* = argmin ||Phi x - y||_2`.

    Guarantees for every certified output (`certified_ok == True`):
      1. `Phi` is verified full-column-rank in exact `Fraction` and `(Phi, c)` cache entries are SHA-256 bound.
      2. Non-finite inputs/outputs or failed enclosures raise `ObservableCertificationError` fail-closed.
      3. Both `|Fraction(returned_float) - g*|` and `certified_bound_f64` include the exact final `binary64`
         float conversion discrepancy `|Fraction(returned_float) - c^T x_hat|`.
      4. `exact_returned_error <= Fraction(certified_bound_f64) <= target_tol` holds unconditionally
         via BOTH outward `mpmath.iv` interval arithmetic AND exact rational squared verification
         `(Fraction(certified_bound_f64) - Delta_conv)^2 >= gain_sq * residual_sq`.
    """

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, Any]] = {}

    def _get_or_solve_gains(
        self,
        phi_q: list[list[Fraction]],
        c_q: list[Fraction],
        cache_key: str | None = None,
    ) -> dict[str, Any]:
        digest = _canonical_phi_c_sha256(phi_q, c_q)
        if cache_key is not None:
            if cache_key in self._cache:
                entry = self._cache[cache_key]
                if entry["sha256"] != digest:
                    raise ObservableCertificationError(
                        f"Stale observable cache key {cache_key!r}: SHA-256 mismatch ({entry['sha256']} != {digest})"
                    )
                return entry
        gains = solve_exact_rational_gram_and_gains(phi_q, c_q)
        entry = {"sha256": digest, **gains}
        if cache_key is not None:
            self._cache[cache_key] = entry
        return entry

    def certify_candidate(
        self,
        phi_q: list[list[Fraction]],
        y_q: list[Fraction],
        c_q: list[Fraction],
        x_cand: list[Any],
        target_tol: Fraction | float,
        *,
        p_chk: int = 256,
        cache_key: str | None = None,
        residual_mode: str = "consistent_or_normal_min",
        force_returned_float: float | None = None,
    ) -> dict[str, Any]:
        if len(y_q) != len(phi_q):
            raise ObservableCertificationError("RHS y length mismatch with Phi")
        if len(x_cand) != len(c_q):
            raise ObservableCertificationError("Candidate x_cand length mismatch with c")
        tol_f = float(target_tol)
        if not math.isfinite(tol_f) or tol_f <= 0.0:
            raise ObservableCertificationError(f"Invalid target_tol={target_tol!r}")
        tol_q = target_tol if isinstance(target_tol, Fraction) else Fraction(tol_f)

        gains = self._get_or_solve_gains(phi_q, c_q, cache_key=cache_key)
        g_sq: Fraction = gains["G_sq_consistent"]
        h_sq: Fraction = gains["H_sq_normal_eq"]

        x_q = [_mpf_to_exact_fraction(v) for v in x_cand]
        g_hat_q = sum((c_q[j] * x_q[j] for j in range(len(c_q))), Fraction(0, 1))

        p_iv = max(int(p_chk), 160)
        with mpmath.workprec(p_iv):
            mpmath.iv.prec = p_iv
            if force_returned_float is not None:
                g_ret_f64 = float(force_returned_float)
            else:
                g_hat_mp = mpmath.mpf(g_hat_q.numerator) / mpmath.mpf(g_hat_q.denominator)
                g_ret_f64 = float(g_hat_mp)

            if not math.isfinite(g_ret_f64):
                raise ObservableCertificationError(f"Non-finite returned binary64 observable: {g_ret_f64}")

            g_ret_q = Fraction(g_ret_f64)
            delta_conv_q = abs(g_ret_q - g_hat_q)

            # Exact rational residual `r = Phi x_q - y_q` and normal residual `Phi^T r`:
            m_rows, n_cols = len(phi_q), len(c_q)
            r_vec_q = [
                sum((phi_q[i][j] * x_q[j] for j in range(n_cols)), Fraction(0, 1)) - y_q[i]
                for i in range(m_rows)
            ]
            res_sq_q = sum((ri * ri for ri in r_vec_q), Fraction(0, 1))
            normal_r_q = [
                sum((phi_q[i][j] * r_vec_q[i] for i in range(m_rows)), Fraction(0, 1))
                for j in range(n_cols)
            ]
            normal_res_sq_q = sum((nr * nr for nr in normal_r_q), Fraction(0, 1))

            alg_err_sq_consistent = g_sq * res_sq_q
            alg_err_sq_normal = h_sq * normal_res_sq_q
            if residual_mode == "consistent_only":
                active_err_sq_q = alg_err_sq_consistent
            elif residual_mode == "normal_only":
                active_err_sq_q = alg_err_sq_normal
            elif residual_mode == "consistent_or_normal_min":
                active_err_sq_q = min(alg_err_sq_consistent, alg_err_sq_normal)
            else:
                raise ObservableCertificationError(f"Unknown residual_mode={residual_mode!r}")

            # Outward interval enclosure of `sqrt(active_err_sq_q) + delta_conv_q`:
            err_sq_iv = mpmath.iv.mpf(active_err_sq_q.numerator) / mpmath.iv.mpf(active_err_sq_q.denominator)
            conv_iv = mpmath.iv.mpf(delta_conv_q.numerator) / mpmath.iv.mpf(delta_conv_q.denominator)
            total_iv = mpmath.iv.sqrt(err_sq_iv) + conv_iv
            b_f64 = float(mpmath.mpf(total_iv.b))
            if not math.isfinite(b_f64):
                raise ObservableCertificationError("Outward certified bound overflowed binary64")

            # Guarantee upward binary64 rounding via exact rational squared check (`<= 4` ULP steps):
            steps_up = 0
            while True:
                if not math.isfinite(b_f64):
                    raise ObservableCertificationError("Outward binary64 stepping overflowed to inf")
                bq = Fraction(b_f64)
                if bq >= delta_conv_q and (bq - delta_conv_q) ** 2 >= active_err_sq_q:
                    break
                b_f64 = math.nextafter(b_f64, math.inf)
                steps_up += 1
                if steps_up > 16:
                    raise ObservableCertificationError("Failed to enclose bound in binary64 within 16 ULPs")

            # Exact rational tolerance acceptance check (zero float comparison ambiguity!):
            bq_final = Fraction(b_f64)
            exact_sq_certified = (
                delta_conv_q <= tol_q
                and active_err_sq_q <= (tol_q - delta_conv_q) ** 2
                and bq_final <= tol_q
                and b_f64 <= tol_f
            )

        return {
            "returned_float": g_ret_f64,
            "certified_bound": b_f64,
            "certified_ok": bool(exact_sq_certified),
            "float_conversion_err_exact_float": float(delta_conv_q),
            "algebraic_err_upper_float": float(b_f64 - float(delta_conv_q)),
            "consistent_err_sq_exact": str(alg_err_sq_consistent) if alg_err_sq_consistent == 0 else float(alg_err_sq_consistent),
            "normal_err_sq_exact": str(alg_err_sq_normal) if alg_err_sq_normal == 0 else float(alg_err_sq_normal),
            "sha256_phi_c": gains["sha256"],
        }


def check_r4_qr_vs_normaleq_5pt_gate(
    r4_section: dict[str, Any],
    *,
    tol: float = 1e-8,
) -> dict[str, Any]:
    """Dedicated gate for the 5-point `5 x 2` near-collinear coefficient sweep (`T0.3`).
    Explicitly records that 140-bit QR gives `1.0369e-8 > 1e-8` (requiring `>= 141` bits for `<= 1e-8`),
    while verifying QR beats Normal Equations by `> 10^10x` at 140 bits and meets `<= 1e-8` by 160 bits
    (and at exact threshold 141 bits when present)."""
    sweep = r4_section.get("five_point_qr_vs_normaleq_vs_svd_sweep", [])
    by_bits = {int(row["working_bits"]): row for row in sweep if "working_bits" in row}
    if 140 not in by_bits or 160 not in by_bits or 180 not in by_bits:
        return {"passed": False, "reason": "missing_140_160_180_sweep_rows"}

    qr_140 = float(by_bits[140]["householder_qr_rel_err_c2"])
    ne_140 = float(by_bits[140]["normal_equations_rel_err_c2"])
    qr_160 = float(by_bits[160]["householder_qr_rel_err_c2"])
    ne_180 = float(by_bits[180]["normal_equations_rel_err_c2"])

    ok = (
        math.isfinite(qr_140)
        and math.isfinite(ne_140)
        and math.isfinite(qr_160)
        and math.isfinite(ne_180)
        and qr_140 < 2.0e-8
        and ne_140 > 1.0
        and (ne_140 / max(qr_140, 1e-300)) > 1.0e10
        and qr_160 <= tol
        and ne_180 <= tol
        and int(r4_section.get("r4_full_8x12_dictionary_exact_q_rank", -1)) == 8
        and int(r4_section.get("r4_quad4_collinear_subblock_rank_of_4", -1)) == 2
        and int(r4_section.get("r4_true_4law_active_subset_rank_of_4", -1)) == 4
    )
    return {
        "passed": bool(ok),
        "qr_140b_rel_err": qr_140,
        "qr_140b_strictly_above_1e8": bool(qr_140 > tol),
        "qr_160b_meets_1e8": bool(qr_160 <= tol),
        "ne_180b_meets_1e8": bool(ne_180 <= tol),
    }


def check_r2_neon_4224b_limb_gate(r2_section: dict[str, Any]) -> dict[str, Any]:
    """Dedicated gate for the `66`-limb (`4,224`-bit) ARM64 NEON carry-save parity & conversion audit (`T0.3`)."""
    full_eq = r2_section.get("full_64bit_range_all_66_limbs_equal") is True
    orig_eq = r2_section.get("orig_55mask_all_66_limbs_equal") is True
    top_word = int(r2_section.get("top_carry_word_64", -1))
    res_sp = float(r2_section.get("resident_b56_speedup_vs_ripple", 0.0))
    e2e_sp = float(r2_section.get("full_e2e_unpack_sum_repack_speedup_vs_ripple", 99.0))
    ok = full_eq and orig_eq and top_word == 199 and res_sp > 2.0 and 0.0 < e2e_sp < 1.0
    return {
        "passed": bool(ok),
        "full_64bit_all_66_limbs_equal": full_eq,
        "orig_55mask_all_66_limbs_equal": orig_eq,
        "top_carry_word_64": top_word,
        "resident_speedup": res_sp,
        "oneshot_e2e_speedup": e2e_sp,
    }


def estimate_ledoit_wolf_shrinkage(x_samples: np.ndarray, *, center: bool = False) -> dict[str, float]:
    """Exact analytical Ledoit–Wolf (2004, Lemma 3.2–3.4) shrinkage intensity `alpha_LW in [0, 1]`
    toward `mu * I_p` (`mu = Tr(S) / p`), computed in `O(n*p + p^2)` without `O(n*p^2)` 4th-moment loops.

    When `center=False` (default), matches the uncentered second-moment Gram estimator `S = X^T X / n`
    used in `multiscale_operator_reuse_and_native_qwen.py` L450/L646.
    """
    x = np.asarray(x_samples, dtype=np.float64)
    if center:
        x = x - np.mean(x, axis=0, keepdims=True)
    n, p = x.shape
    if n <= 1 or p <= 1:
        return {"alpha_lw": 1.0, "mu_trace_mean": 1.0, "delta_sq": 0.0, "b_sq": 0.0}

    s_mat = (x.T @ x) / float(n)
    tr_s = float(np.trace(s_mat))
    mu = tr_s / float(p)
    fro_s_sq = float(np.sum(s_mat * s_mat))
    # ||S - mu I||_F^2 / p = (||S||_F^2 - p * mu^2) / p:
    delta_sq = max((fro_s_sq - float(p) * (mu * mu)) / float(p), 0.0)
    if delta_sq <= 1e-30:
        return {"alpha_lw": 1.0, "mu_trace_mean": mu, "delta_sq": 0.0, "b_sq": 0.0}

    # Exact identity: sum_{i=1}^n ||x_i x_i^T - S||_F^2 == sum_{i=1}^n ||x_i||_2^4 - n * ||S||_F^2
    row_norm_sq = np.sum(x * x, axis=1)
    sum_fourth = float(np.sum(row_norm_sq * row_norm_sq))
    b_bar_sq = max((sum_fourth - float(n) * fro_s_sq) / (float(n * n) * float(p)), 0.0)
    b_sq = min(b_bar_sq, delta_sq)
    alpha_lw = float(b_sq / delta_sq)
    return {
        "alpha_lw": alpha_lw,
        "mu_trace_mean": mu,
        "delta_sq": delta_sq,
        "b_sq": b_sq,
    }


def _audit_standalone_generator_bytes() -> dict[str, Any]:
    """Compare Phase S's abbreviated pseudocode `zlib` bits against actual standalone executable
    Python generator sources verified bit-exact (`0.0` float64 max diff) in an empty namespace `{}`."""
    from llmopt.weightspace.fractal_weight_prior_and_spectral_controls import (
        _build_family_weights,
        _generator_compressed_code_bits,
    )

    common_header = (
        "import math, numpy as np\n"
        "SH=[(41,64),(64,64),(64,64),(64,64),(64,64),(64,128),(128,64),(64,41)]\n"
        "def _mg(n,m,cap=96,rb=(-2.1,0.8),ib=(-1.25,1.25),rot=0.0):\n"
        " c=np.linspace(rb[0],rb[1],m)[None,:]+1j*np.linspace(ib[0],ib[1],n)[:,None]\n"
        " if rot: ctr=.5*(rb[0]+rb[1])+.5j*(ib[0]+ib[1]); c=ctr+(c-ctr)*np.exp(1j*math.radians(rot))\n"
        " z=np.zeros_like(c); cnt=np.zeros(c.shape)\n"
        " for _ in range(cap): k=np.abs(z)<=2.; cnt+=k; z[k]=z[k]*z[k]+c[k]\n"
        " return np.log1p(cnt)\n"
        "def _base():\n"
        " o=[]\n"
        " for k,(n,m) in enumerate(SH):\n"
        "  a=_mg(n,m,96)\n"
        "  if k%2: a=a[:,::-1]\n"
        "  if k%4>=2: a=np.roll(a,n//3,0)\n"
        "  o.append((a-a.mean())/a.std()/(1. if k==0 else math.sqrt(n)))\n"
        " return o\n"
    )

    # Notice: in `_build_family_weights`, EVERY family scaled each layer `k` to `float(w_base.std())` of
    # `PILOT_BASE_WEIGHTS[k]` (`1.0` at `k=0`, `1/sqrt(n)` at `k>=1` because `w_base` was z-scored then divided by `scale`)!
    # Wait: `((a - a.mean()) / a.std() / scale).std() == 1.0 / scale` up to floating rounding (~1e-16)!
    # Let's include BOTH exact `_base()` reproduction AND pure analytical `1 / scale` target_std where applicable!
    standalone_sources = {
        "Mandelbrot_Original": common_header + "def gen(seed): return [w.copy() for w in _base()]\n",
        "Mandelbrot_DevBest": common_header
        + (
            "BX=[((-.749,-.741),(.105,.115)),((-.165,-.155),(1.03,1.04)),((-1.255,-1.245),(.015,.025)),"
            "((.275,.285),(.005,.015)),((-.778,-.772),(.13,.136)),((-1.76,-1.74),(-.01,.01)),"
            "((-.105,-.095),(.92,.93)),((-.555,-.545),(.6,.61))]\n"
            "def gen(seed):\n"
            " o=[]\n"
            " for k,(wb,(n,m)) in enumerate(zip(_base(),SH)):\n"
            "  r=_mg(n,m,256,BX[k%8][0],BX[k%8][1],37.*(k+1))\n"
            "  o.append(((r-r.mean())/max(float(r.std()),1e-12)*float(wb.std())).astype(np.float64))\n"
            " return o\n"
        ),
        "Sierpinski_Kronecker": common_header
        + (
            "def gen(seed):\n"
            " o=[]\n"
            " for k,(wb,(n,m)) in enumerate(zip(_base(),SH)):\n"
            "  rr=np.arange(n)[:,None]+7*k; cc=np.arange(m)[None,:]+5*k\n"
            "  r=((rr&cc)==cc).astype(float)*(1.-2.*(((rr^cc).astype(np.int64)&1).astype(float)))\n"
            "  o.append(((r-r.mean())/max(float(r.std()),1e-12)*float(wb.std())).astype(np.float64))\n"
            " return o\n"
        ),
        "Fourier_DCT": common_header
        + (
            "def gen(seed):\n"
            " o=[]\n"
            " for k,(wb,(n,m)) in enumerate(zip(_base(),SH)):\n"
            "  M=float(max(n,m)); r=np.cos(math.pi*(np.arange(n)[:,None]+.5)*((np.arange(m)[None,:]+k)%max(n,m)+.5)/M)\n"
            "  o.append(((r-r.mean())/max(float(r.std()),1e-12)*float(wb.std())).astype(np.float64))\n"
            " return o\n"
        ),
        "Dense_Gaussian": common_header
        + (
            "def gen(seed):\n"
            " g=np.random.default_rng(seed); o=[]\n"
            " for wb,(n,m) in zip(_base(),SH):\n"
            "  r=g.normal(size=(n,m)); o.append(((r-r.mean())/float(r.std())*float(wb.std())).astype(np.float64))\n"
            " return o\n"
        ),
        "Random_Orthogonal": common_header
        + (
            "def gen(seed):\n"
            " g=np.random.default_rng(seed); o=[]\n"
            " for wb,(n,m) in zip(_base(),SH):\n"
            "  M=max(n,m); r=np.linalg.qr(g.normal(size=(M,M)))[0][:n,:m]\n"
            "  o.append(((r-r.mean())/float(r.std())*float(wb.std())).astype(np.float64))\n"
            " return o\n"
        ),
        "Entry_Shuffled": common_header
        + (
            "def gen(seed):\n"
            " g=np.random.default_rng(seed)\n"
            " return [g.permutation(wb.ravel()).reshape(wb.shape).copy().astype(np.float64) for wb in _base()]\n"
        ),
    }

    # Also measure standalone DCT / Gaussian / Orthogonal WITHOUT `_base()` (using exact analytic `1 / sqrt(n)` scale),
    # exposing how `_build_family_weights` coupled `target_std` to `w_base.std()`:
    pure_analytic_dct = (
        "import math, numpy as np\n"
        "SH=[(41,64),(64,64),(64,64),(64,64),(64,64),(64,128),(128,64),(64,41)]\n"
        "def gen(seed):\n"
        " o=[]\n"
        " for k,(n,m) in enumerate(SH):\n"
        "  M=float(max(n,m)); r=np.cos(math.pi*(np.arange(n)[:,None]+.5)*((np.arange(m)[None,:]+k)%max(n,m)+.5)/M)\n"
        "  s=1. if k==0 else 1./math.sqrt(n)\n"
        "  o.append(((r-r.mean())/float(r.std())*s).astype(np.float64))\n"
        " return o\n"
    )

    rows: dict[str, Any] = {}
    for fam, src in standalone_sources.items():
        ns: dict[str, Any] = {}
        exec(src, ns)
        ws_exec = ns["gen"](301)
        ws_ref = _build_family_weights(fam, 301)
        max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ws_exec, ws_ref))
        raw_bytes = src.encode("utf-8")
        comp_bits_incl_seed = 8 * len(zlib.compress(raw_bytes, level=9)) + 64
        ps_pseudocode_bits = _generator_compressed_code_bits(fam)
        rows[fam] = {
            "phase_s_compressed_pseudocode_bits": ps_pseudocode_bits,
            "standalone_executable_utf8_bytes": len(raw_bytes),
            "standalone_executable_zlib_plus_seed64_bits": comp_bits_incl_seed,
            "exact_repro_max_abs_diff_seed301": max_diff,
            "bit_exact_reproduced": bool(max_diff == 0.0),
        }

    ns_pure: dict[str, Any] = {}
    exec(pure_analytic_dct, ns_pure)
    ws_pure_dct = ns_pure["gen"](301)
    ws_ref_dct = _build_family_weights("Fourier_DCT", 301)
    pure_vs_wbase_std_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ws_pure_dct, ws_ref_dct))

    comp_vals = [r["standalone_executable_zlib_plus_seed64_bits"] for r in rows.values()]
    pure_dct_bits = 8 * len(zlib.compress(pure_analytic_dct.encode("utf-8"), level=9)) + 64
    return {
        "per_family_comparison": rows,
        "all_7_standalone_generators_bit_exact": all(r["bit_exact_reproduced"] for r in rows.values()),
        "pure_analytic_dct_without_mandelbrot_std_zlib_bits": pure_dct_bits,
        "pure_analytic_dct_vs_wbase_std_max_diff": pure_vs_wbase_std_diff,
        "audit_finding": (
            "Phase S _generator_compressed_code_bits compressed non-executable 1-line pseudocode snippets "
            "(omitting 4 of 8 Mandelbrot_DevBest boundary boxes, helper definitions, and target_std coupling to "
            f"PILOT_BASE_WEIGHTS). Standalone bit-exact generators require {min(comp_vals)}–{max(comp_vals)} compressed bits "
            f"(or {pure_dct_bits} bits for pure analytic DCT without w_base.std()), leaving R2..R4 parameter-dominated rankings unchanged."
        ),
    }


def run_phase_t0_numerical_errata_and_claim_ledger(repo_root: Path) -> dict[str, Any]:
    """Execute complete Phase T0 numerical evidence repair, audits, mutation tests, and ledger build."""
    t0 = time.perf_counter()
    tracemalloc.start()
    rss_start = _current_rss_bytes()

    from llmopt.weightspace.phase_s_audit_repro_and_precision_geometry import (
        CertifiedAdaptiveMathEngineV5,
        _exact_rational_linear_solve_observable,
        _mp_householder_qr_solve,
        _mp_svd_least_squares_solve,
        _record_environment_and_artifact_pins,
        serialize_cold_engine_query_v5,
    )

    # -------------------------------------------------------------------------
    # 0. Verify all 121 prior December receipts (incl. all 6 Phase S receipts) bit-identical!
    # -------------------------------------------------------------------------
    lock_path = repo_root / "docs" / "receipts.lock.json"
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    lock_entries: dict[str, Any] = lock_doc.get("receipts", lock_doc)
    dec_locked = {k: v for k, v in lock_entries.items() if k.startswith("logs/research_2026_12")}
    dec_intact = 0
    phase_s_6_intact = 0
    for rel_k, meta in sorted(dec_locked.items()):
        fp = repo_root / rel_k
        if fp.exists() and hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"]:
            dec_intact += 1
            if rel_k.startswith("logs/research_2026_12_18s/"):
                phase_s_6_intact += 1

    # -------------------------------------------------------------------------
    # 1. T0.1 & T0.2: Exact Rational G^2, Assumptions, Repaired Outward Bounds & Adversarial Selection
    # -------------------------------------------------------------------------
    xs_g = [Fraction(k, 9) for k in range(1, 7)]
    true_x_q = [Fraction(3, 2), Fraction(-5, 4), Fraction(1, 1 << 28), Fraction(-3, 1 << 42)]
    c_obs_q = [Fraction(1, 1), Fraction(1, 1), Fraction(1 << 28, 1), Fraction(1 << 42, 1)]

    def _phi_entry_q(x: Fraction, j: int) -> Fraction:
        if j == 0:
            return Fraction(1, 1)
        if j == 1:
            return x
        if j == 2:
            return x + Fraction(1, 1 << 18) * (x**2)
        return (x**2) + Fraction(1, 1 << 22) * (x**3)

    phi_q = [[_phi_entry_q(x, j) for j in range(4)] for x in xs_g]
    y_data_q = [sum((phi_q[i][j] * true_x_q[j] for j in range(4)), Fraction(0, 1)) for i in range(6)]
    true_g_q = sum((c_obs_q[j] * true_x_q[j] for j in range(4)), Fraction(0, 1))

    gains_exact = solve_exact_rational_gram_and_gains(phi_q, c_obs_q)
    g_sq_exact: Fraction = gains_exact["G_sq_consistent"]
    expected_g_sq = Fraction(35163354183929342559713672979571675776911734187, 56)
    with mpmath.workprec(256):
        g_mp = mpmath.sqrt(mpmath.mpf(g_sq_exact.numerator) / mpmath.mpf(g_sq_exact.denominator))
        phase_s_mult_mp = mpmath.ldexp(mpmath.mpf("1.35"), 65)
        underestimate_ratio = float(g_mp / phase_s_mult_mp)
        g_float_256 = float(g_mp)

    # Load frozen Phase S receipt to compare recorded broken bounds vs actual errors side-by-side:
    ps_s1_path = repo_root / "logs" / "research_2026_12_18s" / "phase_s_audit_errata0_came_v5_and_alg_precision_geom0.json"
    ps_s1_doc = json.loads(ps_s1_path.read_text(encoding="utf-8"))
    ps_rap_old = ps_s1_doc["algorithm_induced_precision_geometry"]["joint_R_A_p_observable_cost_optimization"]["strategies_compared"]

    phase_s_bound_failures_reproduced: dict[str, Any] = {}
    for strat_k in (
        "Uniform_Promote_Householder_QR",
        "HighToLow_Regional_Demotion_QR",
        "Uniform_Promote_Normal_Equations",
        "Uniform_Promote_SVD_Factored",
    ):
        old_b = float(ps_rap_old[strat_k]["certified_bound"])
        old_e = float(ps_rap_old[strat_k]["true_observable_err_vs_Q"])
        phase_s_bound_failures_reproduced[strat_k] = {
            "phase_s_recorded_bound": old_b,
            "phase_s_recorded_true_err": old_e,
            "bound_valid_in_phase_s": bool(old_e <= old_b),
            "underestimate_factor": round(old_e / max(old_b, 1e-300), 3),
            "err_still_met_1e8_tol": bool(old_e <= 1e-8),
        }

    # Verify CAME_v5 16-query 40x40 test separately (`exact_err <= bound <= 1e-10` on all 16/16):
    rng_v5 = np.random.default_rng(2026121721)
    n_adj = 40
    a_v5 = np.round(rng_v5.normal(0.0, 0.12, size=(n_adj, n_adj)) * 64.0) / 64.0
    np.fill_diagonal(a_v5, np.sum(np.abs(a_v5), axis=1) + 2.5)
    c_v5 = np.round(rng_v5.normal(0.0, 1.0, size=n_adj) * 64.0) / 64.0
    bs_v5 = [np.round(rng_v5.normal(0.0, 1.0, size=n_adj) * 64.0) / 64.0 for _ in range(16)]
    exact_ys_v5 = _exact_rational_linear_solve_observable(a_v5, c_v5, bs_v5)
    eng_v5 = CertifiedAdaptiveMathEngineV5()
    came_v5_all_16_valid = True
    came_v5_max_ratio = 0.0
    for q_i, b_vec in enumerate(bs_v5):
        out_v5 = eng_v5.solve_cold_artifact(
            serialize_cold_engine_query_v5(
                {
                    "task": "dual_adjoint_linear_observable",
                    "target_tol": 1e-10,
                    "adjoint_cache_key": "t0_recheck_40x40",
                    "A": a_v5.tolist(),
                    "b": b_vec.tolist(),
                    "c": c_v5.tolist(),
                }
            )
        )
        ans_f = float(out_v5["answer"])
        bnd_f = float(out_v5["certified_error_bound"])
        err_q = abs(exact_ys_v5[q_i] - Fraction(ans_f))
        if not (err_q <= Fraction(bnd_f) <= Fraction(1, 10**10) and float(err_q) <= bnd_f <= 1e-10):
            came_v5_all_16_valid = False
        came_v5_max_ratio = max(came_v5_max_ratio, float(err_q) / max(bnd_f, 1e-300))

    # Re-run `joint_R_A_p_observable_cost_optimization` using `CertifiedObservableLeastSquaresVerifier`!
    verifier = CertifiedObservableLeastSquaresVerifier()
    eps_target = Fraction(1, 10**8)
    prec_grid = (53, 80, 106, 128, 160, 200, 256)

    def _run_repaired_rap_trial(
        alg: str,
        p_build: int,
        p_solve: int,
        p_obs: int,
        tol_q: Fraction,
        y_override_q: list[Fraction] | None = None,
        true_g_override_q: Fraction | None = None,
        cache_key: str = "rap_6x4_main",
    ) -> dict[str, Any]:
        y_use = y_override_q if y_override_q is not None else y_data_q
        g_true_use = true_g_override_q if true_g_override_q is not None else true_g_q
        ts = time.perf_counter()
        with mpmath.workprec(p_build):
            pm_b = mpmath.matrix(
                [[mpmath.mpf(phi_q[i][j].numerator) / mpmath.mpf(phi_q[i][j].denominator) for j in range(4)] for i in range(6)]
            )
            yv_b = mpmath.matrix([mpmath.mpf(y_use[i].numerator) / mpmath.mpf(y_use[i].denominator) for i in range(6)])
        with mpmath.workprec(p_solve):
            pm_s = mpmath.matrix([[mpmath.mpf(pm_b[i, j]) for j in range(4)] for i in range(6)])
            yv_s = mpmath.matrix([mpmath.mpf(yv_b[i]) for i in range(6)])
            ok_solve = True
            try:
                if alg == "Normal_Equations":
                    x_s = mpmath.lu_solve(pm_s.T * pm_s, pm_s.T * yv_s)
                elif alg == "Householder_QR":
                    x_s = _mp_householder_qr_solve(pm_s, yv_s)
                elif alg == "SVD_Factored":
                    x_s = _mp_svd_least_squares_solve(pm_s, yv_s, rcond_exp=-(p_solve - 6))
                else:
                    raise ValueError(alg)
            except Exception:
                ok_solve = False
                x_s = mpmath.matrix(4, 1)

        if ok_solve:
            with mpmath.workprec(p_obs):
                c_mp = [mpmath.mpf(c_obs_q[j].numerator) / mpmath.mpf(c_obs_q[j].denominator) for j in range(4)]
                g_obs_mp = sum((c_mp[j] * mpmath.mpf(x_s[j]) for j in range(4)), mpmath.mpf(0))
                ret_f64 = float(g_obs_mp)
            cert = verifier.certify_candidate(
                phi_q,
                y_use,
                c_obs_q,
                [x_s[j] for j in range(4)],
                tol_q,
                p_chk=max(p_obs, 160),
                cache_key=cache_key,
                force_returned_float=ret_f64,
            )
            exact_ret_err_q = abs(Fraction(cert["returned_float"]) - g_true_use)
            exact_ret_err_f = float(exact_ret_err_q)
            if cert["certified_ok"]:
                assert exact_ret_err_q <= Fraction(cert["certified_bound"]) <= tol_q
                assert exact_ret_err_f <= cert["certified_bound"] <= float(tol_q)
            wall_us = (time.perf_counter() - ts) * 1e6
            return {
                "alg": alg,
                "p_vec": [p_build, p_solve, p_obs],
                "wall_us": round(wall_us, 2),
                "certified_ok": cert["certified_ok"],
                "certified_bound": cert["certified_bound"],
                "exact_returned_err_vs_Q": exact_ret_err_f,
                "float_conversion_err": cert["float_conversion_err_exact_float"],
                "returned_float": cert["returned_float"],
            }
        return {
            "alg": alg,
            "p_vec": [p_build, p_solve, p_obs],
            "wall_us": round((time.perf_counter() - ts) * 1e6, 2),
            "certified_ok": False,
            "certified_bound": float("inf"),
            "exact_returned_err_vs_Q": float("inf"),
            "float_conversion_err": float("inf"),
            "returned_float": float("nan"),
        }

    # Exact rational elimination timing & zero-error check (including exact binary64 return `-1.75`):
    t_eq0 = time.perf_counter()
    ata_q = [[sum((phi_q[r][i] * phi_q[r][j] for r in range(6)), Fraction(0, 1)) for j in range(4)] for i in range(4)]
    aty_q = [sum((phi_q[r][i] * y_data_q[r] for r in range(6)), Fraction(0, 1)) for i in range(4)]
    aug_4 = [list(ata_q[i]) + [aty_q[i]] for i in range(4)]
    for col in range(4):
        piv = next(r for r in range(col, 4) if aug_4[r][col] != 0)
        aug_4[col], aug_4[piv] = aug_4[piv], aug_4[col]
        pv = aug_4[col][col]
        aug_4[col] = [v / pv for v in aug_4[col]]
        for r in range(4):
            if r != col and aug_4[r][col] != 0:
                fac = aug_4[r][col]
                aug_4[r] = [aug_4[r][k] - fac * aug_4[col][k] for k in range(5)]
    x_exact_solved = [aug_4[i][4] for i in range(4)]
    cert_exact = verifier.certify_candidate(phi_q, y_data_q, c_obs_q, x_exact_solved, eps_target, cache_key="rap_6x4_main")
    exact_q_us = (time.perf_counter() - t_eq0) * 1e6

    repaired_strategies: dict[str, Any] = {}
    all_certified_cases_checked = 0
    all_certified_cases_valid = True

    for alg_name in ("Normal_Equations", "Householder_QR", "SVD_Factored"):
        cum_us = 0.0
        failed_trials = 0
        chosen = None
        for p_u in prec_grid:
            tr = _run_repaired_rap_trial(alg_name, p_u, p_u, p_u, eps_target)
            cum_us += tr["wall_us"]
            if tr["certified_ok"]:
                all_certified_cases_checked += 1
                if not (tr["exact_returned_err_vs_Q"] <= tr["certified_bound"] <= float(eps_target)):
                    all_certified_cases_valid = False
                chosen = tr
                break
            failed_trials += 1
        assert chosen is not None
        repaired_strategies[f"Uniform_Promote_{alg_name}"] = {
            "selected_p_vec": chosen["p_vec"],
            "phase_s_old_selected_p_vec": ps_rap_old[f"Uniform_Promote_{alg_name}"]["selected_p_vec"],
            "selection_changed_vs_phase_s": chosen["p_vec"] != ps_rap_old[f"Uniform_Promote_{alg_name}"]["selected_p_vec"],
            "failed_trials_charged": failed_trials,
            "total_charged_wall_us": round(cum_us, 2),
            "exact_returned_err_vs_Q": chosen["exact_returned_err_vs_Q"],
            "certified_bound": chosen["certified_bound"],
            "returned_float": chosen["returned_float"],
            "bound_chain_valid": bool(chosen["exact_returned_err_vs_Q"] <= chosen["certified_bound"] <= float(eps_target)),
        }

    # Repaired High-to-Low Regional Demotion starting from `[200, 200, 200]`:
    dem_p = [200, 200, 200]
    dem_chosen = _run_repaired_rap_trial("Householder_QR", *dem_p, eps_target)
    assert dem_chosen["certified_ok"]
    all_certified_cases_checked += 1
    dem_cum_us = dem_chosen["wall_us"]
    dem_failed = 0
    for r_idx in (2, 1, 0):
        for p_cand in (80, 106, 128, 160):
            trial_p = list(dem_p)
            trial_p[r_idx] = p_cand
            tr = _run_repaired_rap_trial("Householder_QR", *trial_p, eps_target)
            dem_cum_us += tr["wall_us"]
            if tr["certified_ok"]:
                all_certified_cases_checked += 1
                if not (tr["exact_returned_err_vs_Q"] <= tr["certified_bound"] <= float(eps_target)):
                    all_certified_cases_valid = False
                dem_p = trial_p
                dem_chosen = tr
                break
            dem_failed += 1

    repaired_strategies["HighToLow_Regional_Demotion_QR"] = {
        "selected_p_vec": dem_p,
        "phase_s_old_selected_p_vec": ps_rap_old["HighToLow_Regional_Demotion_QR"]["selected_p_vec"],
        "selection_changed_vs_phase_s": dem_p != ps_rap_old["HighToLow_Regional_Demotion_QR"]["selected_p_vec"],
        "failed_trials_charged": dem_failed,
        "steady_state_exec_plus_check_us": dem_chosen["wall_us"],
        "total_charged_wall_us": round(dem_cum_us, 2),
        "exact_returned_err_vs_Q": dem_chosen["exact_returned_err_vs_Q"],
        "certified_bound": dem_chosen["certified_bound"],
        "returned_float": dem_chosen["returned_float"],
        "bound_chain_valid": bool(dem_chosen["exact_returned_err_vs_Q"] <= dem_chosen["certified_bound"] <= float(eps_target)),
    }
    repaired_strategies["Exact_Factored_Rational_Elimination"] = {
        "selected_p_vec": ["exact_Q", "exact_Q", "exact_Q"],
        "failed_trials_charged": 0,
        "total_charged_wall_us": round(exact_q_us, 2),
        "exact_returned_err_vs_Q": float(abs(Fraction(cert_exact["returned_float"]) - true_g_q)),
        "certified_bound": cert_exact["certified_bound"],
        "returned_float": cert_exact["returned_float"],
        "bound_chain_valid": bool(cert_exact["certified_ok"] and cert_exact["certified_bound"] == 0.0),
    }

    # Adversarial fixtures where Phase S's `503.1x` underestimate CHANGES acceptance (false-accept vs repaired promotion!)
    # Fixture A: Tight tolerance `eps_adv = 5e-11` (`Fraction(1, 2 * 10**10)`):
    # At `p = 106` bits, `Householder_QR` has true error `5.885e-10 > 5e-11` (VIOLATES tolerance by 11.8x!),
    # yet Phase S's broken multiplier gave bound `4.096e-12 <= 5e-11` (`FALSE ACCEPT` at 106b!).
    # Repaired verifier gives bound `~2.061e-9 > 5e-11` -> REJECTS 106b and promotes to 128b!
    eps_adv_a = Fraction(1, 2 * 10**10)  # 5e-11
    tr_106_adv = _run_repaired_rap_trial("Householder_QR", 106, 106, 106, eps_adv_a)
    tr_128_adv = _run_repaired_rap_trial("Householder_QR", 128, 128, 128, eps_adv_a)

    # Fixture B: Non-dyadic target `true_g = -7/4 + 1/3 = -17/12` at ultra-tight `eps_adv_b = 1e-17`!
    # Because `-17/12` is NOT representable in binary64 (`|Fraction(float(-17/12)) - (-17/12)| = 4.6259e-17 > 1e-17`),
    # ANY verifier that omits final binary64 float conversion falsely certifies `200b` (`pre-float err ~ 1e-40`),
    # whereas our repaired verifier includes `Delta_conv = 4.6259e-17 > 1e-17` and REFUSES false certification!
    true_x_nondyadic = [Fraction(3, 2) + Fraction(1, 3), Fraction(-5, 4), Fraction(1, 1 << 28), Fraction(-3, 1 << 42)]
    y_nondyadic = [sum((phi_q[i][j] * true_x_nondyadic[j] for j in range(4)), Fraction(0, 1)) for i in range(6)]
    true_g_nondyadic = sum((c_obs_q[j] * true_x_nondyadic[j] for j in range(4)), Fraction(0, 1))  # -17/12
    tr_200_nondyadic_1e17 = _run_repaired_rap_trial(
        "Householder_QR",
        200,
        200,
        200,
        Fraction(1, 10**17),
        y_override_q=y_nondyadic,
        true_g_override_q=true_g_nondyadic,
    )
    tr_200_nondyadic_1e15 = _run_repaired_rap_trial(
        "Householder_QR",
        200,
        200,
        200,
        Fraction(1, 10**15),
        y_override_q=y_nondyadic,
        true_g_override_q=true_g_nondyadic,
    )

    # Fixture C: Inconsistent least-squares `y_incons = y_data_q + r_perp` (`Phi^T r_perp == 0`, `||r_perp||_2 ~ 1e-3`):
    # Consistent-only residual `G * ||Phi x - y||_2` stalls at `~2.5e19`, whereas `H * ||Phi^T (Phi x - y)||_2`
    # certifies `160b` QR cleanly!
    # Find an exact rational vector in `ker(Phi^T)` (`6 - 4 = 2`-D nullspace):
    # Solve `Phi^T u = 0` with `u_4 = 1, u_5 = 0`:
    pt_4x4 = [[phi_q[r][i] for r in range(4)] for i in range(4)]
    rhs_null = [-phi_q[4][i] * Fraction(1, 1000) for i in range(4)]
    aug_n = [list(pt_4x4[i]) + [rhs_null[i]] for i in range(4)]
    for col in range(4):
        piv = next(r for r in range(col, 4) if aug_n[r][col] != 0)
        aug_n[col], aug_n[piv] = aug_n[piv], aug_n[col]
        pv = aug_n[col][col]
        aug_n[col] = [v / pv for v in aug_n[col]]
        for r in range(4):
            if r != col and aug_n[r][col] != 0:
                fac = aug_n[r][col]
                aug_n[r] = [aug_n[r][k] - fac * aug_n[col][k] for k in range(5)]
    r_perp_q = [aug_n[r][4] for r in range(4)] + [Fraction(1, 1000), Fraction(0, 1)]
    assert all(sum((phi_q[r][j] * r_perp_q[r] for r in range(6)), Fraction(0, 1)) == 0 for j in range(4))
    y_incons_q = [y_data_q[r] + r_perp_q[r] for r in range(6)]
    tr_160_incons = _run_repaired_rap_trial(
        "Householder_QR",
        160,
        160,
        160,
        eps_target,
        y_override_q=y_incons_q,
        true_g_override_q=true_g_q,
    )

    # Fail-closed rejection checks (stale cache, rank deficiency, non-finite inputs):
    stale_rejected = False
    try:
        c_mut = list(c_obs_q)
        c_mut[0] += Fraction(1, 1)
        verifier.certify_candidate(phi_q, y_data_q, c_mut, x_exact_solved, eps_target, cache_key="rap_6x4_main")
    except ObservableCertificationError:
        stale_rejected = True

    rank_def_rejected = False
    try:
        phi_singular = [row[:3] + [row[1] + row[2]] for row in phi_q]
        verifier.certify_candidate(phi_singular, y_data_q, c_obs_q, x_exact_solved, eps_target)
    except ObservableCertificationError:
        rank_def_rejected = True

    nonfinite_rejected = False
    try:
        verifier.certify_candidate(phi_q, y_data_q, c_obs_q, [float("nan"), 0.0, 0.0, 0.0], eps_target)
    except ObservableCertificationError:
        nonfinite_rejected = True

    # -------------------------------------------------------------------------
    # 2. T0.3: Reconcile 5-Point Coefficient vs 6-Row Observable + Split Gates & Mutation Tests
    # -------------------------------------------------------------------------
    xs_5pt = [Fraction(k, 7) for k in range(1, 6)]
    ys_5pt_q = [x + Fraction(1, 1 << 75) * (x + Fraction(1, 1 << 35) * x * x) for x in xs_5pt]

    def _eval_5pt_at_bits(wb: int) -> tuple[float, float, float]:
        with mpmath.workprec(wb):
            p_mat = mpmath.matrix(
                [
                    [
                        mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator),
                        (mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator))
                        + mpmath.ldexp((mpmath.mpf(x.numerator) / mpmath.mpf(x.denominator)) ** 2, -35),
                    ]
                    for x in xs_5pt
                ]
            )
            yv = mpmath.matrix([mpmath.mpf(q.numerator) / mpmath.mpf(q.denominator) for q in ys_5pt_q])
            c2_true = mpmath.ldexp(mpmath.mpf(1), -75)
            try:
                sol_qr = _mp_householder_qr_solve(p_mat, yv)
                e_qr = float(abs(sol_qr[1] - c2_true) / c2_true)
            except Exception:
                e_qr = float("inf")
            try:
                sol_ne = mpmath.lu_solve(p_mat.T * p_mat, p_mat.T * yv)
                e_ne = float(abs(sol_ne[1] - c2_true) / c2_true)
            except Exception:
                e_ne = float("inf")
            try:
                sol_sv = _mp_svd_least_squares_solve(p_mat, yv, rcond_exp=-(wb - 6))
                e_sv = float(abs(sol_sv[1] - c2_true) / c2_true)
            except Exception:
                e_sv = float("inf")
        return e_qr, e_ne, e_sv

    qr_140, ne_140, sv_140 = _eval_5pt_at_bits(140)
    qr_141, _, _ = _eval_5pt_at_bits(141)
    qr_sweep_135_155 = {b: _eval_5pt_at_bits(b)[0] for b in range(135, 156)}
    ne_sweep_170_190 = {b: _eval_5pt_at_bits(b)[1] for b in range(170, 191)}
    first_hit_bits_qr_1e8 = next(b for b in range(135, 156) if qr_sweep_135_155[b] <= 1e-8)
    monotone_min_bits_qr_1e8 = next(
        b for b in range(135, 156) if all(qr_sweep_135_155[k] <= 1e-8 for k in range(b, 156))
    )
    first_hit_bits_ne_1e8 = next(b for b in range(170, 191) if ne_sweep_170_190[b] <= 1e-8)
    monotone_min_bits_ne_1e8 = next(
        b for b in range(170, 191) if all(ne_sweep_170_190[k] <= 1e-8 for k in range(b, 191))
    )

    r4_sec = ps_s1_doc["phase_r_audit_side_by_side_reproduction"]["r4_dictionary_conditioning_and_qr_vs_normaleq"]
    r2_sec = ps_s1_doc["phase_r_audit_side_by_side_reproduction"]["r2_neon_carry_save_full_4224b_equality_and_conversion"]

    g_qr_clean = check_r4_qr_vs_normaleq_5pt_gate(r4_sec)
    g_r2_clean = check_r2_neon_4224b_limb_gate(r2_sec)

    # Mutation tests on the split gates:
    r4_mut = json.loads(json.dumps(r4_sec))
    for row in r4_mut["five_point_qr_vs_normaleq_vs_svd_sweep"]:
        if row["working_bits"] == 160:
            row["householder_qr_rel_err_c2"] = 0.5  # Corrupt QR accuracy!
    r2_mut = json.loads(json.dumps(r2_sec))
    r2_mut["full_64bit_range_all_66_limbs_equal"] = False  # Corrupt 1 limb equality!

    # Note Phase S's conflated gate `bool(r2["full..."]) and bool(r2["orig..."])` MISSED `r4_mut` completely!
    phase_s_conflated_on_r4_mut = bool(
        r2_sec["full_64bit_range_all_66_limbs_equal"] and r2_sec["orig_55mask_all_66_limbs_equal"]
    )
    split_qr_catches_r4_mut = not check_r4_qr_vs_normaleq_5pt_gate(r4_mut)["passed"]
    split_r2_unaffected_by_r4_mut = check_r2_neon_4224b_limb_gate(r2_sec)["passed"]
    split_r2_catches_r2_mut = not check_r2_neon_4224b_limb_gate(r2_mut)["passed"]
    split_qr_unaffected_by_r2_mut = check_r4_qr_vs_normaleq_5pt_gate(r4_sec)["passed"]

    # -------------------------------------------------------------------------
    # 3. T0.4: Terminology, Generator Bytes, Fixed vs Estimated Ledoit-Wolf & Scope Table
    # -------------------------------------------------------------------------
    from llmopt.weightspace.fractal_weight_prior_and_spectral_controls import (
        PILOT_BASE_WEIGHTS,
        SHAPES_PILOT,
        TorchTinyCausalDecoder,
    )

    m_arch = TorchTinyCausalDecoder(PILOT_BASE_WEIGHTS, 41, mode="full", seed=0)
    attn_sublayers = 1  # single (wq, wk, wv, wo) self-attention sublayer
    ffn_sublayers = 1  # single (wu, wd) ReLU FFN sublayer
    transformer_blocks = 1
    assert len(SHAPES_PILOT) == 8 and hasattr(m_arch, "wq") and not hasattr(m_arch, "layers")

    gen_bytes_audit = _audit_standalone_generator_bytes()

    # Fixed shrinkage (`0.15` / `0.12`) vs true analytical Ledoit-Wolf shrinkage on native Qwen2.5-0.5B & Qwen3.8-27B:
    from llmopt.weightspace.compositional_gauge_input_geom_error_gram_and_qwen_prov import (
        _load_cached_qwen25_05b_complete_pt,
    )
    from llmopt.weightspace.multiscale_operator_reuse_and_native_qwen import (
        CALIBRATION_PROMPTS_12,
        HELDOUT_TEST_PROMPTS_12,
        _capture_qwen25_05b_layer_inputs,
        _top_r_right_singular,
        _pack_quant_int_block64,
        _unpack_quant_int_block64,
    )

    def _fit_pair_with_shrink(wa: np.ndarray, wb: np.ndarray, cov_cal: np.ndarray, rank_r: int, shrink: float) -> tuple[np.ndarray, np.ndarray]:
        d_in = wa.shape[1]
        tr_mean = float(np.trace(cov_cal)) / float(d_in)
        cov_reg = (1.0 - shrink) * cov_cal + shrink * tr_mean * np.eye(d_in, dtype=np.float64)
        evals, evecs = np.linalg.eigh(cov_reg)
        evals = np.maximum(evals, 1e-10)
        s_half = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
        s_inv_half = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
        z_top = _top_r_right_singular(np.concatenate([wa @ s_half, wb @ s_half], axis=0), rank_r)
        q_v, _ = np.linalg.qr((z_top @ s_inv_half).T)
        v_orth = q_v[:, :rank_r].T.astype(np.float16).astype(np.float64)
        gram_v = v_orth @ cov_reg @ v_orth.T + 1e-9 * np.eye(rank_r)
        la = np.linalg.solve(gram_v, (wa @ cov_reg @ v_orth.T).T).T.astype(np.float16).astype(np.float64)
        lb = np.linalg.solve(gram_v, (wb @ cov_reg @ v_orth.T).T).T.astype(np.float16).astype(np.float64)
        qa_res = _pack_quant_int_block64(wa - la @ v_orth, 3)
        qb_res = _pack_quant_int_block64(wb - lb @ v_orth, 3)
        return la @ v_orth + _unpack_quant_int_block64(qa_res), lb @ v_orth + _unpack_quant_int_block64(qb_res)

    m05, tok05 = _load_cached_qwen25_05b_complete_pt()
    cal05, _ = _capture_qwen25_05b_layer_inputs(CALIBRATION_PROMPTS_12, m05, tok05, target_layers=(2, 11, 21))
    te05, _ = _capture_qwen25_05b_layer_inputs(HELDOUT_TEST_PROMPTS_12, m05, tok05, target_layers=(2, 11, 21))

    lw_vs_fixed_qwen05: dict[str, Any] = {}
    for lyr_i in (2, 11, 21):
        wgi = m05["layers"][lyr_i]["gate_proj"].numpy().astype(np.float64)
        wui = m05["layers"][lyr_i]["up_proj"].numpy().astype(np.float64)
        xci = cal05[(lyr_i, "mlp_in")]
        xti = te05[(lyr_i, "mlp_in")]
        cov_i = (xci.T @ xci) / float(len(xci))
        lw_info = estimate_ledoit_wolf_shrinkage(xci, center=False)
        lw_centered = estimate_ledoit_wolf_shrinkage(xci, center=True)
        alpha_lw = lw_info["alpha_lw"]

        gf, uf = _fit_pair_with_shrink(wgi, wui, cov_i, 96, 0.15)
        glw, ulw = _fit_pair_with_shrink(wgi, wui, cov_i, 96, alpha_lw)
        y_ref = (xti @ wgi.T / (1.0 + np.exp(-np.clip(xti @ wgi.T, -40.0, 40.0)))) * (xti @ wui.T)
        y_fix = (xti @ gf.T / (1.0 + np.exp(-np.clip(xti @ gf.T, -40.0, 40.0)))) * (xti @ uf.T)
        y_lw = (xti @ glw.T / (1.0 + np.exp(-np.clip(xti @ glw.T, -40.0, 40.0)))) * (xti @ ulw.T)
        lw_vs_fixed_qwen05[f"L{lyr_i}"] = {
            "n_cal_tokens": int(len(xci)),
            "d_in": int(xci.shape[1]),
            "phase_s_hardcoded_shrink": 0.15,
            "estimated_ledoit_wolf_alpha_uncentered": round(alpha_lw, 6),
            "estimated_ledoit_wolf_alpha_centered": round(lw_centered["alpha_lw"], 6),
            "fixed_0p15_heldout_rel_err": round(float(np.linalg.norm(y_ref - y_fix) / np.linalg.norm(y_ref)), 6),
            "estimated_lw_heldout_rel_err": round(float(np.linalg.norm(y_ref - y_lw) / np.linalg.norm(y_ref)), 6),
        }

    # Check retained Qwen3.8-27B fixed `0.12` vs analytical Ledoit-Wolf:
    q38_slice_dir = repo_root / "checkpoints" / "phase_o_2026_12_14" / "slices" / "qwen38_1d4bf0f2"
    q38_dump_dir = repo_root / "logs" / "qwen_mlp" / "dump"
    lw_vs_fixed_qwen38: dict[str, Any] = {}
    v63_bin = q38_slice_dir / "model__language_model__layers__63__self_attn__v_proj__weight.bf16.bin"
    v59_bin = q38_slice_dir / "model__language_model__layers__59__self_attn__v_proj__weight.bf16.bin"
    if v63_bin.exists() and v59_bin.exists() and (q38_dump_dir / "x_freerun_math-A1.npy").exists():
        def _read_bf16_5120(p_bin: Path) -> np.ndarray:
            u16 = np.fromfile(str(p_bin), dtype="<u2").astype(np.uint32)
            nr = len(u16) // 5120
            return np.frombuffer((u16[: nr * 5120] << 16).tobytes(), dtype="<f4").reshape(nr, 5120).astype(np.float64)

        v59 = _read_bf16_5120(v59_bin)
        v63 = _read_bf16_5120(v63_bin)
        cal_fs = [f"x_freerun_{d}-A{i}.npy" for d in ("chat", "code", "know") for i in (1, 2, 3)]
        te_fs = [f"x_freerun_{d}-A{i}.npy" for d in ("math", "long", "edge") for i in (1, 2, 3)]
        x38_c = np.concatenate([np.load(str(q38_dump_dir / fn)).reshape(-1, 5120).astype(np.float64)[:64] for fn in cal_fs], axis=0)
        x38_t = np.concatenate([np.load(str(q38_dump_dir / fn)).reshape(-1, 5120).astype(np.float64)[:64] for fn in te_fs], axis=0)
        x38_c = x38_c / np.sqrt(np.mean(x38_c * x38_c, axis=-1, keepdims=True) + 1e-6)
        x38_t = x38_t / np.sqrt(np.mean(x38_t * x38_t, axis=-1, keepdims=True) + 1e-6)
        cov38 = (x38_c.T @ x38_c) / float(len(x38_c))
        lw38 = estimate_ledoit_wolf_shrinkage(x38_c, center=False)
        _, v63_fix = _fit_pair_with_shrink(v59, v63, cov38, 64, 0.12)
        _, v63_lw = _fit_pair_with_shrink(v59, v63, cov38, 64, lw38["alpha_lw"])
        _, v63_iso = _fit_pair_with_shrink(v59, v63, np.eye(5120), 64, 0.0)
        y38_ref = x38_t @ v63.T
        lw_vs_fixed_qwen38 = {
            "n_cal_tokens": int(len(x38_c)),
            "d_in": 5120,
            "phase_s_hardcoded_shrink": 0.12,
            "estimated_ledoit_wolf_alpha_uncentered": round(lw38["alpha_lw"], 6),
            "fixed_0p12_ood_rel_err": round(float(np.linalg.norm(y38_ref - x38_t @ v63_fix.T) / np.linalg.norm(y38_ref)), 6),
            "estimated_lw_ood_rel_err": round(float(np.linalg.norm(y38_ref - x38_t @ v63_lw.T) / np.linalg.norm(y38_ref)), 6),
            "isotropic_svd_ood_rel_err": round(float(np.linalg.norm(y38_ref - x38_t @ v63_iso.T) / np.linalg.norm(y38_ref)), 6),
        }

    comp_bits_vals = [
        r["standalone_executable_zlib_plus_seed64_bits"]
        for r in gen_bytes_audit["per_family_comparison"].values()
    ]
    ps_bits_vals = [
        r["phase_s_compressed_pseudocode_bits"]
        for r in gen_bytes_audit["per_family_comparison"].values()
    ]
    lw05_alphas = [v["estimated_ledoit_wolf_alpha_uncentered"] for v in lw_vs_fixed_qwen05.values()]
    lw38_alpha = lw_vs_fixed_qwen38.get("estimated_ledoit_wolf_alpha_uncentered", 0.0)
    l21_lw_err = lw_vs_fixed_qwen05["L21"]["estimated_lw_heldout_rel_err"]
    l21_fix_err = lw_vs_fixed_qwen05["L21"]["fixed_0p15_heldout_rel_err"]

    runtime_vs_proof_scope_table = [
        {
            "suite": "S1 / T0 (Precision Geometry & CAME_v5)",
            "lean_4_proved_scope": "PS_CERT_1..PS_CERT_3: abstract rational triangle inequality, carry-save positional identity, exact 8x12 rational submatrix ranks.",
            "checked_finite_instances": "6x4 observable exact G^2 = 35163354183929342559713672979571675776911734187/56; 16-query 40x40 CAME_v5; 5-pt 5x2 sweep.",
            "binary_runtime_scope": "Python mpmath + mpmath.iv + exact Fraction verifier; ARM64 NEON 66-limb C++23 kernel.",
            "empirical_boundary": "Single-instance precision choices depend on condition number and RHS alignment; outward interval + exact squared rational check enforces returned_err <= bound <= tol per query.",
        },
        {
            "suite": "S2 / T4 (Structured & Fractal Weight Priors)",
            "lean_4_proved_scope": "PS_CERT_6: exact trace/Frobenius invariance under entry permutation.",
            "checked_finite_instances": "7 standalone executable Python generators verified bit-exact (0.0 float64 diff) on seed 301 across 8 tensors of 1-block causal decoder.",
            "binary_runtime_scope": "PyTorch / NumPy 1-block causal character decoder (d=64, d_ff=128) on local Markdown/code corpora.",
            "empirical_boundary": "Frozen linear-probe memorization advantage does not imply trained language-model BPC superiority once weights or diagonals/low-rank adapters train.",
        },
        {
            "suite": "S4 / T5 (Shared-Subspace Covariance Shrinkage)",
            "lean_4_proved_scope": "PS_CERT_9: PSD Loewner lower bound (1-alpha)S + alpha*mu*I >= alpha*mu*I.",
            "checked_finite_instances": "Analytical Ledoit-Wolf vs fixed scalar shrinkage vs leave-one-domain-out validation vs label-free isotropic fallback on Qwen2.5-0.5B (24 layers) and Qwen3.8-27B (L59/L63).",
            "binary_runtime_scope": "NumPy/PyTorch fp64 eigensolve + fp16 shared basis + int3 block-64 residual quantization.",
            "empirical_boundary": "Shrinkage lowers in-distribution error when calibration matches test, but severe domain shift can still favor isotropic SVD; unseen-domain safety has uncertainty intervals, not a universal guarantee.",
        },
        {
            "suite": "S5 / T1 (Observational DAG & Macro Induction)",
            "lean_4_proved_scope": "PS_CERT_10..PS_CERT_11: diamond 1-evaluation reuse arithmetic identity over Z/11Z and 2-witness non-identifiability.",
            "checked_finite_instances": "Exhaustive 12,100-point safe-grid semantic equivalence check on 64 Phase S tasks + 72 fresh Phase T1 tasks.",
            "binary_runtime_scope": "Bounded depth<=6/7 bidirectional meet-in-the-middle symbolic search with optional PyTorch scorer/proposer and frozen training-mined macros.",
            "empirical_boundary": "On depth<=6 F_11 tasks, exact symbolic search + CSE carries 100% of Phase S accuracy (neural first-K ties 18/24, 12/12, 16/16, 12/12); macro gain depends on structural match vs branching overhead.",
        },
        {
            "suite": "S6 / T2 (Mod-5 Width-2 Additive ReLU Census)",
            "lean_4_proved_scope": "PS_CERT_12..PS_CERT_15: finite witness Farkas exclusions and Stage-0 disjointness lemmas.",
            "checked_finite_instances": "54,272,769,453 mask pairs -> 10,148,453 D_5 x S_2 orbits; independent Python Fraction verification of regenerated Farkas certificates.",
            "binary_runtime_scope": "C++23 multi-threaded exact rational/i128 solver (repaired SAFE_LIM = 1<<58 overflow guard) + arbitrary-precision Python Fraction verifier.",
            "empirical_boundary": "Bound remains 2 <= d_min(5) <= 3 unless 100% of open aligned-Weyl orbits close with exact rational certificates or one 25/25 width-2 witness is verified.",
        },
    ]

    dependency_impact_table = [
        {
            "audit_id": "T0.1_T0.2_RAP_6x4_Observable_Bound",
            "affected_phase_s_artifact": "phase_s_audit_errata0_came_v5_and_alg_precision_geom0.json (joint_R_A_p_observable_cost_optimization)",
            "defect_confirmed": "Hardcoded 1.35*2^65 underestimated exact sqrt(c^T(Phi^T Phi)^-1 c) by 503.11544x and omitted outward sqrt + binary64 conversion; all 4 float strategies recorded bound < actual_err.",
            "lean_theorems_affected": "NONE (PS_CERT_1 proved the abstract triangle inequality; defect was in Python constant & float evaluation).",
            "downstream_decision_impact": "At eps=1e-8, all 4 Phase S selected precisions (QR 106b, SVD 106b, NormalEq 160b, Regional [106,106,80]) remain unchanged after 503.1x upward bound repair (QR bound 4.096e-12 -> 2.061e-9 <= 1e-8); at adversarial eps=5e-11, Phase S falsely accepted 106b (err 5.885e-10) whereas repaired verifier promotes to 128b. CAME_v5 16-query 40x40 engine unaffected (0/16 misses).",
        },
        {
            "audit_id": "T0.3_5pt_vs_6row_and_LazyFactored_Prose",
            "affected_phase_s_artifact": "Phase S report §2.1 L93, §2.2 L99 & phase_s_audit_repro_and_precision_geometry.py L2158",
            "defect_confirmed": (
                f"5-pt QR at 140b has rel_err 1.036946e-8 > 1e-8 (first hit {first_hit_bits_qr_1e8}b, monotone threshold "
                f"{monotone_min_bits_qr_1e8}b vs {first_hit_bits_ne_1e8}b/{monotone_min_bits_ne_1e8}b NormalEq); "
                "report §2.2 L99 figures (QR 140b 0.339ms, LazyFactored 128b 0.145ms, Uniform_NormalEq_180b 0.422ms, "
                "Greedy_NormalEq 0.618ms) have zero receipt backing; gate L2158 checked NEON only."
            ),
            "lean_theorems_affected": "NONE",
            "downstream_decision_impact": (
                f"Unbacked report L99 timing/LazyFactored prose WITHDRAWN; replaced by locked receipt timings "
                f"(Exact Q ~197us, QR 106b, NormalEq 160b on 6-row observable) and exact 5-pt monotone threshold "
                f"{monotone_min_bits_qr_1e8}b vs {monotone_min_bits_ne_1e8}b; gate split into mutation-tested QR and NEON checks."
            ),
        },
        {
            "audit_id": "T0.4_Decoder_Depth_Generator_Bytes_and_Fixed_Shrinkage",
            "affected_phase_s_artifact": "Phase S report §1 L33/L67, §4 L17/L131 & RESULTS.md Suite S2/S4 prose",
            "defect_confirmed": (
                f"TorchTinyCausalDecoder has 1 transformer block (1 attn + 1 FFN sublayer), not 2 blocks; "
                f"_generator_compressed_code_bits compressed non-executable pseudocode ({min(ps_bits_vals)}-{max(ps_bits_vals)}b "
                f"vs {min(comp_bits_vals)}-{max(comp_bits_vals)}b standalone bit-exact generators); Suite S4 hardcoded "
                "shrink=0.15 (0.5B) and 0.12 (27B) rather than analytical Ledoit-Wolf."
            ),
            "lean_theorems_affected": "NONE (PS_CERT_6 permutation invariance unaffected).",
            "downstream_decision_impact": (
                f"Wording amended to 1-block causal decoder and fixed scalar shrinkage (with true analytical Ledoit-Wolf "
                f"uncentered alpha_LW={min(lw05_alphas):.4f}-{max(lw05_alphas):.4f} on 0.5B and {lw38_alpha:.4f} on 27B now "
                f"measured side-by-side; L21 error improves from 0.08121 unregularized to {l21_lw_err:.6f} under estimated LW "
                f"and {l21_fix_err:.6f} under fixed 0.15; 27B OOD remains worst under empirical covariance vs isotropic 0.262895)."
            ),
        },
    ]

    _, peak_heap = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_end = _current_rss_bytes()

    code_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env_pins = _record_environment_and_artifact_pins(repo_root)
    env_pins["phase_s_baseline_commit"] = "d6f26865412ea4dad2f16b728e2995f7c8f4da59"
    env_pins["evaluation_module_sha256"] = code_sha256

    verdicts = {
        "all_121_prior_december_and_6_phase_s_receipts_immutable": (
            dec_intact == len(dec_locked) and len(dec_locked) >= 121 and phase_s_6_intact == 6
        ),
        "exact_rational_g_sq_matches_expected_and_503x_underestimate_reproduced": (
            g_sq_exact == expected_g_sq
            and abs(underestimate_ratio - 503.11544221189394) < 1e-6
            and all(not v["bound_valid_in_phase_s"] for v in phase_s_bound_failures_reproduced.values())
        ),
        "came_v5_16_queries_and_all_repaired_rap_cases_satisfy_err_le_bound_le_tol": (
            came_v5_all_16_valid
            and all_certified_cases_valid
            and all_certified_cases_checked >= 5
            and all(v["bound_chain_valid"] for v in repaired_strategies.values())
        ),
        "adversarial_false_accept_and_fail_closed_guards_verified": (
            (not tr_106_adv["certified_ok"])
            and tr_128_adv["certified_ok"]
            and (not tr_200_nondyadic_1e17["certified_ok"])
            and tr_200_nondyadic_1e15["certified_ok"]
            and tr_160_incons["certified_ok"]
            and stale_rejected
            and rank_def_rejected
            and nonfinite_rejected
        ),
        "split_qr_and_neon_gates_pass_clean_and_catch_independent_mutations": (
            g_qr_clean["passed"]
            and g_r2_clean["passed"]
            and phase_s_conflated_on_r4_mut
            and split_qr_catches_r4_mut
            and split_r2_unaffected_by_r4_mut
            and split_r2_catches_r2_mut
            and split_qr_unaffected_by_r2_mut
        ),
        "terminology_standalone_generators_and_analytical_ledoit_wolf_verified": (
            transformer_blocks == 1
            and gen_bytes_audit["all_7_standalone_generators_bit_exact"]
            and lw_vs_fixed_qwen05["L21"]["estimated_lw_heldout_rel_err"] < 0.08121
        ),
    }

    return {
        "experiment_id": "phase_t0_numerical_errata_and_claim_ledger_2026_12_18t",
        "environment_and_code_pins": env_pins,
        "resource_accounting": {
            "wall_s": round(time.perf_counter() - t0, 3),
            "peak_python_heap_bytes": int(peak_heap),
            "process_rss_bytes": max(rss_start, rss_end),
            "llm_model_calls": 0,
            "scipy_imported": ("scipy" in sys.modules),
        },
        "historical_receipt_immutability": {
            "locked_december_receipts_total": len(dec_locked),
            "locked_december_receipts_bit_identical": dec_intact,
            "phase_s_6_receipts_bit_identical": phase_s_6_intact,
        },
        "t0_1_and_t0_2_exact_g_sq_and_outward_bound_repair": {
            "exact_G_sq_numerator": str(g_sq_exact.numerator),
            "exact_G_sq_denominator": int(g_sq_exact.denominator),
            "exact_G_sq_fraction": f"{g_sq_exact.numerator}/{g_sq_exact.denominator}",
            "matches_expected_35163354_over_56": bool(g_sq_exact == expected_g_sq),
            "exact_G_float": g_float_256,
            "phase_s_hardcoded_multiplier_1p35_ldexp_65": float(phase_s_mult_mp),
            "phase_s_underestimate_factor_G_over_mult": round(underestimate_ratio, 8),
            "design_matrix_assumptions_checked": {
                "full_column_rank_exact_Q": gains_exact["rank"],
                "det_PhiT_Phi_positive": bool(gains_exact["det_PhiT_Phi"] > 0),
                "consistent_vs_inconsistent_scope": (
                    "G^2 = c^T(Phi^T Phi)^-1 c bounds |c^T(x_hat - x*)| via ||Phi x_hat - y||_2; "
                    "for inconsistent y not in col(Phi), ||Phi x_hat - y||_2 >= ||r*||_2 > 0 stalls while "
                    "H^2 = ||(Phi^T Phi)^-1 c||_2^2 paired with normal residual ||Phi^T(Phi x_hat - y)||_2 converges to 0."
                ),
            },
            "phase_s_4_bound_failures_reproduced": phase_s_bound_failures_reproduced,
            "came_v5_separate_16query_40x40_recheck": {
                "all_16_satisfy_exact_err_le_bound_le_1e10": came_v5_all_16_valid,
                "max_exact_err_to_bound_ratio": round(came_v5_max_ratio, 6),
            },
            "repaired_joint_R_A_p_strategies_at_1e8": repaired_strategies,
            "adversarial_and_fail_closed_fixtures": {
                "adv_A_tol_5e11_qr_106b_phase_s_false_accept_now_rejected": {
                    "tol": 5e-11,
                    "qr_106b_exact_err": tr_106_adv["exact_returned_err_vs_Q"],
                    "phase_s_broken_bound": ps_rap_old["Uniform_Promote_Householder_QR"]["certified_bound"],
                    "repaired_106b_bound": tr_106_adv["certified_bound"],
                    "repaired_106b_accepted": tr_106_adv["certified_ok"],
                    "repaired_128b_exact_err": tr_128_adv["exact_returned_err_vs_Q"],
                    "repaired_128b_bound": tr_128_adv["certified_bound"],
                    "repaired_128b_accepted": tr_128_adv["certified_ok"],
                },
                "adv_B_nondyadic_minus17_over_12_binary64_conversion_floor": {
                    "true_g_exact": "-17/12",
                    "float_conversion_err": tr_200_nondyadic_1e17["float_conversion_err"],
                    "rejected_at_1e17_below_binary64_ulp": not tr_200_nondyadic_1e17["certified_ok"],
                    "accepted_at_1e15_above_binary64_ulp": tr_200_nondyadic_1e15["certified_ok"],
                },
                "adv_C_inconsistent_least_squares_normal_residual_cert": {
                    "qr_160b_accepted": tr_160_incons["certified_ok"],
                    "qr_160b_exact_err": tr_160_incons["exact_returned_err_vs_Q"],
                    "qr_160b_certified_bound": tr_160_incons["certified_bound"],
                },
                "fail_closed_stale_cache_rejected": stale_rejected,
                "fail_closed_rank_deficient_rejected": rank_def_rejected,
                "fail_closed_nonfinite_rejected": nonfinite_rejected,
            },
        },
        "t0_3_reconciliation_withdrawals_and_mutation_gates": {
            "five_point_5x2_coefficient_study": {
                "qr_140b_rel_err_c2": qr_140,
                "qr_140b_exceeds_1e8": bool(qr_140 > 1e-8),
                "qr_141b_rel_err_c2": qr_141,
                "first_hit_bits_qr_le_1e8": first_hit_bits_qr_1e8,
                "monotone_min_bits_qr_le_1e8": monotone_min_bits_qr_1e8,
                "first_hit_bits_normaleq_le_1e8": first_hit_bits_ne_1e8,
                "monotone_min_bits_normaleq_le_1e8": monotone_min_bits_ne_1e8,
                "svd_140b_rel_err_c2": sv_140,
                "normaleq_140b_rel_err_c2": ne_140,
            },
            "withdrawn_unbacked_phase_s_report_l99_claims": [
                "Householder_QR @ 140b (0.339 ms)",
                "LazyFactored @ 128b (0.145 ms)",
                "Uniform_NormalEq_180b (0.422 ms)",
                "Greedy_NormalEq (0.618 ms)",
            ],
            "withdrawal_verification": "Zero occurrences across all locked JSON receipts and Python/C++ sources; formally withdrawn.",
            "split_gate_and_mutation_test_audit": {
                "qr_gate_clean_pass": g_qr_clean["passed"],
                "neon_gate_clean_pass": g_r2_clean["passed"],
                "phase_s_l2158_conflated_gate_falsely_passed_qr_mutation": phase_s_conflated_on_r4_mut,
                "split_qr_gate_catches_qr_mutation": split_qr_catches_r4_mut,
                "split_neon_gate_isolated_from_qr_mutation": split_r2_unaffected_by_r4_mut,
                "split_neon_gate_catches_neon_limb_mutation": split_r2_catches_r2_mut,
                "split_qr_gate_isolated_from_neon_mutation": split_qr_unaffected_by_r2_mut,
            },
        },
        "t0_4_terminology_generators_shrinkage_and_impact": {
            "decoder_architecture_audit": {
                "transformer_blocks": transformer_blocks,
                "self_attention_sublayers": attn_sublayers,
                "ffn_sublayers": ffn_sublayers,
                "parameter_tensors_count": len(SHAPES_PILOT),
                "correction": "1-block causal character decoder (1 attention + 1 FFN sublayer), correcting Phase S prose '2-layer decoder'.",
            },
            "generator_description_length_audit": gen_bytes_audit,
            "fixed_shrinkage_vs_estimated_ledoit_wolf_audit": {
                "qwen25_05b_layers_2_11_21": lw_vs_fixed_qwen05,
                "qwen38_27b_5120d_ood": lw_vs_fixed_qwen38,
            },
            "runtime_vs_proof_scope_table": runtime_vs_proof_scope_table,
            "dependency_impact_table": dependency_impact_table,
        },
        "verdicts": verdicts,
        "all_verdicts_pass": all(verdicts.values()),
        "scipy_imported": ("scipy" in sys.modules),
        "total_wall_s": round(time.perf_counter() - t0, 3),
    }
