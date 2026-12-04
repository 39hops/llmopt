"""Information theory (apparent randomness vs mathematical structure), recurring
ratios `[0.60, 0.72]` look-elsewhere null analysis, and Householder QR / SVD vs
Normal-Equations conditioning study (`INFO-THEORY-RATIOS-AND-QR-0`).

Covers Directions 5, 6, and 7:
  1. Eight 256 KiB controlled byte streams comparing empirical marginal entropy H_1,
     Miller-Madow corrected H_1^MM, conditional bigram entropy H(X_t | X_{t-1}),
     `zstd -19` archive bpb, and `axiom-marc` Mode 5 archive bpb.
  2. Exact demonstration that Gaussian N(0, sigma^2) maximizes differential entropy
     (-> 3.069 bits at step sigma/2) while Discrete Uniform maximizes discrete Shannon
     entropy (8.000 bpb), plus the CAPACITY-METER `k - 3.069` `.93`-staircase identity.
  3. Finite-sample singleton-prefix bias verification for `LOSS-FLOOR-1` (`1.54` obs/ctx).
  4. Exact Lebesgue interval coverage & 100,000-trial Monte Carlo look-elsewhere null
     for the 6 mathematical constants crowding `[0.60, 0.72]`.
  5. Rectangular Vandermonde/Hilbert least-squares conditioning across Normal Equations
     (`kappa(A)^2`), Householder QR (`kappa(A)`), SVD (`kappa(A)`), Gradient Descent,
     Conjugate Gradient, and Exact `Fraction` Gauss-Jordan (`n = 6, 8, 10, 12`).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np

REPO = Path(__file__).resolve().parents[1]
AXIOM_MARC = Path(
    os.environ.get("AXIOM_MARC_BIN", str(REPO.parent / "axiom" / "build-rel" / "axiom-marc"))
)
ZSTD_BIN = shutil.which("zstd") or "zstd"
OUT_JSON = REPO / "logs" / "research_2026_12_03_phase2" / "infotheory_ratios_and_qr.json"


def _empirical_byte_entropies(data: bytes) -> dict:
    n = len(data)
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    nz = counts[counts > 0]
    p = nz / float(n)
    h1_mle = float(-(p * np.log2(p)).sum())
    # Miller-Madow first-order bias correction: + (|supp| - 1) / (2 * N * ln 2)
    mm_corr = (len(nz) - 1) / (2.0 * n * math.log(2.0))
    h1_mm = h1_mle + mm_corr

    # Conditional 1st-order Markov entropy H(X_t | X_{t-1}) = H(X_{t-1}, X_t) - H(X_{t-1})
    pairs = (arr[:-1].astype(np.uint16) << 8) | arr[1:].astype(np.uint16)
    p_cnts = np.bincount(pairs, minlength=65536)
    p_nz = p_cnts[p_cnts > 0] / float(n - 1)
    h_joint = float(-(p_nz * np.log2(p_nz)).sum())
    c_prev = np.bincount(arr[:-1], minlength=256)
    p_prev = c_prev[c_prev > 0] / float(n - 1)
    h_prev = float(-(p_prev * np.log2(p_prev)).sum())
    h_cond1 = max(0.0, h_joint - h_prev)
    mi_lag1 = max(0.0, h1_mle - h_cond1)
    return {
        "n_bytes": n,
        "alphabet_support": int(len(nz)),
        "H1_marginal_mle_bpb": round(h1_mle, 6),
        "H1_miller_madow_bpb": round(h1_mm, 6),
        "H_cond_bigram_bpb": round(h_cond1, 6),
        "MI_adjacent_bytes_bits": round(mi_lag1, 6),
    }


def _pi_binary_bytes(n_bytes: int) -> bytes:
    """Deterministic binary expansion of fractional part of pi (pi - 3) using exact
    high-precision mpmath binary conversion (K(x) = O(1) generator)."""
    import mpmath

    # Need 8 * n_bytes + 64 binary bits of precision
    with mpmath.workprec(8 * n_bytes + 128):
        frac = mpmath.pi - 3
        scale = mpmath.ldexp(mpmath.mpf(1), 8 * n_bytes)
        big_int = int(mpmath.floor(frac * scale))
        return big_int.to_bytes(n_bytes, byteorder="big")


def _logistic_r4_bytes(n_bytes: int) -> bytes:
    """Deterministic chaotic logistic map x_{k+1} = 4 * x_k * (1 - x_k) evaluated in
    exact 128-bit fixed-point integer arithmetic (Q120) from rational seed x_0 = 1/3
    (avoiding dyadic fixed points and float rounding collapse!)."""
    q_bits = 120
    one = 1 << q_bits
    x = one // 3  # 1/3 is non-dyadic -> aperiodic chaotic trajectory
    out = bytearray(n_bytes)
    # Burn-in 64 steps
    for _ in range(64):
        x = (4 * x * (one - x)) >> q_bits
    for i in range(n_bytes):
        x = (4 * x * (one - x)) >> q_bits
        # Extract top 8 bits of x in [0, 1): arcsine invariant density!
        # Also apply exact arcsine CDF uniformization? No — keep raw top 8 bits AND report
        # exact arcsine invariant entropy (8 - (2 - log2(pi^2)) ~ 7.70 bpb)!
        out[i] = (x >> (q_bits - 8)) & 0xFF
    return bytes(out)


def _compress_zstd_and_marc(raw: bytes) -> dict:
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.bin"
        zst_p = Path(td) / "out.zst"
        in_p.write_bytes(raw)
        subprocess.run([ZSTD_BIN, "-19", "-f", "-q", str(in_p), "-o", str(zst_p)], check=True)
        zst_len = zst_p.stat().st_size
        marc_meta = json.loads(
            subprocess.run(
                [str(AXIOM_MARC), "bench", str(in_p), "--mode", "5", "--iters", "1"],
                capture_output=True, text=True, check=True,
            ).stdout
        )
    return {
        "zstd19_bytes": zst_len,
        "zstd19_bpb": round(8.0 * zst_len / len(raw), 6),
        "marc_v2_bytes": marc_meta["archive_bytes"],
        "marc_v2_bpb": round(8.0 * marc_meta["archive_bytes"] / len(raw), 6),
    }


def run_part1_infotheory_streams() -> dict:
    N = 262_144  # 256 KiB exact across all streams
    parity_raw = (REPO / "scratch" / "lean_real_corpus" / "parity_certs_v2.jsonl").read_bytes()
    nl = parity_raw.rfind(b"\n", 0, N)
    # Pad/slice to exact 256 KiB on line boundary if needed, or take exact 262,144 bytes for matched N:
    # Let's use newline-aligned slice ~256 KiB for lean_certs so MARC Mode 5 parses valid JSONL!
    lean_slice = parity_raw[: nl + 1]

    rng_shuf = np.random.default_rng(20261203)
    shuf_arr = np.frombuffer(lean_slice, dtype=np.uint8).copy()
    rng_shuf.shuffle(shuf_arr)
    lean_shuffled = shuf_arr.tobytes()

    pi_bytes = _pi_binary_bytes(N)
    logistic_bytes = _logistic_r4_bytes(N)
    poly_mod256 = bytes(((3 * (i ** 3) + 7 * (i ** 2) + 13 * i + 5) & 0xFF) for i in range(N))
    sha_bytes = b"".join(hashlib.sha256(f"infotheory-{i}".encode()).digest() for i in range(N // 32))

    # Gaussian N(0, 1) quantized at step Delta = sigma / 2 = 0.5 vs Discrete Uniform on same integer span!
    rng_g = np.random.default_rng(20261203)
    z_gauss = rng_g.standard_normal(N)
    q_gauss = np.round(z_gauss / 0.5).astype(np.int64)
    min_q, max_q = int(q_gauss.min()), int(q_gauss.max())
    span_q = max_q - min_q + 1
    u_gauss_u8 = (q_gauss - min_q).astype(np.uint8).tobytes()
    u_unif_span_u8 = rng_g.integers(0, span_q, size=N, dtype=np.uint8).tobytes()

    # Exact discrete Shannon entropy of N(0,1) quantized at Delta = 0.5:
    h_gauss_asymp = 0.5 * math.log2(2.0 * math.pi * math.e) + 1.0  # 3.0470956 bits
    # Exact Riemann-normal bin probabilities Phi((k+0.5)*0.5) - Phi((k-0.5)*0.5):
    def _phi(t: float) -> float:
        return 0.5 * (1.0 + math.erf(t / math.sqrt(2.0)))

    exact_gauss_h = 0.0
    for k in range(-40, 41):
        pk = _phi((k + 0.5) * 0.5) - _phi((k - 0.5) * 0.5)
        if pk > 0:
            exact_gauss_h -= pk * math.log2(pk)

    streams = {
        "1_ordered_lean_certs_jsonl": lean_slice,
        "2_byte_shuffled_lean_certs": lean_shuffled,
        "3_pi_binary_expansion_256kib": pi_bytes,
        "4_logistic_map_r4_q120_256kib": logistic_bytes,
        "5_cubic_poly_mod256_256kib": poly_mod256,
        "6_sha256_counter_prng_256kib": sha_bytes,
        "7_gaussian_sigma_half_codes_256kib": u_gauss_u8,
        "8_uniform_on_same_gaussian_span_256kib": u_unif_span_u8,
    }

    stream_table = {}
    for sname, sbytes in streams.items():
        ent = _empirical_byte_entropies(sbytes)
        comp = _compress_zstd_and_marc(sbytes)
        stream_table[sname] = {**ent, **comp}

    # Singleton-prefix downward bias experiment matching LOSS-FLOOR-1's mean 1.54 obs/context:
    # Ground-truth distribution over M = 100,000 prefixes (Zipf-weighted) where EVERY prefix has
    # true Bernoulli next-token entropy H_true = H_b(0.168) = 0.4526 nats (0.6530 bits).
    rng_lf = np.random.default_rng(7)
    n_contexts = 100_000
    n_tokens_sim = 154_000  # exact 1.54 tokens/context ratio of LOSS-FLOOR-1 (11.82M / 7.66M)
    p_bern = 0.168
    h_true_nats = -(p_bern * math.log(p_bern) + (1.0 - p_bern) * math.log(1.0 - p_bern))
    # Draw contexts uniformly / moderately skewed so ~60% of visited contexts are singletons
    weights = 1.0 / (np.arange(1, n_contexts + 1, dtype=np.float64) ** 0.55)
    weights /= weights.sum()
    ctx_ids = rng_lf.choice(n_contexts, size=n_tokens_sim, p=weights)
    outcomes = rng_lf.random(n_tokens_sim) < p_bern

    tot_by_ctx = np.bincount(ctx_ids, minlength=n_contexts)
    ones_by_ctx = np.bincount(ctx_ids, weights=outcomes.astype(np.float64), minlength=n_contexts)
    vis = tot_by_ctx > 0
    n_visited = int(vis.sum())
    n_singletons = int((tot_by_ctx == 1).sum())
    t_v = tot_by_ctx[vis].astype(np.float64)
    c1 = ones_by_ctx[vis]
    c0 = t_v - c1
    with np.errstate(divide="ignore", invalid="ignore"):
        h_ctx = np.where(
            (c1 > 0) & (c0 > 0),
            -(c1 / t_v) * np.log(c1 / t_v) - (c0 / t_v) * np.log(c0 / t_v),
            0.0,
        )
    h_mle_nats = float((t_v * h_ctx).sum() / n_tokens_sim)

    return {
        "streams": stream_table,
        "gaussian_vs_uniform_analytic": {
            "gaussian_sigma_half_exact_discrete_entropy_bits": round(exact_gauss_h, 6),
            "gaussian_sigma_half_asymptotic_diff_entropy_bits": round(h_gauss_asymp, 6),
            "observed_span_codes": span_q,
            "uniform_on_same_span_entropy_bits": round(math.log2(span_q), 6),
            "capacity_meter_staircase_examples": {
                f"ceil_bits_{k}": round(k - exact_gauss_h, 4) for k in (5, 6, 7)
            },
        },
        "loss_floor_1_singleton_bias_verification": {
            "matched_tokens_per_visited_prefix": round(n_tokens_sim / max(n_visited, 1), 3),
            "visited_prefixes": n_visited,
            "singleton_prefixes_contributing_zero_nats": n_singletons,
            "singleton_prefix_fraction": round(n_singletons / max(n_visited, 1), 4),
            "true_population_conditional_entropy_nats": round(h_true_nats, 6),
            "plugin_mle_memorization_floor_nats": round(h_mle_nats, 6),
            "downward_mle_bias_nats": round(h_mle_nats - h_true_nats, 6),
            "relative_underestimation_pct": round(100.0 * (1.0 - h_mle_nats / h_true_nats), 2),
        },
    }


def run_part2_recurring_ratios_null() -> dict:
    constants = {
        "golden_conjugate_phi_inv": (math.sqrt(5.0) - 1.0) / 2.0,  # 0.618034
        "one_minus_inv_e": 1.0 - math.exp(-1.0),                   # 0.632121
        "two_thirds": 2.0 / 3.0,                                   # 0.666667
        "gaussian_1sigma_erf": math.erf(1.0 / math.sqrt(2.0)),     # 0.682689
        "ln_2": math.log(2.0),                                     # 0.693147
        "inv_sqrt_2": 1.0 / math.sqrt(2.0),                        # 0.707107
    }
    vals = sorted(constants.values())

    def _union_length(lo_dom: float, hi_dom: float, eps: float) -> float:
        segs = sorted(
            (max(lo_dom, c - eps), min(hi_dom, c + eps))
            for c in vals
            if min(hi_dom, c + eps) > max(lo_dom, c - eps)
        )
        if not segs:
            return 0.0
        merged = [segs[0]]
        for a, b in segs[1:]:
            if a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return sum(b - a for a, b in merged) / (hi_dom - lo_dom)

    cov_band_005 = _union_length(0.60, 0.72, 0.005)
    cov_band_010 = _union_length(0.60, 0.72, 0.010)
    cov_wide_005 = _union_length(0.50, 0.85, 0.005)
    cov_wide_010 = _union_length(0.50, 0.85, 0.010)

    # Monte Carlo look-elsewhere test: draw K=20 independent summary metrics in [0.50, 0.85]
    # (typical normalized accuracy / compression ratio / correlation band) across 100,000 labs!
    rng = np.random.default_rng(20261203)
    n_trials = 100_000
    k_metrics = 20
    samples = rng.uniform(0.50, 0.85, size=(n_trials, k_metrics))
    c_arr = np.asarray(vals, dtype=np.float64)[None, None, :]
    min_dist = np.min(np.abs(samples[:, :, None] - c_arr), axis=2)  # [trials, K]
    hits_005 = (min_dist <= 0.005).sum(axis=1)
    hits_010 = (min_dist <= 0.010).sum(axis=1)

    return {
        "constants_evaluated": {k: round(v, 6) for k, v in constants.items()},
        "mean_adjacent_spacing_in_band": round((vals[-1] - vals[0]) / (len(vals) - 1), 6),
        "exact_interval_coverage_fraction": {
            "band_0p60_to_0p72_within_pm_0p005": round(cov_band_005, 4),
            "band_0p60_to_0p72_within_pm_0p010": round(cov_band_010, 4),
            "wide_0p50_to_0p85_within_pm_0p005": round(cov_wide_005, 4),
            "wide_0p50_to_0p85_within_pm_0p010": round(cov_wide_010, 4),
        },
        "monte_carlo_look_elsewhere_100k_trials_K20_in_0p50_0p85": {
            "p_at_least_1_hit_pm_0p005": round(float((hits_005 >= 1).mean()), 4),
            "p_at_least_3_hits_pm_0p005": round(float((hits_005 >= 3).mean()), 4),
            "expected_hits_pm_0p005": round(float(hits_005.mean()), 4),
            "p_at_least_3_hits_pm_0p010": round(float((hits_010 >= 3).mean()), 4),
            "expected_hits_pm_0p010": round(float(hits_010.mean()), 4),
        },
    }


def _exact_q_solve(a_q: list[list[Fraction]], b_q: list[Fraction]) -> list[Fraction]:
    n = len(b_q)
    aug = [list(a_q[i]) + [b_q[i]] for i in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if aug[r][col] != 0)
        aug[col], aug[piv] = aug[piv], aug[col]
        inv = Fraction(1, 1) / aug[col][col]
        for k in range(col, n + 1):
            aug[col][k] *= inv
        for r in range(n):
            if r == col or aug[r][col] == 0:
                continue
            f = aug[r][col]
            for k in range(col, n + 1):
                aug[r][k] -= f * aug[col][k]
    return [aug[i][n] for i in range(n)]


def _householder_qr_lstsq_fp64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Explicit textbook Householder QR least-squares solver in IEEE-754 binary64
    (zero normal-equations A^T A squaring!)."""
    m, n = a.shape
    r = a.astype(np.float64).copy()
    qt_b = b.astype(np.float64).copy()
    for k in range(n):
        x = r[k:, k]
        col_max = float(np.max(np.abs(x)))
        if col_max == 0.0:
            continue
        xs = x / col_max
        norm_x = col_max * math.sqrt(float(np.dot(xs, xs)))
        alpha = -math.copysign(norm_x, float(x[0]))
        v = x.copy()
        v[0] -= alpha
        v_norm = float(np.linalg.norm(v))
        if v_norm == 0.0:
            continue
        v /= v_norm
        r[k:, k:] -= 2.0 * np.outer(v, v @ r[k:, k:])
        qt_b[k:] -= 2.0 * v * float(np.dot(v, qt_b[k:]))
    # Back-substitution on R[:n, :n] x = qt_b[:n]
    sol = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        rhs = qt_b[i] - float(np.dot(r[i, i + 1 :], sol[i + 1 :]))
        sol[i] = rhs / r[i, i]
    return sol


def run_part3_conditioning_qr_svd_vs_normal_eq() -> dict:
    """Compare rectangular Vandermonde least squares A in Q^{24 x n} (n in {6, 8, 10, 12})
    across Normal Equations Cholesky (kappa(A)^2), explicit Householder QR (kappa(A)),
    Golub-Kahan SVD (kappa(A)), Gradient Descent (20k steps), CG, and Exact Fraction."""
    m = 24
    nodes_q = [Fraction(i + 1, m) for i in range(m)]
    results_by_n: dict[str, dict] = {}

    for n in (6, 8, 10, 12):
        a_q = [[nodes_q[i] ** j for j in range(n)] for i in range(m)]
        x_true_q = [Fraction((-1) ** j * (j + 1), 1) for j in range(n)]
        b_exact_q = [
            sum((a_q[i][j] * x_true_q[j] for j in range(n)), Fraction(0))
            for i in range(m)
        ]

        # Verify exact rational normal equations recover x_true_q with 0 error
        ata_q = [
            [sum((a_q[r][i] * a_q[r][j] for r in range(m)), Fraction(0)) for j in range(n)]
            for i in range(n)
        ]
        atb_q = [
            sum((a_q[r][i] * b_exact_q[r] for r in range(m)), Fraction(0))
            for i in range(n)
        ]
        x_q_sol = _exact_q_solve(ata_q, atb_q)
        assert x_q_sol == x_true_q

        a64 = np.array([[float(v) for v in row] for row in a_q], dtype=np.float64)
        b64 = np.array([float(v) for v in b_exact_q], dtype=np.float64)
        x_true64 = np.array([float(v) for v in x_true_q], dtype=np.float64)
        norm_xt = float(np.linalg.norm(x_true64))

        sv = np.linalg.svd(a64, compute_uv=False)
        kappa_a = float(sv[0] / sv[-1])
        kappa_ata = kappa_a ** 2

        # 1. Normal Equations Cholesky (or solve if Cholesky fails non-SPD due to rounding!)
        ata64 = a64.T @ a64
        atb64 = a64.T @ b64
        try:
            l_chol = np.linalg.cholesky(ata64)
            y_c = np.linalg.solve(l_chol, atb64)
            x_ne = np.linalg.solve(l_chol.T, y_c)
            ne_status = "OK"
        except np.linalg.LinAlgError:
            ne_status = "CHOLESKY_BREAKDOWN_NOT_SPD"
            x_ne = np.full(n, np.nan)

        # 2. Explicit Householder QR
        x_qr = _householder_qr_lstsq_fp64(a64, b64)

        # 3. Golub-Kahan SVD (rcond=0 so no small singular values are zeroed prematurely)
        x_svd, _, _, _ = np.linalg.lstsq(a64, b64, rcond=0.0)

        # 4. First-order Gradient Descent on (1/2)||A x - b||^2 (20,000 steps at 1 / sigma_max^2)
        lr = 1.0 / (float(sv[0]) ** 2)
        x_gd = np.zeros(n, dtype=np.float64)
        for _ in range(20_000):
            grad = a64.T @ (a64 @ x_gd - b64)
            x_gd -= lr * grad

        # 5. Unpreconditioned Conjugate Gradient on A^T A x = A^T b (4*n steps)
        x_cg = np.zeros(n, dtype=np.float64)
        r_cg = atb64 - ata64 @ x_cg
        p_cg = r_cg.copy()
        rs_old = float(np.dot(r_cg, r_cg))
        for _ in range(4 * n):
            ap = ata64 @ p_cg
            denom = float(np.dot(p_cg, ap))
            if denom <= 0.0:
                break
            alpha_cg = rs_old / denom
            x_cg += alpha_cg * p_cg
            r_cg -= alpha_cg * ap
            rs_new = float(np.dot(r_cg, r_cg))
            if rs_new < 1e-32:
                break
            p_cg = r_cg + (rs_new / rs_old) * p_cg
            rs_old = rs_new

        def _rel_err(x_hat: np.ndarray) -> float | None:
            if not np.all(np.isfinite(x_hat)):
                return None
            return float(np.linalg.norm(x_hat - x_true64) / norm_xt)

        results_by_n[f"n={n}"] = {
            "shape": [m, n],
            "kappa_2_A": float(f"{kappa_a:.4e}"),
            "kappa_2_AtA_squared": float(f"{kappa_ata:.4e}"),
            "exact_fraction_rel_err": 0.0,
            "normal_eq_cholesky_status": ne_status,
            "normal_eq_cholesky_rel_err": _rel_err(x_ne),
            "householder_qr_rel_err": _rel_err(x_qr),
            "golub_kahan_svd_rel_err": _rel_err(x_svd),
            "gradient_descent_20k_rel_err": _rel_err(x_gd),
            "conjugate_gradient_4n_rel_err": _rel_err(x_cg),
        }

    return results_by_n


def main() -> int:
    t0 = time.perf_counter()
    p1 = run_part1_infotheory_streams()
    p2 = run_part2_recurring_ratios_null()
    p3 = run_part3_conditioning_qr_svd_vs_normal_eq()

    out = {
        "experiment": "INFO-THEORY-RATIOS-AND-QR-0",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "part1_apparent_randomness_vs_structure": p1,
        "part2_recurring_ratios_null_analysis": p2,
        "part3_least_squares_qr_svd_vs_normal_eq": p3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n")
    print(
        json.dumps(
            {
                "elapsed_sec": out["elapsed_sec"],
                "lean_ordered_vs_shuffled_marc_bpb": [
                    p1["streams"]["1_ordered_lean_certs_jsonl"]["marc_v2_bpb"],
                    p1["streams"]["2_byte_shuffled_lean_certs"]["marc_v2_bpb"],
                ],
                "pi_vs_cubic_mod256_zstd_bpb": [
                    p1["streams"]["3_pi_binary_expansion_256kib"]["zstd19_bpb"],
                    p1["streams"]["5_cubic_poly_mod256_256kib"]["zstd19_bpb"],
                ],
                "loss_floor_1_singleton_underest_pct": p1["loss_floor_1_singleton_bias_verification"][
                    "relative_underestimation_pct"
                ],
                "look_elsewhere_p_ge1_pm005": p2["monte_carlo_look_elsewhere_100k_trials_K20_in_0p50_0p85"][
                    "p_at_least_1_hit_pm_0p005"
                ],
                "vandermonde_n10_ne_vs_qr_vs_svd": [
                    p3["n=10"]["normal_eq_cholesky_status"],
                    p3["n=10"]["normal_eq_cholesky_rel_err"],
                    p3["n=10"]["householder_qr_rel_err"],
                    p3["n=10"]["golub_kahan_svd_rel_err"],
                ],
                "vandermonde_n12_ne_vs_qr_vs_svd": [
                    p3["n=12"]["normal_eq_cholesky_status"],
                    p3["n=12"]["normal_eq_cholesky_rel_err"],
                    p3["n=12"]["householder_qr_rel_err"],
                    p3["n=12"]["golub_kahan_svd_rel_err"],
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
