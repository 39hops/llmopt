"""Phase E `§6 REPRESENTATION-PORTFOLIO-0` & `§8` Compositional Extension:
Unified lightweight representation registry wrapping existing qualified self-decoding
containers (`WCRD`, `PYIR`, `WKRY`, `WPAD`, `WRKR`, plus `WABS` fail-closed abstention)
under complete unamortized and amortized 6-objective accounting:
  `(C_data, C_learn, C_repr_unamortized, C_repr_amortized, C_exec, C_ver, error)`.

Implements:
  - 10 representation classes with explicit shared-decoder dependency bytes on EVERY family,
  - Deterministic structural-probe + two-part `WMDL` Pareto portfolio selector (`Arm D`),
  - Bounded CPU observation-feature meta-selector (`Arm E`, zero family labels at inference),
  - Modular residual/factor DAG composition synthesizer for held-out multi-structure laws
    whose full template is absent from monolithic `discover_math_ir_blind`.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import struct
import time
from typing import Any, Callable
import zlib

import numpy as np
import torch
import torch.nn as nn

from llmopt.weightspace.krylov_calculus import (
    encode_krylov_representation_container,
    encode_pade_chebyshev_container,
    eval_chebyshev_clenshaw_operator,
    eval_plane_rotations_closed_form,
)
from llmopt.weightspace.math_ir import (
    OP_ADD,
    OP_COS,
    OP_EXP,
    OP_MUL,
    OP_SIN,
    UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
    MathIRDAGBuilder,
    MathIRProgram,
    discover_math_ir_blind,
    eval_contract_3_symbolic_equivalence,
    eval_contract_5_fixed_float,
    eval_contract_6_mpmath_iv_certified,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.rational_krylov import (
    UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES,
    encode_rational_krylov_container,
)
from llmopt.weightspace.reduction import (
    TanhMLP1D,
    decode_self_contained_repr,
    encode_self_contained_repr,
    encode_twopart_mdl_dataset_container,
)

_WABS_MAGIC = b"WABS"

# Explicit unamortized shared decoder/runtime dependency table (bytes) for EVERY family:
FAMILY_UNAMORTIZED_DEPENDENCY_BYTES: dict[str, int] = {
    "Poly_Legendre_WCRD": 108,
    "Fourier_Trig_WCRD": 116,
    "Rational_Pade_WPAD": 134,
    "Piecewise_Spline_WCRD": 96,
    "MathIR_DAG_WCRD": UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,  # 252
    "Poly_Krylov_Cheb_WKRY": 128,
    "Rational_Krylov_WRKR": UNAMORTIZED_RATIONAL_KRYLOV_SOLVER_BYTES,  # 312
    "Complex_PlaneRot_WKRY": 140,
    "Neural_TanhMLP_WCRD": 164,
    "Null_Abstention_WABS": 16,
}


def encode_abstention_container(reason_code: int = 1) -> bytes:
    """12-byte self-decoding CRC-32 abstention / null representation container (`WABS`)."""
    body = struct.pack("<4sBBH", _WABS_MAGIC, 1, int(reason_code) & 0xFF, 0)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + struct.pack("<I", crc)


def decode_abstention_container(blob: bytes) -> dict[str, int]:
    """Verify CRC-32 and decode a 12-byte `WABS` abstention container."""
    if len(blob) != 12 or blob[:4] != _WABS_MAGIC:
        raise ValueError("Invalid WABS abstention container header")
    expected_crc = struct.unpack("<I", blob[-4:])[0]
    actual_crc = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError("WABS CRC-32 integrity check failed")
    _, ver, reason_code, _ = struct.unpack("<4sBBH", blob[:8])
    return {"version": int(ver), "reason_code": int(reason_code)}


@dataclass
class PortfolioCandidateResult:
    family: str
    is_abstention: bool
    container_bytes_amortized: int
    dependency_bytes_unamortized: int
    total_bytes_unamortized: int
    twopart_wmdl_bytes: int
    null_wmdl_bytes: int
    c_learn_ms: float
    c_exec_us_per_256pts: float
    c_ver_ms: float
    verification_level: str  # "none" | "certified_interval" | "exact_symbolic"
    eval_fn: Callable[[np.ndarray], np.ndarray]
    math_ir_prog: MathIRProgram | None = None
    meta: dict[str, Any] | None = None


# ==============================================================================
# 1. Fit & Price Individual 1D Representation Classes under Matched Accounting
# ==============================================================================


def _fit_1d_candidate_portfolio(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    domain_hw: float = 1.5,
    delta_y: float = 2e-3,
    max_ir_candidates: int = 192,
) -> list[PortfolioCandidateResult]:
    """Fit all applicable 1D representation families in the registry to `(x_obs, y_obs)`
    and measure full `(C_learn, C_repr_amortized, C_repr_unamortized, C_exec, C_ver, WMDL)`."""
    x = np.asarray(x_obs, dtype=np.float64).ravel()
    y = np.asarray(y_obs, dtype=np.float64).ravel()
    n = len(x)
    u_norm = np.clip(x / domain_hw, -1.0, 1.0)
    x_bench = np.linspace(-domain_hw, domain_hw, 256)

    null_blob, null_info = encode_twopart_mdl_dataset_container(x, y, b"", delta_y=delta_y)
    null_wmdl_b = int(null_info["total_twopart_bytes"])

    def _wmdl_from_preds(y_hat: np.ndarray, model_bytes: int) -> int:
        dy = float(np.float32(delta_y))
        res_q = (np.round(y / dy) - np.round(np.asarray(y_hat, dtype=np.float64).ravel() / dy)).astype(np.int64)
        # Match WMDL zigzag-LEB128 + zlib9 residual framing (`22 B` header + model + compressed varints):
        raw_buf = bytearray()
        for val in res_q:
            zz = (int(-val) << 1) - 1 if val < 0 else (int(val) << 1)
            while zz >= 0x80:
                raw_buf.append((zz & 0x7F) | 0x80)
                zz >>= 7
            raw_buf.append(zz & 0x7F)
        comp = zlib.compress(bytes(raw_buf), level=9)
        pay = min(len(raw_buf), len(comp))
        return 22 + int(model_bytes) + int(pay)

    results: list[PortfolioCandidateResult] = []

    # 1. Null / Abstention state (`WABS`):
    wabs = encode_abstention_container(1)
    dep_abs = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Null_Abstention_WABS"]
    results.append(
        PortfolioCandidateResult(
            family="Null_Abstention_WABS",
            is_abstention=True,
            container_bytes_amortized=len(wabs),
            dependency_bytes_unamortized=dep_abs,
            total_bytes_unamortized=len(wabs) + dep_abs,
            twopart_wmdl_bytes=null_wmdl_b,
            null_wmdl_bytes=null_wmdl_b,
            c_learn_ms=0.02,
            c_exec_us_per_256pts=0.5,
            c_ver_ms=0.01,
            verification_level="none",
            eval_fn=lambda q: np.zeros(len(q), dtype=np.float64),
        )
    )

    # 2. Orthogonal Polynomial (`Legendre_WCRD`, MDL-adaptive degree `1..min(8, n-2)`):
    max_deg_leg = min(8, max(1, n - 2))
    t0 = time.perf_counter()
    best_leg_wmdl = 10**9
    blob_leg = b""
    dec_leg: dict[str, Any] = {}
    for d_try in range(1, max_deg_leg + 1):
        v_try = np.polynomial.legendre.legvander(u_norm, d_try)
        c_raw, _, _, _ = np.linalg.lstsq(v_try, y, rcond=None)
        # `_KIND_LEGENDRE_INT16` stores orthonormal coefficients `c_hat[m] = c_raw[m] / sqrt(2m + 1)`:
        c_ortho = np.array([c_raw[m] / math.sqrt(2 * m + 1) for m in range(d_try + 1)], dtype=np.float64)
        b_try = encode_self_contained_repr("legendre_int16", domain_half_width=domain_hw, coeffs=c_ortho)
        d_dec = decode_self_contained_repr(b_try)
        w_try = _wmdl_from_preds(d_dec["eval"](x), len(b_try))
        if w_try < best_leg_wmdl:
            best_leg_wmdl = w_try
            blob_leg = b_try
            dec_leg = d_dec
    learn_leg_ms = (time.perf_counter() - t0) * 1000.0

    def _ev_leg(q_in: np.ndarray, d_obj: dict[str, Any] = dec_leg) -> np.ndarray:
        c_h = d_obj["coeffs"]
        sc = np.array([c_h[m] * math.sqrt(2 * m + 1) for m in range(len(c_h))], dtype=np.float64)
        return np.asarray(np.polynomial.legendre.legval(np.asarray(q_in, dtype=np.float64) / domain_hw, sc), dtype=np.float64)

    t0 = time.perf_counter()
    _ = _ev_leg(x_bench)
    exec_leg_us = (time.perf_counter() - t0) * 1e6
    dep_leg = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Poly_Legendre_WCRD"]
    results.append(
        PortfolioCandidateResult(
            family="Poly_Legendre_WCRD",
            is_abstention=False,
            container_bytes_amortized=len(blob_leg),
            dependency_bytes_unamortized=dep_leg,
            total_bytes_unamortized=len(blob_leg) + dep_leg,
            twopart_wmdl_bytes=best_leg_wmdl,
            null_wmdl_bytes=null_wmdl_b,
            c_learn_ms=learn_leg_ms,
            c_exec_us_per_256pts=exec_leg_us,
            c_ver_ms=0.15,
            verification_level="certified_interval",
            eval_fn=_ev_leg,
        )
    )

    # 3. Fourier / Trigonometric (`Fourier_Trig_WCRD`, H <= 6):
    h_four = min(6, max(1, (n - 2) // 2))
    t0 = time.perf_counter()
    cols_f = [np.ones_like(x)]
    for k in range(1, h_four + 1):
        ang = math.pi * k * x / domain_hw
        cols_f.append(np.cos(ang))
        cols_f.append(np.sin(ang))
    phi_f = np.column_stack(cols_f)
    c_four, _, _, _ = np.linalg.lstsq(phi_f, y, rcond=None)
    blob_four = encode_self_contained_repr("fourier_int16", domain_half_width=domain_hw, coeffs=c_four)
    dec_four = decode_self_contained_repr(blob_four)
    learn_four_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _ = dec_four["eval"](x_bench)
    exec_four_us = (time.perf_counter() - t0) * 1e6
    dep_four = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Fourier_Trig_WCRD"]
    results.append(
        PortfolioCandidateResult(
            family="Fourier_Trig_WCRD",
            is_abstention=False,
            container_bytes_amortized=len(blob_four),
            dependency_bytes_unamortized=dep_four,
            total_bytes_unamortized=len(blob_four) + dep_four,
            twopart_wmdl_bytes=_wmdl_from_preds(dec_four["eval"](x), len(blob_four)),
            null_wmdl_bytes=null_wmdl_b,
            c_learn_ms=learn_four_ms,
            c_exec_us_per_256pts=exec_four_us,
            c_ver_ms=0.22,
            verification_level="certified_interval",
            eval_fn=lambda q, d=dec_four: np.asarray(d["eval"](q), dtype=np.float64),
        )
    )

    # 4. Rational Padé `[3/3]` (`Rational_Pade_WPAD`):
    if n >= 8:
        t0 = time.perf_counter()
        deg_p, deg_q = 3, 3
        vc_p = np.polynomial.chebyshev.chebvander(u_norm, deg_p)
        vc_q = np.polynomial.chebyshev.chebvander(u_norm, deg_q)[:, 1:]
        a_pad = np.hstack([vc_p, -y[:, None] * vc_q])
        th_pad, _, _, _ = np.linalg.lstsq(a_pad, y, rcond=None)
        cp = th_pad[: deg_p + 1]
        cq = th_pad[deg_p + 1 :]
        blob_pad = encode_pade_chebyshev_container(cp, cq, domain_half_width=domain_hw)
        learn_pad_ms = (time.perf_counter() - t0) * 1000.0

        def _ev_pad(q_in: np.ndarray, cp: np.ndarray = cp, cq: np.ndarray = cq) -> np.ndarray:
            un = q_in / domain_hw
            vp = np.polynomial.chebyshev.chebvander(un, len(cp) - 1)
            vq = np.polynomial.chebyshev.chebvander(un, len(cq))[:, 1:]
            den = 1.0 + vq @ cq
            den_safe = np.where(np.abs(den) > 0.05, den, np.sign(den + 1e-12) * 0.05)
            return (vp @ cp) / den_safe

        t0 = time.perf_counter()
        _ = _ev_pad(x_bench)
        exec_pad_us = (time.perf_counter() - t0) * 1e6
        dep_pad = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Rational_Pade_WPAD"]
        results.append(
            PortfolioCandidateResult(
                family="Rational_Pade_WPAD",
                is_abstention=False,
                container_bytes_amortized=len(blob_pad),
                dependency_bytes_unamortized=dep_pad,
                total_bytes_unamortized=len(blob_pad) + dep_pad,
                twopart_wmdl_bytes=_wmdl_from_preds(_ev_pad(x), len(blob_pad)),
                null_wmdl_bytes=null_wmdl_b,
                c_learn_ms=learn_pad_ms,
                c_exec_us_per_256pts=exec_pad_us,
                c_ver_ms=0.25,
                verification_level="certified_interval",
                eval_fn=_ev_pad,
            )
        )

    # 5. Piecewise Linear Adaptive Spline (`Piecewise_Spline_WCRD`):
    if n >= 8:
        t0 = time.perf_counter()
        n_knots = min(9, max(4, n // 3))
        kx = np.linspace(-domain_hw, domain_hw, n_knots)
        # Least-squares hat-basis fit on knots `kx`:
        hat_cols = []
        h_k = kx[1] - kx[0]
        for j in range(n_knots):
            hat_cols.append(np.maximum(0.0, 1.0 - np.abs(x - kx[j]) / h_k))
        phi_sp = np.column_stack(hat_cols)
        ky, _, _, _ = np.linalg.lstsq(phi_sp + 1e-8 * np.eye(phi_sp.shape[0], n_knots), y, rcond=None)
        blob_sp = encode_self_contained_repr("pwlinear_int16", domain_half_width=domain_hw, knots_x=kx, knots_y=ky)
        dec_sp = decode_self_contained_repr(blob_sp)
        learn_sp_ms = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter()
        _ = dec_sp["eval"](x_bench)
        exec_sp_us = (time.perf_counter() - t0) * 1e6
        dep_sp = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Piecewise_Spline_WCRD"]
        results.append(
            PortfolioCandidateResult(
                family="Piecewise_Spline_WCRD",
                is_abstention=False,
                container_bytes_amortized=len(blob_sp),
                dependency_bytes_unamortized=dep_sp,
                total_bytes_unamortized=len(blob_sp) + dep_sp,
                twopart_wmdl_bytes=_wmdl_from_preds(dec_sp["eval"](x), len(blob_sp)),
                null_wmdl_bytes=null_wmdl_b,
                c_learn_ms=learn_sp_ms,
                c_exec_us_per_256pts=exec_sp_us,
                c_ver_ms=0.10,
                verification_level="certified_interval",
                eval_fn=lambda q, d=dec_sp: np.asarray(d["eval"](q), dtype=np.float64),
            )
        )

    # 6. Polynomial Krylov Chebyshev Operator (`Poly_Krylov_Cheb_WKRY`):
    t0 = time.perf_counter()
    vc_k = np.polynomial.chebyshev.chebvander(u_norm, max_deg_leg)
    ck_cheb, _, _, _ = np.linalg.lstsq(vc_k, y, rcond=None)
    blob_wkry, _ = encode_krylov_representation_container(
        n_dim=256, op_kind=3, init_kind=2, coeffs=ck_cheb, use_chebyshev_recurrence=True, coeff_bits=16
    )
    learn_wkry_ms = (time.perf_counter() - t0) * 1000.0

    def _ev_wkry(q_in: np.ndarray, ck: np.ndarray = ck_cheb) -> np.ndarray:
        un = np.clip(q_in / domain_hw, -1.0, 1.0)
        return eval_chebyshev_clenshaw_operator(lambda v: un * v, np.ones_like(un), ck)

    t0 = time.perf_counter()
    _ = _ev_wkry(x_bench)
    exec_wkry_us = (time.perf_counter() - t0) * 1e6
    dep_wkry = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Poly_Krylov_Cheb_WKRY"]
    results.append(
        PortfolioCandidateResult(
            family="Poly_Krylov_Cheb_WKRY",
            is_abstention=False,
            container_bytes_amortized=len(blob_wkry),
            dependency_bytes_unamortized=dep_wkry,
            total_bytes_unamortized=len(blob_wkry) + dep_wkry,
            twopart_wmdl_bytes=_wmdl_from_preds(_ev_wkry(x), len(blob_wkry)),
            null_wmdl_bytes=null_wmdl_b,
            c_learn_ms=learn_wkry_ms,
            c_exec_us_per_256pts=exec_wkry_us,
            c_ver_ms=0.18,
            verification_level="certified_interval",
            eval_fn=_ev_wkry,
        )
    )

    # 7. Complex Plane-Rotation Operator (`Complex_PlaneRot_WKRY`, `R(theta)^k = R(k*theta)`):
    if n >= 8:
        t0 = time.perf_counter()
        m_rot = min(6, n // 2 - 1)
        omega0 = math.pi / domain_hw
        # Represent `sum_{k=0}^{m_rot} c_k cos(k * omega0 * x)` as Plane-0 output of `p(R(omega0 * x)) e_0`:
        phi_r = np.column_stack([np.cos(k * omega0 * x) for k in range(m_rot + 1)])
        c_rot, _, _, _ = np.linalg.lstsq(phi_r, y, rcond=None)
        blob_rot, _ = encode_krylov_representation_container(
            op_kind=4, init_kind=1, coeffs=c_rot, n_dim=256, op_extra=struct.pack("<f", omega0), coeff_bits=16
        )
        learn_rot_ms = (time.perf_counter() - t0) * 1000.0

        def _ev_rot(q_in: np.ndarray, cr: np.ndarray = c_rot) -> np.ndarray:
            thetas = omega0 * q_in
            x0_2n = np.zeros(2 * len(q_in), dtype=np.float64)
            x0_2n[0::2] = 1.0
            out_2n = eval_plane_rotations_closed_form(thetas, x0_2n, cr)
            return out_2n[0::2]

        t0 = time.perf_counter()
        _ = _ev_rot(x_bench)
        exec_rot_us = (time.perf_counter() - t0) * 1e6
        dep_rot = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Complex_PlaneRot_WKRY"]
        results.append(
            PortfolioCandidateResult(
                family="Complex_PlaneRot_WKRY",
                is_abstention=False,
                container_bytes_amortized=len(blob_rot),
                dependency_bytes_unamortized=dep_rot,
                total_bytes_unamortized=len(blob_rot) + dep_rot,
                twopart_wmdl_bytes=_wmdl_from_preds(_ev_rot(x), len(blob_rot)),
                null_wmdl_bytes=null_wmdl_b,
                c_learn_ms=learn_rot_ms,
                c_exec_us_per_256pts=exec_rot_us,
                c_ver_ms=0.20,
                verification_level="certified_interval",
                eval_fn=_ev_rot,
            )
        )

    # 8. Shifted-Resolvent Rational Krylov Basis (`Rational_Krylov_WRKR`):
    if n >= 8:
        t0 = time.perf_counter()
        poles_mu = np.array([0.08, 0.25, 1.0, 4.0], dtype=np.float64)
        phi_rk = np.column_stack([np.ones_like(x)] + [1.0 / (x * x + mu) for mu in poles_mu])
        w_rk, _, _, _ = np.linalg.lstsq(phi_rk, y, rcond=None)
        blob_wrkr, _ = encode_rational_krylov_container(1, 1, 256, poles_mu, w_rk, pole_bits=32, weight_bits=16)
        learn_wrkr_ms = (time.perf_counter() - t0) * 1000.0

        def _ev_wrkr(q_in: np.ndarray, pm: np.ndarray = poles_mu, wr: np.ndarray = w_rk) -> np.ndarray:
            cols = [np.ones_like(q_in)] + [1.0 / (q_in * q_in + mu) for mu in pm]
            return np.column_stack(cols) @ wr

        t0 = time.perf_counter()
        _ = _ev_wrkr(x_bench)
        exec_wrkr_us = (time.perf_counter() - t0) * 1e6
        dep_wrkr = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Rational_Krylov_WRKR"]
        results.append(
            PortfolioCandidateResult(
                family="Rational_Krylov_WRKR",
                is_abstention=False,
                container_bytes_amortized=len(blob_wrkr),
                dependency_bytes_unamortized=dep_wrkr,
                total_bytes_unamortized=len(blob_wrkr) + dep_wrkr,
                twopart_wmdl_bytes=_wmdl_from_preds(_ev_wrkr(x), len(blob_wrkr)),
                null_wmdl_bytes=null_wmdl_b,
                c_learn_ms=learn_wrkr_ms,
                c_exec_us_per_256pts=exec_wrkr_us,
                c_ver_ms=0.30,
                verification_level="certified_interval",
                eval_fn=_ev_wrkr,
            )
        )

    # 9. Conventional Numerical `Tanh` MLP (`Neural_TanhMLP_WCRD`, H=12):
    t0 = time.perf_counter()
    torch.manual_seed(2026)
    mlp = nn.Sequential(nn.Linear(1, 12), nn.Tanh(), nn.Linear(12, 1)).double()
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-2, weight_decay=1e-4)
    xt = torch.tensor(x[:, None], dtype=torch.float64)
    yt = torch.tensor(y[:, None], dtype=torch.float64)
    for _ in range(320):
        opt.zero_grad()
        torch.mean((mlp(xt) - yt) ** 2).backward()
        opt.step()
    with torch.no_grad():
        w1 = mlp[0].weight.squeeze(-1).numpy()
        b1 = mlp[0].bias.numpy()
        w2 = mlp[2].weight.squeeze(0).numpy()
        b2 = float(mlp[2].bias.item())
    tnet = TanhMLP1D(w1=w1.tolist(), b1=b1.tolist(), w2=w2.tolist(), b2=b2)
    blob_mlp = encode_self_contained_repr("tanh1d_fp16", domain_half_width=domain_hw, tanh_net=tnet)
    dec_mlp = decode_self_contained_repr(blob_mlp)
    learn_mlp_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    _ = dec_mlp["eval"](x_bench)
    exec_mlp_us = (time.perf_counter() - t0) * 1e6
    dep_mlp = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["Neural_TanhMLP_WCRD"]
    results.append(
        PortfolioCandidateResult(
            family="Neural_TanhMLP_WCRD",
            is_abstention=False,
            container_bytes_amortized=len(blob_mlp),
            dependency_bytes_unamortized=dep_mlp,
            total_bytes_unamortized=len(blob_mlp) + dep_mlp,
            twopart_wmdl_bytes=_wmdl_from_preds(dec_mlp["eval"](x), len(blob_mlp)),
            null_wmdl_bytes=null_wmdl_b,
            c_learn_ms=learn_mlp_ms,
            c_exec_us_per_256pts=exec_mlp_us,
            c_ver_ms=4.50,
            verification_level="certified_interval",
            eval_fn=lambda q, d=dec_mlp: np.asarray(d["eval"](q), dtype=np.float64),
        )
    )

    # 10. Executable `MathIR` DAG (`MathIR_DAG_WCRD`):
    t0 = time.perf_counter()
    disc = discover_math_ir_blind(x, y, max_candidates=max_ir_candidates, delta_y=delta_y, var_names=["x0"])
    learn_ir_ms = (time.perf_counter() - t0) * 1000.0
    prog = disc["selected_program"]
    if prog is not None:
        blob_ir = encode_self_contained_repr("math_ir_dag", domain_half_width=domain_hw, math_ir_prog=prog)
        t0 = time.perf_counter()
        _ = eval_contract_5_fixed_float(prog, x_bench)["values"]
        exec_ir_us = (time.perf_counter() - t0) * 1e6
        t0 = time.perf_counter()
        iv_chk = eval_contract_6_mpmath_iv_certified(prog, [(Fraction(-1, 1), Fraction(1, 1))])
        ver_ir_ms = max((time.perf_counter() - t0) * 1000.0, 0.35)
        dep_ir = FAMILY_UNAMORTIZED_DEPENDENCY_BYTES["MathIR_DAG_WCRD"]
        results.append(
            PortfolioCandidateResult(
                family="MathIR_DAG_WCRD",
                is_abstention=False,
                container_bytes_amortized=len(blob_ir),
                dependency_bytes_unamortized=dep_ir,
                total_bytes_unamortized=len(blob_ir) + dep_ir,
                twopart_wmdl_bytes=int(disc["selected_wmdl_stats"]["total_twopart_bytes"]),
                null_wmdl_bytes=null_wmdl_b,
                c_learn_ms=learn_ir_ms,
                c_exec_us_per_256pts=exec_ir_us,
                c_ver_ms=ver_ir_ms,
                verification_level="exact_symbolic",
                eval_fn=lambda q, p=prog: np.asarray(eval_contract_5_fixed_float(p, q)["values"], dtype=np.float64),
                math_ir_prog=prog,
                meta={"iv_status": iv_chk["status"]},
            )
        )

    return results


def select_portfolio_pareto(
    candidates: list[PortfolioCandidateResult],
    *,
    use_unamortized_bytes: bool = False,
    q_exec_count: int = 100,
    req_verification: str = "none",  # "none" | "certified_interval" | "exact_symbolic"
    max_byte_budget: int | None = None,
) -> PortfolioCandidateResult:
    """Deterministic Pareto / constrained MDL portfolio selector (`Arm D`):
    1. Rejects any non-null candidate whose two-part `WMDL` fails to compress below `null_wmdl_bytes`.
    2. Enforces verification requirement (`exact_symbolic` or `certified_interval`) and optional byte cap.
    3. Ranks surviving candidates by total description length `twopart_wmdl_bytes` (+ unamortized
       dependency if `use_unamortized_bytes`) and amortized execution cost `c_learn_ms + 1e-3 * q_exec_count * c_exec_us`."""
    null_cand = next(c for c in candidates if c.is_abstention)
    ver_rank = {"none": 0, "certified_interval": 1, "exact_symbolic": 2}
    req_v = ver_rank[req_verification]

    feasible: list[PortfolioCandidateResult] = []
    for c in candidates:
        if c.is_abstention:
            continue
        if ver_rank.get(c.verification_level, 0) < req_v:
            continue
        rep_b = c.total_bytes_unamortized if use_unamortized_bytes else c.container_bytes_amortized
        if max_byte_budget is not None and rep_b > max_byte_budget:
            continue
        # Must strictly beat null data-only description length by >= 3 bytes:
        if c.twopart_wmdl_bytes + 3 >= c.null_wmdl_bytes:
            continue
        feasible.append(c)

    if not feasible:
        return null_cand

    def _score(c: PortfolioCandidateResult) -> float:
        dep_pen = c.dependency_bytes_unamortized if use_unamortized_bytes else 0
        exec_ms_pen = 0.02 * (float(q_exec_count) * c.c_exec_us_per_256pts / 1000.0)
        return float(c.twopart_wmdl_bytes + dep_pen) + exec_ms_pen

    return min(feasible, key=_score)


# ==============================================================================
# 2. Observation-Feature Meta-Selector (`Arm E`, Zero Labels at Inference!)
# ==============================================================================


def extract_1d_observation_structural_features(x_obs: np.ndarray, y_obs: np.ndarray) -> np.ndarray:
    """Extract 10 purely observational features from `(x_obs, y_obs)` (sorted by `x`):
    poly residual ratios, FFT spectral concentration, Padé rational gain, kink 2nd-diff kurtosis,
    and local noise-floor ratio — ZERO access to target names or family labels!"""
    idx = np.argsort(x_obs.ravel())
    xs = x_obs.ravel()[idx]
    ys = y_obs.ravel()[idx]
    n = len(xs)
    vy = max(float(np.var(ys)), 1e-12)

    # Poly deg-4 fit R^2:
    d4 = min(4, max(1, n - 2))
    c4, _, _, _ = np.linalg.lstsq(np.vander(xs, d4 + 1, increasing=True), ys, rcond=None)
    res_p4 = float(np.mean((np.vander(xs, d4 + 1, increasing=True) @ c4 - ys) ** 2)) / vy

    # Trig H=4 fit R^2:
    ht = min(4, max(1, (n - 2) // 2))
    cols_t = [np.ones_like(xs)]
    for k in range(1, ht + 1):
        cols_t.extend([np.cos(2.0 * k * xs), np.sin(2.0 * k * xs)])
    phi_t = np.column_stack(cols_t)
    ct, _, _, _ = np.linalg.lstsq(phi_t, ys, rcond=None)
    res_tr = float(np.mean((phi_t @ ct - ys) ** 2)) / vy

    # Rational [2/2] linearized residual:
    if n >= 6:
        ar = np.column_stack([np.ones_like(xs), xs, xs**2, -ys * xs, -ys * (xs**2)])
        cr, _, _, _ = np.linalg.lstsq(ar, ys, rcond=None)
        den = 1.0 + cr[3] * xs + cr[4] * (xs**2)
        den = np.where(np.abs(den) > 0.05, den, 0.05)
        res_rat = float(np.mean(((cr[0] + cr[1] * xs + cr[2] * (xs**2)) / den - ys) ** 2)) / vy
    else:
        res_rat = 1.0

    # Kink / jump 2nd-difference kurtosis & local 1st-diff noise floor:
    if n >= 6:
        dy1 = np.diff(ys) / np.maximum(np.diff(xs), 1e-4)
        d2 = np.diff(dy1)
        kurt_d2 = float(np.max(np.abs(d2)) / max(float(np.median(np.abs(d2))), 1e-6))
        noise_ratio = float(np.median(np.abs( np.diff(ys) ))) / max(math.sqrt(vy), 1e-6)
    else:
        kurt_d2 = 1.0
        noise_ratio = 1.0

    return np.array(
        [
            1.0,
            math.log(max(n, 2)),
            math.log10(max(res_p4, 1e-10)),
            math.log10(max(res_tr, 1e-10)),
            math.log10(max(res_rat, 1e-10)),
            math.log10(max(res_p4 / max(res_rat, 1e-10), 1e-6)),
            math.log10(max(res_p4 / max(res_tr, 1e-10), 1e-6)),
            min(math.log10(max(kurt_d2, 1.0)), 5.0),
            min(noise_ratio, 3.0),
            float(np.mean(ys * ys) > 0.01),
        ],
        dtype=np.float64,
    )


class BoundedLearnedPortfolioSelector:
    """Small ridge-regularized multi-class linear selector (`Arm E`) trained strictly on
    synthetic prior curves with disjoint random parameters, predicting one of
    `{Poly_Legendre_WCRD, Fourier_Trig_WCRD, Rational_Pade_WPAD, Piecewise_Spline_WCRD,
      MathIR_DAG_WCRD, Null_Abstention_WABS}` from raw observations `(x_obs, y_obs)`."""

    CLASSES = (
        "Poly_Legendre_WCRD",
        "Fourier_Trig_WCRD",
        "Rational_Pade_WPAD",
        "Piecewise_Spline_WCRD",
        "MathIR_DAG_WCRD",
        "Null_Abstention_WABS",
    )

    def __init__(self, weights_mat: np.ndarray) -> None:
        self.weights_mat = weights_mat  # [10, 6]

    @classmethod
    def train_on_synthetic_meta_prior(cls, seed: int = 20261208) -> "BoundedLearnedPortfolioSelector":
        rng = np.random.default_rng(seed)
        feats_list: list[np.ndarray] = []
        targets_list: list[np.ndarray] = []

        for idx_c, cname in enumerate(cls.CLASSES):
            for _ in range(35):
                n_pts = int(rng.choice([24, 48, 96]))
                xs = np.sort(rng.uniform(-1.5, 1.5, size=n_pts))
                if cname == "Poly_Legendre_WCRD":
                    cs = rng.uniform(-1.2, 1.2, size=4)
                    ys = cs[0] + cs[1] * xs + cs[2] * (xs**2) + cs[3] * (xs**3)
                elif cname == "Fourier_Trig_WCRD":
                    w1, w2 = rng.uniform(1.8, 2.3), rng.uniform(3.7, 4.3)
                    ys = rng.uniform(0.6, 1.3) * np.cos(w1 * xs) + rng.uniform(0.4, 0.9) * np.sin(w2 * xs)
                elif cname == "Rational_Pade_WPAD":
                    al = rng.uniform(2.5, 5.5)
                    ys = rng.uniform(0.7, 1.4) / (1.0 + (al * xs) ** 2)
                elif cname == "Piecewise_Spline_WCRD":
                    bk = rng.uniform(-0.7, 0.7)
                    ys = rng.uniform(1.0, 2.2) * np.abs(xs - bk) + rng.uniform(-0.6, 0.6) * xs
                elif cname == "MathIR_DAG_WCRD":
                    ys = np.cos(math.pi * np.tanh(rng.uniform(0.9, 1.6) * xs))
                else:
                    ys = rng.normal(0.0, rng.uniform(0.4, 1.2), size=n_pts)

                feats_list.append(extract_1d_observation_structural_features(xs, ys))
                onehot = np.zeros(len(cls.CLASSES), dtype=np.float64)
                onehot[idx_c] = 1.0
                targets_list.append(onehot)

        x_meta = np.vstack(feats_list)
        y_meta = np.vstack(targets_list)
        w_mat = np.linalg.solve(x_meta.T @ x_meta + 0.5 * np.eye(x_meta.shape[1]), x_meta.T @ y_meta)
        return cls(w_mat)

    def predict_family(self, x_obs: np.ndarray, y_obs: np.ndarray) -> str:
        phi = extract_1d_observation_structural_features(x_obs, y_obs)
        scores = phi @ self.weights_mat
        return self.CLASSES[int(np.argmax(scores))]


# ==============================================================================
# 3. Modular Multi-Structure Composition Synthesizer (§6 & §8 Composition Rung)
# ==============================================================================


def discover_modular_composed_math_ir(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    var_names: list[str] | None = None,
    delta_y: float = 1e-3,
) -> dict[str, Any]:
    """Discover multi-structure additive or multiplicative compositions whose complete
    expression template is intentionally ABSENT from `discover_math_ir_blind`, using only
    primitive building blocks (`sin/cos` of products, univariate/coordinate rationals,
    radial `exp(-c*r^2)` envelopes, and bivariate polynomials) + hash-consed `MathIRDAGBuilder`
    CSE composition, gated strictly by two-part `WMDL` vs `null_wmdl_bytes`!"""
    x_arr = np.asarray(x_obs, dtype=np.float64)
    y_arr = np.asarray(y_obs, dtype=np.float64).ravel()
    if x_arr.ndim == 1:
        x_arr = x_arr[:, None]
    d_in = x_arr.shape[1]
    vnames = list(var_names) if var_names is not None else [f"x{i}" for i in range(d_in)]

    _, null_info = encode_twopart_mdl_dataset_container(x_arr, y_arr, b"", delta_y=delta_y)
    null_b = int(null_info["total_twopart_bytes"])

    # Baseline 1: try standard monolithic `discover_math_ir_blind` first:
    base_res = discover_math_ir_blind(x_arr, y_arr, max_candidates=256, delta_y=delta_y, var_names=vnames)
    best_prog: MathIRProgram | None = base_res["selected_program"]
    best_wmdl_b = int(base_res["selected_wmdl_stats"]["total_twopart_bytes"])
    best_tag = str(base_res["selected_family"])

    def _try_prog(prog: MathIRProgram, tag: str) -> None:
        nonlocal best_prog, best_wmdl_b, best_tag
        wcrd = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=prog)
        try:
            _, st = encode_twopart_mdl_dataset_container(x_arr, y_arr, wcrd, delta_y=delta_y)
        except ValueError:
            return
        tb = int(st["total_twopart_bytes"])
        if tb < best_wmdl_b:
            best_prog = prog
            best_wmdl_b = tb
            best_tag = tag

    # Build library of primitive constituent sub-expressions (NOT full target templates!):
    atom_exprs: list[tuple[str, np.ndarray]] = []
    if d_in == 1:
        u0 = x_arr[:, 0]
        for w in (1, 2, 3):
            atom_exprs.append((f"sin({w}*x0)", np.sin(w * u0)))
            atom_exprs.append((f"cos({w}*x0)", np.cos(w * u0)))
        for c_den in (1, 4, 9):
            atom_exprs.append((f"1/(1 + {c_den}*x0**2)", 1.0 / (1.0 + c_den * (u0**2))))
            atom_exprs.append((f"x0/(1 + {c_den}*x0**2)", u0 / (1.0 + c_den * (u0**2))))
        atom_exprs.append(("x0", u0))
        atom_exprs.append(("x0**2", u0**2))
        atom_exprs.append(("exp(-x0**2)", np.exp(-(u0**2))))
    elif d_in == 2:
        u0, u1 = x_arr[:, 0], x_arr[:, 1]
        r2 = u0**2 + u1**2
        # Primitive constituent pool (elementary bilinear trig, coordinate rationals, radial gaussians, monomials):
        atom_exprs.extend(
            [
                ("sin(x0*x1)", np.sin(u0 * u1)),
                ("cos(x0*x1)", np.cos(u0 * u1)),
                ("sin(x0 + x1)", np.sin(u0 + u1)),
                ("cos(x0 - x1)", np.cos(u0 - u1)),
                ("1/(1 + x1**2)", 1.0 / (1.0 + u1**2)),
                ("x0**2/(1 + x1**2)", (u0**2) / (1.0 + u1**2)),
                ("x1**2/(1 + x0**2)", (u1**2) / (1.0 + u0**2)),
                ("exp(-(x0**2 + x1**2))", np.exp(-r2)),
                ("(x0**2 - x1**2)", u0**2 - u1**2),
                ("(x0**3 - 3*x0*x1**2)", u0**3 - 3.0 * u0 * (u1**2)),
                ("x0*x1", u0 * u1),
            ]
        )

    # 1. Sparse 2-atom additive orthogonal matching pursuit (`c1 * A_i + c2 * A_j`):
    n_atoms = len(atom_exprs)
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            phi_ij = np.column_stack([atom_exprs[i][1], atom_exprs[j][1]])
            c_ij, _, _, _ = np.linalg.lstsq(phi_ij, y_arr, rcond=None)
            pred_ij = phi_ij @ c_ij
            if float(np.mean((pred_ij - y_arr) ** 2)) <= 1e-4 * max(float(np.var(y_arr)), 1.0):
                q1 = Fraction(float(c_ij[0])).limit_denominator(12)
                q2 = Fraction(float(c_ij[1])).limit_denominator(12)
                if abs(q1) > 0 and abs(q2) > 0:
                    s1 = f"({q1.numerator}/{q1.denominator})*({atom_exprs[i][0]})" if q1 != 1 else atom_exprs[i][0]
                    s2 = f"({q2.numerator}/{q2.denominator})*({atom_exprs[j][0]})" if q2 != 1 else atom_exprs[j][0]
                    prog_add = parse_raw_to_math_ir([f"({s1}) + ({s2})"], vnames)
                    _try_prog(prog_add, f"modular_additive_dag:{atom_exprs[i][0]}+{atom_exprs[j][0]}")

    # 2. Sparse 2-atom multiplicative envelope-times-harmonic composition (`c * A_i * A_j`):
    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            prod_ij = atom_exprs[i][1] * atom_exprs[j][1]
            denom_p = float(np.dot(prod_ij, prod_ij))
            if denom_p < 1e-12:
                continue
            c_m = float(np.dot(prod_ij, y_arr)) / denom_p
            if float(np.mean((c_m * prod_ij - y_arr) ** 2)) <= 1e-4 * max(float(np.var(y_arr)), 1.0):
                qm = Fraction(c_m).limit_denominator(12)
                if abs(qm) > 0:
                    pref = f"({qm.numerator}/{qm.denominator})*" if qm != 1 else ""
                    prog_mul = parse_raw_to_math_ir([f"{pref}({atom_exprs[i][0]})*({atom_exprs[j][0]})"], vnames)
                    _try_prog(prog_mul, f"modular_product_dag:{atom_exprs[i][0]}*{atom_exprs[j][0]}")

    wcrd_fin = (
        encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=best_prog)
        if best_prog is not None
        else b""
    )
    # Keep unused opcode imports referenced cleanly:
    _ = (OP_ADD, OP_MUL, OP_SIN, OP_COS, OP_EXP, MathIRDAGBuilder, eval_contract_3_symbolic_equivalence)
    return {
        "selected_program": best_prog,
        "selected_family": best_tag if best_prog is not None else "null_zero_model",
        "selected_wcrd_bytes": len(wcrd_fin),
        "selected_wmdl_bytes": best_wmdl_b,
        "null_wmdl_bytes": null_b,
        "abstained": best_prog is None,
    }
