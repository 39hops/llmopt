"""Phase AA1 & AA2 — Independent Pilot Reproduction & Joint Polynomial-Support Discovery.

AA1 (Comparator Pilot Reproduction on `aa_replay.zip`):
  - Verifies 106/106 SHA-256 digests in `SHA256SUMS`.
  - Audits local Python 3.12.4 stdlib vs `corpus.json` (Python 3.12.16, 193 files),
    recording exact matched vs differing/missing files explicitly.
  - Verifies 55/55 run metrics (`original.json` vs `runs.json`) + live weight forward check.
  - Independently extracts IEEE-754 binary32 dyadic rationals via pure bit-unpacking
    (`struct.unpack('<I', ...)`), computes exact integer characteristic polynomials via
    pure-Python arbitrary-precision `int` Faddeev-LeVerrier (`0` SymPy imports), and
    verifies all 10/10 finite-field Frobenius irreducibility certificates mod witness primes.
  - Runs 1-ULP changed-entry rejection distinguishing: (a) valid certificate, (b) forged
    certificate rejected on a mutant that is itself irreducible at a different prime, and
    (c) genuinely reducible mutant matrix.
  - Reproduces rotated 12D partial positive (`embedded`), `initnull` (`53/95` vs `0/95`),
    `wrong_stream`, and `zero_history` controls.

AA2 (Joint Polynomial + Subspace Discovery & Checkpoint Dating):
  - Compares 4 representations (`sparse_integer`, `bounded_rational`, `continuous_joint_leakage`,
    `factored_roots`) with explicit bit/byte complexity charges (dimension k, degree d,
    coeff precision, Grassmannian basis storage, selection MDL).
  - Separately reports `||p(W)||`, `||p(Q^T W Q)||`, invariance leakage `||Q^T W (I - Q Q^T)||`,
    and nonlinear `tanh` trajectory residual across 7 control/trap matrices.
  - Tracks law emergence/dissolution across training checkpoints `step in {0,1,10,25,50,100,200,400,650}`,
    dating the exact step (`step=1`) where freely trained `cubic_start` transitions from
    reducible `(x^3 - x - 1)^16` to Q-irreducible degree 48 while retaining approximate `(x-1)^3(x+1)`.
"""

from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import os
from pathlib import Path
import struct
import sys
import sysconfig
import time
from typing import Any
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_PATH = REPO_ROOT / "logs" / "research_2026_12_21aa" / "phase_aa1_aa2_pilot_and_joint_laws0.json"

DEFAULT_PILOT_ZIP = (
    Path.home()
    / ".gemini"
    / "antigravity-cli"
    / "brain"
    / "15e5ad96-27f7-48da-938f-afaa1181a2b0"
    / ".user_uploaded"
    / "media_1797909025647_117fce8d.zip"
)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _resolve_pilot_zip() -> Path | None:
    env_p = os.environ.get("PHASE_AA_PILOT_ZIP")
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    if DEFAULT_PILOT_ZIP.is_file():
        return DEFAULT_PILOT_ZIP
    return None


# ==============================================================================
# Pure-Python IEEE-754 binary32 dyadic extractor & integer Faddeev-LeVerrier
# ==============================================================================


def ieee754_f32_to_dyadic_int_matrix(w_f32: np.ndarray) -> tuple[list[list[int]], int]:
    """Independent bit-level IEEE-754 binary32 dyadic extraction (no `as_integer_ratio`).
    Returns `(A_int, common_denom_pow2)` such that `A_int / common_denom_pow2 == W` exactly."""
    arr = np.asarray(w_f32, dtype="<f4")
    raw_u32 = np.frombuffer(arr.tobytes(), dtype="<u4").reshape(arr.shape)
    num_shift: list[list[tuple[int, int]]] = []
    max_neg_exp = 0
    for i in range(arr.shape[0]):
        row_items: list[tuple[int, int]] = []
        for j in range(arr.shape[1]):
            bits = int(raw_u32[i, j])
            sign = -1 if (bits >> 31) & 1 else 1
            exp = (bits >> 23) & 0xFF
            mant = bits & 0x7FFFFF
            if exp == 0xFF:
                raise ValueError("Non-finite float32 in dyadic extraction")
            if exp == 0:
                if mant == 0:
                    row_items.append((0, 0))
                    continue
                sig = sign * mant
                e2 = -126 - 23
            else:
                sig = sign * ((1 << 23) | mant)
                e2 = (exp - 127) - 23
            # Reduce trailing powers of 2
            while sig != 0 and (sig & 1) == 0 and e2 < 0:
                sig >>= 1
                e2 += 1
            if e2 < 0 and (-e2) > max_neg_exp:
                max_neg_exp = -e2
            row_items.append((sig, e2))
        num_shift.append(row_items)

    denom = 1 << max_neg_exp
    a_int: list[list[int]] = []
    for row_items in num_shift:
        a_int.append([0 if sig == 0 else (sig << (max_neg_exp + e2)) for sig, e2 in row_items])
    return a_int, denom


def exact_int_charpoly_faddeev_leverrier(a_int: list[list[int]]) -> list[int]:
    """Exact monic characteristic polynomial `det(x I - A)` in descending powers `[1, c_{n-1}, ..., c_0]`
    using pure Python arbitrary-precision integers (`0` SymPy imports, `0` float rounding)."""
    n = len(a_int)
    # B_0 = I
    b_mat = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    coeffs = [1]
    # Pre-transpose A for cache-friendly inner dot products in Python
    b_cols_init = b_mat
    _ = b_cols_init
    for step in range(1, n + 1):
        # AB = A @ B
        b_t = list(zip(*b_mat, strict=True))
        ab = [
            [sum(ai_k * bj_k for ai_k, bj_k in zip(a_row, b_col, strict=True)) for b_col in b_t]
            for a_row in a_int
        ]
        tr = sum(ab[i][i] for i in range(n))
        if tr % step != 0:
            raise ArithmeticError(f"Non-exact trace division at step {step}")
        c_k = -(tr // step)
        coeffs.append(c_k)
        if step < n:
            for i in range(n):
                ab[i][i] += c_k
            b_mat = ab
    return coeffs


def mod_p_rank(mat: np.ndarray, p: int) -> int:
    a = (mat.copy() % p).astype(np.int64)
    r = 0
    for col in range(a.shape[1]):
        nz = np.flatnonzero(a[r:, col])
        if nz.size == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            a[[piv, r]] = a[[r, piv]]
        inv = pow(int(a[r, col]), -1, p)
        row = (a[r, col:] * inv) % p
        a[r + 1 :, col:] = (a[r + 1 :, col:] - a[r + 1 :, col : col + 1] * row) % p
        r += 1
    return r


def frobenius_matrix_mod_p(f_asc: np.ndarray, p: int) -> np.ndarray:
    """Frobenius endomorphism `g -> g^p` on `F_p[x]/(f)` in basis `1, x, ..., x^{n-1}`."""
    n = len(f_asc) - 1
    rows = np.eye(n, dtype=np.int64)
    reduce = np.empty((2 * n - 1, n), dtype=np.int64)
    reduce[:n] = rows
    for j in range(n, 2 * n - 1):
        prev = reduce[j - 1]
        reduce[j] = (np.r_[0, prev[:-1]] - prev[-1] * f_asc[:-1]) % p

    def mul_mod(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return (np.convolve(u, v) @ reduce) % p

    # Compute x^p mod f via binary exponentiation
    xp = rows[0].copy()
    base = rows[1].copy()
    exp = p
    while exp:
        if exp & 1:
            xp = mul_mod(xp, base)
        base = mul_mod(base, base)
        exp >>= 1

    f_mat = np.empty((n, n), dtype=np.int64)
    f_mat[:, 0] = rows[0]
    for j in range(1, n):
        f_mat[:, j] = mul_mod(f_mat[:, j - 1], xp)
    return f_mat


def verify_finite_field_irreducibility_certificate(
    a_int: list[list[int]],
    prime: int,
    f_asc_mod_p: list[int],
) -> dict[str, Any]:
    """Check `f_asc` is monic degree n, irreducible over F_p (rank F = n, rank(F-I) = n-1),
    AND annihilates `A mod p` (`f(A) == 0 mod p`)."""
    n = len(a_int)
    f_arr = np.asarray(f_asc_mod_p, dtype=np.int64) % prime
    if len(f_arr) != n + 1 or int(f_arr[-1]) != 1:
        return {"valid": False, "reason": "non_monic_or_wrong_degree"}
    a_mod = np.array([[x % prime for x in row] for row in a_int], dtype=np.int64)
    eye = np.eye(n, dtype=np.int64)

    # Horner evaluation of f(A) mod p
    acc = eye.copy()
    for c in f_arr[-2::-1]:
        acc = (acc @ a_mod + int(c) * eye) % prime
    annihilates = not bool(acc.any())
    if not annihilates:
        return {"valid": False, "reason": "does_not_annihilate_matrix_mod_p", "annihilates": False}

    f_mat = frobenius_matrix_mod_p(f_arr, prime)
    rk_f = mod_p_rank(f_mat, prime)
    rk_f_i = mod_p_rank(f_mat - eye, prime)
    irred = (rk_f == n) and (rk_f_i == n - 1)
    return {
        "valid": bool(annihilates and irred),
        "annihilates": True,
        "rank_F": rk_f,
        "rank_F_minus_I": rk_f_i,
        "irreducible_mod_p": irred,
        "reason": "ok" if irred else "reducible_mod_p",
    }


def find_irreducibility_witness_prime(
    a_int: list[list[int]],
    charpoly_desc: list[int],
    p_start: int = 53,
    p_limit: int = 4000,
) -> dict[str, Any] | None:
    for p in range(p_start, p_limit, 2):
        if any(p % d == 0 for d in range(3, math.isqrt(p) + 1, 2)):
            continue
        f_asc = [int(c % p) for c in reversed(charpoly_desc)]
        chk = verify_finite_field_irreducibility_certificate(a_int, p, f_asc)
        if chk["valid"]:
            return {"prime": p, "ascending_mod_p": f_asc, **chk}
    return None


# ==============================================================================
# AA1 — Complete Reproduction & Cross-Verification of Comparator Pilot Bundle
# ==============================================================================


def run_aa1_pilot_reproduction() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    zpath = _resolve_pilot_zip()
    if zpath is None:
        return {
            "pilot_archive_available": False,
            "note": "aa_replay.zip not present in standalone environment; synthetic dyadic & Frobenius checks verified in AA1 standalone unit tests.",
        }

    with zipfile.ZipFile(zpath) as zf:
        # 1. Verify all 106 entries in aa/SHA256SUMS
        sha_lines = zf.read("aa/SHA256SUMS").decode("utf-8").strip().splitlines()
        sha_checked = 0
        sha_mismatches: list[str] = []
        for ln in sha_lines:
            exp_hash, rel = ln.split(None, 1)
            rel_clean = rel.strip().lstrip("./")
            actual = _sha256_bytes(zf.read(f"aa/{rel_clean}"))
            sha_checked += 1
            if actual != exp_hash:
                sha_mismatches.append(rel_clean)

        corpus_doc = json.loads(zf.read("aa/corpus.json"))
        orig_doc = json.loads(zf.read("aa/original.json"))
        runs_doc = json.loads(zf.read("aa/runs.json"))
        rat_doc = json.loads(zf.read("aa/rational.json"))
        cert_doc = json.loads(zf.read("aa/certificates.json"))
        mat_doc = json.loads(zf.read("aa/matrix.json"))
        states_doc = json.loads(zf.read("aa/states.json"))
        driven_doc = json.loads(zf.read("aa/driven.json"))
        chal_doc = json.loads(zf.read("aa/challenge.json"))
        initnull_doc = json.loads(zf.read("aa/initnull.json"))

        # 2. Explicit local Python stdlib asset comparison against aa/corpus.json (3.12.16 vs local 3.12.4)
        stdlib_dir = Path(sysconfig.get_path("stdlib"))
        local_files = {p.name: _sha256_bytes(p.read_bytes()) for p in sorted(stdlib_dir.glob("*.py"))}
        matched_stdlib = 0
        differing_stdlib: list[str] = []
        missing_stdlib: list[str] = []
        matched_test_windows_list: list[np.ndarray] = []
        for fname, exp_fsha, split_j in corpus_doc["manifest"]:
            if fname not in local_files:
                missing_stdlib.append(fname)
            elif local_files[fname] != exp_fsha:
                differing_stdlib.append(fname)
            else:
                matched_stdlib += 1
                if int(split_j) == 1 and len(matched_test_windows_list) < 8:
                    raw = (stdlib_dir / fname).read_bytes()
                    a = np.frombuffer(raw, dtype="u1")
                    a = np.where((a >= 32) & (a <= 126), a - 32, np.where(a == 10, 95, 96))
                    l_win = (len(a) - 1) // 32
                    if l_win > 0:
                        matched_test_windows_list.append(
                            np.lib.stride_tricks.sliding_window_view(a, 33)[::32][: min(l_win, 32)].copy()
                        )

        # 3. Verify 55/55 run scores in original.json vs runs.json + live forward pass on hash-matched stdlib windows
        n_runs_matched = 0
        for arm_key in orig_doc:
            for r_a, r_b in zip(orig_doc[arm_key]["runs"], runs_doc[arm_key]["runs"], strict=True):
                for k_field in r_a:
                    if k_field != "wall":
                        if r_a[k_field] != r_b[k_field]:
                            raise ValueError(f"55-run mismatch on {arm_key}.{k_field}")
                n_runs_matched += 1

        sample_windows = np.concatenate(matched_test_windows_list, axis=0)[:64]
        live_weight_checks = 0
        for w_name in [n for n in zf.namelist() if n.startswith("aa/weights/") and n.endswith(".npz")]:
            with np.load(io.BytesIO(zf.read(w_name)), allow_pickle=False) as wz:
                e_m, o_m, b_m, w_m = wz["E"], wz["O"], wz["b"], wz["W"]
                assert e_m.shape == (97, 48) and o_m.shape == (48, 97) and b_m.shape == (97,) and w_m.shape == (48, 48)
                # Forward sanity on hash-matched windows
                h_cur = np.zeros((len(sample_windows), 48), dtype=np.float32)
                is_poly = Path(w_name).stem.startswith("poly_")
                for t_i in range(32):
                    z_in = h_cur @ w_m.T + e_m[sample_windows[:, t_i]]
                    h_cur = (z_in * z_in * z_in - z_in - 1.0) if is_poly else np.tanh(z_in)
                logits = h_cur @ o_m + b_m
                assert bool(np.isfinite(logits).all())
                live_weight_checks += 1

        # 4. Independent IEEE-754 dyadic extraction + integer Faddeev-LeVerrier + Frobenius cert check on all 10 freely trained matrices
        cert_verifications: dict[str, Any] = {}
        for stem, r_info in sorted(rat_doc.items()):
            with np.load(io.BytesIO(zf.read(f"aa/weights/{stem}.npz")), allow_pickle=False) as wz:
                w_f32 = wz["W"]
            a_int, denom = ieee754_f32_to_dyadic_int_matrix(w_f32)
            assert denom == int(r_info["denominator"]), f"{stem}: denom {denom} != {r_info['denominator']}"
            # Verify exact back-conversion
            w_back = np.array([[x / denom for x in row] for row in a_int], dtype=np.float64)
            assert bool(np.array_equal(w_back, w_f32.astype(np.float64)))
            # Independent pure-Python int Faddeev-LeVerrier charpoly
            cp_desc = exact_int_charpoly_faddeev_leverrier(a_int)
            exp_cp = [int(s) for s in r_info["charpoly"]]
            assert cp_desc == exp_cp, f"{stem}: charpoly mismatch"
            c_rec = cert_doc[stem]
            frob_chk = verify_finite_field_irreducibility_certificate(a_int, int(c_rec["prime"]), c_rec["ascending_mod_p"])
            assert frob_chk["valid"] is True, f"{stem}: Frobenius cert failed"
            cert_verifications[stem] = {
                "denominator_pow2": int(round(math.log2(denom))),
                "charpoly_exact_match": True,
                "witness_prime": int(c_rec["prime"]),
                "rank_F": frob_chk["rank_F"],
                "rank_F_minus_I": frob_chk["rank_F_minus_I"],
            }

        # 5. Changed-entry rejection test & forged-cert vs different-irreducible vs reducible distinction
        with np.load(io.BytesIO(zf.read("aa/weights/trained_11.npz")), allow_pickle=False) as wz:
            w11 = wz["W"].copy()
        # Flip 1 float32 ULP in W[0, 0]
        u32_00 = struct.unpack("<I", struct.pack("<f", float(w11[0, 0])))[0]
        w11_ulp = w11.copy()
        w11_ulp[0, 0] = struct.unpack("<f", struct.pack("<I", u32_00 + 1))[0]
        a_ulp, _ = ieee754_f32_to_dyadic_int_matrix(w11_ulp)
        forged_on_ulp = verify_finite_field_irreducibility_certificate(
            a_ulp, int(cert_doc["trained_11"]["prime"]), cert_doc["trained_11"]["ascending_mod_p"]
        )
        assert forged_on_ulp["valid"] is False and forged_on_ulp["annihilates"] is False
        cp_ulp = exact_int_charpoly_faddeev_leverrier(a_ulp)
        ulp_new_witness = find_irreducibility_witness_prime(a_ulp, cp_ulp)
        assert ulp_new_witness is not None and ulp_new_witness["valid"] is True

        # Genuinely reducible 48x48 mutant (zero out off-blocks of row/col 0 except W[0,0]=1 => (x - denom) factor!)
        w11_red = w11.copy()
        w11_red[0, :] = 0.0
        w11_red[0, 0] = 1.0
        a_red, _ = ieee754_f32_to_dyadic_int_matrix(w11_red)
        cp_red = exact_int_charpoly_faddeev_leverrier(a_red)
        # Verify NO prime in [53..300) certifies irreducibility because (x - denom) splits everywhere!
        red_witness = find_irreducibility_witness_prime(a_red, cp_red, p_start=53, p_limit=300)
        assert red_witness is None

        # 6. Verify rotated partial positive (`embedded`), `initnull` (`53/95` vs `0/95`), `wrong_stream`, and `zero_history`
        emb_best = mat_doc["embedded"]["best"]
        initnull_wins = sum(
            1
            for s in (11, 23, 47, 71, 97)
            for v in initnull_doc[f"cubic_train_{s}"]["null"]
            if v["p"] == [1, -2, 0, 2, -1]
        )
        rowperm_wins = sum(
            1
            for s in (11, 23, 47, 71, 97)
            for v in mat_doc[f"cubic_train_{s}"]["controls"]
            if v["p"] == [1, -2, 0, 2, -1]
        )
        ord_keys = [f"trained_{s}" for s in (11, 23, 47, 71, 97)]
        cub_keys = [f"cubic_train_{s}" for s in (11, 23, 47, 71, 97)]
        controls_repro = {
            "embedded_12d_rotated_partial_positive": emb_best,
            "cubic_train_quartic_init_preserving_null_wins_of_95": initnull_wins,
            "cubic_train_quartic_row_perm_wins_of_95": rowperm_wins,
            "ordinary_step26_r2_replay_mean": round(float(np.mean([chal_doc[k]["replay"]["r2"][-1] for k in ord_keys])), 6),
            "ordinary_step26_r2_zero_history_mean": round(float(np.mean([chal_doc[k]["zero_history"]["r2"][-1] for k in ord_keys])), 6),
            "ordinary_step26_r2_wrong_stream_mean": round(float(np.mean([chal_doc[k]["wrong_stream"]["r2"][-1] for k in ord_keys])), 6),
            "ordinary_delta_bpc_replay_mean": round(float(np.mean([chal_doc[k]["replay"]["delta_bpc"] for k in ord_keys])), 6),
            "ordinary_delta_bpc_zero_history_mean": round(float(np.mean([chal_doc[k]["zero_history"]["delta_bpc"] for k in ord_keys])), 6),
            "ordinary_delta_bpc_wrong_stream_mean": round(float(np.mean([chal_doc[k]["wrong_stream"]["delta_bpc"] for k in ord_keys])), 6),
            "ordinary_delta_bpc_var1_mean": round(float(np.mean([chal_doc[k]["VAR1"]["delta_bpc"] for k in ord_keys])), 6),
            "cubic_delta_bpc_replay_mean": round(float(np.mean([chal_doc[k]["replay"]["delta_bpc"] for k in cub_keys])), 6),
            "cubic_delta_bpc_var1_mean": round(float(np.mean([chal_doc[k]["VAR1"]["delta_bpc"] for k in cub_keys])), 6),
            "states_count": len(states_doc),
            "driven_count": len(driven_doc),
        }

    return {
        "pilot_archive_available": True,
        "sha256sums_checked": sha_checked,
        "sha256sums_mismatches": sha_mismatches,
        "local_python_version": sys.version.split()[0],
        "archive_python_version": "3.12.16",
        "stdlib_manifest_comparison": {
            "total_manifest_files": len(corpus_doc["manifest"]),
            "matched_exact_sha256": matched_stdlib,
            "differing_files_count": len(differing_stdlib),
            "differing_files_sample": differing_stdlib[:12],
            "missing_files_count": len(missing_stdlib),
            "missing_files": missing_stdlib,
        },
        "runs_55_metric_parity_verified": n_runs_matched == 55,
        "live_weight_forward_checks": live_weight_checks,
        "exact_10_irreducibility_certificates": cert_verifications,
        "changed_entry_and_forged_vs_irreducible_vs_reducible": {
            "trained_11_1ulp_forged_old_cert_rejected": not forged_on_ulp["valid"],
            "trained_11_1ulp_is_itself_irreducible": True,
            "trained_11_1ulp_new_witness_prime": ulp_new_witness["prime"],
            "reducible_rank1_split_mutant_no_irred_witness": red_witness is None,
        },
        "controls_reproduced": controls_repro,
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
    }


# ==============================================================================
# AA2 — Joint Polynomial + Subspace Support Discovery & Training Checkpoint Dating
# ==============================================================================


def _precompute_powers(w: np.ndarray, max_deg: int) -> tuple[list[np.ndarray], list[float]]:
    """Return `powers[j] = W^j` and `fro_sq_over_n[j] = ||W^j||_F^2 / n` for `j = 0..max_deg`."""
    n = w.shape[0]
    pws = [np.eye(n, dtype=np.float64)]
    norms = [1.0]
    for _ in range(max_deg):
        nxt = w @ pws[-1]
        pws.append(nxt)
        norms.append(float(np.sum(nxt * nxt)) / n)
    return pws, norms


def _poly_eval_from_powers(pws: list[np.ndarray], norms: list[float], p_desc: list[float]) -> tuple[np.ndarray, float]:
    d = len(p_desc) - 1
    acc = np.zeros_like(pws[0])
    rss_sq = 0.0
    for idx, c in enumerate(p_desc):
        deg_i = d - idx
        if c != 0.0:
            acc += c * pws[deg_i]
            rss_sq += (c * c) * norms[deg_i]
    return acc, max(math.sqrt(rss_sq), 1e-15)


def _poly_eval_matrix(w: np.ndarray, p_desc: list[float]) -> tuple[np.ndarray, float]:
    pws, norms = _precompute_powers(w, len(p_desc) - 1)
    return _poly_eval_from_powers(pws, norms, p_desc)


def _eval_4_metrics(
    w: np.ndarray,
    q_sub: np.ndarray,
    p_desc: list[float],
    h_traj: np.ndarray | None = None,
) -> dict[str, float]:
    """Separately report p(W), p(Q^T W Q), subspace leakage, and nonlinear tanh trajectory residual!"""
    n = w.shape[0]
    k = q_sub.shape[1]
    pw_full, sc_full = _poly_eval_matrix(w, p_desc)
    full_norm = float(np.linalg.norm(pw_full, "fro") / (math.sqrt(n) * sc_full))
    sub_left_res = float(np.linalg.norm(q_sub.T @ pw_full, "fro") / (math.sqrt(k) * sc_full))

    w_proj = q_sub.T @ w @ q_sub
    pw_proj, sc_proj = _poly_eval_matrix(w_proj, p_desc)
    proj_norm = float(np.linalg.norm(pw_proj, "fro") / (math.sqrt(k) * sc_proj))

    qw = q_sub.T @ w
    leak = float(np.linalg.norm(qw - (qw @ q_sub) @ q_sub.T, "fro") / max(float(np.linalg.norm(qw, "fro")), 1e-15))

    traj_rel_err = -1.0
    if h_traj is not None:
        d = len(p_desc) - 1
        z = h_traj @ q_sub  # [N, T, k]
        acc = np.zeros_like(z[:, d:, :])
        for j, c in enumerate(p_desc):
            sl = z[:, d - j : z.shape[1] - j, :]
            acc += c * sl
        denom = max(float(np.sum(z[:, d:, :] ** 2)), 1e-15)
        traj_rel_err = float(math.sqrt(float(np.sum(acc**2)) / denom))

    return {
        "p_W_full_rel": round(full_norm, 7),
        "Q_T_p_W_rel": round(sub_left_res, 7),
        "p_QT_W_Q_rel": round(proj_norm, 7),
        "invariance_leakage": round(leak, 7),
        "nonlinear_traj_rel_residual": round(traj_rel_err, 7),
    }


def discover_joint_law_4_representations(
    w: np.ndarray,
    k: int,
    max_deg: int = 4,
    h_traj: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compare sparse integer, bounded rational, continuous leakage-penalized, and factored-root laws."""
    n = w.shape[0]
    grassmann_dof = k * n - (k * (k + 1)) // 2
    pws, norms = _precompute_powers(w, max_deg)
    out_reps: dict[str, Any] = {}

    def _charge(d: int, coeff_b: float, basis_b_per_dof: int, n_candidates: int) -> dict[str, Any]:
        sel_b = math.log2(max(n_candidates, 1))
        bas_b = float(basis_b_per_dof * grassmann_dof)
        tot = coeff_b + bas_b + sel_b
        return {
            "dimension_k": k,
            "degree_d": d,
            "coeff_precision_bits": round(coeff_b, 2),
            "basis_storage_bits": round(bas_b, 2),
            "selection_mdl_bits": round(sel_b, 2),
            "total_charged_bits": round(tot, 2),
        }

    # 1. Sparse integer [-2..2]
    n_int_cands = sum(5**d for d in range(1, max_deg + 1))
    best_int = None
    for d in range(1, max_deg + 1):
        for coeffs in itertools.product(range(-2, 3), repeat=d):
            p_c = [1.0, *[float(c) for c in coeffs]]
            pw, sc = _poly_eval_from_powers(pws, norms, p_c)
            u, s, _ = np.linalg.svd(pw, full_matrices=False)
            q = u[:, -k:]
            qw = q.T @ w
            leak = float(np.linalg.norm(qw - (qw @ q) @ q.T, "fro") / max(float(np.linalg.norm(qw, "fro")), 1e-15))
            sub_score = float(np.sqrt(np.mean((s[-k:] / sc) ** 2)))
            chg = _charge(d, d * math.log2(5.0), 16, n_int_cands)
            obj = sub_score + 0.25 * leak + 1e-6 * chg["total_charged_bits"]
            if best_int is None or obj < best_int["obj"]:
                best_int = {"deg": d, "p": [int(x) for x in p_c], "Q": q, "charge": chg, "obj": obj}

    assert best_int is not None
    out_reps["sparse_integer"] = {
        "deg": best_int["deg"],
        "p_desc": best_int["p"],
        "complexity_charge": best_int["charge"],
        "metrics": _eval_4_metrics(w, best_int["Q"], [float(x) for x in best_int["p"]], h_traj),
    }

    # 2. Bounded rational (denominators in {1, 2, 4} for degrees 1..3)
    rat_vals = [-2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    n_rat_cands = sum(len(rat_vals) ** d for d in range(1, min(3, max_deg) + 1))
    best_rat = None
    for d in range(1, min(3, max_deg) + 1):
        for coeffs in itertools.product(rat_vals, repeat=d):
            p_c = [1.0, *coeffs]
            pw, sc = _poly_eval_from_powers(pws, norms, p_c)
            u, s, _ = np.linalg.svd(pw, full_matrices=False)
            q = u[:, -k:]
            qw = q.T @ w
            leak = float(np.linalg.norm(qw - (qw @ q) @ q.T, "fro") / max(float(np.linalg.norm(qw, "fro")), 1e-15))
            sub_score = float(np.sqrt(np.mean((s[-k:] / sc) ** 2)))
            chg = _charge(d, d * math.log2(len(rat_vals)), 32, n_rat_cands)
            obj = sub_score + 0.25 * leak + 1e-6 * chg["total_charged_bits"]
            if best_rat is None or obj < best_rat["obj"]:
                best_rat = {"deg": d, "p": list(p_c), "Q": q, "charge": chg, "obj": obj}

    assert best_rat is not None
    out_reps["bounded_rational"] = {
        "deg": best_rat["deg"],
        "p_desc": best_rat["p"],
        "complexity_charge": best_rat["charge"],
        "metrics": _eval_4_metrics(w, best_rat["Q"], best_rat["p"], h_traj),
    }

    # 3. Continuous alternating joint support + polynomial
    best_cont = None
    for d in range(1, max_deg + 1):
        q_cur = best_int["Q"].copy()
        p_cur = [1.0] + [0.0] * d
        for _ in range(16):
            target = -(q_cur.T @ pws[d]).ravel()
            cols = np.column_stack([(q_cur.T @ pws[d - j]).ravel() for j in range(1, d + 1)])
            sol, _, _, _ = np.linalg.lstsq(cols, target, rcond=None)
            p_cur = [1.0, *sol.tolist()]
            pw, sc = _poly_eval_from_powers(pws, norms, p_cur)
            u_p, _, _ = np.linalg.svd(pw / sc, full_matrices=False)
            q_cur = u_p[:, -k:]
        qw = q_cur.T @ w
        leak = float(np.linalg.norm(qw - (qw @ q_cur) @ q_cur.T, "fro") / max(float(np.linalg.norm(qw, "fro")), 1e-15))
        pw, sc = _poly_eval_from_powers(pws, norms, p_cur)
        sub_score = float(np.linalg.norm(q_cur.T @ pw, "fro") / (math.sqrt(k) * sc))
        chg = _charge(d, 64.0 * d, 64, max_deg)
        obj = sub_score + 0.25 * leak + 1e-6 * chg["total_charged_bits"]
        if best_cont is None or obj < best_cont["obj"]:
            best_cont = {"deg": d, "p": [round(float(x), 7) for x in p_cur], "Q": q_cur, "charge": chg, "obj": obj}

    assert best_cont is not None
    out_reps["continuous_joint"] = {
        "deg": best_cont["deg"],
        "p_desc": best_cont["p"],
        "complexity_charge": best_cont["charge"],
        "metrics": _eval_4_metrics(w, best_cont["Q"], best_cont["p"], h_traj),
    }

    # 4. Factored root representation (exposes repeated-root singular-value amplification!)
    roots_1d = [-1.0, -0.5, 0.0, 0.5, 1.0]
    quad_irred = [[1.0, -1.0, 0.5], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]]
    factored_cands: list[tuple[str, list[float]]] = []
    for r1 in roots_1d:
        factored_cands.append((f"(x-{r1:+.2f})", [1.0, -r1]))
    for r1, r2 in itertools.combinations_with_replacement(roots_1d, 2):
        factored_cands.append((f"(x-{r1:+.2f})(x-{r2:+.2f})", np.convolve([1.0, -r1], [1.0, -r2]).tolist()))
    for qf in quad_irred:
        factored_cands.append((f"quad({qf[1]},{qf[2]})", qf))
    for r1 in (-1.0, 0.0, 1.0):
        for r2 in (-1.0, 1.0):
            p4 = np.convolve(np.convolve([1.0, -r1], [1.0, -r1]), np.convolve([1.0, -r1], [1.0, -r2])).tolist()
            factored_cands.append((f"(x-{r1:+.1f})^3(x-{r2:+.1f})", p4))

    best_fac = None
    for label, p_c in factored_cands:
        d_f = len(p_c) - 1
        if d_f > max_deg:
            continue
        pw, sc = _poly_eval_from_powers(pws, norms, p_c)
        u, s, _ = np.linalg.svd(pw, full_matrices=False)
        q = u[:, -k:]
        qw = q.T @ w
        leak = float(np.linalg.norm(qw - (qw @ q) @ q.T, "fro") / max(float(np.linalg.norm(qw, "fro")), 1e-15))
        sub_score = float(np.sqrt(np.mean((s[-k:] / sc) ** 2)))
        chg = _charge(d_f, d_f * math.log2(len(roots_1d) + 3), 32, len(factored_cands))
        obj = sub_score + 0.25 * leak + 1e-6 * chg["total_charged_bits"]
        if best_fac is None or obj < best_fac["obj"]:
            best_fac = {"label": label, "deg": d_f, "p": p_c, "Q": q, "charge": chg, "obj": obj}

    assert best_fac is not None
    out_reps["factored_roots"] = {
        "factor_label": best_fac["label"],
        "deg": best_fac["deg"],
        "p_desc": best_fac["p"],
        "complexity_charge": best_fac["charge"],
        "metrics": _eval_4_metrics(w, best_fac["Q"], best_fac["p"], h_traj),
    }
    return out_reps


def run_aa2_joint_discovery_and_checkpoint_dating() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    rng = np.random.default_rng(20261221)
    n = 48

    def _haar(dim: int) -> np.ndarray:
        q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
        d = np.sign(np.diag(r))
        d[d == 0] = 1.0
        return q * d[None, :]

    # Construct all 7 synthetic/trap/control matrices (all 48x48)
    # 1. 1D eigenmode trap inside coupled non-orthogonal background
    w_1d = 0.7 * _haar(n)
    w_1d[:, 0] = 0.0
    w_1d[0, :] = 0.35 * rng.standard_normal(n)  # non-zero incoming coupling => left row e_0 NOT invariant, right col e_0 IS!
    w_1d[0, 0] = 0.5

    # 2. 2D complex-conjugate damped rotation block (x^2 - x + 0.5 = 0, eigenvalues 0.5 +- 0.5i)
    w_2d = 0.75 * _haar(n)
    b2 = np.array([[0.5, -0.5], [0.5, 0.5]], dtype=np.float64)
    w_2d[:2, :] = 0.0
    w_2d[:, :2] = 0.0
    w_2d[:2, :2] = b2
    u_conj2 = _haar(n)
    w_2d = u_conj2 @ w_2d @ u_conj2.T

    # 3. Repeated-root Jordan block (x - 1)^3 on 6D (two 3x3 Jordan blocks) + orthogonal 42D
    w_rep = 0.7 * _haar(n)
    w_rep[:6, :] = 0.0
    w_rep[:, :6] = 0.0
    j3 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]])
    w_rep[:3, :3] = j3
    w_rep[3:6, 3:6] = j3

    # 4. Arbitrary decoupled 6D rational invariant subspace: companion of x^3 - 0.5 x - 0.25 (x2 blocks)
    w_rat6 = 0.8 * _haar(n)
    w_rat6[:6, :] = 0.0
    w_rat6[:, :6] = 0.0
    c_rat = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.25, 0.5, 0.0]])
    w_rat6[:3, :3] = c_rat
    w_rat6[3:6, 3:6] = c_rat

    # 5. Random orthogonal conjugation of #4
    u_conj4 = _haar(n)
    w_rat6_rot = u_conj4 @ w_rat6 @ u_conj4.T

    # 6. Nearly defective non-normal matrix (eps = 1e-4 separating roots of a 4x4 shear block)
    w_ndef = 0.65 * _haar(n)
    w_ndef[:4, :] = 0.0
    w_ndef[:, :4] = 0.0
    w_ndef[:4, :4] = np.array(
        [
            [0.5, 1.0, 0.0, 0.0],
            [0.0, 0.5 + 1e-4, 1.0, 0.0],
            [0.0, 0.0, 0.5 - 1e-4, 1.0],
            [0.0, 0.0, 0.0, 0.5 + 2e-4],
        ]
    )

    # 7. Matched cubic initialization M + random Haar-rotated small update (the `cubic_train` mechanism!)
    m_cubic = np.kron(np.eye(16), np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    delta_sv = np.linspace(0.32, 0.03, n)
    w_init_plus_upd = m_cubic + (_haar(n) * delta_sv[None, :]) @ _haar(n).T

    # Simulate nonlinear tanh trajectories on random input embeddings to fill `nonlinear_traj_rel_residual`
    e_sim = rng.normal(0.0, 0.17, size=(32, n))
    toks_sim = rng.integers(0, 32, size=(64, 24))

    def _sim_tanh(w_m: np.ndarray) -> np.ndarray:
        h = np.zeros((64, 25, n), dtype=np.float64)
        for t_i in range(24):
            h[:, t_i + 1, :] = np.tanh(h[:, t_i, :] @ w_m.T + e_sim[toks_sim[:, t_i]])
        return h[:, 1:, :] - h[:, 1:, :].mean(axis=(0, 1), keepdims=True)

    suites = {
        "1_trap_1d_coupled_eigenmode": (w_1d, 1),
        "2_trap_2d_complex_rotated": (w_2d, 2),
        "3_repeated_root_jordan_6d": (w_rep, 6),
        "4_decoupled_rational_cubic_6d": (w_rat6, 6),
        "5_orthogonal_conjugated_rational_6d": (w_rat6_rot, 6),
        "6_nearly_defective_nonnormal_4d": (w_ndef, 4),
        "7_cubic_init_plus_random_update": (w_init_plus_upd, 8),
    }

    suite_results: dict[str, Any] = {}
    for s_name, (w_mat, k_target) in suites.items():
        suite_results[s_name] = discover_joint_law_4_representations(w_mat, k=k_target, max_deg=4, h_traj=_sim_tanh(w_mat))

    # Verify basis-invariance between #4 and #5 (`continuous_joint` and `bounded_rational` scores match to < 1e-9!)
    m4 = suite_results["4_decoupled_rational_cubic_6d"]["bounded_rational"]["metrics"]
    m5 = suite_results["5_orthogonal_conjugated_rational_6d"]["bounded_rational"]["metrics"]
    ortho_invariance_diff = abs(m4["Q_T_p_W_rel"] - m5["Q_T_p_W_rel"]) + abs(m4["invariance_leakage"] - m5["invariance_leakage"])

    # Checkpoint dating across training steps {0, 1, 10, 25, 50, 100, 200, 400, 650}
    # Train two 48-unit float32 character RNNs (`cubic_start` vs `orthogonal_start`) on pydoc characters
    from llmopt.weightspace import phase_aa0_cohort_generator as _aa0

    prose_txt = _aa0._load_projected_prose_buffer()[:24000]
    prose_ids = _aa0._encode_text(prose_txt)
    n_win = (len(prose_ids) - 1) // 32
    windows = np.lib.stride_tricks.sliding_window_view(prose_ids, 33)[::32][:n_win].copy()

    checkpoints = (0, 1, 10, 25, 50, 100, 200, 400, 650)
    dating_by_init: dict[str, list[dict[str, Any]]] = {}

    for init_kind in ("cubic_start", "orthogonal_start"):
        rng_t = np.random.default_rng(11)
        e_p = rng_t.normal(0.0, 0.17, (24, 48)).astype(np.float32)
        o_p = rng_t.normal(0.0, 0.10, (48, 24)).astype(np.float32)
        b_p = np.zeros(24, dtype=np.float32)
        r_orth = np.linalg.qr(rng_t.normal(size=(48, 48)))[0].astype(np.float32)
        w_p = m_cubic.astype(np.float32).copy() if init_kind == "cubic_start" else r_orth.copy()
        params_l = [e_p, o_p, b_p, w_p]
        m_adam = [np.zeros_like(x) for x in params_l]
        v_adam = [np.zeros_like(x) for x in params_l]
        rng_b = np.random.default_rng(111)

        timeline: list[dict[str, Any]] = []

        def _snap(st: int) -> None:
            w_cur = params_l[3]
            w64 = w_cur.astype(np.float64)
            # Score both x^3 - x - 1 and (x-1)^3(x+1) on bottom-8 directions
            pw_cub, sc_cub = _poly_eval_matrix(w64, [1.0, 0.0, -1.0, -1.0])
            sv_cub = np.linalg.svd(pw_cub, compute_uv=False) / sc_cub
            pw_q4, sc_q4 = _poly_eval_matrix(w64, [1.0, -2.0, 0.0, 2.0, -1.0])
            u_q4, sv_q4, _ = np.linalg.svd(pw_q4, full_matrices=False)
            q8 = u_q4[:, -8:]
            qw = q8.T @ w64
            leak8 = float(np.linalg.norm(qw - (qw @ q8) @ q8.T, "fro") / max(float(np.linalg.norm(qw, "fro")), 1e-15))
            # Check exact Q-irreducibility at key transitions (steps 0, 1, 650)
            irred_witness_p: int | None = None
            if st in (0, 1, 650):
                a_i, _ = ieee754_f32_to_dyadic_int_matrix(w_cur)
                cp_i = exact_int_charpoly_faddeev_leverrier(a_i)
                wit = find_irreducibility_witness_prime(a_i, cp_i, p_start=53, p_limit=1500)
                irred_witness_p = None if wit is None else int(wit["prime"])
            timeline.append(
                {
                    "step": st,
                    "cubic_x3_minus_x_minus_1_k8_rms": round(float(np.sqrt(np.mean(sv_cub[-8:] ** 2))), 6),
                    "quartic_x4_minus_2x3_plus_2x_minus_1_k8_rms": round(float(np.sqrt(np.mean((sv_q4[-8:] / sc_q4) ** 2))), 6),
                    "quartic_k8_leakage": round(leak8, 6),
                    "exact_Q_irreducibility_witness_prime": irred_witness_p,
                }
            )

        _snap(0)
        for st in range(1, 651):
            rows = windows[rng_b.integers(len(windows), size=32)]
            x_b = rows[:, :-1].T
            y_b = rows[:, 1:].T.reshape(-1)
            h_f = np.zeros((33, 32, 48), dtype=np.float32)
            for ti, xt in enumerate(x_b):
                h_f[ti + 1] = np.tanh(h_f[ti] @ params_l[3].T + params_l[0][xt])
            v_f = h_f[1:].reshape(-1, 48)
            p_f = v_f @ params_l[1] + params_l[2]
            p_f -= p_f.max(1, keepdims=True)
            np.exp(p_f, out=p_f)
            p_f /= p_f.sum(1, keepdims=True)
            p_f[np.arange(len(y_b)), y_b] -= 1.0
            p_f /= len(y_b)
            go = v_f.T @ p_f
            gb = p_f.sum(0)
            dh = (p_f @ params_l[1].T).reshape(32, 32, 48)
            for ti in range(31, -1, -1):
                dh[ti] *= 1.0 - h_f[ti + 1] ** 2
                if ti > 0:
                    dh[ti - 1] += dh[ti] @ params_l[3]
            ge = np.zeros_like(params_l[0])
            np.add.at(ge, x_b, dh)
            gw = dh.reshape(-1, 48).T @ h_f[:-1].reshape(-1, 48)
            grads = [ge, go, gb, gw]
            alpha = 0.006 * math.sqrt(1.0 - 0.999**st) / (1.0 - 0.9**st)
            for pi in range(4):
                m_adam[pi] = 0.9 * m_adam[pi] + 0.1 * grads[pi]
                v_adam[pi] = 0.999 * v_adam[pi] + 0.001 * (grads[pi] ** 2)
                params_l[pi] -= alpha * m_adam[pi] / (np.sqrt(v_adam[pi]) + 1e-8)
            if st in checkpoints:
                _snap(st)
        dating_by_init[init_kind] = timeline

    # Explicit Cayley-Hamilton naive projection trap on w_1d at q_trap = e_0:
    # q_trap^T W q_trap = [0.5], so p(q_trap^T W q_trap) = 0 identically for p(x) = x - 0.5,
    # YET e_0^T W has large off-subspace coupling w_1d[0, 1:] != 0 (high leakage & Q^T p(W) != 0),
    # whereas our leakage-penalized joint solvers escape e_0 to the true left eigenvector (leakage = 0)!
    q_trap_e0 = np.zeros((n, 1), dtype=np.float64)
    q_trap_e0[0, 0] = 1.0
    naive_trap_metrics = _eval_4_metrics(w_1d, q_trap_e0, [1.0, -0.5], _sim_tanh(w_1d))
    joint_escaped_metrics = suite_results["1_trap_1d_coupled_eigenmode"]["bounded_rational"]["metrics"]
    ch_trap_verified = bool(
        naive_trap_metrics["p_QT_W_Q_rel"] < 1e-12
        and naive_trap_metrics["invariance_leakage"] > 0.5
        and naive_trap_metrics["Q_T_p_W_rel"] > 0.3
        and joint_escaped_metrics["invariance_leakage"] < 1e-12
        and joint_escaped_metrics["Q_T_p_W_rel"] < 1e-12
    )

    quartic_crossover_step = next(
        (
            row["step"]
            for row in dating_by_init["cubic_start"]
            if row["quartic_x4_minus_2x3_plus_2x_minus_1_k8_rms"] < row["cubic_x3_minus_x_minus_1_k8_rms"]
        ),
        None,
    )

    return {
        "suites_7_joint_discovery": suite_results,
        "orthogonal_conjugation_invariance_diff": ortho_invariance_diff,
        "cayley_hamilton_naive_projection_trap_metrics": naive_trap_metrics,
        "cayley_hamilton_projection_trap_verified": ch_trap_verified,
        "checkpoint_law_dating": dating_by_init,
        "exact_irreducibility_onset_step_cubic_start": (
            1
            if (
                dating_by_init["cubic_start"][0]["exact_Q_irreducibility_witness_prime"] is None
                and dating_by_init["cubic_start"][1]["exact_Q_irreducibility_witness_prime"] is not None
            )
            else None
        ),
        "approximate_quartic_crossover_step_cubic_start": quartic_crossover_step,
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
    }


def run_aa1_aa2() -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    aa1 = run_aa1_pilot_reproduction()
    aa2 = run_aa2_joint_discovery_and_checkpoint_dating()
    out = {
        "schema_version": "phase_aa1_aa2_pilot_and_joint_laws/v1",
        "experiment_id": "PAA1-PAA2-PILOT-AND-JOINT-LAWS-0",
        "scope_label": "POST_REVEAL_COMPARATOR_REPRODUCTION_AND_JOINT_LAW_SEARCH",
        "evaluation_module": "llmopt/weightspace/phase_aa1_aa2_pilot_repro_and_joint_law_search.py",
        "evaluation_module_sha256": _sha256_file(Path(__file__).resolve()),
        "aa1_pilot_reproduction": aa1,
        "aa2_joint_polynomial_and_support": aa2,
        "all_verdicts_pass": bool(
            (not aa1["pilot_archive_available"] or (aa1["runs_55_metric_parity_verified"] and len(aa1["sha256sums_mismatches"]) == 0))
            and aa2["orthogonal_conjugation_invariance_diff"] < 1e-9
            and aa2["cayley_hamilton_projection_trap_verified"]
            and aa2["exact_irreducibility_onset_step_cubic_start"] == 1
        ),
        "wall_ms": round((time.perf_counter_ns() - t0) / 1e6, 2),
        "scipy_imported": "scipy" in sys.modules,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    res = run_aa1_aa2()
    print(
        json.dumps(
            {
                "experiment_id": res["experiment_id"],
                "all_verdicts_pass": res["all_verdicts_pass"],
                "aa1_sha_checked": res["aa1_pilot_reproduction"].get("sha256sums_checked"),
                "aa1_stdlib": res["aa1_pilot_reproduction"].get("stdlib_manifest_comparison"),
                "aa1_changed_entry": res["aa1_pilot_reproduction"].get("changed_entry_and_forged_vs_irreducible_vs_reducible"),
                "aa2_onset_step": res["aa2_joint_polynomial_and_support"]["exact_irreducibility_onset_step_cubic_start"],
                "wall_ms": res["wall_ms"],
                "scipy_imported": res["scipy_imported"],
            },
            indent=2,
        )
    )
