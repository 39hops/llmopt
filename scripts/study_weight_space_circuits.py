"""WEIGHT-CIRCUIT-1 & EXACT-OPT-HILBERT-0 constructive mathematical studies.

Part 1 (WEIGHT-CIRCUIT-1):
  Separates superficial layerwise weight-norm footprints from genuine cross-layer
  functional circuitry on 1 -> 16 -> 16 -> 1 tanh MLPs across n=3 paired seeds:
    - Regime U: unconstrained Adam subject MLPs
    - Regime N: sphere-projected exact norm-matched subject MLPs
      (||W1||_F=6.0, ||b1||_2=4.0, ||W2||_F=6.0, ||b2||_2=2.0, ||W3||_F=3.0, b3=0)
  Evaluates ScalarNorms6, ScalarNormSpec14, WeightReaderAug, CanonicalWeightReader,
  GaugePolyPaths17, and GaugeCircuitProbe22 across intact MLPs, hyperoctahedral
  gauge twins G in (Z_2^16 x| S_16)^2, and row-destroyed MLPs R(p1, p2).

Part 2 (EXACT-OPT-HILBERT-0):
  Separates bit-identical determinism, rounding placement, iterative conditioning
  barriers (fp64 GD & CG), and exact rational elimination bit-growth on Hilbert
  normal systems n in {4, 6, 8}.
"""
from __future__ import annotations

import fractions
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from llmopt.weightspace.circuits import (  # noqa: E402
    apply_hyperoctahedral_gauge,
    apply_row_only_perm,
    extract_gauge_circuit22,
    extract_gauge_poly_paths17,
)
from llmopt.weightspace.reader import (  # noqa: E402
    _LAYER_IDS,
    HIDDEN,
    WeightReader,
    tokenize,
)
from llmopt.weightspace.subjects import canonicalize, forward, permute_hidden  # noqa: E402

FAMILIES_4 = ("sin", "cos2", "leg_p2", "leg_p3")
NORM_TARGETS = (6.0, 4.0, 6.0, 2.0, 3.0)  # ||W1||, ||b1||, ||W2||, ||b2||, ||W3|| (b3 = 0)
OUT_DIR = REPO / "logs/research_2026_12_02"


@dataclass
class CircSubject:
    family: str
    label: int
    coeffs: tuple[float, float, float]
    weights: list[torch.Tensor]
    fit_mse: float


def eval_target_4(family: str, coeffs: tuple[float, float, float], x: torch.Tensor) -> torch.Tensor:
    a, w, phi = coeffs
    u = x / 2.0
    if family == "sin":
        return a * torch.sin(w * math.pi * u + 0.35 * phi)
    if family == "cos2":
        return a * torch.cos(1.3 * w * math.pi * u + 0.35 * phi)
    if family == "leg_p2":
        z = u + 0.15 * phi
        return a * 0.5 * (3.0 * z.pow(2) - 1.0)
    if family == "leg_p3":
        z = u + 0.15 * phi
        return a * 0.5 * (5.0 * z.pow(3) - 3.0 * z)
    raise ValueError(family)


def draw_coeffs_4(rng: random.Random) -> tuple[float, float, float]:
    amp = round(rng.uniform(0.7, 1.5) * rng.choice((-1.0, 1.0)), 4)
    freq = round(rng.uniform(0.75, 1.25), 4)
    phase = round(rng.uniform(-0.6, 0.6), 4)
    return (amp, freq, phase)


def project_batch_norms_inplace(bw: list[torch.Tensor]) -> None:
    with torch.no_grad():
        for idx, target in enumerate(NORM_TARGETS):
            flat = bw[idx].reshape(bw[idx].shape[0], -1)
            nrm = flat.norm(dim=1).clamp(min=1e-12)
            scale = (target / nrm).view(-1, *([1] * (bw[idx].ndim - 1)))
            bw[idx].mul_(scale)
        bw[5].zero_()


def fit_batch_mlps(
    specs: list[tuple[str, int, tuple[float, float, float], int]],
    norm_matched: bool,
    steps: int = 500,
) -> tuple[list[list[torch.Tensor]], list[float]]:
    bsz = len(specs)
    dims = [(HIDDEN, 1), (HIDDEN,), (HIDDEN, HIDDEN), (HIDDEN,), (1, HIDDEN), (1,)]
    init_per_idx: list[list[torch.Tensor]] = [[] for _ in range(6)]
    x = torch.linspace(-2.0, 2.0, 128)[:, None]
    ys = []

    for fam, _lbl, coeffs, tseed in specs:
        gen = torch.Generator().manual_seed(tseed)
        for k, d in enumerate(dims):
            init_per_idx[k].append(torch.randn(d, generator=gen) * (0.7 / math.sqrt(d[-1])))
        ys.append(eval_target_4(fam, coeffs, x))

    bw = [torch.stack(init_per_idx[k]).detach() for k in range(6)]
    if norm_matched:
        project_batch_norms_inplace(bw)
    for t in bw:
        t.requires_grad_(True)

    y_batch = torch.stack(ys)  # [B, 128, 1]
    scale_batch = y_batch.abs().mean(dim=(1, 2), keepdim=True).clamp(min=0.4)
    xg = x[None, :, :].expand(bsz, -1, -1)  # [B, 128, 1]

    params = bw[:5] if norm_matched else bw
    opt = torch.optim.Adam(params, lr=0.03)

    for _ in range(steps):
        h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
        h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
        pred = torch.bmm(h2, bw[4].transpose(1, 2)) + (
            0.0 if norm_matched else bw[5][:, None, :]
        )
        losses = ((pred - y_batch) / scale_batch).pow(2).mean(dim=(1, 2))
        opt.zero_grad()
        losses.sum().backward()
        opt.step()
        if norm_matched:
            project_batch_norms_inplace(bw)

    with torch.no_grad():
        h1 = torch.tanh(torch.bmm(xg, bw[0].transpose(1, 2)) + bw[1][:, None, :])
        h2 = torch.tanh(torch.bmm(h1, bw[2].transpose(1, 2)) + bw[3][:, None, :])
        pred = torch.bmm(h2, bw[4].transpose(1, 2)) + bw[5][:, None, :]
        final_mses = ((pred - y_batch) / scale_batch).pow(2).mean(dim=(1, 2)).tolist()

    out_ws = [
        [bw[k][b].detach().clone() for k in range(6)]
        for b in range(bsz)
    ]
    return out_ws, [float(m) for m in final_mses]


def build_paired_split(
    n_subjects: int,
    seed: int,
    split_tag: str,
    exclude: set[tuple[str, tuple[float, float, float]]],
) -> tuple[list[CircSubject], list[CircSubject]]:
    need_per_fam = n_subjects // len(FAMILIES_4)
    by_fam_u: dict[int, list[CircSubject]] = {k: [] for k in range(len(FAMILIES_4))}
    by_fam_n: dict[int, list[CircSubject]] = {k: [] for k in range(len(FAMILIES_4))}

    round_idx = 0
    while any(len(by_fam_u[k]) < need_per_fam for k in range(len(FAMILIES_4))):
        cand_specs = []
        for k, fam in enumerate(FAMILIES_4):
            rem = need_per_fam - len(by_fam_u[k])
            for m in range(max(0, rem * 2)):
                rng = random.Random(f"wc1-{split_tag}-{fam}-{seed}-{round_idx}-{m}")
                coeffs = draw_coeffs_4(rng)
                if (fam, coeffs) in exclude:
                    continue
                exclude.add((fam, coeffs))
                cand_specs.append((fam, k, coeffs, rng.randrange(2**31)))
        round_idx += 1
        if not cand_specs:
            continue
        ws_u, mses_u = fit_batch_mlps(cand_specs, norm_matched=False)
        ws_n, mses_n = fit_batch_mlps(
            [(f, k, c, ts + 17) for f, k, c, ts in cand_specs], norm_matched=True
        )
        for idx, (fam, k, coeffs, _) in enumerate(cand_specs):
            if len(by_fam_u[k]) < need_per_fam and mses_u[idx] < 0.008 and mses_n[idx] < 0.008:
                by_fam_u[k].append(CircSubject(fam, k, coeffs, ws_u[idx], mses_u[idx]))
                by_fam_n[k].append(CircSubject(fam, k, coeffs, ws_n[idx], mses_n[idx]))
        if round_idx > 10:
            raise RuntimeError("Exceeded max batch rounds in build_paired_split")

    subs_u: list[CircSubject] = []
    subs_n: list[CircSubject] = []
    for i in range(need_per_fam):
        for k in range(len(FAMILIES_4)):
            subs_u.append(by_fam_u[k][i])
            subs_n.append(by_fam_n[k][i])
    return subs_u, subs_n


def extract_norms6(weights: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor([float(t.norm()) for t in weights], dtype=torch.float32)


def extract_norm_spec14(weights: list[torch.Tensor]) -> torch.Tensor:
    w1, b1, w2, b2, w3, b3 = weights
    sv = torch.linalg.svdvals(w2)
    return torch.tensor(
        [
            float(w1.norm()),
            float(b1.norm()),
            float(w2.norm()),
            float(b2.norm()),
            float(w3.norm()),
            float(b3.norm()),
            float(sv[0]),
            float(sv[1]),
            float(sv[2]),
            float(sv[3]),
            float(w1.abs().mean()),
            float(b1.abs().mean()),
            float(w2.abs().mean()),
            float(w3.abs().mean()),
        ],
        dtype=torch.float32,
    )


def train_and_eval_feature_mlp(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    eval_sets: dict[str, torch.Tensor],
    y_te: torch.Tensor,
    seed: int,
    n_classes: int = 4,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    mu = x_tr.mean(dim=0, keepdim=True)
    sd = x_tr.std(dim=0, keepdim=True)
    # Zero out constant features cleanly rather than amplifying fp32 rounding noise!
    inv_sd = torch.where(sd > 1e-4, 1.0 / sd.clamp(min=1e-4), torch.zeros_like(sd))
    x_tr_n = ((x_tr - mu) * inv_sd).clamp(-10.0, 10.0)

    clf = nn.Sequential(
        nn.Linear(x_tr.shape[1], 64),
        nn.GELU(),
        nn.Linear(64, 64),
        nn.GELU(),
        nn.Linear(64, n_classes),
    )
    opt = torch.optim.AdamW(clf.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(250):
        logits = clf(x_tr_n)
        loss = nn.functional.cross_entropy(logits, y_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()

    clf.eval()
    accs: dict[str, float] = {}
    preds: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, x_ev in eval_sets.items():
            x_ev_n = ((x_ev - mu) * inv_sd).clamp(-10.0, 10.0)
            pr = clf(x_ev_n).argmax(dim=-1)
            preds[k] = pr
            accs[k] = float((pr == y_te).float().mean())
    return accs, preds


def train_and_eval_weight_reader(
    train_subs: list[CircSubject],
    eval_weight_lists: dict[str, list[list[torch.Tensor]]],
    y_te: torch.Tensor,
    *,
    canonical: bool,
    augment: bool,
    seed: int,
) -> tuple[dict[str, float], dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = WeightReader(n_families=4, d_model=96, n_layers=3, n_heads=4)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    y_tr = torch.tensor([s.label for s in train_subs], dtype=torch.long)
    lids = _LAYER_IDS[None, :]

    for _ in range(35):
        order = torch.randperm(len(train_subs), generator=gen)
        for i in range(0, len(train_subs), 48):
            idx = order[i : i + 48]
            toks = []
            for j in idx:
                w = train_subs[int(j)].weights
                if canonical:
                    w = canonicalize(w)
                elif augment:
                    w = permute_hidden(
                        w,
                        torch.randperm(HIDDEN, generator=gen),
                        torch.randperm(HIDDEN, generator=gen),
                    )
                toks.append(tokenize(w))
            xb = torch.stack(toks)
            logits = model(xb, lids.expand(len(idx), -1))
            loss = nn.functional.cross_entropy(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    accs: dict[str, float] = {}
    preds: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for k, w_list in eval_weight_lists.items():
            toks = [tokenize(canonicalize(w) if canonical else w) for w in w_list]
            xb = torch.stack(toks)
            pr = model(xb, lids.expand(len(w_list), -1)).argmax(dim=-1)
            preds[k] = pr
            accs[k] = float((pr == y_te).float().mean())
    return accs, preds


def run_weight_circuit_study() -> dict:
    t0 = time.perf_counter()
    seeds = (0, 1, 2)
    per_seed = {}
    x_grid = torch.linspace(-2.0, 2.0, 128)[:, None]

    for seed in seeds:
        ts0 = time.perf_counter()
        excl: set[tuple[str, tuple[float, float, float]]] = set()
        tr_u, tr_n = build_paired_split(240, seed, "train", excl)
        te_u, te_n = build_paired_split(120, seed + 100, "test", excl)

        seed_res = {}
        for regime_name, tr_subs, te_subs in (
            ("unconstrained_U", tr_u, te_u),
            ("norm_matched_N", tr_n, te_n),
        ):
            gen = torch.Generator().manual_seed(9000 + seed)
            intact_ws = [s.weights for s in te_subs]
            gauge_ws = []
            rowperm_ws = []
            max_gauge_fn_diff = 0.0
            rowperm_mse_ratios = []
            max_norm_dev = 0.0

            for s in te_subs:
                if regime_name == "norm_matched_N":
                    for tidx, tgt in enumerate(NORM_TARGETS):
                        max_norm_dev = max(max_norm_dev, abs(float(s.weights[tidx].norm()) - tgt))
                    max_norm_dev = max(max_norm_dev, abs(float(s.weights[5].norm())))

                p1 = torch.randperm(HIDDEN, generator=gen)
                p2 = torch.randperm(HIDDEN, generator=gen)
                s1 = torch.where(torch.randint(0, 2, (HIDDEN,), generator=gen) == 0, -1.0, 1.0)
                s2 = torch.where(torch.randint(0, 2, (HIDDEN,), generator=gen) == 0, -1.0, 1.0)
                s1[0] = -1.0
                s2[0] = -1.0

                wg = apply_hyperoctahedral_gauge(s.weights, p1, s1, p2, s2)
                wr = apply_row_only_perm(s.weights, p1, p2)
                gauge_ws.append(wg)
                rowperm_ws.append(wr)

                with torch.no_grad():
                    y_ref = eval_target_4(s.family, s.coeffs, x_grid)
                    scale = y_ref.abs().mean().clamp(min=0.4)
                    f_intact = forward(s.weights, x_grid)
                    f_gauge = forward(wg, x_grid)
                    f_row = forward(wr, x_grid)
                    max_gauge_fn_diff = max(
                        max_gauge_fn_diff, float((f_intact - f_gauge).abs().max())
                    )
                    mse_in = float(((f_intact - y_ref) / scale).pow(2).mean())
                    mse_rw = float(((f_row - y_ref) / scale).pow(2).mean())
                    rowperm_mse_ratios.append(mse_rw / max(mse_in, 1e-8))

            y_tr = torch.tensor([s.label for s in tr_subs], dtype=torch.long)
            y_te = torch.tensor([s.label for s in te_subs], dtype=torch.long)
            eval_w = {"intact": intact_ws, "gauge_G": gauge_ws, "row_destroyed_R": rowperm_ws}

            probes = {}
            for pname, fn in (
                ("ScalarNorms6", extract_norms6),
                ("ScalarNormSpec14", extract_norm_spec14),
                ("GaugePolyPaths17", extract_gauge_poly_paths17),
                ("GaugeCircuitProbe22", extract_gauge_circuit22),
            ):
                x_tr = torch.stack([fn(s.weights) for s in tr_subs])
                ev_x = {k: torch.stack([fn(w) for w in wl]) for k, wl in eval_w.items()}
                max_g_feat_diff = float((ev_x["intact"] - ev_x["gauge_G"]).abs().max())
                accs, preds = train_and_eval_feature_mlp(x_tr, y_tr, ev_x, y_te, seed=seed)
                probes[pname] = {
                    "acc_intact": round(accs["intact"], 4),
                    "acc_gauge_G": round(accs["gauge_G"], 4),
                    "acc_row_destroyed_R": round(accs["row_destroyed_R"], 4),
                    "intact_vs_R_pred_agreement": round(
                        float((preds["intact"] == preds["row_destroyed_R"]).float().mean()), 4
                    ),
                    "max_gauge_feature_diff": float(f"{max_g_feat_diff:.3e}"),
                }

            for wname, is_can, is_aug in (
                ("WeightReaderAug", False, True),
                ("CanonicalWeightReader", True, False),
            ):
                accs, preds = train_and_eval_weight_reader(
                    tr_subs, eval_w, y_te, canonical=is_can, augment=is_aug, seed=seed
                )
                probes[wname] = {
                    "acc_intact": round(accs["intact"], 4),
                    "acc_gauge_G": round(accs["gauge_G"], 4),
                    "acc_row_destroyed_R": round(accs["row_destroyed_R"], 4),
                    "intact_vs_R_pred_agreement": round(
                        float((preds["intact"] == preds["row_destroyed_R"]).float().mean()), 4
                    ),
                }

            seed_res[regime_name] = {
                "mean_fit_mse": round(sum(s.fit_mse for s in te_subs) / len(te_subs), 6),
                "max_fit_mse": round(max(s.fit_mse for s in te_subs), 6),
                "max_norm_deviation": float(f"{max_norm_dev:.3e}"),
                "max_gauge_function_diff": float(f"{max_gauge_fn_diff:.3e}"),
                "median_row_destroyed_mse_jump_x": round(
                    sorted(rowperm_mse_ratios)[len(rowperm_mse_ratios) // 2], 1
                ),
                "probes": probes,
            }
        per_seed[f"seed_{seed}"] = seed_res
        print(
            f"[WEIGHT-CIRCUIT-1 seed {seed} ({time.perf_counter()-ts0:.1f}s)] "
            f"Regime N intact: Norms6={seed_res['norm_matched_N']['probes']['ScalarNorms6']['acc_intact']:.3f}, "
            f"Spec14={seed_res['norm_matched_N']['probes']['ScalarNormSpec14']['acc_intact']:.3f}, "
            f"WR_Aug={seed_res['norm_matched_N']['probes']['WeightReaderAug']['acc_intact']:.3f} "
            f"(R-agree={seed_res['norm_matched_N']['probes']['WeightReaderAug']['intact_vs_R_pred_agreement']:.3f}), "
            f"CanonWR={seed_res['norm_matched_N']['probes']['CanonicalWeightReader']['acc_intact']:.3f}->"
            f"G:{seed_res['norm_matched_N']['probes']['CanonicalWeightReader']['acc_gauge_G']:.3f}, "
            f"Poly17={seed_res['norm_matched_N']['probes']['GaugePolyPaths17']['acc_intact']:.3f}, "
            f"Circuit22={seed_res['norm_matched_N']['probes']['GaugeCircuitProbe22']['acc_intact']:.3f} "
            f"(G:{seed_res['norm_matched_N']['probes']['GaugeCircuitProbe22']['acc_gauge_G']:.3f}, "
            f"R:{seed_res['norm_matched_N']['probes']['GaugeCircuitProbe22']['acc_row_destroyed_R']:.3f})",
            flush=True,
        )

    agg = {}
    for regime_name in ("unconstrained_U", "norm_matched_N"):
        agg[regime_name] = {}
        probe_names = list(per_seed["seed_0"][regime_name]["probes"].keys())
        for pname in probe_names:
            vals = [per_seed[f"seed_{s}"][regime_name]["probes"][pname] for s in seeds]
            agg[regime_name][pname] = {
                metric: round(sum(v[metric] for v in vals) / len(vals), 4)
                for metric in (
                    "acc_intact",
                    "acc_gauge_G",
                    "acc_row_destroyed_R",
                    "intact_vs_R_pred_agreement",
                )
            }

    return {
        "experiment": "WEIGHT-CIRCUIT-1",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_seeds": len(seeds),
        "norm_targets": list(NORM_TARGETS),
        "chance_accuracy": 0.25,
        "three_seed_means": agg,
        "per_seed": per_seed,
    }


def exact_rational_gaussian_elim(
    a_in: list[list[fractions.Fraction]], b_in: list[fractions.Fraction]
) -> tuple[list[fractions.Fraction], int]:
    n = len(b_in)
    a = [row[:] for row in a_in]
    b = b_in[:]
    max_bits = 1

    def track(q: fractions.Fraction) -> None:
        nonlocal max_bits
        max_bits = max(max_bits, q.numerator.bit_length(), q.denominator.bit_length())

    for row in a:
        for q in row:
            track(q)
    for q in b:
        track(q)

    for col in range(n):
        piv = col
        while piv < n and a[piv][col] == 0:
            piv += 1
        if piv == n:
            raise ZeroDivisionError("Singular rational matrix")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        pv = a[col][col]
        for r in range(col + 1, n):
            fac = a[r][col] / pv
            track(fac)
            if fac != 0:
                for c in range(col, n):
                    a[r][c] -= fac * a[col][c]
                    track(a[r][c])
                b[r] -= fac * b[col]
                track(b[r])

    x = [fractions.Fraction(0) for _ in range(n)]
    for r in range(n - 1, -1, -1):
        s = b[r]
        for c in range(r + 1, n):
            s -= a[r][c] * x[c]
            track(s)
        x[r] = s / a[r][r]
        track(x[r])
    return x, max_bits


def run_exact_opt_hilbert_study() -> dict:
    t0 = time.perf_counter()
    results = {}

    axiom_build = REPO.parent / "axiom/build-rel"
    axiom_verified = False
    if axiom_build.exists():
        sys.path.insert(0, str(axiom_build))
        try:
            import axiom_sym  # type: ignore

            e = axiom_sym.canonical(axiom_sym.parse_sstr("1 + 1/2 + 1/3 + 1/4"), "x")
            axiom_verified = repr(e) == "Expr(25/12)"
        except Exception:
            axiom_verified = False

    for n in (4, 6, 8):
        h_rat = [[fractions.Fraction(1, i + j + 1) for j in range(n)] for i in range(n)]
        g_rat = [
            [sum(h_rat[k][i] * h_rat[k][j] for k in range(n)) for j in range(n)]
            for i in range(n)
        ]
        b_rat = [sum(g_rat[i][j] for j in range(n)) for i in range(n)]
        x_star = torch.ones(n, dtype=torch.float64)

        x_rat, max_rat_bits = exact_rational_gaussian_elim(g_rat, b_rat)
        assert all(q == fractions.Fraction(1, 1) for q in x_rat)
        x_rat_then_fp32 = torch.tensor([float(q) for q in x_rat], dtype=torch.float32)
        err_rat_round_end_fp32 = float(
            (x_rat_then_fp32.double() - x_star).norm() / x_star.norm()
        )

        h32 = torch.tensor([[float(q) for q in row] for row in h_rat], dtype=torch.float32)
        g32_a = h32.T @ h32
        g32_b = h32.T @ h32
        fp32_bit_identical = bool(torch.equal(g32_a, g32_b))
        b32 = g32_a @ torch.ones(n, dtype=torch.float32)
        min_eig_fp32 = float(torch.linalg.eigvalsh(g32_a)[0])
        L32, info = torch.linalg.cholesky_ex(g32_a)
        if int(info) == 0:
            x32 = torch.cholesky_solve(b32[:, None], L32)[:, 0]
            err_fp32_chol = float((x32.double() - x_star).norm() / x_star.norm())
            fp32_spd_preserved = True
        else:
            x32_lu = torch.linalg.pinv(g32_a) @ b32
            err_fp32_chol = float((x32_lu.double() - x_star).norm() / x_star.norm())
            fp32_spd_preserved = False

        h64 = torch.tensor([[float(q) for q in row] for row in h_rat], dtype=torch.float64)
        g64 = h64.T @ h64
        b64 = g64 @ x_star
        sv_h = torch.linalg.svdvals(h64)
        cond_g = float((sv_h[0] / sv_h[-1]).pow(2))
        x64_direct = torch.linalg.lstsq(g64, b64).solution
        err_fp64_normal = float((x64_direct - x_star).norm() / x_star.norm())

        y64 = h64 @ x_star
        lr_gd = 1.0 / float(sv_h[0].pow(2))
        xgd = torch.zeros(n, dtype=torch.float64)
        for _ in range(10000):
            xgd = xgd - lr_gd * (h64.T @ (h64 @ xgd - y64))
        err_fp64_gd_10k = float((xgd - x_star).norm() / x_star.norm())

        xcg = torch.zeros(n, dtype=torch.float64)
        r = b64 - g64 @ xcg
        p = r.clone()
        rs_old = float(r @ r)
        for _ in range(2 * n):
            ap = g64 @ p
            denom = float(p @ ap)
            if abs(denom) < 1e-30:
                break
            alpha = rs_old / denom
            xcg = xcg + alpha * p
            r = r - alpha * ap
            rs_new = float(r @ r)
            if rs_new < 1e-30:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        err_fp64_cg = float((xcg - x_star).norm() / x_star.norm())

        results[f"hilbert_n{n}"] = {
            "n": n,
            "approx_cond_HTH": float(f"{cond_g:.3e}"),
            "fp32_bit_identical_deterministic": fp32_bit_identical,
            "fp32_spd_preserved_in_HTH": fp32_spd_preserved,
            "fp32_min_eig_HTH": float(f"{min_eig_fp32:.3e}"),
            "rel_err_fp32_early_round_normal_eq": round(err_fp32_chol, 6),
            "rel_err_fp64_normal_eq": float(f"{err_fp64_normal:.3e}"),
            "rel_err_fp64_gd_10000_steps": round(err_fp64_gd_10k, 6),
            "rel_err_fp64_cg_2n_steps": round(err_fp64_cg, 6),
            "rel_err_exact_rational": 0.0,
            "rel_err_exact_rational_then_terminal_fp32": float(f"{err_rat_round_end_fp32:.3e}"),
            "max_intermediate_rational_bits": max_rat_bits,
        }
        print(f"[EXACT-OPT-HILBERT-0 n={n}] {results[f'hilbert_n{n}']}", flush=True)

    return {
        "experiment": "EXACT-OPT-HILBERT-0",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "axiom_rational_bridge_verified": axiom_verified,
        "systems": results,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wc = run_weight_circuit_study()
    (OUT_DIR / "weight_circuit_study.json").write_text(json.dumps(wc, indent=2) + "\n")

    eo = run_exact_opt_hilbert_study()
    (OUT_DIR / "exact_opt_hilbert_study.json").write_text(json.dumps(eo, indent=2) + "\n")
    print("Saved both study receipts to logs/research_2026_12_02/", flush=True)


if __name__ == "__main__":
    main()
