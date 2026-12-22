"""Phase AA0 — Independent 48-hidden-unit character RNN cohort generator & blinding boundary.

Generates a documented, multi-seed cohort of 12 universal GL(48)-equivariant 48-unit
residual+bilinear tanh character recurrent models over a 24-character alphabet:
  - 3 unconstrained AdamW-trained grammar RNNs (`learned_grammar_s101..s103`)
  - 3 unconstrained AdamW-trained natural prose RNNs (`learned_prose_s201..s203`,
    sourced from disjoint slices of stdlib `pydoc_data.topics`)
  - 1 coordinate-aligned exact degree-2 polynomial subsystem control (`ctrl_pos_quad_coord`)
  - 1 dense GL(48) transformed-basis exact degree-2 control (`ctrl_pos_quad_transformed`)
  - 1 dense GL(48) transformed-basis exact autonomous linear clock (`ctrl_pos_auton_linear_transformed`)
  - 1 dense O(48) partial/sub-alphabet conditional relation control (`ctrl_partial_subalphabet_transformed`)
  - 1 full-rank strongly coupled nonlinear negative control (`ctrl_neg_chaotic_48d`)
  - 1 singular-spectrum-matched Haar-scrambled negative trap (`ctrl_neg_spectrum_matched_trap`)

Provenance label: `INDEPENDENT_COHORT_NOT_EXACT_REPLICATION` (no earlier 48-hidden-unit
character RNN training protocol exists in this repository).

Strict blinding boundary:
  - Deterministically permutes internal names into opaque IDs `M_00 .. M_11`.
  - Exports ONLY opaque weight arrays + `train_tokens` + `val_tokens` to
    `logs/research_2026_12_21aa/opaque_cohort/M_XX.npz` and
    `logs/research_2026_12_21aa/phase_aa0_proposer_opaque_manifest0.json`.
  - Seals true identities, basis transforms `T, T_inv`, planted exact laws, and
    `test_tokens` in `logs/research_2026_12_21aa/evaluator_sealed/phase_aa0_sealed_key_and_test.npz`,
    publishing only SHA-256 commitments in `phase_aa0_evaluator_commitment0.json`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import pydoc_data.topics as _pydoc_topics
import random
import re
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB: str = "etaoinshrdlucm0123()+- \n"
VOCAB_SIZE: int = len(VOCAB)  # 24
CHAR_TO_ID: dict[str, int] = {ch: i for i, ch in enumerate(VOCAB)}
D_HIDDEN: int = 48
D_QUAD: int = 16

TRAIN_CORPUS_LEN: int = 32768
TRAIN_LEN: int = 4096
VAL_LEN: int = 2048
TEST_LEN: int = 2048

PARAM_KEYS: tuple[str, ...] = (
    "W_lin",
    "b_lin",
    "W_nl",
    "W_hh",
    "W_xh",
    "b_h",
    "U_xh",
    "W_qout",
    "W_q1",
    "W_q2",
    "V_q2",
    "W_hy",
    "b_y",
)

PARAM_SHAPES: dict[str, tuple[int, ...]] = {
    "W_lin": (D_HIDDEN, D_HIDDEN),
    "b_lin": (D_HIDDEN,),
    "W_nl": (D_HIDDEN, D_HIDDEN),
    "W_hh": (D_HIDDEN, D_HIDDEN),
    "W_xh": (D_HIDDEN, VOCAB_SIZE),
    "b_h": (D_HIDDEN,),
    "U_xh": (D_HIDDEN, VOCAB_SIZE),
    "W_qout": (D_HIDDEN, D_QUAD),
    "W_q1": (D_QUAD, D_HIDDEN),
    "W_q2": (D_QUAD, D_HIDDEN),
    "V_q2": (D_QUAD, VOCAB_SIZE),
    "W_hy": (VOCAB_SIZE, D_HIDDEN),
    "b_y": (VOCAB_SIZE,),
}

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "logs" / "research_2026_12_21aa"
OPAQUE_DIR = OUT_DIR / "opaque_cohort"
SEALED_DIR = OUT_DIR / "evaluator_sealed"
OPAQUE_MANIFEST_PATH = OUT_DIR / "phase_aa0_proposer_opaque_manifest0.json"
EVAL_COMMITMENT_PATH = OUT_DIR / "phase_aa0_evaluator_commitment0.json"
SEALED_ARCHIVE_PATH = SEALED_DIR / "phase_aa0_sealed_key_and_test.npz"

COHORT_PROVENANCE_LABEL = "INDEPENDENT_COHORT_NOT_EXACT_REPLICATION"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_int(tag: str) -> int:
    digest = hashlib.sha256(tag.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def _rng_np(tag: str) -> np.random.Generator:
    return np.random.default_rng(_seed_int(tag))


def _haar_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return q * d[None, :]


def _random_haar_rect(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if m >= n:
        q, r = np.linalg.qr(rng.standard_normal((m, n)), mode="reduced")
        d = np.sign(np.diag(r))
        d[d == 0.0] = 1.0
        return q * d[None, :]
    q, r = np.linalg.qr(rng.standard_normal((n, m)), mode="reduced")
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return (q * d[None, :]).T


def _well_conditioned_gl(n: int, s_min: float, s_max: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    q1 = _haar_orthogonal(n, rng)
    q2 = _haar_orthogonal(n, rng)
    sigmas = np.linspace(s_min, s_max, n)
    t_mat = (q1 * sigmas[None, :]) @ q2.T
    t_inv = (q2 * (1.0 / sigmas)[None, :]) @ q1.T
    return t_mat, t_inv


def forward_np(params: dict[str, np.ndarray], tokens: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run exact float64 recurrence from h_0 = 0 over `tokens` (shape [T]).
    Returns `(H, logits)` with shapes `[T, 48]` and `[T, 24]`."""
    t_len = int(tokens.shape[0])
    h = np.zeros(D_HIDDEN, dtype=np.float64)
    h_out = np.empty((t_len, D_HIDDEN), dtype=np.float64)
    logits_out = np.empty((t_len, VOCAB_SIZE), dtype=np.float64)

    w_lin = params["W_lin"]
    b_lin = params["b_lin"]
    w_nl = params["W_nl"]
    w_hh = params["W_hh"]
    w_xh = params["W_xh"]
    b_h = params["b_h"]
    u_xh = params["U_xh"]
    w_qout = params["W_qout"]
    w_q1 = params["W_q1"]
    w_q2 = params["W_q2"]
    v_q2 = params["V_q2"]
    w_hy = params["W_hy"]
    b_y = params["b_y"]

    for t in range(t_len):
        tok = int(tokens[t])
        q = (w_q1 @ h) * (w_q2 @ h + v_q2[:, tok])
        pre = w_hh @ h + w_xh[:, tok] + b_h
        h = w_lin @ h + b_lin + w_nl @ np.tanh(pre) + u_xh[:, tok] + w_qout @ q
        h_out[t] = h
        logits_out[t] = w_hy @ h + b_y
    return h_out, logits_out


def apply_basis_transform(
    params: dict[str, np.ndarray],
    t_mat: np.ndarray,
    t_inv: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact GL(48) similarity action mapping h_t -> h'_t = T h_t with identical logits."""
    return {
        "W_lin": t_mat @ params["W_lin"] @ t_inv,
        "b_lin": t_mat @ params["b_lin"],
        "W_nl": t_mat @ params["W_nl"],
        "W_hh": params["W_hh"] @ t_inv,
        "W_xh": params["W_xh"].copy(),
        "b_h": params["b_h"].copy(),
        "U_xh": t_mat @ params["U_xh"],
        "W_qout": t_mat @ params["W_qout"],
        "W_q1": params["W_q1"] @ t_inv,
        "W_q2": params["W_q2"] @ t_inv,
        "V_q2": params["V_q2"].copy(),
        "W_hy": params["W_hy"] @ t_inv,
        "b_y": params["b_y"].copy(),
    }


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _nll_and_acc(logits: np.ndarray, tokens: np.ndarray) -> tuple[float, float]:
    """Evaluate logits[t] predicting tokens[t+1] for t = 0..T-2."""
    p = _softmax_np(logits[:-1])
    y = tokens[1:]
    nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))))
    acc = float(np.mean(np.argmax(p, axis=1) == y))
    return nll, acc


def _bigram_val_nll(train_tokens: np.ndarray, val_tokens: np.ndarray, alpha: float = 0.25) -> float:
    counts = np.full((VOCAB_SIZE, VOCAB_SIZE), alpha, dtype=np.float64)
    for a, b in zip(train_tokens[:-1], train_tokens[1:], strict=True):
        counts[int(a), int(b)] += 1.0
    probs = counts / counts.sum(axis=1, keepdims=True)
    ll = [math.log(max(float(probs[int(a), int(b)]), 1e-15)) for a, b in zip(val_tokens[:-1], val_tokens[1:], strict=True)]
    return float(-sum(ll) / len(ll))


def _encode_text(text: str) -> np.ndarray:
    return np.array([CHAR_TO_ID[ch] for ch in text], dtype=np.int64)


def _generate_grammar_stream(length: int, tag: str) -> np.ndarray:
    """Structured modular-phase & parity grammar over the 24-char alphabet.

    Tracks three genuine latent state variables across filler characters:
      - 4-step cyclic clause header in {e, t, a, o}
      - running mod-4 counter in {0, 1, 2, 3} updated by '+' / '-'
      - running parity bracket '(' (even toggles) / ')' (odd toggles)
    """
    rng = random.Random(tag)
    headers = "etao"
    digits = "0123"
    fillers = "inshrdlucm"
    header_idx = rng.randrange(4)
    counter = rng.randrange(4)
    parity = rng.randrange(2)
    out: list[str] = []
    while len(out) < length:
        out.append(headers[header_idx])
        header_idx = (header_idx + 1) % 4
        out.append(digits[counter])
        op = rng.choice(["+", "-", " "])
        out.append(op)
        if op == "+":
            counter = (counter + 1) % 4
            parity ^= 1
        elif op == "-":
            counter = (counter - 1) % 4
            parity ^= 1
        n_fill = rng.randint(3, 5)
        for _ in range(n_fill):
            out.append(rng.choice(fillers))
        out.append("(" if parity == 0 else ")")
        out.append(digits[counter])
        op2 = rng.choice(["+", "-", " "])
        out.append(op2)
        if op2 == "+":
            counter = (counter + 1) % 4
            parity ^= 1
        elif op2 == "-":
            counter = (counter - 1) % 4
            parity ^= 1
        for _ in range(rng.randint(2, 4)):
            out.append(rng.choice(fillers))
        out.append("(" if parity == 0 else ")")
        out.append("\n")
    return _encode_text("".join(out[:length]))


def _load_projected_prose_buffer() -> str:
    """Load Python stdlib `pydoc_data.topics` deterministically and project onto VOCAB."""
    raw = "\n".join(_pydoc_topics.topics[k] for k in sorted(_pydoc_topics.topics)).lower()
    allowed = set(VOCAB)
    mapped = "".join(ch if ch in allowed else " " for ch in raw)
    mapped = re.sub(r"[ ]+", " ", mapped)
    mapped = re.sub(r"\n{2,}", "\n", mapped)
    return mapped


def _check_window_disjoint(a: np.ndarray, b: np.ndarray, width: int = 32) -> bool:
    seen = {tuple(a[i : i + width].tolist()) for i in range(0, len(a) - width + 1)}
    for j in range(0, len(b) - width + 1):
        if tuple(b[j : j + width].tolist()) in seen:
            return False
    return True


def _sample_control_stream(
    params: dict[str, np.ndarray],
    length: int,
    tag: str,
    explore_eps: float = 0.08,
    forced_delims: tuple[int, ...] = (),
    delim_prob: float = 0.0,
) -> np.ndarray:
    """Autoregressively sample a token stream from the model's own softmax + uniform mix."""
    rng = _rng_np(tag)
    h = np.zeros(D_HIDDEN, dtype=np.float64)
    tokens = np.empty(length, dtype=np.int64)
    tok = int(rng.integers(0, VOCAB_SIZE))
    w_lin, b_lin = params["W_lin"], params["b_lin"]
    w_nl, w_hh, w_xh, b_h = params["W_nl"], params["W_hh"], params["W_xh"], params["b_h"]
    u_xh = params["U_xh"]
    w_qout, w_q1, w_q2, v_q2 = params["W_qout"], params["W_q1"], params["W_q2"], params["V_q2"]
    w_hy, b_y = params["W_hy"], params["b_y"]
    non_delims = np.array([i for i in range(VOCAB_SIZE) if i not in forced_delims], dtype=np.int64)

    for t in range(length):
        tokens[t] = tok
        q = (w_q1 @ h) * (w_q2 @ h + v_q2[:, tok])
        h = w_lin @ h + b_lin + w_nl @ np.tanh(w_hh @ h + w_xh[:, tok] + b_h) + u_xh[:, tok] + w_qout @ q
        logits = w_hy @ h + b_y
        p = _softmax_np(logits)
        if forced_delims:
            if rng.random() < delim_prob:
                tok = int(rng.choice(forced_delims))
            else:
                q_p = p[non_delims]
                q_p = (1.0 - explore_eps) * (q_p / max(q_p.sum(), 1e-15)) + explore_eps / len(non_delims)
                tok = int(rng.choice(non_delims, p=q_p))
        else:
            mix = (1.0 - explore_eps) * p + explore_eps / VOCAB_SIZE
            mix /= mix.sum()
            tok = int(rng.choice(VOCAB_SIZE, p=mix))
    return tokens


class _TorchUniversalRNN(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)

        def rand_mat(shape: tuple[int, ...], scale: float) -> nn.Parameter:
            t = torch.randn(shape, generator=gen, dtype=torch.float32) * scale
            return nn.Parameter(t)

        # Orthogonal damped init for W_lin (zero structural sparsity constraints during training)
        w_lin_init = torch.randn((D_HIDDEN, D_HIDDEN), generator=gen, dtype=torch.float32)
        q_mat, _ = torch.linalg.qr(w_lin_init)
        self.W_lin = nn.Parameter(0.35 * q_mat)
        self.b_lin = nn.Parameter(torch.zeros(D_HIDDEN, dtype=torch.float32))
        self.W_nl = rand_mat((D_HIDDEN, D_HIDDEN), 0.25 / math.sqrt(D_HIDDEN))
        self.W_hh = rand_mat((D_HIDDEN, D_HIDDEN), 0.55 / math.sqrt(D_HIDDEN))
        self.W_xh = rand_mat((D_HIDDEN, VOCAB_SIZE), 0.55 / math.sqrt(VOCAB_SIZE))
        self.b_h = nn.Parameter(torch.zeros(D_HIDDEN, dtype=torch.float32))
        self.U_xh = rand_mat((D_HIDDEN, VOCAB_SIZE), 0.30 / math.sqrt(VOCAB_SIZE))
        self.W_qout = rand_mat((D_HIDDEN, D_QUAD), 0.14 / math.sqrt(D_QUAD))
        self.W_q1 = rand_mat((D_QUAD, D_HIDDEN), 0.22 / math.sqrt(D_HIDDEN))
        self.W_q2 = rand_mat((D_QUAD, D_HIDDEN), 0.22 / math.sqrt(D_HIDDEN))
        self.V_q2 = rand_mat((D_QUAD, VOCAB_SIZE), 0.22 / math.sqrt(VOCAB_SIZE))
        self.W_hy = rand_mat((VOCAB_SIZE, D_HIDDEN), 0.35 / math.sqrt(D_HIDDEN))
        self.b_y = nn.Parameter(torch.zeros(VOCAB_SIZE, dtype=torch.float32))

    def forward(self, x_onehot: torch.Tensor) -> torch.Tensor:
        """x_onehot: [B, L, V] -> logits [B, L, V]."""
        bsz, seq_len, _ = x_onehot.shape
        h = torch.zeros((bsz, D_HIDDEN), dtype=x_onehot.dtype, device=x_onehot.device)
        outs: list[torch.Tensor] = []
        w_lin_t = self.W_lin.t()
        w_nl_t = self.W_nl.t()
        w_hh_t = self.W_hh.t()
        w_xh_t = self.W_xh.t()
        u_xh_t = self.U_xh.t()
        w_qout_t = self.W_qout.t()
        w_q1_t = self.W_q1.t()
        w_q2_t = self.W_q2.t()
        v_q2_t = self.V_q2.t()
        w_hy_t = self.W_hy.t()
        for t in range(seq_len):
            xt = x_onehot[:, t, :]
            q = (h @ w_q1_t) * (h @ w_q2_t + xt @ v_q2_t)
            pre = h @ w_hh_t + xt @ w_xh_t + self.b_h
            h = h @ w_lin_t + self.b_lin + torch.tanh(pre) @ w_nl_t + xt @ u_xh_t + q @ w_qout_t
            outs.append(h @ w_hy_t + self.b_y)
        return torch.stack(outs, dim=1)

    def export_np(self) -> dict[str, np.ndarray]:
        return {k: getattr(self, k).detach().cpu().numpy().astype(np.float64).copy() for k in PARAM_KEYS}


def _train_unconstrained_rnn(
    train_corpus: np.ndarray,
    val_tokens: np.ndarray,
    seed: int,
    steps: int = 600,
    batch_size: int = 16,
    chunk_len: int = 64,
    lr: float = 1.5e-3,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = _TorchUniversalRNN(seed)
    # Readout-scaled init (zero structural/low-rank constraint on weights): lets W_hy carry
    # logit dynamic range while keeping hidden-state norms well-conditioned over 4096-step rollouts.
    with torch.no_grad():
        model.W_lin.mul_(0.6)
        model.W_hy.mul_(4.0)
        model.W_qout.mul_(0.25)
        model.W_q1.mul_(0.4)
        model.W_q2.mul_(0.4)
        model.V_q2.mul_(0.5)
    wd_heavy = [model.W_lin, model.W_qout, model.W_q1, model.W_q2]
    wd_heavy_ids = {id(p) for p in wd_heavy}
    wd_light = [p for p in model.parameters() if id(p) not in wd_heavy_ids]
    opt = torch.optim.AdamW(
        [
            {"params": wd_heavy, "weight_decay": 0.25},
            {"params": wd_light, "weight_decay": 1e-3},
        ],
        lr=lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=2e-4)

    eye_v = torch.eye(VOCAB_SIZE, dtype=torch.float32)
    stream_len = (len(train_corpus) - 1) // batch_size
    streams_x = torch.tensor(
        np.stack([train_corpus[i * stream_len : (i + 1) * stream_len] for i in range(batch_size)]),
        dtype=torch.long,
    )
    streams_y = torch.tensor(
        np.stack([train_corpus[i * stream_len + 1 : (i + 1) * stream_len + 1] for i in range(batch_size)]),
        dtype=torch.long,
    )
    n_chunks = stream_len // chunk_len
    h = torch.zeros((batch_size, D_HIDDEN), dtype=torch.float32)

    t0 = time.perf_counter_ns()
    final_loss = 0.0
    best_val_nll = float("inf")
    best_step = -1
    best_params: dict[str, np.ndarray] | None = None
    for step in range(steps):
        c_idx = step % n_chunks
        h = torch.zeros((batch_size, D_HIDDEN), dtype=torch.float32) if c_idx == 0 else h.detach()
        x_oh = eye_v[streams_x[:, c_idx * chunk_len : (c_idx + 1) * chunk_len]]
        y_idx = streams_y[:, c_idx * chunk_len : (c_idx + 1) * chunk_len]
        outs: list[torch.Tensor] = []
        hs: list[torch.Tensor] = []
        w_lin_t = model.W_lin.t()
        w_nl_t = model.W_nl.t()
        w_hh_t = model.W_hh.t()
        w_xh_t = model.W_xh.t()
        u_xh_t = model.U_xh.t()
        w_qout_t = model.W_qout.t()
        w_q1_t = model.W_q1.t()
        w_q2_t = model.W_q2.t()
        v_q2_t = model.V_q2.t()
        w_hy_t = model.W_hy.t()
        for t in range(chunk_len):
            xt = x_oh[:, t, :]
            q = (h @ w_q1_t) * (h @ w_q2_t + xt @ v_q2_t)
            pre = h @ w_hh_t + xt @ w_xh_t + model.b_h
            h = h @ w_lin_t + model.b_lin + torch.tanh(pre) @ w_nl_t + xt @ u_xh_t + q @ w_qout_t
            hs.append(h)
            outs.append(h @ w_hy_t + model.b_y)
        logits = torch.stack(outs, dim=1)
        h_stack = torch.stack(hs, dim=1)
        ce = F.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y_idx.reshape(-1))
        loss = ce + 0.05 * (h_stack ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == steps - 1:
            final_loss = float(loss.item())
        if (step + 1) % 150 == 0:
            cand = model.export_np()
            h_va_c, l_va_c = forward_np(cand, val_tokens)
            if np.all(np.isfinite(h_va_c)) and float(np.max(np.abs(h_va_c))) < 8.0:
                vnll, _ = _nll_and_acc(l_va_c, val_tokens)
                if vnll < best_val_nll:
                    best_val_nll = vnll
                    best_step = step + 1
                    best_params = cand

    if best_params is None:
        raise RuntimeError(f"No bounded checkpoint found for unconstrained seed {seed}")
    train_ms = (time.perf_counter_ns() - t0) / 1e6
    params = best_params
    tr_export = train_corpus[:TRAIN_LEN]
    h_tr, l_tr = forward_np(params, tr_export)
    h_va, l_va = forward_np(params, val_tokens)
    tr_nll, tr_acc = _nll_and_acc(l_tr, tr_export)
    va_nll, va_acc = _nll_and_acc(l_va, val_tokens)
    bg_nll = _bigram_val_nll(tr_export, val_tokens)
    if not (va_nll < bg_nll):
        raise RuntimeError(f"Unconstrained seed {seed} failed to beat bigram: val={va_nll:.4f} >= bg={bg_nll:.4f}")
    meta = {
        "seed": seed,
        "train_corpus_len": int(len(train_corpus)),
        "exported_train_tokens_len": int(len(tr_export)),
        "steps": steps,
        "best_val_step": best_step,
        "batch_size": batch_size,
        "chunk_len": chunk_len,
        "lr": lr,
        "wd_heavy": 0.25,
        "wd_light": 1e-3,
        "act_l2_coeff": 0.05,
        "train_ms": round(train_ms, 2),
        "final_batch_loss": round(final_loss, 6),
        "train_nll": round(tr_nll, 6),
        "train_acc": round(tr_acc, 6),
        "val_nll": round(va_nll, 6),
        "val_acc": round(va_acc, 6),
        "bigram_val_nll": round(bg_nll, 6),
        "val_beats_bigram_by_nats": round(bg_nll - va_nll, 6),
        "train_max_abs_h": round(float(np.max(np.abs(h_tr))), 6),
        "val_max_abs_h": round(float(np.max(np.abs(h_va))), 6),
    }
    return params, meta


def _empty_params() -> dict[str, np.ndarray]:
    return {k: np.zeros(PARAM_SHAPES[k], dtype=np.float64) for k in PARAM_KEYS}


def _populate_nuisance(
    params: dict[str, np.ndarray],
    start_idx: int,
    q_start: int,
    tag: str,
    input_scale: float = 0.5,
    coupled_from_sub: bool = True,
) -> None:
    rng = _rng_np(tag)
    n_nuis = D_HIDDEN - start_idx
    n_q = D_QUAD - q_start
    params["W_lin"][start_idx:, start_idx:] = 0.45 * _haar_orthogonal(n_nuis, rng)
    if coupled_from_sub and start_idx > 0:
        params["W_lin"][start_idx:, :start_idx] = 0.12 * rng.standard_normal((n_nuis, start_idx))
    params["W_nl"][start_idx:, start_idx:] = (0.35 / math.sqrt(n_nuis)) * rng.standard_normal((n_nuis, n_nuis))
    params["W_hh"][start_idx:, start_idx:] = (0.85 / math.sqrt(n_nuis)) * rng.standard_normal((n_nuis, n_nuis))
    params["W_xh"][start_idx:, :] = (input_scale / math.sqrt(VOCAB_SIZE)) * rng.standard_normal((n_nuis, VOCAB_SIZE))
    params["b_h"][start_idx:] = 0.15 * rng.standard_normal(n_nuis)
    params["U_xh"][start_idx:, :] = (0.35 * input_scale / math.sqrt(VOCAB_SIZE)) * rng.standard_normal((n_nuis, VOCAB_SIZE))
    if n_q > 0:
        params["W_qout"][start_idx:, q_start:] = (0.20 / math.sqrt(n_q)) * rng.standard_normal((n_nuis, n_q))
        params["W_q1"][q_start:, start_idx:] = (0.30 / math.sqrt(n_nuis)) * rng.standard_normal((n_q, n_nuis))
        params["W_q2"][q_start:, start_idx:] = (0.30 / math.sqrt(n_nuis)) * rng.standard_normal((n_q, n_nuis))
        params["V_q2"][q_start:, :] = (0.25 / math.sqrt(VOCAB_SIZE)) * rng.standard_normal((n_q, VOCAB_SIZE))


def _build_ctrl_pos_quad_coord() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Exact rational k=3, deg=2 coordinate-aligned subsystem + 45D nonlinear nuisance."""
    p = _empty_params()
    # (h0, h1) damped Pythagorean rotation: (4/5) * [[3/5, -4/5], [4/5, 3/5]]
    p["W_lin"][0, 0] = 12 / 25
    p["W_lin"][0, 1] = -16 / 25
    p["W_lin"][1, 0] = 16 / 25
    p["W_lin"][1, 1] = 12 / 25
    p["W_lin"][2, 2] = 1 / 2

    b0_fracs = [Fraction(((i * 7 + 3) % 7) - 3, 10) for i in range(VOCAB_SIZE)]
    b1_fracs = [Fraction(((i * 5 + 1) % 7) - 3, 10) for i in range(VOCAB_SIZE)]
    v_par_fracs = [Fraction(1, 2) if (i % 3 == 0) else (Fraction(-1, 2) if (i % 3 == 1) else Fraction(0, 1)) for i in range(VOCAB_SIZE)]
    for i in range(VOCAB_SIZE):
        p["U_xh"][0, i] = float(b0_fracs[i])
        p["U_xh"][1, i] = float(b1_fracs[i])

    # h2 quadratic term: (3/4)*h0^2 - (3/4)*h1^2 + (1/2)*h0*(v_par^T e_x)
    p["W_q1"][0, 0] = 1.0
    p["W_q2"][0, 0] = 1.0
    p["W_qout"][2, 0] = 3 / 4

    p["W_q1"][1, 1] = 1.0
    p["W_q2"][1, 1] = 1.0
    p["W_qout"][2, 1] = -3 / 4

    p["W_q1"][2, 0] = 1.0
    for i in range(VOCAB_SIZE):
        p["V_q2"][2, i] = float(v_par_fracs[i])
    p["W_qout"][2, 2] = 1 / 2

    _populate_nuisance(p, start_idx=3, q_start=3, tag="aa-ctrl-pos-quad-coord-nuis")

    # Full-rank 3 readout driving all 24 characters
    rng_y = _rng_np("aa-ctrl-pos-quad-coord-why")
    w_hy_sub = np.round(rng_y.uniform(-1.5, 1.5, size=(VOCAB_SIZE, 3)) * 4.0) / 4.0
    p["W_hy"][:, :3] = w_hy_sub
    p["b_y"][:] = 0.0

    law = {
        "kind": "EXACT_RATIONAL_QUADRATIC_SUBSYSTEM",
        "k_true": 3,
        "deg_true": 2,
        "autonomous": False,
        "coord_aligned": True,
        "basis_transform": "IDENTITY",
        "A_lin_frac": [["12/25", "-16/25", "0"], ["16/25", "12/25", "0"], ["0", "0", "1/2"]],
        "b_lin_frac": ["0", "0", "0"],
        "U_row0_frac": [str(f) for f in b0_fracs],
        "U_row1_frac": [str(f) for f in b1_fracs],
        "v_par_frac": [str(f) for f in v_par_fracs],
        "quad_terms": [
            {"target": 2, "coeff_frac": "3/4", "type": "h0_sq"},
            {"target": 2, "coeff_frac": "-3/4", "type": "h1_sq"},
            {"target": 2, "coeff_frac": "1/2", "type": "h0_vpar_x"},
        ],
    }
    return p, law


def _build_ctrl_pos_quad_transformed() -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray, np.ndarray]:
    """Exact rational k=3, deg=2 subsystem under dense non-orthogonal GL(48) basis change."""
    p = _empty_params()
    # (4/5) * [[5/13, -12/13], [12/13, 5/13]] = [[4/13, -48/65], [48/65, 4/13]]
    p["W_lin"][0, 0] = 4 / 13
    p["W_lin"][0, 1] = -48 / 65
    p["W_lin"][1, 0] = 48 / 65
    p["W_lin"][1, 1] = 4 / 13
    p["W_lin"][2, 2] = 3 / 5

    b0_fracs = [Fraction(((i * 5 + 2) % 7) - 3, 10) for i in range(VOCAB_SIZE)]
    b1_fracs = [Fraction(((i * 3 + 4) % 7) - 3, 10) for i in range(VOCAB_SIZE)]
    v_par_fracs = [Fraction(1, 2) if (i % 4 == 0) else (Fraction(-1, 2) if (i % 4 == 2) else Fraction(0, 1)) for i in range(VOCAB_SIZE)]
    for i in range(VOCAB_SIZE):
        p["U_xh"][0, i] = float(b0_fracs[i])
        p["U_xh"][1, i] = float(b1_fracs[i])

    # h2 quadratic cross-term: (4/5)*h0*h1 + (1/2)*h1*(v_par^T e_x)
    p["W_q1"][0, 0] = 1.0
    p["W_q2"][0, 1] = 1.0
    p["W_qout"][2, 0] = 4 / 5

    p["W_q1"][1, 1] = 1.0
    for i in range(VOCAB_SIZE):
        p["V_q2"][1, i] = float(v_par_fracs[i])
    p["W_qout"][2, 1] = 1 / 2

    _populate_nuisance(p, start_idx=3, q_start=2, tag="aa-ctrl-pos-quad-trans-nuis")

    rng_y = _rng_np("aa-ctrl-pos-quad-trans-why")
    p["W_hy"][:, :3] = np.round(rng_y.uniform(-1.5, 1.5, size=(VOCAB_SIZE, 3)) * 4.0) / 4.0

    t_mat, t_inv = _well_conditioned_gl(D_HIDDEN, 0.70, 1.45, _rng_np("aa-ctrl-pos-quad-trans-T"))
    p_trans = apply_basis_transform(p, t_mat, t_inv)

    law = {
        "kind": "EXACT_RATIONAL_QUADRATIC_SUBSYSTEM_TRANSFORMED",
        "k_true": 3,
        "deg_true": 2,
        "autonomous": False,
        "coord_aligned": False,
        "basis_transform": "DENSE_NON_ORTHOGONAL_GL48",
        "cond_T": round(float(np.linalg.cond(t_mat)), 6),
        "A_lin_frac": [["4/13", "-48/65", "0"], ["48/65", "4/13", "0"], ["0", "0", "3/5"]],
        "b_lin_frac": ["0", "0", "0"],
        "U_row0_frac": [str(f) for f in b0_fracs],
        "U_row1_frac": [str(f) for f in b1_fracs],
        "v_par_frac": [str(f) for f in v_par_fracs],
        "quad_terms": [
            {"target": 2, "coeff_frac": "4/5", "type": "h0_h1"},
            {"target": 2, "coeff_frac": "1/2", "type": "h1_vpar_x"},
        ],
    }
    return p_trans, law, t_mat, t_inv


def _build_ctrl_pos_auton_linear_transformed() -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray, np.ndarray]:
    """Exact autonomous 2D unit-circle Pythagorean clock under dense GL(48) basis change."""
    p = _empty_params()
    p["W_lin"][0, 0] = 3 / 5
    p["W_lin"][0, 1] = -4 / 5
    p["W_lin"][1, 0] = 4 / 5
    p["W_lin"][1, 1] = 3 / 5
    p["b_lin"][0] = 1 / 2
    p["b_lin"][1] = -1 / 4
    # Strictly zero input dependence on (h0, h1); nuisance responds strongly to inputs!
    _populate_nuisance(p, start_idx=2, q_start=0, tag="aa-ctrl-pos-auton-nuis", input_scale=1.1)

    rng_y = _rng_np("aa-ctrl-pos-auton-why")
    p["W_hy"][:, :2] = np.round(rng_y.uniform(-1.6, 1.6, size=(VOCAB_SIZE, 2)) * 4.0) / 4.0

    t_mat, t_inv = _well_conditioned_gl(D_HIDDEN, 0.72, 1.38, _rng_np("aa-ctrl-pos-auton-T"))
    p_trans = apply_basis_transform(p, t_mat, t_inv)

    law = {
        "kind": "EXACT_RATIONAL_AUTONOMOUS_LINEAR_TRANSFORMED",
        "k_true": 2,
        "deg_true": 1,
        "autonomous": True,
        "coord_aligned": False,
        "basis_transform": "DENSE_NON_ORTHOGONAL_GL48",
        "cond_T": round(float(np.linalg.cond(t_mat)), 6),
        "A_lin_frac": [["3/5", "-4/5"], ["4/5", "3/5"]],
        "b_lin_frac": ["1/2", "-1/4"],
        "U_row0_frac": ["0"] * VOCAB_SIZE,
        "U_row1_frac": ["0"] * VOCAB_SIZE,
        "quad_terms": [],
    }
    return p_trans, law, t_mat, t_inv


def _build_ctrl_partial_subalphabet_transformed() -> tuple[dict[str, np.ndarray], dict[str, Any], np.ndarray, np.ndarray]:
    """Partial relation control: 2D subspace closes to <1e-5 on 21/24 regular chars,
    but suffers strong 46D nonlinear tanh intrusion on 3 delimiter chars '(', ')', '\\n'."""
    p = _empty_params()
    delim_ids = tuple(CHAR_TO_ID[c] for c in ("(", ")", "\n"))

    # Exact linear base dynamics on (h0, h1)
    p["W_lin"][0, 0] = 0.65 * 0.6
    p["W_lin"][0, 1] = 0.65 * -0.8
    p["W_lin"][1, 0] = 0.65 * 0.8
    p["W_lin"][1, 1] = 0.65 * 0.6
    rng_u = _rng_np("aa-ctrl-partial-u")
    p["U_xh"][0, :] = rng_u.uniform(-0.35, 0.35, size=VOCAB_SIZE)
    p["U_xh"][1, :] = rng_u.uniform(-0.35, 0.35, size=VOCAB_SIZE)

    # Active 46D nonlinear nuisance on 2..47
    _populate_nuisance(p, start_idx=2, q_start=0, tag="aa-ctrl-partial-nuis", input_scale=0.7)

    # Gated 46D intrusion channels: indices 2, 3, 4, 5 in W_nl pre-activation
    # tanh(w^T h_nuis - 8.5 + 10.0 * I_delim) + 1.0:
    #   regular char => pre ~ -8.5 => 1 + tanh(-8.5) ~ 8e-8
    #   delim char   => pre ~ +1.5 => 1 + tanh(1.5 + w^T h_nuis) ~ 1.5..2.0 * large jump
    rng_g = _rng_np("aa-ctrl-partial-gate")
    gate_idx = [2, 3, 4, 5]
    for g in gate_idx:
        p["W_hh"][g, :] = 0.0
        p["W_hh"][g, 2:] = 0.35 * rng_g.standard_normal(D_HIDDEN - 2) / math.sqrt(D_HIDDEN - 2)
        p["W_xh"][g, :] = 0.0
        for d_id in delim_ids:
            p["W_xh"][g, d_id] = 10.0
        p["b_h"][g] = -8.5
        p["W_nl"][0, g] = 0.55 * float(rng_g.choice([-1.0, 1.0]))
        p["W_nl"][1, g] = 0.55 * float(rng_g.choice([-1.0, 1.0]))
        # Cancel baseline (-1.0) so regular chars have ~0 residual
        p["b_lin"][0] += p["W_nl"][0, g]
        p["b_lin"][1] += p["W_nl"][1, g]

    rng_y = _rng_np("aa-ctrl-partial-why")
    p["W_hy"][:, :2] = rng_y.uniform(-1.5, 1.5, size=(VOCAB_SIZE, 2))

    q_mat = _haar_orthogonal(D_HIDDEN, _rng_np("aa-ctrl-partial-Q"))
    p_trans = apply_basis_transform(p, q_mat, q_mat.T)

    law = {
        "kind": "PARTIAL_SUBALPHABET_GATED_INTRUSION",
        "k_true": 2,
        "deg_true": 1,
        "autonomous": False,
        "coord_aligned": False,
        "basis_transform": "DENSE_ORTHOGONAL_O48",
        "delimiter_token_ids": list(delim_ids),
        "delimiter_chars": ["(", ")", "\n"],
        "regular_token_count": VOCAB_SIZE - len(delim_ids),
        "note": "Exact linear closure to <1e-4 on 21/24 regular tokens; strong 46D tanh intrusion on 3 delimiter tokens.",
    }
    return p_trans, law, q_mat, q_mat.T


def _build_ctrl_neg_chaotic_48d() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = _rng_np("aa-ctrl-neg-chaotic")
    p = _empty_params()
    p["W_lin"] = 0.52 * _haar_orthogonal(D_HIDDEN, rng)
    p["b_lin"] = 0.05 * rng.standard_normal(D_HIDDEN)
    p["W_nl"] = 0.45 * _haar_orthogonal(D_HIDDEN, rng)
    p["W_hh"] = 1.45 * _haar_orthogonal(D_HIDDEN, rng)
    p["W_xh"] = (0.9 / math.sqrt(VOCAB_SIZE)) * rng.standard_normal((D_HIDDEN, VOCAB_SIZE))
    p["b_h"] = 0.25 * rng.standard_normal(D_HIDDEN)
    p["U_xh"] = (0.45 / math.sqrt(VOCAB_SIZE)) * rng.standard_normal((D_HIDDEN, VOCAB_SIZE))
    p["W_qout"] = (0.18 / math.sqrt(D_QUAD)) * rng.standard_normal((D_HIDDEN, D_QUAD))
    p["W_q1"] = (0.28 / math.sqrt(D_HIDDEN)) * rng.standard_normal((D_QUAD, D_HIDDEN))
    p["W_q2"] = (0.28 / math.sqrt(D_HIDDEN)) * rng.standard_normal((D_QUAD, D_HIDDEN))
    p["V_q2"] = (0.25 / math.sqrt(VOCAB_SIZE)) * rng.standard_normal((D_QUAD, VOCAB_SIZE))
    q_y = _random_haar_rect(VOCAB_SIZE, D_HIDDEN, rng)
    sig_y = np.linspace(1.3, 1.0, VOCAB_SIZE)
    p["W_hy"] = sig_y[:, None] * q_y
    p["b_y"] = 0.05 * rng.standard_normal(VOCAB_SIZE)
    law = {
        "kind": "NEGATIVE_FULL_RANK_CHAOTIC_48D",
        "k_true": 48,
        "deg_true": None,
        "autonomous": False,
        "exact_relation": False,
        "rank_W_hy": VOCAB_SIZE,
    }
    return p, law


def _build_ctrl_neg_spectrum_matched_trap(donor_params: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    rng = _rng_np("aa-ctrl-neg-spec-trap")
    p: dict[str, np.ndarray] = {}
    for k in PARAM_KEYS:
        arr = donor_params[k]
        if arr.ndim == 2:
            m, n = arr.shape
            _, s, _ = np.linalg.svd(arr, full_matrices=False)
            r = len(s)
            u_rand = _random_haar_rect(m, r, rng)
            vt_rand = _random_haar_rect(r, n, rng)
            p[k] = (u_rand * s[None, :]) @ vt_rand
        else:
            p[k] = arr.copy()
            rng.shuffle(p[k])
    law = {
        "kind": "NEGATIVE_SPECTRUM_MATCHED_HAAR_TRAP",
        "donor_internal_name": "learned_grammar_s101",
        "k_true": 48,
        "deg_true": None,
        "autonomous": False,
        "exact_relation": False,
        "note": "Exact singular spectrum matched to learned_grammar_s101; all left/right singular bases replaced by independent Haar orthogonal matrices.",
    }
    return p, law


def generate_cohort() -> dict[str, Any]:
    """Generate all 12 cohort models, verify stability/equivariance, and write opaque + sealed artifacts."""
    t_start = time.perf_counter_ns()
    OPAQUE_DIR.mkdir(parents=True, exist_ok=True)
    SEALED_DIR.mkdir(parents=True, exist_ok=True)

    prose_buf = _load_projected_prose_buffer()
    models: dict[str, dict[str, Any]] = {}

    # 1. Unconstrained learned grammar RNNs (3 seeds)
    for seed in (101, 102, 103):
        name = f"learned_grammar_s{seed}"
        tr_full = _generate_grammar_stream(TRAIN_CORPUS_LEN, f"aa-grammar-train32k-{seed}")
        va = _generate_grammar_stream(VAL_LEN, f"aa-grammar-val-{seed}")
        te = _generate_grammar_stream(TEST_LEN, f"aa-grammar-test-{seed}")
        assert _check_window_disjoint(tr_full, te, 32), f"Overlap train/test in {name}"
        assert _check_window_disjoint(va, te, 32), f"Overlap val/test in {name}"
        params, meta = _train_unconstrained_rnn(tr_full, va, seed=seed, steps=600)
        models[name] = {
            "params": params,
            "train_tokens": tr_full[:TRAIN_LEN].copy(),
            "val_tokens": va,
            "test_tokens": te,
            "expected_class": "UNCONSTRAINED_LEARNED_GRAMMAR",
            "has_exact_relation_truth": False,
            "is_partial_truth": False,
            "basis_T": np.eye(D_HIDDEN),
            "basis_T_inv": np.eye(D_HIDDEN),
            "law": {"kind": "UNCONSTRAINED_ADAMW_GRAMMAR", **meta},
        }

    # 2. Unconstrained learned prose RNNs (3 seeds, strictly disjoint sections of pydoc_data.topics)
    prose_splits = (
        (0, 150000, 156144),
        (45000, 230000, 236144),
        (90000, 310000, 316144),
    )
    for (base, val_off, test_off), seed in zip(prose_splits, (201, 202, 203), strict=True):
        name = f"learned_prose_s{seed}"
        tr_full = _encode_text(prose_buf[base : base + TRAIN_CORPUS_LEN])
        va = _encode_text(prose_buf[val_off : val_off + VAL_LEN])
        te = _encode_text(prose_buf[test_off : test_off + TEST_LEN])
        assert len(tr_full) == TRAIN_CORPUS_LEN and len(va) == VAL_LEN and len(te) == TEST_LEN
        assert _check_window_disjoint(tr_full, va, 32), f"Overlap train/val in {name}"
        assert _check_window_disjoint(tr_full, te, 32), f"Overlap train/test in {name}"
        assert _check_window_disjoint(va, te, 32), f"Overlap val/test in {name}"
        params, meta = _train_unconstrained_rnn(tr_full, va, seed=seed, steps=600)
        models[name] = {
            "params": params,
            "train_tokens": tr_full[:TRAIN_LEN].copy(),
            "val_tokens": va,
            "test_tokens": te,
            "expected_class": "UNCONSTRAINED_LEARNED_PROSE",
            "has_exact_relation_truth": False,
            "is_partial_truth": False,
            "basis_T": np.eye(D_HIDDEN),
            "basis_T_inv": np.eye(D_HIDDEN),
            "law": {
                "kind": "UNCONSTRAINED_ADAMW_PROSE",
                "source": "stdlib pydoc_data.topics projected to 24-char VOCAB",
                "slice_offsets": {"train_corpus": base, "val": val_off, "test": test_off},
                **meta,
            },
        }

    # 3. Known-positive coordinate-aligned quadratic control
    p_qc, law_qc = _build_ctrl_pos_quad_coord()
    tr_qc = _sample_control_stream(p_qc, TRAIN_LEN, "aa-pos-qc-train")
    va_qc = _sample_control_stream(p_qc, VAL_LEN, "aa-pos-qc-val")
    te_qc = _sample_control_stream(p_qc, TEST_LEN, "aa-pos-qc-test")
    models["ctrl_pos_quad_coord"] = {
        "params": p_qc,
        "train_tokens": tr_qc,
        "val_tokens": va_qc,
        "test_tokens": te_qc,
        "expected_class": "EXACT_POSITIVE_COORD",
        "has_exact_relation_truth": True,
        "is_partial_truth": False,
        "basis_T": np.eye(D_HIDDEN),
        "basis_T_inv": np.eye(D_HIDDEN),
        "law": law_qc,
    }

    # 4. Known-positive transformed-basis quadratic control (dense non-orthogonal GL(48))
    p_qt, law_qt, t_qt, ti_qt = _build_ctrl_pos_quad_transformed()
    tr_qt = _sample_control_stream(p_qt, TRAIN_LEN, "aa-pos-qt-train")
    va_qt = _sample_control_stream(p_qt, VAL_LEN, "aa-pos-qt-val")
    te_qt = _sample_control_stream(p_qt, TEST_LEN, "aa-pos-qt-test")
    models["ctrl_pos_quad_transformed"] = {
        "params": p_qt,
        "train_tokens": tr_qt,
        "val_tokens": va_qt,
        "test_tokens": te_qt,
        "expected_class": "EXACT_POSITIVE_TRANSFORMED",
        "has_exact_relation_truth": True,
        "is_partial_truth": False,
        "basis_T": t_qt,
        "basis_T_inv": ti_qt,
        "law": law_qt,
    }

    # 5. Known-positive autonomous linear clock control (dense non-orthogonal GL(48))
    p_al, law_al, t_al, ti_al = _build_ctrl_pos_auton_linear_transformed()
    tr_al = _sample_control_stream(p_al, TRAIN_LEN, "aa-pos-al-train")
    va_al = _sample_control_stream(p_al, VAL_LEN, "aa-pos-al-val")
    te_al = _sample_control_stream(p_al, TEST_LEN, "aa-pos-al-test")
    models["ctrl_pos_auton_linear_transformed"] = {
        "params": p_al,
        "train_tokens": tr_al,
        "val_tokens": va_al,
        "test_tokens": te_al,
        "expected_class": "EXACT_POSITIVE_AUTONOMOUS_TRANSFORMED",
        "has_exact_relation_truth": True,
        "is_partial_truth": False,
        "basis_T": t_al,
        "basis_T_inv": ti_al,
        "law": law_al,
    }

    # 6. Partial-relation sub-alphabet control (dense O(48))
    p_pt, law_pt, t_pt, ti_pt = _build_ctrl_partial_subalphabet_transformed()
    delim_ids = tuple(law_pt["delimiter_token_ids"])
    tr_pt = _sample_control_stream(p_pt, TRAIN_LEN, "aa-partial-train", forced_delims=delim_ids, delim_prob=0.12)
    va_pt = _sample_control_stream(p_pt, VAL_LEN, "aa-partial-val", forced_delims=delim_ids, delim_prob=0.12)
    te_pt = _sample_control_stream(p_pt, TEST_LEN, "aa-partial-test", forced_delims=delim_ids, delim_prob=0.12)
    models["ctrl_partial_subalphabet_transformed"] = {
        "params": p_pt,
        "train_tokens": tr_pt,
        "val_tokens": va_pt,
        "test_tokens": te_pt,
        "expected_class": "PARTIAL_SUBALPHABET_TRANSFORMED",
        "has_exact_relation_truth": False,
        "is_partial_truth": True,
        "basis_T": t_pt,
        "basis_T_inv": ti_pt,
        "law": law_pt,
    }

    # 7. Negative control: chaotic full-rank 48D
    p_nc, law_nc = _build_ctrl_neg_chaotic_48d()
    tr_nc = _sample_control_stream(p_nc, TRAIN_LEN, "aa-neg-chaos-train")
    va_nc = _sample_control_stream(p_nc, VAL_LEN, "aa-neg-chaos-val")
    te_nc = _sample_control_stream(p_nc, TEST_LEN, "aa-neg-chaos-test")
    models["ctrl_neg_chaotic_48d"] = {
        "params": p_nc,
        "train_tokens": tr_nc,
        "val_tokens": va_nc,
        "test_tokens": te_nc,
        "expected_class": "NEGATIVE_CHAOTIC_48D",
        "has_exact_relation_truth": False,
        "is_partial_truth": False,
        "basis_T": np.eye(D_HIDDEN),
        "basis_T_inv": np.eye(D_HIDDEN),
        "law": law_nc,
    }

    # 8. Negative control: singular-spectrum-matched Haar trap
    p_nt, law_nt = _build_ctrl_neg_spectrum_matched_trap(models["learned_grammar_s101"]["params"])
    tr_nt = _sample_control_stream(p_nt, TRAIN_LEN, "aa-neg-trap-train")
    va_nt = _sample_control_stream(p_nt, VAL_LEN, "aa-neg-trap-val")
    te_nt = _sample_control_stream(p_nt, TEST_LEN, "aa-neg-trap-test")
    models["ctrl_neg_spectrum_matched_trap"] = {
        "params": p_nt,
        "train_tokens": tr_nt,
        "val_tokens": va_nt,
        "test_tokens": te_nt,
        "expected_class": "NEGATIVE_SPECTRUM_MATCHED_TRAP",
        "has_exact_relation_truth": False,
        "is_partial_truth": False,
        "basis_T": np.eye(D_HIDDEN),
        "basis_T_inv": np.eye(D_HIDDEN),
        "law": law_nt,
    }

    # Verify GL(48) basis-transform equivariance check on a fresh test instance
    eq_t, eq_ti = _well_conditioned_gl(D_HIDDEN, 0.65, 1.55, _rng_np("aa-equivariance-check"))
    p_orig = models["ctrl_pos_quad_coord"]["params"]
    toks_eq = models["ctrl_pos_quad_coord"]["val_tokens"][:128]
    h_a, l_a = forward_np(p_orig, toks_eq)
    h_b, l_b = forward_np(apply_basis_transform(p_orig, eq_t, eq_ti), toks_eq)
    eq_state_err = float(np.max(np.abs(h_b - (eq_t @ h_a.T).T)))
    eq_logit_err = float(np.max(np.abs(l_b - l_a)))
    assert eq_state_err < 1e-12 and eq_logit_err < 1e-12, f"Equivariance check failed: {eq_state_err}, {eq_logit_err}"

    # Deterministic opaque permutation via SHA-256 of internal name
    ordered_internal = sorted(models.keys(), key=lambda n: _sha256_bytes(f"{n}-aa0-perm-v1".encode("utf-8")))

    opaque_entries: list[dict[str, Any]] = []
    sealed_arrays: dict[str, np.ndarray] = {}
    sealed_meta: dict[str, Any] = {}
    test_token_hashes: dict[str, str] = {}

    for idx, internal_name in enumerate(ordered_internal):
        opaque_id = f"M_{idx:02d}"
        item = models[internal_name]
        params = item["params"]
        tr, va, te = item["train_tokens"], item["val_tokens"], item["test_tokens"]

        h_tr, _ = forward_np(params, tr)
        h_va, _ = forward_np(params, va)
        max_h_tr = float(np.max(np.abs(h_tr)))
        max_h_va = float(np.max(np.abs(h_va)))
        if not (np.isfinite(max_h_tr) and np.isfinite(max_h_va) and max(max_h_tr, max_h_va) < 25.0):
            raise RuntimeError(f"Unbounded rollout in {internal_name}: train={max_h_tr}, val={max_h_va}")

        # Export ONLY opaque weights + train_tokens + val_tokens (NO labels, NO test_tokens, NO laws)
        opaque_npz = OPAQUE_DIR / f"{opaque_id}.npz"
        save_dict = {k: params[k] for k in PARAM_KEYS}
        save_dict["train_tokens"] = tr
        save_dict["val_tokens"] = va
        np.savez(opaque_npz, **save_dict)

        opaque_entries.append(
            {
                "opaque_id": opaque_id,
                "npz_relpath": str(opaque_npz.relative_to(REPO_ROOT)),
                "npz_sha256": _sha256_file(opaque_npz),
                "param_sha256": _sha256_bytes(b"".join(params[k].tobytes() for k in PARAM_KEYS)),
                "train_tokens_sha256": _sha256_bytes(tr.tobytes()),
                "val_tokens_sha256": _sha256_bytes(va.tobytes()),
                "train_len": int(len(tr)),
                "val_len": int(len(va)),
                "max_abs_h_train": round(max_h_tr, 6),
                "max_abs_h_val": round(max_h_va, 6),
            }
        )

        # Seal true mapping + basis transforms + test_tokens in evaluator-only archive
        sealed_arrays[f"{opaque_id}__test_tokens"] = te
        sealed_arrays[f"{opaque_id}__basis_T"] = item["basis_T"]
        sealed_arrays[f"{opaque_id}__basis_T_inv"] = item["basis_T_inv"]
        test_token_hashes[opaque_id] = _sha256_bytes(te.tobytes())
        sealed_meta[opaque_id] = {
            "internal_name": internal_name,
            "expected_class": item["expected_class"],
            "has_exact_relation_truth": bool(item["has_exact_relation_truth"]),
            "is_partial_truth": bool(item["is_partial_truth"]),
            "test_len": int(len(te)),
            "test_tokens_sha256": test_token_hashes[opaque_id],
            "law": item["law"],
        }

    sealed_arrays["meta_json"] = np.frombuffer(json.dumps(sealed_meta, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    np.savez(SEALED_ARCHIVE_PATH, **sealed_arrays)
    sealed_sha = _sha256_file(SEALED_ARCHIVE_PATH)
    total_ms = (time.perf_counter_ns() - t_start) / 1e6

    opaque_manifest = {
        "schema_version": "phase_aa0_proposer_opaque_manifest/v1",
        "experiment_id": "PAA0-COHORT-OPAQUE-0",
        "cohort_provenance_label": COHORT_PROVENANCE_LABEL,
        "exposure_record": {
            "phase_aa_comparison_archive_opened": False,
            "phase_aa_full_relay_opened": False,
            "prior_answers_or_polynomials_read": False,
            "prior_checkpoints_named_by_family_read": False,
            "prior_phase_authorship": "PHASE_S_THROUGH_Z_AUTHOR (base commit 978acc27536213255222d761e5c44b49f962d443)",
            "protocol_availability_scan": (
                "Read-only regex scan across scripts/, scratch/, and llmopt/ confirmed NO earlier "
                "48-hidden-unit character-model training protocol exists in-repo (only an unrelated "
                "modular-arithmetic CompositionalSeqModel('Recurrent_GRU', d_model=48, p_out=p) match "
                "at llmopt/weightspace/high_precision_learning_divergence_and_phase_transitions.py:187)."
            ),
        },
        "architecture": {
            "name": "universal_gl48_residual_bilinear_tanh_char_rnn",
            "vocab": VOCAB,
            "vocab_size": VOCAB_SIZE,
            "d_hidden": D_HIDDEN,
            "d_quad": D_QUAD,
            "param_keys": list(PARAM_KEYS),
            "param_shapes": {k: list(v) for k, v in PARAM_SHAPES.items()},
            "total_params_per_model": int(sum(math.prod(v) for v in PARAM_SHAPES.values())),
        },
        "n_models": len(opaque_entries),
        "gl48_equivariance_check": {
            "max_state_err": eq_state_err,
            "max_logit_err": eq_logit_err,
            "passed": bool(eq_state_err < 1e-12 and eq_logit_err < 1e-12),
        },
        "generation_ms": round(total_ms, 2),
        "scipy_imported": "scipy" in sys.modules,
        "models": opaque_entries,
    }
    OPAQUE_MANIFEST_PATH.write_text(json.dumps(opaque_manifest, indent=2) + "\n", encoding="utf-8")

    eval_commitment = {
        "schema_version": "phase_aa0_evaluator_commitment/v1",
        "experiment_id": "PAA0-EVAL-COMMITMENT-0",
        "cohort_provenance_label": COHORT_PROVENANCE_LABEL,
        "sealed_archive_relpath": str(SEALED_ARCHIVE_PATH.relative_to(REPO_ROOT)),
        "sealed_archive_sha256": sealed_sha,
        "n_models": len(test_token_hashes),
        "test_len_per_model": TEST_LEN,
        "test_tokens_sha256_by_opaque_id": test_token_hashes,
        "note": "Contains SHA-256 commitments only. Zero model names, laws, basis transforms, or test tokens exposed pre-freeze.",
        "scipy_imported": "scipy" in sys.modules,
    }
    EVAL_COMMITMENT_PATH.write_text(json.dumps(eval_commitment, indent=2) + "\n", encoding="utf-8")

    return {
        "opaque_manifest": opaque_manifest,
        "eval_commitment": eval_commitment,
    }
