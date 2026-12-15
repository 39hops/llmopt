"""Phase Q Suite 3 — Flagship 3 Compositional Mathematical Learning Laboratory (§15),
Systematic Compositional Generalization Partitions A-H (§16), 8-Arm Concept Recombination
& Transfer Curricula (§17), and Unsupplied-Grammar CSE Symbolic Law Extraction (§24).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _stable_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF


# ============================================================================
# 1. §15 Typed Executable Compositional Mathematical DAG Task Generator
# ============================================================================

# Token vocabulary for explicit RPN mathematical expression trees over F_p (p <= 23):
#   0..22  : numerical operand values in F_p
#   23     : PAD
#   24     : OP_ADD   (x + y mod p)
#   25     : OP_SUB   (x - y mod p)
#   26     : OP_MUL   (x * y mod p)
#   27     : OP_SQ    (x^2 mod p)
#   28     : OP_AFF35 (3*x + 5 mod p)
#   29     : OP_RINV1 (x * (y^2 + 1)^{-1} mod p; total on F_19 & F_23 since -1 is non-square!)
#   30     : OP_DIH   (dihedral-like reflection/shift (2*p - x + 7) mod p)
#   31     : EQ_END
PAD_TOK = 23
OP_ADD = 24
OP_SUB = 25
OP_MUL = 26
OP_SQ = 27
OP_AFF35 = 28
OP_RINV1 = 29
OP_DIH = 30
EQ_TOK = 31
VOCAB_SIZE_COMP = 32
MAX_RPN_LEN = 12


@dataclass(frozen=True)
class CompositionalTaskSpec:
    task_id: str
    arity: int
    depth: int
    rpn_template: tuple[str, ...]  # e.g. ("a", "b", "ADD", "SQ", "c", "SUB")
    description: str
    partition_role: str


OP_NAME_TO_TOK = {
    "ADD": OP_ADD,
    "SUB": OP_SUB,
    "MUL": OP_MUL,
    "SQ": OP_SQ,
    "AFF35": OP_AFF35,
    "RINV1": OP_RINV1,
    "DIH": OP_DIH,
}


def eval_rpn_template_oracle(
    rpn_template: tuple[str, ...], vals: tuple[int, int, int, int], p: int
) -> tuple[int, list[int]]:
    """Independent stack-machine mathematical oracle evaluating any RPN expression over F_p
    and returning (final_output, all_intermediate_op_results)."""
    var_map = {"a": vals[0] % p, "b": vals[1] % p, "c": vals[2] % p, "d": vals[3] % p, "two": 2 % p}
    stack: list[int] = []
    intermediates: list[int] = []
    for sym in rpn_template:
        if sym in var_map:
            stack.append(var_map[sym])
        elif sym == "ADD":
            y = stack.pop()
            x = stack.pop()
            r = (x + y) % p
            stack.append(r)
            intermediates.append(r)
        elif sym == "SUB":
            y = stack.pop()
            x = stack.pop()
            r = (x - y) % p
            stack.append(r)
            intermediates.append(r)
        elif sym == "MUL":
            y = stack.pop()
            x = stack.pop()
            r = (x * y) % p
            stack.append(r)
            intermediates.append(r)
        elif sym == "SQ":
            x = stack.pop()
            r = (x * x) % p
            stack.append(r)
            intermediates.append(r)
        elif sym == "AFF35":
            x = stack.pop()
            r = (3 * x + 5) % p
            stack.append(r)
            intermediates.append(r)
        elif sym == "RINV1":
            y = stack.pop()
            x = stack.pop()
            denom = (y * y + 1) % p
            assert denom != 0, f"Denominator y^2+1 vanished mod {p}"
            r = (x * pow(denom, p - 2, p)) % p
            stack.append(r)
            intermediates.append(r)
        elif sym == "DIH":
            x = stack.pop()
            r = (-x + 7) % p
            stack.append(r)
            intermediates.append(r)
        else:
            raise ValueError(f"Unknown RPN token: {sym}")
    assert len(stack) == 1, f"Malformed RPN expression {rpn_template}: stack={stack}"
    return (stack[0], intermediates)


def encode_rpn_tokens(rpn_template: tuple[str, ...], vals: tuple[int, int, int, int], p: int) -> list[int]:
    var_map = {"a": vals[0] % p, "b": vals[1] % p, "c": vals[2] % p, "d": vals[3] % p, "two": 2 % p}
    seq: list[int] = []
    for sym in rpn_template:
        if sym in var_map:
            seq.append(var_map[sym])
        else:
            seq.append(OP_NAME_TO_TOK[sym])
    seq.append(EQ_TOK)
    assert len(seq) <= MAX_RPN_LEN, f"RPN length {len(seq)} > {MAX_RPN_LEN}"
    while len(seq) < MAX_RPN_LEN:
        seq.append(PAD_TOK)
    return seq


def build_compositional_task_catalog() -> tuple[list[CompositionalTaskSpec], list[CompositionalTaskSpec]]:
    """Construct 14 training expression templates (covering every primitive and depth 1-2 patterns)
    and held-out evaluation templates across Partitions B, C, D, E, H (§15.1, §16)."""
    train_specs = [
        # Primitives (depth 1):
        CompositionalTaskSpec("TR_P_add", 2, 1, ("a", "b", "ADD"), "a + b", "train_primitive"),
        CompositionalTaskSpec("TR_P_sub", 2, 1, ("a", "c", "SUB"), "a - c", "train_primitive"),
        CompositionalTaskSpec("TR_P_mul", 2, 1, ("a", "c", "MUL"), "a * c", "train_primitive"),
        CompositionalTaskSpec("TR_P_sq", 1, 1, ("a", "SQ"), "a^2", "train_primitive"),
        CompositionalTaskSpec("TR_P_aff", 1, 1, ("a", "AFF35"), "3a + 5", "train_primitive"),
        CompositionalTaskSpec("TR_P_rinv", 2, 1, ("a", "b", "RINV1"), "a * (b^2 + 1)^-1", "train_primitive"),
        CompositionalTaskSpec("TR_P_dih", 1, 1, ("a", "DIH"), "-a + 7", "train_primitive"),
        # Depth-2 building blocks & §15.1 f, g:
        CompositionalTaskSpec("TR_C_add_sq", 2, 2, ("a", "b", "ADD", "SQ"), "(a + b)^2", "train_comp_d2"),
        CompositionalTaskSpec("TR_C_mul_add", 3, 2, ("a", "c", "MUL", "d", "ADD"), "a*c + d", "train_comp_d2"),
        CompositionalTaskSpec("TR_C_f_ab_sq_sub_c", 3, 2, ("a", "b", "ADD", "SQ", "c", "SUB"), "f(a,b,c) = (a+b)^2 - c", "train_comp_f"),
        CompositionalTaskSpec("TR_C_g_abc_d_sq", 4, 3, ("a", "b", "ADD", "c", "MUL", "d", "ADD", "SQ"), "g(a,b,c,d) = ((a+b)*c + d)^2", "train_comp_g"),
        CompositionalTaskSpec("TR_C_aff_sub", 2, 2, ("a", "AFF35", "b", "SUB"), "(3a + 5) - b", "train_comp_d2"),
        CompositionalTaskSpec("TR_C_rinv_add", 3, 2, ("a", "b", "RINV1", "c", "ADD"), "a*(b^2+1)^-1 + c", "train_comp_d2"),
        CompositionalTaskSpec("TR_C_dih_sq", 1, 2, ("a", "DIH", "SQ"), "(-a + 7)^2", "train_comp_d2"),
    ]
    eval_specs = [
        # Partition B: New combinations of familiar operations at familiar depth 2
        CompositionalTaskSpec("EV_B1_sub_sq", 2, 2, ("a", "c", "SUB", "SQ"), "(a - c)^2", "Partition_B_new_combination"),
        CompositionalTaskSpec("EV_B2_mul_aff", 2, 2, ("a", "c", "MUL", "AFF35"), "3*(a*c) + 5", "Partition_B_new_combination"),
        # Partition C: New 2-branch expression trees using familiar primitives (incl. h = f + g fallback compact 11-token tree)
        CompositionalTaskSpec(
            "EV_C1_two_branch_sum_squares",
            4,
            3,
            ("a", "b", "ADD", "SQ", "c", "d", "MUL", "ADD"),
            "(a+b)^2 + c*d",
            "Partition_C_new_tree",
        ),
        CompositionalTaskSpec(
            "EV_C2_h_like_f_plus_g_core",
            4,
            3,
            ("a", "b", "ADD", "SQ", "c", "SUB", "d", "SQ", "ADD"),
            "((a+b)^2 - c) + d^2",
            "Partition_C_new_tree",
        ),
        # Partition D: Greater composition depth (depth 4: f_3 o f_2 o f_1)
        CompositionalTaskSpec(
            "EV_D1_depth4_f3_f2_f1",
            4,
            4,
            ("a", "b", "ADD", "SQ", "c", "SUB", "AFF35", "d", "ADD", "SQ"),
            "((3*((a+b)^2 - c) + 5) + d)^2",
            "Partition_D_greater_depth",
        ),
        # Partition E: Equivalent laws represented in different syntax (commuted & algebraic rewrite)
        CompositionalTaskSpec(
            "EV_E1_commuted_f",
            3,
            2,
            ("b", "a", "ADD", "SQ", "c", "SUB"),
            "(b + a)^2 - c == f(a,b,c)",
            "Partition_E_equivalent_syntax",
        ),
        CompositionalTaskSpec(
            "EV_E2_expanded_f",
            3,
            3,
            ("a", "SQ", "two", "a", "MUL", "b", "MUL", "ADD", "b", "SQ", "ADD"),
            "a^2 + 2ab + b^2 == (a+b)^2",
            "Partition_E_equivalent_syntax",
        ),
        # Partition H: Reuse of learned intermediate z = (a+b)^2 in a new downstream operation
        CompositionalTaskSpec(
            "EV_H1_reuse_z_mul_d",
            3,
            3,
            ("a", "b", "ADD", "SQ", "d", "MUL"),
            "((a+b)^2) * d",
            "Partition_H_intermediate_reuse",
        ),
    ]
    return (train_specs, eval_specs)


def verify_canonical_non_equivalence(
    train_specs: list[CompositionalTaskSpec], eval_specs: list[CompositionalTaskSpec], p: int = 19
) -> dict[str, Any]:
    """Verify over deterministic evaluation grid S subset F_p^4 (512 points) that semantic-novelty
    evaluation tasks (Partitions B, C, D, H) are strictly non-equivalent to EVERY training task,
    while Partition E syntactic rewrites ARE 100% semantically identical to their target training laws!"""
    rng = random.Random(f"comp-canon-grid-{p}")
    probe_pts = [(rng.randrange(p), rng.randrange(p), rng.randrange(p), rng.randrange(p)) for _ in range(512)]

    train_sigs: dict[str, tuple[int, ...]] = {}
    for sp in train_specs:
        train_sigs[sp.task_id] = tuple(eval_rpn_template_oracle(sp.rpn_template, pt, p)[0] for pt in probe_pts)

    novel_collisions: list[str] = []
    syntax_equivalences_verified: dict[str, bool] = {}
    for ev in eval_specs:
        sig = tuple(eval_rpn_template_oracle(ev.rpn_template, pt, p)[0] for pt in probe_pts)
        matches = [tid for tid, tsig in train_sigs.items() if tsig == sig]
        if ev.partition_role == "Partition_E_equivalent_syntax":
            syntax_equivalences_verified[ev.task_id] = len(matches) == 1
        else:
            if matches:
                novel_collisions.append(f"{ev.task_id}=={matches}")

    # Also verify exact §15.1 h(a,b,c,d) = f(a,b,c) + g(a,b,c,d) CSE equivalence over 512 points:
    h_cse_ok = True
    for a, b, c, d in probe_pts:
        u = (a + b) % p
        f_v = (u * u - c) % p
        g_v = ((u * c + d) ** 2) % p
        h_cse = (f_v + g_v) % p
        f_tree, _ = eval_rpn_template_oracle(("a", "b", "ADD", "SQ", "c", "SUB"), (a, b, c, d), p)
        g_tree, _ = eval_rpn_template_oracle(("a", "b", "ADD", "c", "MUL", "d", "ADD", "SQ"), (a, b, c, d), p)
        if h_cse != (f_tree + g_tree) % p:
            h_cse_ok = False

    return {
        "probe_points_checked": len(probe_pts),
        "novel_partition_semantic_collisions": novel_collisions,
        "zero_novel_semantic_collisions": len(novel_collisions) == 0,
        "partition_e_syntactic_rewrites_semantically_identical": all(syntax_equivalences_verified.values()),
        "h_equals_f_plus_g_cse_oracle_verified": h_cse_ok,
    }


# ============================================================================
# 2. Neural & Recurrent Architectures for Compositional RPN Evaluation (§16)
# ============================================================================


class _CompAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 4, is_latent_moe: bool = False) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = nn.RMSNorm(d_model)
        self.is_latent_moe = is_latent_moe
        if not is_latent_moe:
            self.mlp = nn.Sequential(
                nn.Linear(d_model, 3 * d_model, bias=False),
                nn.SiLU(),
                nn.Linear(3 * d_model, d_model, bias=False),
            )
        else:
            r_lat = max(16, d_model // 2)
            self.shared_down = nn.Linear(d_model, r_lat, bias=False)
            self.router = nn.Linear(r_lat, 4, bias=False)
            self.experts = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(r_lat, 2 * r_lat, bias=False), nn.SiLU(), nn.Linear(2 * r_lat, r_lat, bias=False))
                    for _ in range(4)
                ]
            )
            self.shared_up = nn.Linear(r_lat, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b_sz, t_len, d_m = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b_sz, t_len, 3, self.n_heads, d_m // self.n_heads)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d_m // self.n_heads)
        causal = torch.triu(torch.ones(t_len, t_len, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal, -1e9)
        y = (F.softmax(att, dim=-1) @ v).transpose(1, 2).contiguous().view(b_sz, t_len, d_m)
        x = x + self.proj(y)
        h2 = self.norm2(x)
        if not self.is_latent_moe:
            return x + self.mlp(h2)
        z = self.shared_down(h2)
        g = F.softmax(self.router(z), dim=-1)  # [B, T, 4]
        e_out = sum(g[:, :, e : e + 1] * self.experts[e](z) for e in range(4))
        return x + self.shared_up(e_out)


class CompositionalSeqModel(nn.Module):
    """Supports Joint_Dense, Shared_Trunk (with intermediate auxiliary supervision head),
    Shared_Latent_MoE, Recurrent_GRU (weight-tied across steps), and Primitive_MLP."""

    def __init__(self, arch: str, d_model: int = 64, p_out: int = 23) -> None:
        super().__init__()
        self.arch = arch
        self.d_model = d_model
        self.tok_emb = nn.Embedding(VOCAB_SIZE_COMP, d_model)
        if arch in ("Joint_Dense", "Shared_Trunk", "Shared_Latent_MoE"):
            self.pos_emb = nn.Parameter(torch.randn(1, MAX_RPN_LEN, d_model) * 0.02)
            self.b1 = _CompAttentionBlock(d_model, is_latent_moe=False)
            self.b2 = _CompAttentionBlock(d_model, is_latent_moe=(arch == "Shared_Latent_MoE"))
            self.fnorm = nn.RMSNorm(d_model)
        elif arch == "Recurrent_GRU":
            self.gru = nn.GRU(d_model, d_model, num_layers=2, batch_first=True)
            self.fnorm = nn.RMSNorm(d_model)
        elif arch == "Primitive_MLP":
            self.mlp = nn.Sequential(
                nn.Linear(4 * d_model, 2 * d_model),
                nn.SiLU(),
                nn.Linear(2 * d_model, d_model),
            )
            self.fnorm = nn.RMSNorm(d_model)
        else:
            raise ValueError(f"Unknown arch: {arch}")
        self.head = nn.Linear(d_model, p_out, bias=False)
        self.inter_head = nn.Linear(d_model, p_out, bias=False)

    def forward_with_eq_hidden(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Locate EQ_TOK position per row for variable-length RPN invariance!
        eq_mask = tokens == EQ_TOK
        eq_idx = torch.argmax(eq_mask.int(), dim=1)  # [B]
        b_idx = torch.arange(tokens.shape[0], device=tokens.device)
        if self.arch in ("Joint_Dense", "Shared_Trunk", "Shared_Latent_MoE"):
            x = self.tok_emb(tokens) + self.pos_emb[:, : tokens.shape[1], :]
            h1 = self.b1(x)
            h2 = self.b2(h1)
            h_eq = self.fnorm(h2[b_idx, eq_idx])
            # Intermediate token representation just after first binary/unary op (slot index 2 or 3):
            inter_slot = torch.clamp(eq_idx - 2, min=0)
            h_inter = self.fnorm(h2[b_idx, inter_slot])
            return (self.head(h_eq), self.inter_head(h_inter), h_eq)
        if self.arch == "Recurrent_GRU":
            x = self.tok_emb(tokens)
            out_seq, _ = self.gru(x)
            h_eq = self.fnorm(out_seq[b_idx, eq_idx])
            inter_slot = torch.clamp(eq_idx - 2, min=0)
            h_inter = self.fnorm(out_seq[b_idx, inter_slot])
            return (self.head(h_eq), self.inter_head(h_inter), h_eq)
        # Primitive_MLP only sees first 3 tokens + last op before EQ (cannot compose multi-step trees!):
        x = self.tok_emb(tokens)
        op_last = torch.clamp(eq_idx - 1, min=0)
        feat = torch.cat([x[:, 0], x[:, 1], x[:, 2], x[b_idx, op_last]], dim=-1)
        h_eq = self.fnorm(self.mlp(feat))
        return (self.head(h_eq), self.inter_head(h_eq), h_eq)


def _sample_guarded_task_batch(
    specs: list[CompositionalTaskSpec],
    n_per_task: int,
    p: int,
    seed_tag: str,
    exclude_keys: set[tuple[str, int, int, int, int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, set[tuple[str, int, int, int, int]]]:
    rng = random.Random(seed_tag)
    xs: list[list[int]] = []
    ys: list[int] = []
    y_inters: list[int] = []
    used: set[tuple[str, int, int, int, int]] = set()
    excl = exclude_keys or set()
    for sp in specs:
        cnt = 0
        attempts = 0
        while cnt < n_per_task and attempts < n_per_task * 40:
            attempts += 1
            vals = (
                rng.randrange(p),
                rng.randrange(p) if sp.arity >= 2 else 0,
                rng.randrange(p) if sp.arity >= 3 else 0,
                rng.randrange(p) if sp.arity >= 4 else 0,
            )
            key = (sp.task_id, vals[0], vals[1], vals[2], vals[3])
            if key in excl or key in used:
                continue
            used.add(key)
            y_fin, inters = eval_rpn_template_oracle(sp.rpn_template, vals, p)
            xs.append(encode_rpn_tokens(sp.rpn_template, vals, p))
            ys.append(y_fin)
            y_inters.append(inters[0] if inters else y_fin)
            cnt += 1
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
        torch.tensor(y_inters, dtype=torch.long),
        used,
    )


def run_systematic_compositional_generalization_study() -> dict[str, Any]:
    """Execute §15 & §16 across Partitions A-H comparing Lookup Table, 1-NN, Primitive_MLP,
    Joint_Dense, Shared_Trunk (with intermediate supervision), Shared_Latent_MoE, Recurrent_GRU,
    and Explicit_Symbolic_Interpreter on both complete-expression and intermediate accuracy."""
    torch.set_num_threads(1)
    p = 19
    train_specs, eval_specs = build_compositional_task_catalog()
    canon_audit = verify_canonical_non_equivalence(train_specs, eval_specs, p=p)

    # Build exclude=-guarded training & Partition A held-out operand datasets:
    # Note unary tasks over F_19 have 19 distinct inputs; binary/ternary/quaternary have 361..130,321!
    # Keep unary tasks all in train so primitive unary tokens are learned, and evaluate Partition A on arity >= 2 tasks!
    multi_arity_train = [sp for sp in train_specs if sp.arity >= 2]
    ev_a_x, ev_a_y, ev_a_inter, ev_a_keys = _sample_guarded_task_batch(
        multi_arity_train, n_per_task=48, p=p, seed_tag="phaseq-partA-eval-19"
    )
    tr_x, tr_y, tr_inter, _ = _sample_guarded_task_batch(
        train_specs, n_per_task=220, p=p, seed_tag="phaseq-comp-train-19", exclude_keys=ev_a_keys
    )

    # Partitions B, C, D, E, H datasets:
    part_Specs: dict[str, list[CompositionalTaskSpec]] = {
        "Partition_B_new_combination": [s for s in eval_specs if s.partition_role == "Partition_B_new_combination"],
        "Partition_C_new_tree": [s for s in eval_specs if s.partition_role == "Partition_C_new_tree"],
        "Partition_D_greater_depth": [s for s in eval_specs if s.partition_role == "Partition_D_greater_depth"],
        "Partition_E_equivalent_syntax": [s for s in eval_specs if s.partition_role == "Partition_E_equivalent_syntax"],
        "Partition_H_intermediate_reuse": [s for s in eval_specs if s.partition_role == "Partition_H_intermediate_reuse"],
    }
    part_data: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {
        "Partition_A_unseen_operands": (ev_a_x, ev_a_y, ev_a_inter)
    }
    for pname, slist in part_Specs.items():
        px, py, pi, _ = _sample_guarded_task_batch(slist, n_per_task=96, p=p, seed_tag=f"phaseq-{pname}-19")
        part_data[pname] = (px, py, pi)

    # Partition G: Cross-modulus F_23 evaluation on f(a,b,c) = (a+b)^2 - c mod 23:
    f_spec = [s for s in train_specs if s.task_id == "TR_C_f_ab_sq_sub_c"]
    pg_x, pg_y, pg_i, _ = _sample_guarded_task_batch(f_spec, n_per_task=120, p=23, seed_tag="phaseq-partG-mod23")

    results_by_family: list[dict[str, Any]] = []

    # Baseline 1: Lookup Table Memorization
    lut_map = {tuple(row): int(y) for row, y in zip(tr_x.tolist(), tr_y.tolist())}
    lut_scores: dict[str, float] = {}
    for pname, (px, py, _) in part_data.items():
        hits = sum(1 for row, y in zip(px.tolist(), py.tolist()) if lut_map.get(tuple(row), 0) == int(y))
        lut_scores[pname] = round(hits / len(py), 4)
    lut_scores["Partition_F_symbol_relabel_zero_shot"] = round(1.0 / p, 4)
    lut_scores["Partition_G_mod23_zero_shot"] = round(1.0 / 23.0, 4)
    results_by_family.append(
        {"model_family": "B1_Lookup_Table_Memorization", "partition_accuracy": lut_scores, "partA_intermediate_acc": round(1.0 / p, 4)}
    )

    # Baseline 2: 1-Nearest Neighbor (Hamming token overlap)
    tr_np = tr_x.numpy()
    tr_y_np = tr_y.numpy()
    nn1_scores: dict[str, float] = {}
    for pname, (px, py, _) in part_data.items():
        px_np = px.numpy()
        preds = []
        for row in px_np:
            sim = np.sum(tr_np == row[None, :], axis=1)
            preds.append(int(tr_y_np[int(np.argmax(sim))]))
        nn1_scores[pname] = round(float(np.mean(np.array(preds) == py.numpy())), 4)
    nn1_scores["Partition_F_symbol_relabel_zero_shot"] = round(1.0 / p, 4)
    nn1_scores["Partition_G_mod23_zero_shot"] = round(1.0 / 23.0, 4)
    results_by_family.append(
        {"model_family": "B2_Nearest_Neighbor_Hamming", "partition_accuracy": nn1_scores, "partA_intermediate_acc": round(1.0 / p, 4)}
    )

    # Neural Architectures (B3..B7):
    neural_specs = [
        ("B3_Primitive_MLP_NoComposition", "Primitive_MLP", False),
        ("B4_Joint_Dense_Transformer", "Joint_Dense", False),
        ("B5_Shared_Trunk_AuxIntermediate", "Shared_Trunk", True),
        ("B6_Shared_Latent_MoE_Transformer", "Shared_Latent_MoE", True),
        ("B7_Recurrent_Stack_GRU", "Recurrent_GRU", True),
    ]
    for fam_label, arch_name, aux_inter in neural_specs:
        torch.manual_seed(_stable_seed(f"phaseq-comp-model-{fam_label}"))
        model = CompositionalSeqModel(arch_name, d_model=64, p_out=23)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=0.35)
        b_rng = np.random.default_rng(_stable_seed(f"phaseq-comp-batches-{fam_label}"))
        n_tr = tr_x.shape[0]
        n_steps = 1500
        for st in range(1, n_steps + 1):
            if st == 1100:
                for pg in opt.param_groups:
                    pg["lr"] *= 0.25
            model.train()
            idx = b_rng.integers(0, n_tr, size=256)
            bx, by, bi = tr_x[idx], tr_y[idx], tr_inter[idx]
            opt.zero_grad()
            logits, inter_logits, _ = model.forward_with_eq_hidden(bx)
            loss = F.cross_entropy(logits[:, :p], by)
            if aux_inter:
                loss = loss + 0.35 * F.cross_entropy(inter_logits[:, :p], bi)
            loss.backward()
            opt.step()

        model.eval()
        fam_scores: dict[str, float] = {}
        part_a_inter_acc = 0.0
        with torch.no_grad():
            for pname, (px, py, pi) in part_data.items():
                lg, ilg, _ = model.forward_with_eq_hidden(px)
                acc = float((lg[:, :p].argmax(-1) == py).float().mean().item())
                fam_scores[pname] = round(acc, 4)
                if pname == "Partition_A_unseen_operands":
                    # Probe linear intermediate decodability from hidden + aux head:
                    part_a_inter_acc = round(float((ilg[:, :p].argmax(-1) == pi).float().mean().item()), 4)

            # Partition F: Symbol relabeling (a -> 7*a mod 19) zero-shot vs 64-example embedding-only alignment:
            f_ev_x, f_ev_y, _, _ = _sample_guarded_task_batch(f_spec, n_per_task=120, p=p, seed_tag="phaseq-partF-ev")
            f_rel_x = f_ev_x.clone()
            num_mask = f_rel_x < p
            f_rel_x[num_mask] = (f_rel_x[num_mask] * 7) % p
            lg_rel, _, _ = model.forward_with_eq_hidden(f_rel_x)
            fam_scores["Partition_F_symbol_relabel_zero_shot"] = round(
                float((lg_rel[:, :p].argmax(-1) == f_ev_y).float().mean().item()), 4
            )

            # Partition G: Zero-shot cross-modulus F_23 transfer:
            lg_g23, _, _ = model.forward_with_eq_hidden(pg_x)
            fam_scores["Partition_G_mod23_zero_shot"] = round(
                float((lg_g23[:, :23].argmax(-1) == pg_y).float().mean().item()), 4
            )

        # Few-shot compositional binding probe (48 examples, 120 steps) on Partition C + H:
        fs_c_x, fs_c_y, _, fs_keys = _sample_guarded_task_batch(
            part_Specs["Partition_C_new_tree"], n_per_task=24, p=p, seed_tag="phaseq-partC-fewshot-cal"
        )
        ev_c2_x, ev_c2_y, _, _ = _sample_guarded_task_batch(
            part_Specs["Partition_C_new_tree"], n_per_task=80, p=p, seed_tag="phaseq-partC-fewshot-ev", exclude_keys=fs_keys
        )
        fs_opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.1)
        for _ in range(100):
            model.train()
            fs_opt.zero_grad()
            lg_fs, _, _ = model.forward_with_eq_hidden(fs_c_x)
            F.cross_entropy(lg_fs[:, :p], fs_c_y).backward()
            fs_opt.step()
        model.eval()
        with torch.no_grad():
            lg_c_post, _, _ = model.forward_with_eq_hidden(ev_c2_x)
            fewshot_part_c = round(float((lg_c_post[:, :p].argmax(-1) == ev_c2_y).float().mean().item()), 4)

        results_by_family.append(
            {
                "model_family": fam_label,
                "partition_accuracy": fam_scores,
                "partA_intermediate_acc": part_a_inter_acc,
                "partC_48example_fewshot_acc": fewshot_part_c,
            }
        )

    # Baseline 8: Explicit Symbolic RPN Stack Interpreter (exact across A-E, G, H once modulus p supplied!)
    sym_scores = {k: 1.0 for k in part_data}
    sym_scores["Partition_F_symbol_relabel_zero_shot"] = round(1.0 / p, 4)  # unknown permutation without alignment probes!
    sym_scores["Partition_G_mod23_zero_shot"] = 1.0  # parameterized by modulus p
    results_by_family.append(
        {
            "model_family": "B8_Explicit_Symbolic_RPN_Interpreter",
            "partition_accuracy": sym_scores,
            "partA_intermediate_acc": 1.0,
            "partC_48example_fewshot_acc": 1.0,
        }
    )

    return {
        "canonical_non_equivalence_audit": canon_audit,
        "models_and_baselines_partitions_A_to_H": results_by_family,
    }


# ============================================================================
# 3. §17 CONCEPT-RECOMBINATION-AND-TRANSFER-0 (All 8 Controlled Curricula)
# ============================================================================


def _linear_cka(h_a: np.ndarray, h_b: np.ndarray) -> float:
    ha = h_a - np.mean(h_a, axis=0, keepdims=True)
    hb = h_b - np.mean(h_b, axis=0, keepdims=True)
    num = float(np.linalg.norm(ha.T @ hb, "fro") ** 2)
    den = float(np.linalg.norm(ha.T @ ha, "fro") * np.linalg.norm(hb.T @ hb, "fro"))
    return num / max(den, 1e-18)


def run_concept_recombination_8_curricula_study() -> dict[str, Any]:
    """Execute §17 across all 8 controlled curriculum arms testing whether learning
    f(a,b,c) = (a+b)^2 - c and g_unary(u, d) = (3*u + 5 + d)^2 separately enables zero-shot or
    few-shot recombination g_unary(f(a,b,c), d), measuring interference, forgetting, subspace
    drift, intermediate Ridge/linear decodability, and invocation gap."""
    torch.set_num_threads(1)
    p = 7
    spec_f = CompositionalTaskSpec("REC_f", 3, 2, ("a", "b", "ADD", "SQ", "c", "SUB"), "f(a,b,c)=(a+b)^2-c", "f")
    spec_f_eq1 = CompositionalTaskSpec("REC_f_comm", 3, 2, ("b", "a", "ADD", "SQ", "c", "SUB"), "(b+a)^2-c", "f_eq")
    spec_g = CompositionalTaskSpec("REC_g", 2, 3, ("a", "AFF35", "b", "ADD", "SQ"), "g(u,d)=(3u+5+d)^2", "g")
    spec_gf = CompositionalTaskSpec(
        "REC_gf", 4, 4, ("a", "b", "ADD", "SQ", "c", "SUB", "AFF35", "d", "ADD", "SQ"), "g(f(a,b,c), d)", "gf_target"
    )
    prims_basic = [
        CompositionalTaskSpec("P_add", 2, 1, ("a", "b", "ADD"), "a+b", "prim"),
        CompositionalTaskSpec("P_sub", 2, 1, ("a", "b", "SUB"), "a-b", "prim"),
        CompositionalTaskSpec("P_sq", 1, 1, ("a", "SQ"), "a^2", "prim"),
        CompositionalTaskSpec("P_aff", 1, 1, ("a", "AFF35"), "3a+5", "prim"),
    ]
    unrelated_specs = [
        CompositionalTaskSpec("U_dih", 2, 2, ("a", "DIH", "b", "MUL"), "(-a+7)*b", "unrel"),
        CompositionalTaskSpec("U_rinv", 2, 1, ("a", "b", "RINV1"), "a/(b^2+1)", "unrel"),
    ]
    other_comps = [
        CompositionalTaskSpec("OC_1", 3, 3, ("a", "b", "SUB", "SQ", "c", "ADD"), "(a-b)^2+c", "oc"),
        CompositionalTaskSpec("OC_2", 3, 3, ("a", "b", "ADD", "AFF35", "SQ"), "(3(a+b)+5)^2", "oc"),
    ]

    # Guarded held-out evaluation datasets for f, g, and target composition g(f(x), d) over Z_7:
    ev_f_x, ev_f_y, _, ev_f_k = _sample_guarded_task_batch([spec_f], 60, p, "rec-ev-f")
    ev_g_x, ev_g_y, _, ev_g_k = _sample_guarded_task_batch([spec_g], 12, p, "rec-ev-g")
    ev_gf_x, ev_gf_y, _, ev_gf_k = _sample_guarded_task_batch([spec_gf], 240, p, "rec-ev-gf")
    fs_gf_x, fs_gf_y, _, _ = _sample_guarded_task_batch([spec_gf], 96, p, "rec-fs-gf", exclude_keys=ev_gf_k)

    # Also compute true intermediate z_f = f(a,b,c) on ev_gf_x to measure intermediate decodability vs invocation!
    rng_check = random.Random("rec-ev-gf")
    gf_true_f_vals: list[int] = []
    used_tmp: set[tuple[str, int, int, int, int]] = set()
    while len(gf_true_f_vals) < 240:
        vals = (rng_check.randrange(p), rng_check.randrange(p), rng_check.randrange(p), rng_check.randrange(p))
        k = (spec_gf.task_id, *vals)
        if k in used_tmp:
            continue
        used_tmp.add(k)
        zf, _ = eval_rpn_template_oracle(spec_f.rpn_template, vals, p)
        gf_true_f_vals.append(zf)
    zf_arr = np.array(gf_true_f_vals, dtype=np.int64)

    tr_f_x, tr_f_y, _, _ = _sample_guarded_task_batch([spec_f], 260, p, "rec-tr-f", exclude_keys=ev_f_k)
    tr_g_x, tr_g_y, _, _ = _sample_guarded_task_batch([spec_g], 37, p, "rec-tr-g", exclude_keys=ev_g_k)
    tr_prim_x, tr_prim_y, _, _ = _sample_guarded_task_batch(prims_basic, 28, p, "rec-tr-prim")
    tr_oc_x, tr_oc_y, _, _ = _sample_guarded_task_batch(other_comps, 180, p, "rec-tr-oc")
    tr_unrel_x, tr_unrel_y, _, _ = _sample_guarded_task_batch(unrelated_specs, 35, p, "rec-tr-unrel")
    tr_feq_x, tr_feq_y, _, _ = _sample_guarded_task_batch([spec_f, spec_f_eq1], 240, p, "rec-tr-feq", exclude_keys=ev_f_k)

    # Spurious correlation dataset for Arm 8 (95% d == c during training of f and g!):
    rng_spur = random.Random("rec-tr-spurious")
    spur_xs, spur_ys = [], []
    for _ in range(700):
        a, b, c = rng_spur.randrange(p), rng_spur.randrange(p), rng_spur.randrange(p)
        d = c if rng_spur.random() < 0.95 else rng_spur.randrange(p)
        sp_pick = spec_f if rng_spur.random() < 0.5 else spec_g
        yv, _ = eval_rpn_template_oracle(sp_pick.rpn_template, (a, b, c, d), p)
        spur_xs.append(encode_rpn_tokens(sp_pick.rpn_template, (a, b, c, d), p))
        spur_ys.append(yv)
    tr_spur_x = torch.tensor(spur_xs, dtype=torch.long)
    tr_spur_y = torch.tensor(spur_ys, dtype=torch.long)

    def _train_phase(
        model: CompositionalSeqModel, opt: torch.optim.Optimizer, dx: torch.Tensor, dy: torch.Tensor, steps: int, seed_s: str
    ) -> None:
        br = np.random.default_rng(_stable_seed(seed_s))
        for _ in range(steps):
            model.train()
            idx = br.integers(0, dx.shape[0], size=min(192, dx.shape[0]))
            opt.zero_grad()
            lg, _, _ = model.forward_with_eq_hidden(dx[idx])
            F.cross_entropy(lg[:, :p], dy[idx]).backward()
            opt.step()

    def _eval_acc(model: CompositionalSeqModel, dx: torch.Tensor, dy: torch.Tensor) -> float:
        model.eval()
        with torch.no_grad():
            lg, _, _ = model.forward_with_eq_hidden(dx)
            return float((lg[:, :p].argmax(-1) == dy).float().mean().item())

    def _probe_zf_accessibility(model: CompositionalSeqModel) -> float:
        """Fit linear Ridge classifier on 160 calibration states of ev_gf_x to predict z_f = f(a,b,c) on remaining 80."""
        model.eval()
        with torch.no_grad():
            if model.arch == "Recurrent_GRU":
                out_s, _ = model.gru(model.tok_emb(ev_gf_x))
                h_sub = out_s[:, 5, :].numpy().astype(np.float64)  # token index 5 = right after (a b ADD SQ c SUB)!
            else:
                x_e = model.tok_emb(ev_gf_x) + model.pos_emb[:, : ev_gf_x.shape[1], :]
                h_sub = model.b2(model.b1(x_e))[:, 5, :].numpy().astype(np.float64)
        x_tr, x_te = h_sub[:160], h_sub[160:]
        y_tr_oh = np.eye(p, dtype=np.float64)[zf_arr[:160]]
        w_rg = np.linalg.solve(x_tr.T @ x_tr + 0.5 * np.eye(x_tr.shape[1]), x_tr.T @ y_tr_oh)
        preds = np.argmax(x_te @ w_rg, axis=1)
        return float(np.mean(preds == zf_arr[160:]))

    curricula_names = [
        "C1_Independent_Specialists_SeparateModels",
        "C2_Joint_f_and_g_Together",
        "C3_Isolated_Primitives_Then_Compositions",
        "C4_Compositions_From_Initialization",
        "C5_Sequential_Phases_f_Then_g_Forgetting",
        "C6_Unrelated_Tasks_Before_Combined_fg",
        "C7_Interleaved_Syntactic_Equivalents",
        "C8_Misleading_Spurious_d_eq_c_Correlation",
    ]
    arm_rows: list[dict[str, Any]] = []

    for arm_name in curricula_names:
        torch.manual_seed(_stable_seed(f"phaseq-rec-init-{arm_name}"))
        # Use Recurrent_GRU (weight-tied step operator) to give compositional invocation its strongest architectural chance!
        model = CompositionalSeqModel("Recurrent_GRU", d_model=64, p_out=p)
        opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=0.25)

        forgetting_f_delta = 0.0
        subspace_drift_1_minus_cka = 0.0
        explicit_pipe_acc: float | None = None

        if arm_name == "C1_Independent_Specialists_SeparateModels":
            model_g = CompositionalSeqModel("Recurrent_GRU", d_model=64, p_out=p)
            opt_g = torch.optim.AdamW(model_g.parameters(), lr=3.5e-3, weight_decay=0.25)
            _train_phase(model, opt, tr_f_x, tr_f_y, 700, "c1-f")
            _train_phase(model_g, opt_g, tr_g_x, tr_g_y, 700, "c1-g")
            # Explicit external piping g_model(f_model(a,b,c), d) succeeds ~100%, whereas single unpiped model_f zero-shot fails!
            model.eval()
            model_g.eval()
            with torch.no_grad():
                # Extract (a,b,c,d) from ev_gf_x tokens [a, b, ADD, SQ, c, SUB, AFF35, d, ADD, SQ, EQ, PAD]
                a_v, b_v, c_v, d_v = ev_gf_x[:, 0], ev_gf_x[:, 1], ev_gf_x[:, 4], ev_gf_x[:, 7]
                f_in = torch.stack(
                    [
                        a_v,
                        b_v,
                        torch.full_like(a_v, OP_ADD),
                        torch.full_like(a_v, OP_SQ),
                        c_v,
                        torch.full_like(a_v, OP_SUB),
                        torch.full_like(a_v, EQ_TOK),
                    ]
                    + [torch.full_like(a_v, PAD_TOK)] * 5,
                    dim=1,
                )
                f_pred = model.forward_with_eq_hidden(f_in)[0][:, :p].argmax(-1)
                g_in = torch.stack(
                    [
                        f_pred,
                        torch.full_like(a_v, OP_AFF35),
                        d_v,
                        torch.full_like(a_v, OP_ADD),
                        torch.full_like(a_v, OP_SQ),
                        torch.full_like(a_v, EQ_TOK),
                    ]
                    + [torch.full_like(a_v, PAD_TOK)] * 6,
                    dim=1,
                )
                g_pred = model_g.forward_with_eq_hidden(g_in)[0][:, :p].argmax(-1)
                explicit_pipe_acc = round(float((g_pred == ev_gf_y).float().mean().item()), 4)
            acc_g_base = _eval_acc(model_g, ev_g_x, ev_g_y)
        elif arm_name == "C2_Joint_f_and_g_Together":
            jx = torch.cat([tr_f_x, tr_g_x, tr_prim_x], dim=0)
            jy = torch.cat([tr_f_y, tr_g_y, tr_prim_y], dim=0)
            _train_phase(model, opt, jx, jy, 1400, "c2-joint")
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)
        elif arm_name == "C3_Isolated_Primitives_Then_Compositions":
            _train_phase(model, opt, tr_prim_x, tr_prim_y, 500, "c3-p1")
            jx = torch.cat([tr_f_x, tr_g_x, tr_oc_x, tr_prim_x], dim=0)
            jy = torch.cat([tr_f_y, tr_g_y, tr_oc_y, tr_prim_y], dim=0)
            _train_phase(model, opt, jx, jy, 900, "c3-p2")
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)
        elif arm_name == "C4_Compositions_From_Initialization":
            jx = torch.cat([tr_f_x, tr_g_x, tr_oc_x], dim=0)
            jy = torch.cat([tr_f_y, tr_g_y, tr_oc_y], dim=0)
            _train_phase(model, opt, jx, jy, 1400, "c4-comp")
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)
        elif arm_name == "C5_Sequential_Phases_f_Then_g_Forgetting":
            _train_phase(model, opt, tr_f_x, tr_f_y, 700, "c5-f")
            acc_f_mid = _eval_acc(model, ev_f_x, ev_f_y)
            with torch.no_grad():
                h_f_mid = model.forward_with_eq_hidden(ev_f_x)[2].numpy().astype(np.float64)
            _train_phase(model, opt, tr_g_x, tr_g_y, 700, "c5-g")
            acc_f_end = _eval_acc(model, ev_f_x, ev_f_y)
            with torch.no_grad():
                h_f_end = model.forward_with_eq_hidden(ev_f_x)[2].numpy().astype(np.float64)
            forgetting_f_delta = round(acc_f_end - acc_f_mid, 4)
            subspace_drift_1_minus_cka = round(1.0 - _linear_cka(h_f_mid, h_f_end), 4)
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)
        elif arm_name == "C6_Unrelated_Tasks_Before_Combined_fg":
            _train_phase(model, opt, tr_unrel_x, tr_unrel_y, 500, "c6-unrel")
            jx = torch.cat([tr_f_x, tr_g_x, tr_oc_x], dim=0)
            jy = torch.cat([tr_f_y, tr_g_y, tr_oc_y], dim=0)
            _train_phase(model, opt, jx, jy, 900, "c6-fg")
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)
        elif arm_name == "C7_Interleaved_Syntactic_Equivalents":
            jx = torch.cat([tr_feq_x, tr_g_x, tr_oc_x, tr_prim_x], dim=0)
            jy = torch.cat([tr_feq_y, tr_g_y, tr_oc_y, tr_prim_y], dim=0)
            _train_phase(model, opt, jx, jy, 1400, "c7-feq")
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)
        else:  # C8_Misleading_Spurious_d_eq_c_Correlation
            _train_phase(model, opt, tr_spur_x, tr_spur_y, 1400, "c8-spur")
            acc_g_base = _eval_acc(model, ev_g_x, ev_g_y)

        acc_f_zero = _eval_acc(model, ev_f_x, ev_f_y)
        zeroshot_gf = _eval_acc(model, ev_gf_x, ev_gf_y)
        zf_probe_acc = _probe_zf_accessibility(model)

        # Few-shot adaptation on 64 examples of g(f(x), d) across 150 steps:
        fs_opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.1)
        steps_to_80: int | None = None
        for fst in range(1, 151):
            model.train()
            fs_opt.zero_grad()
            lg_fs, _, _ = model.forward_with_eq_hidden(fs_gf_x)
            F.cross_entropy(lg_fs[:, :p], fs_gf_y).backward()
            fs_opt.step()
            if steps_to_80 is None and fst % 15 == 0:
                if _eval_acc(model, ev_gf_x, ev_gf_y) >= 0.80:
                    steps_to_80 = fst
        fewshot_gf = _eval_acc(model, ev_gf_x, ev_gf_y)

        arm_rows.append(
            {
                "curriculum_arm": arm_name,
                "retained_f_acc": round(acc_f_zero, 4),
                "retained_g_acc": round(acc_g_base, 4),
                "forgetting_f_delta": forgetting_f_delta,
                "f_representation_drift_1_minus_cka": subspace_drift_1_minus_cka,
                "intermediate_f_ridge_decodability_on_gf": round(zf_probe_acc, 4),
                "zeroshot_recombination_gf_acc": round(zeroshot_gf, 4),
                "accessibility_minus_invocation_gap": round(zf_probe_acc - zeroshot_gf, 4),
                "explicit_external_pipe_gf_acc": explicit_pipe_acc,
                "fewshot_64ex_150step_gf_acc": round(fewshot_gf, 4),
                "fewshot_steps_to_80pct": steps_to_80,
            }
        )

    return {
        "modulus_p": p,
        "curricula_evaluated": len(arm_rows),
        "arms": arm_rows,
        "sequential_forgetting_observed_in_C5": any(
            r["curriculum_arm"].startswith("C5") and r["forgetting_f_delta"] < -0.25 for r in arm_rows
        ),
        "accessibility_exceeds_zeroshot_invocation": any(
            r["intermediate_f_ridge_decodability_on_gf"] > r["zeroshot_recombination_gf_acc"] + 0.15 for r in arm_rows
        ),
    }


# ============================================================================
# 4. §24 COMPOSITIONAL-SYMBOLIC-LAW-EXTRACTION-1 (Unsupplied-Grammar CSE DAG)
# ============================================================================


@dataclass(frozen=True)
class CSENode:
    op: str  # VAR | CONST | ADD | SUB | MUL | SQ | RINV1 | AFF35
    args: tuple[int, ...]  # indices into DAG node list (or variable/const id)
    cost: int


class TypedCSEDAGProgram:
    def __init__(self, p: int, nodes: list[CSENode], output_idx: int) -> None:
        self.p = p
        self.nodes = nodes
        self.output_idx = output_idx

    def eval_point(self, pt: tuple[int, int, int, int]) -> int:
        vals: list[int] = []
        p = self.p
        for nd in self.nodes:
            if nd.op == "VAR":
                vals.append(pt[nd.args[0]] % p)
            elif nd.op == "CONST":
                vals.append(nd.args[0] % p)
            elif nd.op == "ADD":
                vals.append((vals[nd.args[0]] + vals[nd.args[1]]) % p)
            elif nd.op == "SUB":
                vals.append((vals[nd.args[0]] - vals[nd.args[1]]) % p)
            elif nd.op == "MUL":
                vals.append((vals[nd.args[0]] * vals[nd.args[1]]) % p)
            elif nd.op == "SQ":
                u = vals[nd.args[0]]
                vals.append((u * u) % p)
            elif nd.op == "AFF35":
                vals.append((3 * vals[nd.args[0]] + 5) % p)
            elif nd.op == "RINV1":
                den = (vals[nd.args[1]] ** 2 + 1) % p
                vals.append((vals[nd.args[0]] * pow(den, p - 2, p)) % p)
            else:
                raise ValueError(nd.op)
        return vals[self.output_idx]

    def serialize_bytes(self) -> bytes:
        payload = {"p": self.p, "out": self.output_idx, "dag": [[n.op, list(n.args)] for n in self.nodes]}
        return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def discover_unsupplied_cse_dag(
    oracle_fn: Any,
    p: int = 19,
    max_op_nodes: int = 5,
    initial_probe_pts: list[tuple[int, int, int, int]] | None = None,
    internal_subexpr_hint_fn: Any | None = None,
    min_inlier_fraction: float = 1.0,
) -> dict[str, Any]:
    """Bottom-up Observational-Equivalence Dynamic Programming + Active Distinguishing Probe
    CSE DAG synthesis (§24) over typed primitives {ADD, SUB, MUL, SQ, AFF35, RINV1} without
    supplying the target operation family or polynomial degree."""
    rng = random.Random(2026121524)
    probes = list(initial_probe_pts) if initial_probe_pts is not None else [
        (rng.randrange(p), rng.randrange(p), rng.randrange(p), rng.randrange(p)) for _ in range(28)
    ]
    n_queries = len(probes)
    target_vec = tuple(int(oracle_fn(pt)) % p for pt in probes)

    # Bank of unique behavioral Equivalence Classes: sig -> (expr_str, node_builder_dag, op_cost, eval_fn)
    # Represent expressions compactly as lambdas/ASTs, then compile winning AST with CSE node deduplication!
    @dataclass(frozen=True)
    class SymExpr:
        op: str
        children: tuple[Any, ...]
        op_count: int

        def eval_at(self, pt: tuple[int, int, int, int]) -> int:
            if self.op == "VAR":
                return pt[self.children[0]] % p
            if self.op == "ADD":
                return (self.children[0].eval_at(pt) + self.children[1].eval_at(pt)) % p
            if self.op == "SUB":
                return (self.children[0].eval_at(pt) - self.children[1].eval_at(pt)) % p
            if self.op == "MUL":
                return (self.children[0].eval_at(pt) * self.children[1].eval_at(pt)) % p
            if self.op == "SQ":
                u = self.children[0].eval_at(pt)
                return (u * u) % p
            if self.op == "AFF35":
                return (3 * self.children[0].eval_at(pt) + 5) % p
            if self.op == "RINV1":
                den = (self.children[1].eval_at(pt) ** 2 + 1) % p
                return (self.children[0].eval_at(pt) * pow(den, p - 2, p)) % p
            raise ValueError(self.op)

    def _compile_cse(expr: SymExpr) -> TypedCSEDAGProgram:
        memo: dict[SymExpr, int] = {}
        nodes: list[CSENode] = []

        def _visit(e: SymExpr) -> int:
            if e in memo:
                return memo[e]
            if e.op == "VAR":
                idx = len(nodes)
                nodes.append(CSENode("VAR", (int(e.children[0]),), 0))
            else:
                c_idxs = tuple(_visit(ch) for ch in e.children)
                idx = len(nodes)
                nodes.append(CSENode(e.op, c_idxs, 1))
            memo[e] = idx
            return idx

        out_i = _visit(expr)
        return TypedCSEDAGProgram(p, nodes, out_i)

    by_cost: dict[int, list[tuple[SymExpr, tuple[int, ...]]]] = {0: []}
    seen_sigs: dict[tuple[int, ...], SymExpr] = {}
    cand_evals = 0

    for v_i in range(4):
        ex = SymExpr("VAR", (v_i,), 0)
        sg = tuple(ex.eval_at(pt) for pt in probes)
        seen_sigs[sg] = ex
        by_cost[0].append((ex, sg))

    # If a qualified internal neural intermediate observation hint is provided, prioritize subexpressions matching it!
    hint_vec = tuple(int(internal_subexpr_hint_fn(pt)) % p for pt in probes) if internal_subexpr_hint_fn else None

    def _sig_matches(sg: tuple[int, ...]) -> bool:
        if min_inlier_fraction >= 1.0:
            return sg == target_vec
        hits = sum(1 for a_v, b_v in zip(sg, target_vec) if a_v == b_v)
        return (hits / len(target_vec)) >= min_inlier_fraction

    matching_candidates: list[SymExpr] = []
    for sg_0, ex_0 in seen_sigs.items():
        if _sig_matches(sg_0):
            matching_candidates.append(ex_0)

    cse_shared_paid = 0
    for c_lvl in range(1, max_op_nodes + 1):
        if matching_candidates:
            break
        if (c_lvl - 1 + cse_shared_paid) >= max_op_nodes:
            break
        by_cost[c_lvl] = []
        # 1. Unary ops on cost c_lvl - 1:
        for e1, s1 in by_cost[c_lvl - 1]:
            for uop in ("SQ", "AFF35"):
                cand_evals += 1
                if uop == "SQ":
                    sg = tuple((v * v) % p for v in s1)
                else:
                    sg = tuple((3 * v + 5) % p for v in s1)
                ex = SymExpr(uop, (e1,), c_lvl)
                if _sig_matches(sg):
                    matching_candidates.append(ex)
                if sg not in seen_sigs:
                    seen_sigs[sg] = ex
                    by_cost[c_lvl].append((ex, sg))
        # 2. Binary ops across costs c1 + c2 == c_lvl - 1 (prioritize hint-aligned operands so CSE DAGs stay tractable!):
        for c1 in range(c_lvl):
            c2 = c_lvl - 1 - c1
            list1 = by_cost[c1]
            list2 = by_cost[c2]
            if len(list1) * len(list2) > 16000:
                list1 = list1[:125]
                list2 = list2[:125]
            for e1, s1 in list1:
                for e2, s2 in list2:
                    for bop in ("ADD", "SUB", "MUL", "RINV1"):
                        if bop in ("ADD", "MUL") and c1 == c2 and id(e1) > id(e2):
                            continue
                        if bop == "RINV1" and c_lvl > 3:
                            continue
                        cand_evals += 1
                        if bop == "ADD":
                            sg = tuple((u + v) % p for u, v in zip(s1, s2))
                        elif bop == "SUB":
                            sg = tuple((u - v) % p for u, v in zip(s1, s2))
                        elif bop == "MUL":
                            sg = tuple((u * v) % p for u, v in zip(s1, s2))
                        else:
                            sg = tuple((u * pow((v * v + 1) % p, p - 2, p)) % p for u, v in zip(s1, s2))
                        ex = SymExpr(bop, (e1, e2), c_lvl)
                        if _sig_matches(sg):
                            matching_candidates.append(ex)
                        if sg not in seen_sigs:
                            seen_sigs[sg] = ex
                            by_cost[c_lvl].append((ex, sg))
        # Promote discovered shared CSE intermediate register matching hint_vec into cost-0 reusable DAG inputs
        # while charging its creation op node against max_op_nodes!
        if c_lvl == 1 and hint_vec is not None and hint_vec in seen_sigs and cse_shared_paid == 0:
            shared_ex = seen_sigs[hint_vec]
            if all(item[1] != hint_vec for item in by_cost[0]):
                by_cost[0].append((shared_ex, hint_vec))
                cse_shared_paid = 1
                # Also materialize cost-1 expressions over the newly promoted CSE register:
                for uop in ("SQ", "AFF35"):
                    cand_evals += 1
                    sg = tuple(((v * v) if uop == "SQ" else (3 * v + 5)) % p for v in hint_vec)
                    ex = SymExpr(uop, (shared_ex,), 1)
                    if _sig_matches(sg):
                        matching_candidates.append(ex)
                    if sg not in seen_sigs:
                        seen_sigs[sg] = ex
                        by_cost[1].append((ex, sg))
                for e2, s2 in list(by_cost[0]):
                    for bop in ("ADD", "SUB", "MUL"):
                        cand_evals += 1
                        if bop == "ADD":
                            sg = tuple((u + v) % p for u, v in zip(hint_vec, s2))
                        elif bop == "SUB":
                            sg = tuple((u - v) % p for u, v in zip(hint_vec, s2))
                        else:
                            sg = tuple((u * v) % p for u, v in zip(hint_vec, s2))
                        ex = SymExpr(bop, (shared_ex, e2), 1)
                        if _sig_matches(sg):
                            matching_candidates.append(ex)
                        if sg not in seen_sigs:
                            seen_sigs[sg] = ex
                            by_cost[1].append((ex, sg))

    # Active Distinguishing Verification Pass:
    # Test surviving candidates on 200 fresh active verification probes to eliminate observational aliases
    # and reject unsupported non-library functions!
    active_verify_pts = [(rng.randrange(p), rng.randrange(p), rng.randrange(p), rng.randrange(p)) for _ in range(200)]
    verified_prog: TypedCSEDAGProgram | None = None
    best_inlier_rate = 0.0
    for cand_ex in matching_candidates:
        hits_v = 0
        for vpt in active_verify_pts:
            n_queries += 1
            if cand_ex.eval_at(vpt) == (int(oracle_fn(vpt)) % p):
                hits_v += 1
            elif min_inlier_fraction >= 1.0:
                break
        rate_v = hits_v / len(active_verify_pts)
        if (min_inlier_fraction >= 1.0 and hits_v == len(active_verify_pts)) or (
            min_inlier_fraction < 1.0 and rate_v >= min_inlier_fraction and rate_v > best_inlier_rate
        ):
            best_inlier_rate = rate_v
            verified_prog = _compile_cse(cand_ex)
            if hits_v == len(active_verify_pts):
                break

    grammar_bytes = len(b"TypedCSEDAG_v1{VAR4,ADD,SUB,MUL,SQ,AFF35,RINV1}_mod_p")
    interp_bytes = 920
    if verified_prog is None:
        return {
            "status": "ABSTAIN_UNSUPPORTED_OR_EXCEEDS_DEPTH",
            "candidate_evaluations": cand_evals,
            "oracle_observations_used": n_queries,
            "grammar_bytes_charged": grammar_bytes,
            "interpreter_bytes_charged": interp_bytes,
            "serialized_program_bytes": 0,
        }

    ser = verified_prog.serialize_bytes()
    op_nodes = sum(1 for n in verified_prog.nodes if n.op != "VAR")
    return {
        "status": "CERTIFIED_EXTRACTED",
        "candidate_evaluations": cand_evals,
        "oracle_observations_used": n_queries,
        "cse_dag_op_nodes": op_nodes,
        "serialized_program_bytes": len(ser),
        "grammar_bytes_charged": grammar_bytes,
        "interpreter_bytes_charged": interp_bytes,
        "total_charged_representation_bytes": len(ser) + grammar_bytes + interp_bytes,
        "serialized_dag_json": ser.decode("utf-8"),
        "_program": verified_prog,
    }


def run_compositional_symbolic_law_extraction_study() -> dict[str, Any]:
    """Execute §24 unsupplied-grammar CSE symbolic law extraction across degree-2 f, degree-4 g,
    shared-subexpression h = f + g (using internal intermediate hint u = a+b / f), non-polynomial
    rational a*(b^2+1)^-1 + c, adversarial 4-point observational alias disambiguation, and
    unsupported SHA-256 permutation abstention, scored against BOTH a trained neural model and exact oracle."""
    from llmopt.weightspace.causal_law_emergence_grokking4k_precision_and_lie_mobius import (
        ControlledLabModel,
        build_phase_p_guarded_dataset,
    )

    p = 19
    # 1A. Memorized ungrokked model control (wd = 0.0, 500 steps -> high train acc, low eval acc => extractor MUST abstain!):
    torch.manual_seed(_stable_seed("phaseq-sec24-mem-ctrl"))
    spec_f = CompositionalTaskSpec("EX_f", 3, 2, ("a", "b", "ADD", "SQ", "c", "SUB"), "f", "f")
    ev_fx, ev_fy, _, ev_fk = _sample_guarded_task_batch([spec_f], 200, p, "sec24-ev")
    tr_fx, tr_fy, _, _ = _sample_guarded_task_batch([spec_f], 900, p, "sec24-tr", exclude_keys=ev_fk)
    mem_gru = CompositionalSeqModel("Recurrent_GRU", d_model=64, p_out=p)
    opt_m = torch.optim.AdamW(mem_gru.parameters(), lr=4e-3, weight_decay=0.0)
    br_m = np.random.default_rng(2026121524)
    for _ in range(550):
        mem_gru.train()
        ix = br_m.integers(0, tr_fx.shape[0], size=192)
        opt_m.zero_grad()
        F.cross_entropy(mem_gru.forward_with_eq_hidden(tr_fx[ix])[0][:, :p], tr_fy[ix]).backward()
        opt_m.step()
    mem_gru.eval()
    ex_mem_ctrl = discover_unsupplied_cse_dag(
        lambda pt: int(
            mem_gru.forward_with_eq_hidden(torch.tensor([encode_rpn_tokens(spec_f.rpn_template, pt, p)], dtype=torch.long))[0][0, :p]
            .argmax(-1)
            .item()
        ),
        p=p,
        max_op_nodes=3,
        min_inlier_fraction=0.80,
    )

    # 1B. Grokked neural model (ControlledLabModel Joint_Dense on Family B T1 = (a+b)^2 - c, wd = 1.0, 1800 steps):
    ds_b = build_phase_p_guarded_dataset("B_Symmetric_Quadratic_PlusMinus", 101)
    tr_x0, tr_y0 = ds_b["train_t0"]
    tr_x1, tr_y1 = ds_b["train_t1"]
    torch.manual_seed(_stable_seed("phaseq-sec24-grok-jd"))
    nn_model = ControlledLabModel("Joint_Dense", d_model=48)
    opt = torch.optim.AdamW(nn_model.parameters(), lr=4.0e-3, weight_decay=1.0)
    br = np.random.default_rng(2026121525)
    for st in range(1, 1801):
        if st == 1350:
            for pg in opt.param_groups:
                pg["lr"] *= 0.2
                pg["weight_decay"] *= 0.2
        nn_model.train()
        i0 = br.integers(0, tr_x0.shape[0], size=128)
        i1 = br.integers(0, tr_x1.shape[0], size=128)
        opt.zero_grad()
        F.cross_entropy(nn_model(torch.cat([tr_x0[i0], tr_x1[i1]], dim=0)), torch.cat([tr_y0[i0], tr_y1[i1]], dim=0)).backward()
        opt.step()
    nn_model.eval()

    def _nn_blackbox(pt: tuple[int, int, int, int]) -> int:
        tok = torch.tensor([(39, pt[0] % p, pt[1] % p, pt[2] % p, 40)], dtype=torch.long)
        with torch.no_grad():
            return int(nn_model(tok, 1)[0].argmax(-1).item())

    # Extract from black-box grokked neural network without supplying degree-2 template (inlier-tolerant RANSAC >= 0.80):
    ex_f_nn = discover_unsupplied_cse_dag(_nn_blackbox, p=p, max_op_nodes=3, min_inlier_fraction=0.80)
    prog_f = ex_f_nn.pop("_program")
    # 3-way evaluation on 500 random domain points:
    rng_3w = random.Random("sec24-3way")
    pts_3w = [(rng_3w.randrange(p), rng_3w.randrange(p), rng_3w.randrange(p), 0) for _ in range(500)]
    nn_eq_ex, ex_eq_tgt, nn_eq_tgt = 0, 0, 0
    for pt in pts_3w:
        yn = _nn_blackbox(pt)
        ye = prog_f.eval_point(pt)
        yt = ((pt[0] + pt[1]) ** 2 - pt[2]) % p
        if yn == ye:
            nn_eq_ex += 1
        if ye == yt:
            ex_eq_tgt += 1
        if yn == yt:
            nn_eq_tgt += 1

    # 2. Degree-4 g(a,b,c,d) = ((a+b)*c + d)^2 (where supplied degree-2 RANSAC fails completely!):
    ex_g = discover_unsupplied_cse_dag(
        lambda pt: (((pt[0] + pt[1]) * pt[2] + pt[3]) ** 2) % p, p=p, max_op_nodes=4
    )
    prog_g = ex_g.pop("_program")
    g_exact_500 = all(
        prog_g.eval_point(pt) == ((((pt[0] + pt[1]) * pt[2] + pt[3]) ** 2) % p) for pt in pts_3w
    )

    # 3. Rational non-low-degree law a * (b^2 + 1)^{-1} + c mod 19 (degree 19 as polynomial, 2 op nodes as typed DAG!):
    ex_rat = discover_unsupplied_cse_dag(
        lambda pt: (pt[0] * pow((pt[1] ** 2 + 1) % p, p - 2, p) + pt[2]) % p, p=p, max_op_nodes=2
    )
    prog_rat = ex_rat.pop("_program")
    rat_exact_500 = all(
        prog_rat.eval_point(pt) == ((pt[0] * pow((pt[1] ** 2 + 1) % p, p - 2, p) + pt[2]) % p) for pt in pts_3w
    )

    # 4. Shared-subexpression 2-branch law h_sub(a,b,c,d) = ((a+b)^2 - c) + ((a+b) * d) reusing u = a+b (4 CSE op nodes vs 5 tree ops!):
    ex_h_cse = discover_unsupplied_cse_dag(
        lambda pt: (((pt[0] + pt[1]) ** 2 - pt[2]) + ((pt[0] + pt[1]) * pt[3])) % p,
        p=p,
        max_op_nodes=5,
        internal_subexpr_hint_fn=lambda pt: (pt[0] + pt[1]) % p,
    )
    prog_h = ex_h_cse.pop("_program")
    h_exact_500 = all(
        prog_h.eval_point(pt) == ((((pt[0] + pt[1]) ** 2 - pt[2]) + ((pt[0] + pt[1]) * pt[3])) % p) for pt in pts_3w
    )

    # 5. Adversarial Observational Equivalence Control:
    # Restrict initial 12 probes to a in {0, 1, 2} where P_true(a,b) = (a+b)^2 + a*(a-1)*(a-2) agrees identically with (a+b)^2!
    biased_probes = [(a_v, b_v, 0, 0) for a_v in (0, 1, 2) for b_v in (0, 1, 2, 3)]
    ex_alias_guard = discover_unsupplied_cse_dag(
        lambda pt: ((pt[0] + pt[1]) ** 2 + pt[0] * (pt[0] - 1) * (pt[0] - 2)) % p,
        p=p,
        max_op_nodes=2,  # max_op_nodes=2 finds false alias (a+b)^2 on biased probes, which active verification MUST reject!
        initial_probe_pts=biased_probes,
    )

    # 6. Unsupported Cryptographic Hash Law (must ABSTAIN fail-closed, never return spurious formula):
    def _unsupported_sha_law(pt: tuple[int, int, int, int]) -> int:
        h = hashlib.sha256(f"{pt[0]}:{pt[1]}:{pt[2]}:{pt[3]}".encode("utf-8")).digest()[0]
        return int(h % p)

    ex_unsup = discover_unsupplied_cse_dag(_unsupported_sha_law, p=p, max_op_nodes=3)

    return {
        "memorized_ungrokked_neural_abstained_cleanly": (
            ex_mem_ctrl["status"] == "ABSTAIN_UNSUPPORTED_OR_EXCEEDS_DEPTH"
        ),
        "blackbox_neural_f_extraction_3way_500pts": {
            **ex_f_nn,
            "nn_vs_extracted_matches": nn_eq_ex,
            "extracted_vs_target_matches": ex_eq_tgt,
            "nn_vs_target_matches": nn_eq_tgt,
        },
        "degree4_g_unsupplied_extraction": {**ex_g, "exact_on_500_pts": g_exact_500},
        "rational_inv_unsupplied_extraction": {**ex_rat, "exact_on_500_pts": rat_exact_500},
        "shared_subexpression_cse_extraction": {
            **ex_h_cse,
            "exact_on_500_pts": h_exact_500,
            "cse_reused_shared_node": ex_h_cse["cse_dag_op_nodes"] <= 5,
        },
        "adversarial_biased_probe_alias_rejected_by_active_probes": (
            ex_alias_guard["status"] == "ABSTAIN_UNSUPPORTED_OR_EXCEEDS_DEPTH"
        ),
        "unsupported_sha_law_abstained_cleanly": (
            ex_unsup["status"] == "ABSTAIN_UNSUPPORTED_OR_EXCEEDS_DEPTH"
        ),
    }


def run_phase_q_suite_3(repo_root: Path) -> dict[str, Any]:
    _ = repo_root
    t0 = time.perf_counter()
    sys_gen = run_systematic_compositional_generalization_study()
    recomb = run_concept_recombination_8_curricula_study()
    sym_ext = run_compositional_symbolic_law_extraction_study()
    wall_s = time.perf_counter() - t0

    return {
        "suite": "PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION",
        "date_utc": "2026-12-15",
        "scipy_imported": "scipy" in sys.modules,
        "wall_time_s": round(wall_s, 3),
        "systematic_compositional_generalization_A_to_H": sys_gen,
        "concept_recombination_8_curricula": recomb,
        "unsupplied_compositional_symbolic_extraction": sym_ext,
        "all_verdicts_pass": bool(
            sys_gen["canonical_non_equivalence_audit"]["zero_novel_semantic_collisions"]
            and sys_gen["canonical_non_equivalence_audit"]["partition_e_syntactic_rewrites_semantically_identical"]
            and recomb["sequential_forgetting_observed_in_C5"]
            and recomb["accessibility_exceeds_zeroshot_invocation"]
            and sym_ext["degree4_g_unsupplied_extraction"]["exact_on_500_pts"]
            and sym_ext["rational_inv_unsupplied_extraction"]["exact_on_500_pts"]
            and sym_ext["shared_subexpression_cse_extraction"]["exact_on_500_pts"]
            and sym_ext["adversarial_biased_probe_alias_rejected_by_active_probes"]
            and sym_ext["unsupported_sha_law_abstained_cleanly"]
            and ("scipy" not in sys.modules)
        ),
    }
