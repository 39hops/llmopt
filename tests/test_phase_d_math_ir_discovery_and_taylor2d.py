"""Unit tests for Phase D `MathIR`, 6 arithmetic execution contracts, `WCRD`/`WMDL`
4-contract MDL accounting, blind budgeted discovery, and two-stage 2D exact-DAG +
2nd-order Quadratic Taylor Model certification (`§3, §4, §10, §12`).
"""

from __future__ import annotations

from fractions import Fraction
import numpy as np

from llmopt.weightspace.math_ir import (
    HAS_AXIOM_MATH_IR,
    MathIRDAGBuilder,
    MathIRProgram,
    UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
    discover_math_ir_blind,
    eval_contract_1_int64_checked,
    eval_contract_2_exact_rational,
    eval_contract_3_symbolic_equivalence,
    eval_contract_4_mpmath_arb,
    eval_contract_5_fixed_float,
    eval_contract_6_mpmath_iv_certified,
    parse_raw_to_math_ir,
)
from llmopt.weightspace.multilayer_cert import (
    MultilayerTanhMLP,
    certify_2d_sup_diff_taylor_dag,
    reduce_multilayer_tanh_mlp,
)
from llmopt.weightspace.reduction import (
    compute_four_contract_mdl_accounting,
    decode_self_contained_repr,
    decode_twopart_mdl_dataset_container,
    encode_self_contained_repr,
    encode_twopart_mdl_dataset_container,
)


def test_math_ir_dag_cse_bytecode_crc_and_six_contracts() -> None:
    # Repeated squaring x^64: tree has 63 multiplies, DAG CSE has 6!
    expr_64 = "x"
    for _ in range(6):
        expr_64 = f"({expr_64} * {expr_64})"
    prog64 = parse_raw_to_math_ir([expr_64], ["x"])
    assert prog64.tree_op_count == 63
    assert prog64.dag_op_count == 6

    # Bytecode round-trip + CRC-32 corruption fail-closed check:
    blob = prog64.serialize_bytecode()
    dec = MathIRProgram.deserialize_bytecode(blob)
    assert dec == prog64

    bad = bytearray(blob)
    bad[7] ^= 0x01
    try:
        MathIRProgram.deserialize_bytecode(bytes(bad))
        raise AssertionError("Expected ValueError on corrupted PYIR CRC-32")
    except ValueError:
        pass

    # Contract 1: exact checked int64 (2^16 = 65536 on x^16, fail-closed overflow on 2^64):
    expr_16 = "x"
    for _ in range(4):
        expr_16 = f"({expr_16} * {expr_16})"
    prog16 = parse_raw_to_math_ir([expr_16], ["x"])
    c1_ok = eval_contract_1_int64_checked(prog16, [2])
    assert c1_ok["status"] == "OK" and c1_ok["values"] == [65536]
    c1_ovf = eval_contract_1_int64_checked(prog64, [2])
    assert c1_ovf["status"] == "INT64_OVERFLOW" and c1_ovf["values"] is None

    # Contract 2: exact Fraction over Q + pole fail-closed:
    prog_rat = parse_raw_to_math_ir(["(x^2 - 1) / (x - 1)"], ["x"])
    c2_ok = eval_contract_2_exact_rational(prog_rat, [Fraction(5, 3)])
    assert c2_ok["status"] == "OK" and c2_ok["values"] == [Fraction(8, 3)]
    c2_pole = eval_contract_2_exact_rational(prog_rat, [Fraction(1, 1)])
    assert c2_pole["status"] == "DIV_BY_ZERO"

    # Contract 3: domain-aware symbolic equivalence:
    c3_cond = eval_contract_3_symbolic_equivalence("(x^2 - 1)/(x - 1)", "x + 1", ["x"])
    c3_bad = eval_contract_3_symbolic_equivalence("sqrt(x^2)", "x", ["x"])
    assert c3_bad["classification"] == "NOT_EQUIVALENT"
    if HAS_AXIOM_MATH_IR:
        assert c3_cond["classification"] == "CONDITIONAL_IDENTITY"
        assert len(c3_cond["extra_conditions_required"]) >= 1
        c3_eq = eval_contract_3_symbolic_equivalence("cos(pi * tanh((6/5)*x))", "cos(pi * tanh(6*x/5))", ["x"])
        assert c3_eq["classification"] == "EXACT_IDENTITY"

    # Contract 4, 5, 6: mpmath arb, fixed float precisions, and mpmath.iv pole fail-closed:
    c4 = eval_contract_4_mpmath_arb(prog_rat, [Fraction(5, 3)], dps=40)
    assert c4["status"] == "OK" and abs(float(c4["mpf_values"][0]) - (8.0 / 3.0)) < 1e-35

    xs = np.array([-1.5, -0.5, 0.5, 2.0], dtype=np.float64)
    for prec in ("float64", "float32", "bfloat16"):
        c5 = eval_contract_5_fixed_float(prog_rat, xs, precision=prec)
        assert c5["status"] == "OK" and c5["values"].shape == (4,)

    c6_ok = eval_contract_6_mpmath_iv_certified(prog_rat, [(1.5, 2.5)])
    assert c6_ok["status"] == "CERTIFIED_FINITE"
    lo, hi = c6_ok["intervals"][0]
    assert lo <= 2.5 and hi >= 3.5

    c6_pole = eval_contract_6_mpmath_iv_certified(prog_rat, [(0.5, 1.5)])
    assert c6_pole["status"] == "DOMAIN_STRADDLES_POLE_OR_BRANCH"


def test_wcrd_math_ir_2d_wmdl_and_four_contract_accounting() -> None:
    # Shared radial 2D DAG: exp(-(x0^2 + x1^2))
    prog_rad = parse_raw_to_math_ir(["exp(-(x0 * x0 + x1 * x1))"], ["x0", "x1"])
    wcrd = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=prog_rad)
    dec = decode_self_contained_repr(wcrd)
    assert dec["math_ir_prog"] == prog_rad

    rng = np.random.default_rng(42)
    x2d = rng.uniform(-1.5, 1.5, size=(96, 2))
    y2d = np.exp(-(x2d[:, 0] ** 2 + x2d[:, 1] ** 2))

    wmdl_blob, stats = encode_twopart_mdl_dataset_container(x2d, y2d, wcrd, delta_y=1e-3)
    dec_wmdl = decode_twopart_mdl_dataset_container(wmdl_blob, x2d)
    assert stats["max_abs_int_residual"] == 0
    assert np.max(np.abs(dec_wmdl["y_quant"] - y2d)) <= 0.501e-3

    four = compute_four_contract_mdl_accounting(
        x2d,
        y2d,
        wcrd,
        shared_primitives_bytes=UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES,
        delta_x=1e-3,
        delta_y=1e-3,
        x_eval_dense=x2d,
        y_eval_dense=y2d,
    )
    assert four["contract_3_standalone_function_bytes"] == len(wcrd)
    assert four["contract_3_with_unamortized_primitives_bytes"] == len(wcrd) + 252
    assert four["contract_2_joint_xy_bytes"] > four["contract_1_conditional_y_given_x_bytes"]
    assert four["contract_3_dense_heldout_sup"] < 1e-14


def test_blind_discovery_positive_families_random_control_and_vanishing_trap() -> None:
    xs = np.linspace(-1.8, 1.8, 128, dtype=np.float64)

    # 1. Compositional target cos(pi * tanh(1.2 * x)):
    y_comp = np.cos(np.pi * np.tanh(1.2 * xs))
    res_comp = discover_math_ir_blind(xs, y_comp, max_candidates=512, delta_y=1e-3)
    assert res_comp["selected_program"] is not None
    assert res_comp["compression_gain_vs_null_bytes"] > 60
    x_ood = np.linspace(-2.8, 2.8, 101)
    y_ood_pred = eval_contract_5_fixed_float(res_comp["selected_program"], x_ood)["values"]
    assert float(np.max(np.abs(y_ood_pred - np.cos(np.pi * np.tanh(1.2 * x_ood))))) < 1e-3

    # 2. Rational 1 / (1 + 4 * x^2):
    y_rat = 1.0 / (1.0 + 4.0 * (xs**2))
    res_rat = discover_math_ir_blind(xs, y_rat, max_candidates=128, delta_y=1e-3)
    assert res_rat["selected_program"] is not None
    y_rat_ood = eval_contract_5_fixed_float(res_rat["selected_program"], x_ood)["values"]
    assert float(np.max(np.abs(y_rat_ood - 1.0 / (1.0 + 4.0 * (x_ood**2))))) < 1e-3

    # 3. Random noise control: MDL must reject spurious complexity or achieve <= 0 false gain!
    rng = np.random.default_rng(777)
    y_noise = rng.normal(0.0, 1.0, size=len(xs))
    res_noise = discover_math_ir_blind(xs, y_noise, max_candidates=128, delta_y=1e-3)
    assert res_noise["compression_gain_vs_null_bytes"] <= 8

    # 4. Adversarial sample-vanishing trap (N = 64 Chebyshev nodes > container framing threshold):
    # f(x) = x^2 vs g(x) = x^2 + alpha * prod_{i=0}^{63} ((x - x_i) / 0.7)
    k_idx = np.arange(64, dtype=np.float64)
    x_trap = 1.4 * np.cos(np.pi * (2.0 * k_idx + 1.0) / 128.0)  # 64 Chebyshev nodes (excludes 0.0)
    vanish_poly = np.ones_like(x_trap)
    for r_i in x_trap:
        vanish_poly = vanish_poly * ((x_trap - r_i) / 0.7)
    assert float(np.max(np.abs(vanish_poly))) == 0.0
    y_trap = (x_trap**2) + 0.5 * vanish_poly  # bit-identical to x^2 on all 64 sample points!
    disc_trap = discover_math_ir_blind(x_trap, y_trap, max_candidates=64, delta_y=1e-3)
    assert disc_trap["selected_program"] is not None
    # On off-grid held-out witness x = 0.0 (not a root of T_64), true g(0) != 0^2:
    g_at_zero = 0.0 + 0.5 * float(np.prod((-x_trap) / 0.7))
    pred_at_zero = float(eval_contract_5_fixed_float(disc_trap["selected_program"], np.array([0.0]))["values"][0])
    assert abs(g_at_zero - pred_at_zero) > 1e-2


def test_certify_2d_sup_diff_taylor_dag_exact_cancel_and_quadratic_tightening() -> None:
    rng = np.random.default_rng(20261207)
    w0 = rng.normal(0.0, 1.3, size=(6, 2))
    b0 = rng.normal(0.0, 0.4, size=(6,))
    w1 = rng.normal(0.0, 1.1, size=(5, 6))
    b1 = rng.normal(0.0, 0.3, size=(5,))
    w2 = rng.normal(0.0, 1.4, size=(1, 5))
    b2 = np.array([0.15], dtype=np.float64)
    net_a = MultilayerTanhMLP(weights=(w0, w1, w2), biases=(b0, b1, b2))

    # 1. Exact self-cancellation f == f -> 0.0 in 0 boxes:
    c_self = certify_2d_sup_diff_taylor_dag(net_a, net_a, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=32)
    assert c_self["exact_dag_collapsed_to_zero"] is True
    assert c_self["adaptive_certified_upper"] == 0.0
    assert c_self["final_boxes"] == 0

    # 2. Hyperoctahedral permutation + sign-flip gauge twin -> ALSO collapses to exact 0.0 in 0 boxes!
    perm0 = np.array([3, 0, 5, 1, 4, 2])
    sign0 = np.array([-1.0, 1.0, -1.0, -1.0, 1.0, 1.0])
    perm1 = np.array([4, 2, 0, 3, 1])
    sign1 = np.array([1.0, -1.0, -1.0, 1.0, -1.0])

    w0_g = (sign0[:, None]) * w0[perm0]
    b0_g = sign0 * b0[perm0]
    w1_g = (sign1[:, None]) * (w1[perm1][:, perm0] * sign0[None, :])
    b1_g = sign1 * b1[perm1]
    w2_g = w2[:, perm1] * sign1[None, :]
    net_gauge = MultilayerTanhMLP(weights=(w0_g, w1_g, w2_g), biases=(b0_g, b1_g, b2.copy()))

    c_gauge = certify_2d_sup_diff_taylor_dag(net_a, net_gauge, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=32)
    assert c_gauge["exact_dag_collapsed_to_zero"] is True
    assert c_gauge["adaptive_certified_upper"] == 0.0

    # 3. Non-identical reduced network: soundness & Taylor2D tightening vs 1st-order zonotope:
    net_red, _ = reduce_multilayer_tanh_mlp(net_a, domain_half_width=1.5, cluster_tol=0.45, prune_tol=0.05)
    c_red = certify_2d_sup_diff_taylor_dag(net_a, net_red, domain_half_width=1.5, initial_grid_per_axis=4, max_boxes=64)
    assert c_red["certified_lower_bound"] <= c_red["observed_grid_sup_lower"] + 1e-12
    assert c_red["observed_grid_sup_lower"] <= c_red["adaptive_certified_upper"]
    assert c_red["final_taylor_2nd_exact_dag_upper"] <= c_red["final_zonotope_1st_no_dag_upper"] + 1e-12

    # 4. Cross-family certification: MathIRProgram vs MultilayerTanhMLP:
    b_ir = MathIRDAGBuilder(["x0", "x1"])
    x0_r, x1_r = b_ir.inp(0), b_ir.inp(1)
    prog_2d = b_ir.finish([b_ir.mul(x0_r, x1_r)])
    c_cross = certify_2d_sup_diff_taylor_dag(net_a, prog_2d, domain_half_width=1.0, initial_grid_per_axis=4, max_boxes=32)
    assert c_cross["certified_lower_bound"] <= c_cross["adaptive_certified_upper"]
