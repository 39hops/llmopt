"""Typed deterministic mathematical instruction IR (`MathIR`), six fail-closed
arithmetic execution contracts, `AXIR` / `WCRD` binary serialization (zero Python
`eval`), native C++23 `axiom_sym` (`INTERFACE_VERSION >= 11`) bridge, and strictly
blind budgeted mathematical structure discovery (`Phase D §3, §4, §10, §13`).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any
import zlib

import mpmath
import numpy as np


# Locate optional compiled C++23 `axiom_sym` extension (`INTERFACE_VERSION >= 11`)
_ROOT = Path(__file__).resolve().parents[2]
_AXIOM_BUILD = Path(os.environ.get("AXIOM_BUILD_DIR", str(_ROOT.parent / "axiom" / "build-rel")))
if _AXIOM_BUILD.exists() and str(_AXIOM_BUILD) not in sys.path:
    sys.path.insert(0, str(_AXIOM_BUILD))

try:
    import axiom_sym as _AX_SYM  # type: ignore[import-not-found]

    HAS_AXIOM_MATH_IR = getattr(_AX_SYM, "INTERFACE_VERSION", 0) >= 11
except Exception:
    _AX_SYM = None
    HAS_AXIOM_MATH_IR = False


# Opcode IDs match C++23 `ax::sym::math_ir_op` (`include/ax/sym/math_ir.hpp`) 0..18,
# plus `ABS = 19` for piecewise-linear absolute-value benchmarks (§3D, §4):
OP_INPUT = 0
OP_CONST_RAT = 1
OP_CONST_PI = 2
OP_CONST_E = 3
OP_ADD = 4
OP_SUB = 5
OP_MUL = 6
OP_DIV = 7
OP_NEG = 8
OP_POW_INT = 9
OP_SIN = 10
OP_COS = 11
OP_TAN = 12
OP_TANH = 13
OP_SINH = 14
OP_COSH = 15
OP_EXP = 16
OP_LOG = 17
OP_SQRT = 18
OP_ABS = 19
OP_CONST_F64 = 20

OP_NAMES: dict[int, str] = {
    OP_INPUT: "INPUT",
    OP_CONST_RAT: "CONST_RAT",
    OP_CONST_PI: "PI",
    OP_CONST_E: "E",
    OP_ADD: "ADD",
    OP_SUB: "SUB",
    OP_MUL: "MUL",
    OP_DIV: "DIV",
    OP_NEG: "NEG",
    OP_POW_INT: "POW_INT",
    OP_SIN: "SIN",
    OP_COS: "COS",
    OP_TAN: "TAN",
    OP_TANH: "TANH",
    OP_SINH: "SINH",
    OP_COSH: "COSH",
    OP_EXP: "EXP",
    OP_LOG: "LOG",
    OP_SQRT: "SQRT",
    OP_ABS: "ABS",
    OP_CONST_F64: "CONST_F64",
}

ZERO_COST_OPS = frozenset({OP_INPUT, OP_CONST_RAT, OP_CONST_PI, OP_CONST_E, OP_CONST_F64})
BINARY_OPS = frozenset({OP_ADD, OP_SUB, OP_MUL, OP_DIV})
UNARY_OPS = frozenset(
    {OP_NEG, OP_SIN, OP_COS, OP_TAN, OP_TANH, OP_SINH, OP_COSH, OP_EXP, OP_LOG, OP_SQRT, OP_ABS}
)
TRANSCENDENTAL_OR_ROOT_OPS = frozenset(
    {OP_SIN, OP_COS, OP_TAN, OP_TANH, OP_SINH, OP_COSH, OP_EXP, OP_LOG, OP_SQRT}
)

# Shared interpreter primitive table cost when NOT amortized across a corpus (§3C, §10):
UNAMORTIZED_INTERPRETER_PRIMITIVE_TABLE_BYTES = 21 * 12  # 252 B opcode dispatch descriptor table


@dataclass(frozen=True)
class MathIRInstr:
    op: int
    a: int = 0
    b: int = 0
    param: int = 0
    rat_val: Fraction = Fraction(0, 1)
    f64_val: float = 0.0


@dataclass(frozen=True)
class MathIRProgram:
    """Immutable, topologically ordered, typed straight-line mathematical DAG program."""

    input_vars: tuple[str, ...]
    instrs: tuple[MathIRInstr, ...]
    output_regs: tuple[int, ...]
    tree_op_count: int
    dag_op_count: int

    @property
    def input_dim(self) -> int:
        return len(self.input_vars)

    @property
    def output_dim(self) -> int:
        return len(self.output_regs)

    def to_text(self) -> str:
        lines: list[str] = []
        for idx, ins in enumerate(self.instrs):
            nm = OP_NAMES[ins.op]
            if ins.op == OP_INPUT:
                vname = self.input_vars[ins.a] if ins.a < len(self.input_vars) else f"x{ins.a}"
                lines.append(f"t{idx} = {nm}({ins.a})  # {vname}")
            elif ins.op == OP_CONST_RAT:
                lines.append(f"t{idx} = CONST({ins.rat_val})")
            elif ins.op == OP_CONST_F64:
                lines.append(f"t{idx} = CONST_F64({ins.f64_val:.12g})")
            elif ins.op in (OP_CONST_PI, OP_CONST_E):
                lines.append(f"t{idx} = {nm}()")
            elif ins.op in BINARY_OPS:
                lines.append(f"t{idx} = {nm}(t{ins.a}, t{ins.b})")
            elif ins.op == OP_POW_INT:
                lines.append(f"t{idx} = POW_INT(t{ins.a}, {ins.param})")
            else:
                lines.append(f"t{idx} = {nm}(t{ins.a})")
        rets = ", ".join(f"t{r}" for r in self.output_regs)
        lines.append(f"RETURN({rets})")
        return "\n".join(lines)

    def to_sym_strings(self) -> list[str]:
        expr_s: list[str] = []
        for ins in self.instrs:
            if ins.op == OP_INPUT:
                expr_s.append(self.input_vars[ins.a])
            elif ins.op == OP_CONST_RAT:
                if ins.rat_val.denominator == 1:
                    expr_s.append(str(ins.rat_val.numerator))
                else:
                    expr_s.append(f"({ins.rat_val.numerator}/{ins.rat_val.denominator})")
            elif ins.op == OP_CONST_F64:
                q = Fraction(ins.f64_val).limit_denominator(10**9)
                expr_s.append(f"({q.numerator}/{q.denominator})" if q.denominator != 1 else str(q.numerator))
            elif ins.op == OP_CONST_PI:
                expr_s.append("pi")
            elif ins.op == OP_CONST_E:
                expr_s.append("E")
            elif ins.op == OP_ADD:
                expr_s.append(f"({expr_s[ins.a]} + {expr_s[ins.b]})")
            elif ins.op == OP_SUB:
                expr_s.append(f"({expr_s[ins.a]} - {expr_s[ins.b]})")
            elif ins.op == OP_MUL:
                expr_s.append(f"({expr_s[ins.a]} * {expr_s[ins.b]})")
            elif ins.op == OP_DIV:
                expr_s.append(f"({expr_s[ins.a]} / {expr_s[ins.b]})")
            elif ins.op == OP_NEG:
                expr_s.append(f"(-{expr_s[ins.a]})")
            elif ins.op == OP_POW_INT:
                expr_s.append(f"({expr_s[ins.a]}^{ins.param})")
            elif ins.op == OP_ABS:
                expr_s.append(f"sqrt(({expr_s[ins.a]})^2)")
            else:
                fn_nm = OP_NAMES[ins.op].lower()
                expr_s.append(f"{fn_nm}({expr_s[ins.a]})")
        return [expr_s[r] for r in self.output_regs]

    def serialize_bytecode(self) -> bytes:
        """Deterministic self-contained binary container (`PYIR` v1 + IEEE CRC-32)."""
        buf = bytearray(b"PYIR\x01")
        buf.extend(
            struct.pack(
                "<HHHH",
                len(self.input_vars),
                len(self.instrs),
                len(self.output_regs),
                min(self.tree_op_count, 65535),
            )
        )
        for v in self.input_vars:
            vb = v.encode("utf-8")
            buf.extend(struct.pack("<B", len(vb)))
            buf.extend(vb)
        for ins in self.instrs:
            buf.append(ins.op)
            if ins.op == OP_INPUT:
                buf.extend(struct.pack("<H", ins.a))
            elif ins.op == OP_CONST_RAT:
                _pack_svarint_into(buf, ins.rat_val.numerator)
                _pack_svarint_into(buf, ins.rat_val.denominator)
            elif ins.op == OP_CONST_F64:
                buf.extend(struct.pack("<d", float(ins.f64_val)))
            elif ins.op in (OP_CONST_PI, OP_CONST_E):
                pass
            elif ins.op in BINARY_OPS:
                buf.extend(struct.pack("<HH", ins.a, ins.b))
            elif ins.op == OP_POW_INT:
                buf.extend(struct.pack("<Hi", ins.a, int(ins.param)))
            else:
                buf.extend(struct.pack("<H", ins.a))
        for r in self.output_regs:
            buf.extend(struct.pack("<H", r))
        crc = zlib.crc32(buf) & 0xFFFFFFFF
        buf.extend(struct.pack("<I", crc))
        return bytes(buf)

    @classmethod
    def deserialize_bytecode(cls, blob: bytes) -> MathIRProgram:
        if len(blob) < 17 or blob[:4] != b"PYIR" or blob[4] != 1:
            raise ValueError("Invalid PYIR container magic or version")
        (stored_crc,) = struct.unpack("<I", blob[-4:])
        actual_crc = zlib.crc32(blob[:-4]) & 0xFFFFFFFF
        if stored_crc != actual_crc:
            raise ValueError("PYIR CRC-32 integrity check failed")
        n_in, n_ins, n_out, tree_ops = struct.unpack("<HHHH", blob[5:13])
        pos = 13
        in_vars: list[str] = []
        for _ in range(n_in):
            vlen = blob[pos]
            pos += 1
            in_vars.append(blob[pos : pos + vlen].decode("utf-8"))
            pos += vlen
        instrs: list[MathIRInstr] = []
        dag_ops = 0
        for idx in range(n_ins):
            op = blob[pos]
            pos += 1
            if op not in OP_NAMES:
                raise ValueError(f"Unknown PYIR opcode {op}")
            if op not in ZERO_COST_OPS:
                dag_ops += 1
            if op == OP_INPUT:
                (a,) = struct.unpack("<H", blob[pos : pos + 2])
                pos += 2
                if a >= n_in:
                    raise ValueError("PYIR input slot out of range")
                instrs.append(MathIRInstr(op=op, a=a))
            elif op == OP_CONST_RAT:
                num, pos = _unpack_svarint(blob, pos)
                den, pos = _unpack_svarint(blob, pos)
                instrs.append(MathIRInstr(op=op, rat_val=Fraction(num, den)))
            elif op == OP_CONST_F64:
                (fv,) = struct.unpack("<d", blob[pos : pos + 8])
                pos += 8
                instrs.append(MathIRInstr(op=op, f64_val=float(fv)))
            elif op in (OP_CONST_PI, OP_CONST_E):
                instrs.append(MathIRInstr(op=op))
            elif op in BINARY_OPS:
                a, b = struct.unpack("<HH", blob[pos : pos + 4])
                pos += 4
                if a >= idx or b >= idx:
                    raise ValueError("PYIR non-topological binary ref")
                instrs.append(MathIRInstr(op=op, a=a, b=b))
            elif op == OP_POW_INT:
                a, param = struct.unpack("<Hi", blob[pos : pos + 6])
                pos += 6
                if a >= idx:
                    raise ValueError("PYIR non-topological pow ref")
                instrs.append(MathIRInstr(op=op, a=a, param=param))
            else:
                (a,) = struct.unpack("<H", blob[pos : pos + 2])
                pos += 2
                if a >= idx:
                    raise ValueError("PYIR non-topological unary ref")
                instrs.append(MathIRInstr(op=op, a=a))
        out_regs: list[int] = []
        for _ in range(n_out):
            (r,) = struct.unpack("<H", blob[pos : pos + 2])
            pos += 2
            if r >= n_ins:
                raise ValueError("PYIR output reg out of range")
            out_regs.append(r)
        if pos != len(blob) - 4:
            raise ValueError("PYIR trailing unconsumed bytes")
        return cls(
            input_vars=tuple(in_vars),
            instrs=tuple(instrs),
            output_regs=tuple(out_regs),
            tree_op_count=max(tree_ops, dag_ops),
            dag_op_count=dag_ops,
        )


def _pack_svarint_into(buf: bytearray, val: int) -> None:
    zz = (-val << 1) - 1 if val < 0 else (val << 1)
    while zz >= 0x80:
        buf.append((zz & 0x7F) | 0x80)
        zz >>= 7
    buf.append(zz & 0x7F)


def _unpack_svarint(blob: bytes, pos: int) -> tuple[int, int]:
    zz = 0
    shift = 0
    while True:
        b = blob[pos]
        pos += 1
        zz |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    val = -(zz + 1) // 2 if (zz & 1) else (zz >> 1)
    return val, pos


class MathIRDAGBuilder:
    """Hash-consing DAG builder with automatic Common-Subexpression Elimination (CSE)."""

    def __init__(self, input_vars: list[str] | tuple[str, ...]) -> None:
        self.input_vars = tuple(input_vars)
        self._var_to_slot = {v: i for i, v in enumerate(self.input_vars)}
        self._instrs: list[MathIRInstr] = []
        self._memo: dict[tuple[Any, ...], int] = {}
        self.tree_ops = 0
        self.dag_ops = 0

    def _emit(self, ins: MathIRInstr, count_tree: bool = True) -> int:
        if count_tree and ins.op not in ZERO_COST_OPS:
            self.tree_ops += 1
        # Commutative operand ordering for ADD and MUL enhances CSE sharing!
        if ins.op in (OP_ADD, OP_MUL) and ins.a > ins.b:
            ins = MathIRInstr(op=ins.op, a=ins.b, b=ins.a)
        key = (
            ins.op,
            ins.a,
            ins.b,
            ins.param,
            ins.rat_val.numerator,
            ins.rat_val.denominator,
            struct.pack("<d", ins.f64_val) if ins.op == OP_CONST_F64 else b"",
        )
        if key in self._memo:
            return self._memo[key]
        reg = len(self._instrs)
        self._instrs.append(ins)
        if ins.op not in ZERO_COST_OPS:
            self.dag_ops += 1
        self._memo[key] = reg
        return reg

    def inp(self, slot_or_name: int | str) -> int:
        if isinstance(slot_or_name, str):
            if slot_or_name == "pi":
                return self.pi()
            if slot_or_name == "E":
                return self.e_const()
            slot = self._var_to_slot[slot_or_name]
        else:
            slot = int(slot_or_name)
        return self._emit(MathIRInstr(op=OP_INPUT, a=slot), count_tree=False)

    def const_rat(self, p: int | Fraction, q: int = 1) -> int:
        fr = p if isinstance(p, Fraction) else Fraction(p, q)
        return self._emit(MathIRInstr(op=OP_CONST_RAT, rat_val=fr), count_tree=False)

    def const_f64(self, val: float) -> int:
        # Snap clean small-denominator rationals or clean multiples of pi automatically:
        q = Fraction(float(val)).limit_denominator(10000)
        if abs(float(q) - float(val)) <= 1e-11 * (1.0 + abs(float(val))):
            return self.const_rat(q)
        q_pi = Fraction(float(val) / math.pi).limit_denominator(100)
        if q_pi != 0 and abs(float(q_pi) * math.pi - float(val)) <= 1e-10:
            p_reg = self.pi()
            if q_pi == 1:
                return p_reg
            if q_pi == -1:
                return self.neg(p_reg)
            c_reg = self.const_rat(q_pi)
            return self.mul(c_reg, p_reg)
        return self._emit(MathIRInstr(op=OP_CONST_F64, f64_val=float(val)), count_tree=False)

    def pi(self) -> int:
        return self._emit(MathIRInstr(op=OP_CONST_PI), count_tree=False)

    def e_const(self) -> int:
        return self._emit(MathIRInstr(op=OP_CONST_E), count_tree=False)

    def add(self, a: int, b: int) -> int:
        return self._emit(MathIRInstr(op=OP_ADD, a=a, b=b))

    def sub(self, a: int, b: int) -> int:
        return self._emit(MathIRInstr(op=OP_SUB, a=a, b=b))

    def mul(self, a: int, b: int) -> int:
        return self._emit(MathIRInstr(op=OP_MUL, a=a, b=b))

    def div(self, a: int, b: int) -> int:
        return self._emit(MathIRInstr(op=OP_DIV, a=a, b=b))

    def neg(self, a: int) -> int:
        return self._emit(MathIRInstr(op=OP_NEG, a=a))

    def pow_int(self, a: int, k: int) -> int:
        return self._emit(MathIRInstr(op=OP_POW_INT, a=a, param=int(k)))

    def unary(self, op: int, a: int) -> int:
        assert op in UNARY_OPS
        return self._emit(MathIRInstr(op=op, a=a))

    def finish(self, output_regs: list[int] | tuple[int, ...]) -> MathIRProgram:
        return MathIRProgram(
            input_vars=self.input_vars,
            instrs=tuple(self._instrs),
            output_regs=tuple(int(r) for r in output_regs),
            tree_op_count=self.tree_ops,
            dag_op_count=self.dag_ops,
        )


def parse_raw_to_math_ir(
    raw_exprs: list[str],
    input_vars: list[str],
) -> MathIRProgram:
    """Parse raw mathematical expression strings into a CSE-shared `MathIRProgram`
    WITHOUT algebraic expansion or pole cancellation (using Python's `ast` parser
    solely as a restricted, side-effect-free syntactic tokenizer — zero `eval()`!)."""
    import ast

    b = MathIRDAGBuilder(input_vars)
    fn_map = {
        "sin": OP_SIN,
        "cos": OP_COS,
        "tan": OP_TAN,
        "tanh": OP_TANH,
        "sinh": OP_SINH,
        "cosh": OP_COSH,
        "exp": OP_EXP,
        "log": OP_LOG,
        "sqrt": OP_SQRT,
        "abs": OP_ABS,
    }

    def _visit(node: ast.AST) -> int:
        if isinstance(node, ast.Expression):
            return _visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            if isinstance(node.value, int):
                return b.const_rat(int(node.value), 1)
            return b.const_f64(float(node.value))
        if isinstance(node, ast.Name):
            return b.inp(node.id)
        if isinstance(node, ast.UnaryOp):
            u = _visit(node.operand)
            if isinstance(node.op, ast.USub):
                return b.neg(u)
            if isinstance(node.op, ast.UAdd):
                return u
            raise ValueError(f"Unsupported unary op {node.op}")
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                u = _visit(node.left)
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, int):
                    return b.pow_int(u, int(node.right.value))
                if (
                    isinstance(node.right, ast.UnaryOp)
                    and isinstance(node.right.op, ast.USub)
                    and isinstance(node.right.operand, ast.Constant)
                    and isinstance(node.right.operand.value, int)
                ):
                    return b.pow_int(u, -int(node.right.operand.value))
                raise ValueError("Only integer exponents supported in POW_INT")
            lhs = _visit(node.left)
            rhs = _visit(node.right)
            if isinstance(node.op, ast.Add):
                return b.add(lhs, rhs)
            if isinstance(node.op, ast.Sub):
                return b.sub(lhs, rhs)
            if isinstance(node.op, ast.Mult):
                return b.mul(lhs, rhs)
            if isinstance(node.op, ast.Div):
                return b.div(lhs, rhs)
            raise ValueError(f"Unsupported binary op {node.op}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1:
            fn = node.func.id
            if fn not in fn_map:
                raise ValueError(f"Unsupported function call {fn!r}")
            return b.unary(fn_map[fn], _visit(node.args[0]))
        raise ValueError(f"Unsupported AST construct {type(node).__name__}")

    outs: list[int] = []
    for s in raw_exprs:
        s_py = s.replace("^", "**")
        tree = ast.parse(s_py, mode="eval")
        outs.append(_visit(tree))
    return b.finish(outs)


# =============================================================================
# Six Explicit Arithmetic Execution Contracts (§3B)
# =============================================================================

_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def eval_contract_1_int64_checked(prog: MathIRProgram, inputs: list[int]) -> dict[str, Any]:
    """Contract 1: Exact checked signed 64-bit integer arithmetic (`[-2^63, 2^63 - 1]`).
    Fail-closed on overflow, division with remainder or zero, non-integer constants, or transcendentals."""
    if len(inputs) != prog.input_dim:
        return {"status": "INVALID_ARITY", "values": None}
    for v in inputs:
        if not (_INT64_MIN <= int(v) <= _INT64_MAX):
            return {"status": "INT64_OVERFLOW", "values": None}
    regs: list[int] = [0] * len(prog.instrs)
    for idx, ins in enumerate(prog.instrs):
        op = ins.op
        if op == OP_INPUT:
            regs[idx] = int(inputs[ins.a])
        elif op == OP_CONST_RAT:
            if ins.rat_val.denominator != 1:
                return {"status": "NON_INTEGER_CONST", "values": None}
            v = int(ins.rat_val.numerator)
            if not (_INT64_MIN <= v <= _INT64_MAX):
                return {"status": "INT64_OVERFLOW", "values": None}
            regs[idx] = v
        elif op in (OP_CONST_PI, OP_CONST_E, OP_CONST_F64):
            return {"status": "NON_INTEGER_CONST", "values": None}
        elif op in (OP_ADD, OP_SUB, OP_MUL):
            la, rb = regs[ins.a], regs[ins.b]
            v = (la + rb) if op == OP_ADD else ((la - rb) if op == OP_SUB else (la * rb))
            if not (_INT64_MIN <= v <= _INT64_MAX):
                return {"status": "INT64_OVERFLOW", "values": None}
            regs[idx] = v
        elif op == OP_DIV:
            la, rb = regs[ins.a], regs[ins.b]
            if rb == 0:
                return {"status": "DIV_BY_ZERO", "values": None}
            if la % rb != 0:
                return {"status": "NON_INTEGER_OP", "values": None}
            v = la // rb
            if not (_INT64_MIN <= v <= _INT64_MAX):
                return {"status": "INT64_OVERFLOW", "values": None}
            regs[idx] = v
        elif op == OP_NEG:
            v = -regs[ins.a]
            if not (_INT64_MIN <= v <= _INT64_MAX):
                return {"status": "INT64_OVERFLOW", "values": None}
            regs[idx] = v
        elif op == OP_ABS:
            v = abs(regs[ins.a])
            if not (_INT64_MIN <= v <= _INT64_MAX):
                return {"status": "INT64_OVERFLOW", "values": None}
            regs[idx] = v
        elif op == OP_POW_INT:
            base = regs[ins.a]
            k = ins.param
            if k < 0:
                if base == 0:
                    return {"status": "DIV_BY_ZERO", "values": None}
                if base not in (-1, 1):
                    return {"status": "NON_INTEGER_OP", "values": None}
                regs[idx] = 1 if (base == 1 or (-k) % 2 == 0) else -1
            else:
                if k > 63 and base not in (-1, 0, 1):
                    return {"status": "INT64_OVERFLOW", "values": None}
                v = base**k
                if not (_INT64_MIN <= v <= _INT64_MAX):
                    return {"status": "INT64_OVERFLOW", "values": None}
                regs[idx] = v
        else:
            return {"status": "NON_INTEGER_OP", "values": None}
    return {"status": "OK", "values": [regs[r] for r in prog.output_regs]}


def eval_contract_2_exact_rational(
    prog: MathIRProgram,
    inputs: list[Fraction | int],
    max_bits: int = 65536,
) -> dict[str, Any]:
    """Contract 2: Exact arbitrary-precision `Fraction` arithmetic over Q.
    Fail-closed on zero denominators, transcendentals/roots, or bit explosion."""
    if len(inputs) != prog.input_dim:
        return {"status": "INVALID_ARITY", "values": None}
    regs: list[Fraction] = [Fraction(0)] * len(prog.instrs)
    for idx, ins in enumerate(prog.instrs):
        op = ins.op
        if op == OP_INPUT:
            regs[idx] = Fraction(inputs[ins.a])
        elif op == OP_CONST_RAT:
            regs[idx] = ins.rat_val
        elif op == OP_CONST_F64:
            regs[idx] = Fraction(ins.f64_val)
        elif op in (OP_CONST_PI, OP_CONST_E):
            return {"status": "NON_RATIONAL_OP", "values": None}
        elif op == OP_ADD:
            regs[idx] = regs[ins.a] + regs[ins.b]
        elif op == OP_SUB:
            regs[idx] = regs[ins.a] - regs[ins.b]
        elif op == OP_MUL:
            regs[idx] = regs[ins.a] * regs[ins.b]
        elif op == OP_DIV:
            if regs[ins.b] == 0:
                return {"status": "DIV_BY_ZERO", "values": None}
            regs[idx] = regs[ins.a] / regs[ins.b]
        elif op == OP_NEG:
            regs[idx] = -regs[ins.a]
        elif op == OP_ABS:
            regs[idx] = abs(regs[ins.a])
        elif op == OP_POW_INT:
            if abs(ins.param) > 4096:
                return {"status": "EXPONENT_TOO_LARGE", "values": None}
            if ins.param < 0 and regs[ins.a] == 0:
                return {"status": "DIV_BY_ZERO", "values": None}
            regs[idx] = regs[ins.a] ** ins.param
        else:
            return {"status": "NON_RATIONAL_OP", "values": None}
        if regs[idx].numerator.bit_length() > max_bits or regs[idx].denominator.bit_length() > max_bits:
            return {"status": "BIT_BUDGET_EXCEEDED", "values": None}
    return {"status": "OK", "values": [regs[r] for r in prog.output_regs]}


def eval_contract_3_symbolic_equivalence(
    lhs_prog_or_str: MathIRProgram | str,
    rhs_prog_or_str: MathIRProgram | str,
    vars_list: list[str] | None = None,
) -> dict[str, Any]:
    """Contract 3: Symbolic real-valued expression & domain-aware equivalence contract
    backed by native C++23 `axiom_sym.classify_functional_equivalence` (`INTERFACE_VERSION >= 11`)."""
    lhs_s = lhs_prog_or_str.to_sym_strings()[0] if isinstance(lhs_prog_or_str, MathIRProgram) else str(lhs_prog_or_str)
    rhs_s = rhs_prog_or_str.to_sym_strings()[0] if isinstance(rhs_prog_or_str, MathIRProgram) else str(rhs_prog_or_str)
    eff_vars = list(vars_list) if vars_list is not None else (
        list(lhs_prog_or_str.input_vars) if isinstance(lhs_prog_or_str, MathIRProgram) else ["x"]
    )
    if HAS_AXIOM_MATH_IR:
        rep = _AX_SYM.classify_functional_equivalence(lhs_s, rhs_s, eff_vars)
        return {
            "backend": f"axiom_sym_cpp23_iv{_AX_SYM.INTERFACE_VERSION}",
            "classification": rep.classification,
            "lhs_domain_conditions": list(rep.lhs_domain_conditions),
            "rhs_domain_conditions": list(rep.rhs_domain_conditions),
            "extra_conditions_required": list(rep.extra_conditions_required),
            "witness_point": dict(rep.witness_point),
            "witness_abs_diff": float(rep.witness_abs_diff),
        }
    # Pure-Python fail-closed numerical-witness fallback when C++ bridge is not built:
    p_l = lhs_prog_or_str if isinstance(lhs_prog_or_str, MathIRProgram) else parse_raw_to_math_ir([lhs_s], eff_vars)
    p_r = rhs_prog_or_str if isinstance(rhs_prog_or_str, MathIRProgram) else parse_raw_to_math_ir([rhs_s], eff_vars)
    rng = np.random.default_rng(20261207)
    pts = rng.uniform(-2.1, 2.1, size=(16, len(eff_vars)))
    rl = eval_contract_5_fixed_float(p_l, pts)
    rr = eval_contract_5_fixed_float(p_r, pts)
    if rl["status"] == "OK" and rr["status"] == "OK":
        mx = float(np.max(np.abs(rl["values"] - rr["values"])))
        if mx > 1e-7:
            return {
                "backend": "python_fallback_witness",
                "classification": "NOT_EQUIVALENT",
                "extra_conditions_required": [],
                "witness_abs_diff": mx,
            }
    return {
        "backend": "python_fallback_witness",
        "classification": "UNRESOLVED",
        "extra_conditions_required": [],
        "witness_abs_diff": 0.0,
    }


def eval_contract_4_mpmath_arb(
    prog: MathIRProgram,
    inputs: list[float | str | Fraction],
    dps: int = 50,
) -> dict[str, Any]:
    """Contract 4: Arbitrary-precision floating-point evaluation (`mpmath.mp` at `dps` digits)."""
    if len(inputs) != prog.input_dim:
        return {"status": "INVALID_ARITY", "values": None}
    old_dps = mpmath.mp.dps
    mpmath.mp.dps = dps
    try:
        regs: list[Any] = [mpmath.mpf(0)] * len(prog.instrs)
        for idx, ins in enumerate(prog.instrs):
            op = ins.op
            if op == OP_INPUT:
                v = inputs[ins.a]
                regs[idx] = (
                    mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator)
                    if isinstance(v, Fraction)
                    else mpmath.mpf(str(v))
                )
            elif op == OP_CONST_RAT:
                regs[idx] = mpmath.mpf(ins.rat_val.numerator) / mpmath.mpf(ins.rat_val.denominator)
            elif op == OP_CONST_F64:
                regs[idx] = mpmath.mpf(ins.f64_val)
            elif op == OP_CONST_PI:
                regs[idx] = mpmath.mp.pi
            elif op == OP_CONST_E:
                regs[idx] = mpmath.mp.e
            elif op == OP_ADD:
                regs[idx] = regs[ins.a] + regs[ins.b]
            elif op == OP_SUB:
                regs[idx] = regs[ins.a] - regs[ins.b]
            elif op == OP_MUL:
                regs[idx] = regs[ins.a] * regs[ins.b]
            elif op == OP_DIV:
                if regs[ins.b] == 0:
                    return {"status": "DIV_BY_ZERO", "values": None}
                regs[idx] = regs[ins.a] / regs[ins.b]
            elif op == OP_NEG:
                regs[idx] = -regs[ins.a]
            elif op == OP_ABS:
                regs[idx] = abs(regs[ins.a])
            elif op == OP_POW_INT:
                if ins.param < 0 and regs[ins.a] == 0:
                    return {"status": "DIV_BY_ZERO", "values": None}
                regs[idx] = regs[ins.a] ** ins.param
            elif op == OP_SIN:
                regs[idx] = mpmath.sin(regs[ins.a])
            elif op == OP_COS:
                regs[idx] = mpmath.cos(regs[ins.a])
            elif op == OP_TAN:
                regs[idx] = mpmath.tan(regs[ins.a])
            elif op == OP_TANH:
                regs[idx] = mpmath.tanh(regs[ins.a])
            elif op == OP_SINH:
                regs[idx] = mpmath.sinh(regs[ins.a])
            elif op == OP_COSH:
                regs[idx] = mpmath.cosh(regs[ins.a])
            elif op == OP_EXP:
                regs[idx] = mpmath.exp(regs[ins.a])
            elif op == OP_LOG:
                if regs[ins.a] <= 0:
                    return {"status": "DOMAIN_ERROR", "values": None}
                regs[idx] = mpmath.log(regs[ins.a])
            elif op == OP_SQRT:
                if regs[ins.a] < 0:
                    return {"status": "DOMAIN_ERROR", "values": None}
                regs[idx] = mpmath.sqrt(regs[ins.a])
            if isinstance(regs[idx], mpmath.mpc) or not mpmath.isfinite(regs[idx]):
                return {"status": "NON_FINITE_OUTPUT", "values": None}
        return {"status": "OK", "values": [mpmath.nstr(regs[r], n=min(dps, 30)) for r in prog.output_regs], "mpf_values": [regs[r] for r in prog.output_regs]}
    finally:
        mpmath.mp.dps = old_dps


def _cast_precision(arr: np.ndarray, precision: str) -> np.ndarray:
    if precision == "float64":
        return arr.astype(np.float64)
    if precision == "float32":
        return arr.astype(np.float32).astype(np.float64)
    if precision == "bfloat16":
        import torch

        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(torch.bfloat16).to(torch.float32)
        return t.numpy().astype(np.float64)
    raise ValueError(f"Unsupported precision {precision!r}")


def eval_contract_5_fixed_float(
    prog: MathIRProgram,
    x_in: np.ndarray,
    precision: str = "float64",
) -> dict[str, Any]:
    """Contract 5: Fixed-precision vectorized evaluation (`float64`, `float32`, `bfloat16`).
    Accepts `x_in` of shape `(N,)` (when `d_in == 1`) or `(N, d_in)`."""
    xa = np.asarray(x_in, dtype=np.float64)
    if xa.ndim == 1:
        if prog.input_dim == 1:
            xa = xa[:, None]
        else:
            xa = xa[None, :]
    if xa.shape[1] != prog.input_dim:
        return {"status": "INVALID_ARITY", "values": None}
    n_pts = xa.shape[0]
    regs: list[np.ndarray] = [np.empty(0)] * len(prog.instrs)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for idx, ins in enumerate(prog.instrs):
            op = ins.op
            if op == OP_INPUT:
                v = _cast_precision(xa[:, ins.a], precision)
            elif op == OP_CONST_RAT:
                v = _cast_precision(np.full(n_pts, float(ins.rat_val), dtype=np.float64), precision)
            elif op == OP_CONST_F64:
                v = _cast_precision(np.full(n_pts, ins.f64_val, dtype=np.float64), precision)
            elif op == OP_CONST_PI:
                v = _cast_precision(np.full(n_pts, math.pi, dtype=np.float64), precision)
            elif op == OP_CONST_E:
                v = _cast_precision(np.full(n_pts, math.e, dtype=np.float64), precision)
            elif op == OP_ADD:
                v = _cast_precision(regs[ins.a] + regs[ins.b], precision)
            elif op == OP_SUB:
                v = _cast_precision(regs[ins.a] - regs[ins.b], precision)
            elif op == OP_MUL:
                v = _cast_precision(regs[ins.a] * regs[ins.b], precision)
            elif op == OP_DIV:
                if np.any(regs[ins.b] == 0.0):
                    return {"status": "DIV_BY_ZERO", "values": None}
                v = _cast_precision(regs[ins.a] / regs[ins.b], precision)
            elif op == OP_NEG:
                v = -regs[ins.a]
            elif op == OP_ABS:
                v = np.abs(regs[ins.a])
            elif op == OP_POW_INT:
                if ins.param < 0 and np.any(regs[ins.a] == 0.0):
                    return {"status": "DIV_BY_ZERO", "values": None}
                v = _cast_precision(np.power(regs[ins.a], float(ins.param)), precision)
            elif op == OP_SIN:
                v = _cast_precision(np.sin(regs[ins.a]), precision)
            elif op == OP_COS:
                v = _cast_precision(np.cos(regs[ins.a]), precision)
            elif op == OP_TAN:
                v = _cast_precision(np.tan(regs[ins.a]), precision)
            elif op == OP_TANH:
                v = _cast_precision(np.tanh(regs[ins.a]), precision)
            elif op == OP_SINH:
                v = _cast_precision(np.sinh(regs[ins.a]), precision)
            elif op == OP_COSH:
                v = _cast_precision(np.cosh(regs[ins.a]), precision)
            elif op == OP_EXP:
                v = _cast_precision(np.exp(regs[ins.a]), precision)
            elif op == OP_LOG:
                if np.any(regs[ins.a] <= 0.0):
                    return {"status": "DOMAIN_ERROR", "values": None}
                v = _cast_precision(np.log(regs[ins.a]), precision)
            elif op == OP_SQRT:
                if np.any(regs[ins.a] < 0.0):
                    return {"status": "DOMAIN_ERROR", "values": None}
                v = _cast_precision(np.sqrt(regs[ins.a]), precision)
            else:
                return {"status": "UNKNOWN_OP", "values": None}
            if not np.all(np.isfinite(v)):
                return {"status": "NON_FINITE_OUTPUT", "values": None}
            regs[idx] = v
    outs = np.stack([regs[r] for r in prog.output_regs], axis=-1)
    if prog.output_dim == 1:
        outs = outs[:, 0]
    return {"status": "OK", "values": outs}


def eval_contract_6_mpmath_iv_certified(
    prog: MathIRProgram,
    box_bounds: list[tuple[float | Fraction, float | Fraction]],
    dps: int = 30,
) -> dict[str, Any]:
    """Contract 6: Certified outward-rounded interval evaluation (`mpmath.iv`).
    Fails closed (`DOMAIN_STRADDLES_POLE_OR_BRANCH`) if any divisor interval contains `0`
    or any `log`/`sqrt` argument straddles `<= 0` / `< 0`."""
    if len(box_bounds) != prog.input_dim:
        return {"status": "INVALID_ARITY", "intervals": None}
    old_dps = mpmath.iv.dps
    mpmath.iv.dps = dps
    try:
        one = mpmath.iv.mpf(1)
        two = mpmath.iv.mpf(2)
        regs: list[Any] = [mpmath.iv.mpf(0)] * len(prog.instrs)

        def _q_to_iv(val: float | Fraction):
            q = val if isinstance(val, Fraction) else Fraction(float(val))
            return mpmath.iv.mpf(q.numerator) / mpmath.iv.mpf(q.denominator)

        for idx, ins in enumerate(prog.instrs):
            op = ins.op
            if op == OP_INPUT:
                lo, hi = box_bounds[ins.a]
                ilo, ihi = _q_to_iv(lo), _q_to_iv(hi)
                regs[idx] = mpmath.iv.mpf([ilo.a, ihi.b])
            elif op == OP_CONST_RAT:
                regs[idx] = _q_to_iv(ins.rat_val)
            elif op == OP_CONST_F64:
                regs[idx] = _q_to_iv(ins.f64_val)
            elif op == OP_CONST_PI:
                regs[idx] = mpmath.iv.pi
            elif op == OP_CONST_E:
                regs[idx] = mpmath.iv.e
            elif op == OP_ADD:
                regs[idx] = regs[ins.a] + regs[ins.b]
            elif op == OP_SUB:
                regs[idx] = regs[ins.a] - regs[ins.b]
            elif op == OP_MUL:
                regs[idx] = regs[ins.a] * regs[ins.b]
            elif op == OP_DIV:
                den = regs[ins.b]
                if 0 in den:
                    return {"status": "DOMAIN_STRADDLES_POLE_OR_BRANCH", "intervals": None}
                regs[idx] = regs[ins.a] / den
            elif op == OP_NEG:
                regs[idx] = -regs[ins.a]
            elif op == OP_ABS:
                regs[idx] = abs(regs[ins.a])
            elif op == OP_POW_INT:
                if ins.param < 0 and (0 in regs[ins.a]):
                    return {"status": "DOMAIN_STRADDLES_POLE_OR_BRANCH", "intervals": None}
                regs[idx] = regs[ins.a] ** ins.param
            elif op == OP_SIN:
                regs[idx] = mpmath.iv.sin(regs[ins.a])
            elif op == OP_COS:
                regs[idx] = mpmath.iv.cos(regs[ins.a])
            elif op == OP_TAN:
                c_iv = mpmath.iv.cos(regs[ins.a])
                if 0 in c_iv:
                    return {"status": "DOMAIN_STRADDLES_POLE_OR_BRANCH", "intervals": None}
                regs[idx] = mpmath.iv.sin(regs[ins.a]) / c_iv
            elif op == OP_TANH:
                z = regs[ins.a]
                za = mpmath.iv.mpf([z.a, z.a])
                zb = mpmath.iv.mpf([z.b, z.b])
                ta = (two / (mpmath.iv.exp(-two * za) + one) - one) if float(z.a) >= 0 else (one - two / (mpmath.iv.exp(two * za) + one))
                tb = (two / (mpmath.iv.exp(-two * zb) + one) - one) if float(z.b) >= 0 else (one - two / (mpmath.iv.exp(two * zb) + one))
                regs[idx] = mpmath.iv.mpf([ta.a, tb.b])
            elif op == OP_SINH:
                regs[idx] = mpmath.iv.sinh(regs[ins.a])
            elif op == OP_COSH:
                regs[idx] = mpmath.iv.cosh(regs[ins.a])
            elif op == OP_EXP:
                regs[idx] = mpmath.iv.exp(regs[ins.a])
            elif op == OP_LOG:
                if float(regs[ins.a].a) <= 0.0:
                    return {"status": "DOMAIN_STRADDLES_POLE_OR_BRANCH", "intervals": None}
                regs[idx] = mpmath.iv.log(regs[ins.a])
            elif op == OP_SQRT:
                if float(regs[ins.a].a) < 0.0:
                    return {"status": "DOMAIN_STRADDLES_POLE_OR_BRANCH", "intervals": None}
                regs[idx] = mpmath.iv.sqrt(regs[ins.a])
        bounds_f64: list[tuple[float, float]] = []
        for r in prog.output_regs:
            iv = regs[r]
            lo = math.nextafter(float(mpmath.mpf(iv.a)), -math.inf)
            hi = math.nextafter(float(mpmath.mpf(iv.b)), math.inf)
            bounds_f64.append((lo, hi))
        return {"status": "CERTIFIED_FINITE", "intervals": bounds_f64}
    finally:
        mpmath.iv.dps = old_dps


# =============================================================================
# Blind Budgeted Mathematical Structure Discovery (`§4 FUNCTION-DISCOVERY-0`)
# =============================================================================

def _fit_damped_gauss_newton(
    eval_fn,
    theta0: np.ndarray,
    y_target: np.ndarray,
    n_iters: int = 28,
) -> tuple[np.ndarray, float]:
    """Pure-NumPy damped Gauss-Newton (`scipy`-free) for 1..4 continuous constants."""
    th = np.asarray(theta0, dtype=np.float64).copy()
    p = len(th)
    y_pred = eval_fn(th)
    if y_pred is None or not np.all(np.isfinite(y_pred)):
        return th, float("inf")
    best_mse = float(np.mean((y_pred - y_target) ** 2))
    best_th = th.copy()
    lam = 1e-3
    eps_fd = 1e-6
    for _ in range(n_iters):
        res = y_pred - y_target
        jac = np.zeros((len(y_target), p), dtype=np.float64)
        ok_j = True
        for j in range(p):
            th_p = th.copy()
            step_j = eps_fd * max(1.0, abs(th[j]))
            th_p[j] += step_j
            yp = eval_fn(th_p)
            if yp is None or not np.all(np.isfinite(yp)):
                ok_j = False
                break
            jac[:, j] = (yp - y_pred) / step_j
        if not ok_j:
            break
        jtj = jac.T @ jac + lam * np.eye(p)
        g = jac.T @ res
        try:
            delta = -np.linalg.solve(jtj, g)
        except np.linalg.LinAlgError:
            break
        if float(np.linalg.norm(delta)) < 1e-10:
            break
        th_new = th + delta
        y_new = eval_fn(th_new)
        if y_new is not None and np.all(np.isfinite(y_new)):
            mse_new = float(np.mean((y_new - y_target) ** 2))
            if mse_new < best_mse:
                th = th_new
                y_pred = y_new
                best_mse = mse_new
                best_th = th_new.copy()
                lam = max(lam * 0.5, 1e-7)
                continue
        lam = min(lam * 4.0, 1e4)
    return best_th, best_mse


def _build_poly_ir(coeffs_asc: list[float], var_name: str = "x", tol: float = 1e-7) -> MathIRProgram:
    """Build Horner-form polynomial DAG `c_0 + x*(c_1 + x*(...))` dropping negligible coefficients."""
    b = MathIRDAGBuilder([var_name])
    x = b.inp(0)
    nz = [i for i, c in enumerate(coeffs_asc) if abs(c) > tol]
    if not nz:
        return b.finish([b.const_rat(0, 1)])
    top = nz[-1]
    acc = b.const_f64(coeffs_asc[top])
    for deg in range(top - 1, -1, -1):
        acc = b.mul(acc, x)
        if abs(coeffs_asc[deg]) > tol:
            acc = b.add(acc, b.const_f64(coeffs_asc[deg]))
    return b.finish([acc])


def _build_rational_ir(
    num_asc: list[float],
    den_asc: list[float],
    var_name: str = "x",
    tol: float = 1e-6,
) -> MathIRProgram:
    """Build Horner-form rational DAG `P(x) / (1 + d_1 x + d_2 x^2)`."""
    b = MathIRDAGBuilder([var_name])
    x = b.inp(0)

    def _horner(cs: list[float]) -> int:
        nz = [i for i, c in enumerate(cs) if abs(c) > tol]
        if not nz:
            return b.const_rat(0, 1)
        top = nz[-1]
        acc = b.const_f64(cs[top])
        for d in range(top - 1, -1, -1):
            acc = b.mul(acc, x)
            if abs(cs[d]) > tol:
                acc = b.add(acc, b.const_f64(cs[d]))
        return acc

    p_reg = _horner(num_asc)
    q_reg = _horner(den_asc)
    return b.finish([b.div(p_reg, q_reg)])


def discover_math_ir_blind(
    x_obs: np.ndarray,
    y_obs: np.ndarray,
    *,
    grammar: str = "transcendental_full",
    max_candidates: int = 512,
    delta_y: float = 1e-3,
    var_names: list[str] | None = None,
) -> dict[str, Any]:
    """Strictly blind, budget-metered mathematical structure discovery (`§4 FUNCTION-DISCOVERY-0`).

    Receives ONLY `(x_obs, y_obs)` numerical observations, `grammar`, and `max_candidates`
    (zero target expression leakage!). Evaluates candidate `MathIRProgram` DAGs by exact
    executable two-part `WMDL` byte length (`framing_22B + PYIR_bytes + residual_bytes`),
    returning the MDL-optimal program (or empty zero-model when no mathematical structure
    beats raw data, as on random-label controls!).
    """
    from llmopt.weightspace.reduction import (
        encode_self_contained_repr,
        encode_twopart_mdl_dataset_container,
    )

    xa = np.asarray(x_obs, dtype=np.float64)
    ya = np.asarray(y_obs, dtype=np.float64).reshape(-1)
    if xa.ndim == 1:
        xa = xa[:, None]
    n_pts, d_in = xa.shape
    assert len(ya) == n_pts
    vnames = list(var_names) if var_names is not None else ([f"x{i}" for i in range(d_in)] if d_in > 1 else ["x"])

    # Split 80% fit / 20% internal holdout (interleaved deterministic indices) to prevent
    # Vandermonde / high-degree interpolation overfitting while scoring WMDL on full `(xa, ya)`:
    val_mask = (np.arange(n_pts) % 5) == 2
    tr_mask = ~val_mask
    x_fit, y_fit = xa[tr_mask], ya[tr_mask]
    x_int_val, y_int_val = xa[val_mask], ya[val_mask]

    # Null zero-model baseline:
    _, null_wmdl = encode_twopart_mdl_dataset_container(xa, ya, b"", delta_y=delta_y)
    best_prog: MathIRProgram | None = None
    best_wcrd = b""
    best_wmdl = null_wmdl
    best_family = "null_zero_model"
    candidates_evaluated = 0
    candidate_trace: list[dict[str, Any]] = []

    def _snap_prog_constants(prog: MathIRProgram, rel_tol: float = 8e-3) -> MathIRProgram | None:
        """MDL symbolic constant quantization: snap any `CONST_F64` close to a low-height
        rational (`denom <= 25`) or rational multiple of `pi` (`denom <= 8`) into compact
        `CONST_RAT` / `PI` instructions; evaluated strictly inside `max_candidates`."""
        changed = False
        b_snap = MathIRDAGBuilder(prog.input_vars)
        reg_map: list[int] = []
        for ins in prog.instrs:
            if ins.op == OP_INPUT:
                reg_map.append(b_snap.inp(ins.a))
            elif ins.op == OP_CONST_RAT:
                reg_map.append(b_snap.const_rat(ins.rat_val))
            elif ins.op == OP_CONST_PI:
                reg_map.append(b_snap.pi())
            elif ins.op == OP_CONST_E:
                reg_map.append(b_snap.e_const())
            elif ins.op == OP_CONST_F64:
                fv = ins.f64_val
                q_rat = Fraction(fv).limit_denominator(25)
                q_pi = Fraction(fv / math.pi).limit_denominator(8)
                err_rat = abs(float(q_rat) - fv)
                err_pi = abs(float(q_pi) * math.pi - fv) if q_pi != 0 else float("inf")
                scale = max(1.0, abs(fv))
                if err_rat <= rel_tol * scale and err_rat <= err_pi:
                    reg_map.append(b_snap.const_rat(q_rat))
                    changed = True
                elif err_pi <= rel_tol * scale:
                    pr = b_snap.pi()
                    if q_pi == 1:
                        reg_map.append(pr)
                    elif q_pi == -1:
                        reg_map.append(b_snap.neg(pr))
                    else:
                        reg_map.append(b_snap.mul(b_snap.const_rat(q_pi), pr))
                    changed = True
                else:
                    reg_map.append(b_snap._emit(MathIRInstr(op=OP_CONST_F64, f64_val=fv), count_tree=False))
            elif ins.op in BINARY_OPS:
                ra, rb = reg_map[ins.a], reg_map[ins.b]
                reg_map.append(b_snap._emit(MathIRInstr(op=ins.op, a=ra, b=rb)))
            elif ins.op == OP_POW_INT:
                reg_map.append(b_snap.pow_int(reg_map[ins.a], ins.param))
            else:
                reg_map.append(b_snap.unary(ins.op, reg_map[ins.a]))
        if not changed:
            return None
        return b_snap.finish([reg_map[r] for r in prog.output_regs])

    def _eval_single_candidate(prog: MathIRProgram, family_tag: str) -> bool:
        nonlocal best_prog, best_wcrd, best_wmdl, best_family, candidates_evaluated
        if candidates_evaluated >= max_candidates:
            return False
        candidates_evaluated += 1
        ev_val = eval_contract_5_fixed_float(prog, x_int_val)
        if ev_val["status"] != "OK":
            return candidates_evaluated < max_candidates
        val_pred = np.asarray(ev_val["values"], dtype=np.float64).reshape(-1)
        val_mse = float(np.mean((val_pred - y_int_val) ** 2))
        if not math.isfinite(val_mse) or val_mse > 1e6:
            return candidates_evaluated < max_candidates
        wcrd_blob = encode_self_contained_repr("math_ir_dag", domain_half_width=2.0, math_ir_prog=prog)
        try:
            _, wmdl_stats = encode_twopart_mdl_dataset_container(xa, ya, wcrd_blob, delta_y=delta_y)
        except ValueError:
            return candidates_evaluated < max_candidates
        tot_b = wmdl_stats["total_twopart_bytes"]
        candidate_trace.append(
            {
                "candidate_idx": candidates_evaluated,
                "family": family_tag,
                "dag_ops": prog.dag_op_count,
                "wcrd_bytes": len(wcrd_blob),
                "wmdl_bytes": tot_b,
                "internal_val_mse": val_mse,
            }
        )
        if tot_b < best_wmdl["total_twopart_bytes"] or (
            best_prog is not None
            and tot_b == best_wmdl["total_twopart_bytes"]
            and prog.dag_op_count < best_prog.dag_op_count
        ):
            best_prog = prog
            best_wcrd = wcrd_blob
            best_wmdl = wmdl_stats
            best_family = family_tag
        return candidates_evaluated < max_candidates

    def _consider(prog: MathIRProgram, family_tag: str) -> bool:
        ok = _eval_single_candidate(prog, family_tag)
        if not ok:
            return False
        snapped = _snap_prog_constants(prog)
        if snapped is not None:
            return _eval_single_candidate(snapped, f"{family_tag}_snapped")
        return candidates_evaluated < max_candidates

    # --- 1D Discovery Path (`d_in == 1`) ---
    if d_in == 1:
        x1 = x_fit[:, 0]
        x1_all = xa[:, 0]
        x_scale = max(float(np.max(np.abs(x1_all))), 1e-6)

        # Stage 1: QR Polynomial Discovery (`deg 0 .. min(8, len(x1)-2)`)
        max_pdeg = min(8, len(x1) - 2)
        for deg in range(0, max_pdeg + 1):
            # Fit in scaled `u = x / x_scale` via Householder QR (`np.linalg.lstsq`), then convert back to `x`:
            v_mat = np.vander(x1 / x_scale, N=deg + 1, increasing=True)
            c_u, _, _, _ = np.linalg.lstsq(v_mat, y_fit, rcond=None)
            c_x = [float(c_u[k] / (x_scale**k)) for k in range(deg + 1)]
            if not _consider(_build_poly_ir(c_x, vnames[0]), f"poly_deg{deg}"):
                break

        # Stage 2: Rational Reconstruction `P(x) / (1 + q_1 x + ... + q_r x^r)` (if allowed by grammar)
        if grammar in ("arithmetic_rational", "transcendental_full") and candidates_evaluated < max_candidates:
            for dp, dq in [(0, 1), (1, 1), (0, 2), (1, 2), (2, 2)]:
                # 4-iteration Sanathanan-Koerner weighted QR:
                weights = np.ones_like(x1)
                p_c = np.zeros(dp + 1)
                q_c = np.zeros(dq)
                for _ in range(5):
                    cols_p = [weights * (x1**k) for k in range(dp + 1)]
                    cols_q = [-weights * y_fit * (x1 ** (m + 1)) for m in range(dq)]
                    a_mat = np.column_stack(cols_p + cols_q)
                    rhs = weights * y_fit
                    sol, _, _, _ = np.linalg.lstsq(a_mat, rhs, rcond=None)
                    p_c = sol[: dp + 1]
                    q_c = sol[dp + 1 :]
                    den_fit = 1.0 + sum(q_c[m] * (x1 ** (m + 1)) for m in range(dq))
                    weights = 1.0 / np.maximum(np.abs(den_fit), 1e-3)
                # Polish with Gauss-Newton & verify denominator stays bounded away from 0 on `[min(x), max(x)]`:
                th0 = np.concatenate([p_c, q_c])

                def _ev_rat(th, _dp=dp, _dq=dq):
                    pc = th[: _dp + 1]
                    qc = th[_dp + 1 :]
                    den = 1.0 + sum(qc[m] * (x1 ** (m + 1)) for m in range(_dq))
                    if np.any(np.abs(den) < 1e-4):
                        return None
                    num = sum(pc[k] * (x1**k) for k in range(_dp + 1))
                    return num / den

                th_opt, _ = _fit_damped_gauss_newton(_ev_rat, th0, y_fit, n_iters=20)
                pc_f = [float(v) for v in th_opt[: dp + 1]]
                qc_f = [1.0] + [float(v) for v in th_opt[dp + 1 :]]
                # Pole check across dense grid on observed interval:
                x_dense = np.linspace(float(np.min(x1_all)), float(np.max(x1_all)), 257)
                den_dense = sum(qc_f[m] * (x_dense**m) for m in range(len(qc_f)))
                if float(np.min(np.abs(den_dense))) > 1e-3:
                    if not _consider(_build_rational_ir(pc_f, qc_f, vnames[0]), f"rational_{dp}_{dq}"):
                        break

        # Stage 3: Piecewise / Absolute-Value Templates (if allowed by grammar)
        if grammar in ("transcendental_full", "piecewise_abs") and candidates_evaluated < max_candidates:
            for c_init in (-0.5, 0.0, 0.3, 0.5):
                def _ev_abs(th):
                    return th[0] * np.abs(x1 - th[1]) + th[2] * x1 + th[3]

                th_opt, _ = _fit_damped_gauss_newton(_ev_abs, np.array([1.0, c_init, 0.0, 0.0]), y_fit, n_iters=25)
                b = MathIRDAGBuilder(vnames)
                xr = b.inp(0)
                term = b.mul(b.const_f64(th_opt[0]), b.unary(OP_ABS, b.sub(xr, b.const_f64(th_opt[1]))))
                if abs(th_opt[2]) > 1e-5:
                    term = b.add(term, b.mul(b.const_f64(th_opt[2]), xr))
                if abs(th_opt[3]) > 1e-5:
                    term = b.add(term, b.const_f64(th_opt[3]))
                if not _consider(b.finish([term]), "piecewise_abs_linear"):
                    break

        # Stage 4: Sparse Trigonometric & Transcendental / Compositional DAG Enumeration
        if grammar in ("transcendental_full", "trig_sparse") and candidates_evaluated < max_candidates:
            # 4a. Multi-frequency sparse trig pursuit on fundamental frequencies `omega in {pi/2, pi}`:
            for fund in (0.5 * math.pi, math.pi, 1.0):
                cols = [np.ones_like(x1), x1]
                specs: list[tuple[str, float]] = [("1", 0.0), ("x", 1.0)]
                for h in range(1, 7):
                    w = h * fund
                    cols.append(np.sin(w * x1))
                    specs.append(("sin", w))
                    cols.append(np.cos(w * x1))
                    specs.append(("cos", w))
                d_mat = np.column_stack(cols)
                c_all, _, _, _ = np.linalg.lstsq(d_mat, y_fit, rcond=None)
                # Keep top-k terms for k in 1..4:
                ord_idx = np.argsort(-np.abs(c_all))
                for k_keep in (1, 2, 3, 4):
                    keep = sorted(int(i) for i in ord_idx[:k_keep] if abs(c_all[i]) > 1e-3)
                    if not keep:
                        continue
                    c_sub, _, _, _ = np.linalg.lstsq(d_mat[:, keep], y_fit, rcond=None)
                    b = MathIRDAGBuilder(vnames)
                    xr = b.inp(0)
                    acc: int | None = None
                    for ci, ki in zip(c_sub, keep):
                        kind_s, w_val = specs[ki]
                        if abs(ci) <= 1e-5:
                            continue
                        if kind_s == "1":
                            t_reg = b.const_f64(float(ci))
                        elif kind_s == "x":
                            t_reg = b.mul(b.const_f64(float(ci)), xr)
                        else:
                            op_id = OP_SIN if kind_s == "sin" else OP_COS
                            arg_r = xr if abs(w_val - 1.0) < 1e-9 else b.mul(b.const_f64(w_val), xr)
                            fn_r = b.unary(op_id, arg_r)
                            t_reg = fn_r if abs(ci - 1.0) < 1e-6 else b.mul(b.const_f64(float(ci)), fn_r)
                        acc = t_reg if acc is None else b.add(acc, t_reg)
                    if acc is not None:
                        if not _consider(b.finish([acc]), f"sparse_trig_k{k_keep}"):
                            break

        if grammar == "transcendental_full" and candidates_evaluated < max_candidates:
            # 4b. Unary & 2-level Compositional Skeletons `a * outer(b * inner(c * x + d))`
            unary_prims = [
                ("sin", OP_SIN, np.sin),
                ("cos", OP_COS, np.cos),
                ("tanh", OP_TANH, np.tanh),
                ("exp", OP_EXP, lambda z: np.exp(np.clip(z, -30.0, 30.0))),
            ]
            # 1-level `a * phi(w * x + phi0) + c * x`:
            for nm, op_id, np_fn in unary_prims:
                for w_init in (1.0, 2.0, 3.0):
                    def _ev1(th, _fn=np_fn):
                        return th[0] * _fn(th[1] * x1 + th[2]) + th[3] * x1

                    th_opt, _ = _fit_damped_gauss_newton(_ev1, np.array([1.0, w_init, 0.0, 0.0]), y_fit, n_iters=24)
                    b = MathIRDAGBuilder(vnames)
                    xr = b.inp(0)
                    arg = b.mul(b.const_f64(th_opt[1]), xr)
                    if abs(th_opt[2]) > 1e-5:
                        arg = b.add(arg, b.const_f64(th_opt[2]))
                    u_r = b.unary(op_id, arg)
                    out_r = u_r if abs(th_opt[0] - 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[0]), u_r)
                    if abs(th_opt[3]) > 1e-5:
                        out_r = b.add(out_r, b.mul(b.const_f64(th_opt[3]), xr))
                    if not _consider(b.finish([out_r]), f"unary1_{nm}"):
                        break

            # 4c. Gaussian / localized radial-1D bump `a * exp(-b * (x - c)^2) + d * x`:
            for c_init in (0.0, 0.5, -0.5):
                for b_init in (2.0, 8.0):
                    if candidates_evaluated >= max_candidates:
                        break

                    def _ev_gauss(th):
                        return th[0] * np.exp(-np.clip(np.abs(th[1]) * ((x1 - th[2]) ** 2), 0.0, 40.0)) + th[3] * x1

                    th_opt, _ = _fit_damped_gauss_newton(
                        _ev_gauss, np.array([1.0, b_init, c_init, 0.0]), y_fit, n_iters=28
                    )
                    b = MathIRDAGBuilder(vnames)
                    xr = b.inp(0)
                    dx = xr if abs(th_opt[2]) <= 1e-5 else b.sub(xr, b.const_f64(th_opt[2]))
                    dx2 = b.mul(dx, dx)
                    ex_arg = b.neg(b.mul(b.const_f64(abs(th_opt[1])), dx2))
                    ep = b.unary(OP_EXP, ex_arg)
                    out_r = ep if abs(th_opt[0] - 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[0]), ep)
                    if abs(th_opt[3]) > 1e-5:
                        out_r = b.add(out_r, b.mul(b.const_f64(th_opt[3]), xr))
                    _consider(b.finish([out_r]), "gaussian_bump_1d")

            # 4d. All `4 x 4 = 16` 2-level compositions `a * outer(b * inner(c * x))` with generic multi-start scales:
            for out_nm, out_op, out_fn in unary_prims:
                for in_nm, in_op, in_fn in unary_prims:
                    if candidates_evaluated >= max_candidates:
                        break
                    for b_init, c_init in [(1.0, 1.0), (3.0, 1.0), (2.0, 2.0)]:
                        if candidates_evaluated >= max_candidates:
                            break

                        def _ev2(th, _of=out_fn, _if=in_fn):
                            return th[0] * _of(th[1] * _if(th[2] * x1))

                        th_opt, _ = _fit_damped_gauss_newton(
                            _ev2, np.array([1.0, b_init, c_init]), y_fit, n_iters=28
                        )
                        # Canonicalize even/odd sign ambiguity `cos(-b * tanh(-c * x)) == cos(b * tanh(c * x))`:
                        a_sc, b_sc, c_sc = float(th_opt[0]), float(th_opt[1]), float(th_opt[2])
                        if c_sc < 0.0 and in_op in (OP_SIN, OP_TANH):
                            c_sc = -c_sc
                            b_sc = -b_sc
                        if b_sc < 0.0 and out_op == OP_COS:
                            b_sc = -b_sc
                        elif b_sc < 0.0 and out_op in (OP_SIN, OP_TANH):
                            b_sc = -b_sc
                            a_sc = -a_sc
                        b = MathIRDAGBuilder(vnames)
                        xr = b.inp(0)
                        in_arg = xr if abs(c_sc - 1.0) < 1e-6 else b.mul(b.const_f64(c_sc), xr)
                        in_r = b.unary(in_op, in_arg)
                        out_arg = in_r if abs(b_sc - 1.0) < 1e-6 else b.mul(b.const_f64(b_sc), in_r)
                        out_r = b.unary(out_op, out_arg)
                        fin_r = out_r if abs(a_sc - 1.0) < 1e-6 else b.mul(b.const_f64(a_sc), out_r)
                        _consider(b.finish([fin_r]), f"comp2_{out_nm}_of_{in_nm}")

    # --- 2D Multivariate Discovery Path (`d_in == 2`: Bivariate Poly, Radial Invariant, & Separable) ---
    elif d_in == 2:
        x0, x1 = x_fit[:, 0], x_fit[:, 1]
        # 1. Sparse bivariate polynomials up to total degree 3 (`1, x0, x1, x0^2, x0*x1, x1^2, ...`):
        monoms: list[tuple[int, int]] = []
        for tot_d in range(0, 4):
            for i in range(tot_d, -1, -1):
                monoms.append((i, tot_d - i))
        cols = [(x0 ** i) * (x1 ** j) for i, j in monoms]
        d_mat = np.column_stack(cols)
        c_all, _, _, _ = np.linalg.lstsq(d_mat, y_fit, rcond=None)
        ord_idx = np.argsort(-np.abs(c_all))
        for k_keep in (1, 2, 3, 4, 6):
            keep = sorted(int(k) for k in ord_idx[:k_keep] if abs(c_all[k]) > 1e-4)
            if not keep:
                continue
            c_sub, _, _, _ = np.linalg.lstsq(d_mat[:, keep], y_fit, rcond=None)
            b = MathIRDAGBuilder(vnames)
            r0, r1 = b.inp(0), b.inp(1)
            acc = None
            for ci, ki in zip(c_sub, keep):
                pi_e, pj_e = monoms[ki]
                if abs(ci) <= 1e-5:
                    continue
                factors: list[int] = []
                if abs(ci - 1.0) > 1e-6 or (pi_e == 0 and pj_e == 0):
                    factors.append(b.const_f64(float(ci)))
                for _ in range(pi_e):
                    factors.append(r0)
                for _ in range(pj_e):
                    factors.append(r1)
                t_r = factors[0]
                for fr in factors[1:]:
                    t_r = b.mul(t_r, fr)
                acc = t_r if acc is None else b.add(acc, t_r)
            if acc is not None:
                _consider(b.finish([acc]), f"bivar_poly_k{k_keep}")

        if grammar == "transcendental_full" and candidates_evaluated < max_candidates:
            # 2. Radial Invariant Probe `g(x0^2 + x1^2)` (`SO(2)` symmetry reduction!):
            r2_fit = x0 * x0 + x1 * x1
            for nm, op_id, np_fn in [
                ("exp", OP_EXP, lambda z: np.exp(np.clip(z, -30.0, 30.0))),
                ("sin", OP_SIN, np.sin),
                ("cos", OP_COS, np.cos),
                ("tanh", OP_TANH, np.tanh),
            ]:
                for s_init in (-1.0, 1.0, -2.0, 2.0):
                    if candidates_evaluated >= max_candidates:
                        break

                    def _ev_rad(th, _fn=np_fn):
                        return th[0] * _fn(th[1] * r2_fit)

                    th_opt, _ = _fit_damped_gauss_newton(_ev_rad, np.array([1.0, s_init]), y_fit, n_iters=24)
                    b = MathIRDAGBuilder(vnames)
                    u0, u1 = b.inp(0), b.inp(1)
                    r2_reg = b.add(b.mul(u0, u0), b.mul(u1, u1))
                    arg = r2_reg if abs(th_opt[1] - 1.0) < 1e-6 else (b.neg(r2_reg) if abs(th_opt[1] + 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[1]), r2_reg))
                    fn_r = b.unary(op_id, arg)
                    out_r = fn_r if abs(th_opt[0] - 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[0]), fn_r)
                    _consider(b.finish([out_r]), f"radial_so2_{nm}")

            # 3. Multiplicative & Additive Separable Probes `a * f1(w0 * x0) * f2(w1 * x1)`:
            prims_2d = [("sin", OP_SIN, np.sin), ("cos", OP_COS, np.cos), ("tanh", OP_TANH, np.tanh), ("exp", OP_EXP, lambda z: np.exp(np.clip(z, -20.0, 20.0)))]
            for n1, op1, fn1 in prims_2d:
                for n2, op2, fn2 in prims_2d:
                    if candidates_evaluated >= max_candidates:
                        break

                    def _ev_sep(th, _f1=fn1, _f2=fn2):
                        return th[0] * _f1(th[1] * x0) * _f2(th[2] * x1)

                    th_opt, _ = _fit_damped_gauss_newton(_ev_sep, np.array([1.0, 1.0, 1.0]), y_fit, n_iters=24)
                    b = MathIRDAGBuilder(vnames)
                    u0, u1 = b.inp(0), b.inp(1)
                    a0 = u0 if abs(th_opt[1] - 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[1]), u0)
                    a1 = u1 if abs(th_opt[2] - 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[2]), u1)
                    prod = b.mul(b.unary(op1, a0), b.unary(op2, a1))
                    out_r = prod if abs(th_opt[0] - 1.0) < 1e-6 else b.mul(b.const_f64(th_opt[0]), prod)
                    _consider(b.finish([out_r]), f"separable_mul_{n1}_{n2}")

    return {
        "selected_program": best_prog,
        "selected_family": best_family,
        "selected_wcrd_bytes": len(best_wcrd),
        "selected_wmdl_stats": best_wmdl,
        "null_wmdl_bytes": null_wmdl["total_twopart_bytes"],
        "compression_gain_vs_null_bytes": null_wmdl["total_twopart_bytes"] - best_wmdl["total_twopart_bytes"],
        "candidates_evaluated": candidates_evaluated,
        "max_candidates_budget": max_candidates,
        "grammar": grammar,
        "trace_summary": candidate_trace[:12] + (candidate_trace[-4:] if len(candidate_trace) > 12 else []),
    }
