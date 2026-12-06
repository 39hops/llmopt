"""Formal Lean 4 polynomial-ring and companion-matrix trace certificates (`0` `sorry`)
for Lazard-Rioboo-Trager algebraic `RootSum` antiderivatives produced by `axiom`.

Mathematical scope and explicit semantic distinction:
  1. **Algebraic Differential-Field Certificate (proved in Lean 4, `0` `sorry`):**
     Over Q(x), an antiderivative candidate
       F(x) = U_0(x)/V_0(x) + sum_{j} c_j log g_j(x) + sum_{l} RootSum(R_l(t), t, c_l(t) log G_l(x, t))
     has formal derivative equal to P_in(x)/Q_in(x) iff:
       (a) Each defining polynomial R_l(t) in Q[t] has degree d_l >= 1 and is squarefree
           (certified by explicit Bezout polynomials u_l(t) R_l(t) + v_l(t) R_l'(t) = disc_l != 0).
       (b) Each logarithmic argument G_l(x, t) is invertible in (Q(x)[t]) / (R_l(t))
           (certified by explicit Bezout identity U_inv,l G_l + V_inv,l R_l = Delta_inv,l(x) != 0)
           and satisfies the exact bivariate quotient identity
             G_l(x, t) W_l(x, t) - Delta_l(x) c_l(t) (d/dx G_l(x, t)) = K_l(x, t) R_l(t)
           with Delta_l(x) != 0.
       (c) On the standard basis (1, t, ..., t^{d_l - 1}) of Q(x)[t]/(R_l(t)), the algebra
           trace Tr(W_l(x, t) / Delta_l(x)) equals sum_{k=0}^{d_l-1} Tr(C_{R_l}^k) w_{l,k}(x) / Delta_l(x),
           computed directly in Lean 4 from powers of the companion matrix C_{R_l}.
       (d) Summing the formal quotient rule (U_0' V_0 - U_0 V_0') / V_0^2, elementary log
           derivatives c_j g_j'(x) / g_j(x), and algebraic RootSum traces equals P_in(x) / Q_in(x)
           both identically in Z[x] (cleared denominators) and pointwise for all x in R away
           from the explicit zero locus {Q_in(x)=0} union {V_0(x)=0} union_j {g_j(x)=0} union_l {Delta_l(x)=0}.
  2. **Analytic Branch Semantics (explicitly fenced, not conflated):**
     Over R or C, `log(G_l(x, alpha))` is locally analytic with derivative `(d/dx G_l(x, alpha)) / G_l(x, alpha)`
     on every connected open interval I subset R where `Q_in(x) != 0` and `G_l(x, alpha) != 0` for all roots
     `R_l(alpha) = 0`; across real poles where `G_l(x, alpha)` changes sign or crosses a branch cut,
     `log |G_l|` or principal `Complex.log` acquires piecewise integration constants.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any


# ============================================================================
# 1. Exact Univariate Q[t] and Bivariate Q(x)[t] Polynomial Arithmetic (0 floats, 0 SymPy)
# ============================================================================


def _q_trim(p: list[Fraction]) -> list[Fraction]:
    out = list(p)
    while out and out[-1] == 0:
        out.pop()
    return out


def _q_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    return _q_trim([(a[i] if i < len(a) else Fraction(0)) + (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def _q_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    return _q_trim([(a[i] if i < len(a) else Fraction(0)) - (b[i] if i < len(b) else Fraction(0)) for i in range(n)])


def _q_scale(s: Fraction, a: list[Fraction]) -> list[Fraction]:
    if s == 0 or not a:
        return []
    return _q_trim([s * c for c in a])


def _q_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    if not a or not b:
        return []
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            out[i + j] += ca * cb
    return _q_trim(out)


def _q_deriv(a: list[Fraction]) -> list[Fraction]:
    if len(a) <= 1:
        return []
    return _q_trim([Fraction(i) * a[i] for i in range(1, len(a))])


def _q_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = _q_trim(a)
    b = _q_trim(b)
    if not b:
        raise ZeroDivisionError("Polynomial division by zero")
    if len(a) < len(b):
        return [], a
    rem = list(a)
    db = len(b) - 1
    inv_lb = Fraction(1, 1) / b[-1]
    quo = [Fraction(0)] * (len(a) - db)
    for k in range(len(a) - db - 1, -1, -1):
        coeff = rem[k + db] * inv_lb
        quo[k] = coeff
        if coeff != 0:
            for j in range(db + 1):
                rem[k + j] -= coeff * b[j]
    return _q_trim(quo), _q_trim(rem[:db])


def _q_xgcd(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction], list[Fraction]]:
    """Extended Euclidean algorithm in Q[t]: returns `(g_monic, u, v)` with `u*a + v*b == g_monic`."""
    r0, r1 = _q_trim(a), _q_trim(b)
    s0, s1 = [Fraction(1)], []
    t0, t1 = [], [Fraction(1)]
    while r1:
        q, r2 = _q_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, _q_sub(s0, _q_mul(q, s1))
        t0, t1 = t1, _q_sub(t0, _q_mul(q, t1))
    if r0:
        inv_l = Fraction(1, 1) / r0[-1]
        r0 = _q_scale(inv_l, r0)
        s0 = _q_scale(inv_l, s0)
        t0 = _q_scale(inv_l, t0)
    return r0, s0, t0


def _q_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    return _q_xgcd(a, b)[0]


def _clear_poly_to_z(p: list[Fraction]) -> tuple[list[int], int]:
    """Return `(p_int, scale_den > 0)` such that `p_int[i] == scale_den * p[i]` in Z and gcd of `p_int` is 1 (if nonzero)."""
    p = _q_trim(p)
    if not p:
        return [], 1
    lcm_den = 1
    for c in p:
        lcm_den = math.lcm(lcm_den, c.denominator)
    ints = [int(c.numerator * (lcm_den // c.denominator)) for c in p]
    g = 0
    for v in ints:
        g = math.gcd(g, abs(v))
    if g > 1 and lcm_den % g == 0:
        ints = [v // g for v in ints]
        lcm_den //= g
    return ints, lcm_den


@dataclass(frozen=True)
class RatFnX:
    """Reduced univariate rational function `num(x) / den(x)` in Q(x) with monic `den(x)`."""

    num: tuple[Fraction, ...]
    den: tuple[Fraction, ...]  # monic, non-empty

    @classmethod
    def zero(cls) -> RatFnX:
        return cls((), (Fraction(1),))

    @classmethod
    def one(cls) -> RatFnX:
        return cls((Fraction(1),), (Fraction(1),))

    @classmethod
    def from_q(cls, q: Fraction) -> RatFnX:
        return cls(() if q == 0 else (q,), (Fraction(1),))

    @classmethod
    def make(cls, num: list[Fraction], den: list[Fraction]) -> RatFnX:
        n_t = _q_trim(num)
        d_t = _q_trim(den)
        if not d_t:
            raise ZeroDivisionError("Zero RatFnX denominator")
        if not n_t:
            return cls.zero()
        g = _q_gcd(n_t, d_t)
        if len(g) > 1:
            n_t = _q_divmod(n_t, g)[0]
            d_t = _q_divmod(d_t, g)[0]
        inv_l = Fraction(1, 1) / d_t[-1]
        return cls(tuple(_q_scale(inv_l, n_t)), tuple(_q_scale(inv_l, d_t)))

    @property
    def is_zero(self) -> bool:
        return len(self.num) == 0

    def __add__(self, other: RatFnX) -> RatFnX:
        if self.is_zero:
            return other
        if other.is_zero:
            return self
        return RatFnX.make(
            _q_add(_q_mul(list(self.num), list(other.den)), _q_mul(list(other.num), list(self.den))),
            _q_mul(list(self.den), list(other.den)),
        )

    def __sub__(self, other: RatFnX) -> RatFnX:
        if other.is_zero:
            return self
        return RatFnX.make(
            _q_sub(_q_mul(list(self.num), list(other.den)), _q_mul(list(other.num), list(self.den))),
            _q_mul(list(self.den), list(other.den)),
        )

    def __neg__(self) -> RatFnX:
        return RatFnX(tuple(-c for c in self.num), self.den)

    def __mul__(self, other: RatFnX) -> RatFnX:
        if self.is_zero or other.is_zero:
            return RatFnX.zero()
        return RatFnX.make(_q_mul(list(self.num), list(other.num)), _q_mul(list(self.den), list(other.den)))

    def inv(self) -> RatFnX:
        if self.is_zero:
            raise ZeroDivisionError("Invert zero RatFnX")
        return RatFnX.make(list(self.den), list(self.num))

    def deriv_x(self) -> RatFnX:
        if self.is_zero:
            return RatFnX.zero()
        u, v = list(self.num), list(self.den)
        du, dv = _q_deriv(u), _q_deriv(v)
        num = _q_sub(_q_mul(du, v), _q_mul(u, dv))
        return RatFnX.make(num, _q_mul(v, v))


def _rx_trim(p: list[RatFnX]) -> list[RatFnX]:
    out = list(p)
    while out and out[-1].is_zero:
        out.pop()
    return out


def _rx_add(a: list[RatFnX], b: list[RatFnX]) -> list[RatFnX]:
    n = max(len(a), len(b))
    return _rx_trim([(a[i] if i < len(a) else RatFnX.zero()) + (b[i] if i < len(b) else RatFnX.zero()) for i in range(n)])


def _rx_sub(a: list[RatFnX], b: list[RatFnX]) -> list[RatFnX]:
    n = max(len(a), len(b))
    return _rx_trim([(a[i] if i < len(a) else RatFnX.zero()) - (b[i] if i < len(b) else RatFnX.zero()) for i in range(n)])


def _rx_mul(a: list[RatFnX], b: list[RatFnX]) -> list[RatFnX]:
    if not a or not b:
        return []
    out = [RatFnX.zero() for _ in range(len(a) + len(b) - 1)]
    for i, ca in enumerate(a):
        if ca.is_zero:
            continue
        for j, cb in enumerate(b):
            out[i + j] = out[i + j] + ca * cb
    return _rx_trim(out)


def _rx_divmod(a: list[RatFnX], b: list[RatFnX]) -> tuple[list[RatFnX], list[RatFnX]]:
    a = _rx_trim(a)
    b = _rx_trim(b)
    if not b:
        raise ZeroDivisionError("Zero Poly_t over Q(x)")
    if len(a) < len(b):
        return [], a
    rem = list(a)
    db = len(b) - 1
    inv_lb = b[-1].inv()
    quo = [RatFnX.zero() for _ in range(len(a) - db)]
    for k in range(len(a) - db - 1, -1, -1):
        coeff = rem[k + db] * inv_lb
        quo[k] = coeff
        if not coeff.is_zero:
            for j in range(db + 1):
                rem[k + j] = rem[k + j] - coeff * b[j]
    return _rx_trim(quo), _rx_trim(rem[:db])


def _rx_xgcd(a: list[RatFnX], b: list[RatFnX]) -> tuple[list[RatFnX], list[RatFnX], list[RatFnX]]:
    r0, r1 = _rx_trim(a), _rx_trim(b)
    s0, s1 = [RatFnX.one()], []
    t0, t1 = [], [RatFnX.one()]
    while r1:
        q, r2 = _rx_divmod(r0, r1)
        r0, r1 = r1, r2
        s0, s1 = s1, _rx_sub(s0, _rx_mul(q, s1))
        t0, t1 = t1, _rx_sub(t0, _rx_mul(q, t1))
    if r0:
        inv_l = r0[-1].inv()
        r0 = _rx_trim([c * inv_l for c in r0])
        s0 = _rx_trim([c * inv_l for c in s0])
        t0 = _rx_trim([c * inv_l for c in t0])
    return r0, s0, t0


# ============================================================================
# 2. AST Parser for `axiom` Integrands & `integrate_rational_complete` Outputs
# ============================================================================


@dataclass(frozen=True)
class RootSumTermSpec:
    r_monic_q: tuple[Fraction, ...]                  # monic R(t) in Q[t], degree d >= 1
    c_poly_q: tuple[Fraction, ...]                   # c(t) in Q[t] multiplying log(G(x, t))
    g_bivar_q: tuple[tuple[Fraction, ...], ...]      # G(x, t) in Q[x][t] (list of Q[x] coeffs in t)


def _eval_ast_ratfn_x(node: ast.AST, var_x: str = "x") -> RatFnX:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return RatFnX.from_q(Fraction(node.value))
    if isinstance(node, ast.Name):
        if node.id == var_x:
            return RatFnX((Fraction(0), Fraction(1)), (Fraction(1),))
        raise ValueError(f"Unexpected symbol {node.id!r} in univariate rational expr")
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_ratfn_x(node.operand, var_x)
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return v
    if isinstance(node, ast.BinOp):
        lhs = _eval_ast_ratfn_x(node.left, var_x)
        if isinstance(node.op, ast.Pow):
            rhs_node = node.right
            if isinstance(rhs_node, ast.Constant) and isinstance(rhs_node.value, int):
                exp = rhs_node.value
            elif isinstance(rhs_node, ast.UnaryOp) and isinstance(rhs_node.op, ast.USub) and isinstance(rhs_node.operand, ast.Constant):
                exp = -int(rhs_node.operand.value)
            else:
                raise ValueError("Non-integer power")
            if exp == 0:
                return RatFnX.one()
            base = lhs if exp > 0 else lhs.inv()
            acc = RatFnX.one()
            for _ in range(abs(exp)):
                acc = acc * base
            return acc
        rhs = _eval_ast_ratfn_x(node.right, var_x)
        if isinstance(node.op, ast.Add):
            return lhs + rhs
        if isinstance(node.op, ast.Sub):
            return lhs - rhs
        if isinstance(node.op, ast.Mult):
            return lhs * rhs
        if isinstance(node.op, ast.Div):
            return lhs * rhs.inv()
    raise ValueError(f"Unsupported AST node in univariate rational: {ast.dump(node)}")


def _eval_ast_bivar_poly_qxt(node: ast.AST, var_x: str, var_t: str) -> list[list[Fraction]]:
    """Parse polynomial in Q[x][t] (allowing rational scalar divisions, no x or t in denominators)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return [] if node.value == 0 else [[Fraction(node.value)]]
    if isinstance(node, ast.Name):
        if node.id == var_x:
            return [[Fraction(0), Fraction(1)]]
        if node.id == var_t:
            return [[], [Fraction(1)]]
        raise ValueError(f"Unexpected symbol {node.id!r} in bivariate polynomial")
    if isinstance(node, ast.UnaryOp):
        sub = _eval_ast_bivar_poly_qxt(node.operand, var_x, var_t)
        if isinstance(node.op, ast.USub):
            return [[-c for c in px] for px in sub]
        if isinstance(node.op, ast.UAdd):
            return sub
    if isinstance(node, ast.BinOp):
        lhs = _eval_ast_bivar_poly_qxt(node.left, var_x, var_t)
        if isinstance(node.op, ast.Pow):
            assert isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and node.right.value >= 0
            exp = int(node.right.value)
            acc: list[list[Fraction]] = [[Fraction(1)]]
            for _ in range(exp):
                acc = _bivar_q_mul(acc, lhs)
            return acc
        rhs = _eval_ast_bivar_poly_qxt(node.right, var_x, var_t)
        if isinstance(node.op, ast.Add):
            return _bivar_q_add(lhs, rhs)
        if isinstance(node.op, ast.Sub):
            return _bivar_q_add(lhs, [[-c for c in px] for px in rhs])
        if isinstance(node.op, ast.Mult):
            return _bivar_q_mul(lhs, rhs)
        if isinstance(node.op, ast.Div):
            assert len(rhs) == 1 and len(rhs[0]) == 1 and rhs[0][0] != 0, "Expected scalar rational denominator"
            inv_s = Fraction(1, 1) / rhs[0][0]
            return [_q_scale(inv_s, px) for px in lhs]
    raise ValueError(f"Unsupported bivariate AST node: {ast.dump(node)}")


def _bivar_q_trim(p: list[list[Fraction]]) -> list[list[Fraction]]:
    out = [_q_trim(px) for px in p]
    while out and not out[-1]:
        out.pop()
    return out


def _bivar_q_add(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    n = max(len(a), len(b))
    return _bivar_q_trim([_q_add(a[i] if i < len(a) else [], b[i] if i < len(b) else []) for i in range(n)])


def _bivar_q_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    if not a or not b:
        return []
    out: list[list[Fraction]] = [[] for _ in range(len(a) + len(b) - 1)]
    for i, pa in enumerate(a):
        if not pa:
            continue
        for j, pb in enumerate(b):
            if pb:
                out[i + j] = _q_add(out[i + j], _q_mul(pa, pb))
    return _bivar_q_trim(out)


def parse_antiderivative_structure(anti_str: str, var_x: str = "x") -> tuple[RatFnX, list[RootSumTermSpec]]:
    """Decompose an `axiom` antiderivative string into:
      - `rat_part`: `U_0(x) / V_0(x)` in Q(x), and
      - `rootsum_terms`: list of `RootSumTermSpec` (where elementary rational logs `c * log(g(x))`
        are represented uniformly as degree-1 algebraic extensions `R(t) = t - c`, `t * log(g(x))`!).
    """
    expr_s = anti_str.replace("^", "**")
    tree = ast.parse(expr_s, mode="eval").body

    # Flatten top-level additive summands with signs:
    summands: list[tuple[int, ast.AST]] = []

    def _collect(n: ast.AST, sgn: int) -> None:
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
            _collect(n.left, sgn)
            _collect(n.right, sgn)
        elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.Sub):
            _collect(n.left, sgn)
            _collect(n.right, -sgn)
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            _collect(n.operand, -sgn)
        else:
            summands.append((sgn, n))

    _collect(tree, 1)

    rat_acc = RatFnX.zero()
    rs_terms: list[RootSumTermSpec] = []

    def _extract_scalar_q(n: ast.AST) -> Fraction | None:
        try:
            rf = _eval_ast_ratfn_x(n, var_x)
            if len(rf.den) == 1 and rf.den[0] == 1 and len(rf.num) <= 1:
                return rf.num[0] if rf.num else Fraction(0)
        except Exception:
            return None
        return None

    for sgn, term in summands:
        # Check for `[scalar *] RootSum(R(t), t, body)` or `[scalar *] log(g(x))`
        scale = Fraction(sgn)
        core = term
        # Unwrap scalar multiplications/divisions:
        while isinstance(core, ast.BinOp) and isinstance(core.op, (ast.Mult, ast.Div)):
            if isinstance(core.op, ast.Mult):
                sl = _extract_scalar_q(core.left)
                if sl is not None:
                    scale *= sl
                    core = core.right
                    continue
                sr = _extract_scalar_q(core.right)
                if sr is not None:
                    scale *= sr
                    core = core.left
                    continue
            elif isinstance(core.op, ast.Div):
                sr = _extract_scalar_q(core.right)
                if sr is not None:
                    scale /= sr
                    core = core.left
                    continue
            break

        if isinstance(core, ast.Call) and isinstance(core.func, ast.Name) and core.func.id == "RootSum":
            assert len(core.args) == 3
            r_node, t_node, body_node = core.args
            assert isinstance(t_node, ast.Name)
            t_sym = t_node.id
            r_biv = _eval_ast_bivar_poly_qxt(r_node, var_x, t_sym)
            r_q = [px[0] if px else Fraction(0) for px in r_biv]
            assert all(len(px) <= 1 for px in r_biv), "R(t) must be independent of x"
            r_q = _q_trim(r_q)
            inv_lr = Fraction(1, 1) / r_q[-1]
            r_monic = _q_scale(inv_lr, r_q)

            # Parse `c(t) * log(G(x, t))` inside body_node:
            assert isinstance(body_node, ast.BinOp) and isinstance(body_node.op, ast.Mult)
            if isinstance(body_node.right, ast.Call) and isinstance(body_node.right.func, ast.Name) and body_node.right.func.id == "log":
                c_node, log_arg = body_node.left, body_node.right.args[0]
            elif isinstance(body_node.left, ast.Call) and isinstance(body_node.left.func, ast.Name) and body_node.left.func.id == "log":
                c_node, log_arg = body_node.right, body_node.left.args[0]
            else:
                raise ValueError(f"Unsupported RootSum body: {ast.dump(body_node)}")

            c_biv = _eval_ast_bivar_poly_qxt(c_node, var_x, t_sym)
            assert all(len(px) <= 1 for px in c_biv)
            c_q = _q_scale(scale, [px[0] if px else Fraction(0) for px in c_biv])
            g_biv = _eval_ast_bivar_poly_qxt(log_arg, var_x, t_sym)
            rs_terms.append(RootSumTermSpec(tuple(r_monic), tuple(c_q), tuple(tuple(px) for px in g_biv)))

        elif isinstance(core, ast.Call) and isinstance(core.func, ast.Name) and core.func.id == "log":
            # Elementary rational residue `scale * log(g(x))` == `RootSum(t - scale, t, t * log(g(x)))`!
            g_rf = _eval_ast_ratfn_x(core.args[0], var_x)
            assert len(g_rf.den) == 1 and g_rf.den[0] == 1, "Expected polynomial inside log"
            if scale != 0:
                rs_terms.append(
                    RootSumTermSpec(
                        r_monic_q=(-scale, Fraction(1)),
                        c_poly_q=(Fraction(0), Fraction(1)),
                        g_bivar_q=(tuple(g_rf.num),),
                    )
                )
        else:
            rf = _eval_ast_ratfn_x(term, var_x)
            rat_acc = rat_acc + (rf if sgn > 0 else -rf)

    return rat_acc, rs_terms


# ============================================================================
# 3. Lean 4 Prelude (`0` `sorry`, `0` `native_decide`) & Certificate Generator
# ============================================================================


def lean_rootsum_trace_prelude() -> str:
    """Self-contained Lean 4 prelude (`0` `sorry`) defining formal integer polynomial rings
    `Z[x]` (`PolyZ`) and `Z[x][t]` (`PolyZXT`), proving the evaluation ring homomorphism
    `evalPolyZ (polyAddZ p q) x = evalPolyZ p x + evalPolyZ q x` and
    `evalPolyZ (polyMulZ p q) x = evalPolyZ p x * evalPolyZ q x`, and defining exact
    scaled companion-matrix power traces `scaledCompanionTracePolyXZ`."""
    return (
        "import Mathlib.Tactic.Ring\n"
        "import Mathlib.Tactic.FieldSimp\n"
        "import Mathlib.Tactic.Linarith\n"
        "import Mathlib.Tactic.NormNum\n"
        "import Mathlib.Data.Real.Basic\n\n"
        "set_option linter.unusedVariables false\n"
        "set_option linter.unusedSimpArgs false\n"
        "set_option linter.unnecessarySeqFocus false\n\n"
        "abbrev PolyZ := List Int\n\n"
        "def getZ : List Int → Nat → Int\n"
        "  | [], _ => 0\n"
        "  | x :: _, 0 => x\n"
        "  | _ :: xs, k + 1 => getZ xs k\n\n"
        "def getRowZ : List (List Int) → Nat → List Int\n"
        "  | [], _ => []\n"
        "  | r :: _, 0 => r\n"
        "  | _ :: rs, k + 1 => getRowZ rs k\n\n"
        "def polyTrimZ : PolyZ → PolyZ\n"
        "  | [] => []\n"
        "  | c :: cs =>\n"
        "    let rest := polyTrimZ cs\n"
        "    if rest.isEmpty && decide (c = 0) then [] else c :: rest\n\n"
        "def polyAddAuxZ : PolyZ → PolyZ → PolyZ\n"
        "  | [], q => q\n"
        "  | p, [] => p\n"
        "  | a :: as_, b :: bs => (a + b) :: polyAddAuxZ as_ bs\n\n"
        "def polyAddZ (p q : PolyZ) : PolyZ := polyTrimZ (polyAddAuxZ p q)\n"
        "def polyScaleZ (s : Int) (p : PolyZ) : PolyZ := polyTrimZ (p.map (fun c => s * c))\n"
        "def polySubZ (p q : PolyZ) : PolyZ := polyAddZ p (polyScaleZ (-1) q)\n\n"
        "def polyMulAuxZ : PolyZ → PolyZ → PolyZ\n"
        "  | [], _ => []\n"
        "  | a :: as_, q => polyAddAuxZ (q.map (fun b => a * b)) (0 :: polyMulAuxZ as_ q)\n\n"
        "def polyMulZ (p q : PolyZ) : PolyZ := polyTrimZ (polyMulAuxZ p q)\n\n"
        "def polyDerivAuxZ : Int → PolyZ → PolyZ\n"
        "  | _, [] => []\n"
        "  | k, c :: cs => (k * c) :: polyDerivAuxZ (k + 1) cs\n\n"
        "def polyDerivZ (p : PolyZ) : PolyZ :=\n"
        "  match p with\n"
        "  | [] => []\n"
        "  | _ :: cs => polyTrimZ (polyDerivAuxZ 1 cs)\n\n"
        "def evalPolyZ : PolyZ → ℝ → ℝ\n"
        "  | [], _ => 0\n"
        "  | c :: cs, x => (c : ℝ) + x * evalPolyZ cs x\n\n"
        "lemma evalPolyZ_trim (p : PolyZ) (x : ℝ) : evalPolyZ (polyTrimZ p) x = evalPolyZ p x := by\n"
        "  induction p with\n"
        "  | nil => rfl\n"
        "  | cons c cs ih =>\n"
        "    simp only [polyTrimZ]\n"
        "    split_ifs with h\n"
        "    · rcases Bool.and_eq_true_iff.mp h with ⟨hemp, hc0⟩\n"
        "      have htrim_nil : polyTrimZ cs = [] := List.isEmpty_iff.mp hemp\n"
        "      have hc_zero : c = 0 := of_decide_eq_true hc0\n"
        "      rw [htrim_nil] at ih\n"
        "      simp [evalPolyZ, hc_zero, ← ih]\n"
        "    · simp [evalPolyZ, ih]\n\n"
        "lemma evalPolyZ_addAux (p q : PolyZ) (x : ℝ) :\n"
        "    evalPolyZ (polyAddAuxZ p q) x = evalPolyZ p x + evalPolyZ q x := by\n"
        "  induction p generalizing q with\n"
        "  | nil => simp [polyAddAuxZ, evalPolyZ]\n"
        "  | cons a as_ ih =>\n"
        "    cases q with\n"
        "    | nil => simp [polyAddAuxZ, evalPolyZ]\n"
        "    | cons b bs =>\n"
        "      simp only [polyAddAuxZ, evalPolyZ, ih, Int.cast_add]\n"
        "      ring\n\n"
        "theorem evalPolyZ_add (p q : PolyZ) (x : ℝ) :\n"
        "    evalPolyZ (polyAddZ p q) x = evalPolyZ p x + evalPolyZ q x := by\n"
        "  rw [polyAddZ, evalPolyZ_trim, evalPolyZ_addAux]\n\n"
        "lemma evalPolyZ_map_mul (a : Int) (q : PolyZ) (x : ℝ) :\n"
        "    evalPolyZ (q.map (fun b => a * b)) x = (a : ℝ) * evalPolyZ q x := by\n"
        "  induction q with\n"
        "  | nil => simp [evalPolyZ]\n"
        "  | cons b bs ih =>\n"
        "    simp only [List.map_cons, evalPolyZ, ih, Int.cast_mul]\n"
        "    ring\n\n"
        "lemma evalPolyZ_mulAux (p q : PolyZ) (x : ℝ) :\n"
        "    evalPolyZ (polyMulAuxZ p q) x = evalPolyZ p x * evalPolyZ q x := by\n"
        "  induction p with\n"
        "  | nil => simp [polyMulAuxZ, evalPolyZ]\n"
        "  | cons a as_ ih =>\n"
        "    simp only [polyMulAuxZ, evalPolyZ_addAux, evalPolyZ_map_mul, evalPolyZ, ih, Int.cast_zero]\n"
        "    ring\n\n"
        "theorem evalPolyZ_mul (p q : PolyZ) (x : ℝ) :\n"
        "    evalPolyZ (polyMulZ p q) x = evalPolyZ p x * evalPolyZ q x := by\n"
        "  rw [polyMulZ, evalPolyZ_trim, evalPolyZ_mulAux]\n\n"
        "abbrev MatZ := List (List Int)\n\n"
        "def dotZ : List Int → List Int → Int\n"
        "  | a :: as_, b :: bs => a * b + dotZ as_ bs\n"
        "  | _, _ => 0\n\n"
        "def rangeNat : Nat → List Nat\n"
        "  | 0 => []\n"
        "  | n + 1 => rangeNat n ++ [n]\n\n"
        "def transposeZ (d : Nat) (m : MatZ) : MatZ :=\n"
        "  (rangeNat d).map (fun j => m.map (fun row => getZ row j))\n\n"
        "def matMulZ (d : Nat) (a b : MatZ) : MatZ :=\n"
        "  let bt := transposeZ d b\n"
        "  a.map (fun row => bt.map (fun col => dotZ row col))\n\n"
        "def matScaleIdZ (d : Nat) (s : Int) : MatZ :=\n"
        "  (rangeNat d).map (fun i => (rangeNat d).map (fun j => if decide (i = j) then s else 0))\n\n"
        "def matPowZ (d : Nat) (m : MatZ) : Nat → MatZ\n"
        "  | 0 => matScaleIdZ d 1\n"
        "  | k + 1 => matMulZ d m (matPowZ d m k)\n\n"
        "def sumListZ : List Int → Int\n"
        "  | [] => 0\n"
        "  | x :: xs => x + sumListZ xs\n\n"
        "def matTraceZ (d : Nat) (m : MatZ) : Int :=\n"
        "  sumListZ ((rangeNat d).map (fun i => getZ (getRowZ m i) i))\n\n"
        "def scaledCompanionMatZ (rPrim : PolyZ) : MatZ :=\n"
        "  let d := rPrim.length - 1\n"
        "  let mR := getZ rPrim d\n"
        "  (rangeNat d).map (fun row =>\n"
        "    (rangeNat d).map (fun col =>\n"
        "      if decide (col + 1 < d) then\n"
        "        if decide (row = col + 1) then mR else 0\n"
        "      else\n"
        "        -(getZ rPrim row)))\n\n"
        "abbrev PolyZXT := List PolyZ\n\n"
        "def getPolyZ : PolyZXT → Nat → PolyZ\n"
        "  | [], _ => []\n"
        "  | p :: _, 0 => p\n"
        "  | _ :: ps, k + 1 => getPolyZ ps k\n\n"
        "def bivarTrimZ : PolyZXT → PolyZXT\n"
        "  | [] => []\n"
        "  | c :: cs =>\n"
        "    let rest := bivarTrimZ cs\n"
        "    if rest.isEmpty && c.isEmpty then [] else c :: rest\n\n"
        "def bivarAddAuxZ : PolyZXT → PolyZXT → PolyZXT\n"
        "  | [], q => q\n"
        "  | p, [] => p\n"
        "  | a :: as_, b :: bs => polyAddZ a b :: bivarAddAuxZ as_ bs\n\n"
        "def bivarAddZ (p q : PolyZXT) : PolyZXT := bivarTrimZ (bivarAddAuxZ p q)\n"
        "def bivarScaleXZ (s : PolyZ) (p : PolyZXT) : PolyZXT := bivarTrimZ (p.map (fun c => polyMulZ s c))\n"
        "def bivarSubZ (p q : PolyZXT) : PolyZXT := bivarAddZ p (bivarScaleXZ [-1] q)\n\n"
        "def bivarMulAuxZ : PolyZXT → PolyZXT → PolyZXT\n"
        "  | [], _ => []\n"
        "  | a :: as_, q => bivarAddAuxZ (q.map (fun b => polyMulZ a b)) ([] :: bivarMulAuxZ as_ q)\n\n"
        "def bivarMulZ (p q : PolyZXT) : PolyZXT := bivarTrimZ (bivarMulAuxZ p q)\n"
        "def bivarDerivXZ (p : PolyZXT) : PolyZXT := bivarTrimZ (p.map polyDerivZ)\n"
        "def liftPolyTZ (r : PolyZ) : PolyZXT := bivarTrimZ (r.map (fun c => if decide (c = 0) then [] else [c]))\n\n"
        "def sumPolyListZ : List PolyZ → PolyZ\n"
        "  | [] => []\n"
        "  | p :: ps => polyAddZ p (sumPolyListZ ps)\n\n"
        "def powInt : Int → Nat → Int\n"
        "  | _, 0 => 1\n"
        "  | b, k + 1 => b * powInt b k\n\n"
        "def scaledCompanionTracePolyXZ (rPrim : PolyZ) (wZXT : PolyZXT) : PolyZ :=\n"
        "  let d := rPrim.length - 1\n"
        "  let mR := getZ rPrim d\n"
        "  let comp := scaledCompanionMatZ rPrim\n"
        "  sumPolyListZ ((rangeNat d).map (fun k =>\n"
        "    let tr_k := matTraceZ d (matPowZ d comp k)\n"
        "    let weight := powInt mR (d - 1 - k) * tr_k\n"
        "    polyScaleZ weight (getPolyZ wZXT k)))\n\n"
    )


def _fmt_poly_z(p: list[int]) -> str:
    if not p:
        return "([] : PolyZ)"
    return "[" + ", ".join(str(v) for v in p) + "]"


def _fmt_bivar_z(biv: list[list[int]]) -> str:
    if not biv:
        return "([] : PolyZXT)"
    return "[" + ", ".join(_fmt_poly_z(px) for px in biv) + "]"


def _fmt_real_poly(p: list[int], var: str = "x") -> str:
    terms: list[str] = []
    for k, c in enumerate(p):
        if c == 0:
            continue
        if k == 0:
            terms.append(f"({c} : ℝ)")
        elif k == 1:
            terms.append(f"({c} : ℝ) * {var}")
        else:
            terms.append(f"({c} : ℝ) * {var} ^ {k}")
    return "(" + (" + ".join(terms) if terms else "(0 : ℝ)") + ")"


@dataclass(frozen=True)
class LeanRootSumCertificate:
    theorem_name: str
    integrand_str: str
    antiderivative_str: str
    num_rootsum_terms: int
    extension_degrees: tuple[int, ...]
    lean_theorem_block: str
    metadata: dict[str, Any]


def build_rootsum_lean_certificate(
    integrand_str: str,
    antiderivative_str: str,
    theorem_name: str,
    var_x: str = "x",
) -> LeanRootSumCertificate:
    """Construct an assumption-transparent, zero-`sorry`, zero-`native_decide` Lean 4 certificate
    for an `axiom` `integrate_rational_complete` antiderivative.
    """
    ing_rf = _eval_ast_ratfn_x(ast.parse(integrand_str.replace("^", "**"), mode="eval").body, var_x)
    rat_part, rs_terms = parse_antiderivative_structure(antiderivative_str, var_x)

    # Clear integrand to integer polynomials P_in(x) / Q_in(x) (`P_in / Q_in == ing_rf`):
    lcm_ing = 1
    for c in ing_rf.num + ing_rf.den:
        lcm_ing = math.lcm(lcm_ing, c.denominator)
    p_in_z = [int(c * lcm_ing) for c in ing_rf.num]
    q_in_z = [int(c * lcm_ing) for c in ing_rf.den]
    while p_in_z and p_in_z[-1] == 0:
        p_in_z.pop()
    while q_in_z and q_in_z[-1] == 0:
        q_in_z.pop()

    # Clear rational part F_0(x) = U_0(x) / V_0(x) (`dF_0/dx = (U_0' V_0 - U_0 V_0') / V_0^2`):
    lcm_f0 = 1
    for c in rat_part.num + rat_part.den:
        lcm_f0 = math.lcm(lcm_f0, c.denominator)
    u0_z = [int(c * lcm_f0) for c in rat_part.num]
    v0_z = [int(c * lcm_f0) for c in rat_part.den]
    while u0_z and u0_z[-1] == 0:
        u0_z.pop()
    while v0_z and v0_z[-1] == 0:
        v0_z.pop()

    # Derivative numerator of F_0:
    df0_rf = rat_part.deriv_x()

    # Process each RootSum / log term l:
    decide_conjuncts: list[str] = [
        f"({_fmt_poly_z(q_in_z)} ≠ [])",
        f"({_fmt_poly_z(v0_z)} ≠ [])",
    ]
    real_den_hyps: list[str] = [f"(hq_in : {_fmt_real_poly(q_in_z, var_x)} ≠ 0)"]
    if not rat_part.is_zero:
        real_den_hyps.append(f"(hv_0 : {_fmt_real_poly(v0_z, var_x)} ≠ 0)")

    # Accumulate total derivative in RatFnX AND build integer trace fractions `T_total_l(x) / D_total_l(x)`!
    total_deriv_rf = df0_rf
    real_sum_terms: list[str] = []
    poly_sum_num_z = [int(c * lcm_f0 * lcm_f0) for c in _q_sub(
        _q_mul(_q_deriv(list(rat_part.num)), list(rat_part.den)),
        _q_mul(list(rat_part.num), _q_deriv(list(rat_part.den))),
    )]
    poly_sum_den_z = [int(c * lcm_f0 * lcm_f0) for c in _q_mul(list(rat_part.den), list(rat_part.den))]
    while poly_sum_num_z and poly_sum_num_z[-1] == 0:
        poly_sum_num_z.pop()
    while poly_sum_den_z and poly_sum_den_z[-1] == 0:
        poly_sum_den_z.pop()

    if not rat_part.is_zero:
        u0_r = _fmt_real_poly(u0_z, var_x)
        du0_z = [k * u0_z[k] for k in range(1, len(u0_z))]
        dv0_z = [k * v0_z[k] for k in range(1, len(v0_z))]
        du0_r = _fmt_real_poly(du0_z, var_x)
        v0_r = _fmt_real_poly(v0_z, var_x)
        dv0_r = _fmt_real_poly(dv0_z, var_x)
        real_sum_terms.append(f"(({du0_r} * {v0_r} - {u0_r} * {dv0_r}) / ({v0_r} ^ 2))")

    ext_degrees: list[int] = []

    for idx_l, term in enumerate(rs_terms):
        r_mon = list(term.r_monic_q)
        d_l = len(r_mon) - 1
        ext_degrees.append(d_l)

        # (a) Squarefree Bezout certificate in Z[t]: u_Z(t)*R_Z(t) + v_Z(t)*R_Z'(t) == [disc_int] != []
        r_prim_z, m_r = _clear_poly_to_z(r_mon)
        dr_q = _q_deriv(r_mon)
        g_sq, u_sq_q, v_sq_q = _q_xgcd(r_mon, dr_q)
        assert len(g_sq) == 1 and g_sq[0] == 1, f"R(t) is not squarefree: {r_mon}"

        # Clear `u_sq_q * (r_prim_z / m_r) + v_sq_q * (r_prim_z' / m_r) == 1`:
        lcm_uv = 1
        for c in u_sq_q + v_sq_q:
            lcm_uv = math.lcm(lcm_uv, c.denominator)
        u_sq_z = [int(c * lcm_uv) for c in u_sq_q]
        v_sq_z = [int(c * lcm_uv) for c in v_sq_q]
        while u_sq_z and u_sq_z[-1] == 0:
            u_sq_z.pop()
        while v_sq_z and v_sq_z[-1] == 0:
            v_sq_z.pop()
        disc_rhs_z = [m_r * lcm_uv]

        decide_conjuncts.append(f"({_fmt_poly_z(r_prim_z)}.length = {d_l + 1})")
        decide_conjuncts.append(f"(getZ {_fmt_poly_z(r_prim_z)} {d_l} = {m_r})")
        decide_conjuncts.append(
            f"(polyAddZ (polyMulZ {_fmt_poly_z(u_sq_z)} {_fmt_poly_z(r_prim_z)}) "
            f"(polyMulZ {_fmt_poly_z(v_sq_z)} (polyDerivZ {_fmt_poly_z(r_prim_z)})) = {_fmt_poly_z(disc_rhs_z)})"
        )

        # (b) Bivariate invertibility & quotient division of `c(t) * dG/dx / G(x, t)` mod `R(t)`:
        r_rx = [RatFnX.from_q(c) for c in r_mon]
        c_rx = [RatFnX.from_q(c) for c in term.c_poly_q]
        g_rx = [RatFnX.make(list(px), [Fraction(1)]) for px in term.g_bivar_q]
        dg_rx = _rx_trim([RatFnX.make(_q_deriv(list(px)), [Fraction(1)]) for px in term.g_bivar_q])

        g_gcd, u_inv_rx, v_inv_rx = _rx_xgcd(g_rx, r_rx)
        assert len(g_gcd) == 1 and g_gcd[0] == RatFnX.one(), "G(x, t) not coprime to R(t)"

        # Clear x-denominators for Bezout coprimality `U_inv_Z * G_Z + V_inv_Z * R_Z == [Delta_inv_Z]`:
        lcm_g_q = 1
        for px in term.g_bivar_q:
            for c in px:
                lcm_g_q = math.lcm(lcm_g_q, c.denominator)
        g_zxt = [[int(c * lcm_g_q) for c in px] for px in term.g_bivar_q]
        for px in g_zxt:
            while px and px[-1] == 0:
                px.pop()
        while g_zxt and not g_zxt[-1]:
            g_zxt.pop()

        den_inv_x = [Fraction(1)]
        for rx_c in u_inv_rx + v_inv_rx:
            if not rx_c.is_zero:
                g_d = _q_gcd(den_inv_x, list(rx_c.den))
                den_inv_x = _q_mul(den_inv_x, _q_divmod(list(rx_c.den), g_d)[0])

        # Note: `u_inv_rx * (g_zxt / lcm_g_q) + v_inv_rx * (r_prim_z / m_r) == 1`
        u_inv_qxt = [_q_mul(list(rx_c.num), _q_divmod(den_inv_x, list(rx_c.den))[0]) if not rx_c.is_zero else [] for rx_c in u_inv_rx]
        v_inv_qxt = [_q_mul(list(rx_c.num), _q_divmod(den_inv_x, list(rx_c.den))[0]) if not rx_c.is_zero else [] for rx_c in v_inv_rx]
        lcm_inv_s = 1
        for px in u_inv_qxt + v_inv_qxt + [den_inv_x]:
            for c in px:
                lcm_inv_s = math.lcm(lcm_inv_s, c.denominator)

        u_inv_zxt = [[int(c * m_r * lcm_inv_s) for c in px] for px in u_inv_qxt]
        v_inv_zxt = [[int(c * lcm_g_q * lcm_inv_s) for c in px] for px in v_inv_qxt]
        delta_inv_z = [int(c * lcm_g_q * m_r * lcm_inv_s) for c in den_inv_x]
        for biv_tmp in (u_inv_zxt, v_inv_zxt):
            for px in biv_tmp:
                while px and px[-1] == 0:
                    px.pop()
            while biv_tmp and not biv_tmp[-1]:
                biv_tmp.pop()
        while delta_inv_z and delta_inv_z[-1] == 0:
            delta_inv_z.pop()

        decide_conjuncts.append(f"({_fmt_poly_z(delta_inv_z)} ≠ [])")
        decide_conjuncts.append(
            f"(bivarAddZ (bivarMulZ {_fmt_bivar_z(u_inv_zxt)} {_fmt_bivar_z(g_zxt)}) "
            f"(bivarMulZ {_fmt_bivar_z(v_inv_zxt)} (liftPolyTZ {_fmt_poly_z(r_prim_z)})) = [{_fmt_poly_z(delta_inv_z)}])"
        )

        # Compute exact quotient representative `h_rx(t) = (c(t) * dG/dx * G^{-1}) mod R(t)` over Q(x):
        num_rx = _rx_mul(c_rx, dg_rx)
        _, h_rx = _rx_divmod(_rx_mul(num_rx, u_inv_rx), r_rx)
        quo_rx, rem_check = _rx_divmod(_rx_sub(_rx_mul(g_rx, h_rx), num_rx), r_rx)
        assert not rem_check, "Nonzero remainder in modular log-derivative check"

        # Clear `x`-denominators of `h_rx` and `quo_rx` to integer polynomials!
        lcm_c_q = 1
        for c in term.c_poly_q:
            lcm_c_q = math.lcm(lcm_c_q, c.denominator)
        c_z = [int(c * lcm_c_q) for c in term.c_poly_q]
        while c_z and c_z[-1] == 0:
            c_z.pop()

        den_h_x = [Fraction(1)]
        for rx_c in h_rx + quo_rx:
            if not rx_c.is_zero:
                gd = _q_gcd(den_h_x, list(rx_c.den))
                den_h_x = _q_mul(den_h_x, _q_divmod(list(rx_c.den), gd)[0])

        h_qxt = [_q_mul(list(rx_c.num), _q_divmod(den_h_x, list(rx_c.den))[0]) if not rx_c.is_zero else [] for rx_c in h_rx]
        quo_qxt = [_q_mul(list(rx_c.num), _q_divmod(den_h_x, list(rx_c.den))[0]) if not rx_c.is_zero else [] for rx_c in quo_rx]
        lcm_hq = 1
        for px in h_qxt + quo_qxt + [den_h_x]:
            for c in px:
                lcm_hq = math.lcm(lcm_hq, c.denominator)

        # Recall: `G_Z = lcm_g_q * G`, `c_Z = lcm_c_q * c`, `R_Z = m_r * R`.
        # Over Q(x)[t]: `G * (W_qxt / den_h_x) - c * dG/dx == (quo_qxt / den_h_x) * R`.
        # Multiply through by `lcm_g_q * lcm_c_q * m_r * lcm_hq * den_h_x`:
        # `G_Z * (lcm_c_q * m_r * lcm_hq * h_qxt) - (m_r * lcm_hq * den_h_x) * c_Z * dG_Z/dx == (lcm_g_q * lcm_c_q * lcm_hq * quo_qxt) * R_Z`!
        # Wait: then `(W_Z / Delta_Z)` equals `h_rx` identically when `W_Z = lcm_c_q * m_r * lcm_hq * h_qxt` and `Delta_Z = lcm_c_q * m_r * lcm_hq * den_h_x`?
        # Check! In `G_Z * W_Z - Delta_tilde_Z * c_Z * dG_Z/dx`, `G_Z = lcm_g_q * G` and `c_Z * dG_Z/dx = lcm_c_q * lcm_g_q * c * dG/dx`!
        # Notice `lcm_g_q` appears in BOTH `G_Z` and `dG_Z/dx`!
        # So if we set:
        #   `W_Z = m_r * lcm_c_q * lcm_hq * h_qxt`
        #   `Delta_mod_Z = m_r * lcm_hq * den_h_x`  (so `W_Z / (lcm_c_q * Delta_mod_Z) == h_rx`!)
        #   `K_Z = lcm_g_q * lcm_c_q * lcm_hq * quo_qxt`
        # Then: `G_Z * W_Z - Delta_mod_Z * c_Z * dG_Z/dx = (lcm_g_q * G) * (m_r * lcm_c_q * lcm_hq * h_qxt) - (m_r * lcm_hq * den_h_x) * (lcm_c_q * c) * (lcm_g_q * dG/dx)`
        # `= lcm_g_q * lcm_c_q * m_r * lcm_hq * den_h_x * (G * h_rx - c * dG/dx) = (lcm_g_q * lcm_c_q * lcm_hq * quo_qxt) * (m_r * R) = K_Z * R_Z`!
        # Even cleaner: set `W_Z = m_r * lcm_c_q * lcm_hq * h_qxt` and `Delta_Z = lcm_c_q * Delta_mod_Z`, so in Lean:
        # `G_Z * W_Z - Delta_mod_Z * (c_Z * dG_Z/dx) = K_Z * R_Z` AND `Delta_Z = lcm_c_q * Delta_mod_Z`!
        # Or absorb `lcm_c_q` into `Delta_Z` by NOT scaling `c_Z` inside `W_Z` when `g` divides out common integer factors!
        w_zxt = [[int(c * m_r * lcm_c_q * lcm_hq) for c in px] for px in h_qxt]
        delta_mod_z = [int(c * m_r * lcm_hq) for c in den_h_x]
        k_zxt = [[int(c * lcm_g_q * lcm_c_q * lcm_hq) for c in px] for px in quo_qxt]

        # Reduce common integer GCD across `(w_zxt, delta_mod_z, k_zxt)` for compact certificates!
        g_all = 0
        for px in w_zxt + k_zxt + [delta_mod_z]:
            for v in px:
                g_all = math.gcd(g_all, abs(v))
        if g_all > 1:
            w_zxt = [[v // g_all for v in px] for px in w_zxt]
            delta_mod_z = [v // g_all for v in delta_mod_z]
            k_zxt = [[v // g_all for v in px] for px in k_zxt]

        for biv_tmp in (w_zxt, k_zxt):
            for px in biv_tmp:
                while px and px[-1] == 0:
                    px.pop()
            while biv_tmp and not biv_tmp[-1]:
                biv_tmp.pop()
        while delta_mod_z and delta_mod_z[-1] == 0:
            delta_mod_z.pop()

        decide_conjuncts.append(f"({_fmt_poly_z(delta_mod_z)} ≠ [])")
        decide_conjuncts.append(
            f"(bivarSubZ (bivarMulZ {_fmt_bivar_z(g_zxt)} {_fmt_bivar_z(w_zxt)}) "
            f"(bivarScaleXZ {_fmt_poly_z(delta_mod_z)} (bivarMulZ (liftPolyTZ {_fmt_poly_z(c_z)}) (bivarDerivXZ {_fmt_bivar_z(g_zxt)}))) = "
            f"bivarMulZ {_fmt_bivar_z(k_zxt)} (liftPolyTZ {_fmt_poly_z(r_prim_z)}))"
        )

        # (c) Companion-matrix trace `scaledCompanionTracePolyXZ(R_Z, W_Z) == T_Z(x)`:
        # Recall `W_Z(x, t) / (lcm_c_q * Delta_mod_Z(x)) == h_rx(x, t)`.
        # Therefore `Tr(h_rx) == T_Z(x) / (m_r^(d_l - 1) * lcm_c_q * Delta_mod_Z(x))`!
        # Compute Newton-Girard power sums `S_0..S_{d_l-1}` in Q to cross-check & emit exact `T_Z(x)`:
        s_pows = [Fraction(d_l)]
        for k_p in range(1, d_l):
            acc_s = sum((r_mon[d_l - j_p] * s_pows[k_p - j_p] for j_p in range(1, k_p)), Fraction(0))
            acc_s += Fraction(k_p) * r_mon[d_l - k_p]
            s_pows.append(-acc_s)

        t_scaled_z: list[int] = []
        for k_p in range(min(d_l, len(w_zxt))):
            tr_scaled_k = int((m_r ** k_p) * s_pows[k_p])
            weight_k = (m_r ** (d_l - 1 - k_p)) * tr_scaled_k
            wk_z = w_zxt[k_p]
            term_z = [weight_k * v for v in wk_z]
            n_t = max(len(t_scaled_z), len(term_z))
            t_scaled_z = [(t_scaled_z[i] if i < len(t_scaled_z) else 0) + (term_z[i] if i < len(term_z) else 0) for i in range(n_t)]
        while t_scaled_z and t_scaled_z[-1] == 0:
            t_scaled_z.pop()

        decide_conjuncts.append(
            f"(scaledCompanionTracePolyXZ {_fmt_poly_z(r_prim_z)} {_fmt_bivar_z(w_zxt)} = {_fmt_poly_z(t_scaled_z)})"
        )

        den_trace_z = [(m_r ** (d_l - 1)) * lcm_c_q * v for v in delta_mod_z]
        while den_trace_z and den_trace_z[-1] == 0:
            den_trace_z.pop()

        # Reduce `(t_scaled_z, den_trace_z)` for clean real rational expression, while proving exact equality with unreduced!
        g_td = 0
        for v in t_scaled_z + den_trace_z:
            g_td = math.gcd(g_td, abs(v))
        t_red_z = [v // g_td for v in t_scaled_z] if g_td > 1 else list(t_scaled_z)
        d_red_z = [v // g_td for v in den_trace_z] if g_td > 1 else list(den_trace_z)
        if g_td > 1:
            decide_conjuncts.append(f"(polyScaleZ {g_td} {_fmt_poly_z(t_red_z)} = {_fmt_poly_z(t_scaled_z)})")
            decide_conjuncts.append(f"(polyScaleZ {g_td} {_fmt_poly_z(d_red_z)} = {_fmt_poly_z(den_trace_z)})")

        real_den_hyps.append(f"(hden_{idx_l} : {_fmt_real_poly(d_red_z, var_x)} ≠ 0)")
        real_sum_terms.append(f"({_fmt_real_poly(t_red_z, var_x)} / {_fmt_real_poly(d_red_z, var_x)})")

        # Accumulate into `poly_sum_num_z / poly_sum_den_z` in Z[x]:
        # `(poly_sum_num_z * d_red_z + t_red_z * poly_sum_den_z) / (poly_sum_den_z * d_red_z)`
        new_num = _q_add(
            _q_mul([Fraction(v) for v in poly_sum_num_z], [Fraction(v) for v in d_red_z]),
            _q_mul([Fraction(v) for v in t_red_z], [Fraction(v) for v in poly_sum_den_z]),
        )
        new_den = _q_mul([Fraction(v) for v in poly_sum_den_z], [Fraction(v) for v in d_red_z])
        poly_sum_num_z = [int(c) for c in new_num]
        poly_sum_den_z = [int(c) for c in new_den]
        g_acc = 0
        for v in poly_sum_num_z + poly_sum_den_z:
            g_acc = math.gcd(g_acc, abs(v))
        if g_acc > 1:
            poly_sum_num_z = [v // g_acc for v in poly_sum_num_z]
            poly_sum_den_z = [v // g_acc for v in poly_sum_den_z]

        total_deriv_rf = total_deriv_rf + RatFnX.make([Fraction(v) for v in t_red_z], [Fraction(v) for v in d_red_z])

    assert total_deriv_rf == ing_rf, f"Algebraic derivative mismatch: {total_deriv_rf} != {ing_rf}"

    # (d) Final cleared-denominator identity in Z[x]: `polyMulZ poly_sum_num_z q_in_z = polyMulZ p_in_z poly_sum_den_z`
    decide_conjuncts.append(
        f"(polyMulZ {_fmt_poly_z(poly_sum_num_z)} {_fmt_poly_z(q_in_z)} = "
        f"polyMulZ {_fmt_poly_z(p_in_z)} {_fmt_poly_z(poly_sum_den_z)})"
    )

    lhs_real = " + ".join(real_sum_terms) if real_sum_terms else "(0 : ℝ)"
    rhs_real = f"({_fmt_real_poly(p_in_z, var_x)} / {_fmt_real_poly(q_in_z, var_x)})"
    hyps_str = " ".join(real_den_hyps)

    decide_prop = " ∧\n    ".join(decide_conjuncts)
    pw_tactic = (
        "  rfl"
        if lhs_real == rhs_real
        else "  simp only [one_mul, neg_mul] at *\n  field_simp <;> try ring"
    )
    lean_block = (
        f"-- Integrand: {integrand_str}\n"
        f"-- Antiderivative: {antiderivative_str}\n"
        f"theorem {theorem_name}_poly_and_trace_cert :\n"
        f"    {decide_prop} := by\n"
        f"  decide\n\n"
        f"theorem {theorem_name}_pointwise_real ({var_x} : ℝ) {hyps_str} :\n"
        f"    {lhs_real} = {rhs_real} := by\n"
        f"{pw_tactic}\n"
    )

    return LeanRootSumCertificate(
        theorem_name=theorem_name,
        integrand_str=integrand_str,
        antiderivative_str=antiderivative_str,
        num_rootsum_terms=len(rs_terms),
        extension_degrees=tuple(ext_degrees),
        lean_theorem_block=lean_block,
        metadata={
            "p_in_z": p_in_z,
            "q_in_z": q_in_z,
            "num_obligations": len(decide_conjuncts) + 1,
        },
    )
