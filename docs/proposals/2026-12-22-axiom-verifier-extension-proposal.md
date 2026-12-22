# Sibling Repository Change Proposal: Native Exact-Integer Centering, Suffix-Sum, and Quotient Certificates in `axiom`

**Date:** 2026-12-22  
**Status:** **PROPOSAL ONLY — NO SIBLING WRITES PERFORMED** (`../axiom` kept read-only at `69c6c0babffbf363ed2ea2db13217552e8ac08f8`)  
**Companion `llmopt` Boundary:** `llmopt/weightspace/phase_ad7_verifier_boundary_and_axiom.py` (`schema_version = "llmopt.verifier_boundary.v1"`)

---

## 1. Current Read-Only `axiom_sym` Scope vs Unsupported Batch Operations

At `axiom` `69c6c0ba`, `axiom_sym` (Interface Version `11`) provides exact symbolic polynomial/expression canonicalization and scalar identity checking (`verify_equivalence`). In `llmopt`:
- **Supported today (partial coverage):** Symbolic algebraic identities on bounded-variable formulas (e.g., symbolic two-way additive cancellation on small grids and scalar recurrence steps).
- **Unsupported natively in `axiom_sym` today (verified via `llmopt`'s independent full-object verifier):**
  1. Batch division-free `n²`-scaled 3D tensor double centering (`centering_cert`) over arbitrary-precision `ax::bigint` arrays;
  2. `O(d · n log n)` sorted suffix-sum ReLU hidden-mean compilation and equivalence checking (`affine_score_cert`);
  3. Full-grid `n × n × n` strict multiclass margin verification (`strict_margin_cert`) with anti-tie / anti-float schema enforcement;
  4. Matrix intertwining commutation `M · F_u == G_u · M` + step-cost domination checks (`quotient_update_cert`);
  5. Outward-rounded dyadic interval top-1 rival envelope certification (`answer_only_cert`).

---

## 2. Proposed C++23 Extension API (For Separate Authorized `axiom` PR)

Add header `include/axiom/verify/boundary_v1.hpp` and Python pybind11/nanobind entry point `axiom_sym.verify_boundary_v1(json_str)` consuming the exact language-neutral `llmopt.verifier_boundary.v1` JSON fixtures (`logs/research_2026_12_22ad/ad7_verifier_fixtures_v1.json`):

```cpp
namespace ax::verify {

struct VerdictV1 {
    bool ok;
    std::string cert_kind;
    std::string error_code;  // empty iff ok == true
};

// Strictly rejects booleans/floats/NaNs in integer fields and dispatches on cert_kind:
//   - "centering_cert"       -> ax::bigint division-free n^2 * S - n * R - n * C + G + zero-sum check
//   - "affine_score_cert"    -> O(d * n log n) sorted suffix-sum hidden sums + centered query parity
//   - "strict_margin_cert"   -> full n x n exact bigint margin > 0 + exact min_gap equality
//   - "quotient_update_cert" -> exact bigint M * F == G * M intertwining + c_quot < c_full
//   - "answer_only_cert"     -> interval lo <= hi soundness + winner_lo > max_{c != w} rival_hi
VerdictV1 verify_boundary_fixture_v1(std::string_view canonical_json);

}  // namespace ax::verify
```

---

## 3. Acceptance & Cross-Repo Parity Gate (When Authorized)

1. Replay all `5` valid fixtures and `12` invalid/corrupted mutations from `ad7_verifier_fixtures_v1.json` under `-O2` and `-fsanitize=address,undefined`, requiring bit-identical `(ok, error_code)` parity with `llmopt/weightspace/phase_ad7_verifier_boundary_and_axiom.py`.
2. Benchmark steady-state in-process `axiom_sym.verify_boundary_v1` latency (`< 50 µs` target for `n = 31, d = 64` suffix-sum + query certificate) so persistent in-process verification eliminates temporary C++ subprocess compilation overhead (`~210 ms`).
