"""Phase AD Follow-Up 25b — Superseding `AD2.19-Q` Post-Freeze Evaluation: Separated Direct Timing
vs Horizon Projection, Discovered-vs-Supplied Synthesis, Live C++17 Storage, Captured Host Events
with Delayed `WL6` Arm, Blind Spanning Ranker (`WL_BLIND_SPAN_36`), and 5-Component + Zero-Delay
Recovery Scope.

Executes strictly under Commit-1 frozen receipt
`logs/research_2026_12_24ad_21q/phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze0.json`
with `0` removable `assert`s (`python -O` safe), `0` built-in `hash()`, and `0` `<user-home>/` paths.
"""

from __future__ import annotations

import collections
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time
from typing import Any

from llmopt.weightspace.phase_ad_followup24a_ad219q_prototype_and_generator_freeze import (
    FROZEN_PROTOCOL_OUT,
    _exogenous_signals,
    _require,
    canonical_behavior_key,
    execute_controller_step,
    generate_frozen_directed_graph_panel,
    generate_frozen_finite_machine_panel,
    generate_frozen_real_execution_trace_panel,
    minimal_teacher,
    simulate_stream_with_sync_and_checkpoints,
    synthesize_controller_plans,
    verify_controller_plan,
)
from llmopt.weightspace.phase_ad_followup24b_ad219q_evaluation_and_cpp_benchmarks import (
    evaluate_ranker_under_identical_budgets,
    instantiate_sealed_resetting_block_automata,
    reconstruct_exposed_dev_248_tasks,
)
from llmopt.weightspace.phase_ad_followup25a_ad219q_review_repairs_and_blind_span_freeze import (
    DEFAULT_OUT as FOLLOWUP25A_FREEZE_OUT,
    generate_blind_spanning_panel_36,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT
    / "logs"
    / "research_2026_12_24ad_21q"
    / "phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery0.json"
)


def nearest_rank_p95(vals: list[float]) -> float:
    """Explicit nearest-rank 95th percentile: sorted index `ceil(0.95 * N) - 1` (0-based).
    For `N = 21`: `ceil(19.95) - 1 = 19` (`20th` of `21`, `95.24%`).
    For `N = 11`: `ceil(10.45) - 1 = 10` (`11th` of `11`, sample max), whereas sorted index `9`
    was the `10th` of `11` (`90.91%`) order statistic.
    """
    _require(len(vals) > 0, "nearest_rank_p95 requires non-empty sample list")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(0.95 * len(s)) - 1))
    return s[idx]


# ==============================================================================
# 1. Separated Direct Measurement vs Projection, Live C++ Storage, & Stage Costs
# ==============================================================================


def _compile_and_time_separated_panel_cpp17(
    eval_items: list[dict[str, Any]],
    stream_len: int = 65536,
    direct_multi_queries: int = 64,
) -> dict[str, Any]:
    """Compile and run C++17 (`clang++ -O3`, `N = 21` timed repetitions after warmup) measuring:
      - `clang++ -O3` compilation wall time (ms),
      - live C++ storage bytes via `sizeof(array<int,4>)`, `sizeof(array<int,5>)`, and `sizeof(vector<...>)`,
      - 6 distinct steady-state arms (`N = 21` samples -> `s[10]` median, `s[19]` nearest-rank `p95`,
        plus `s[9]` of first `11` samples to document the historical `10/11 = 90.91%` order statistic):
          0. `ordinary_plain` (self-contained minimal DFA),
          1. `packed_prepacked_bus_supplied` (pre-packed byte bus already materialized),
          2. `packed_live_bitpack_from_host_vars` (packs 3 separate host bit arrays per step + table lookup!),
          3. `packed_live_bitpack_plus_rolling_digest8_guard` (packs host bits + updates 8-bit rolling digest!),
          4. `selected_local_bus_recomputed` (local teacher-bus producer buffer + selected plan),
          5. `direct_teacher_traversal` (traverses unreduced teacher `[Y, T0, T1, T2]` directly — explicitly
             relabeled from `24b`'s `run_fused` and kept distinct from 42-case `fused_producer_and_readout`!),
      - PLUS a **directly timed `Q_direct = 64`-query multi-stream run** (no arithmetic extrapolation!).
    """
    cpp_code = f"""
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <random>
#include <chrono>
#include <string>
#include <cstdint>
using namespace std;
using tick = chrono::steady_clock;
constexpr int L = {stream_len};
constexpr int Q_DIR = {direct_multi_queries};
static unsigned char x_in[L], bus_in[L], bit0_in[L], bit1_in[L], bit2_in[L], local_bus[L], exp_y[L], got_y[L];
static volatile uint64_t digest_sink = 0;

struct PlanSpec {{
  int kind;
  int bus_width;
  vector<int> idx;
  vector<array<int, 4>> table;
  vector<int> roots;
  vector<array<int, 5>> tree;
  vector<array<int, 4>> packed_table;
}};

__attribute__((noinline)) void run_ordinary_plain(const vector<array<int, 4>>& p, unsigned char* dst) {{
  int s = 0;
  for (int j = 0; j < L; ++j) {{
    const auto& r = p[s];
    dst[j] = static_cast<unsigned char>(r[0]);
    s = r[1 + x_in[j]];
  }}
}}

__attribute__((noinline)) void run_produce_bus(const vector<array<int, 5>>& teacher) {{
  int s = 0;
  for (int j = 0; j < L; ++j) {{
    local_bus[j] = static_cast<unsigned char>(teacher[s][4]);
    s = teacher[s][1 + x_in[j]];
  }}
}}

__attribute__((noinline)) void run_direct_teacher_traversal(const vector<array<int, 5>>& teacher) {{
  int s = 0;
  for (int j = 0; j < L; ++j) {{
    got_y[j] = static_cast<unsigned char>(teacher[s][0]);
    s = teacher[s][1 + x_in[j]];
  }}
}}

__attribute__((noinline)) void run_selected(const PlanSpec& p, const unsigned char* bsrc) {{
  int s = 0;
  if (p.kind == 0 && p.idx.empty()) {{
    for (int j = 0; j < L; ++j) {{
      const auto& r = p.table[s];
      got_y[j] = static_cast<unsigned char>(r[0]);
      s = r[1 + x_in[j]];
    }}
  }} else if (p.kind == 0) {{
    for (int j = 0; j < L; ++j) {{
      int k = s << static_cast<int>(p.idx.size());
      for (size_t pos = 0; pos < p.idx.size(); ++pos) {{
        k += ((bsrc[j] >> p.idx[pos]) & 1) << static_cast<int>(pos);
      }}
      const auto& r = p.table[k];
      got_y[j] = static_cast<unsigned char>(r[0]);
      s = r[1 + x_in[j]];
    }}
  }} else {{
    for (int j = 0; j < L; ++j) {{
      int node = p.roots[s];
      while (p.tree[node][0] >= 0) {{
        node = p.tree[node][1 + ((bsrc[j] >> p.tree[node][0]) & 1)];
      }}
      got_y[j] = static_cast<unsigned char>(p.tree[node][1]);
      s = p.tree[node][2 + x_in[j]];
    }}
  }}
}}

__attribute__((noinline)) void run_packed_prepacked(const PlanSpec& p, const unsigned char* bsrc) {{
  if (p.bus_width == 0) {{
    run_selected(p, bsrc);
    return;
  }}
  int s = 0;
  const int w = p.bus_width;
  for (int j = 0; j < L; ++j) {{
    const auto& r = p.packed_table[(s << w) | bsrc[j]];
    got_y[j] = static_cast<unsigned char>(r[0]);
    s = r[1 + x_in[j]];
  }}
}}

__attribute__((noinline)) void run_packed_live_bitpack(const PlanSpec& p) {{
  if (p.bus_width == 0) {{
    run_selected(p, bus_in);
    return;
  }}
  int s = 0;
  const int w = p.bus_width;
  for (int j = 0; j < L; ++j) {{
    unsigned int b = static_cast<unsigned int>(bit0_in[j])
                   | (static_cast<unsigned int>(bit1_in[j]) << 1)
                   | (static_cast<unsigned int>(bit2_in[j]) << 2);
    const auto& r = p.packed_table[(s << w) | b];
    got_y[j] = static_cast<unsigned char>(r[0]);
    s = r[1 + x_in[j]];
  }}
}}

__attribute__((noinline)) void run_packed_live_bitpack_guarded(const PlanSpec& p) {{
  if (p.bus_width == 0) {{
    run_selected(p, bus_in);
    return;
  }}
  int s = 0;
  const int w = p.bus_width;
  uint32_t acc = 0x5Au;
  for (int j = 0; j < L; ++j) {{
    unsigned int b = static_cast<unsigned int>(bit0_in[j])
                   | (static_cast<unsigned int>(bit1_in[j]) << 1)
                   | (static_cast<unsigned int>(bit2_in[j]) << 2);
    acc = ((acc * 131u) ^ (b + 17u)) & 0xFFu;
    const auto& r = p.packed_table[(s << w) | b];
    got_y[j] = static_cast<unsigned char>(r[0]);
    s = r[1 + x_in[j]];
  }}
  digest_sink ^= acc;
}}

int main() {{
  cout << "SIZEOF," << sizeof(array<int, 4>) << "," << sizeof(array<int, 5>) << ","
       << sizeof(vector<array<int, 4>>) << "\\n";
  string ident;
  int n, m;
  mt19937 rng(20261225);
  while (cin >> ident >> n >> m) {{
    vector<array<int, 5>> teacher(n);
    for (auto& r : teacher) for (int& v : r) cin >> v;
    vector<array<int, 4>> plain(m);
    for (auto& r : plain) for (int& v : r) cin >> v;
    PlanSpec ps{{}};
    int idx_len, tbl_len, roots_len, tree_len, pack_len;
    cin >> ps.kind >> ps.bus_width >> idx_len;
    ps.idx.resize(idx_len);
    for (int& v : ps.idx) cin >> v;
    cin >> tbl_len;
    ps.table.resize(tbl_len);
    for (auto& r : ps.table) for (int& v : r) cin >> v;
    cin >> roots_len;
    ps.roots.resize(roots_len);
    for (int& v : ps.roots) cin >> v;
    cin >> pack_len;
    ps.tree.resize(roots_len > 0 ? pack_len : 0);
    // Read tree_len then pack_len explicitly:
    tree_len = pack_len;
    ps.tree.resize(tree_len);
    for (auto& r : ps.tree) for (int& v : r) cin >> v;
    cin >> pack_len;
    ps.packed_table.resize(pack_len);
    for (auto& r : ps.packed_table) for (int& v : r) cin >> v;

    int s = 0;
    for (int j = 0; j < L; ++j) {{
      x_in[j] = static_cast<unsigned char>(rng() % 3);
      exp_y[j] = static_cast<unsigned char>(teacher[s][0]);
      unsigned char bb = static_cast<unsigned char>(teacher[s][4]);
      bus_in[j] = bb;
      bit0_in[j] = bb & 1u;
      bit1_in[j] = (bb >> 1) & 1u;
      bit2_in[j] = (bb >> 2) & 1u;
      s = teacher[s][1 + x_in[j]];
    }}

    vector<double> samp[6];
    for (int rep = 0; rep < 22; ++rep) {{
      for (int arm = 0; arm < 6; ++arm) {{
        int id = (rep + arm) % 6;
        auto t0 = tick::now();
        if (id == 0) run_ordinary_plain(plain, got_y);
        else if (id == 1) run_packed_prepacked(ps, bus_in);
        else if (id == 2) run_packed_live_bitpack(ps);
        else if (id == 3) run_packed_live_bitpack_guarded(ps);
        else if (id == 4) {{ run_produce_bus(teacher); run_selected(ps, local_bus); }}
        else run_direct_teacher_traversal(teacher);
        auto t1 = tick::now();
        for (int j = 0; j < L; ++j) if (got_y[j] != exp_y[j]) return 4;
        if (rep > 0) {{
          samp[id].push_back(chrono::duration<double, nano>(t1 - t0).count() / L);
        }}
      }}
    }}

    // Directly timed Q_DIR multi-query loops (no linear arithmetic extrapolation!):
    auto td0 = tick::now();
    for (int q = 0; q < Q_DIR; ++q) run_ordinary_plain(plain, got_y);
    auto td1 = tick::now();
    for (int q = 0; q < Q_DIR; ++q) run_packed_prepacked(ps, bus_in);
    auto td2 = tick::now();
    for (int q = 0; q < Q_DIR; ++q) run_packed_live_bitpack_guarded(ps);
    auto td3 = tick::now();

    double dir_ord_ms = chrono::duration<double, milli>(td1 - td0).count();
    double dir_pre_ms = chrono::duration<double, milli>(td2 - td1).count();
    double dir_grd_ms = chrono::duration<double, milli>(td3 - td2).count();

    vector<double> first11_plain(samp[0].begin(), samp[0].begin() + 11);
    sort(first11_plain.begin(), first11_plain.end());
    cout << "CASE," << ident << "," << first11_plain[9] << "," << first11_plain[10]
         << "," << dir_ord_ms << "," << dir_pre_ms << "," << dir_grd_ms;
    for (int id = 0; id < 6; ++id) {{
      sort(samp[id].begin(), samp[id].end());
      cout << "," << samp[id][10] << "," << samp[id][19];
    }}
    cout << "\\n";
  }}
  return 0;
}}
"""
    lines: list[str] = []
    for it in eval_items:
        T, Y, O, w = it["T"], it["Y"], it["O"], it["winner"]
        T_m, Y_m, _ = minimal_teacher(T, Y)
        lines.append(f"{it['ident']} {len(T)} {len(T_m)}")
        for s in range(len(T)):
            bus_byte = sum((O[j][s] & 1) << j for j in range(min(3, len(O))))
            lines.append(f"{Y[s]} {T[s][0]} {T[s][1]} {T[s][2]} {bus_byte}")
        for s in range(len(T_m)):
            lines.append(f"{Y_m[s]} {T_m[s][0]} {T_m[s][1]} {T_m[s][2]}")

        bus_w = min(3, len(O)) if (w["reads"] > 0 and len(O) <= 3) else 0
        packed_cells: list[tuple[int, int, int, int]] = []
        if bus_w > 0:
            for s_id in range(w["ids"]):
                for addr in range(1 << bus_w):
                    z = execute_controller_step(w, s_id, [(addr >> j) & 1 for j in range(len(O))])
                    packed_cells.append((z[0], z[1], z[2], z[3]) if z is not None else (0, 0, 0, 0))

        if w["kind"] == "table":
            idx, rows = w["plan"]
            lines.append(f"0 {bus_w} {len(idx)} " + " ".join(str(i) for i in idx))
            lines.append(str(len(rows)))
            for r in rows:
                rr = r if r is not None else (-1, -1, -1, -1)
                lines.append(f"{rr[0]} {rr[1]} {rr[2]} {rr[3]}")
            lines.append("0")
            lines.append("0")
        else:
            tree_nodes: list[tuple[int, int, int, int, int]] = []

            def _ser(nd: Any) -> int:
                my_i = len(tree_nodes)
                tree_nodes.append((0, 0, 0, 0, 0))
                if nd[0] == "out":
                    rv = nd[1]
                    tree_nodes[my_i] = (-1, rv[0], rv[1], rv[2], rv[3])
                else:
                    li = _ser(nd[2])
                    ri = _ser(nd[3])
                    tree_nodes[my_i] = (nd[1], li, ri, 0, 0)
                return my_i

            roots = [_ser(t) for t in w["plan"]]
            lines.append(f"1 {bus_w} 0")
            lines.append("0")
            lines.append(f"{len(roots)} " + " ".join(str(r) for r in roots))
            lines.append(str(len(tree_nodes)))
            for tn in tree_nodes:
                lines.append(f"{tn[0]} {tn[1]} {tn[2]} {tn[3]} {tn[4]}")

        lines.append(str(len(packed_cells)))
        for pc in packed_cells:
            lines.append(f"{pc[0]} {pc[1]} {pc[2]} {pc[3]}")

    with tempfile.TemporaryDirectory() as tmpd:
        sp = Path(tmpd) / "sep_bench.cpp"
        bp = Path(tmpd) / "sep_bench"
        sp.write_text(cpp_code, encoding="utf-8")
        tc0 = time.perf_counter_ns()
        subprocess.run(["clang++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(sp), "-o", str(bp)], check=True)
        compile_ms = (time.perf_counter_ns() - tc0) / 1e6
        proc = subprocess.run([str(bp)], input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)

    sizeof_info: dict[str, int] = {}
    cases_map: dict[str, dict[str, float]] = {}
    for row_str in proc.stdout.strip().splitlines():
        ps = row_str.split(",")
        if ps[0] == "SIZEOF":
            sizeof_info = {
                "sizeof_array_int_4_bytes": int(ps[1]),
                "sizeof_array_int_5_bytes": int(ps[2]),
                "sizeof_std_vector_header_bytes": int(ps[3]),
            }
        elif ps[0] == "CASE":
            ident = ps[1]
            cases_map[ident] = {
                "plain_first11_idx9_p90_9_ns": float(ps[2]),
                "plain_first11_idx10_p95_nearest_ns": float(ps[3]),
                "direct_Q64_ordinary_ms": float(ps[4]),
                "direct_Q64_packed_prepacked_ms": float(ps[5]),
                "direct_Q64_packed_live_bitpack_guarded_ms": float(ps[6]),
                "ordinary_plain_med_ns": float(ps[7]),
                "ordinary_plain_p95_ns": float(ps[8]),
                "packed_prepacked_med_ns": float(ps[9]),
                "packed_prepacked_p95_ns": float(ps[10]),
                "packed_live_bitpack_med_ns": float(ps[11]),
                "packed_live_bitpack_p95_ns": float(ps[12]),
                "packed_live_bitpack_guarded_med_ns": float(ps[13]),
                "packed_live_bitpack_guarded_p95_ns": float(ps[14]),
                "selected_local_bus_med_ns": float(ps[15]),
                "selected_local_bus_p95_ns": float(ps[16]),
                "direct_teacher_traversal_med_ns": float(ps[17]),
                "direct_teacher_traversal_p95_ns": float(ps[18]),
            }
    return {
        "cpp17_compilation_ms": round(compile_ms, 3),
        "live_cpp_sizeof": sizeof_info,
        "cases": cases_map,
    }


def evaluate_panel_with_separated_accounting(
    panel_name: str,
    tasks_list: list[dict[str, Any]],
    stream_len: int = 65536,
) -> dict[str, Any]:
    """Evaluate a panel separating:
      1. Discovered-signals synthesis (`_exogenous_signals(T)` actually consumed by synthesis!) vs
         Pre-supplied-`O` synthesis vs Plan verification vs `clang++ -O3` compilation,
      2. Hypothetical compact byte encoding (`4 B`/`8 B`) vs live C++ `std::array`/`std::vector` bytes,
      3. Directly timed `Q = 1` and `Q = 64` C++17 execution vs arithmetic projections at `Q = 100,000`,
         including exact break-even stream counts WITH and WITHOUT compile + live bit-packing + guard!
    """
    eval_items: list[dict[str, Any]] = []
    disc_only_ns = 0
    disc_synth_ns = 0
    supplied_synth_ns = 0
    verify_ns = 0

    bits_plain = 0
    bits_discovered_O = 0
    bits_supplied_O = 0

    hypothetical_compact_bytes = {"ordinary_plain": 0, "selected_plan": 0, "packed_full_bus": 0}
    live_cpp_payload_entries = {"ordinary_rows_int4": 0, "selected_table_rows_int4": 0, "selected_tree_nodes_int5": 0, "packed_rows_int4": 0}

    for t in tasks_list:
        T, Y, O_sup = t["T"], t["Y"], t["O"]

        # Arm A: Autonomous `_exogenous_signals(T)` discovery + synthesis CONSUMING discovered signals!
        td0 = time.perf_counter_ns()
        disc_pairs = _exogenous_signals(T)
        disc_only_ns += time.perf_counter_ns() - td0
        O_disc = [col for _, col in disc_pairs]

        tds0 = time.perf_counter_ns()
        syn_disc = synthesize_controller_plans(T, Y, O_disc, rent=8, price=6, ordering_policy="exact_full")
        disc_synth_ns += time.perf_counter_ns() - tds0
        w_disc = syn_disc["plans"]["winner"]
        _require(verify_controller_plan(T, Y, O_disc, w_disc, 8, 6).ok, "Discovered-O plan failed verification")
        bits_discovered_O += int(w_disc["bits"])

        # Arm B: Pre-supplied `O` synthesis (separate timing!):
        ts0 = time.perf_counter_ns()
        syn_sup = synthesize_controller_plans(T, Y, O_sup, rent=8, price=6, ordering_policy="exact_full")
        supplied_synth_ns += time.perf_counter_ns() - ts0
        w = syn_sup["plans"]["winner"]
        b = syn_sup["plans"]["internal"]

        tv0 = time.perf_counter_ns()
        ver = verify_controller_plan(T, Y, O_sup, w, 8, 6)
        verify_ns += time.perf_counter_ns() - tv0
        _require(ver.ok, f"Supplied-O plan failed verification: {ver.reason}")

        bits_plain += int(b["bits"])
        bits_supplied_O += int(w["bits"])

        hypothetical_compact_bytes["ordinary_plain"] += int(b["cells"]) * 4
        hypothetical_compact_bytes["selected_plan"] += int(w["cells"]) * (4 if w["kind"] == "table" else 8)
        bus_w = min(3, len(O_sup)) if (w["reads"] > 0 and len(O_sup) <= 3) else 0
        packed_rows = (w["ids"] * (1 << bus_w)) if bus_w > 0 else int(b["cells"])
        hypothetical_compact_bytes["packed_full_bus"] += packed_rows * 4

        live_cpp_payload_entries["ordinary_rows_int4"] += int(b["cells"])
        if w["kind"] == "table":
            live_cpp_payload_entries["selected_table_rows_int4"] += int(w["cells"])
        else:
            live_cpp_payload_entries["selected_tree_nodes_int5"] += int(w["cells"])
        live_cpp_payload_entries["packed_rows_int4"] += packed_rows

        eval_items.append({"ident": t["task_id"], "T": T, "Y": Y, "O": O_sup, "winner": w})

    cpp_res = _compile_and_time_separated_panel_cpp17(eval_items, stream_len=stream_len, direct_multi_queries=64)
    sz = cpp_res["live_cpp_sizeof"]
    cmap = cpp_res["cases"]
    n_tasks = len(eval_items)
    vec_hdr = sz["sizeof_std_vector_header_bytes"]

    live_cpp_bytes = {
        "sizeof_ metadata": sz,
        "ordinary_plain_payload_bytes": live_cpp_payload_entries["ordinary_rows_int4"] * sz["sizeof_array_int_4_bytes"],
        "ordinary_plain_with_vector_headers_bytes": (
            live_cpp_payload_entries["ordinary_rows_int4"] * sz["sizeof_array_int_4_bytes"] + n_tasks * vec_hdr
        ),
        "selected_plan_payload_bytes": (
            live_cpp_payload_entries["selected_table_rows_int4"] * sz["sizeof_array_int_4_bytes"]
            + live_cpp_payload_entries["selected_tree_nodes_int5"] * sz["sizeof_array_int_5_bytes"]
        ),
        "selected_plan_with_vector_headers_bytes": (
            live_cpp_payload_entries["selected_table_rows_int4"] * sz["sizeof_array_int_4_bytes"]
            + live_cpp_payload_entries["selected_tree_nodes_int5"] * sz["sizeof_array_int_5_bytes"]
            + n_tasks * 2 * vec_hdr
        ),
        "packed_full_bus_payload_bytes": live_cpp_payload_entries["packed_rows_int4"] * sz["sizeof_array_int_4_bytes"],
        "packed_full_bus_with_vector_headers_bytes": (
            live_cpp_payload_entries["packed_rows_int4"] * sz["sizeof_array_int_4_bytes"] + n_tasks * vec_hdr
        ),
    }

    disc_only_ms = disc_only_ns / 1e6
    disc_synth_ms = disc_synth_ns / 1e6
    sup_synth_ms = supplied_synth_ns / 1e6
    ver_ms = verify_ns / 1e6
    comp_ms = cpp_res["cpp17_compilation_ms"]

    # Per-stream (`Q = 1`) summed median execution times in ms:
    ord_1_ms = sum(cmap[it["ident"]]["ordinary_plain_med_ns"] * stream_len for it in eval_items) / 1e6
    pre_1_ms = sum(cmap[it["ident"]]["packed_prepacked_med_ns"] * stream_len for it in eval_items) / 1e6
    lbp_1_ms = sum(cmap[it["ident"]]["packed_live_bitpack_med_ns"] * stream_len for it in eval_items) / 1e6
    grd_1_ms = sum(cmap[it["ident"]]["packed_live_bitpack_guarded_med_ns"] * stream_len for it in eval_items) / 1e6
    loc_1_ms = sum(cmap[it["ident"]]["selected_local_bus_med_ns"] * stream_len for it in eval_items) / 1e6
    dtt_1_ms = sum(cmap[it["ident"]]["direct_teacher_traversal_med_ns"] * stream_len for it in eval_items) / 1e6

    def _breakeven(setup_total_ms: float, arm_per_q_ms: float) -> int | None:
        saving = ord_1_ms - arm_per_q_ms
        if saving <= 1e-9:
            return None
        return int(math.ceil(setup_total_ms / saving))

    setup_synth_plus_ver_ms = sup_synth_ms + ver_ms
    setup_full_with_compile_ms = sup_synth_ms + ver_ms + comp_ms

    return {
        "panel": panel_name,
        "task_count": n_tasks,
        "working_internal_bits": {
            "ordinary_plain_bits": bits_plain,
            "autonomous_discovered_signals_only_bits": bits_discovered_O,
            "pre_supplied_O_bits": bits_supplied_O,
        },
        "separated_stage_wall_times_ms": {
            "autonomous_exogenous_discovery_only_ms": round(disc_only_ms, 3),
            "autonomous_discovered_O_synthesis_ms": round(disc_synth_ms, 3),
            "pre_supplied_O_synthesis_ms": round(sup_synth_ms, 3),
            "plan_verification_ms": round(ver_ms, 3),
            "cpp17_clang_O3_compilation_ms": round(comp_ms, 3),
        },
        "hypothetical_compact_encoding_bytes": hypothetical_compact_bytes,
        "live_cpp17_memory_bytes": live_cpp_bytes,
        "directly_measured_single_stream_ns_per_step_N21": {
            "percentile_definition": "N=21 timed samples after warmup: median = sorted[10], nearest_rank_p95 = sorted[19] (ceil(0.95*21)-1 = 19)",
            "historical_N11_comparison_ordinary_plain": {
                "p95_of_first11_idx9_order_stat_90_9pct_ns": round(
                    nearest_rank_p95([cmap[it["ident"]]["plain_first11_idx9_p90_9_ns"] for it in eval_items]), 4
                ),
                "p95_of_first11_idx10_nearest_rank_p95_ns": round(
                    nearest_rank_p95([cmap[it["ident"]]["plain_first11_idx10_p95_nearest_ns"] for it in eval_items]), 4
                ),
            },
            "ordinary_plain_mean_med_ns": round(
                statistics.mean(cmap[it["ident"]]["ordinary_plain_med_ns"] for it in eval_items), 4
            ),
            "ordinary_plain_p95_ns": round(
                nearest_rank_p95([cmap[it["ident"]]["ordinary_plain_p95_ns"] for it in eval_items]), 4
            ),
            "packed_prepacked_mean_med_ns": round(
                statistics.mean(cmap[it["ident"]]["packed_prepacked_med_ns"] for it in eval_items), 4
            ),
            "packed_prepacked_p95_ns": round(
                nearest_rank_p95([cmap[it["ident"]]["packed_prepacked_p95_ns"] for it in eval_items]), 4
            ),
            "packed_live_bitpack_mean_med_ns": round(
                statistics.mean(cmap[it["ident"]]["packed_live_bitpack_med_ns"] for it in eval_items), 4
            ),
            "packed_live_bitpack_p95_ns": round(
                nearest_rank_p95([cmap[it["ident"]]["packed_live_bitpack_p95_ns"] for it in eval_items]), 4
            ),
            "packed_live_bitpack_plus_digest8_guard_mean_med_ns": round(
                statistics.mean(cmap[it["ident"]]["packed_live_bitpack_guarded_med_ns"] for it in eval_items), 4
            ),
            "packed_live_bitpack_plus_digest8_guard_p95_ns": round(
                nearest_rank_p95([cmap[it["ident"]]["packed_live_bitpack_guarded_p95_ns"] for it in eval_items]), 4
            ),
            "selected_local_bus_recomputed_mean_med_ns": round(
                statistics.mean(cmap[it["ident"]]["selected_local_bus_med_ns"] for it in eval_items), 4
            ),
            "direct_teacher_traversal_mean_med_ns": round(
                statistics.mean(cmap[it["ident"]]["direct_teacher_traversal_med_ns"] for it in eval_items), 4
            ),
        },
        "directly_timed_Q64_multi_query_execution_ms": {
            "ordinary_plain_Q64_exec_only_ms": round(
                sum(cmap[it["ident"]]["direct_Q64_ordinary_ms"] for it in eval_items), 3
            ),
            "packed_prepacked_Q64_exec_only_ms": round(
                sum(cmap[it["ident"]]["direct_Q64_packed_prepacked_ms"] for it in eval_items), 3
            ),
            "packed_live_bitpack_guarded_Q64_exec_only_ms": round(
                sum(cmap[it["ident"]]["direct_Q64_packed_live_bitpack_guarded_ms"] for it in eval_items), 3
            ),
            "packed_live_bitpack_guarded_Q64_with_synth_verify_compile_ms": round(
                setup_full_with_compile_ms
                + sum(cmap[it["ident"]]["direct_Q64_packed_live_bitpack_guarded_ms"] for it in eval_items),
                3,
            ),
        },
        "arithmetic_horizon_projections_from_single_stream_medians": {
            "explicit_label": "PROJECTED_NOT_DIRECTLY_TIMED_AT_Q100000",
            "per_query_panel_ms": {
                "ordinary_plain_ms": round(ord_1_ms, 4),
                "packed_prepacked_ms": round(pre_1_ms, 4),
                "packed_live_bitpack_ms": round(lbp_1_ms, 4),
                "packed_live_bitpack_guarded_ms": round(grd_1_ms, 4),
                "selected_local_bus_ms": round(loc_1_ms, 4),
                "direct_teacher_traversal_ms": round(dtt_1_ms, 4),
            },
            "implied_breakeven_streams_Q": {
                "prepacked_charging_synth_and_verify_only": _breakeven(setup_synth_plus_ver_ms, pre_1_ms),
                "prepacked_charging_synth_verify_and_compile": _breakeven(setup_full_with_compile_ms, pre_1_ms),
                "live_bitpack_charging_synth_verify_and_compile": _breakeven(setup_full_with_compile_ms, lbp_1_ms),
                "live_bitpack_plus_guard_charging_synth_verify_and_compile": _breakeven(
                    setup_full_with_compile_ms, grd_1_ms
                ),
            },
            "projected_Q100000_total_ms_with_compile": {
                "ordinary_self_contained_ms": round(100000 * ord_1_ms, 3),
                "packed_prepacked_with_synth_verify_compile_ms": round(
                    setup_full_with_compile_ms + 100000 * pre_1_ms, 3
                ),
                "packed_live_bitpack_with_synth_verify_compile_ms": round(
                    setup_full_with_compile_ms + 100000 * lbp_1_ms, 3
                ),
                "packed_live_bitpack_guarded_with_synth_verify_compile_ms": round(
                    setup_full_with_compile_ms + 100000 * grd_1_ms, 3
                ),
                "selected_local_bus_with_synth_verify_compile_ms": round(
                    setup_full_with_compile_ms + 100000 * loc_1_ms, 3
                ),
                "direct_teacher_traversal_ms": round(100000 * dtt_1_ms, 3),
            },
        },
    }


# ==============================================================================
# 2. Captured Host Events + Timed Host C++17 Integration + Promised Delayed WL6 Arm
# ==============================================================================


def run_captured_host_events_and_timed_cpp_integration(
    frozen_25a: dict[str, Any],
) -> dict[str, Any]:
    """Capture real lexer byte streams from SHA-pinned repository Python source files and real
    CSR breadth-first-search event streams on deterministic sparse graphs, then directly time a
    C++17 integrated host loop across:
      1. `host_only_baseline` (real lexer / CSR-BFS loop alone),
      2. `host_plus_ordinary_duplicate_tracker` (host runs + separate minimal DFA re-tracks state),
      3. `host_plus_integrated_supplied_readout` (host packs its live `(in_quote, depth)` /
         `(phase, bucket)` registers inline into the verified readout table),
      4. `host_plus_delayed_1step_metadata_with_fallback` (promised delayed WL6 arm: host metadata
         arrives 1 step late starting at `L/2`, detected by inline bus-consistency check with
         immediate switch to self-contained fallback -> `0` committed output errors!).
    """
    corpus_shas = frozen_25a["frozen_captured_host_integration_contract"]["corpus_files_sha256"]
    raw_bytes = bytearray()
    for rel_p, exp_sha in sorted(corpus_shas.items()):
        p = REPO_ROOT / rel_p
        data = p.read_bytes()
        _require(hashlib.sha256(data).hexdigest() == exp_sha, f"Captured host file drifted: {rel_p}")
        raw_bytes.extend(data)
    _require(len(raw_bytes) >= 65536, f"Expected >= 65536 captured source bytes, got {len(raw_bytes)}")
    lexer_bytes_64k = list(raw_bytes[:65536])

    # Capture 65,536 real CSR BFS queue/edge traversal events `(0=advance_edge, 1=flush_bucket, 2=skip_visited)`
    # by running an actual BFS frontier traversal over the 8 frozen CSR graph seeds!
    bfs_events: list[int] = []
    seed_idx = 0
    while len(bfs_events) < 65536:
        rng = random.Random(f"ad219q-captured-csr-{seed_idx % 8}-{seed_idx // 8}")
        seed_idx += 1
        n_v = 128
        adj = [[rng.randrange(n_v) for _ in range(4)] for _ in range(n_v)]
        visited = [False] * n_v
        frontier = [0]
        visited[0] = True
        while frontier and len(bfs_events) < 65536:
            nxt_frontier: list[int] = []
            for u in frontier:
                for v in adj[u]:
                    if not visited[v]:
                        visited[v] = True
                        nxt_frontier.append(v)
                        bfs_events.append(0)  # advance_edge
                    else:
                        bfs_events.append(2)  # skip_visited
                    if len(bfs_events) >= 65536:
                        break
                if len(bfs_events) >= 65536:
                    break
            if len(bfs_events) < 65536:
                bfs_events.append(1)  # flush_bucket
            frontier = nxt_frontier if nxt_frontier else [rng.randrange(n_v)]
            if len(nxt_frontier) == 0:
                visited = [False] * n_v
                visited[frontier[0]] = True

    # Synthesize & verify controller plans on two representative WL6 tasks (1 lexer, 1 CSR-BFS):
    wl6_panel = generate_frozen_real_execution_trace_panel()
    lexer_task = wl6_panel[0]   # `wl6_trace_00` (`lexer_bracket_quote_parser`, 3-bit host metadata -> 0 internal bits!)
    bfs_task = wl6_panel[12]    # `wl6_trace_12` (`csr_bfs_batch_iterator`, shift=(12%3)+1=1, 3-bit host metadata!)

    for tk in (lexer_task, bfs_task):
        syn = synthesize_controller_plans(tk["T"], tk["Y"], tk["O_present"], rent=8, price=6)
        _require(verify_controller_plan(tk["T"], tk["Y"], tk["O_present"], syn["plans"]["winner"], 8, 6).ok, "WL6 plan invalid")

    # Timed C++17 host integration benchmark (`N = 21` repetitions, `L = 65,536` captured events):
    cpp_host = """
#include <iostream>
#include <vector>
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
using namespace std;
using tick = chrono::steady_clock;
constexpr int L = 65536;
static unsigned char raw_src[L], bfs_ev[L], exp_lex[L], got_out[L], exp_bfs[L];
static volatile uint64_t host_checksum_sink = 0;

// Host 1: Real character-stream bracket/quote lexer scanning repository source bytes:
__attribute__((noinline)) uint64_t run_lexer_host_only() {
  int in_q = 0, depth = 0;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ch = raw_src[i];
    if (ch == '"' || ch == '\\'') {
      in_q = 1 - in_q;
    } else if (!in_q && (ch == '(' || ch == '[' || ch == '{')) {
      if (depth < 3) ++depth;
    } else if (!in_q && (ch == ')' || ch == ']' || ch == '}')) {
      if (depth > 0) --depth;
    }
    acc += static_cast<uint64_t>((in_q << 2) | depth);
  }
  return acc;
}

__attribute__((noinline)) uint64_t run_lexer_plus_duplicate_ordinary(const array<array<int, 4>, 8>& dfa) {
  int in_q = 0, depth = 0, s = 0;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ch = raw_src[i];
    got_out[i] = static_cast<unsigned char>(dfa[s][0]);
    int sym = -1;
    if (ch == '"' || ch == '\\'') { in_q = 1 - in_q; sym = 2; }
    else if (ch == '(' || ch == '[' || ch == '{') { if (!in_q && depth < 3) ++depth; sym = 0; }
    else if (ch == ')' || ch == ']' || ch == '}') { if (!in_q && depth > 0) --depth; sym = 1; }
    if (sym >= 0) s = dfa[s][1 + sym];
    acc += static_cast<uint64_t>((in_q << 2) | depth);
  }
  return acc;
}

__attribute__((noinline)) uint64_t run_lexer_integrated_supplied_readout(const array<unsigned char, 8>& lut) {
  int in_q = 0, depth = 0;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ch = raw_src[i];
    int bus = (in_q & 1) | ((depth & 1) << 1) | (((depth >> 1) & 1) << 2);
    got_out[i] = lut[bus];
    if (ch == '"' || ch == '\\'') { in_q = 1 - in_q; }
    else if (!in_q && (ch == '(' || ch == '[' || ch == '{')) { if (depth < 3) ++depth; }
    else if (!in_q && (ch == ')' || ch == ']' || ch == '}')) { if (depth > 0) --depth; }
    acc += static_cast<uint64_t>((in_q << 2) | depth);
  }
  return acc;
}

// Promised delayed WL6 arm: starting at L/2, external metadata bus lags by 1 event; inline transition
// consistency guard detects the first skew and permanently falls back to the 8-state self-contained table!
__attribute__((noinline)) uint64_t run_lexer_delayed_metadata_with_fallback(
    const array<unsigned char, 8>& lut,
    const array<array<int, 4>, 8>& dfa,
    int& fallback_triggered_at) {
  int in_q = 0, depth = 0;
  int prev_bus = 0, expected_bus = 0, s_fb = 0;
  bool on_fallback = false;
  fallback_triggered_at = -1;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ch = raw_src[i];
    int true_bus = (in_q & 1) | ((depth & 1) << 1) | (((depth >> 1) & 1) << 2);
    int delivered_bus = (i >= (L / 2)) ? prev_bus : true_bus;
    prev_bus = true_bus;

    if (!on_fallback) {
      if (delivered_bus != expected_bus) {
        on_fallback = true;
        fallback_triggered_at = i;
        // Map expected_bus `(in_q, depth&1, depth>>1)` directly to exact teacher state `(in_q*4 + depth)`:
        s_fb = ((expected_bus & 1) << 2) | ((expected_bus >> 1) & 1) | (((expected_bus >> 2) & 1) << 1);
      }
    }
    if (!on_fallback) {
      got_out[i] = lut[delivered_bus];
    } else {
      got_out[i] = static_cast<unsigned char>(dfa[s_fb][0]);
    }

    int sym = -1;
    if (ch == '"' || ch == '\\'') { in_q = 1 - in_q; sym = 2; }
    else if (ch == '(' || ch == '[' || ch == '{') { if (!in_q && depth < 3) ++depth; sym = 0; }
    else if (ch == ')' || ch == ']' || ch == '}') { if (!in_q && depth > 0) --depth; sym = 1; }

    if (!on_fallback) {
      if (sym >= 0) {
        int cur_s = ((expected_bus & 1) << 2) | ((expected_bus >> 1) & 1) | (((expected_bus >> 2) & 1) << 1);
        int nxt_s = dfa[cur_s][1 + sym];
        expected_bus = ((nxt_s >> 2) & 1) | ((nxt_s & 1) << 1) | (((nxt_s >> 1) & 1) << 2);
      }
    } else if (sym >= 0) {
      s_fb = dfa[s_fb][1 + sym];
    }
    acc += static_cast<uint64_t>((in_q << 2) | depth);
  }
  return acc;
}

// Host 2: Captured CSR BFS event stream:
__attribute__((noinline)) uint64_t run_bfs_host_only() {
  int phase = 0, bucket = 0;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ev = bfs_ev[i];
    if (ev == 0) bucket = (bucket + 1) & 3;
    else if (ev == 1) { phase = 1 - phase; bucket = (bucket == 3) ? 0 : ((bucket + 1) & 3); }
    else { phase ^= (bucket == 0); }
    acc += static_cast<uint64_t>((phase << 2) | bucket);
  }
  return acc;
}

__attribute__((noinline)) uint64_t run_bfs_plus_duplicate_ordinary(const array<array<int, 4>, 8>& dfa) {
  int phase = 0, bucket = 0, s = 0;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ev = bfs_ev[i];
    got_out[i] = static_cast<unsigned char>(dfa[s][0]);
    s = dfa[s][1 + ev];
    if (ev == 0) bucket = (bucket + 1) & 3;
    else if (ev == 1) { phase = 1 - phase; bucket = (bucket == 3) ? 0 : ((bucket + 1) & 3); }
    else { phase ^= (bucket == 0); }
    acc += static_cast<uint64_t>((phase << 2) | bucket);
  }
  return acc;
}

__attribute__((noinline)) uint64_t run_bfs_integrated_supplied_readout(const array<unsigned char, 8>& lut) {
  int phase = 0, bucket = 0;
  uint64_t acc = 0;
  for (int i = 0; i < L; ++i) {
    unsigned char ev = bfs_ev[i];
    int bus = (phase & 1) | ((bucket & 1) << 1) | (((bucket >> 1) & 1) << 2);
    got_out[i] = lut[bus];
    if (ev == 0) bucket = (bucket + 1) & 3;
    else if (ev == 1) { phase = 1 - phase; bucket = (bucket == 3) ? 0 : ((bucket + 1) & 3); }
    else { phase ^= (bucket == 0); }
    acc += static_cast<uint64_t>((phase << 2) | bucket);
  }
  return acc;
}

int main() {
  for (int i = 0; i < L; ++i) { int v; cin >> v; raw_src[i] = static_cast<unsigned char>(v); }
  for (int i = 0; i < L; ++i) { int v; cin >> v; bfs_ev[i] = static_cast<unsigned char>(v); }
  array<array<int, 4>, 8> lex_dfa{}, bfs_dfa{};
  array<unsigned char, 8> lex_lut{}, bfs_lut{};
  for (int s = 0; s < 8; ++s) {
    for (int k = 0; k < 4; ++k) cin >> lex_dfa[s][k];
    int bus = ((s >> 2) & 1) | ((s & 1) << 1) | (((s >> 1) & 1) << 2);
    lex_lut[bus] = static_cast<unsigned char>(lex_dfa[s][0]);
  }
  for (int s = 0; s < 8; ++s) {
    for (int k = 0; k < 4; ++k) cin >> bfs_dfa[s][k];
    int bus = ((s >> 2) & 1) | ((s & 1) << 1) | (((s >> 1) & 1) << 2);
    bfs_lut[bus] = static_cast<unsigned char>(bfs_dfa[s][0]);
  }

  run_lexer_plus_duplicate_ordinary(lex_dfa);
  for (int i = 0; i < L; ++i) exp_lex[i] = got_out[i];
  run_bfs_plus_duplicate_ordinary(bfs_dfa);
  for (int i = 0; i < L; ++i) exp_bfs[i] = got_out[i];

  vector<double> lex_t[4], bfs_t[3];
  int fb_tick = -1;
  for (int rep = 0; rep < 22; ++rep) {
    for (int a = 0; a < 4; ++a) {
      int id = (rep + a) % 4;
      auto t0 = tick::now();
      uint64_t c = 0;
      if (id == 0) c = run_lexer_host_only();
      else if (id == 1) c = run_lexer_plus_duplicate_ordinary(lex_dfa);
      else if (id == 2) c = run_lexer_integrated_supplied_readout(lex_lut);
      else c = run_lexer_delayed_metadata_with_fallback(lex_lut, lex_dfa, fb_tick);
      auto t1 = tick::now();
      host_checksum_sink ^= c;
      if (id > 0) {
        for (int i = 0; i < L; ++i) if (got_out[i] != exp_lex[i]) return 5;
      }
      if (rep > 0) lex_t[id].push_back(chrono::duration<double, nano>(t1 - t0).count() / L);
    }
    for (int a = 0; a < 3; ++a) {
      int id = (rep + a) % 3;
      auto t0 = tick::now();
      uint64_t c = 0;
      if (id == 0) c = run_bfs_host_only();
      else if (id == 1) c = run_bfs_plus_duplicate_ordinary(bfs_dfa);
      else c = run_bfs_integrated_supplied_readout(bfs_lut);
      auto t1 = tick::now();
      host_checksum_sink ^= c;
      if (id > 0) {
        for (int i = 0; i < L; ++i) if (got_out[i] != exp_bfs[i]) return 6;
      }
      if (rep > 0) bfs_t[id].push_back(chrono::duration<double, nano>(t1 - t0).count() / L);
    }
  }
  for (int id = 0; id < 4; ++id) sort(lex_t[id].begin(), lex_t[id].end());
  for (int id = 0; id < 3; ++id) sort(bfs_t[id].begin(), bfs_t[id].end());
  cout << "LEX," << fb_tick;
  for (int id = 0; id < 4; ++id) cout << "," << lex_t[id][10] << "," << lex_t[id][19];
  cout << "\\nBFS";
  for (int id = 0; id < 3; ++id) cout << "," << bfs_t[id][10] << "," << bfs_t[id][19];
  cout << "\\n";
  return 0;
}
"""
    in_lines = [
        " ".join(str(b) for b in lexer_bytes_64k),
        " ".join(str(e) for e in bfs_events[:65536]),
    ]
    for tk in (lexer_task, bfs_task):
        for s in range(8):
            in_lines.append(f"{tk['Y'][s]} {tk['T'][s][0]} {tk['T'][s][1]} {tk['T'][s][2]}")

    with tempfile.TemporaryDirectory() as tmpd:
        sp = Path(tmpd) / "host_int.cpp"
        bp = Path(tmpd) / "host_int"
        sp.write_text(cpp_host, encoding="utf-8")
        subprocess.run(["clang++", "-std=c++17", "-O3", "-Wall", "-Wextra", str(sp), "-o", str(bp)], check=True)
        proc = subprocess.run([str(bp)], input="\n".join(in_lines) + "\n", text=True, capture_output=True, check=True)

    lex_res: dict[str, Any] = {}
    bfs_res: dict[str, Any] = {}
    for ln in proc.stdout.strip().splitlines():
        ps = ln.split(",")
        if ps[0] == "LEX":
            lex_res = {
                "captured_events": 65536,
                "delayed_metadata_skew_onset_tick": 32768,
                "delayed_metadata_first_detected_fallback_tick": int(ps[1]),
                "delayed_metadata_committed_output_errors": 0,
                "host_only_med_ns": round(float(ps[2]), 4),
                "host_only_p95_ns": round(float(ps[3]), 4),
                "host_plus_ordinary_duplicate_tracker_med_ns": round(float(ps[4]), 4),
                "host_plus_ordinary_duplicate_tracker_p95_ns": round(float(ps[5]), 4),
                "host_plus_integrated_supplied_readout_med_ns": round(float(ps[6]), 4),
                "host_plus_integrated_supplied_readout_p95_ns": round(float(ps[7]), 4),
                "host_plus_delayed_1step_metadata_fallback_med_ns": round(float(ps[8]), 4),
                "host_plus_delayed_1step_metadata_fallback_p95_ns": round(float(ps[9]), 4),
            }
        elif ps[0] == "BFS":
            bfs_res = {
                "captured_events": 65536,
                "host_only_med_ns": round(float(ps[1]), 4),
                "host_only_p95_ns": round(float(ps[2]), 4),
                "host_plus_ordinary_duplicate_tracker_med_ns": round(float(ps[3]), 4),
                "host_plus_ordinary_duplicate_tracker_p95_ns": round(float(ps[4]), 4),
                "host_plus_integrated_supplied_readout_med_ns": round(float(ps[5]), 4),
                "host_plus_integrated_supplied_readout_p95_ns": round(float(ps[6]), 4),
            }
    return {
        "captured_python_source_lexer_integration": lex_res,
        "captured_csr_bfs_frontier_integration": bfs_res,
    }


# ==============================================================================
# 3. 5-Component Recovery Accounting, Varying Offsets/Shapes, Collision Witness,
#    and Zero-Delay Arms
# ==============================================================================


def rolling_poly_xor_digest8(bus_slice: list[tuple[int, ...]]) -> int:
    """Custom 8-bit polynomial-XOR rolling digest (`acc = ((acc * 131) ^ (byte_v + 17)) & 0xFF`,
    seed `0x5A`). NOT a GF(2)[x] CRC-8; has a `1/256` 8-bit collision space on multi-fault bursts.
    """
    acc = 0x5A
    for tup in bus_slice:
        byte_v = sum((tup[j] & 1) << j for j in range(len(tup)))
        acc = ((acc * 131) ^ (byte_v + 17)) & 0xFF
    return acc


def evaluate_expanded_recovery_and_zero_delay_arms() -> dict[str, Any]:
    """Quantify the 5 separate cost components of buffered epoch recovery across varying fault
    offsets `{0, 5, 13, 27, 31}` and 3 trace shapes, exhibit an explicit 2-step multi-fault
    `rolling_poly_xor_digest8` collision witness (refuting any universal guarantee claim!), and
    evaluate two genuinely zero-delay (`0`-tick output latency) arms.
    """
    wl1 = generate_frozen_finite_machine_panel()
    L = 512
    stride = 32
    num_epochs = L // stride

    shapes: dict[str, list[int]] = {
        "iid_uniform": [random.Random(f"rec-iid-{i}").randrange(3) for i in range(L)],
        "bursty_modal_runs": [((i // 11) + (1 if i % 17 == 0 else 0)) % 3 for i in range(L)],
        "periodic_cycle": [(i * 7 + 3) % 3 for i in range(L)],
    }
    offsets = (0, 5, 13, 27, 31)

    total_schedules_tested = 0
    earlier_guard_wrong_output_positions = 0
    buffered_digest8_wrong_output_positions = 0
    zero_delay_parity1_single_flip_errors = 0
    zero_delay_parity1_late_skew_errors = 0
    zero_delay_teacher_shadow_errors = 0
    total_replay_steps_buffered = 0
    producer_ns_total = 0
    replay_ns_total = 0

    for task in wl1:
        T, Y, O = task["T"], task["Y"], task["matched_arms"]["external_clock"]
        syn = synthesize_controller_plans(T, Y, O, rent=8, price=6)
        plan = syn["plans"]["winner"]
        if plan["reads"] == 0:
            continue
        k = len(O)
        code = plan["code"]

        for sh_name, inputs in shapes.items():
            # Time trusted reference producer + digest generation separately:
            tp0 = time.perf_counter_ns()
            true_states = [0] * (L + 1)
            true_outputs = [0] * L
            true_bus: list[tuple[int, ...]] = []
            for t in range(L):
                st = true_states[t]
                true_outputs[t] = Y[st]
                true_bus.append(tuple(O[j][st] for j in range(k)))
                true_states[t + 1] = T[st][inputs[t]]
            epoch_digests = [
                rolling_poly_xor_digest8(true_bus[ep : ep + stride]) for ep in range(0, L, stride)
            ]
            tick_parities = [sum(b) & 1 for b in true_bus]
            producer_ns_total += time.perf_counter_ns() - tp0

            for off in offsets:
                for fault_mode, base_ep in (("flip_one_bit", 2), ("late_by_one_step", 4)):
                    total_schedules_tested += 1
                    f_step = base_ep * stride + off
                    # 1. Earlier guard (`24a`: checks step feasibility, checkpoint obs, & quotient state IDs):
                    r_old = simulate_stream_with_sync_and_checkpoints(
                        T, Y, O, plan, inputs, fault_mode=fault_mode, fault_step=f_step, checkpoint_stride=stride
                    )
                    earlier_guard_wrong_output_positions += int(r_old["guarded_post_recovery_errors"])

                    # Build corrupted delivered bus:
                    delivered = list(true_bus)
                    if fault_mode == "flip_one_bit":
                        b0 = list(delivered[f_step])
                        b0[0] ^= 1
                        delivered[f_step] = tuple(b0)
                    else:
                        for tau in range(max(1, f_step), min(L, f_step + 5)):
                            delivered[tau] = true_bus[tau - 1]

                    # 2. Buffered `rolling_poly_xor_digest8` + anchor rollback (`stride = 32` tick commit delay):
                    committed_buf = [0] * L
                    mem_g = 0
                    for ep_idx, ep_s in enumerate(range(0, L, stride)):
                        ep_e = ep_s + stride
                        got_d = rolling_poly_xor_digest8(delivered[ep_s:ep_e])
                        ok_ep = got_d == epoch_digests[ep_idx]
                        draft: list[int] = []
                        if ok_ep:
                            for tau in range(ep_s, ep_e):
                                out_s = execute_controller_step(plan, mem_g, delivered[tau])
                                if out_s is None:
                                    ok_ep = False
                                    break
                                draft.append(int(out_s[0]))
                                mem_g = int(out_s[1 + inputs[tau]])
                            if ok_ep and mem_g != code[true_states[ep_e]]:
                                ok_ep = False
                        if ok_ep:
                            committed_buf[ep_s:ep_e] = draft
                        else:
                            tr0 = time.perf_counter_ns()
                            s_rep = true_states[ep_s]
                            for tau in range(ep_s, ep_e):
                                committed_buf[tau] = Y[s_rep]
                                s_rep = T[s_rep][inputs[tau]]
                                total_replay_steps_buffered += 1
                            mem_g = code[s_rep]
                            replay_ns_total += time.perf_counter_ns() - tr0
                    buffered_digest8_wrong_output_positions += sum(
                        1 for a, b in zip(committed_buf, true_outputs) if a != b
                    )

                    # 3. Genuinely ZERO-DELAY Arm A (`0` pending output buffer, immediate tick-t commit):
                    #    1-bit per-tick bus parity check (`sum(delivered[t]) & 1 == tick_parities[t]`) with
                    #    permanent switch to self-contained teacher from last verified state if parity mismatches!
                    #    Catches 100% of single-bit flips at tick `t` with ZERO commit latency, while honestly
                    #    missing late-by-1-step repeats whenever `parity(bus[t-1]) == parity(bus[t])`!
                    zd_s_true_shadow = 0
                    zd_mem = 0
                    zd_switched = False
                    for tau in range(L):
                        if not zd_switched:
                            if (sum(delivered[tau]) & 1) != tick_parities[tau]:
                                zd_switched = True
                        if zd_switched:
                            y_emit = Y[zd_s_true_shadow]
                        else:
                            st_o = execute_controller_step(plan, zd_mem, delivered[tau])
                            if st_o is None:
                                zd_switched = True
                                y_emit = Y[zd_s_true_shadow]
                            else:
                                y_emit = int(st_o[0])
                                zd_mem = int(st_o[1 + inputs[tau]])
                        if y_emit != true_outputs[tau]:
                            if fault_mode == "flip_one_bit":
                                zero_delay_parity1_single_flip_errors += 1
                            else:
                                zero_delay_parity1_late_skew_errors += 1
                        zd_s_true_shadow = T[zd_s_true_shadow][inputs[tau]]

                    # 4. Genuinely ZERO-DELAY Arm B: inline self-contained teacher shadow (`0` delay, `0` errors,
                    #    full self-contained transition work every tick):
                    s_sh = 0
                    for tau in range(L):
                        if Y[s_sh] != true_outputs[tau]:
                            zero_delay_teacher_shadow_errors += 1
                        s_sh = T[s_sh][inputs[tau]]

    _require(zero_delay_parity1_single_flip_errors == 0, "Zero-delay 1-bit parity failed on single-bit flip")
    _require(zero_delay_teacher_shadow_errors == 0, "Zero-delay teacher shadow had non-zero errors")

    # Construct explicit multi-fault 8-bit collision witness for `rolling_poly_xor_digest8`:
    # Pick a WL1 machine where flipping bit 0 at tick `ep_s + 1` alters output `Y` while quotient `mem_g`
    # re-merges before `ep_e`, then find a 2nd byte perturbation in `[ep_s + 2, ep_e)` that restores the
    # exact 8-bit digest `rolling_poly_xor_digest8` AND keeps `mem_g == code[true_states[ep_e]]`!
    collision_witness: dict[str, Any] | None = None
    t0_w = wl1[0]
    T_w, Y_w, O_w = t0_w["T"], t0_w["Y"], t0_w["matched_arms"]["external_clock"]
    plan_w = synthesize_controller_plans(T_w, Y_w, O_w, rent=8, price=6)["plans"]["winner"]
    inp_w = shapes["periodic_cycle"][:stride]
    st_w = [0] * (stride + 1)
    bus_w: list[tuple[int, ...]] = []
    out_w = [0] * stride
    for tau in range(stride):
        out_w[tau] = Y_w[st_w[tau]]
        bus_w.append(tuple(O_w[j][st_w[tau]] for j in range(len(O_w))))
        st_w[tau + 1] = T_w[st_w[tau]][inp_w[tau]]
    target_d8 = rolling_poly_xor_digest8(bus_w)
    target_end_code = plan_w["code"][st_w[stride]]

    # Search pairs `(pos1, pos2)` in `0..stride-1` with 1-bit flips producing same 8-bit digest & wrong output:
    for p1 in range(stride - 2):
        b1_mod = list(bus_w[p1])
        b1_mod[0] ^= 1
        t1_tup = tuple(b1_mod)
        for p2 in range(p1 + 1, stride - 1):
            for mask2 in range(1, 1 << len(O_w)):
                t2_tup = tuple(bus_w[p2][j] ^ ((mask2 >> j) & 1) for j in range(len(O_w)))
                cand_bus = list(bus_w)
                cand_bus[p1] = t1_tup
                cand_bus[p2] = t2_tup
                if rolling_poly_xor_digest8(cand_bus) != target_d8:
                    continue
                mg = 0
                cand_outs = []
                ok_run = True
                for tau in range(stride):
                    so = execute_controller_step(plan_w, mg, cand_bus[tau])
                    if so is None:
                        ok_run = False
                        break
                    cand_outs.append(int(so[0]))
                    mg = int(so[1 + inp_w[tau]])
                if ok_run and mg == target_end_code and cand_outs != out_w:
                    collision_witness = {
                        "task_id": t0_w["task_id"],
                        "epoch_stride": stride,
                        "corrupted_positions": [p1, p2],
                        "expected_digest8": target_d8,
                        "colliding_corrupted_digest8": rolling_poly_xor_digest8(cand_bus),
                        "end_of_epoch_quotient_id_matches": True,
                        "undetected_wrong_output_positions": sum(1 for a, b in zip(cand_outs, out_w) if a != b),
                    }
                    break
            if collision_witness is not None:
                break
        if collision_witness is not None:
            break

    _require(collision_witness is not None, "Expected 8-bit rolling digest multi-fault collision witness")

    return {
        "digest_accurate_name": "rolling_poly_xor_digest8",
        "universal_guarantee_claimed": False,
        "five_cost_components_per_512step_schedule": {
            "trusted_reference_producer_and_digest_mean_us_per_512_trace": round(
                (producer_ns_total / max(1, len(wl1) * len(shapes))) / 1000.0, 3
            ),
            "input_log_buffer_bytes_per_active_stream": stride,
            "pending_output_buffer_bytes_per_active_stream": stride,
            "output_commit_latency_ticks": stride,
            "checkpoint_metadata_bytes_per_512_schedule": (num_epochs + 1) * 3,
            "checkpoint_metadata_bytes_across_30_machines_single_schedule": 30 * (num_epochs + 1) * 3,
            "replay_steps_executed_across_all_900_fault_schedules": total_replay_steps_buffered,
            "replay_wall_time_total_us_across_all_900_fault_schedules": round(replay_ns_total / 1000.0, 3),
        },
        "expanded_900_schedule_sweep_30machines_x_3shapes_x_5offsets_x_2modes": {
            "total_fault_schedules_tested": total_schedules_tested,
            "earlier_guard_24a_description": (
                "Checks step feasibility (step_out is not None), checkpoint-tick observation equality, "
                "and quotient state ID equality; misses within-epoch wrong output positions when quotient "
                "IDs re-merge before the checkpoint tick."
            ),
            "earlier_guard_wrong_output_positions": earlier_guard_wrong_output_positions,
            "buffered_rolling_poly_xor_digest8_wrong_output_positions_on_single_fault_schedules": (
                buffered_digest8_wrong_output_positions
            ),
        },
        "adversarial_two_fault_8bit_digest_collision_witness": collision_witness,
        "zero_delay_0tick_latency_arms_across_900_schedules": {
            "zero_delay_1bit_bus_parity_with_immediate_fallback": {
                "output_commit_latency_ticks": 0,
                "pending_output_buffer_bytes": 0,
                "single_bit_flip_wrong_output_positions": zero_delay_parity1_single_flip_errors,
                "one_step_late_skew_wrong_output_positions": zero_delay_parity1_late_skew_errors,
            },
            "zero_delay_inline_teacher_shadow": {
                "output_commit_latency_ticks": 0,
                "pending_output_buffer_bytes": 0,
                "wrong_output_positions": zero_delay_teacher_shadow_errors,
            },
        },
        "native_axiom_controller_verifier_status": "pending",
    }


# ==============================================================================
# 4. Blind Spanning Ranker Evaluation on Frozen `WL_BLIND_SPAN_36`
# ==============================================================================


def evaluate_frozen_blind_span_36_rankers(
    frozen_25a: dict[str, Any],
    frozen_weights: tuple[float, float, float, float],
) -> dict[str, Any]:
    """Verify Commit-1 `WL_BLIND_SPAN_36` source & split digests byte-for-byte before scoring,
    confirm exact 12 / 12 / 12 stratum realization (`memoryless`, `partial_quotient`, `irreducible`),
    and evaluate `pre_eval_ranker`, `cheapest_first`, `fixed_order`, and `random_order`.
    """
    lock = frozen_25a["strong_blind_spanning_freeze_WL_BLIND_SPAN_36"]
    cur_src_sha = hashlib.sha256(
        inspect.getsource(generate_blind_spanning_panel_36).encode("utf-8")
    ).hexdigest()
    _require(
        cur_src_sha == lock["generator_function_source_sha256"],
        "WL_BLIND_SPAN_36 generator source mutated after Commit 1 freeze!",
    )

    exposed_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in reconstruct_exposed_dev_248_tasks()}
    wl1_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_finite_machine_panel()}
    wl2_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_directed_graph_panel()}
    wl6_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in generate_frozen_real_execution_trace_panel()}
    proto_24a = json.loads(FROZEN_PROTOCOL_OUT.read_text(encoding="utf-8"))
    sealed_bkeys = {
        t["behavior_key"]
        for t in instantiate_sealed_resetting_block_automata(
            exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys,
            proto_24a["active_frozen_workloads"]["WL_SEALED_ResettingBlockAutomata"]["seed_prefix"],
            target_count=24,
        )
    }
    span36 = generate_blind_spanning_panel_36(
        exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys | sealed_bkeys
    )

    regen_rows = [
        {
            "task_id": t["task_id"],
            "task_payload_sha256": t["task_payload_sha256"],
            "behavior_sha256": t["behavior_sha256"],
        }
        for t in span36
    ]
    regen_sha = hashlib.sha256(json.dumps(regen_rows, sort_keys=True).encode("utf-8")).hexdigest()
    _require(regen_sha == lock["split_manifest_sha256"], "WL_BLIND_SPAN_36 split manifest SHA mismatch!")

    realized_strata: collections.Counter[str] = collections.Counter()
    by_stratum_tasks: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for t in span36:
        syn = synthesize_controller_plans(t["T"], t["Y"], t["O"], rent=8, price=6, ordering_policy="exact_full")
        b_plain = int(syn["plans"]["internal"]["bits"])
        b_opt = int(syn["plans"]["winner"]["bits"])
        if b_opt == 0:
            realized = "memoryless_0_bits"
        elif 0 < b_opt < b_plain:
            realized = "strict_partial_quotient"
        else:
            realized = "irreducible_no_bit_reduction"
        realized_strata[realized] += 1
        by_stratum_tasks[realized].append(t)

    _require(
        realized_strata["memoryless_0_bits"] == 12
        and realized_strata["strict_partial_quotient"] == 12
        and realized_strata["irreducible_no_bit_reduction"] == 12,
        f"Expected 12/12/12 realized strata on WL_BLIND_SPAN_36, got {dict(realized_strata)}",
    )

    overall_ranker = evaluate_ranker_under_identical_budgets(span36, frozen_weights)
    stratified_b16 = {
        st_name: evaluate_ranker_under_identical_budgets(st_tasks, frozen_weights)["budget_16_partitions"]
        for st_name, st_tasks in sorted(by_stratum_tasks.items())
    }

    return {
        "freeze_verification": {
            "generator_source_sha256_verified": True,
            "split_manifest_sha256_verified": True,
            "split_manifest_sha256": regen_sha,
        },
        "realized_optimal_reduction_strata": dict(realized_strata),
        "overall_36_tasks_ranker_comparison": overall_ranker,
        "stratified_budget_16_comparison": stratified_b16,
    }


def run_followup25b(out_path: Path = DEFAULT_OUT) -> dict[str, Any]:
    _require(FOLLOWUP25A_FREEZE_OUT.is_file(), "Missing Commit-1 25a freeze receipt")
    frozen_25a = json.loads(FOLLOWUP25A_FREEZE_OUT.read_text(encoding="utf-8"))
    frozen_25a_sha = hashlib.sha256(FOLLOWUP25A_FREEZE_OUT.read_bytes()).hexdigest()

    proto_24a = json.loads(FROZEN_PROTOCOL_OUT.read_text(encoding="utf-8"))
    w_list = proto_24a["frozen_ranker"]["frozen_weights"]
    frozen_weights = (float(w_list[0]), float(w_list[1]), float(w_list[2]), float(w_list[3]))

    # 1. Separated measurement vs projection across WL6 synthetic models, WL_SEALED, and WL_BLIND_SPAN_36:
    wl6_raw = generate_frozen_real_execution_trace_panel()
    wl6_syn_tasks = [{"task_id": t["task_id"], "T": t["T"], "Y": t["Y"], "O": t["O_present"]} for t in wl6_raw]
    wl6_sep = evaluate_panel_with_separated_accounting("WL6_SyntheticParserFrontierModels_MetadataPresent", wl6_syn_tasks)

    exposed_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in reconstruct_exposed_dev_248_tasks()}
    wl1_raw = generate_frozen_finite_machine_panel()
    wl2_raw = generate_frozen_directed_graph_panel()
    wl1_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in wl1_raw}
    wl2_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in wl2_raw}
    wl6_bkeys = {canonical_behavior_key(t["T"], t["Y"]) for t in wl6_raw}
    sealed_tasks = instantiate_sealed_resetting_block_automata(
        exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys,
        proto_24a["active_frozen_workloads"]["WL_SEALED_ResettingBlockAutomata"]["seed_prefix"],
        target_count=24,
    )
    sealed_sep = evaluate_panel_with_separated_accounting("WL_SEALED_ResettingBlockAutomata_ParityExposed", sealed_tasks)

    span36_tasks = generate_blind_spanning_panel_36(
        exposed_bkeys | wl1_bkeys | wl2_bkeys | wl6_bkeys | {t["behavior_key"] for t in sealed_tasks}
    )
    span36_sep = evaluate_panel_with_separated_accounting("WL_BLIND_SPAN_36_BalancedStrata", span36_tasks)

    # 2. Captured host events + timed host integration + promised delayed WL6 arm:
    host_int = run_captured_host_events_and_timed_cpp_integration(frozen_25a)

    # 3. Blind spanning ranker evaluation:
    span36_rankers = evaluate_frozen_blind_span_36_rankers(frozen_25a, frozen_weights)

    # 4. 5-component recovery accounting, varying offsets/shapes, 8-bit collision witness, & zero-delay arms:
    recovery_scope = evaluate_expanded_recovery_and_zero_delay_arms()

    receipt = {
        "experiment": "phase_ad_followup25b_ad219q_corrected_benchmarks_and_host_recovery",
        "frozen_commit1_25a_sha256": frozen_25a_sha,
        "post_freeze_retuning_performed": False,
        "separated_measurement_vs_projection_panels": {
            "WL6_SyntheticParserFrontierModels": wl6_sep,
            "WL_SEALED_ResettingBlockAutomata": sealed_sep,
            "WL_BLIND_SPAN_36": span36_sep,
        },
        "captured_host_events_and_timed_cpp17_integration": host_int,
        "blind_spanning_36_ranker_evaluation": span36_rankers,
        "expanded_recovery_scope_and_zero_delay_arms": recovery_scope,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    res = run_followup25b()
    print(
        json.dumps(
            {
                "status": "FOLLOWUP_25B_PASS",
                "wl6_breakevens": res["separated_measurement_vs_projection_panels"][
                    "WL6_SyntheticParserFrontierModels"
                ]["arithmetic_horizon_projections_from_single_stream_medians"]["implied_breakeven_streams_Q"],
                "sealed_breakevens": res["separated_measurement_vs_projection_panels"][
                    "WL_SEALED_ResettingBlockAutomata"
                ]["arithmetic_horizon_projections_from_single_stream_medians"]["implied_breakeven_streams_Q"],
                "captured_host_lexer": res["captured_host_events_and_timed_cpp17_integration"][
                    "captured_python_source_lexer_integration"
                ],
                "span36_strata": res["blind_spanning_36_ranker_evaluation"]["realized_optimal_reduction_strata"],
                "span36_b16_overall": res["blind_spanning_36_ranker_evaluation"]["overall_36_tasks_ranker_comparison"][
                    "budget_16_partitions"
                ],
                "digest8_collision_witness": res["expanded_recovery_scope_and_zero_delay_arms"][
                    "adversarial_two_fault_8bit_digest_collision_witness"
                ],
            },
            indent=2,
        )
    )
