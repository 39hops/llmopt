# Script index (generated — do not hand-edit)

Regenerate: `.venv/bin/python scripts/gen_index.py`

## scripts/

### scripts/__init__.py
*(no docstring)*


### scripts/adaptive_math_engine_cli.py
Standalone Usable CLI for Flagship A (`CERTIFIED-ADAPTIVE-MATHEMATICAL-COMPUTATION-ENGINE`, `CAME_v1`..`CAME_v5`):

- `build_parser() -> argparse.ArgumentParser`
- `main(argv: list[str] | None=None) -> int`

### scripts/adjudicate.py
Deterministic bar adjudication from a machine-readable pre-reg.

- `main() -> int`

### scripts/anchor_guard.py
Stable-ID citations for RESULTS.md anchors (the anchor transition).

- `load_index() -> tuple[dict[int, str], dict[str, int]]`
- `target_files() -> list[pathlib.Path]`
- `main() -> int`

### scripts/anim_precompute.py
Precompute animation scene data (lab venv side).

- `_ramp_stops(n: int=16) -> dict[str, list[str]]`
- `_chrome() -> dict`
- `_projections(ckpt: str, key: str='gate.weight') -> dict`
- `scene_crystal() -> tuple[dict, dict]`
- `scene_morph() -> tuple[dict, dict]` — One FIXED coordinate system across checkpoints: every stage is
- `scene_crest() -> tuple[dict, dict]`
- `main() -> None`

### scripts/arena.py
THE ARENA: engine vs the 0.5B step-model, same integral, live.

- `engine_lane(level: int, seed: int, q: 'mp.Queue') -> None`
- `main() -> None`

### scripts/arena_qwen.py
ARTIFACT ARENA: two compressed towers, one prompt, side by side.

- `load(path: str) -> dict`
- `run_pair(prompt: str, n_new: int) -> tuple[str, str]` — Fire a fresh paired run on the 3080 (one wsl.sh call, both
- `render(lpath: str, rpath: str) -> None`
- `main() -> None`

### scripts/autopsy_int.py
Failure autopsy for integration: run the best structural engine (bf + NNUE h + markov top-3) at a GENEROUS budget on int L3/L4, and dump every failure — the root integrand plus the best (lowest-h) state the search died on. Both prior ceiling-movers (euler, i_apart) came from reading one failing problem; this reads all of them. Classification of the dump chooses the next rules; frequencies first, code second.

- `class _Timeout`
- `markov()`
- `best_first(root, budget, prop, h)`
- `main(n: int, budget: int) -> None`

### scripts/backfill_code_commit.py
One-time (rerunnable via --redo): attach code_commit to ledger rows.

- `path_exists_at(sha: str, path: str) -> bool`
- `find_commit(title: str, files: list) -> str | None`
- `main() -> None`

### scripts/bench_adaptive.py
Adaptive-k race: entropy-gated branching vs the fixed strategies. Pre-registered prediction (spec 2026-07-07-adaptive-k-design.md): adaptive should match k1x3 on diff L2-3 AND match full on int L3 — spending width exactly where the sweep showed width matters. Also prints mean-k and an H histogram per cell: the null-check instrument (if H doesn't localize, the confidence signal is the gap).

- `class _Timeout`
- `load_model()`
- `random_proposer(seed_tag: str)`
- `restart_search(root, total_budget, restarts, seed, width=8)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budgets: list[int], temperature: float=1.0, configs: list[str] | None=None, width: int=8, k_max: int=6, macros: bool=False) -> None`

### scripts/bench_adaptive_draft.py
Entropy-adaptive draft length vs fixed-k speculative decoding (3080).

- `vanilla_greedy(model, prompt_ids: list[int], max_new: int) -> list[int]`
- `timed(fn, repeats: int=3)`
- `main(max_new: int) -> None`

### scripts/bench_anneal.py
Computation = cooling, measured (notes/physics-night section 16): greedy best-first is a T->0 quench; annealing theory says a finite temperature schedule escapes local minima a quench commits to — and we HAVE measured local minima (the L4 wall-timeouts where the search marries a blow-up branch). Metropolis-flavored best-first: pop from the frontier by Boltzmann weight exp(-(h - h_min)/T) instead of argmin, T decaying linearly to 0 over the node budget (quench at the end). Arms: greedy (T=0 incumbent) vs anneal at T0 in {1, 5, 25}. NNUE h is the energy. Same seeds as every race.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `anneal_search(root, budget, prop, h, t0, seed)` — t0=0 -> exact greedy best-first (the incumbent).
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int) -> None`

### scripts/bench_ansatz_search.py
Ansatz-STRUCTURE search (VGE rung 2, Artin's GO 2026-07-12): greedy beam over layer-token sequences, energy oracle judging each optimized candidate — the engine move transplanted to circuit design.

- `search(H, e0)`
- `main() -> None`

### scripts/bench_ansatz_search_2b.py
Ansatz-structure search 2b: evolutionary (rung 2's greedy FAILED — first-token prefix lock; mutation can rewrite any position). Population over token sequences, mutate (replace/insert/delete), param-count penalty, elites refined with bigger budgets + restarts.

- `mutate(rng, toks)`
- `evolve(H, e0, rng)`
- `main() -> None`

### scripts/bench_bandit.py
Strategy-portfolio bandit: UCB1 over engine configs, one bandit per problem class (kind, level). The measured complementarity that motivates it: int L3 tight-budget prefers flat markov top-3 while everything else prefers NNUE best-first — no single champion wins every cell. Compare: each fixed arm, the bandit (online, no oracle), and the per-cell oracle (upper bound). Bandit must beat the best fixed arm to earn its slot.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `h_struct(state: State) -> float`
- `markov()`
- `best_first(root, budget, prop, h)`
- `make_arms()`
- `ucb_pick(stats: dict, t: int) -> str`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budget: int) -> None`

### scripts/bench_bestfirst.py
Best-first (priority-queue) search vs synchronized beam — the skeleton where the Dijkstra g+h question is actually askable (the beam g-sweep tied 92=92=92=92 with a structural proof: equal-depth comparisons cancel g). Frontier mixes depths; lambda weights g. Markov top-3 pruning both, width-2 beam as the incumbent.

- `class _Timeout`
- `markov()`
- `h(state: State) -> float`
- `best_first(root: sp.Expr, budget: int, prop, lam: float)` — Pop min(lam*g + h); expand markov-top-3; sampled verification.
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int) -> None`

### scripts/bench_bestfirst_llm.py
The record attempt: best-first + NNUE h + entropy-gated 0.5B confidence — the three winning components in one search for the first time. Incumbent to beat: bf-nnue + markov top-3 = 113/120 on these exact cells and seeds (bench_bestfirst_nnue.py). Only the new arm runs; compare row-by-row against the recorded incumbent table. "GPU buys confidence, not choice": the LLM's job here is k, not rank.

- `class _Timeout`
- `load_llm()`
- `best_first_adaptive(root, budget, scoring_prop, k_policy, h)`
- `main(n: int) -> None`

### scripts/bench_bestfirst_nnue.py
Best-first h-race: structural h vs NNUE h, plus a no-dedup ablation.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `h_struct(state: State) -> float`
- `markov()`
- `best_first(root, budget, prop, h, dedup=True)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int) -> None`

### scripts/bench_budget_alloc.py
Budget allocation: the magic estimator's first engine integration.

- `class _Timeout`
- `load_estimator()`
- `main(n_per: int, flat: int) -> None`

### scripts/bench_commute.py
Commutator-structure pruning (partial-order reduction, imported from model checking). Local rewrites on DISJOINT nodes commute: the search currently generates both orderings of every such pair and lets the transposition table eat the duplicate — paying full sympy price for the twin first. Canonical-order pruning refuses to GENERATE the non-canonical ordering: skip move m at state s when

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `make_move_filter(state: State, grand_expr)` — Canonical-order filter for expanding `state` (see module doc).
- `best_first(root, budget, prop, h, prune)`
- `main(n: int, budget: int) -> None`

### scripts/bench_compile.py
torch.compile impact benchmark: eager vs compiled vanilla vs compiled+lookup.

- `main() -> None`

### scripts/bench_control.py
Deconfounder for the hybrid 349/360: markov3 fixed-k3 (the engine.solve default) rerun on the same 24-cell matrix WITH today's new rules. The old markov3 reference (316) predates i_cyclic/i_unprod/ i_ansatz_exp/i_linear_basis/smoothing. If this control lands near 349, the operators explain the record and hybrid confidence adds ~nothing; if it lands well below, the LLM-gated k earns real credit.

- `class _Timeout`
- `main(n: int) -> None`

### scripts/bench_decoding.py
Benchmark vanilla greedy vs prompt-lookup vs speculative on real models.

- `vanilla_greedy(model, prompt_ids: list[int], max_new: int) -> tuple[list[int], int]`
- `timed(fn, warmup: int=1, repeats: int=3)`
- `main() -> None`

### scripts/bench_derivation.py
Rung-1 solve-rate bench + macro ablation (spec: macros earn a slot only if they win on solve-rate-per-node).

- `_solve_one(args) -> tuple[bool, int, int]` — Module-level worker (fork-pool picklable). Returns
- `run(levels: list[int], n: int, width: int, max_plies: int, max_nodes: int | None, use_macros: bool, kind: str, jobs: int | None=None, verify_p: float=1.0) -> None`

### scripts/bench_dispatch_race_v4.py
Dispatcher v4 adoption race: markov, policy, v3-routed, v4-routed on a fresh L3-L8 band. Bar (the FA Law): v4 must match the best arm's solves; wall breaks ties. Judgment-stack currency: v4 is the only router trained on the post-orbital engine (v3 predates i_sqrt_basis's log block and the trig(log) generators).

- `_route(disp_path: Path, expr)` — Replicates engine.solve's dispatcher gate (timeboxed probes).
- `_worker(arm: str, level: int, seed: int, q: 'mp.Queue') -> None`
- `main(n_per: int, seed_base: int) -> None`

### scripts/bench_distilled_draft.py
Distilled-draft speculative decoding: accept rate + tok/s, real models.

- `merge_all(model) -> None` — Fold every LoRALinear back into a plain Linear (zero overhead).
- `bench_spec(target, draft, ids, ref, label)`
- `main() -> None`

### scripts/bench_engine_regret.py
Engine-level regret: predict a DOOMED search from the live beam and abort early, banking the wall.

- `_worker(level: int, seed: int, budget: int, q: 'mp.Queue') -> None`
- `phase_labels(n_per_level: int, seed_base: int, out: Path) -> None`
- `_load(labels: Path)`
- `_xy(recs)`
- `phase_probe(labels: Path, epochs: int) -> None`
- `phase_sweep(labels: Path) -> None`

### scripts/bench_entropy_beam.py
Entropy-bonus beam selection (pre-registered, its own race).

- `class _Timeout`
- `_dist(a: list[float], b: list[float]) -> float`
- `diversity_select(candidates, width)` — Greedy max-min: seed with the eval-best, then repeatedly take
- `main(n: int, level: int, budget: int) -> None`

### scripts/bench_fib_restarts.py
Golden-angle restart diversity (Artin's fib thread, the legit version): restart i rotates a base ordering by the golden-angle stride (low-discrepancy: successive restarts maximally spread over orderings) vs iid random shuffles. Expectation calibrated by the Luby null: at 3 restarts, schedule/diversity effects may not bite. n=15, same seeds.

- `class _Timeout`
- `iid_proposer(seed: str)`
- `golden_proposer(seed: str, i: int)` — One fixed base shuffle per problem; restart i rotates it by the
- `run_restarts(root, budget, seed, kind_)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budgets: list[int]) -> None`

### scripts/bench_flash_prefill.py
Flash prefill (Metal) vs mx.fast.scaled_dot_product_attention, causal, prefill shapes. tq_tile sweep = the config-estimator rung's revival data (a config axis with real variance, unlike the 6-point GEMV space). mx.eval every timed iteration (the lazy-graph scar).

- `bench(f, it=50, warmup=10)`
- `main() -> None`

### scripts/bench_frontier.py
Expert-iteration curve point: engine-r1 (original proposer ckpt) vs engine-r2 (retrained on frontier harvest) on HELD-OUT L4 frontier-ish problems, prop3+HCE, budgets 100/200/400. Also the regression guard: quick L1-3 totals must stay within noise of r1's. Spec: 2026-07-07-expert-iteration-r2-design.md Task 3.

- `class _Timeout`
- `load_proposer(ckpt: str)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(r1: str, r2: str, n: int) -> None`

### scripts/bench_fused.py
The fused-architecture race (Artin's integration, 2026-07-08): bf with h = value head on the 0.5B trunk's hidden state, vs bf-nnue (20 hand features). Offline the trunk lost the ordering fight (+0.859 vs +0.937), but offline rho has under-predicted search before. Honest cost note printed per arm: the fused eval pays an LLM forward per node — if it wins solves but loses wall, that's the verdict too. Same cells/seeds as the 113/120 record races.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `load_fused(v2: bool=False)`
- `best_first(root, budget, prop, h)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, v2: bool=False) -> None`

### scripts/bench_fused_ce.py
Fused chunked CE vs naive full-logits CE at Qwen-0.5B head shapes.

- `run(fn, h, w, t, it=5)`
- `main() -> None`

### scripts/bench_gated.py
Policy-gated expansion race: does skipping un-predicted rule evaluations buy wall-time without costing solves?

- `class _Timeout`
- `make_gate(k: int, adaptive: bool=False)` — adaptive=True: Artin's 'the teacher can also participate' —
- `main(n_per: int, budget: int, k: int, adaptive: bool=False) -> None`

### scripts/bench_gweight.py
The Dijkstra component of Artin's Google-Maps analogy: our beam ranks by (almost) pure heuristic h; Dijkstra ranks by path cost g; A* by g+h. Sweep the g-weight (plies coefficient) in the eval: lambda in {0, 0.1 (current hce), 1, 5}. markov3 @ w2 engine, held-out seeds, n=15, budgets 25/50.

- `markov_proposer()`
- `eval_with_g(lam: float)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int) -> None`
- `class _Timeout`

### scripts/bench_hints_ab.py
Adoption A/B: where do the step model's hints come from?

- `_sketch_worker(s: str, q) -> None`
- `make_predicted_hinter()` — Layer-15 probe as a drop-in for _hints_isolated (same
- `main(n_per: int, budget: int, seed0: int, arm_names: list[str]) -> None`

### scripts/bench_hybrid.py
The hybrid cell (Artin's distillation question, 2026-07-07): markov RANKS, the 0.5B GATES k. We measured LLM-ranks+LLM-gates (328/360) and markov-ranks+fixed-k3 (316/360); markov-confidence was a null. If ranking is grammar and the GPU's real contribution is confidence, the hybrid should approach the champion at zero LLM ranking cost — the strongest possible statement of "the GPU buys confidence, not choice."

- `class _Timeout`
- `load_score_fn()`
- `make_hybrid_proposer(score_fn)` — Rank by the bigram dict; attach LLM scores IN MARKOV ORDER so
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int) -> None`

### scripts/bench_int4_config_sweep.py
Config estimator for the int4 dequant-GEMV kernel (Artin's rung: "can't the kernel packing itself be estimated?"). The learned-autotuner recipe: sweep configs honestly, the sweep IS the training data, a tiny net predicts latency from (shape, config) features, and the config it picks per shape is scored by REGRET vs the exhaustive-sweep oracle on held-out shapes (the FA Law with zero indirection: the oracle is the wall clock). Precedent: TVM/Ansor cost models.

- `run_kernel(variant, x, packed, sc, mn, gs)`
- `bench(f, it=100, warmup=15)`
- `sweep() -> list[dict]`
- `fit_and_score(rows: list[dict]) -> None`

### scripts/bench_int4_gemv.py
Fused int4 dequant-GEMV vs the incumbents, decode shapes (M=1).

- `bench(f, it=200, warmup=20)`
- `main()`

### scripts/bench_interference.py
Path-integral-inspired eval (physics night 3): Feynman's sum over histories says the classical path emerges by CONSTRUCTIVE INTERFERENCE — many nearby paths agree there. Best-first is the classical limit (one extremal path) and throws the interference data away: the transposition table already counts how many distinct derivation orderings arrive at each state. Amplitude = arrival multiplicity. Arms: bf-nnue (incumbent) vs bf-nnue with h' = h - w*log2(1+arrivals) (re-scored on re-arrival; a state many derivations converge on is a natural waypoint). Paired arms, one run (the methodology rule).

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `best_first(root, budget, prop, h, interference_w=0.0)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budget: int) -> None`

### scripts/bench_ksweep.py
Depth-vs-breadth sweep (Artin's hypothesis, 2026-07-07: breadth can be synthesized — cf. LazySMP). Random pruning at k in {1,2,3,5} vs full enumeration vs k=1 x R randomized restarts at EQUAL total node budget. No model: the random proposer isolates pure depth/diversity effects from move-choice quality (which bench_proposer.py measures).

- `class _Timeout`
- `random_proposer(seed: str)`
- `restart_search(root, total_budget: int, restarts: int, seed: str)` — k=1 deep dives with different orderings, budget split evenly;
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `_sweep_one(args) -> bool` — Module-level worker: one (problem, config) cell entry. SIGALRM
- `main(n: int, budgets: list[int], jobs: int | None=None) -> None`

### scripts/bench_kv_quant_decode.py
Quantized-KV decode attention: does the roofline ~4x show up?

- `bench(fn, *args, repeats=200)`
- `main() -> None`
- `_unpack(codes, scale)`

### scripts/bench_ladder.py
0.5B capability ladder: cold vs LoRA-tuned accuracy per rung.

- `format_chat(tok, prompt)`
- `make_generate_fn(model, tok, max_new_tokens=96)`
- `encode_example(tok, task)`
- `batches(examples, pad_id, batch_size, device, epoch)`
- `main() -> None`

### scripts/bench_lazy.py
Lazy expansion vs the L4 total-work wall. The profile said there is no single stall: timeouts are death by a thousand sympy calls — every node pays ALL ~20 rules, then the prior keeps 3. But the prior ranks by RULE NAME, known before any work: consult it first, apply rules one at a time in prior order, stop at k children. Same selection, a fraction of the sympy. Arms: eager (incumbent) vs lazy, bf-nnue, int L4.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `make_rankers()`
- `eager_children(s, prop, k=3)`
- `lazy_children(s, rule_rank, k=3)`
- `best_first(root, budget, expand, h)`
- `main(n: int, budget: int) -> None`

### scripts/bench_llm_gating.py
LLM wall-time gating: the budget-allocation slot retargeted to the currency that actually binds (RESULTS: node budget never binds — the 5v3 timeout story says WALL TIME with LLM calls does).

- `class _Timeout`
- `main(n_per: int, wall: int, thresh: float) -> None`

### scripts/bench_lookup_static.py
Prompt-lookup + StaticCache + CUDA graphs: the stacked benchmark.

- `main() -> None`

### scripts/bench_luby.py
Luby restart schedule vs equal-thirds (Artin's budget-reallocation thread). Luby (1,1,2,1,1,2,4,...) is provably within a log factor of the optimal restart policy without knowing the difficulty distribution. Same seeds as every race. Refs: k1x3 got 267/360.

- `class _Timeout`
- `luby(i: int) -> int` — 1-indexed Luby sequence.
- `random_proposer(seed: str)`
- `restarts_equal(root, budget, seed)`
- `restarts_luby(root, budget, seed, unit)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budgets: list[int]) -> None`

### scripts/bench_magic.py
The magic detector (physics night 3: Liouville 1835 as the Gottesman-Knill of integration). sympy's Risch implementation can PROVE an integrand non-elementary in ~10ms on our death-state shapes. A state carrying a certified non-elementary Integral node is dead WITHIN OUR OPERATOR CLOSURE (no rule merges integral nodes, so split non-elementary siblings can never recombine — the mathematical loophole is closed by the move set). Pruning it is a theorem per cut, not a heuristic.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `_risch_dead(integrand: sp.Expr) -> bool` — True only on a POSITIVE non-elementarity certificate.
- `is_dead(state: State) -> bool`
- `best_first(root, budget, prop, h, magic)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budget: int) -> None`

### scripts/bench_marb_v21.py
MARB v2.1 shared-dictionary, block-size, random-access, and >4 GiB streaming benchmark.

- `sha256_bytes(data: bytes) -> str`
- `build_frozen_corpora() -> dict[str, tuple[bytes, str]]`
- `bench_std_codec(name: str, raw: bytes, iters: int=2) -> dict`
- `run_axiom_marc_bench(in_path: Path, extra_args: list[str], iters: int=3) -> dict`
- `run_disk_random_reader_check(in_path: Path, extra_args: list[str]) -> dict`
- `main() -> int`

### scripts/bench_marb_v22_cdc.py
MARB v2.2 content-defined chunking (`--cdc`) benchmark (`MARB-V22-CDC-0`).

- `run_marc_bench(in_path: Path, args: list[str], iters: int=2) -> dict`
- `run_marc_compress_and_verify(in_path: Path, raw_bytes: bytes, args: list[str]) -> tuple[dict, str, dict]`
- `main() -> int`

### scripts/bench_marc_cpp_parity.py
Cross-language byte-for-byte parity & Release throughput benchmark between Python `llmopt/archive.py` and `axiom` C++23 `axiom-marc` (`ax::marc`).

- `_run_cpp_compress(bin_path: Path, raw: bytes, mode: int, order: int, allow_passthrough: bool, tmp_dir: Path) -> tuple[bytes, dict]`
- `_run_cpp_decompress(bin_path: Path, arc: bytes, tmp_dir: Path) -> bytes`
- `_run_cpp_bench(bin_path: Path, raw: bytes, mode: int, order: int, iters: int, tmp_dir: Path) -> dict`
- `main() -> None`

### scripts/bench_marc_syntax_ast.py
Pre-registered experiment MARC-SYNTAX-AST-0: evaluate lossless cross-grammar Lean certificate projection + multi-row cell-history dictionary (`MODE_SYNTAX_REWRITE_PPMC = 5`) against MARC v1 Mode 4, MARC v1 Mode 3, `gzip -9`, `bzip2 -9`, `lzma -9`, and `zstd -19`.

- `_zstd19(raw: bytes) -> bytes`
- `_eval_corpus(name: str, raw: bytes, source: str) -> dict`
- `main() -> None`

### scripts/bench_marc_v2_streaming.py
Benchmark MARC v2 (Mode 5 + MARB v1 streaming/parallel container) against gzip -9, bzip2 -9, lzma -9, zstd -19, and MARC v1, plus 5-rung symbolic-transition information-theory ablations and cross-language C++/Python Mode 5 parity checks.

- `sha256_bytes(data: bytes) -> str`
- `build_corpora() -> dict[str, tuple[bytes, str]]`
- `bench_std_codec(name: str, raw: bytes, iters: int=1) -> dict`
- `bench_axiom_marc(raw: bytes, extra_args: list[str], iters: int=2) -> dict`
- `run_ablation_ladder(name: str, raw: bytes) -> dict` — Measure the 5-rung symbolic-transition entropy reduction ladder.
- `verify_cross_language_mode5(sample: bytes) -> dict`
- `main() -> None`

### scripts/bench_markov.py
Markov prior IN-SEARCH race: rule-bigram scores (zero inference cost) driving propose_k=3 pruning, on the same held-out seeds as the proposer race. Reference totals (n=15): full+hce 265, rand3 277, prop3(LLM) 288, adapt-T0.1 300. If markov3 lands near 288, the LLM's pruning value is rule grammar and the wall-clock tax is optional.

- `class _Timeout`
- `build_prior()`
- `make_markov_proposer(unigram, bigram)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budgets: list[int], width: int=8) -> None`

### scripts/bench_markov_adaptive.py
The zero-GPU champion candidate: adaptive-k with MARKOV confidence. Entropy over the bigram's count-normalized distribution gates k (1..6). If this lands near adapt-LLM's 300/360, the entire champion engine needs no neural network at all. Reference totals (n=15): full 265, rand3 277, prop3-LLM 288, markov3 293, adapt-LLM 300.

- `class _Timeout`
- `build_prior()`
- `make_markov_adaptive(unigram, bigram, ks_seen)` — Scoring proposer + entropy policy in one: counts give both the
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budgets: list[int]) -> None`

### scripts/bench_math_archive.py
Evaluate MARC v1 lossless mathematical corpus compression against stdlib baselines (raw, gzip -9, bz2 -9, lzma -9) on 5 git-tracked mathematical corpora plus a deterministic incompressible pseudorandom control.

- `_bench_stdlib(name: str, raw: bytes, comp_fn, decomp_fn) -> dict`
- `_bench_marc(label: str, raw: bytes, mode: int, order: int=3) -> dict`
- `evaluate_corpus(name: str, raw: bytes, source_path: str) -> dict`
- `main() -> None`

### scripts/bench_metal_kernels.py
Benchmark llmopt Metal kernels vs unfused MLX ops and mx.fast.*

- `bench(fn, *args, repeats=200)`
- `main() -> None`

### scripts/bench_mlx_integration.py
End-to-end tokens/sec: stock mlx-lm vs llmopt fused-swiglu patch.

- `decode_tps(model, tok) -> float`
- `main() -> None`

### scripts/bench_nnue.py
The NNUE race: eval_fn=hce vs eval_fn=nnue inside the SAME search, held-out problems, fixed node budgets. Solve rate is the score — never training loss. Spec: 2026-07-07-nnue-eval-design.md.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_eval(path: str)`
- `_root(rng, level, kind)`
- `_check(kind, result_expr, truth)`
- `main(n: int, budgets: list[int], ckpt: str) -> None`

### scripts/bench_ode_engine.py
ODE engine rung 1 (the ENGINE-shaped physics rung; generator llmopt/mathgen/odes.py existed since the mathgen expansion but nothing ever consumed it).

- `_solve_int(expr)` — Subcontract an integral to the house engine; None if unsolved.
- `_engine_worker(kind: str, level: int, seed: int, q: 'mp.Queue') -> None`
- `_dsolve_worker(kind: str, level: int, seed: int, q: 'mp.Ueue') -> None`
- `run_arm(worker, kind, level, seed) -> dict`
- `main() -> None`

### scripts/bench_opcap.py
Cheap-simplify budgets (autopsy rung 4 candidate): the remaining int L4 failures are 10/11 WALL timeouts — expression-size economics, not missing operators. Lever: size-cap pruning — children whose count_ops exceeds cap are discarded before their sympy costs are paid. Arms: no cap / 300 / 150. Reports solves AND timeout counts per arm. bf-nnue + markov3 (the champion structural config), int L4, budget 400.

- `class _Timeout`
- `best_first(root, budget, prop, h, cap)`
- `_root(rng, level)`
- `main(n: int, budget: int) -> None`

### scripts/bench_population.py
Population LoRA (K adapters, one frozen base) vs K sequential runs.

- `load_model()`
- `make_data(k_total: int, step: int, rows: slice)` — One shared deterministic pool per step; arms take row slices —
- `train_arm(k: int, k_total: int, rows: slice, label: str)`
- `main() -> None`

### scripts/bench_pred_syndromes.py
Predicted syndromes: learn the Hints line, skip the mini-solve.

- `_label_worker(states: list[str], q) -> None`
- `phase_label() -> None`
- `_gen_worker(jobs: list[tuple[int, int]], q) -> None`
- `phase_label_gen(n_per: int=400) -> None` — Widen the label set with fresh generator roots, L2-L8.
- `phase_train() -> None`
- `_orbital_worker(states: list[str], q) -> None` — The generator sketch i_linear_basis would enumerate — atoms
- `phase_orbitals() -> None`
- `phase_train_emb(enrich: bool=False) -> None` — Round 3: frozen 0.5B embeddings as features (same bar/split).
- `phase_train_lora() -> None` — Round 5: LoRA-tune the encoder itself (frozen embeddings were

### scripts/bench_prefix_reuse.py
Radix prefix KV reuse on a real model: TTFT with a shared long prefix.

- `prefill_times(model, prompts, prefix_cache)` — Run prompts sequentially through the engine, timing each request's
- `main() -> None`

### scripts/bench_proposer.py
The proposer race: full enumeration vs model-proposed top-k vs random-k control, under HCE and NNUE evals, held-out problems. Solve rate at fixed node budget is the score; proposer inference time is wall clock, reported separately. Spec: 2026-07-07-move-proposer-design.md.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path='checkpoints/nnue_eval.pt')`
- `load_proposer(ckpt='checkpoints/proposer_lora.pt')`
- `random_proposer(seed_tag: str)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int, budgets: list[int]) -> None`

### scripts/bench_qmetal.py
Benchmark the fused Metal decode-and-multiply kernels on real arm C payloads (representative Qwen3.8-27B layer shapes) against the existing CPU path (canonical decode + numpy GEMV) and, as a reference only, mx.quantized_matmul int4 (a DIFFERENT 4-bit format with a different byte count; shown because it is the tuned Metal GEMV on this machine).

- `provenance() -> dict` — Code and library identity of the run: short HEAD, whether the tree was
- `main() -> None`

### scripts/bench_quant_schemes.py
Three-lane 4-bit quantization race on REAL model weights, scored in FUNCTION space (the house law: never score weights by weight distance).

- `capture(n_layers: int=6)` — fp32 weights + real input activations for a spread of linears.
- `_group(w)`
- `quant_uniform(w)`
- `_nf4_codes()`
- `quant_nf4(w)`
- `quant_awq_lite(w, x)`
- `main()`

### scripts/bench_record.py
The record attempt: every proven component in one search, first time. Best-first frontier (beat the beam 103v91) + NNUE h (113/120) + markov ranking (choice is grammar) + LLM entropy-gated k (the +15 confidence premium behind 349/360) + magic pruning (Liouville, replicated +1). Full 24-cell matrix, same seeds as every race. Standing record: hybrid beam 349/360 (96.9%), n=30-confirmed 694/720.

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `load_score_fn()`
- `record_search(root, budget, mk_prop, score_fn, k_policy, h)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n: int) -> None`

### scripts/bench_regret_resample.py
Regret-gated resampling (2026-07-11, Artin's thesis: 'the best skill is knowing when to regret/reconsider').

- `_gen_isolated(level: int, seed: int, wall: int=45)` — Fork-isolated make_integrate (sympy pathology #7, FIFTH call
- `_checked(problem, text) -> bool` — FORK-ISOLATED oracle call (sympy pathology #10, 2026-07-12):
- `load_model()`
- `build_prompt(tok, problem) -> str`
- `sample_with_states(tok, model, prompt: str, seed: int, abort_check=None)` — One sampled completion; returns (text, states, aborted,
- `phase_labels(n_problems: int, k: int, seed_base: int, out: Path) -> None`
- `phase_probe(labels: Path, epochs: int) -> None`
- `phase_race(n_problems: int, k: int, seed_base: int, thresh: float) -> None`
- `phase_pool(n_problems: int, seed_base: int, pool: int, out: Path) -> None` — Round 2, farm half: FULL traces only (no aborts), logging every
- `phase_sweep(problog: Path, k: int) -> None` — Round 2, judgment half: replay abort policies (threshold x

### scripts/bench_rotate_quantize.py
Rotation vs RTN quantization error (spec 2026-07-06, part a).

- `real_layers()`
- `synthetic()`
- `pad_pow2(w)` — Column-pad to the next power of 2 so hadamard applies; padding
- `main() -> None`

### scripts/bench_rule_basis.py
The universal-gate-set question (Artin, from Toffoli universality): what is the minimal rule basis that still generates our derivations? Leave-one-out ablation of every INT rule from the champion structural config (bf-nnue + markov3): a rule whose removal costs nothing is a non-generator (a dead gate — cf. d_quotient); the survivors are the domain's gate set. Runs the full-rules arm first as the paired baseline (methodology rule: one run, one machine state).

- `class _Timeout`
- `class NnueEval` (forward)
- `load_nnue(path: str)`
- `best_first(root, budget, prop, h, only_rules)`
- `_root(rng, level)`
- `main(n: int, budget: int) -> None`

### scripts/bench_stack_winners.py
Do the timeout campaign's winners COMPOSE? Lazy expansion (+2 solves, timeouts 4v10) and the magic detector (+1, 71 certified cuts) won independently; engine.solve() integration wants the interaction term. Four arms, paired, one run: classical / lazy / magic / both. bf-nnue + markov, the hard cells.

- `class _Timeout`
- `best_first(root, budget, expand, h, magic)`
- `main(n: int, budget: int) -> None`

### scripts/bench_stacked.py
Full-stack benchmark: radix prefix reuse + prompt-lookup + CUDA graphs.

- `diagnose_divergence(model, ref, out)` — At the first mismatch, measure the eager logit margin between the
- `timed(fn)`
- `main() -> None`

### scripts/bench_static.py
Static KV cache + CUDA graphs benchmark.

- `greedy_static(model, prompt_ids: list[int], max_new: int, *, compiled_step=None)` — Greedy decode with StaticCache: prefill once, then 1-token steps.
- `bench(fn, warmup=1, repeats=3)`
- `main() -> None`

### scripts/bench_step_diversity.py
Resample diversity at stuck states: is validity starved by sampling REDUNDANCY?

- `fewshot_rotations(fewshot: str) -> list[str]` — Rotate example blocks (split on blank lines); the instructions
- `main() -> None`

### scripts/bench_step_tokens.py
Bigger tokens for the LLM (Artin, 2026-07-12): the unit of generation becomes a whole derivation STEP — model emits a candidate rewrite of the current integral as sympy text, the ORACLE verifies the step before it stands (equivalence via differentiation, fork-safe), invalid steps are resampled. Regret at step boundaries, where the unit economics are verified-macro-token-sized, vs one-shot answers at equal token budget.

- `_hints_isolated(cur_s: str, wall: int=15) -> list[str]` — Rule-fire syndrome of a (possibly MODEL-written) expression —
- `_verify_step(prev_s: str, cand_s: str, q: 'mp.Queue') -> None` — Child: parse + equivalence check (diff both, simplify difference
- `verify_step(prev_s: str, cand_s: str, wall: int=15)`
- `load(adapter: str | None=None)`
- `_expr_mask(tok)` — Charset-constrained decoding v1 (Artin's GO after round 1:
- `sample(tok, model, prompt: str, seed: int, constrain: bool=False) -> tuple[str, int]`
- `sample_batch(tok, model, prompt: str, seeds: list[int], constrain: bool=False, temps: list[float] | None=None, return_logps: bool=False)` — B parallel sampled completions of the same prompt — the step
- `solve_chain(tok, model, integ: str, budget: int, seed0: int)` — Oracle-gated chain; returns (solved, verified_pairs,
- `main(n: int, seed_base: int, budget: int, adapter: str | None=None) -> None`

### scripts/bench_stitch_poc.py
Representation stitching, tier 1 (Artin's change-of-basis riff).

- `pooled_layers(model_name, texts, layers, dev, bs=16, ml=384)`
- `probe(X, Y, tr, te, seed=0)`
- `main() -> None`

### scripts/bench_syndrome_head.py
Syndrome head, payoff 3 (the re-aimed spec): does TRAINING-time rule-awareness improve step validity, with nothing said at inference?

- `build_examples(tok)` — phase_train's example building + class balance, verbatim, plus
- `train_arm(lam: float, out: Path) -> None`
- `evaluate(adapter: str)`
- `main() -> None`

### scripts/bench_syndrome_policy.py
Live race: syndrome-policy proposer vs markov prior (the current zero-NN engine's brain) at identical beam config. Pre-registered bar: policy arm solves >= markov arm on fresh problems (solve ties broken by wall-time — the policy costs ms/node vs the prior's ~0, so it must BUY something).

- `class _Timeout`
- `load_policy()`
- `make_policy_proposer(net, p)`
- `main(n_per: int, budget: int) -> None`

### scripts/bench_temp_race.py
Solve-level race: temperature ladder vs const 0.7 in real chains.

- `main(n_per: int, budget: int, seed0: int) -> None`

### scripts/bench_tree_verify.py
Tree verify vs linear prompt-lookup benchmark.

- `main() -> None`

### scripts/bench_triton_kernels.py
Benchmark llmopt Triton kernels vs unfused torch ops and torch SDPA.

- `bench(fn, *args, repeats=200)`
- `main() -> None`
- `bench_paged() -> None`

### scripts/bench_verify_fast.py
Fast wave-verifier: the three lossless levers, parity-benched.

- `_battery()`
- `main() -> None`

### scripts/bench_vge.py
Variational ground-state engine, rung-1 race (spec 2026-07-12).

- `main() -> None`

### scripts/bench_weight_anatomy.py
Weight anatomy: do closed-system (RL-climbed) weights LOOK different from imitation (SFT) weights?

- `composed(sd)` — {layer_idx, module: BA weight-space delta}
- `depth_profile(deltas)`
- `stable_rank(deltas)`
- `main() -> None`

### scripts/bench_zx.py
T-count rung-2 race: best-first over ZX rewrites (primitives + gadget macros + macro-greedy) vs greedy full_reduce, per-circuit. Pre-registered bar (spec): search beats greedy on >= 20% of seeded circuits, else the greedy oracle wins the domain and we say so. Outputs win/tie/loss on T-count, mean T per arm, and tensor verification on every search result (<= 8 qubits).

- `class _Timeout`
- `main(n: int, qubits: int, depth: int, budget: int, seed: str) -> None`

### scripts/bench_zx_r3.py
ZX rung 3: structured circuits + markov prior (spec ladder).

- `class _Timeout`
- `_toffoli_manual(c: Circuit, a: int, b: int, t: int) -> None`
- `structured_toffoli(qubits: int, n_tofs: int, rng: random.Random)`
- `rule_of(label: str) -> str`
- `extractable_tcount(state: ZXState) -> 'int | None'` — Rung 4's eval: T-count of the EXTRACTED circuit — the only
- `bf_extract(g0, budget: int, prior: 'dict | None'=None, k: int=3)` — Best-first on extractable T-count. Unextractable states may be
- `bf_markov(g0, budget: int, prior: dict, k: int=3)` — Best-first with bigram-ranked top-k expansion (the 293-dict,
- `harvest(n: int, qubits: int, n_tofs: int, budget: int) -> None`
- `race(n: int, qubits: int, n_tofs: int, budget: int) -> None`

### scripts/bench_zx_r5.py
ZX rung 5: phase-polynomial machinery (the literature's greedy-beater).

- `class _Timeout`
- `_teleported_circuit(c: Circuit) -> Circuit`
- `run_arm(arm: str, c: Circuit)`
- `main(n: int, qubits: int, tofs: int) -> None`

### scripts/bench_zx_r6.py
ZX rung 6: composition — does SEARCH around the phase-teleport macro beat the bare pipeline?

- `class _Timeout`
- `main(n: int, qubits: int, tofs: int, budget: int) -> None`

### scripts/bench_zx_r7.py
ZX rung 7: push the phase-teleport win — markov prior on the new move set, then bigger Toffoli nets.

- `class _Timeout`
- `harvest(n: int, qubits: int, tofs: int, budget: int) -> None`
- `race(n: int, qubits: int, tofs: int, budget: int) -> None`

### scripts/book.py
Programmatic booking — the /book ritual as a refusing machine.

- `class Refusal`
- `validate_marker(marker_path: Path) -> dict` — Fence 1: only clean, finished runs book. Absence is 'never
- `validate_gate_checksum(entry: str, marker: dict) -> None` — Fence 2: gate numbers book as DICTS, not totals — the dict
- `validate_weights_sha(entry: str, marker: dict) -> None` — Fence 3: a gate books WITH its weights sha (provenance rule
- `validate_statistical_fence(entry: str, marker: dict, entry_type: str, fence_acknowledged: bool) -> None` — Fence 4 (resolution law 2026-07-31): gate deltas < 1.5 sigma
- `append_entry(heading: str, entry: str) -> None` — Append-only, house heading format (SKILL.md step 1).
- `regen_index() -> None` — CALL the frozen results-cited script — never reimplement.
- `curate_index_row(heading: str, threads: list[str], links: list[str]) -> dict` — SKILL.md step 3: set threads/links on the new row, pop
- `main(argv: list[str] | None=None) -> int`

### scripts/build_gen7_diet.py
Gen-7 mass-targeted diet (Rung A of the epoch killer).

- `main() -> None`

### scripts/calibrate_hce.py
HCE calibration: does hce(state) predict solvability? (spec: 2026-07-06-hce-calibration-design.md — the chess-eval question, measured.)

- `spearman(xs: list[float], ys: list[float]) -> float` — Spearman rank correlation, average ranks for ties. Inline to
- `_root(rng: random.Random, level: int, kind: str) -> sp.Expr`
- `sample_states(levels: list[int], per_level: int, max_states: int, kind: str) -> list[State]` — On-policy: every candidate generated by real searches, deduped.
- `class _ProbeTimeout`
- `_alarm(signum, frame)`
- `probe(state: State) -> tuple[int | None, bool, bool]` — (nodes-to-solve or None, solved@small, timed_out).
- `main(levels: list[int], per_level: int, max_states: int, kind: str) -> None`

### scripts/cite_lookup.py
Fetch arXiv METADATA ONLY for a THEORY.md lineage citation.

- `_clean(s: str | None, cap: int=FIELD_CAP) -> str`
- `fetch(query: str, by_id: bool) -> list[dict]`
- `main() -> int`

### scripts/ckpt_census.py
Read-only checkpoint inventory, dependency graph, conservative classification, APFS physical-storage probe and family decision sheet (rehabilitation phase 2E).

- `sha256_file(p: Path, bufsize: int=1 << 22) -> str`
- `extent_map(p: Path)` — Every physical extent of a file as (logical_offset, device_offset,
- `shared_bytes(a, b) -> int` — Bytes of device address space two extent maps have in common.
- `extent_key(p: Path)` — (flags, contig, devoffset) of the first and middle logical
- `git_tracked(repo: Path) -> set[str]`
- `walk_tree(repo: Path, tree: str=CKPT) -> dict[str, dict]` — rel (inside the tree) -> row. Symlinks are recorded, never
- `_norm_token(tok: str) -> str`
- `scan_text_for_refs(text: str, source: str) -> list[dict]` — Every reference form in one text: full path tokens (globs and
- `strip_triage_entries(text: str) -> str` — Drop RESULTS entries that are storage-triage bookings (headings
- `_read(p: Path) -> str`
- `log_citation_sets(repo: Path, lock: dict) -> tuple[set[str], set[str]]` — (locked log paths, RESULTS-cited log tokens) so a log mention
- `_log_is_cited(rel: str, locked: set[str], cited: set[str]) -> str | None`
- `collect_references(repo: Path) -> dict[str, list[dict]]` — source group -> refs. Groups: results, docs, code, logs.
- `load_lock(repo: Path) -> dict`
- `load_evidence_pins(repo: Path) -> dict[str, str]` — path -> sha256 from the EVIDENCE.md pinned table.
- `load_manifest(repo: Path) -> dict[str, dict]`
- `parse_json_sidecar(repo: Path, rel: str)` — Parents named by a JSON sidecar under checkpoints/: every
- `_family(rel: str) -> str`
- `_is_receipt_name(name: str) -> bool`
- `build(repo: Path, tracked: set[str] | None=None, age_days: float=14.0, now: float | None=None, extra_trees: dict[str, Path] | None=None, remote_shas: dict[str, dict[str, str]] | None=None, probe_physical: bool=True) -> dict`
- `load_codemap_classes(repo: Path) -> dict[str, str]` — basename -> CODEMAP class from docs/CODEMAP.md table rows.
- `_families(inv, classification, groups, edges, copies, now, dyn_by_family=None)`
- `_summary(inv, classification, groups, tracked, mismatches, unresolved)`
- `baseline(repo: Path, tree: str=CKPT) -> dict[str, dict]`
- `compare_baseline(before: dict, after: dict) -> dict`
- `_gb(b)`
- `write_outputs(result: dict, out: Path, repo: Path, base_before: dict, base_after: dict) -> None`
- `main(argv=None) -> int`

### scripts/ckpt_manifest.py
ckpt_manifest.py — checkpoint manifest for the curated tree.

- `sha256(path, bufsize=1 << 20)`
- `scan(base)`
- `main()`

### scripts/ckpt_plan.py
Phase 2F preparation: resolve the dynamic checkpoint path sites the census could not evaluate, tell producers from consumers, and write a file-by-file plan for every row the census did not freeze. Executes nothing: no delete, move, clone or relink happens here or anywhere until Artin reads the plan and gives a per-step GO.

- `_hole_name(m) -> str`
- `parse_site(line: str, source: str, lineno: int) -> dict | None` — One code line -> {source, line, text, holes, regex, role}, or
- `_typed(values, kind)`
- `_merge(vals: dict, name: str, values, kind: str) -> None` — Union across multiple assignments; a default anywhere makes the
- `variable_values(text: str) -> dict[str, dict]` — name -> {"values": [...], "kind": "literal" | "default"}.
- `expand_typed(site: dict, vals: dict[str, dict]) -> dict | None` — {"names": [...], "kind": "exhaustive" | "default"} or None when a
- `expand(site: dict, vals: dict[str, dict]) -> list[str] | None` — Every exact path the site can produce, or None if a hole is
- `collect_sites(repo: Path) -> list[dict]`
- `load_codemap(repo: Path) -> dict[str, str]`
- `build_plan(repo: Path, inventory_path: Path, copies: dict) -> dict`
- `render_markdown(plan: dict) -> str`
- `main(argv=None) -> int`

### scripts/claim_lint.py
Lint DRAFT verdict/analysis prose before it books.

- `main() -> int`

### scripts/consolidate_mathnative.py
Self-distillation consolidation (post-climb strategy item B).

- `main(src: str, out: str, lr: float, cap: int, d: int, layers: int, ffn: int, heads: int, seed: int) -> None`

### scripts/control_round.py
Control round: retrain on the EXACT rounds-2/3 diet, gate it.

- `main() -> None`

### scripts/convert_diet_prefix.py
Materialize the gen-4 diet as paired prefix/infix jsonl files — native-transformer rung 1 (spec 2026-07-25-native-transformer).

- `main() -> None`

### scripts/eval_mathnative.py
Phase-1 gate: does the from-scratch 19M reach 1% step validity at L2-3 (the 0.5B's historical starting point)?

- `sample_wave(model, tok, prompt_ids, seeds, dev, max_new=120)`
- `_diet_roots() -> set[str]` — Every cur string in the training diet (whitespace-stripped) —
- `main(ckpt: str, levels: tuple[int, ...], unseen: bool, d: int=384, layers: int=8, ffn: int=1536, heads: int=6) -> None`

### scripts/eval_pruned_moe.py
Accuracy-vs-pruning chart for a routing-masked MoE (MLX).

- `evaluate(model, tok, problems) -> float`
- `main() -> None`

### scripts/eval_ruler.py
RULER long-context eval against a real HF model.

- `main() -> None`

### scripts/expert_iter_steps.py
Step-level expert iteration (the repo's founding long-term goal, first concrete round; step-tokens measured 5/30 vs one-shot 0/30 at 5% step validity — this trains the 5%).

- `_chain_worker(level: int, seed: int, q: 'mp.Queue') -> None`
- `phase_chains(n_per_level: int, seed_base: int, levels=(2, 3, 4, 5), min_pairs: int=1, append: bool=False) -> None` — min_pairs: keep only chains with >= this many steps — round 1
- `_reverse_worker(level: int, seed: int, q: 'mp.Queue') -> None` — The REVERSE ENGINE (Artin, 2026-07-12): make_integrate draws
- `phase_reverse(n_per_level: int, seed_base: int, levels=(4, 5, 6, 7, 8)) -> None`
- `_magic_buckets(states: list[str]) -> dict` — Fork-isolated IN CHUNKS (one wedging state must not poison the
- `_magic_chunk(states: list[str]) -> dict`
- `_coeff_worker(seed: int, q: 'mp.Queue') -> None` — Coefficient-discipline pairs (round 5; the Arena's finding
- `phase_coeff(n: int, seed_base: int) -> None`
- `_ode_chain_worker(kind: str, seed: int, q: 'mp.Queue') -> None` — Second continent (2026-07-13, the closed-system thesis): ODE
- `phase_ode_chains(n: int, seed_base: int, out_path: str='data/ode_chains.jsonl') -> None`
- `phase_skips() -> None` — Macro-distillation (Artin's COCONUT riff, 2026-07-12): skip
- `phase_train(epochs: int, lr: float, out: Path=ADAPTER) -> None`

### scripts/expert_loop.py
Autonomous expert-iteration loop driver (spec: docs/superpowers/specs/2026-07-12-step-expert-iteration-design.md). Round = evaluate -> mine -> train -> gate; state on disk; tripwires halt the loop. All sympy touches forked (pathologies #7/#8/#10).

- `evaluate(tok, model, levels, n_per, seed_base, budget=768)` — Frontier scan: solve rate per level (stop below 20%), overall
- `frontier(sb: dict, n_per: int) -> int` — Highest level in the 20-80% solve band; else highest evaluated.
- `gate_verdict(prev: dict, new: dict, frontier: int) -> tuple[bool, str]` — PROMOTE iff no level <= frontier regresses by more than 2
- `mine_round(round_no: int, F: int, sb: dict, seed_base: int, n_mine: int=60) -> tuple[int, int]` — On-policy chains from evaluation + engine chains at F (and F-1
- `run_round(round_no: int) -> str`
- `main(max_rounds: int) -> None`

### scripts/farm_algebra.py
Curriculum v2: farm the algebra/simplification shard (riff ledger 2026-07-15, staged curriculum pretraining — the L4-starvation fix).

- `_poly(rng, deg, cmax=9)` — Random polynomial with small nonzero-lead integer coeffs.
- `_opaque(rng, level)` — Opaque composition factor (never expanded): f(inner poly).
- `gen(family, level, i)`
- `main() -> None`

### scripts/farm_l4_calc.py
Curriculum v2.1: L4-targeted calculus shard (the residue fix).


### scripts/farm_v22.py
v2.2 diet farm — the autopsy-aimed shard (2026-07-17).

- `in_language(text: str) -> bool`
- `main(levels, n_per, part, parts, out, oneply_levels=(4, 5), oneply_cap=ONEPLY_CAP_FRAC) -> None`

### scripts/figlib.py
SUPERSEDED 2026-08-11 by llmopt/lab/figstyle.py + llmopt/lab/figures.py.

- `_color(name: str, i: int) -> str`
- `_save(fig, name: str, png: bool=False) -> Path`
- `_style(ax, title: str, ylabel: str)`
- `grouped_bars(name: str, bins: list[str], series: dict[str, list[tuple[int, int]]], title: str='', png: bool=False) -> Path` — series: label -> [(solved, total) per bin]. Percent bars,
- `lines(name: str, xs: list, series: dict[str, list[float]], title: str='', xlabel: str='', ylabel: str='', png: bool=False) -> Path` — series: label -> y values over shared xs. Direct end-labels,

### scripts/fold_book.py
fold_book — the /fold-book chain: fold a draft, lint it, THEN book it, with every stage gated on a real exit code and no partial fold ever reaching the ledger.

- `run(cmd, label)`
- `main(argv=None)`

### scripts/gen_catalog.py
gen_catalog.py — regenerate data/catalog/models.jsonl (EXHAUST, not evidence).

- `cited_names(repo_root)`
- `walk_targets(ckpt_root)`
- `load_jsonl(path)`
- `cross_check_manifest(repo_root, rows_by_path)` — Raise on sha disagreement with the frozen manifest (confirmed/).
- `main(argv=None)`

### scripts/gen_codemap.py
Generate docs/CODEMAP.md: the move-gate inventory of scratch/ and scripts/ (adopted from the Grok structure review, 2026-08-06; law upgraded 2026-09-29, curation stage 2). One row per top-level file: how documents cite it, how code reaches it, a mechanically derived class, and the filename family. The class ladder is observable facts only, no curation:

- `_tracked() -> set[str] | None` — Repo-relative paths git knows about, or None if git is unusable.
- `family(name: str) -> str`
- `_read(p: Path) -> str`
- `class Repo` (rel, ok, expand, inventory, docs, code)
- `cite_counter(text: str, names: set[str], stems: dict[str, str], prose: bool=True) -> Counter` — Citations of inventory names in one document: exact filename
- `_call_name(node: ast.Call) -> str`
- `_consts(node: ast.AST) -> list[str]`
- `_prose_nodes(tree: ast.AST) -> set[int]` — ids of string constants that are docstrings or bare expression
- `py_edges(text: str, names: set[str], stems: dict[str, str]) -> tuple[set[str], set[str], set[str]]` — (imported, invoked, mentioned) inventory names reached by one
- `_names_in_string(s: str, names: set[str], stems: dict[str, str]) -> set[str]`
- `sh_edges(text: str, names: set[str], stems: dict[str, str]) -> tuple[set[str], set[str]]` — (invoked, mentioned) for shell-like text (.sh, .cmd, skill docs):
- `build(root: Path=ROOT, tracked: set[str] | None='auto') -> list[dict]` — One dict per inventory file with every evidence field the map
- `render(rows: list[dict]) -> tuple[str, dict[str, int]]`
- `write_if_changed(path: Path, text: str) -> bool` — Atomic write (tmp + os.replace) only when the content differs.
- `main(argv: list[str] | None=None) -> int`

### scripts/gen_dispatch_labels.py
Dispatcher-net labels: which brain wins each problem (2026-07-10, chasing the router's oracle ceiling — 127/130 vs threshold's 124).

- `_syndromes(expr: sp.Expr) -> list[float]`
- `_worker(job, q)`
- `main(n_per: int, seed_base: int, workers: int, out: Path) -> None`

### scripts/gen_dispatch_labels_v2.py
Dispatcher v2 labels: disagreement-oversampled farming.

- `_syndromes(expr: sp.Expr) -> list[float]`
- `_run(root, prop)`
- `_worker(job, q)`
- `main(n_per: int, seed_base: int, workers: int, out: Path, levels: list[int] | None=None) -> None`

### scripts/gen_figures_web.py
Render the web figures: SVG from docs/figures.json, PNG via Chrome.

- `page(svg: str, w: int, h: int) -> str` — Wrap the SVG with @font-face pointing at the vendored files, so
- `chrome_available() -> bool`
- `capture(svg: str, w: int, h: int, png: Path) -> bool`
- `svg_size(svg: str) -> tuple[int, int]`
- `png_size(path: Path) -> tuple[int, int] | None` — Width and height from the PNG IHDR chunk, or None if the file is
- `pixel_diff(a: Path, b: Path) -> tuple[int, int]` — (number of differing pixels, max channel delta) between two PNGs;
- `pixels_equal(a: Path, b: Path) -> bool`
- `chrome_version() -> str | None`
- `capture_record(out: Path) -> dict | None`
- `figures(spec: dict) -> list[str]`
- `write(spec_path: Path, out: Path, findings: Path, raster: bool=True) -> int`
- `check(spec_path: Path, out: Path, findings: Path, raster: bool=True) -> int`
- `main(argv: list[str] | None=None) -> int`

### scripts/gen_frontier.py
Magic-maximizing generation (frontier mining): draw a large candidate pool, score each with the estimator (microseconds), keep the ones predicted HARD-BUT-SOLVABLE, and measure whether selection actually concentrated difficulty.

- `_draw(chunk, q)`
- `_solve_worker(item, q)`
- `_solve_batch(items, workers)`
- `main(pool: int, keep: int, workers: int, out: Path, seed_base: int=970000) -> None`

### scripts/gen_index.py
Generate scripts/INDEX.md: one entry per python file in scripts/, scratch/, and llmopt/ — module docstring first paragraph + top-level function/class signatures (AST, no imports executed). Run after adding scripts so future sessions grep one file instead of re-reading (or re-writing) code that already exists.

- `sig(fn: ast.FunctionDef) -> str`
- `entry(path: Path) -> str | None`
- `render() -> str`
- `write_if_changed(path: Path, text: str) -> bool` — Atomic write (tmp + os.replace) only when the content differs.
- `main(argv: list[str] | None=None) -> int`

### scripts/gen_lake.py
Regenerate the Parquet lake (data/lake/) from the lab's jsonl/file exhaust.

- `main() -> int`

### scripts/gen_magic_labels.py
Magic-estimator labels: (root features, ground-truth hardness).

- `_worker(level: int, seed: int, budget: int, q: 'mp.Queue') -> None`
- `solve_isolated(level: int, seed: int, budget: int, wall: 'int | None'=None) -> 'dict | None'`
- `_run_parallel(jobs, walls, budget, f, workers: int) -> int` — N isolated workers at once — labeling is embarrassingly
- `_estimator_order(jobs: list) -> 'tuple[list, dict]'` — Artin's active-labeling move (2026-07-09): the estimator
- `main(per_level: int, budget: int, out: Path, levels, seed_base: int=700000, guided: bool=False, workers: int=1) -> None`

### scripts/gen_mathgen_pins.py
Freeze the mathgen generator's observable output into tests/fixtures/mathgen_pins.json (rehabilitation phase 2C, step 1).

- `_isolated(kind: str, level: int, seed: int, wall: float)`
- `_case(kind, level, seed, prompt, answer, **extra)`
- `build() -> dict`
- `main(argv=None) -> int`

### scripts/gen_phase_c_plots.py
Generate all 12 Phase C publication-grade PNG figures (`fig_c01` .. `fig_c12`) directly from the committed strict-JSON receipts in `logs/research_2026_12_07c/`.

- `_load(name: str) -> dict`
- `plot_01_mdl_trajectories(fmdl_json: dict, out_dir: Path) -> Path`
- `plot_02_twopart_decomposition(fmdl_json: dict, out_dir: Path) -> Path`
- `plot_03_regularization_vs_complexity(fmdl_json: dict, out_dir: Path) -> Path`
- `plot_04_mod17_commutativity(fmdl_json: dict, out_dir: Path) -> Path`
- `plot_05_shared_abstraction(slt_json: dict, out_dir: Path) -> Path`
- `plot_06_param_gauge_func_divergence(slt_json: dict, out_dir: Path) -> Path`
- `plot_07_exact_hessian_eos(slt_json: dict, out_dir: Path) -> Path`
- `plot_08_slt_rlct(slt_json: dict, out_dir: Path) -> Path`
- `plot_09_dimprec3_and_bernstein(dp_json: dict, out_dir: Path) -> Path`
- `plot_10_qwen_complex_representation(qc_json: dict, out_dir: Path) -> Path`
- `plot_11_2d_zonotope_refinement(dp_json: dict, out_dir: Path) -> Path`
- `plot_12_scale_transfer_matrix(out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_d_addendum_krylov_plots_and_tables.py
Generate receipt-driven Phase D Addendum figures (`fig_d13`..`fig_d16`) and programmatic Markdown summary tables from `logs/research_2026_12_07e/krylov_representation0_and_operator_cost0.json`.

- `_setup_style() -> None`
- `plot_fig_d13(rec: dict[str, Any], out_dir: Path) -> Path`
- `plot_fig_d14(rec: dict[str, Any], out_dir: Path) -> Path`
- `plot_fig_d15(rec: dict[str, Any], out_dir: Path) -> Path`
- `plot_fig_d16(rec: dict[str, Any], out_dir: Path) -> Path`
- `generate_markdown_tables(rec: dict[str, Any], out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_d_plots_and_tables.py
Receipt-driven figure and Markdown-table generator for Phase D (`§2J`, `§18`).

- `_set_style() -> None`
- `_load_receipts() -> dict[str, Any]`
- `_gen_figures(rc: dict[str, Any], out_dir: Path) -> list[str]`
- `_gen_markdown_tables(rc: dict[str, Any], out_dir: Path) -> Path` — Emit programmatic Markdown tables directly from JSON receipts (`0` hand-typed numbers).
- `main() -> None`

### scripts/gen_phase_e_plots_and_tables.py
Generate 10 high-resolution publication figures for Phase E directly from the 6 committed JSON receipts in `logs/research_2026_12_08/`.

- `_load(name: str) -> dict`
- `main() -> None`

### scripts/gen_phase_f_plots.py
Receipt-derived figure generator for Phase F (`logs/research_2026_12_09/*.json`).

- `_setup_style() -> None`
- `_load_receipts(receipt_dir: Path) -> dict[str, dict]`
- `plot_f01_reconciliation_and_lean(r1: dict, out_dir: Path) -> Path`
- `plot_f02_shared_rational_krylov(r2: dict, out_dir: Path) -> Path`
- `plot_f03_hankel_and_mori_zwanzig(r2: dict, out_dir: Path) -> Path`
- `plot_f04_chaos_precision_horizon(r3: dict, out_dir: Path) -> Path`
- `plot_f05_koopman_vs_composition_dag(r3: dict, out_dir: Path) -> Path`
- `plot_f06_grokking_and_microlm_atlas(r4: dict, out_dir: Path) -> Path`
- `plot_f07_belief_geometry_and_hankel(r5: dict, out_dir: Path) -> Path`
- `plot_f08_portfolio_and_mdl_phase_diagram(r5: dict, out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_g_plots.py
Generate all 8 Phase G publication figures strictly from committed JSON receipts in `logs/research_2026_12_10/*.json` (`0` hardcoded experimental numbers, `0` user-home paths).

- `_load_json(name: str) -> dict[str, Any]`
- `_setup_style() -> None`
- `plot_g01(r_rec: dict[str, Any], out_dir: Path) -> Path`
- `plot_g02(r_hilb: dict[str, Any], out_dir: Path) -> Path`
- `plot_g03(r_hilb: dict[str, Any], out_dir: Path) -> Path`
- `plot_g04(r_rt: dict[str, Any], r_rec: dict[str, Any], out_dir: Path) -> Path`
- `plot_g05(r_rt: dict[str, Any], out_dir: Path) -> Path`
- `plot_g06(r_nl: dict[str, Any], out_dir: Path) -> Path`
- `plot_g07(r_nl: dict[str, Any], out_dir: Path) -> Path`
- `plot_g08(r_sm: dict[str, Any], out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_h_plots.py
Receipt-driven figure generator for Phase H (`2026-12-10h`): Reads ONLY the 4 committed JSON receipts in `logs/research_2026_12_10h/*.json` (`0` hardcoded or re-simulated numbers) and renders 8 publication PNG figures into the requested output directory.

- `_load(name: str) -> dict`
- `generate_all_plots(out_dir: Path) -> list[Path]`
- `main() -> None`

### scripts/gen_phase_i_plots.py
Generate 8 publication-grade receipt-driven figures for Phase I (`§§2–14`) directly from the committed JSON receipts under `logs/research_2026_12_10i/`.

- `_load(name: str) -> dict`
- `generate_all_plots(out_dir: Path) -> list[Path]`
- `main() -> None`

### scripts/gen_phase_j_plots.py
Generate all 8 publication-grade Phase J figures directly from the 5 committed JSON receipts in `logs/research_2026_12_11j/` (`0` hardcoded experimental values).

- `_load(name: str) -> dict`
- `main() -> None`

### scripts/gen_phase_k_plots.py
Generate all 8 publication-grade Phase K figures directly from the 5 committed JSON receipts in `logs/research_2026_12_11k/` (`0` hardcoded experimental values).

- `_load(name: str) -> dict`
- `main() -> None`

### scripts/gen_phase_l_plots.py
Generate all 8 publication-grade Phase L figures directly from the 5 committed JSON receipts in `logs/research_2026_12_12l/` (`0` hardcoded experimental values).

- `_load(name: str) -> dict`
- `main() -> None`

### scripts/gen_phase_m_plots.py
Generate all 8 publication-grade Phase M figures directly from the 5 committed JSON receipts in `logs/research_2026_12_12m/` (`0` hardcoded experimental values).

- `_load(name: str) -> dict`
- `main() -> None`

### scripts/gen_phase_n_addendum2_figures.py
Generate the four publication-grade 3-panel figures for Phase N Precision Addendum II directly from the committed JSON receipts under `logs/research_2026_12_13n_addendum2/`.

- `_setup_style() -> None`
- `render_fig_nb01(sa: dict, out_dir: Path) -> Path`
- `render_fig_nb02(sa: dict, out_dir: Path) -> Path`
- `render_fig_nb03(sb: dict, out_dir: Path) -> Path`
- `render_fig_nb04(sb: dict, out_dir: Path) -> Path`
- `main() -> int`

### scripts/gen_phase_n_addendum_plots.py
Generate all 4 Phase N Addendum publication figures directly from the committed JSON receipts under `logs/research_2026_12_13n_addendum/*.json` (`0` hardcoded experimental numbers, `0` machine-local paths).

- `_load_json(name: str) -> dict`
- `_style_rc() -> None`
- `build_all_figures(out_dir: Path) -> list[Path]`
- `main() -> None`

### scripts/gen_phase_n_plots.py
Generate all 8 Phase N publication figures directly from the committed JSON receipts under `logs/research_2026_12_13n/*.json` (`0` hardcoded experimental numbers).

- `_load_json(name: str) -> dict`
- `_style_rc() -> None`
- `build_all_figures(out_dir: Path) -> list[Path]`
- `main() -> None`

### scripts/gen_phase_o_figures.py
Generate the 6 multi-panel publication figures for Phase O directly from the 6 committed JSON receipts under `logs/research_2026_12_14o/`.

- `_load(name: str) -> dict[str, Any]`
- `_setup_style() -> None`
- `gen_fig_o01(r1: dict[str, Any], r2: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_o02(r2: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_o03(r3: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_o04(r4: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_o05(r5: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_o06(r6: dict[str, Any], out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_p_figures.py
Generate the 6 multi-panel publication figures for Phase P directly from the 6 committed JSON receipts under `logs/research_2026_12_15p/`.

- `_load(name: str) -> dict[str, Any]`
- `_setup_style() -> None`
- `gen_fig_p01(r1: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_p02(r2: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_p03(r3: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_p04(r4: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_p05(r5: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_p06(r6: dict[str, Any], out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_q_figures.py
Generate the 6 multi-panel publication figures for Phase Q directly from the 6 committed JSON receipts under `logs/research_2026_12_15q/`.

- `_load(name: str) -> dict[str, Any]`
- `_setup_style() -> None`
- `gen_fig_q01(r1: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_q02(r2: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_q03(r3: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_q04(r4: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_q05(r5: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_q06(r6: dict[str, Any], out_dir: Path) -> Path`
- `main() -> None`

### scripts/gen_phase_r_figures.py
Generate the 6 multi-panel publication figures for Phase R directly from the 6 committed JSON receipts under `logs/research_2026_12_17r/`.

- `_load(name: str) -> dict[str, Any]`
- `_setup_style() -> None`
- `gen_fig_r01(r1: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_r02(r2: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_r03(r3: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_r04(r4: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_r05(r5: dict[str, Any], out_dir: Path) -> Path`
- `gen_fig_r06(r6: dict[str, Any], out_dir: Path) -> Path`
- `main() -> int`

### scripts/gen_policy_labels.py
Per-state syndrome-policy labels (the qLDPC decoder, generalized from the root to EVERY node of the winning derivation).

- `_syndromes(expr: sp.Expr) -> list[float]`
- `_worker(row: dict, q: 'mp.Queue') -> None`
- `main(labels: Path, out: Path, workers: int, include_unsolved: bool=False) -> None`

### scripts/gen_prereg_adjudication_pins.py
Freeze the adjudicator's output on every historical pre-registration that has a booked observations document (rehabilitation phase 2D, step 1).

- `_sha(path: Path) -> str`
- `adjudicate_pair(prereg_rel: str, obs_rel: str) -> dict` — Run both the library path and the CLI on one pair.
- `build() -> dict`
- `main() -> int`

### scripts/gen_proposer_data.py
Winning-path (state, legal moves, chosen move) triples for proposer SFT. Every row is verifier-approved: it comes from a SOLVED search, so the chosen move provably leads to a solution. Spec: 2026-07-07-move-proposer-design.md.

- `class _Timeout`
- `_root(rng, level, kind)`
- `path_rows(root: sp.Expr) -> list[dict]` — Replay the winning history move-by-move, recording the legal
- `main(per_cell: int, split: str, exclude_file: str | None) -> None`

### scripts/gen_readme.py
Rewrite generated regions in README.md from ledger truth.

- `counts() -> dict[str, int]`
- `render() -> str`
- `render_figure(fig_text: str) -> str` — Rewrite the honesty_ledger part values and the claim count in
- `main() -> int`

### scripts/gen_receipt_lock.py
Content-address every receipt path a booked entry cites.

- `expand_braces(text: str) -> list[str]`
- `sha256(p: Path) -> str`
- `cited_paths() -> dict[str, str]` — path -> source. "results" = cited in RESULTS.md prose (absence
- `build() -> dict`
- `make_payload(fresh: dict, old_payload: dict, accept: str | None, changed: list[str]) -> dict` — The lock file body. Without --accept the previous `_last_accept`
- `check_view(fresh: dict, old: dict) -> dict` — The portable subset of a lock: rows the REPOSITORY carries.
- `absent_results_receipts(rows: dict) -> list[str]` — Paths a booked RESULTS entry cites that exist on no checkout:
- `report_absent(rows: dict) -> None`
- `write_if_changed(path: Path, text: str) -> bool` — Atomic write (tmp + os.replace) only when the content differs.
- `main() -> int`

### scripts/gen_regret_labels.py
Regret/corrective labels (DAgger-style, Artin's 'make it regret the wrong node' — hindsight credit assignment made mechanical).

- `_syndromes(expr)`
- `_worker(job, q)` — Policy-guided search over one problem; every VISITED state gets
- `main(n_per: int, workers: int, out: Path, levels: list[int] | None=None, seed_base: int=980000) -> None`

### scripts/gen_results_index.py
Generate/refresh docs/results-index.jsonl from RESULTS.md.

- `slug(title, date)`
- `infer_type(title)`
- `infer_threads(title)`
- `extract_files(body: str) -> list[str]` — Sorted unique repo paths cited in an entry body.
- `load_index(path: Path) -> dict[str, dict]` — Existing index rows keyed by id ({} when the file is absent).
- `build_entries(results_text: str, old: dict[str, dict]) -> list[dict]` — One row per `## ` entry of RESULTS, merged with the curated
- `render(entries: list[dict]) -> str`
- `write_if_changed(path: Path, text: str) -> bool` — Atomic write (tmp + os.replace) only when the content differs.
- `main(argv: list[str] | None=None) -> int`

### scripts/gen_scoreboard.py
Generate docs/SCOREBOARD.md from results-index.jsonl: the entries whose index row carries a hand-curated `verdict` field and no `superseded_by`, grouped by first thread, newest first.

- `render() -> str`
- `main() -> int`

### scripts/gen_syndrome_labels.py
Syndrome-decoder labels (Artin's qLDPC riff, 2026-07-09): the rule-fire bits are syndrome extraction (cheap local checks that localize how a state deviates from the solvable subspace); a CODE also decodes — syndrome pattern -> which correction to apply. Here: re-solve known-solved problems recording the FIRST RULE of the winning derivation, so a tiny net can learn syndrome -> opening move.

- `_worker(row: dict, q: 'mp.Queue') -> None`
- `main(labels: Path, out: Path, workers: int) -> None`

### scripts/grow_mathnative.py
Gen-6 arm B: grow the champion 45M -> ~55M, function-preserving.

- `main() -> None`

### scripts/harvest_champion.py
Champion harvest: winning paths from the CURRENT best structural engine (engine.solve: markov3 @ w2, all autopsy rules, smoothing) on fresh problems. Motivation: the prior-pollution null — a mined prior inherits the policy quality of its paths, so the proper re-mine needs paths from an engine at least as strong as the prior's user, and no such harvest exists post-rules. Output rows feed the prior re-mine (and future proposer training).

- `class _Timeout`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `path_rows(root, history)`
- `main(per_cell: int) -> None`

### scripts/harvest_frontier.py
Expert-iteration round 2, harvest phase (spec: 2026-07-07-expert-iteration-r2-design.md).

- `class _Timeout`
- `load_proposer()`
- `random_proposer(seed: str)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `_run(root, wall, **kw)`
- `path_rows(root, history)`
- `main(per_cell: int) -> None`

### scripts/list_uncurated.py
Print the oldest uncurated ledger entries (candidates for FINDINGS).

- `main(n: int=20) -> None`

### scripts/liverun.py
liverun — the mechanical live-run interlock (BOARD live-run law, 2026-09-09). A registered scientific run is wrapped so that, while it is live, an atomic sentinel exists in the shared git directory and the pre-commit hook (scripts/liverun_precommit.sh, installed at .git/hooks/pre-commit) refuses every commit in every checkout that shares that git directory (the main checkout and all its worktrees).

- `git(*args, cwd=None)`
- `common_dir(cwd=None)`
- `lock_path(cwd=None)`
- `sentinel_name(lp)` — The sentinel named relative to the git common dir (its parent), never as an absolute home path.
- `worktree_role(wt)` — The locator role of a worktree directory: main for the primary worktree, repair for *-repair, else its name.
- `now()`
- `pid_alive(pid)`
- `receipt(run_id, row, root)`
- `arm(run_id, worktree, cwd)`
- `disarm(run_id, lp, rec, rc, cwd)`
- `cmd_run(a)`
- `cmd_status(a)`
- `cmd_recover(a)`
- `main()`

### scripts/log_hygiene.py
Print-only log hygiene planner (reviewer design, handoff 2026-08-11-0).

- `build_citation_set(results_path: Path) -> set[str]` — One pass over RESULTS.md: every `logs/...` token becomes a citation.
- `is_cited(rel: str, cites: set[str], basenames: set[str] | None=None) -> bool` — True if rel or any parent dir of rel appears in the citation set,
- `cited_basenames(results_path: Path) -> set[str]` — Basenames of every *.log/*.jsonl-looking token in RESULTS,
- `is_receipt(name: str) -> bool`
- `classify_one(rel: str, mtime: float, cites: set[str], age_days: float, now: float | None=None, basenames: set[str] | None=None) -> tuple[str, str]` — Return (class, reason) for one logs/-relative path.
- `scan(root: Path, cites: set[str], age_days: float, basenames: set[str] | None=None) -> list[dict]`
- `consolidation_map(root: Path) -> list[dict]` — Grep scripts/ + scratch/ (top level, minus scratch/leancheck) for
- `print_plan(rows: list[dict], cmap: list[dict], out=sys.stdout) -> None`
- `main(argv=None) -> int`

### scripts/markov_eval.py
Absorbing-Markov eval (Artin's Markov thread, part 2): bucket states by coarse structure, estimate P(solve | bucket) from fast probes, use -P(solve) as eval_fn. A probability-theoretic eval raced against HCE's hand-tuned weights — both model-free.

- `class _Timeout`
- `build_markov_proposer()`
- `bucket(expr: sp.Expr) -> tuple` — Coarse structural key: (n_unsolved, ops-quartile, deepest-kind).
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `main(n_probe: int, n_race: int, with_nnue: bool=False) -> None`

### scripts/markov_prior.py
Markov bigram move-prior (Artin's question: 'can't Markov chains predict certain things?'). Rule-name bigram from winning paths: after rule R at the parent ply, which rule tends to win next? Zero neural nets, a dictionary of counts — the embarrassingly-cheap control for the O1 distillation question: if this matches the LLM proposer's move accuracy, the 0.5B is mostly memorizing rule GRAMMAR, not reading expressions.

- `rule_of(label: str) -> str`
- `main() -> None`

### scripts/math_engine_cli.py
Build 01 Unified Math Engine CLI (`scripts/math_engine_cli.py`).

- `execute_fixture(fixture_path: Path) -> dict[str, Any]` — Solves and independently verifies a JSON fixture file across any of the 4 engine domains.
- `main() -> None`

### scripts/mine_highways.py
Highway mining (Artin's contraction-hierarchy analogy): recurring rule n-grams in winning paths = macro-move candidates with traffic data. Analysis only — promotion to actual macros is a future spec.


### scripts/mine_prior_update.py
Re-mine the markov prior after adding rules (2026-07-10).

- `class _Timeout`
- `main(n_per: int, seed_base: int, wall: int) -> None`

### scripts/moe_router_stats.py
Measure MoE router domain bias: math prompts vs general prose.

- `general_corpus(n)`
- `math_corpus(n)`
- `instrument(model, n_experts)` — Patch the sparse-MoE block CLASS so every forward also records
- `run_corpus(model, tok, prompts, stats, state)`
- `main() -> None`

### scripts/obs_from_receipt_0s.py
0S receipt -> typed observations, with no hand transcription.

- `observations(row: dict) -> dict`
- `main() -> int`

### scripts/obs_from_receipt_0t.py
QWEN-WHOLE-0T compile receipt -> typed observations.

- `probe_baselines() -> dict` — Worst-case pooled op per family:codec from the probe receipts.
- `observations(summary: dict) -> dict`
- `main() -> int`

### scripts/obs_from_receipt_ex6b43knife.py
Observations adapter for PRE-REG EX6-B43-KNIFE-0.

- `rows(path)`
- `main(run_dir)`

### scripts/obs_from_receipt_ex6depth.py
Observations adapter for PRE-REG EX6-DEPTH-0.

- `rows(path)`
- `demand_excess_band(demand)` — Per band: z1 outside-fraction minus mean(z2,z3) fraction.
- `main(run_dir)`

### scripts/obs_from_receipt_ex6depth1.py
Observations adapter for PRE-REG EX6-DEPTH-1.

- `rows(path)`
- `main(run_dir)`

### scripts/obs_from_receipt_ex6temporal.py
Observations adapter for PRE-REG EX6-TEMPORAL-0.

- `rows(path)`
- `main(run_dir)`

### scripts/plot_gt1_crest.py
GT-1 crest small-multiples — the gallery Wanted figure (2026-08-08).

- `_git_head() -> str`
- `render(mode: str) -> Path`
- `main() -> None`

### scripts/plot_identity_crest.py
The identity-era figure the gallery lacked (2026-08-08 pass).

- `render(mode: str) -> str`
- `main() -> None`

### scripts/plot_neurons.py
Neuron-geometry plots for the micro-model program (docs/assets).

- `sha8(path: str) -> str`
- `repo_head() -> str`
- `provenance_line(ckpts) -> str`
- `torch_svd_top2(X)`
- `neuron_matrix(ckpt: str, key_sub: str)`
- `project(W, method: str)`
- `scatter(ax, xs, ys, mag, title, cmap, vmin=None, vmax=None)`
- `main() -> None`

### scripts/probe_depth.py
Depth anatomy: WHERE in the stack does the rewrite decision form?

- `main(ckpt: str, d: int, layers: int, ffn: int, heads: int, n: int) -> None`

### scripts/qualify_marc_heldout.py
Blind held-out generalization qualification of shipped MARC v1 (PRE-REG MARC-HELDOUT-QUAL-0).

- `_load_lines_slice(path: Path, start: int, end: int) -> bytes`
- `build_heldout_fixtures() -> list[tuple[str, str, str, bytes]]` — Return list of (name, category, source_desc, raw_bytes).
- `_mb_s(n_bytes: int, elapsed_s: float) -> float`
- `_bench_external_or_stdlib(name: str, raw: bytes, comp_fn, decomp_fn) -> dict`
- `_zstd_compress(raw: bytes) -> bytes`
- `_zstd_decompress(blob: bytes) -> bytes`
- `_bench_marc_arm(label: str, raw: bytes, mode: int, order: int=3) -> dict`
- `main() -> None`

### scripts/qwen_chat.py
Local greedy chat with the qualified Qwen3.8-27B arm C on this Mac (QWEN-INFERENCE-BASELINE-0): the command-line face of llmopt.lab.qserve.

- `_report(res, load_s=None)`
- `summarize_turns(turns: list) -> dict` — Operational accounting derived from the recorded turn results only
- `resolve_mode(thinking_flag: bool, no_thinking_flag: bool, effort)` — The CLI's configuration: no flags = thinking on at low effort (VERDICT
- `main() -> int`

### scripts/recover_receipt.py
Restore ONE booked receipt whose file exists on no checkout.

- `class Refuse`
- `sha256_file(p: Path) -> str`
- `git(root: Path, *args: str) -> subprocess.CompletedProcess`
- `live_run_sentinel(root: Path) -> Path | None` — The liverun sentinel if a registered run is live (any worktree
- `is_primary_worktree(root: Path) -> bool`
- `booked_line(results: Path, digest: str) -> int | None`
- `check(root: Path, source: Path, dest: str, digest: str) -> dict` — Run every refusal check; return the lock row for dest.
- `restore(root: Path, source: Path, dest: str, digest: str, origin: str) -> dict`
- `main(argv: list[str] | None=None) -> int`

### scripts/render_anim.py
Render driver for the animation triplets (banked repair, 2026-08-13).

- `run(cmd: list[str], env: dict | None=None) -> None`
- `build(stem: str, mode: str) -> None`
- `main() -> None`

### scripts/render_gallery.py
The gallery driver: every [R] render's invocation, recorded.

- `class Entry`
- `render_compare(e: Entry, outdir: Path) -> list[str]` — Two checkpoints side by side, one projection method each,
- `render_entry(e: Entry, outdir: Path=OUTDIR) -> list[str]`
- `main() -> None`

### scripts/render_hero_neurons.py
CLI for the README hero: llmopt.lab.anatomy dot views.

- `main() -> None`

### scripts/repro_moe_gt1.py
Portable faithful reproduction runner for MOE-GT-1-R4, R5, and R6.

- `sha256_file(path: Path) -> str`
- `run_suite(suite: str, out_dir: Path) -> None`
- `main() -> None`

### scripts/results_query.py
Query docs/results-index.jsonl (the RESULTS.md index).

- `repro(rows, entry_id: str) -> int`
- `show(e, mark='')`

### scripts/rjob.py
rjob — job-ID-based remote/local run management (2026-08-01).

- `sh(cmd)` — One transport call. Local: bash here. Remote: via wsl.sh run.
- `check_jid(jid)`
- `launch(jid, cmd)`
- `status()`
- `tail(jid, n='20')`
- `kill(jid)`
- `clean(jid)`
- `main()`

### scripts/run_w16b_blind_clean_subprocess.py
Execute Phase W16b Blind Proposer in an Isolated Clean Subprocess BEFORE Touching `evaluator_only/`.

- `_bits_from_int(val: int, width: int) -> list[int]` — Convert rule integer `val` to truth-table bit array `[tt[0], tt[1], ..., tt[width-1]]`
- `build_anonymous_blind_suite() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]` — Construct 20 anonymous truth-table tasks spanning:
- `main() -> int`

### scripts/sol_enrich_results.py
Build Sol's maturity-enriched, read-only copy of the results index.

- `_sections(entries: list[dict]) -> dict[str, str]`
- `_refs(value) -> list[str]` — The curated index contains both scalar and list link fields.
- `_topic(title: str) -> str`
- `_resolved_preregs(entries: list[dict]) -> dict[str, str]`
- `_evidence(text: str, pattern: re.Pattern, fallback: str) -> str`
- `_is_self_retraction(title: str) -> bool` — Whether retirement language applies to this entry, not its object.
- `_retires_amended_target(title: str) -> bool` — Whether this entry acts on an amended target's standing.
- `_impact(entry: dict) -> int` — Transparent ranking proxy, not a scientific importance judgment.
- `enrich() -> list[dict]`
- `write_summary(entries: list[dict]) -> None`
- `main() -> None`

### scripts/sol_generate_tables.py
Generate adoptable read-only tables from Sol's enriched index.

- `_refs(value) -> list[str]`
- `_entry_row(entry: dict) -> str`
- `main() -> None`

### scripts/step_grpo.py
GRPO at the frontier band — sustained RL over verified steps.

- `collect_groups(tok, model, n_groups: int, seed0: int)` — Walk chains with the current policy; keep mixed waves.
- `logp_new(tok, model, group, device)` — Teacher-forced logp of each stream's completion under the
- `gate_eval(adapter: str)`
- `main(cycles: int, groups_per_cycle: int=GROUPS_PER_CYCLE, skip_baseline: bool=False, start_from: str='checkpoints/step_lora.pt') -> None`

### scripts/step_grpo_micro.py
Phase 2: GRPO from birth — the math-native 19M climbs on the Mac.

- `collect(model, tok, dev, n_groups, seed0)`
- `logp_new(model, tok, g, dev)`
- `main(cycles: int, src_path: str | None=None, out_path: str | None=None, d: int=384, layers: int=8, ffn: int=1536, heads: int=6, groups_n: int=GROUPS) -> None`

### scripts/study_adaptive_geometry_superposition_and_multiview.py
Phase I `§§3, 4, 6 ADAPTIVE-GEOMETRY-0-SPARSE-SUPERPOSITION-0-AND-MULTIVIEW-0`: Driver script executing:   1. `ADAPTIVE-REPRESENTATION-GEOMETRY-0` (§3): Coifman-Wickerhauser dyadic Haar-Walsh      best-basis DP exactness check (`677/677` cuts at `N=16`) + 9-diagnostic pre-fit      geometry routing across `16` tasks and `6` dispatch arms (`0` unused fitter calls      in selective arms).   2. `SPARSE-REPRESENTATION-SUPERPOSITION-0` (§4): `7` multi-family dictionary, residual      specialist, patch, and neural arms + Elhage et al. (2022) classical frame superposition      against Welch coherence bounds with dense (`s=20`) and correlated (`rho=0.995`) negative      controls.   3. `MULTIVIEW-MATHEMATICAL-DISCOVERY-0` (§6): `V1..V5` comparison separating deterministic      transform accessibility on fixed `N=32` samples (`0` extra queries) from extra real,      derivative-jet, and complex-circle oracle queries + nodal-vanishing non-identifiability.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_adaptive_operator_runtime_search_and_stability.py
Phase G Priority 2 & Priority 3 (`§7 ADAPTIVE-OPERATOR-RUNTIME-0`, `§18A WOBS`, `§8 MATHEMATICAL-SEARCH-EVAL-0`, & `§9 REPRESENTATION-STABILITY-FRONTIER-0`, `100%` `scipy`-free):

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_lfsr_bits(taps: tuple[int, ...], degree: int, init_state: list[int], length: int) -> np.ndarray`
- `build_16_heldout_runtime_workloads() -> list[AdaptiveWorkloadSpec]`
- `_train_disjoint_pure_feature_router() -> tuple[np.ndarray, list[str], float]` — Train a ridge-regularized multi-class linear router on 24 DISJOINT synthetic tasks
- `run_adaptive_operator_runtime_suite() -> dict[str, Any]`
- `build_10_search_and_stability_problems() -> list[MathSearchProblem]`
- `_train_disjoint_search_value_heuristic() -> tuple[np.ndarray, float]` — Train a 4-weight linear node-ranking heuristic on 20 synthetic expression-rewrite pairs
- `run_math_search_and_stability_frontier_suite() -> dict[str, Any]`
- `main() -> None`

### scripts/study_amgm_isoperimetric_butterfly_and_qwen38_parity.py
Phase K `PRE-REG AMGM-ISOPERIMETRIC-0-BUTTERFLY-0-AND-QWEN38-PARITY-HYBRID-HOLO-1`: Executes:   1. `AMGM-ISOPERIMETRIC-RESOURCE-GEOMETRY-0`, `CONSTRAINT-ELIMINATING-COORDINATES-0`,      `SPECTRAL-RESOURCE-ISOTROPY-0`, & `SENSITIVITY-HETEROGENEITY-ROUTER-0` (`§7` & Addendum `§§1-3`).   2. `STRUCTURED-BASIS-ECONOMY-0` & `SIGN-BUTTERFLY-OPERATOR-0` (`§6`, `QuaRot` `arXiv:2404.00456`).   3. Read-Only `Qwen3.8-27B` Full-Layer 454-Token Vendor Parity, Cold `WQPK\x01` Bit-Packing,      Fair Component & Un-Interleaved Semantic-Slice Allocation (`prefix3..5` 46 tokens AND `corpus`      356 tokens), `QWEN38-HYBRID-PAIR-JACOBIAN-1`, & `QWEN38-HOLOMORPHIC-COMPLEX-STEP-0` (`§8`).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_arithmetic_tensor_geometry_multispace_and_lean_q.py
Phase Q — Suite 1 Driver: `PRE-REG PHASE-Q-SUITE-1-ARITHMETIC-TENSOR-GEOMETRY-LOWER-BOUNDS-MULTISPACE-AND-LEAN-192`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_axiom_difficulty_replication.py
Native `axiom` replication and audit of historical SymPy difficulty records.

- `_load_axiom_sym()`
- `fork_sympy_check_antideriv(ans_sstr: str, integrand_sstr: str, timeout_s: float=3.0) -> str` — Fork-isolated SymPy antiderivative check (house rule: NEVER SIGALRM on SymPy).
- `pearson_r(xs: list[float], ys: list[float]) -> float`
- `spearman_rho(xs: list[float], ys: list[float]) -> float`
- `run_leg_a(ax) -> dict` — Leg A: Verify 200 retained solved transitions from data/step_chains.jsonl.
- `run_leg_b(ax) -> dict` — Leg B: Replay 200 historical SymPy rule sequences via pure-native axiom_sym.replay_verify.
- `run_leg_c_stratified(ax) -> dict` — Leg C1: 360 stratified L1..L8 problems (45 per level) solved pure-natively.
- `run_leg_c_router_autopsy(ax) -> dict` — Leg C2: All 130 rows of data/router_autopsy.jsonl vs 125/130 union ceiling.
- `main() -> int`

### scripts/study_axiom_rational_int_v2.py
Native `axiom` rational integration (Horowitz-Ostrogradsky + Descartes quartics) and difficulty-estimation replication (`AXIOM-RATIONAL-INT-1`).

- `_load_axiom_sym()`
- `fork_sympy_check_state_diff(cur_sstr: str, nxt_sstr: str, timeout_s: float=3.0) -> str` — Fork-isolated SymPy verification that d/dx(cur - nxt) == 0 with zero residual Integral
- `pearson_r(xs: list[float], ys: list[float]) -> float`
- `run_leg_a(ax) -> dict`
- `run_leg_b(ax) -> dict`
- `run_leg_c_stratified(ax) -> dict`
- `run_leg_c_router_autopsy(ax) -> dict`
- `main() -> int`

### scripts/study_basis_comp_blind_chart_coupled_ode_curv_and_gen.py
Phase N `PRE-REG BASIS-VS-COMP-0-BLIND-CHART-1-COUPLED-ODE-1-CURV-TRACK-0-AND-GEN-0`: Executes:   1. `BASIS-INCOMPRESSIBILITY-VS-COMPOSITIONAL-COMPLEXITY-0` (`§16`) &      `GENERATOR-UNDERSTANDING-VS-INFORMATION-RETENTION-0` (`§27`):      6 cross-basis archetypes across 10 cold-serialized executable representations + raw table      fallback + blind unsupplied-family discovery, and exact mutual-information chain-rule      decomposition `I(Theta; Z) = I(T(Theta); Z) + I(Theta; Z | T(Theta))` across 5 representation      contracts evaluated on in-domain, OOD domain extrapolation, and counterfactual parameter edits.   2. `BLIND-EXECUTABLE-CHART-SWITCH-1` (`§17 & §3.3`) &      `BLIND-COUPLED-ODE-LOG-RESONANCE-1` (`§18` — Banked Study Executed):      100% zero-analytical-init, zero-fixture-RHS autonomous chain-rule chart-switching integrator      tested across 8 ODEs (including wrong-exponent proposals and regular no-benefit controls),      and 18-system blinded ODE singularity discovery (`S01..S18`) resolving Phase M's `S06`, `S11`,      and `S13` alongside autonomous 2D polynomial log-resonances and misleading regular peaks.   3. `DYNAMIC-CURVATURE-SUBSPACE-TRACKING-0` (`§24`) &      `PROBE-COMPLETE-LAW-CERTIFICATION-0` (`§25 & §3.5`):      6 live-timed curvature-refresh policies across slow rotation, Davis–Kahan spectral-gap closure,      and abrupt regime shocks; `B05` balanced `0.0` global vs `0.2493` local minimum, `B14` Lanczos      negative-curvature escape, and randomly permuted unique IDs in `LOCAL` cycle coloring; and      exact probe completeness `k_min(F)` across 8 linear operator families vs invisible nullspace twins.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_belief_geometry_portfolio_learned1_and_mdl_frontier.py
Phase F Priority 7 & Priority 8: - `§3.4` Portfolio & `MathIR` Re-Audit (`13/24` unconditional `EXACT_IDENTITY` vs `1/24`   `CONDITIONAL_IDENTITY` `G14`, `NUMERICALLY_VALIDATED_APPROX` vs real `mpmath.iv`   `CERTIFIED_TARGET_APPROX`, `N=48` vs `N=96` side-by-side, and `P08` high-frequency   deterministic analytic beating recovered above Nyquist `N=256`), - `§12 BELIEF-STATE-GEOMETRY-0` (6 controlled HMM/OOM processes incl. `Mess3` fractal belief   simplex `Shai et al. NeurIPS 2024` and `Even Process`, multi-resolution box-covering with   ground-truth 0D/1D/2D controls & bootstrap CI, prefix-suffix Hankel `H_{u,v} = P(uv)`   concentration `Denis, Gybels & Habrard JMLR 2016`, and held-out belief probing vs causal   residual belief-subspace transplantation on `Tiny_MicroLM`), - `§13 REPRESENTATION-PORTFOLIO-LEARNED-1` (16-family + `WABS` extended registry and genuine   Pre-Fit Top-K observation-feature routing `Arm E_pre_K1` / `Arm E_pre_K2` fitting only   routed candidates vs `Arm D_fit_all` across 20 held-out multi-domain tasks), - `§14 GENERATOR-DISCOVERY-DEPTH-0` & `§15 MDL-IDENTIFIABILITY-FRONTIER-1` (8 discrete   generators x 7 coders with 100% independent decoder-side causal round-trip verification,   separating compact description existence from search accessibility, plus 7-threshold 2D   phase diagrams with bootstrap uncertainty and `UNRESOLVED` regions).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_section_3_4_portfolio_and_g24_reaudit() -> dict[str, Any]`
- `_train_tiny_microlm_on_hmm(proc_hmm, seed: int=20261209, n_steps: int=320) -> nn.Module`
- `_extract_last_layer_hidden(model: nn.Module, seqs_t: torch.Tensor) -> torch.Tensor`
- `run_belief_state_geometry_0() -> dict[str, Any]`
- `_extract_universal_task_routing_features(task_spec: dict[str, Any]) -> np.ndarray` — Fast `O(N)` universal 12-feature task descriptor spanning continuous 1D/2D,
- `run_representation_portfolio_learned_1() -> dict[str, Any]` — Benchmark the 16-family interoperable portfolio across 16 held-out multi-domain tasks,
- `_generate_lfsr_seq(taps: list[int], seed_bits: list[int], length: int) -> np.ndarray`
- `run_generator_discovery_depth_and_mdl_frontier() -> dict[str, Any]`
- `main() -> None`

### scripts/study_bidirectional_search_and_tangent_adjoint.py
Phase I `§§7, 8 BIDIRECTIONAL-SEARCH-0-AND-TANGENT-ADJOINT-DUALITY-0`: Driver script executing:   1. `BIDIRECTIONAL-MATH-SEARCH-0` (§7): Domain-guarded relational forward & backward      rewrite search across `12` tasks (`shortest depth 2..6`, including multi-branch      non-invertible pre-images and fail-closed rejection of `sqrt(x^2) -> x` on `[-2, 2]`)      comparing `7` search strategies.   2. `TANGENT-ADJOINT-DUALITY-0` (§8): Continuous and discrete `<a(T), eta(T)> = <a(0), eta(0)>`      pairing conservation on double-pendulum regimes; `7` differentiation methods across      `(n, m)` dimension crossovers against `mpmath-70`; `sqrt(K)`-checkpointed reverse adjoint      vs catastrophic naive backward state inversion `Phi_{-T}(x(T))`; and adjoint-guided      precision allocation vs uniform 8-bit quantization.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_bitwise_hierarchical_residue_and_multiscale_arith.py
Driver for Phase R Suite 2: Bitwise Hierarchical Exact Arithmetic 64..65,536 Bits vs. GMP/MPFR/ax::bigint (Addendum §5), Residue-Native Multi-Channel RNS Execution (Addendum §6), Multiscale Residual & Expansion Arithmetic (Addendum §7), and State Reconstruction vs. Observable Preservation Precision Separation (Addendum §8).

- `_sha256_file(path: Path) -> str`
- `main() -> int`

### scripts/study_blind_law_optimizer_port_ham_scaling_versionspace_and_meta.py
Phase M `PRE-REG BLIND-LAW-OPT-1-PORT-HAM-1-AMORT-SCALING-0-VERSIONSPACE-0-AND-LOCAL-GLOBAL-0`: Executes:   1. `BLIND-LAW-OPTIMIZER-QUALIFICATION-1` (`§16` & `§3.5`): 100% live-timed (`0` modeled multipliers),      zero-fixture-ID black-box `(f, grad, hv)` oracle pipeline across `14` tasks incl. adversarial      `eps`-broken symmetries, `S_n` projected-oracle Newton vs spontaneous symmetry-breaking saddles,      and stationary indefinite saddle escape.   2. `PORT-HAMILTONIAN-NATURAL-PRECOND-1` (`§17`): `4 Geometries x 3 Dynamics = 12-Cell` factorial +      nonlinear MLP function discovery + `M = 1..16` multi-purpose amortization crossover.   3. `OPERATOR-AMORTIZATION-SCALING-LAWS-0` (`§18` & Foundation AI): `Q^*(n, r, eps)` across      `n = 512..8192`, 2D Kronecker Sylvester baseline, non-amortizable controls, and `WQOT\x02`      `d = 4..24` companion vs orthonormal Arnoldi-Hessenberg conditioning cliff.   4. `INFORMATION-GAIN-VERSION-SPACE-SEARCH-0` (`§19` & `§3.5`), `LOCAL-GLOBAL-CONSTRUCTIBILITY-0` (`§20`),      and `BOUNDED-META-REPRESENTATION-SELECTION-0` (`§21`, `physics/0004057`).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_cad_mod3_exact_quotient_large_irka_and_auto_bounds.py
Phase L `PRE-REG CAD-MOD3-2-ROBUST-EMBED-0-EXACT-QUOTIENT-0-LARGE-IRKA-0-AND-BOUNDS-0`: Executes:   1. `CAD-WEAK-TIE-CURVE-MOD3-2` (`§10`): 100% exact `Fraction` Simplicial CAD +      Self-Certifying Bernstein-Farkas Positivstellensatz across the 34 Stage-3 bilinear orbits      (`19 / 34` Stage-3 orbits -> `26,268 / 26,565 = 98.8820%` of 1-layer `p = 3` width-2 ReLU,      isolating the projective blow-up corner obstruction `w_1 = 0, w_2 = 0, w_1 = w_2`).   2. `ROBUST-REPRESENTATION-EMBEDDING-0` (`§9`): separating expressive, precision-robust,      gradient-discoverable, and byte-economical capacity on `p = 17`.   3. `EXACT-QUOTIENT-MULTIPLICITY-0` (`§14`): root-clustering-free companion-matrix `WQOT\x02`,      exact `Q[t]` Yun square-free factorization, `mpmath.iv` interval enclosure, and `240 B` raw      (`254 B` framed) active-mode spectral-factor baseline across clustered & defective spectra.   4. `SPARSE-PRECONDITIONED-IRKA-LARGE-N-0` (`§15`): `n = 8,192` sparse preconditioned BiCGSTAB /      pentadiagonal LU IRKA, `Sym(A)` accretivity vs Hurwitz audit (`PL_CERT_8`), finite wall-clock      break-even `Q*_wall`, and fresh cold-subprocess `WMOB\x01` verification (`0.0` diff).   5. `AUTONOMOUS-CERTIFIED-MATH-BOUNDS-0` (`§16`): autonomous quotient-degree lower bounds +      exact `Q[x, a]` cross-multiplication & `Fraction` Sturm interval denominator certification.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_causal_law_emergence_grokking4k_precision_and_lie_mobius.py
Phase P Suite 4 Driver — Flagship B 7-Level Causal Mathematical Law Emergence, Deconfounded Matched-Triple Sample-vs-Feature Alignment, 4,000-Step Grokking & Redundancy-Absorption Trajectories, Precision-Aware Learning Feedback Loop, and Lie-Bracket Normalized Optimizer Mobius (`§§1, 3.5, 3.6, 6–9, 18, 19`).

- `main() -> None`

### scripts/study_certified_adaptive_engine_resistor_schur_and_mesh_hpt.py
Phase O — Suite 3 Driver: `PRE-REG PHASE-O-SUITE-3-CERTIFIED-ADAPTIVE-ENGINE-RESIDUAL-RUNTIME-RESISTOR-AND-MESH-HPT`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_cold_subprocess_cli_qualification() -> dict[str, Any]` — Qualify `scripts/adaptive_math_engine_cli.py` in fresh cold OS subprocesses across
- `main() -> None`

### scripts/study_challenges_2a_2h_and_qwen_s16_perm.py
Controlled empirical & formal verification of Report Challenges §2A–2H, Native C++23 `axiom_sym.to_lean_rootsum` parity + Lean 4 (`v4.33.0-rc2`) kernel qualification, and Bounded Read-Only `QWEN38-S16-OUTLIER-PERM-0` (`§10`).

- `_sha256_bytes(b: bytes) -> str`
- `_binom_exact_two_sided_mcnemar(n10: int, n01: int) -> float`
- `_spearman_midrank(x: np.ndarray, y: np.ndarray) -> float`
- `_dp_levels_16(count: np.ndarray, ssum: np.ndarray, ssq: np.ndarray, k_lv: int=16) -> np.ndarray` — Exact optimal K-level scalar solver matching `scratch/qwen_family_probe.py:dp_levels`.
- `_e8m0_np(wb_f32: np.ndarray) -> np.ndarray` — Exact `scratch/qwen_stream_probe.py:e8m0` on `[..., 128]` float32 blocks.
- `_quantize_s16_frozen_levels(w_f32: np.ndarray, levels_f32: np.ndarray) -> np.ndarray` — Exact `S16` block-128 E8M0 quantization with a frozen 16-level codebook.
- `_encode_s16_full_dp(w_f32: np.ndarray) -> tuple[bytes, np.ndarray]` — Exact full `enc_s16` (`scratch/qwen_whole0t.py:141-181`) refitting 16 DP levels.
- `main() -> None`

### scripts/study_chaos_precision_horizon_and_koopman.py
Phase F Priority 3 & Priority 6: - `§7 CHAOS-PRECISION-HORIZON-0` (8 dynamical fixtures across regular, quasi-periodic, and   chaotic regimes; QR-renormalized Benettin Lyapunov spectra with step-halving convergence;   5-precision horizon curves `fp16 / bf16 / fp32 / fp64 / mpmath-100` vs Foundation D   conditional `ln(2)/lambda` slope & 3 breakdown regimes; 6 prediction contracts x 8 representations), - `§8 KOOPMAN-REPRESENTATION-0` (Koopman linearity & composition identities; exact 3D finite   nonlinear invariant closure `Brunton et al. 2016 arXiv:1510.03007` + rational Krylov on the   closed Koopman generator vs unclosed chaotic polynomial/Fourier/rational/EDMD/delay-DMD   spectral pollution; explicit `O(k)` `MathIR` composition DAG vs degree-`2^k` expanded   polynomial coefficient explosion and `float64` catastrophic cancellation at `k >= 6`).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_double_pendulum_rhs(state: np.ndarray, g: float=9.81) -> np.ndarray` — Exact nonlinear Lagrangian ODE for planar equal-mass, equal-length (`m1=m2=1, l1=l2=1`)
- `_double_pendulum_energy(state: np.ndarray, g: float=9.81) -> float`
- `_lorenz63_rhs(state: np.ndarray, sigma: float=10.0, rho: float=28.0, beta: float=8.0 / 3.0) -> np.ndarray`
- `_lorenz63_jac(state: np.ndarray, sigma: float=10.0, rho: float=28.0, beta: float=8.0 / 3.0) -> np.ndarray`
- `_rk4_step(rhs: Callable[[np.ndarray], np.ndarray], y: np.ndarray, dt: float) -> np.ndarray`
- `_benettin_qr_lyapunov_ode(rhs: Callable[[np.ndarray], np.ndarray], y0: np.ndarray, dt: float, burn_steps: int, meas_steps: int, jac_fn: Callable[[np.ndarray], np.ndarray] | None=None) -> dict[str, Any]` — QR-renormalized Benettin Lyapunov spectrum estimator with transient burn-in.
- `_cast_scalar_prec(val: float, prec: str) -> float`
- `_logistic_step_prec(x_val: float, r_val: float, prec: str) -> float`
- `run_chaos_precision_horizon_0() -> dict[str, Any]`
- `run_koopman_representation_0() -> dict[str, Any]`
- `main() -> None`

### scripts/study_compiled_exact_acc_logit_margins_interval_hd_and_crt.py
Phase O — Suite 2 Driver: `PRE-REG PHASE-O-SUITE-2-COMPILED-EXACT-ACC-SELECTIVE-ESCALATION-LOGIT-MARGINS-INTERVAL-HD-AND-CRT`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_complex_commutant_codec_and_efficiency.py
Study C (2026-12-06): Complex Geometry, Operator Commutants & Historical Audit (§5), Qwen `WHOLE-0T` `W4`/`S16` Codec Automorphisms (§10), Task-Specific Multi-Objective Efficiency Frontiers (§7), and `DIMENSION-PRECISION-INFORMATION` Exchange (Addendum §1–§4).

- `_j_half(n: int) -> np.ndarray`
- `_commutant_split(w: np.ndarray, j_out: np.ndarray, j_in: np.ndarray) -> dict[str, Any]`
- `_fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float` — Exact two-sided Fisher exact p-value using pure-Python `math.comb` (`0` scipy).
- `run_part1_complex_commutant_and_qwen_geometry() -> dict[str, Any]`
- `_encode_whole0t_w4_exact_law(w: np.ndarray, codebook_256x4: np.ndarray | None=None, seed: int=0) -> tuple[bytes, np.ndarray]` — Exact `WHOLE-0T` `enc_w4` block-128 `E8M0` (`ceil(log2(amax(|Wb|)))`) + 256x4 fp16 VQ encoder.
- `_encode_whole0t_s16_exact_law(w: np.ndarray, levels_16: np.ndarray | None=None) -> tuple[bytes, np.ndarray]`
- `run_part2_codec_symmetry_characterization() -> dict[str, Any]`
- `run_part3_dimension_precision_information_and_frontiers() -> dict[str, Any]`
- `main() -> None`

### scripts/study_complex_phasespace_lyapunov_poles_and_lie.py
Phase H `§§7–10 COMPLEX-PHASESPACE-0-LYAPUNOV-0-POLES-0-AND-LIE-0`: 1. `COMPLEXIFIED-HAMILTONIAN-PHASESPACE-0` (§7): Evaluates holomorphic `complex128` + `mpmath`    double-pendulum and analytic single-pendulum slices across 5 initial-condition families    and 6 explicit outcome categories (`THRESHOLD_CROSSING`, `BOUNDED_TO_CUTOFF`,    `UNRESOLVED_RIGHT_CENSORED`, `NEAR_SINGULAR_MASS_MATRIX`, `INTEGRATION_TOL_FAILURE`,    `ESTABLISHED_FINITE_TIME_DIVERGENCE`), verifying Schwarz reflection `Phi_t(conj(z)) = conj(Phi_t(z))`,    complex energy conservation coexisting with unbounded escape, global boundedness of `q = i*y`,    and certified finite-time elliptic blowup of `q = pi + i*y`. 2. `COMPLEX-LYAPUNOV-BRIDGE-0` (§8): Cancellation-free `O(h^2)` complex-step tangent derivatives    vs finite-difference V-curve floor + 5-regime imaginary escape-time scaling `T_leave(h)` vs FTLE. 3. `COMPLEX-POLE-REPRESENTATION-0` (§9): Complex mass-matrix singularities `k*pi +/- i*arcosh(sqrt(2))`,    5-class singularity taxonomy, Bernstein-ellipse Chebyshev decay, and 6-representation comparison    with Froissart spurious-doublet filtering. 4. `LIE-SERIES-OPERATOR-REPRESENTATION-0` (§10): `L_F g = {g, H}`, exact 4D linear harmonic-oscillator    closure, automatic Taylor-Lie jet recursion, Padé resummation, and multi-query amortization.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_complexified_phasespace_study() -> dict[str, Any]`
- `main() -> None`

### scripts/study_complex_representation_qwen_and_marc.py
Phase C Study 4: `COMPLEX-REPRESENTATION-0`, Decoding Gate (§10), Multi-Frequency RoPE Commutant (§2J), and Four-Contract Symbolic Archive Accounting (§2K, §14).

- `_bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray`
- `_f32_to_bf16_u16_rne(f32: np.ndarray) -> np.ndarray`
- `_wirtinger_anti_mass_adjacent(w_f64: np.ndarray) -> dict[str, float | None]` — Compute exact Wirtinger decomposition `W = W_c + W_a` under adjacent 2D plane pairing
- `_wirtinger_anti_mass_halfsplit(w_f64: np.ndarray) -> float | None` — Compute Wirtinger `anti_mass` under native half-split RoPE pairing `(r, r + H/2)`
- `encode_expsignmant_split_zlib(u16_mat: np.ndarray) -> bytes` — Bit-exact `DFloat11`-style exponent / (sign+mantissa) plane split + zlib-9 container.
- `decode_expsignmant_split_zlib(blob: bytes) -> np.ndarray`
- `encode_wirtinger_xor_residual_zlib(u16_mat: np.ndarray, half_split: bool=False) -> bytes` — 100% bit-exact Wirtinger complex-linear predictor + exact `uint16` XOR residual container:
- `decode_wirtinger_xor_residual_zlib(blob: bytes) -> np.ndarray`
- `encode_paired_monotone_int_lift_zlib(u16_mat: np.ndarray) -> bytes` — 100% bit-exact reversible integer lifting on paired channels `(u, v)`:
- `decode_paired_monotone_int_lift_zlib(blob: bytes) -> np.ndarray`
- `encode_lowrank_bf16_plus_exact_xor_residual(u16_mat: np.ndarray, rank: int=16) -> bytes` — 100% bit-exact Low-Rank (`rank=r`) BF16 predictor + exact `uint16` XOR residual:
- `decode_lowrank_bf16_plus_exact_xor_residual(blob: bytes) -> np.ndarray`
- `_marc_compress_size_with_roundtrip(raw_bytes: bytes, use_marb: bool=False) -> int | None` — Invoke native C++ `axiom-marc` binary and verify bit-exact `sha256` round-trip.
- `run_rope_commutant_and_bf16_reversibility_audit() -> dict[str, Any]` — §2J & §9.1: Multi-frequency RoPE group commutant vs single-`J`, plus exhaustive
- `_evaluate_coders_on_bf16_block(u16_mat: np.ndarray, include_lowrank: bool=True) -> dict[str, Any]` — Run all bit-exact self-contained BF16 coders on `u16_mat`, verify 100% bit-exact
- `run_synthetic_controls_and_qwen_bf16_study() -> dict[str, Any]` — §9 & §10: Synthetic positive/negative controls, continuous `anti_mass` crossover sweep,
- `run_four_contract_symbolic_archive_study() -> dict[str, Any]` — §2K & §14: Separate the four reconstruction contracts on the 128-network rational
- `main() -> None`

### scripts/study_compositional_binding_primitive_mastery_and_interfaces.py
Driver for Phase R Suite 3 (Flagship A): Standalone Primitive Mastery (§3.1 & §4.1), Explicit vs. Learned Variable Binding & 12-Architecture Compositional Invocation (§4), Cross-Specialist Intermediate Interface Compatibility (§5), and Layer-2 Causal Bifurcation + 2-Intermediate Slot Routing (§13).

- `_sha256_file(path: Path) -> str`
- `main() -> int`

### scripts/study_compositional_gauge_input_geom_error_gram_and_qwen_prov.py
Phase N `PRE-REG COMPOSITIONAL-GAUGE-0-INPUT-GEOM-0-ERROR-GRAM-0-AND-QWEN-PROV-2`: Executes:   1. `COMPOSITIONAL-GAUGE-REPRESENTATION-0` (`§10`) & `SHARED-COMPOSITIONAL-OPERATOR-STRUCTURE-0` (`§11`):      8 gauge representations of `f(x) = B A x = (B S^-1)(S A) x`, local-compression collapse      counterexamples vs zero-runtime-overhead offline gauge balancing, exact nonlinear transformer      gauge admissibility (`RMSNorm`, `RoPE` planar `SO(2)`, `SwiGLU`/`SiTU-GLU`, `GQA`), and shared      operator generators `W_i = U C_i V^T + R_i` (`100%` bytes charged) across shared-core cohorts,      permuted twins, parameter-close Jacobian-opposite traps, and Haar-random negative controls.   2. `INPUT-CONDITIONAL-TASK-GEOMETRY-0` (`§12`):      end-to-end 24-layer next-token Fisher VJP pullback across 4 benign input families + outlier      stress on complete locally cached `Qwen2.5-0.5B-Instruct` (`0` network bytes) + retained      `Qwen3.8-27B` `L23`, testing `G_k ~ G_shared + dG_k` and `Global-Mean`, `Single-Family`,      `Shared + Low-Rank`, and `Minimax Worst-Family DRO` static bit allocations.   3. `ERROR-GRAM-SPARSITY-AND-JOINT-REPAIR-0` (`§13 & §3.5`) &      `FACTORIZED-REPAIR-EXECUTION-QUALIFICATION-1` (`§14 & §3.5`):      closed `(S, S+1)` Two-Sided Golub–Kahan Lanczos (`forward & adjoint residuals ~ 1e-14`),      complete `5 x 5` unnormalized transported-error Gram matrix `K_{ij} = <v_i, v_j>` across      `Qwen3.8 L59..L63` + `PN_CERT_8` cut-error bounds + 5-way multi-layer joint/blockwise repair,      and isolated 5-way execution benchmark (`Packed 4b`, `Packed 5b`, `KL Mixed`, `4b + Dense`,      `4b + Factorized`) across `T in {1, 8, 64, 356}`.   4. `QWEN38-VENDOR-BF16-LATE-ATTN-WRPR-2` (`§15 & §3.4` — Banked Study Executed Within Local Shards):      identical-layer, identical-projection provenance control across `L23` (`v_proj, k_proj, q_proj,      o_proj`) & `L22` (`out_proj`) comparing pristine Vendor `BF16` (`Shard 7`), `WHOLE-0T` Arm `C`,      and pre-quantized `W4` counterfactuals, plus uniform `1.0 + w` `Qwen3NextRMSNorm` reconciliation      across all 3 Shard-18 `mtp.*` norms (`Vendor L51..L63` kept explicitly banked).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_compositional_gauge_packed_exec_kimi_qwen_and_mod5.py
Phase O — Suite 6 Driver: `PRE-REG PHASE-O-SUITE-6-COMPOSITIONAL-GAUGE-PACKED-EXEC-KIMI-QWEN-AND-MOD5`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_compositional_math_learning_recombination_and_extraction.py
Phase Q — Suite 3 Driver: `PRE-REG PHASE-Q-SUITE-3-COMPOSITIONAL-MATHEMATICAL-LEARNING-RECOMBINATION-AND-SYMBOLIC-EXTRACTION`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_conditional_info_repair_synergy_blackbox_and_analytic_atlas.py
Phase O — Suite 4 Driver: `PRE-REG PHASE-O-SUITE-4-CONDITIONAL-INFO-REPAIR-BIT-SYNERGY-BLACKBOX-AND-ANALYTIC-ATLAS`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_cross_arch_kimi_k3_k31_experts_and_provenance.py
Phase N `PRE-REG CROSS-ARCH-ATLAS-0-KIMI-K3-K31-EXPERTS-0-AND-PROVENANCE-0`: Executes:   1. Bounded `< 2.0 GiB` Selective HTTP-`Range` Tensor Slice Acquisition & SHA-256 Provenance (`§20`):      acquires predeclared early/middle/late operator slices from pinned revisions of `moonshotai/Kimi-K3`      (`2.8T / 104B` active) and `moonshotai/Kimi-K3.1-Pro` (`2.8T / 104B` active + `DSA Indexer`), plus      one small native-`BF16` Level-B model (`HuggingFaceTB/SmolLM2-135M-Instruct`), stored outside Git      under gitignored `checkpoints/kimi_phase_n_2026_12_13/` (`0` complete Kimi shards, `0` remote code      execution) alongside locally cached `Qwen2.5-0.5B-Instruct-4bit`, `Qwen3.8-27B`, and      `Qwen3-30B-A3B-4bit`.   2. `CROSS-ARCHITECTURE-GEOMETRY-ATLAS-0` (`§20`):      uniform normalized singular-spectrum, stable/effective rank, Tier-0 sensitivity-KL, Hadamard      crest-equalization, architectural factorization (`KDA` `f_b @ f_a`, `MLA` `kv_b @ kv_a`,      `DSA Indexer`, `LatentMoE`), and matched-byte `WRPR\x02` evaluation across Levels A, B, and C.   3. `KIMI-K3-EXPERT-STRUCTURE-CENSUS-0` (`§21`):      OCP `MXFP4` (`E2M1` + block-32 `E8M0`) routed expert anatomy (`w1` `SiTU` gate vs `w3` up vs `w2`      down), inter-expert principal-angle subspace sharing inside the `3584`-D `LatentMoE` bottleneck vs      Gaussian/shuffled controls & `Qwen3-30B-A3B` experts, and byte-charged shared-factor economy.   4. `KIMI-K3-K31-PAIRED-STRUCTURE-0` (`§22`) & `QUANTIZATION-PROVENANCE-CONTROL-0` (`§23`):      paired `K3` vs `K3.1-Pro` operator drift, `DSA Indexer` spectral anatomy, and 6-tier quantization      provenance control (`Native BF16`, `FP32 Copy`, `PTQ 4-bit`, `Native QAT MXFP4`,      `Double-Requantized Low-Bit`, `Cold WRPR\x02`).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_dimprec2_infogeom_multilayer_and_stellar.py
Dimension-Precision-Computation Smoothness Frontiers (`DIMENSION-PRECISION-INFORMATION-2`, §5 & §9), Functional Information Geometry & Coarse-Graining (§6), Certified Multilayer Zonotope & Lean 4 Pathwise Reduction (`EPSILON-REDUCTION-CERT-2`, §8), Native `axiom` C++23 `RootSum` Qualification Bridge (§11), and Classical Lane-Emden / Critical Threshold Reference Mathematics (§12).

- `_verify_lean4_code(lean_source: str, timeout_s: float=90.0) -> dict[str, Any]`
- `_orthonormal_legendre_eval(u: np.ndarray, max_m: int) -> np.ndarray` — Evaluate orthonormal Legendre basis `phi_m(u) = sqrt(m + 0.5) * P_m(u)` for `m = 0..max_m - 1`
- `_quantize_uniform_sym(arr: np.ndarray, bits: int) -> tuple[np.ndarray, int]` — Quantize `arr` at `bits`-bit precision, returning `(dequantized_arr, payload_plus_scale_bits)`
- `_quantize_mixed_2band(arr: np.ndarray, m_hi: int, bits_hi: int, bits_lo: int) -> tuple[np.ndarray, int]` — Mixed-precision spectral allocation: leading `m_hi` modes at `bits_hi` + remaining
- `_lane_emden_n1_on_u(u: np.ndarray) -> np.ndarray`
- `_run_part1_dimprec2_and_spectral_decay() -> dict[str, Any]`
- `_run_part2_information_geometry() -> dict[str, Any]`
- `_serialize_multilayer_fp32_bytes(net: MultilayerTanhMLP) -> bytes`
- `_run_part3_multilayer_cert2_and_rootsum() -> dict[str, Any]`
- `_integrate_lane_emden(n_idx: float, xi_max: float=12.0, dt: float=0.001) -> dict[str, Any]` — Integrate `theta'' + (2/xi)*theta' + theta^n = 0` from `xi_0 = 1e-4` using exact
- `_run_part4_stellar_and_horizon_reference() -> dict[str, Any]`
- `main() -> None`

### scripts/study_dimprec3_and_multilayer_cert_2d.py
Phase C Study 3: `DIMPREC-3`, `MULTILAYER-CERT-2D-0`, & `AXIOM-LEAN-MIXED-INT-0` Bridge (§2H, §2I, §2J, §8, §12, §13).

- `_find_lean_bins() -> tuple[str, str]`
- `_orthonormal_legendre_coeffs(fn, L: float=2.0, max_deg: int=48, n_quad: int=128) -> tuple[np.ndarray, float]`
- `run_dimprec3_study() -> dict[str, Any]` — §2I, §2J, & §8: Packed byte-aligned `WCRD` multi-band vs uniform containers,
- `_train_2d_mlp(target_fn, hidden_dims: list[int], seed: int, steps: int=1600) -> MultilayerTanhMLP`
- `run_multilayer_cert_2d_and_rigorous_1d_audit() -> dict[str, Any]` — §2H & §12: Rigorous `mpmath.iv` 1D vs Phase-B `float64` audit + 2D adaptive zonotopes + 2D Lean 4.
- `run_axiom_mixed_lean_bridge_qualification() -> dict[str, Any]` — §13: Qualify `axiom_sym` (`INTERFACE_VERSION = 10`) mixed transcendental + rational +
- `main() -> None`

### scripts/study_dynamic_search_blind_extraction_dag_dp_and_omp.py
Phase J `PRE-REG DYNAMIC-BIDIR-SEARCH-1-BLIND-EXTRACTION-1-DAG-DP-0-AND-CONTINUOUS-OMP-1`: Driver script executing:   1. `BIDIRECTIONAL-MATH-SEARCH-1` (§17 — dynamic 18-rule domain-guarded AST rewriting,      `0` preconstructed graphs, Modes A & B)   2. `BLIND-NEURAL-GENERATOR-EXTRACTION-1` (§18 — strictly blind discovery across `12`      unseen laws + cold byte decoding of `WGEN\x01`)   3. `ADAPTIVE-BASIS-COMPOSITION-0` & `SHARED-DAG-BEST-BASIS-0` (§16 — shared-state      bitmask DAG-DP & Branch-and-Bound vs naive independent tree-DP)   4. `SPARSE-CONTINUOUS-SHIFT-OMP-1` (§15 — Golub-Pereyra `VarPro` continuous pursuit +      cold-decoded `WSPR\x01` payloads)

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_epsilon_reduction_and_rootsum_lean.py
Study A (2026-12-06): Report-Challenge Verification (§1), Certified Epsilon-Approximate Network Reduction (`EPSILON-REDUCTION-CERT-1`, §2), Lean 4 `RootSum` Algebraic-Trace Certificates (`LEAN-ROOTSUM-TRACE-0`, §9), and `MARC v2` / `MARB v2.4` Symbolic CSE (§11).

- `_spearman_midrank(x: np.ndarray, y: np.ndarray) -> float`
- `_pearson_corr(x: np.ndarray, y: np.ndarray) -> float`
- `_find_lake() -> str`
- `_verify_lean4_source(lean_src: str) -> dict[str, Any]`
- `_fork_sympy_verify_rootsum(integrand_str: str, rootsum_expr_str: str, timeout_s: float=15.0) -> dict[str, Any]` — Subprocess-isolated (`Popen` + `SIGKILL` timeout) SymPy companion-matrix verifier.
- `run_part1_challenge_dispositions() -> dict[str, Any]`
- `run_part2_certified_epsilon_reduction() -> dict[str, Any]`
- `run_part3_rootsum_lean_verification() -> dict[str, Any]`
- `_build_reversible_cse_archive(nets: list[TanhMLP1D]) -> tuple[bytes, list[TanhMLP1D]]` — Reversible dictionary CSE over canonical `tanh(a*x + b)` basis atoms across a corpus
- `run_part4_marc_marb_cse() -> dict[str, Any]`
- `main() -> None`

### scripts/study_exact_operator_quotient_irka_and_commutant.py
Phase K `PRE-REG EXACT-OPERATOR-QUOTIENT-0-IRKA-TANGENTIAL-1-AND-COMMUTANT-DISCOVERY-1`: Executes:   1. `EXACT-OBSERVABLE-OPERATOR-ALGEBRA-0` & `SPECTRAL-RATIONAL-QUOTIENT-0` (`§§9, 10`):      exact `Fraction`, `Q(sqrt(2))`, symbolic exponential, & outward `mpmath.iv` interval      operator evaluation + cold-decoded `WQOT\x01` canonical observable-specific minimal-      polynomial quotient algebra `F[t]/(m_{A,C,b}(t))` across `n = 64 -> d = 6` and      confluent Hermite Jordan blocks `J_3(1.2) (+) J_2(2.8)`.   2. `WOBS-IRKA-TANGENTIAL-1` (`§11`): output-weighted Tangential IRKA across `n = 256`      and `n = 1024` SPD & banded non-normal PDE operators (`WMOB\x01` cold subprocess).   3. `COMMUTANT-DISCOVERY-0` & `GROUP-ADAPTIVE-REPRESENTATION-1` (`§12`): autonomous      commutant & symmetry-group discovery (`Z_12`, `D_4` 36-param Schur multiplicity blocks,      asymmetric control, nonlinear `SO(2)` Lie generator, & symmetry-breaking crossover).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_extended_precision_oracle_exact_dyadic_and_lean124.py
Phase N Addendum `PRE-REG EXTENDED-PRECISION-ORACLE-0-EXACT-DYADIC-0-AND-LEAN-124`: Executes:   1. Preservation audit of all `87 / 87` prior December JSON receipts (`logs/research_2026_12_02`      through `logs/research_2026_12_13n`) bit-identical against `c74e4c0a7fedf85f9d2f79d5d8a05327e644bff7`,      plus 100-digit (`~332`-bit) `mpmath` cross-checks of Foundations AN–AP (`§§42–44`).   2. `LEAN-PHASE-N-ADDENDUM-FOUNDATIONS-0`: `12 / 12` new machine-checked Lean 4 (`v4.33.0-rc2`,      `0` `sorry`, `0` `native_decide`, `0` warnings) theorems (`PNA_CERT_1..PNA_CERT_12`) +      fresh re-verification of all `112 / 112` prior Phase E–N Lean 4 theorems = `124 / 124` total.   3. `EXTENDED-PRECISION-NEURAL-ORACLE-0` (Foundation AN): multi-precision convergence sweeps      (`BF16 -> FP16 -> FP32 -> FP64 -> Complex128 -> 113b/Binary128 -> 256b -> 512b -> 1024b -> Exact Dyadic`)      across retained `Qwen3.8-27B`, `Kimi-K3` (`2.8T`), `Kimi-K3.1-Pro` (`DSA Indexer`), and      `SmolLM2-135M` operators; normal-equation Gram `W^T W` squaring collapse vs direct one-sided      Jacobi SVD; factorized algebraic nullspace (`KDA f_b @ f_a`) vs full-rank quantization-lattice      floor & pre-checkpoint unrecoverability control; near-degenerate eigenspace conditioning;      irrational `RoPE SO(2)` symmetry-defect decay vs broken-symmetry plateau; and `Qwen3.8-27B`      `248,077`-vocab `lm_head` near-tie argmax flips vs exact dyadic ground truth.   4. `EXACT-DYADIC-NEURAL-ARITHMETIC-0` (Foundation AO): 7-method inner-product benchmark (`Exact      Fraction Q`, `Exact Dyadic Kulisch Superaccumulator`, `Sequential Float`, `Pairwise Tree`,      `Compensated Neumaier / Ogita-Rump-Oishi Dot2`, `Ozaki Aligned Int64 Slices`, & `OCP MXFP4`      block-32 native `int32` tile exactness), read-only `axiom` C++23 (`ax::bigint`, `ax::dyi`,      `axiom_sym`, `IV = 11`) differential verification, and certified outward-rounded interval      arithmetic (`mpmath.iv` + `ax::dyi`) across nonlinear `RMSNorm`, `SiLU`, `Softmax`, and `RoPE`.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_an_to_ap_and_receipt_preservation_audit() -> dict[str, Any]` — Verify all `87 / 87` prior December JSON receipts bit-identical against `BASELINE_MAIN_SHA`
- `run_all_124_lean_theorems() -> dict[str, Any]`
- `main() -> None`

### scripts/study_factorial_jepa_certified_search_dag_and_wimp.py
Phase K `PRE-REG FACTORIAL-JEPA-1-PREDICTIVE-OP-0-CERTIFIED-SEARCH-1-DAG-1-AND-WIMP-1`: Executes:   1. `JEPA-FACTORIAL-PREDICTIVE-HEAD-1` (`§13`) & `PREDICTIVE-STATE-OPERATOR-ALGEBRA-0` (`§14`):      full `6 Encoders x 6 Prediction Heads = 36-cell` native-training factorial across `5`      worlds (`n = 3` seeds, two-way ANOVA variance decomposition, unsupplied BIC EM/MDN      mixture discovery) + 4-level progressive predictive-state operator conjugacy hierarchy.   2. `MATH-EQSAT-VALUE-SEARCH-1`, `HIERARCHICAL-MATH-SEARCH-0`, & `CERTIFIED-OPTIMALITY-SEARCH-0`      (`§15` & Addendum `§4`): `10` search strategies across `8` dynamic rewrite/allocation tasks      (Mechanism A certified lower bounds + instant optimality termination vs Mechanism B      12-feature priority heuristic + Contraction-Hierarchy highway macros) + 5-way epistemic      outcome classification across `6` noise/aliasing/buried-signal/OOG cases.   3. `SHARED-DAG-MEASURED-COST-1` (`§16`): real measured container bytes (`len(blob)`),      measured build wall times (`ms`), measured execution latencies, and errors across      `K in {1, 2, 3, 4, 6, 8, 12}` consumers + 6-consumer multi-resource Bitmask DP.   4. `IMPLICIT-ROOT-BRANCH-CERTIFICATION-0` (`§17`): cold-decoded `WIMP\x02` sparse rational      polynomial container with exact `Fraction` Sturm real-root counting, Interval-Newton      contraction, and certified root-error bounds isolating all 3 coexisting real branches      of `z^5 - z - 3/20 = 0` and degree-7 general polynomials.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_fcc_reg0_and_functional_mdl2.py
Phase C Study 1: `FCC-REG-0` & `FUNCTIONAL-MDL-2` (§2A–2D, §3, §4).

- `class OneLayerTanhNet` (forward)
- `_eval_target(task_id: str, x: np.ndarray, rng_noise: np.random.Generator | None=None) -> np.ndarray`
- `_extract_orthonormal_legendre_coeffs(fn, domain_half_width: float=2.0, max_deg: int=48, n_quad: int=96) -> np.ndarray`
- `_spectral_min_bytes_strict_tol(net_eval_fn, x_sel: np.ndarray, x_val: np.ndarray, *, domain_half_width: float=2.0, tol_l2: float=0.03) -> dict[str, Any]` — Select minimum-byte `legendre_int16` WCRD container meeting `D_L2 <= tol_l2` on
- `_torch_net_to_rational_tanh1d(model: OneLayerTanhNet, denom_cap: int=2000) -> TanhMLP1D`
- `_best_executable_twopart_wmdl(model: OneLayerTanhNet, x_tr: np.ndarray, y_tr: np.ndarray, *, domain_half_width: float=2.0, delta_y: float=0.001) -> dict[str, Any]` — Construct the minimum-byte executable two-part `WMDL` container over candidate
- `run_fcc_reg0_study() -> dict[str, Any]` — §3 `FCC-REG-0`: Regularization arms + direct small-network births across `n = 4` seeds.
- `run_functional_mdl2_trajectories() -> dict[str, Any]` — §2A–2C & §4 `FUNCTIONAL-MDL-2`: Executable `WMDL` two-part trajectories across 6 task families.
- `run_mod17_commutativity_deconfounded() -> dict[str, Any]` — §2D: Deconfound `(a + b) mod 17` commutative mirror leakage from true out-of-orbit
- `main() -> None`

### scripts/study_finite_information_learning.py
Phase E Priority 1 (`§4 FINITE-INFORMATION-LEARNING-0`): Investigates how many unique, informative observations a mathematical learner requires to identify a compact executable generating law (`L_N*(eps, B)`), strictly separating:   1. Infinite domain (`R` or `R^2`),   2. Infinite observation stream (`N -> inf`),   3. Infinite information content (i.i.d. stochastic entropy rate `h > 0`),   4. Infinite computation to enumerate all outputs, and   5. Finite executable description (`MathIR` / recurrence bytecode) of an infinite object.

- `_git_sha() -> str`
- `_exact_rational_poly_interpolate(xs: list[Fraction], ys: list[Fraction], deg: int) -> list[Fraction]` — Exact Gauss-Jordan Vandermonde solve over `Q` for `sum_{k=0}^deg c_k x^k`.
- `run_analytical_identifiability_controls() -> dict[str, Any]`
- `_splitmix64_floats(seed: int, count: int) -> np.ndarray`
- `_discover_exact_linear_recurrence(seq: list[Fraction], max_order: int=4) -> dict[str, Any]` — Identify shortest inhomogeneous linear recurrence `a_t = c_0 + sum_{j=1}^k c_j a_{t-j}`
- `_fit_candidate_ensemble_1d(x_obs: np.ndarray, y_obs: np.ndarray) -> list[tuple[str, Any, int]]` — Fast hypothesis space of candidate families fitted on `(x_obs, y_obs)` ONLY
- `_select_active_disagreement_points_1d(fn: Any, n_max: int, seed: int, domain_hw: float=1.5) -> tuple[np.ndarray, float]` — Sequentially acquire `n_max` points starting from 4 seed boundary/interior points,
- `run_observation_growth_experiment() -> dict[str, Any]`
- `main() -> None`

### scripts/study_formal_equivalence_and_symmetries.py
Formal equivalence verification (SAT/SMT/Lean 4 kernel) and weight-space gauge canonicalization + MARC/coset information-content study (`FORMAL-EQUIV-SAT-SMT-0`).

- `_find_lake() -> str`
- `_emit_lean_linear_expr(net: RationalLinearMLP) -> str`
- `run_lean4_equivalence_certificates(lin_a: RationalLinearMLP, lin_gl: RationalLinearMLP) -> dict` — Emit and kernel-check (`lake env lean`, 0 `sorry`) formal equivalence (`forall`)
- `_weights_to_raw_bytes(weights: list[torch.Tensor], dtype: torch.dtype) -> bytes`
- `_weights_to_symbolic_jsonl_line(net_id: int, weights: list[torch.Tensor], quant_q: int=256) -> str` — Serialize quantized rationalized `1 -> H -> H -> 1` MLP into a symbolic JSONL record
- `run_symmetry_and_marc_information_experiment() -> dict` — Test byte-exact vs functional canonicalization on 64 `1->16->16->1` MLPs across:
- `main() -> int`

### scripts/study_fractal_return_map_regime_router_and_geodesic.py
Phase H `§§11–13 FRACTAL-RETURN-0-REGIME-ROUTER-0-AND-SCHWARZSCHILD-0`: 1. `FRACTAL-RETURN-MAP-0` (§11): Holomorphic Mandelbrot & Julia positive controls (Misiurewicz    `c = i` Tan Lei asymptotic similarity + period-3 baby-Mandelbrot polynomial-like witness)    contrasted against genuine constant-energy symplectic Poincaré return maps `Sigma_E`    (`|det(DP) - 1|` verified), measuring Grebogi–McDonald–Ott–Yorke uncertainty exponents    `f(eps) ~ eps^alpha` across 3 energy surfaces (`E = -2.55, 0.50, 200.0`) and testing    sensitivity to step tolerance `dt` and cutoff horizon `T`. 2. `HAMILTONIAN-REGIME-ROUTER-0` (§12): 18-workload, 6-policy adaptive Hamiltonian execution    benchmark with hard per-plan invocation counters (`unused_plan_invocations == 0` in selective    arms), joint `(regime, precision, horizon)` planning, and verified abstention (`WABS`) vs    distributional ergodic contracts past the `float64` chaotic bit-loss horizon. 3. `SCHWARZSCHILD-SEPARATRIX-CONFLUENCE-0` (§13): Universal 1D quadratic effective-potential    saddle logarithmic residence/winding divergence `T_res(delta) ~ (1/gamma_u) * ln(1/|delta|)`    connecting the gravity-free double-pendulum separatrix `E = J^2/2` to Schwarzschild null    geodesics at the photon sphere `r_ph = 3 M, b_c = 3*sqrt(3)*M`.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_fractal_weight_prior_and_spectral_controls.py
Phase S Suite 2 Driver: FRACTAL-WEIGHT-PRIOR-0 & Matched Spectral Controls.

- `main() -> int`

### scripts/study_functional_circuit_complexity.py
Primary Research Direction: `FUNCTIONAL-CIRCUIT-COMPLEXITY` (`FCC-1..3`, §3), Shared Mathematical Representations & J-Space Conceptual Analogy (§7), and Resource-Bounded `MARC v2` / `MARB v2.4` Minimum Description Length (§13).

- `_chebyshev_min_bytes_at_tol(y_eval: np.ndarray, x_eval: np.ndarray, L: float, tol_l2: float=0.025) -> tuple[int, int, float]` — Find the smallest Chebyshev degree `M in {1..32}` whose standalone self-decoding
- `_two_part_gaussian_mdl_bits(repr_bytes: int, train_mse: float, n_train: int, sigma_floor: float=0.0001) -> float` — Restricted two-part Gaussian MDL upper bound (in bits):
- `_run_1d_fcc_tasks() -> dict[str, Any]`
- `_run_modular_addition_grokking_fcc() -> dict[str, Any]` — Modular addition `(a + b) mod 17` (`289` total pairs: `130` train / `159` held-out)
- `_run_shared_abstraction_and_retained_ssd_analysis() -> dict[str, Any]` — §7 Shared intermediate representation `h(x) = x_1^2 + x_2^2` supporting 4 tasks
- `_run_resource_bounded_marc_marb_mdl() -> dict[str, Any]` — §13 Resource-bounded description accounting (`bytes`, `decode_ms`, `eval_us`, `verify_ms`)
- `main() -> None`

### scripts/study_fused_kernels_simd_exact_packed_wrpr3_and_coupling.py
Phase P — Suite 3 Driver: `PRE-REG PHASE-P-SUITE-3-FUSED-KERNELS-HIERARCHICAL-SIMD-EXACT-PACKED-WRPR3-AND-COUPLING`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_grokking_capacity_landscape_and_lang_bridge.py
Phase I `§§5, 13, 14 GROKKING-CAPACITY-0-ENERGY-LANDSCAPE-0-AND-LANG-BRIDGE-1`: Driver script executing:   1. `GROKKING-DISCOVERY-RETENTION-0` (§5)   2. `REPRESENTATION-ENERGY-LANDSCAPE-0` (§13)   3. `LANGUAGE-REPRESENTATION-BRIDGE-1` (§14)

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_hierarchical_multiscale_discovery_and_symbolic_state.py
Driver for Phase R Suite 4 (Flagships B & C): Hierarchical Multiscale Mathematical Law Discovery Across 8..1,024-Bit Separations (§§6–7), Symbolic Exact State Retention vs. Materialized Arithmetic (§8), and Reusable-Library / E-Graph MathIR Synthesis (§19).

- `_sha256_file(path: Path) -> str`
- `main() -> int`

### scripts/study_high_precision_learning_divergence_and_phase_transitions.py
Phase Q — Suite 4 Driver: `PRE-REG PHASE-Q-SUITE-4-HIGH-PRECISION-LEARNING-TRAJECTORY-DIVERGENCE-AND-PHASE-TRANSITIONS`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_hilbert_predictive_projection_and_rate_distortion.py
Phase G Priority 1 & Priority 4b (`§6 HILBERT-PREDICTIVE-PROJECTION-0` & `§11 PREDICTIVE-RATE-DISTORTION-0`, `100%` `scipy`-free):

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_hilbert_predictive_projection_suite() -> dict[str, Any]`
- `run_predictive_rate_distortion_suite() -> dict[str, Any]`
- `main() -> None`

### scripts/study_historical_reverify_tokenization_and_axiom_v3.py
Historical affected-rung verification (§7), `bpb`-normalized mathematical tokenization & entropy (§8), and `axiom` v3 Rothstein-Trager + `MARB v2.3` qualification & `zstd` reconciliation (§9) (`PRE-REG TOKENIZATION-ENTROPY-AND-AXIOM-V3-0`).

- `_sympy_verify_antideriv_fork(integrand_s: str, cand_s: str, timeout_s: float=4.0) -> bool`
- `run_section7_historical_reverify() -> dict`
- `class _DeterministicByteBPE` (train, encode)
- `_encode_gctok_lossless(data: bytes) -> tuple[list[int], int]` — Grammar-closed MathTokenizer (40 calculus + 7 ZX atoms) + 256 UTF-8 byte fallback (`V = 303`).
- `_token_stream_bpb_metrics(tok_ids: list[int], raw_byte_len: int, vocab_size: int, dict_overhead_bytes: int=0) -> dict` — Compute unigram, conditional bigram, and conditional trigram entropies (both plug-in
- `run_section8_math_tokenization_bpb() -> dict`
- `run_section9_axiom_v3_marb_v23_and_zstd() -> dict`
- `main() -> int`

### scripts/study_homological_perturbation_schur_hodge_mobius_and_runtime.py
Phase N Precision Addendum II — Suite B Driver: `PRE-REG HOMOLOGICAL-PERTURBATION-0-SCHUR-BRIDGE-0-HODGE-MORSE-0-MOBIUS-0-AND-RUNTIME-0`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> int`

### scripts/study_hyperdual_cauchy_fft_singularity_multialgebra_and_lean138.py
Phase N Precision Addendum II — Suite A Driver: `PRE-REG HYPERDUAL-0-CAUCHY-FFT-0-SINGULARITY-ATLAS-0-MULTIALGEBRA-0-AND-LEAN-138`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_aq_to_at_and_receipt_preservation_audit() -> dict[str, Any]` — Verify all `89 / 89` prior December JSON receipts bit-identical against `BASELINE_MAIN_SHA`
- `run_all_138_lean_theorems() -> dict[str, Any]`
- `main() -> int`

### scripts/study_info_accessibility_frontier_and_disjoint_cmi_repair.py
Phase P — Suite 2 Driver: `PRE-REG PHASE-P-SUITE-2-COMPUTATIONAL-INFO-ACCESSIBILITY-AND-DISJOINT-CMI-REPAIR`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_info_loss_decomp_and_arbprec_complex_step.py
Phase N Addendum `PRE-REG NUMERICAL-INFO-LOSS-DECOMP-0-AND-ARBPREC-COMPLEX-STEP-ATLAS-2`: Executes:   1. `NUMERICAL-INFORMATION-LOSS-DECOMPOSITION-0` (Foundation AO):      - Exact Hilbert-metric decomposition `||E_tot||_G^2 == ||E_repr||_G^2 + ||E_exec||_G^2        + 2 <E_repr, E_exec>_G` separating checkpoint representation loss from arithmetic        execution loss on retained `Qwen3.8-27B` Vendor `L23`.      - Exact 5-stage telescoping execution breakdown `E_exec = E_act + E_prod + E_acc + E_nonlin        + E_crosslayer` (verifying `E_prod === 0` for `BF16 * BF16 -> FP32`) plus `Qwen3.8 L22`        `GatedDeltaNet` recurrent horizon state accumulation across `T in {4, 16, 64, 256}`.      - Independent 2D `(Weight Format x Execution/Accumulator Precision)` frontier intersected        with `Sensitivity-KL` water-filling and cold `WRPR` task-weighted low-rank repair.   2. `ARBITRARY-PRECISION-COMPLEX-STEP-ATLAS-2` (Foundation AP):      - Perturbation-size (`h = 1e-1..1e-400`) x precision (`FP64 Central-FD`, `FP64 Autograd JVP`,        `complex64`, `complex128`, `mpc-113b/Binary128`, `mpc-256b`, `mpc-512b`, `mpc-1024b`)        sweep on retained `Qwen3.8-27B L23` holomorphic `RMSNorm + SwiGLU` block.      - Higher-order derivatives (`k = 1, 2, 3, 4, 6, 8, 10`) via `m`-point Cauchy root-of-unity        contour filters verified against symbolic `SymPy` + `axiom_sym` analytical derivatives,        plus Darboux singularity-radius extraction (`R_* = 1.0`).      - Near-singularity probing (`S06` complex-time double-pendulum `C^{0, 1/3}` Puiseux branch        exponent as `t -> t_*` and near-zero `RMSNorm` branch disk) + 4 locally non-analytic        Cauchy-Riemann negative controls tested up to `1,024`-bit precision.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_infotheory_ratios_and_qr.py
Information theory (apparent randomness vs mathematical structure), recurring ratios `[0.60, 0.72]` look-elsewhere null analysis, and Householder QR / SVD vs Normal-Equations conditioning study (`INFO-THEORY-RATIOS-AND-QR-0`).

- `_empirical_byte_entropies(data: bytes) -> dict`
- `_pi_binary_bytes(n_bytes: int) -> bytes` — Deterministic binary expansion of fractional part of pi (pi - 3) using exact
- `_logistic_r4_bytes(n_bytes: int) -> bytes` — Deterministic chaotic logistic map x_{k+1} = 4 * x_k * (1 - x_k) evaluated in
- `_compress_zstd_and_marc(raw: bytes) -> dict`
- `run_part1_infotheory_streams() -> dict`
- `run_part2_recurring_ratios_null() -> dict`
- `_exact_q_solve(a_q: list[list[Fraction]], b_q: list[Fraction]) -> list[Fraction]`
- `_householder_qr_lstsq_fp64(a: np.ndarray, b: np.ndarray) -> np.ndarray` — Explicit textbook Householder QR least-squares solver in IEEE-754 binary64
- `run_part3_conditioning_qr_svd_vs_normal_eq() -> dict` — Compare rectangular Vandermonde least squares A in Q^{24 x n} (n in {6, 8, 10, 12})
- `main() -> int`

### scripts/study_jepa_jacobian_alignment_lifts_and_monodromy.py
Phase J `PRE-REG JEPA-PLATONIC-JACOBIAN-0-PROJECTIVE-LIFT-0-AND-MONODROMY-GALOIS-0`: Driver script executing:   1. `JEPA-SHARED-GENERATOR-0`, `PLATONIC-REPRESENTATION-ALIGNMENT-0`, &      `JACOBIAN-SPACE-ALIGNMENT-0` (§§7.1–7.6)   2. `PROJECTIVE-DYNAMICAL-LIFT-0`, `SINGULARITY-REGULARIZATION-0`, &      `COMPLEX-TIME-POLE-QUALIFICATION-1` (§§19, 20, 25)   3. `COMPLEX-CONTINUATION-MONODROMY-0`, `MONODROMY-MEMORY-0`, &      `GALOIS-REPRESENTABILITY-0` (§§21, 22)

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_kimi_compositional_visibility_and_conditional_redundancy.py
Phase P Suite 5 Driver — Bounded (`< 110 MiB` of `2.0 GiB` Cap, `0` Full Shards) `Kimi-K3` & `Kimi-K3.1-Pro` `L43` `LatentMoE` Pathway Completion, Compositional Visibility Ladder (`Levels 0 -> 5`), Charged Conditional Redundancy `C(A, B) = C(A) + C(B | A) + C_meta`, and Native `MXFP4`/`BF16` Lattice Controls (`§10.1–10.4`).

- `main() -> None`

### scripts/study_kimi_shared_subspace_wkdl_v2_mod5_blowup_and_lean_r.py
Phase R Suite 6 Driver — Kimi L43 Shared Input-Subspace Compression (§15 & §3.8), Uncapped Binary O(1) `WKDL\x02` Random-Access Container & Unmaterialized Block-Streamed Execution (§16 & §3.7), Modulo-5 Diagonal Blow-Up / Weyl-Tree Full-Cone Farkas Stage-3 CAD + Pure-Fraction Verification (§17 & §18), and Cumulative Lean 4 Verification (`214 / 214` Propositions, §22).

- `_sha256_file(p: Path) -> str`
- `_git_head() -> str`
- `main() -> int`

### scripts/study_kimi_visibility_exact_delta_and_mod5_stage3_cad.py
Phase Q Suite 6 Driver — Read-Only Kimi-K3 / K3.1-Pro Arithmetic Tensor-Cut & Visibility (§25), Cold-Decoded Reference-Charged Cross-Checkpoint Exact Delta Container WKDL v1 (§26), and Modulo-5 Survivor Full-Cone Bilinear Box-Farkas Stage-3 CAD (§28).

- `_git_str(args: list[str]) -> str`
- `main() -> None`

### scripts/study_kl_chain_rule_policy_compression_and_joint_rank_alloc.py
Phase M `PRE-REG KL-CHAIN-RULE-0-POLICY-COMPRESS-0-AND-JOINT-PRECISION-RANK-0`: Executes:   1. `KL-CHAIN-RULE-PARTITION-OPTIMIZATION-0` (`§6` & Foundation AG): weighted KL partition chain rule      verification, exhaustive `677`-tree variable-depth dyadic partition benchmark vs Bottom-Up Bellman      Tree-DP, Top-Down Greedy, Lookahead Beam-2, and Shared-Template DAG, `[0, 8]` 0-bit dead-leaf      pruning, correlated-error sweep, and 95% LCB finite-sample split stopping.   2. `STRUCTURAL-POLICY-COMPRESSION-0` (`§5`): cold-subprocess-verified `WPOL\x01` container across      10 policy representations evaluated on BOTH the real 64-layer (`496`-projection / `3,968`-subslice)      `Qwen3.8-27B` sensitivity atlas and `64 x 64 = 4,096`-block 2D multi-scale operators.   3. `JOINT-PRECISION-RANK-RESOURCE-ALLOCATION-0` (`§7`): cold-subprocess-verified `WRPR\x02`      container (`variable per-group bit-widths + embedded WPOL\x01 + quantized task-weighted low-rank      factors + pre-SVD sparse outliers`), non-separable spectrum coupling audit, exact small-budget      exhaustive frontier vs alternating joint solver, and dense-vs-factorized runtime latency/traffic.   4. `OBSERVABLE-OPERATOR-IDENTIFIABILITY-0` (`§11`): full-rank exact `W = Y X^+`, rank-deficient      subspace recovery vs orthogonal nullspace twins, bilinear `Z = C W X` observability, noisy      Cramer-Rao vs Tikhonov floors, and read-only `Qwen3.8-27B` `L23 v_proj` token identifiability.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_krylov_representation_and_operator_calculus.py
Phase D Addendum experimental driver: `KRYLOV-REPRESENTATION-0` & `STRUCTURED-OPERATOR-COST-0`.

- `_find_lean_bins() -> tuple[str, str]`
- `run_exact_qi_axiom_and_lean_verification() -> dict[str, Any]`
- `_time_us(fn: Any, n_rep: int=25) -> float`
- `run_structured_operator_cost_battery() -> dict[str, Any]`
- `_synthetic_2d_test_field(size: int) -> np.ndarray` — Deterministic `scipy`-free 2D physical wave + localized Gaussian + circular aperture step field
- `_build_2d_neumann_laplacian_dense(size: int) -> np.ndarray`
- `run_krylov_dct_inpainting_deconfounding() -> dict[str, Any]` — Deconfound Claude block `S` vs Trivial Shift `J_n` vs Direct 2D DCT across `7` causal arms
- `run_krylov_vs_mathematical_bases_benchmark() -> dict[str, Any]` — Compare `11` representation arms with COMPLETE serialized `(T, x, c)` byte accounting
- `main() -> None`

### scripts/study_law_induced_geometry_port_hamiltonian_active_and_jepa.py
Phase L `PRE-REG LAW-INDUCED-GEOMETRY-0-PORT-HAMILTONIAN-0-ACTIVE-IDENTIFIABILITY-0-JEPA-2-AND-SCALING-0`: Executes:   1. `LAW-INDUCED-OPTIMIZATION-GEOMETRY-0` & `LAW-INDUCED-OPTIMIZER-DISCOVERY-0` (Addendum `§§1-4, 6-9`):      12-task law-supplied vs blind observation-inferred (with abstention & perpendicular-Hessian      symmetry-breaking guard) vs L-BFGS/CG vs dense Newton benchmark, `M in {1..4}` multi-use      `G = J^T W J` amortization (`PL_CERT_12`), and all 6 fundamental limit counterexamples (`L1..L6`).   2. `CONSERVATIVE-DISSIPATIVE-OPERATOR-DECOMPOSITION-0` (Addendum `§5`, `PL_CERT_11`):      port-Hamiltonian `(J - R) grad H` splitting across `R = 0` symplectic, `J = 0` gradient flow,      critically damped `gamma* = 2*sqrt(mu)` Heavy-Ball, and rank-deficient `R` LaSalle limit-cycle fence.   3. `ACTIVE-MATHEMATICAL-IDENTIFIABILITY-0` (`§11`): shared-noisy-oracle D-optimal / E-optimal /      hypothesis-splitting active discovery + `mod 17` quotient-orbit-completing active selection.   4. `JEPA-COMMON-OBSERVABLE-CONTRACT-2` (`§12`): all `6 x 6 = 36` `(Encoder, Head)` cells across      `5` worlds scored on shared common raw `x_{t+1}` NLL, `z_{t+1}` RMSE, nonlinear functional RMSE,      and branch Brier score under neutral EM initialization (`0` directional seeding).   5. `SURFACE-VOLUME-RESOURCE-SCALING-0` (`§18`, pure geometric/Hong-Kung/graph-separator math).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_layer2_latent_moe_symbol_alignment_and_fused_kernels_q.py
Phase Q — Suite 5 Driver: `PRE-REG PHASE-Q-SUITE-5-LAYER2-LATENT-MOE-SINGLE-SLOT-ALIGNMENT-AND-GEOMETRY-FUSED-KERNELS`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_learned_dag_binding_from_observations.py
Phase S Suite 5 Driver: END-TO-END-LEARNED-DAG-BINDING-FROM-OBSERVATIONS-1.

- `main() -> int`

### scripts/study_learning_basins0.py
Phase D `§7 LEARNING-BASINS-0`: Optimization Basins, Lottery-Ticket Width Redundancy, and Invariant Symmetry Separatrices.

- `_init_batched_1d_tanh(n_seeds: int, h_dim: int, sigma_init: float, base_seed: int, dtype: torch.dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`
- `_batched_fwd(w1: torch.Tensor, b1: torch.Tensor, w2: torch.Tensor, b2: torch.Tensor, x_row: torch.Tensor) -> torch.Tensor`
- `_run_batched_training(h_dim: int, *, n_seeds: int=16, sigma_init: float=0.85, optimizer_kind: str='AdamW', steps: int=2200, precision: str='FP64', base_seed: int=20261207, x_tr_np: np.ndarray, y_tr_np: np.ndarray, x_te_np: np.ndarray, y_te_np: np.ndarray, count_reduced_units: bool=False) -> dict[str, Any]`
- `_run_2d_h2_basin_phase_portrait(x_tr_np: np.ndarray, y_tr_np: np.ndarray, x_te_np: np.ndarray, y_te_np: np.ndarray, grid_n: int=41, steps: int=2200) -> dict[str, Any]` — Exact `41 x 41` (`1,681`-trajectory) 2D initialization basin & saddle separatrix map on `H = 2`:
- `main() -> None`

### scripts/study_learning_dynamics_and_stability.py
Learning Dynamics, Phase-Space Portraits, Classical Dynamical Reference Systems (Logistic Map, Harmonic Oscillator, Hamiltonian Double Pendulum), Precision Horizon, Edge of Stability, and Parameter Divergence vs Functional Convergence (`LEARNING-DYNAMICS-AND-STABILITY-1`, §4A–§4E).

- `_linear_sum_assignment_np(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — Exact O(n^3) Kuhn-Munkres min-cost bipartite matching in pure NumPy
- `_align_2layer_tanh_hyperoctahedral(params_ref: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], params_mov: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], n_sweeps: int=5) -> float` — Align `params_mov = (W1, b1, W2, b2, W3, b3)` onto `params_ref` over the exact
- `_run_4a_analytical_momentum_and_conditioning() -> dict[str, Any]` — Verify exact roots of Heavy-Ball momentum `r^2 - (1 + beta - eta*lam)*r + beta = 0`:
- `_double_pendulum_rhs(state: np.ndarray, g: float=9.81) -> np.ndarray` — Exact Euler-Lagrange RHS for equal-mass equal-length planar double pendulum
- `_double_pendulum_energy_and_p2(state: np.ndarray, g: float=9.81) -> tuple[float, float]` — Total mechanical energy `H` (zero at downward equilibrium `th1=th2=0` shifted by `+3g`)
- `_rk4_step(rhs_fn, y: np.ndarray, dt: float) -> np.ndarray`
- `_integrate_dp(y0: np.ndarray, dt: float, n_steps: int, sample_stride: int=20) -> dict[str, Any]`
- `_benettin_ftle_dp(y0: np.ndarray, dt: float=0.001, renorm_steps: int=25, n_cycles: int=800) -> float` — Compute maximal finite-time Lyapunov exponent (FTLE) via Benettin periodic
- `_run_4b_classical_dynamical_systems() -> dict[str, Any]`
- `class _TwoLayerTanh` (forward, numpy_tuple, flat_vec)
- `_make_base_init(seed: int, h: int=16) -> _TwoLayerTanh`
- `_step_stateful_momentum(net: _TwoLayerTanh, moms: list[torch.Tensor], x_b: torch.Tensor, y_b: torch.Tensor, lr: float, beta: float) -> float`
- `_run_4cde_neural_trajectories_precision_and_eos() -> dict[str, Any]`
- `main() -> None`

### scripts/study_linear_query_alignment_quotient_comms_and_came_v4.py
Driver for Phase R Suite 5: GPT's 5p-5 Linear-Query Quadratic Symbol Alignment (§10), Exact & Approximate Functional Quotient Communication Lower Bounds (§11), 9-Metric Functional Quotient Training Stability & 3-Seed Representation Lifecycle (§§12, 14), and 24-Action CertifiedAdaptiveMathEngineV4 (`CAME_v4`, §21 & Addendum §9).

- `_sha256_file(path: Path) -> str`
- `main() -> int`

### scripts/study_math_ir_discovery_compositional_and_fmdl3.py
Phase D `§3 EXECUTABLE-MATH-IR-0`, `§4 FUNCTION-DISCOVERY-0`, `§5 COMPOSITIONAL-STRUCTURE-0`, `§6 LEARN-RETAIN-EXECUTE-1`, & `§10 FUNCTIONAL-MDL-3`.

- `class OneLayerTanhMLP` (forward)
- `class TwoLayerTanh1D` (forward, weight_tensors)
- `_fit_legendre_orthonormal_coeffs(fn_1d, max_deg: int, half_w: float=2.0) -> np.ndarray` — 64-point Gauss-Legendre quadrature for orthonormal Legendre coefficients on `[-L, L]`.
- `run_section3_executable_math_ir() -> dict[str, Any]` — §3B, §3C, §3D: 6 contracts, 2D shared radial DAG vs tree vs neural trunk, and 4 languages.
- `run_section4_blind_function_discovery() -> dict[str, Any]` — §4A–4C: Sample-vanishing identifiability trap + 9-family blind budgeted discovery (Arm A & Arm B).
- `run_section5_compositional_structure() -> dict[str, Any]` — §5A, §5B, §5C: Repeated squaring x^(2^L), intermediate node identifiability,
- `run_section6_and_10_learn_retain_execute_and_fmdl3() -> dict[str, Any]` — §6 `LEARN-RETAIN-EXECUTE-1` (`n = 8` seeds) & §10 `FUNCTIONAL-MDL-3` (4 preservation contracts).
- `main() -> None`

### scripts/study_math_ir_generalization_and_portfolio.py
Phase E Priority 4 & Priority 5: 1. `MATH-IR-DISCOVERY-GENERALIZATION-1` (§8): Independent 24-task evaluation benchmark    across 8 held-out structural categories (full template exclusions, primitive-available    composition-unseen trees, missing-primitive controls `erf`/`floor`/`J_0`, nearby vs    distant rational poles, equivalent symbolic rewrites, insufficient-data `N=5` & noisy    ambiguity, adversarial sample-vanishing traps, and multivariate mixed compositions).    Classifies every run into the 6 disjoint §8 categories and compares equal-budget    Direct-Data vs Neural-Teacher discovery + Monolithic vs Modular Compositional DAGs. 2. `REPRESENTATION-PORTFOLIO-0` (§6): Evaluates the 10-class representation registry    (`llmopt/weightspace/portfolio.py`) across `Arms A–F` (`Arm D` deterministic MDL    Pareto selector, `Arm E` bounded CPU observation-feature learned selector with zero    family labels at inference, `Arm F` diagnostic oracle) under complete unamortized and    amortized `(C_data, C_learn, C_repr, C_exec, C_ver, error)` accounting across varying    `(N, Q_exec, noise, verification_req)` plus the Multi-Structure Composition Rung.

- `_git_sha() -> str`
- `_bessel_j0_np(z: np.ndarray) -> np.ndarray` — 22-term exact convergent Maclaurin series for Bessel `J_0(z)` (`0` scipy).
- `_erf_vec_np(z: np.ndarray) -> np.ndarray`
- `_classify_six_way_outcome(prog: MathIRProgram | None, gt_sym: str | None, vnames: list[str], obs_rmse: float, heldout_target_rmse: float, ood_target_rmse: float, teacher_rmse: float | None, expect_abstain: bool) -> str` — Explicit 6-way classification required by §8.
- `run_math_ir_generalization_benchmark() -> dict[str, Any]`
- `run_representation_portfolio_study() -> dict[str, Any]`
- `main() -> None`

### scripts/study_mod5_exhaustive_10m_orbit_stream_and_lean_s.py
CLI driver for Phase S Suite 6 (`MOD5-EXHAUSTIVE-ORBIT-STREAM-STAGE1-3-CENSUS-3` & Lean 4 `230 / 230`).

- `main() -> int`

### scripts/study_modular_width_task_geometry_and_qwen38_alloc.py
Phase J `PRE-REG MODULAR-MIN-WIDTH-0-TASK-GEOMETRY-0-QWEN38-ALLOC-0-AND-RESIDUAL-0`: Driver script executing:   1. `MODULAR-MINIMUM-WIDTH-0` (§5)   2. `TASK-INDUCED-COMPRESSION-GEOMETRY-0` & `TASK-METRIC-BASIS-QUANTIZATION-0` (§8, §10)   3. `QWEN38-ADJOINT-BIT-ALLOC-0` (§9 — strictly read-only on retained `Qwen3.8-27B`      `L22` GDN & `L23` Full-Attention + SwiGLU with disjoint real captured prefixes)   4. `SPECTRAL-RESIDUAL-ACCUMULATION-0` (§11) & `GROUP-ADAPTIVE-REPRESENTATION-0` (§23)

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_multiscale_operator_reuse_and_native_qwen.py
Phase S Suite 4 Driver: MULTISCALE-OPERATOR-REUSE-0 & NATIVE-HIDDEN-STATE-SHARED-SUBSPACE-CALIBRATION-1.

- `main() -> int`

### scripts/study_nonlinear_mz_hippo_conjugacy_and_excitation.py
Phase G Priority 4a, Priority 4c, & Priority 5 (`§10 MORI-ZWANZIG-NONLINEAR-1`, `§12 HIPPO-MEMORY-PROJECTION-0`, `§13 DYNAMICAL-CONJUGACY-DISCOVERY-0`, & `§14 PERSISTENT-EXCITATION-LEARNING-0`, `100%` `scipy`-free):

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_numerical_storage_and_jet4.py
Bounded study of hash-addressed numerical storage, reversible delta/plane compression, MARB v2.1 indexed tensor lookup, Mac M3 Pro memory-bandwidth roofline, and 4th-order weight-circuit Maclaurin jet invariants (PRE-REG HASH-NUMERICAL-STORAGE-AND-ROOFLINE-0).

- `_extract_pt_tensor_bytes(pt_path: Path, max_bytes: int=8 * 1024 * 1024) -> tuple[bytes, dict[str, torch.Tensor]]`
- `eval_content_addressed_dedup(name: str, payload: bytes, block_sizes: tuple[int, ...]) -> dict`
- `_build_whole0t_w4_s16_buffers(w_dense: torch.Tensor) -> tuple[bytes, bytes]` — Encode a 2D float32 weight matrix into canonical WHOLE-0T w4 and s16 binary buffers
- `run_4a_dedup_experiments() -> dict`
- `_zstd_compress(data: bytes) -> bytes`
- `_zstd_decompress(comp: bytes) -> bytes`
- `_byte_transpose_u16(arr_u16: np.ndarray) -> bytes` — Reversible BF16/FP16 byte-plane split: high byte (sign+7 exp bits) || low byte (1 exp+7 mant bits).
- `_byte_untranspose_u16(buf: bytes, n_elems: int) -> np.ndarray`
- `_bf16_exact_exp_mant_split(arr_u16: np.ndarray) -> bytes` — Exact BF16 bit-field separation (ZipNN/DFloat11 style):
- `_bf16_exact_exp_mant_unsplit(buf: bytes, n_elems: int) -> np.ndarray`
- `_marb_compress_bytes(raw: bytes, mode: int=1, block_kib: int=256) -> bytes`
- `eval_bf16_pair_schemes(name: str, base_u16: np.ndarray, target_u16: np.ndarray) -> dict`
- `run_4b_reversible_delta_experiments() -> dict`
- `run_4c_marb_indexed_tensor_lookup() -> dict` — Pack an 8.0 MiB [4096, 1024] BF16 weight matrix (blockwise exponent-mantissa split)
- `run_5_memory_bandwidth_roofline_model() -> dict` — Analytical + empirically anchored memory-bandwidth & out-of-core roofline model
- `run_6_weight_circuit_jet4_followup() -> dict` — WEIGHT-CIRCUIT-2: Evaluate exact 4th-order Maclaurin jet contraction c4 = f^(4)(0)/24
- `main() -> int`

### scripts/study_observability_krylov_and_complex_conjugate_wobs.py
Phase J `PRE-REG OBSERVABILITY-KRYLOV-0-SENSITIVITY-SUBSPACE-0-AND-WOBS-CONJUGATE-1`: Driver script executing:   1. `OBSERVABILITY-ADAPTIVE-KRYLOV-0` (§12)   2. `SENSITIVITY-GUIDED-SHARED-SUBSPACE-0` (§13)   3. `WOBS-COMPLEX-CONJUGATE-POLES-1` (§14 — fresh cold-subprocess `WMOB\x01` execution      across both `fp32` and `fp64` containers with realified conjugate shifts fairly      counted as `2` real dimensions at `m_real = 24`)

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_pendulum_momentum_lissajous_and_symmetry.py
Phase H `§§3–6 PENDULUM-MOMENTUM-0-LISSAJOUS-0-AND-SYMMETRY-KOOPMAN-0`: 1. `PENDULUM-ASYMPTOTIC-MOMENTUM-0` (§3): Planar double-pendulum mass matrix, momentum vs    angular-velocity distinction, `mpmath dps=70` Hamilton/Jacobian verification, high-momentum    `O(R^{-2})` finite-rescaled-time convergence vs fixed-physical-time separatrix breakdown,    zero-gravity `J = p1 + p2` conservation & singularity-regularized elliptic quadrature vs ODE,    momentum-plane maps across `R in {4, 8, 16, 32}` and 3 angle slices (`(0,0)`, `(pi/2,0)`,    `(0.6,-0.3)`), separatrix vs stationary-arm ray attribution, and separate angular `Delta_phi(R)`    (`~ R^{-2}`) vs transverse physical `w_perp(R)` (`~ R^{-1}`) ridge-width scaling. 2. `LISSAJOUS-REPRESENTATION-EQUIVALENCE-0` (§4): 8-family trajectory representation benchmark    across 6 periodic/quasiperiodic/normal-mode/damped/nonlinear/chaotic fixtures + 2D    Lissajous–Chebyshev node sampling (`arXiv:1511.04564`). 3. `HAMILTONIAN-SYMMETRY-QUOTIENT-0` (§5) & `SYMMETRY-KOOPMAN-KRYLOV-0` (§6): Spatial parity    vs time reversal, half-grid quotient simulation savings, `O(g/R^2)` fixed-slice central    symmetry defect, and parity-separated `P_+ (+) P_-` Koopman/Krylov block-diagonalization.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_pendulum_asymptotic_momentum_study() -> dict[str, Any]`
- `main() -> None`

### scripts/study_periodic_width1_relu_rank2_and_width_precision_tradeoff.py
Phase K `PRE-REG PERIODIC-WIDTH1-0-RELU-RANK2-1-AND-WIDTH-PRECISION-TRADEOFF-0`: Executes:   1. `PERIODIC-MINIMUM-ROBUST-WIDTH-0` (`§3`): exact `mpmath-80` verification of      `Delta_min(p) = 4 * sin^2(pi/p) * sin^2(pi/(2p)) = Theta(p^-4)` across `7` moduli,      multi-precision frozen-scale robustness matrix across `FP64, FP32, FP16, BF16, INT16, INT8`,      and multi-seed gradient discoverability vs expressibility sweep on `p = 17`.   2. `MODULAR-RANK1-LOWER-BOUND-REPAIR-1` & `MOD17-WIDTH2-RANK2-SMT-PROOF-1` (`§4`):      1,000-trial constructive continuous rank-1 obstruction extractor (matching Lean      `PK_CERT_2` + `PK_CERT_3`), exact-`Fraction` convex-hull endpoint Bellman-Ford 2-cycle + 3-cycle      `S^1 x S^1` branch-and-bound investigation of all 34 remaining bilinearly-coupled 1-layer      rank-2 orbits on `p = 3`, and multi-depth (`1L, 2L, 3L`) width-2 ReLU sweeps with cold-decoded      `WRLU\x01` exact-`Fraction` witness verification.   3. `WIDTH-PRECISION-OPERATOR-TRADEOFF-0` (`§5` & Addendum `§5`): 6-axis frontiers across      `(a + b) mod 257`, projective Riccati lifts, and polynomial+jump representation trade-offs.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_phase_aa_independent_first_pass.py
CLI driver for Phase AA Independent First Pass (`--stage pretest` or `--stage posttest`).

- `main() -> None`

### scripts/study_phase_c_reconciliation_audit.py
Programmatic Phase C receipt-to-prose reconciliation audit (`Phase D §2A–2J`).

- `_lowrank_xor_with_nonfinite_guard_roundtrip(u16_mat: np.ndarray, rank: int=16) -> tuple[np.ndarray, int]` — `LowRank16_XORResidual` with explicit non-finite safe fallback (`§2H`):
- `_audit_eos_path_length_vs_lr_sum() -> dict[str, Any]` — Replay `2 -> 10 -> 10 -> 1` (`151` params) Laminar vs EoS trajectories (`§2F`)
- `main() -> None`

### scripts/study_phase_e_reconciliation_and_lean_taylor.py
Phase E Priority 0 & Priority 6: 1. `PHASE-D-RECONCILIATION-0` (§3): Additive code-vs-receipt qualification across all    13 Phase D & Krylov Addendum review findings (preserving all historical receipts    untouched):    - Gated 5-op `{ADD, SUB, MUL, PROJ0, PROJ1}` arithmetic selector hardened to      genuine `MathIRProgram` (`PYIR`/`WCRD` round-trip, `float64`/`Fraction`/`axiom_sym`      execution) + explicit two-part MDL/residual abstention gate tested on 4      out-of-grammar functions (`sin(x0+x1)`, `exp(-(x0^2+x1^2))`, `x0/(1+x1^2)`, noise).    - Exact decomposition of `LEARNING-BASINS-0` `0.43282865` (constant training-mean fit)      vs `0.35351401` (`37/41` single-`tanh` half-well fits + `4/41` constant cells on the      `S_2` diagonal).    - `SLT-LLC-1` two-`tanh` cancellation `(1, 1, 1, -1)` smooth codim-2 Morse-Bott      manifold (`rank(J) = 2`, local `lambda = 1.00`, `53.6:1` Hessian ratio + SGLD      `gamma` localization sweep) vs true higher-order degenerate singularity at      `(0, 0, 1, -1)` / `(0, 0, 0, 0)` (`lambda = 2/3` blowup RLCT verified by MC      free-energy slope), plus restricted 3-byte modular-affine MDL vs quadratic/Fourier      discrete modular grammars.    - `QWEN38-BILINEAR-QK-0` signed 4-basis `M_2(R)` decomposition (`alpha>0`, `alpha<0`,      `skew_rot`, `traceless_sym_antilinear` + SPD check) on retained Layer-23 `BF16`      weights and factor-only `O(5120)` vs full-tower `input_layernorm` gauge breaking.    - `KRYLOV` dissipative non-normal Heavy-Ball (`|r| = sqrt(beta) < 1`, `kappa_2 >> 1`),      Chebyshev vs Legendre weighted vs uniform-grid projections, 25-seed full degree-323      Hammersley/Shepp-Vanderbei interior-root census, Arnoldi `tol` sweep on `Arm 7`      (`1 - 2z`, `n = 324`, `nv = 2.534e-98` -> `324/324` at `tol = 0` vs true `n = 1100`      subnormal underflow and noisy `2^-53` cancellation), and complete serialized      `MathIR`/`WKRY` dependency + workspace + output materialization accounting. 2. `LEAN-MATH-IR-TAYLOR-0` (§10): End-to-end Lean 4 (`v4.33.0-rc2`, `0` `sorry`,    `0` `native_decide`, `#print axioms` verified) Taylor-model & DAG-rewrite certificates.

- `_git_sha() -> str`
- `_build_selector_math_ir(op_name: str, scale_q: Fraction, bias_q: Fraction) -> MathIRProgram` — Construct an actual hash-consed `MathIRProgram` DAG from selector `(op, scale, bias)`.
- `run_arithmetic_selector_reconciliation() -> dict[str, Any]`
- `run_basins_and_llc_reconciliation() -> dict[str, Any]`
- `decompose_2x2_signed_four_basis(m: np.ndarray) -> dict[str, float | bool]` — Exact orthogonal decomposition of `M in R^{2x2}`:
- `run_qwen_and_krylov_reconciliation() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_f_reconciliation_and_lean_hamiltonian.py
Phase F Priority 0 & Priority 9a (`§3.1–§3.6` Reconciliation & `§16 LEAN-HAMILTONIAN-CERT-0`):

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `class CachedNoisyObservationOracle` (query)
- `_select_active_1d_shared_oracle(oracle: CachedNoisyObservationOracle, n_target: int, seed: int, domain_hw: float=1.5) -> np.ndarray` — 1D active candidate-disagreement sampler querying ONLY the shared noisy `oracle`
- `_select_active_2d_genuine(oracle: CachedNoisyObservationOracle, n_target: int, seed: int, domain_hw: float=1.4) -> np.ndarray` — Genuine 2D candidate-disagreement active acquisition (fixing Phase E's nominal 2D
- `run_section_3_1_finite_info_reconciliation() -> dict[str, Any]` — Execute all §3.1 reconciliations:
- `_symplectic_midpoint_step(vf_fn: Callable[[np.ndarray], np.ndarray], z: np.ndarray, dt: float) -> np.ndarray` — 2nd-order implicit midpoint step `z_{k+1} = z_k + dt * F((z_k + z_{k+1})/2)` via fixed-point iteration.
- `_rk4_step(vf_fn: Callable[[np.ndarray], np.ndarray], z: np.ndarray, dt: float) -> np.ndarray`
- `_integrate_traj(vf_fn: Callable[[np.ndarray], np.ndarray], z0: np.ndarray, dt: float, n_steps: int, method: str) -> np.ndarray`
- `_fit_sindy_stlsq_1dof(z_tr: np.ndarray, dz_tr: np.ndarray, threshold: float=0.04) -> tuple[np.ndarray, Callable[[np.ndarray], np.ndarray], int]` — SINDy Sequential Thresholded Least Squares (`Brunton, Proctor & Kutz 2016, arXiv:1509.03580`)
- `run_section_3_5_compression_and_physics_reconciliation() -> dict[str, Any]` — 1. Independent decoder-side probability regeneration + exact KL vs unclipped finite-sample fluctuations.
- `run_section_3_6_verification_and_provenance(discovered_poly_progs: dict[str, MathIRProgram]) -> dict[str, Any]` — 1. Independent numerical/Jacobian audit of the local diffeomorphism at `(0, 0, 1, -1)`
- `main() -> None`

### scripts/study_phase_g_reconciliation_and_lean_transcendental.py
Phase G Priority 0 & Priority 7b (`§4.1–§4.5` Phase F Independent Reconciliation & `§17 LEAN-TRANSCENDENTAL-SYMPLECTIC-1`):

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_section_4_1_and_4_2_routing_and_krylov() -> dict[str, Any]`
- `_solve_vandermonde_deg2_exact_q(xs: list[Fraction], ys: list[Fraction]) -> list[Fraction]` — Exact Gauss-Jordan solver over `Q` for `c0 + c1*x + c2*x^2 = y` on 3 distinct points.
- `run_section_4_3_chaos_and_periodic_reconciliation() -> dict[str, Any]`
- `_box_slope_on_pts(pts_2d: np.ndarray, grids: tuple[int, ...]=(8, 16, 32, 64)) -> tuple[float, dict[int, int]]`
- `run_section_4_4_and_4_5_grokking_mess3_and_hinf() -> dict[str, Any]`
- `run_section_17_lean_transcendental_and_reverification() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_h_foundations_and_lean_double_pendulum.py
Phase H `§14 PHASE-H-FOUNDATIONS-LO-AND-LEAN-DOUBLE-PENDULUM-0`: Verifies Foundations L–O ledger expansion and machine-checks all `10 / 10` Phase H double-pendulum, guarded quotient-rule Fréchet, zero-gravity `J = p1 + p2` conservation, relative-coordinate energy reduction, separatrix vs stationary-arm ray distinctness, spatial parity vs time-reversal, parity-split Koopman sector commutation, complex mass-matrix singularity locus `Delta = k*pi +/- i*log(sqrt(2)+1)`, holomorphic Schwarz conjugation equivariance, and third-order complex-step theorems in Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`), alongside fresh re-verification of all `25 / 25` prior transcendental pendulum, polynomial Hamiltonian/Grönwall, and Taylor-model theorems (`35 / 35` total).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_foundations_lo_numerical_cross_checks() -> dict[str, Any]` — Independent high-precision (`mpmath dps = 80`) reference cross-checks
- `run_all_lean_suites() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_i_foundations_and_lean_adaptive_adjoint_spectral.py
Phase I `§2..§13 PHASE-I-FOUNDATIONS-PS-AND-LEAN-ADAPTIVE-ADJOINT-SPECTRAL-0`: Verifies Foundations P–S ledger expansion (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§18–21) and machine-checks all `10 / 10` Phase I theorems (`PI_CERT_1..PI_CERT_10`: nodal non-identifiability, domain-guarded relational backward pre-images, continuous `HasRealDerivAt` tangent-adjoint pairing conservation, discrete 3-step reverse-mode chain-rule duality, Coifman-Wickerhauser dyadic best-basis DP optimality, classical frame superposition interference, Laplace-resolvent antiderivative & finite-horizon remainder, imaginary-time spectral-gap damping vs inverse blowup, quadratic gradient-flow ODE & discrete GD stability, and unstructured candidate-landscape indistinguishability) in Lean 4 (`v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`, `#print axioms` audited), alongside fresh re-verification of all `35 / 35` prior Phase E–H Lean theorems (`45 / 45` total).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_foundations_ps_numerical_cross_checks() -> dict[str, Any]` — Independent high-precision (`mpmath dps = 80`) reference cross-checks
- `run_all_lean_suites() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_j_reconciliation_foundations_and_lean.py
Phase J `PRE-REG PHASE-J-RECONCILIATION-0-FOUNDATIONS-TW-AND-LEAN-55`: Executes Priority-Zero quantitative verifications (§§4.2, 4.6, 4.7, 4.8 & §24: disjoint 3-way `(x_fit, x_val, x_ood)` routing split with strict `x_fit`-only fingerprinting and fixed discarded-second-try accounting; 4-mechanism `cosh(22*pi*0.55)` Cauchy-FFT aliasing forensics; self-contained cold-decoded `WSEQ` binary sequence predictors passing zero training tokens to the decoder + exact step-wise `KL(P_true || P_hat)`; and explicit rank-2 operator `A = I - 0.9 u u^T + 9 v v^T` ground-state complexity & high-temperature Gibbs uniformity vs disconnected-graph non-reachability), verifies Foundations T–W (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§22–25) and the Consolidated 76-Study Research Registry (`docs/MATHEMATICAL-RESEARCH-REGISTRY.md`), and machine-checks all `10 / 10` new Phase J theorems (`PJ_CERT_1..PJ_CERT_10`) plus fresh re-verification of all `45 / 45` prior Phase E–I Lean 4 theorems (`55 / 55` total in `leanprover/lean4:v4.33.0-rc2`, `0` `sorry`, `0` `native_decide`).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `run_foundations_tw_and_registry_cross_checks() -> dict[str, Any]` — Independent high-precision (`mpmath dps = 80`) reference cross-checks
- `run_all_55_lean_theorems() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_k_reconciliation_puiseux_lie_poincare_and_lean.py
Phase K `PRE-REG PHASE-K-RECONCILIATION-0-PUISEUX-MONODROMY-1-LIE-POINCARE-1-AND-LEAN-67`: Executes:   1. Priority-Zero reconciliation checks (`§1`): preservation audit of all `67 / 67`      prior December JSON receipts (`logs/research_2026_12_02` through `logs/research_2026_12_11j`),      strictly disjoint `WREC_ORD2` recurrence fit/val verification (`0` index overlap),      and Foundations X–AA (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§26–29) cross-checks.   2. `PENDULUM-PUISEUX-MONODROMY-1` (`§2`): exact polynomial cancellation proof,      70-digit `mpmath` complex quadrature (`|tau_*(g=0)| = 1.14766045787703059266`),      exponent test (`1/2` vs `2/3` vs odd-sheet codimension-1 holomorphic `1`),      unbiased logarithmic-derivative Cauchy-Padé exponent recovery (`alpha = 2/3`),      covering-chart `w = (tau - tau_*)^{1/3}` regularization, and explicit 1-, 2-, 3-loop      complex ODE `Z_3` monodromy of the full 4D state `(q1, q2, p1, p2)` for BOTH      `g = 0` and nonzero gravity `g > 0` (`R in {1, 2, 3, 8, 16}`).   3. `ADAPTIVE-LIE-PADE-STEPPER-0` & `POINCARE-MULTI-RETURN-TANGLE-1` (`§18`).   4. `LEAN-PHASE-K-PUISEUX-WIDTH-AMGM-QUOTIENT-0`: `12 / 12` new machine-checked Lean 4      theorems (`PK_CERT_1..PK_CERT_12`) + fresh re-verification of all `55 / 55` prior      Phase E–J Lean 4 theorems = `67 / 67` total (`0` `sorry`, `0` `native_decide`).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_x_to_aa_and_receipt_preservation_audit() -> dict[str, Any]` — Audit all `67 / 67` historical December JSON receipts against `BASELINE_MAIN_SHA`
- `run_all_67_lean_theorems() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_l_reconciliation_kl_puiseux_and_lean80.py
Phase L `PRE-REG PHASE-L-RECONCILIATION-0-KL-ALLOC-0-PUISEUX-CLASS-0-AND-LEAN-80`: Executes:   1. Priority-Zero reconciliation & code repairs (`§1`): preservation audit of all `72 / 72`      prior December JSON receipts (`logs/research_2026_12_02` through `logs/research_2026_12_11k`),      Foundations AB–AE (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§30–33) 80-digit cross-checks,      `A = [[2,1],[1,2]]` `exp(-t A)` off-diagonal sign repair, nonsymmetric circulant `T2` FFT      reconstruction repair, and `O(p log p)` continuous rank-1 obstruction extraction.   2. `SENSITIVITY-KL-RESOURCE-ALLOCATION-0` (`§2`): `exp(KL(w || q) - 2 h ln 2)` unequal-group      identity, 5-level Data-Processing Partition Monotonicity & discrete-budget DP hierarchy      selection, zero-sensitivity/correlated-error controls, and 10-profile held-out router benchmark.   3. `PUISEUX-REGIME-CLASSIFICATION-0` (`§17` & Addendum `§7`): automated dominant-balance      exponent discovery (`2/3` generic vs `1/1` odd-sheet cancellation), 2-term Puiseux expansion,      observable smoothness taxonomy, `g > 0` contour/step-size convergence, and chart switching.   4. `LEAN-PHASE-L-KL-RECOVERY-QUOTIENT-LAWGEOM-0`: `13 / 13` new machine-checked Lean 4      theorems (`PL_CERT_1..PL_CERT_13`) + fresh re-verification of all `67 / 67` prior      Phase E–K Lean 4 theorems = `80 / 80` total (`0` `sorry`, `0` `native_decide`, `0` warnings).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_ab_to_ae_and_receipt_preservation_audit() -> dict[str, Any]` — Audit all `72 / 72` historical December JSON receipts against `BASELINE_MAIN_SHA`
- `run_all_80_lean_theorems() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_m_reconciliation_quotient_bounds_and_lean96.py
Phase M `PRE-REG PHASE-M-RECONCILIATION-0-FUNC-QUOTIENT-0-BOUNDS-1-AND-LEAN-96`: Executes:   1. Priority-Zero verification & repairs (`§§2–3`): preservation audit of all `77 / 77`      prior December JSON receipts (`logs/research_2026_12_02` through `logs/research_2026_12_12l`),      Foundations AF–AI (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§34–37) 80-digit `mpmath`      cross-checks, direct reproduction and repair of the `1 - x` (`cost 4` vs Phase L `LB 7` -> `4`),      `2 + 1/x` (`cost 11` vs `14` -> `11`), and `x + 1/x` (`cost 11` vs `15` -> `11`) AST lower-bound      counterexamples, unequal-group `[n=(2,3), s^2=(5,4), B_rem=3]` marginal-greedy suboptimality      witness (`14.5` vs `13.0` exact DP), and equal-error polynomial-vs-LUT latency/memory frontiers.   2. `FUNCTIONAL-INFORMATION-QUOTIENT-0` (`§4`, Foundation AF): singular-kernel and strictly      injective anisotropic parameter-vs-task ranking reversals, pullback nullspace `ker(J^T W J) = ker J`,      task factorization `T = D o Q <-> ker_eq(Q) <= ker_eq(T)` & `|Z_min| = |Im(T)|` vs      `epsilon`-similarity non-transitivity, and finite Shannon `I(Theta; Q_1) < I(Theta; Q_2)` with      `I(T(Theta); Q_1) > I(T(Theta); Q_2) = 0`.   3. `AUTONOMOUS-BOUND-SOUNDNESS-REPAIR-1` (`§3.2`): exhaustive small-grammar AST enumeration      (`cost <= 11`, `0` violations), joint 2D bivariate Bernstein/Sturm/resultant domain-safety      certification over `[x_lo, x_hi] x [a_lo, a_hi]`, and 6-task search benchmark against      Uninformed BFS, Uniform-Cost Dijkstra, Iterative-Deepening DFS, and Structural Best-First.   4. `LEAN-PHASE-M-FOUNDATIONS-0`: `16 / 16` new machine-checked Lean 4 theorems (`PM_CERT_1..PM_CERT_16`)      + fresh re-verification of all `80 / 80` prior Phase E–L Lean 4 theorems = `96 / 96` total      (`0` `sorry`, `0` `native_decide`, `0` warnings).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_af_to_ai_and_receipt_preservation_audit() -> dict[str, Any]` — Audit all `77 / 77` historical December JSON receipts against `BASELINE_MAIN_SHA`
- `run_all_96_lean_theorems() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_n_reconciliation_mod3_replay_func_rd_and_lean112.py
Phase N `PRE-REG PHASE-N-RECONCILIATION-0-MOD3-REPLAY-1-FUNC-RD-0-AND-LEAN-112`: Executes:   1. Priority-Zero verification & Foundation AJ–AM 80-digit `mpmath` cross-checks (`§§2–3`):      preservation audit of all `82 / 82` historical December JSON receipts (`logs/research_2026_12_02`      through `logs/research_2026_12_12m`) bit-identical against `BASELINE_MAIN_SHA`, plus      80-digit `mpmath` cross-checks of Foundations AJ–AM (`docs/MATHEMATICAL-FOUNDATION-LEDGER.md` §§38–41).   2. `INDEPENDENT-MOD3-CERT-REPLAY-1` (`§3.1`, Foundation AM): complete exact-rational witness      container `WCRT` covering all `26,565` unordered cone pairs (`325` `G_72` orbits + `17,026`      Stage-0 collisions + `(0,0)` / 1D axis / `16`-face `S^1_inf x S^1_inf` area-`4` dyadic/simplicial      partitions) replayed in a standalone cold-subprocess pure-`Fraction`/integer verifier      (`0` `numpy`, `0` `float`, `0` LP calls) + `8 / 8` adversarial mutation/omission fail-closed      rejection tests, establishing `d_min(3) = 3` for `h(a,b) = ReLU(u_a + v_b) in R^2` + affine readout.   3. `MOD5-WIDTH2-RANK2-POLAR-CAD-0` (`§19` — Banked Study Executed): exact `5 x 5` monotone additive      ReLU pattern enumeration, dihedral `G_400` orbit reduction, exact Stage-0/Stage-1/axis Farkas      elimination, and multi-start width-2 margin ceiling (`k_max / 25`).   4. `APPROXIMATE-FUNCTIONAL-QUOTIENT-RATE-DISTORTION-0` (`§4`) &      `FUNCTIONAL-QUOTIENT-EXECUTION-AMORTIZATION-0` (`§5`, Foundation AJ): Chebyshev fiber radius,      `2*eps` impossibility, punctured non-attainment vs Jung attainment, `L^2` Pythagoras,      distributional predictive KL `min_q E_X[KL(p||q)] = I(Y; X | Z)`, cold `WFQT` basis-charged vs      fixed-query precomputed observable output `y = J theta`, and multi-step invariant-subspace quotient      operator composition.   5. `GROUP-INDUCED-FISHER-ISOTROPY-0` (`§6`, Foundation AK): 80-digit `mpmath` verification of      `G_bar = [1 - (alpha - beta)^2]/(p - 1) * I` (`kappa_2 == 1`), finite-group Schur irreducibility      across real/complex/quaternionic division-algebra types, multiplicity `m >= 2` anisotropy,      nonuniform class priors, and supported-subspace isotropy vs full-space nullspace `kappa_2 = inf`.   6. `LEAN-PHASE-N-FOUNDATIONS-0` (`§29`): `16 / 16` new machine-checked Lean 4 theorems (`PN_CERT_1..16`)      + fresh re-verification of all `96 / 96` prior Phase E–M Lean 4 theorems = `112 / 112` total      (`0` `sorry`, `0` `native_decide`, `0` warnings).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_aj_to_am_and_receipt_preservation_audit() -> dict[str, Any]` — Audit all `82 / 82` historical December JSON receipts against `BASELINE_MAIN_SHA`
- `run_all_112_lean_theorems() -> dict[str, Any]`
- `main() -> None`

### scripts/study_phase_o_reconciliation_general_bpl_and_lean158.py
Phase O — Suite 1 Driver: `PRE-REG PHASE-O-SUITE-1-RECONCILIATION-GENERAL-BPL-MOD3-HARDENED-AND-LEAN-158`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_foundations_au_to_az_and_receipt_preservation_audit() -> dict[str, Any]` — Verify all `91 / 91` prior December JSON receipts bit-identical against `BASELINE_MAIN_SHA`
- `run_all_158_lean_suites() -> dict[str, Any]` — Compile and verify `LEAN-PHASE-O-FOUNDATIONS-0` (`20` new theorems) plus live
- `main() -> None`

### scripts/study_phase_p_reconciliation_typed_bpl_came2_and_248k_sound.py
Phase P — Suite 1 Driver: `PRE-REG PHASE-P-SUITE-1-RECONCILIATION-TYPED-BPL-LEAN-174-CAME2-AND-248K-SOUND`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `run_all_174_lean_suites() -> dict[str, Any]` — Compile and verify `LEAN-PHASE-P-FOUNDATIONS-0` (`16` new theorems) plus live
- `main() -> None`

### scripts/study_phase_q_reconciliation_exact_integrity_and_alg_kernels.py
Phase Q — Suite 2 Driver: `PRE-REG PHASE-Q-SUITE-2-RECONCILIATION-EXACT-INTEGRITY-PROVENANCE-AND-ALGEBRAIC-KERNELS`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_phase_r_reconciliation_global_precision_and_mobius.py
Driver for Phase R Suite 1: Additive Phase Q Reconciliation (§3), 8,192-Bit End-to-End Extreme-Precision Reference (Addendum §1), Reverse Global Precision Demotion & 7-Region Boolean Möbius Interaction Atlas (Addendum §§2–3), and Certified Global Precision Resource Allocation (Addendum §4 & Main §9.1).

- `_sha256_file(path: Path) -> str`
- `main() -> int`

### scripts/study_phase_s_audit_repro_and_precision_geometry.py
Phase S Suite 1 Driver: Phase R Audit Reproduction, CAME_v5, and Algorithm-Induced Precision Geometry.

- `main() -> int`

### scripts/study_phase_t_algorithm_discovery_plateau_and_self_opt.py
Phase T3 (Flagship) Entry Point: Algorithm Discovery vs Recall, Sealed Transfer (`n=64..4096`), AST-Bound Formal Verification (`Axiom IV=11` + `Lean 4` + `C++23`), Equal-Compute Plateau Fork Hypothesis Test (`live MLX LoRA`), and Isolated Decoder Workload Self-Application (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_boundary_sampling_and_adaptive_precision.py
Phase T7 Entry Point: Unbiased Random Boundary Sampling, Trajectory-Adaptive Precision, and Sensitivity vs Chaos (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_domain_robust_shrinkage.py
Phase T5 Entry Point: `DOMAIN-ROBUST-SHRINKAGE-SHARED-SUBSPACE-0` (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_lean_cumulative_verification.py
Phase T Cumulative Lean 4 Verification Entry Point (`240 / 240` propositions, `2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_learned_dag_ablation_and_macros.py
CLI runner for Phase T1: neural DAG synthesis ablation, budget curves, fresh families & macro induction.

- `main() -> None`

### scripts/study_phase_t_mod5_deep_114_and_20shard_replay.py
Phase T Addendum Entry Point: `MOD5-DEEP-114-ESCALATION-AND-20SHARD-GUARDED-REPLAY-5` (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_mod5_stage4_audit_and_cad.py
Phase T2 Entry Point: `MOD5-STAGE4-BILINEAR-CROSS-RATIO-CAD-358-0` (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_numerical_errata_and_claim_ledger.py
CLI runner for Phase T0: numerical errata, outward bound repair, split gates & claim ledger audit.

- `main() -> None`

### scripts/study_phase_t_optimizer_gauge_geometry.py
Phase T6 Entry Point: Optimizer Gauge Geometry, Automatic Transformation Inference, and Downstream Tests (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_t_structured_transformers_and_kernels.py
Phase T4 Entry Point: Structured 1-Block Transformers, Position/Token/Delay Randomization, and Fast Kernels (`2026-12-18T`).

- `main() -> None`

### scripts/study_phase_u0_haar_repair_and_orientation.py
Phase U0 Entry Point: `PHASE-T4-HAAR-ALIASING-REPAIR-AND-ORIENTATION-REQUALIFICATION-0` (`2026-12-19U`).

- `main() -> None`

### scripts/study_phase_u1_butterfly_language_model.py
Flagship Phase U1 Driver & Standalone Inference CLI (`PHASE-CONTROLLED-RECURSIVE-BUTTERFLY-AUTOREGRESSIVE-LM-0`).

- `_strip_private_eval_arrays(ev: dict[str, Any]) -> dict[str, Any]`
- `_apply_ptq_phase_rounding_inplace(model: MLXButterflyCausalLM, n_roots: int) -> None` — Round learned continuous `theta` angles in-place to nearest `2*pi / M` root of unity (`PTQ`).
- `_clone_model_weights(src: MLXButterflyCausalLM, dst: MLXButterflyCausalLM) -> None`
- `_perturb_phases_inplace(model: MLXButterflyCausalLM, mode: str, seed: int=999) -> None` — Post-training causal phase interventions (`L62, L73`):
- `run_cli_inference(ckpt_prefix: Path, tok_path: Path, prompt: str, max_new_tokens: int) -> None`
- `main() -> None`

### scripts/study_phase_u2_hardware_qualification_and_alman_rao.py
CLI runner for Phase U2 (`HARDWARE-QUALIFICATION-132X-AND-ALMAN-RAO-0`).

- `main() -> None`

### scripts/study_phase_u3_mod5_bottleneck_and_hcone_acceleration.py
CLI runner for Phase U3 (`MOD5-101-ORBIT-BOTTLENECK-AND-HCONE-ACCELERATION-0`).

- `main() -> None`

### scripts/study_phase_u4_grammar_induction_and_plateau_routing.py
CLI runner for Phase U4 (`GRAMMAR-INDUCTION-GATED-ROUTING-AND-REPLAY-PLATEAU-0`).

- `main() -> None`

### scripts/study_phase_u5_native_qwen_gauges_and_zero_regret_audit.py
CLI runner for Phase U5 (`NATIVE-QWEN-GAUGES-ZERO-REGRET-AUDIT-AND-ISOLATED-BUTTERFLY-0`).

- `main() -> None`

### scripts/study_phase_u6_phase_composition_and_multiscale_memory.py
CLI runner for Phase U6 (`PHASE-COMPOSITION-POWERS-AND-MULTISCALE-MEMORY-0`).

- `main() -> None`

### scripts/study_phase_u7_fractal_dynamics_rap_and_lean.py
CLI runner for Phase U7 & Cumulative 250-Proposition Lean 4 Verification (`FRACTAL-DYNAMICS-JOINT-RAP-AND-LEAN-250-0`).

- `main() -> None`

### scripts/study_phase_v0_audit_closure.py
Driver for Phase V0 PR #33 & Phase U independent audit closure (`logs/research_2026_12_19v/phase_v0_audit_closure.json`).

- `main() -> int`

### scripts/study_phase_v1_metal_butterfly.py
Driver for Phase V1 Flagship A: Fused Apple Metal Learned-Phase & Paley-12 Mixed-Hadamard Butterflies.

- `main() -> int`

### scripts/study_phase_v2_shared_token_table.py
Driver for Phase V2: Shared Token Table Compression & Tammes/Thomson Angular Crowding Diagnostics.

- `main() -> int`

### scripts/study_phase_v3_joint_exported_triad.py
Run Phase V3: Single Exported Checkpoint Triad, Multi-Seed Deduplicated Confirmation & Qwen/Hybrid Continuations (`2026-12-19V`).

- `main() -> None`

### scripts/study_phase_v4_mod5_final_five.py
Run Phase V4: Final Five Mod-5 Survivors (`can_s1 = 507375`), `GL_9(Z)` Orbit Transport & `358 / 358` Stage-4 Closure (`2026-12-19V`).

- `main() -> None`

### scripts/study_phase_v5_subgoal_discovery.py
Run Phase V5: Bounded 2-Stage Subgoal Synthesis & Combinatorial Ambiguity Controls (`2026-12-19V`).

- `main() -> None`

### scripts/study_phase_v6_chart_switching_and_lyapunov.py
Run Phase V6: Certified Coordinate-Chart Switching & Nonnormal Operator Growth (`2026-12-19V`).

- `main() -> None`

### scripts/study_phase_v7_navier_stokes_recurrence.py
Driver for Phase V7 Flagship B: Self-Similar Navier-Stokes Logarithmic-Time Recurrence & PDE Controls.

- `main() -> int`

### scripts/study_phase_v8_analytic_continuation_and_flint_hills.py
Run Phase V8: Analytic Continuation, Flint Hills Stress, Noncommuting SO(3) Powers & Mandelbrot Horizons (`2026-12-19V`).

- `main() -> None`

### scripts/study_phase_v9_checkable_proof_map.py
Run Phase V9: Human-Checkable Proof Map, Second Checker, Literature Patterns, Self-Discovery & Lean 260/260.

- `main() -> None`

### scripts/study_phase_w0_audit_and_stage1_stream_replay.py
Driver for Phase W0 (`W0a` Corrected-Source Audit Package + `W0b` `MOD5-STAGE1-FULL-STREAM-REPLAY-0`).

- `main() -> None`

### scripts/study_phase_w10_minimum_sufficient_and_axiom_checker.py
Driver for Phase W10 (`Minimum Sufficient Representation & Independent Axiom Answer Checker`).

- `main() -> None`

### scripts/study_phase_w13_metal_butterfly_triad_ladder.py
Driver for Phase W13 (`W13a` V3 Baseline & Crossed Vocab + `W13b` `METAL-BUTTERFLY-TRIAD-D512-0` Width Ladder).

- `main() -> None`

### scripts/study_phase_w15_nonlinear_flow_prediction.py
CLI driver for Phase W15 (`Nonlinear 3D Flow Prediction with Independent Solver Acceptance`).

- `main() -> int`

### scripts/study_phase_w16_eca_replication_gate_ablations_and_rule136.py
CLI driver for Phase W16 (`4-Archive ECA Replication, Gate Ablations, Clean-Room Blind Proposer & Rule 136`).

- `main() -> int`

### scripts/study_phase_w1_w2_w3_w11_w12_fastforward_controller_and_kedmd.py
CLI driver for Phase W1, W2, W3, W11, and W12 (`Fast-Forwarding, Controller, Discovery, Implicit Kernels & kEDMD`).

- `main() -> int`

### scripts/study_phase_w4_live_qwen_koopman_skipping.py
Driver for Phase W4 (`Can a Koopman Model Accelerate an Actual LLM?` on live Qwen2.5-0.5B + Qwen3-30B-A3B).

- `main() -> None`

### scripts/study_phase_w5_w6_w14_certificates_memory_and_next_state.py
CLI driver for Phase W5, W6, and W14 (`Winner Certificates, KV Memory Policies & Next-State Counterexamples`).

- `main() -> int`

### scripts/study_phase_w7_w8_w9_continuous_reasoning_koopman_and_multifuture.py
CLI driver for Phase W7, W8, W9, and W14.4 (`Continuous Latent Reasoning, Koopman Answer Evolution & Multiple Futures`).

- `main() -> int`

### scripts/study_phase_w_lean_formal_certificates.py
CLI driver for Phase W Lean 4 Formal Certificates (`PW_CERT_1` through `PW_CERT_8`).

- `main() -> int`

### scripts/study_physics_distill_lang_bridge_and_qwen_atlas.py
Phase E Priorities 7 & 8 (`§9 MATH-IR-PHYSICS-DISTILL-1`, `§11 LANGUAGE-COMPRESSION-BRIDGE-0`, and `§12 QWEN38-BILINEAR-ATLAS-1`).

- `_git_sha() -> str`
- `_rk4_integrate(f_vec, z0: np.ndarray, dt: float, n_steps: int) -> np.ndarray`
- `_symplectic_midpoint_integrate(f_ham_vec, z0: np.ndarray, dt: float, n_steps: int) -> np.ndarray` — 2nd-order implicit midpoint integrator (`z_{k+1} = z_k + dt * J nabla H((z_k + z_{k+1})/2)`),
- `_empirical_symplectic_divergence_screen(z_obs: np.ndarray, dz_obs: np.ndarray) -> dict[str, float | bool]` — Fit a degree-3 polynomial vector-field surrogate on `(z_obs, dz_obs)` solely to measure
- `_discover_blind_hamiltonian_math_ir(z_obs: np.ndarray, dz_obs: np.ndarray, var_names: list[str], delta_f: float=0.002) -> dict[str, Any]` — Blindly screen `(z_obs, dz_obs)` for canonical symplectic structure; if conservative,
- `run_physics_distillation_study() -> dict[str, Any]`
- `_roundtrip_arith_code_tokens(probs_tv: np.ndarray, tokens_t: np.ndarray) -> dict[str, Any]` — Lossless round-trip arithmetic coding via `IntArithEncoder` / `IntArithDecoder`.
- `_generate_controlled_sources(total_len: int, seed: int=20261208) -> list[dict[str, Any]]` — 8 controlled symbolic sequence sources over alphabet `V = 12` (`0..11`) with exact
- `_predict_ppm_ngram(train_seq: np.ndarray, eval_ctx: np.ndarray, eval_seq: np.ndarray, v_sz: int=12, max_order: int=3) -> tuple[np.ndarray, int]` — Smoothed variable-order n-gram (`order <= 3` backoff) trained on `train_seq`, predicting unseen `eval_seq`.
- `_predict_structural_grammar_bridge(train_seq: np.ndarray, eval_ctx: np.ndarray, eval_seq: np.ndarray, v_sz: int=12) -> tuple[np.ndarray, int, str]` — Compact executable structural grammar learner testing:
- `_predict_tiny_microlm(train_seq: np.ndarray, eval_ctx: np.ndarray, eval_seq: np.ndarray, v_sz: int=12) -> tuple[np.ndarray, int]` — Bounded CPU `MicroLM` (`d=24, layers=2, heads=4, ffn=48`, ~13k params, ~0.25s train) evaluated
- `run_language_compression_bridge_study() -> dict[str, Any]`
- `_vectorized_2x2_signed_stats(m_blocks: np.ndarray) -> dict[str, Any]` — Vectorized exact signed 4-basis `M_2(R)` decomposition for an array `m_blocks` of shape `[..., 2, 2]`.
- `_extract_qk_and_ov_plane_blocks(wq_full: np.ndarray, wk_full: np.ndarray, wv_full: np.ndarray, wo_full: np.ndarray, gq: np.ndarray, gk: np.ndarray) -> dict[str, np.ndarray]` — Extract `2x2` QK and OV blocks across all 24 query heads (`g = h // 6` KV group):
- `run_qwen38_bilinear_atlas_study() -> dict[str, Any]`
- `main() -> None`

### scripts/study_polar_blowup_mod3_blind_singularity_fourier_and_walsh.py
Phase M `PRE-REG POLAR-BLOWUP-MOD3-3-BLIND-SINGULARITY-0-FOURIER-SIMPLEX-0-AND-WALSH-0`: Executes:   1. `POLAR-BLOWUP-MOD3-CORNER-3` (`§13`): exact `Fraction` real projective / polar corner sector      & 1D edge-normal blow-up Positivstellensatz across all `15` previously unclosed Stage-3      bilinear orbits (`297` cones) and all `26,565` cones of 1-layer `p = 3` width-2 ReLU.   2. `BLIND-SINGULARITY-ATLAS-DISCOVERY-0` (`§12`): 14-system genuinely blinded black-box ODE/coupled-ODE      singularity & logarithmic-resonance analyzer + automated conditioning-gated chart switching.   3. `GROUP-FOURIER-SIMPLEX-ROBUSTNESS-0` (`§14` & Foundation AH): 80-digit `mpmath` regular-simplex      identities and cold `WMOD\x01` 8-family modular benchmark (`p in {17, 31}`) scored on true      output-logit Fisher conditioning `kappa_2(I_logit)`, low-bit/noise robustness, and discoverability.   4. `WALSH-BOOLEAN-STRUCTURAL-DISCOVERY-0` (`§15`): fast `O(n 2^n)` FWHT vs flat-spectrum bent      functions (`1,024 / 1,024` equal Walsh modes vs `24 B` bilinear DAG!) + `64 x 64` blind      structured operator discovery.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_quotient_coverage1_and_slt_llc1.py
Phase D `§8 QUOTIENT-COVERAGE-1` & `§9 SLT-LLC-1`: 1. Calibrates and validates the localized tempered SGLD Local Learning Coefficient    estimator (`Lau, Furman, Wang, Murfet & Wei, AISTATS 2025`) against exact known    RLCTs (`regular ax+b: lambda=1.0`, `singular abx at (1,1): lambda=0.5`,    `singular abx at (0,0): lambda=0.5`) plus a 9-cell `(gamma, eps)` sensitivity grid. 2. Sweeps disjoint unordered symmetry-orbit coverage across 9 levels on `(a+b) mod 17`    (`153` orbits, `n=5` seeds), 5 levels on `(a+b) mod 19` (`190` orbits, `n=5` seeds),    deconfounds the `113/153 = 73.86%` realized PCG64 orbit coverage under both equal    optimizer steps and equal pair exposures, and runs a non-commutative `(2a+b) mod 17`    (`289` trivial-quotient orbits, `n=5` seeds) control. 3. Tracks localized tempered SGLD `llc_hat(theta_t)` alongside train/unseen-orbit CE    and accuracy, Fourier `k_95`, raw/lossless weight bytes, and discrete two-part    functional MDL bytes across grokking vs non-grokking checkpoints. Emits `logs/research_2026_12_07d/quotient_coverage1_and_slt_llc1.json`.

- `estimate_llc_tempered_sgld(loss_fn, params_star: list[torch.Tensor], n_samples: int, *, gamma: float=20.0, eps: float=0.0001, n_burn: int=120, n_draws: int=120, n_chains: int=3, beta_mult: float=1.0, seed: int=20261207) -> dict[str, Any]` — Localized tempered SGLD estimator of the Local Learning Coefficient (`Lau et al., 2025`):
- `run_llc_analytic_validation_and_sensitivity() -> dict[str, Any]` — §9A: Validate localized tempered SGLD against exact Watanabe RLCTs BEFORE
- `class ModSymmetricMLP` (forward, forward_functional)
- `class ModAsymmetricMLP` (forward)
- `_embedding_fourier_k95(emb_w: np.ndarray) -> int`
- `_compute_discrete_modular_twopart_mdl_bytes(pred_table_flat: np.ndarray, true_table_flat: np.ndarray, p_mod: int, lossy_int8_weight_bytes: int) -> dict[str, int]` — Executable discrete two-part MDL byte length on the full `p x p` modular table (`§9B`):
- `_train_single_quotient_split(p_mod: int, n_train_orbits: int, seed: int, *, total_steps: int=7500, weight_decay: float=2.5, symmetric_task: bool=True) -> dict[str, Any]`
- `run_quotient_coverage1_phase_diagram() -> dict[str, Any]` — §8 `QUOTIENT-COVERAGE-1`: Dense disjoint symmetry-orbit sweep across `mod 17`,
- `run_slt_llc1_grokking_trajectories() -> dict[str, Any]` — §9B `SLT-LLC-1`: Track localized tempered SGLD `llc_hat(theta_t)` + 6 companion
- `main() -> None`

### scripts/study_qwen38_architecture_and_identifiability.py
Qwen3.8-27B static operator census, exact continuous/discrete gauge symmetry verification, and training-distribution non-identifiability study (`PRE-REG QWEN38-OPERATOR-GAUGE-AND-IDENTIFIABILITY-0`).

- `run_section4_qwen38_static_census() -> dict`
- `_rms_norm_f64(x: torch.Tensor, weight: torch.Tensor, eps: float=1e-06) -> torch.Tensor`
- `_apply_partial_rope_f64(x: torch.Tensor, d_rot: int, theta: float=10000000.0) -> torch.Tensor` — Half-rotated RoPE on first `d_rot` dims of x [B, S, H, d_h]; remaining `d_h - d_rot` pass through.
- `_rand_orthogonal(n: int, gen: torch.Generator, det_pos: bool=False) -> torch.Tensor`
- `run_section5_operator_gauge_symmetries() -> dict`
- `_solve_rational_linear_3x3(a, b)`
- `run_section6_training_identifiability() -> dict`
- `main() -> int`

### scripts/study_qwen38_bilinear_qk0_and_cert_taylor0.py
Phase D `§11 QWEN38-BILINEAR-QK-0` & `§12 MULTILAYER-CERT-TAYLOR-0`:

- `_neox_partial_rope_matrix_64(delta_pos: float, rope_theta: float=10000000.0) -> np.ndarray` — Exact 64x64 NeoX half-split rotary matrix pairing `(r, r + 32)` for `r in 0..31`.
- `_exact_bilinear_sv_via_qr(u_left: np.ndarray, m_core: np.ndarray, v_right: np.ndarray) -> np.ndarray` — Exact nonzero singular values of `u_left.T @ m_core @ v_right` (`5120 x 5120`)
- `_sv_metrics(sv: np.ndarray) -> dict[str, float | int]`
- `_plane_2x2_wirtinger_anti_mass(u_q_2xd: np.ndarray, u_k_2xd: np.ndarray) -> tuple[float, float]` — Compute O(5120)-basis-invariant `2x2` plane cross-gram `M = U_Q @ U_K.T`
- `run_section11_qwen38_bilinear_qk() -> dict[str, Any]` — §11 `QWEN38-BILINEAR-QK-0`: Read-only Layer-23 joint QK bilinear geometry.
- `_train_2d_mlp(target_fn, h1: int, h2: int, seed: int, domain_l: float=1.5, steps: int=2000) -> MultilayerTanhMLP`
- `run_section12_multilayer_cert_taylor0() -> dict[str, Any]` — §12 `MULTILAYER-CERT-TAYLOR-0`: Two-stage Exact-DAG + 2nd-Order Quadratic Taylor Model
- `main() -> None`

### scripts/study_qwen38_forced_router_late_wrpr_and_interference.py
Phase M `PRE-REG QWEN38-FORCED-ROUTER-1-LATE-WRPR-1-AND-MULTILAYER-INTERFERENCE-0`: Executes strictly read-only on local retained `Qwen3.8-27B` artifacts:   1. `SENSITIVITY-ROUTER-FORCED-PROBE-ATLAS-1` (`§8` & `§3.4`): native Shard-18 `mtp.fc` pre-fusion      self-certification vs raw `h_63` bypass, forced-VJP counterfactuals across `14` GDN/SwiGLU/Attn      boundaries, and `7`-gate disjoint router benchmark charging 100% of forward + backward diagnostics.   2. `QWEN38-LATE-ATTN-WRPR-READONLY-1` (`§9`): cold `WRPR\x01` & `WRPR\x02` residual repair across      `L23` Vendor, late Full-Attention peak band `L51, L55, L59, L63` Arm C, and native `MTP0` Vendor,      factorized execution traffic/latency, and downstream `L59..L63 -> final_norm -> lm_head` logit KL.   3. `MULTILAYER-RESIDUAL-INTERFERENCE-0` (`§10` & `§3.5`): Two-Sided Golub-Kahan Block Lanczos SVD      verifying both left & right residuals across homogeneous all-Arm-C chains, contexts, and token      positions, 5-layer cross-layer interference decomposition, and 6-arm joint/shared-subspace repair.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_qwen38_multilayer_kl_atlas_transport_and_holomorphic.py
Phase L `PRE-REG QWEN38-MULTILAYER-KL-ATLAS-0-SUBSPACE-TRANSPORT-0-AND-HOLO-ATLAS-1`: Strictly read-only multi-layer `Qwen3.8-27B` qualification executing:   1. Per-context AND per-token 454-token vendor & Arm-C reconstructed-forward parity (`§1` + `§6`).   2. All-64-layer (`496` tower projections) Tier-0 weight-norm `KL(w || q_W)` census +      10-boundary 3-tier diagnostic cascade (`Tier-0 -> Tier-1 -> Tier-2 4-VJP`), calibration      token sweep (`14, 52, 98`), math/reason vs chat/know MLP regime KL, and cold two-sided      `WRPR\x01` task-weighted residual repair on `L23 v_proj`.   3. `INTERLAYER-SINGULAR-SUBSPACE-TRANSPORT-0` (`§7`): converged Block Subspace Rayleigh-Ritz      SVD across the 6-layer causal chain `L22 -> L23 -> L24 -> L25 -> L26 -> L27`, principal      angles, and recursive downstream pullback `G_22 = J_22^T G_23 J_22`.   4. `QWEN38-HOLOMORPHIC-COMPLEX-STEP-ATLAS-1` (`§8`): all 7 contexts, early/final/cross-token      causal probes, 5 direction classes, 10 sub-operator boundaries, complex branch-radius      breakdown sweep, and directional probe wall-clock accounting.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_qwen38_real_tensor_symmetries.py
Study 1 (2026-12-05): Real Qwen3.8-27B Trained-Tensor Operator Symmetry & Numerical Qualification (`PRE-REG QWEN38-REAL-TENSOR-SYMMETRY-1`).

- `_sha256_bytes(b: bytes) -> str`
- `_rms_norm_f64(x: torch.Tensor, g: torch.Tensor, eps: float=1e-06) -> torch.Tensor`
- `_l2_norm_f64(x: torch.Tensor, eps: float=1e-06) -> torch.Tensor`
- `_apply_partial_rope_f64(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int=64, theta: float=10000000.0) -> torch.Tensor` — Exact 64-dim partial NeoX/half-split RoPE on `x` of shape `[B, S, H, D]` (`D = 256`).
- `_metrics(ref: torch.Tensor, cand: torch.Tensor) -> dict[str, float]`
- `class ArmCReader` (read_raw_payload, read_fp32)
- `_load_vendor_bf16_slice(st_path: Path, key: str) -> tuple[torch.Tensor, torch.Tensor]` — Read a single tensor from a vendor `.safetensors` file in read-only mode without
- `_encode_w4_with_frozen_codebook(w_f32: np.ndarray, orig_w4_buf: bytes, shape: tuple[int, int]) -> np.ndarray` — Re-quantize `w_f32` onto Arm C's frozen 256x4 VQ codebook and block-128 E8M0 scale law
- `_permute_w4_blocks_128_lossless(orig_w4_buf: bytes, shape: tuple[int, int], blk_perm: np.ndarray, axis: int) -> bytes` — Losslessly permute 128-element blocks of a W4 payload without touching float values!
- `main() -> None`

### scripts/study_rational_krylov_and_shared_resolvents.py
Phase E Priority 2 (`§7 RATIONAL-KRYLOV-0`): Evaluates rational operator-generated representations `q(A)^{-1} K_m(A, b)` against polynomial Krylov (`Lanczos`), 3-term `Chebyshev`, `Conjugate Gradient`, lifted scalar Padé, and fast structured direct solvers (`O(n)` Thomas tridiagonal, `O(n)` banded `LDL^T`, `O(n log n)` 2D-DST spectral) across:   - `3` matrix-function families: `exp(-t A) b`, `(A + mu I)^{-1} b`, `A^{-1/2} b`,   - `6` operator fixtures (`n = 256`): ill-conditioned diagonal (`kappa = 10^4`),     clustered-outlier diagonal, 1D discrete Laplacian, `16 x 16` 2D Laplacian,     pentadiagonal banded SPD, and nonnormal convection-diffusion `L_1D + Pe * D_1`,   - `6` pole-selection strategies (uniform, log-geometric spectral, repeated single-shift,     adaptive residual-guided greedy RKFIT-lite, perturbed misplaced negative control,     and diagnostic oracle poles) + `32`-bit vs `16`-bit pole quantization sensitivity,   - Shared-resolvent multi-query experiment `u(t_q) ≈ sum_j omega_j(t_q) (A + mu_j I)^{-1} b`     across `Q in {1, 2, 4, 8, 16, 32, 64, 128}` diffusion times, pricing cached basis     vectors vs on-demand `WRKR` regeneration vs per-query solve vs direct dense output     storage (pinning exact crossover `Q*` and `Omega(n)` materialization lower bound),   - Exact `Fraction` small-SPD resolvent verification + Prony trajectory pole recovery     vs internal `O(n)` operator similarity non-identifiability.

- `_git_sha() -> str`
- `_exact_reference_eval(op: StructuredOperatorFixture, b: np.ndarray, func_kind: str, param: float) -> np.ndarray`
- `run_subspace_and_pole_frontier() -> dict[str, Any]`
- `run_shared_resolvent_amortization_experiment() -> dict[str, Any]` — Evaluate `u(t_q) = exp(-t_q * A) b` across `Q in {1, 2, 4, 8, 16, 32, 64, 128}`
- `main() -> None`

### scripts/study_rational_krylov_shared1_hankel_and_memory.py
Phase F Priority 1, Priority 2, & Priority 4: - `§5 RATIONAL-KRYLOV-SHARED-1` (matched 8-arm shared-polynomial `WMQK` vs shared-rational   `WMRK` multi-query benchmark across diffusion, resolvents, fractional powers, block multi-RHS,   and multi-observable readouts, with fresh cold-subprocess deserialization & 4-source error split), - `§6 RATIONAL-KRYLOV-BLIND-OP-1` & `HANKEL-REALIZATION-0` (exact `Fraction` `H = O @ K`   theorems + Prony / Recurrence / Matrix-Pencil / Ho-Kalman SVD / Balanced Truncation across   6 observation interfaces, dark modes, and active vs passive input design), - `§9 PROJECTION-MEMORY-RESOLVENT-0` (exact Foundation E Mori-Zwanzig block-linear elimination   across fast bath, slow resonant bath, 6-mode multiscale bath, sufficient zero-memory control,   and unidentifiable hidden-`z0` transient control).

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_cold_subprocess_decode_multiquery(blob: bytes) -> dict[str, Any]` — Decode and execute `WMQK` or `WMRK` inside a brand-new Python subprocess receiving
- `_spectral_exact_multiquery(op: StructuredOperatorFixture, b_vec: np.ndarray, func_kind: str, q_params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]`
- `_chebyshev_operator_approx(op: StructuredOperatorFixture, b_vec: np.ndarray, deg: int, func_kind: str, param: float) -> np.ndarray` — Classical Chebyshev spectral-interval scalar polynomial expansion `p_deg(A) b`.
- `run_rational_krylov_shared_1() -> dict[str, Any]`
- `_transfer_func_grid_err(a1: np.ndarray, b1: np.ndarray, c1: np.ndarray, a2: np.ndarray, b2: np.ndarray, c2: np.ndarray) -> float` — Gauge-invariant `H_infty`-like transfer-function discrepancy on unit-circle grid
- `run_hankel_realization_and_blind_op() -> dict[str, Any]`
- `run_projection_memory_resolvent_0() -> dict[str, Any]`
- `main() -> None`

### scripts/study_reduction_fingerprints_sharing_and_rd.py
STRUCTURAL-REDUCTION-FINGERPRINT-RD-0: - Part 1 (§3): Exact mathematical network reduction (`reduce_tanh_mlp_exact`,   `reduce_rational_linear_mlp`, polynomial cancellation, DAG CSE) certified by   `axiom_sym` + `mpmath.iv` + Lean 4 (`v4.33.0-rc2`, `0` `sorry`) + near-collinear   negative controls. - Part 2 (§4): 6 functional distance lenses across 6 controlled pair classes   (including adversarial origin-jet and degree-4 Nyquist collisions) + two-stage   fingerprint -> formal verification escalation. - Part 3 (§5): Combining small mathematical networks strictly separated across   Objective A (dual-output `(f, g)` exact shared trunk), Objective B (`f + g` exact   combination), and Objective C (approximate single-capacity Git Re-Basin vs naive   average vs L2 distillation). - Part 4 (§6): Complete self-decoding `WCRD` rate-distortion accounting L(R) vs   (D_{L^2}, D_{L^infty}, D_{H^1}) across smooth, oscillatory, nonsmooth kinked, and   narrow-spike networks + MARC v2 / MARB v2.4. - Part 5 (§7): Qualification of `axiom` PR #9 (`integrate_rational_complete`   Lazard-Rioboo-Trager `RootSum` + fork-isolated SymPy verification, and `MARB v2.4`   `--dict-mode auto` across the frozen 8-corpus panel).

- `_spearman_midrank(x: np.ndarray, y: np.ndarray) -> float`
- `_find_lake() -> str`
- `_verify_lean4_source(lean_src: str) -> dict`
- `_fork_sympy_verify_rootsum(integrand_s: str, axiom_sstr: str, timeout_s: float=15.0) -> tuple[bool, str]` — Process-isolated SymPy verification (fork+exec subprocess + SIGKILL deadline,
- `run_part1_exact_network_reduction() -> dict`
- `_fit_single_mlp_16(target_fn, seed: int, steps: int=600) -> list[torch.Tensor]`
- `_flat_w(ws: list[torch.Tensor]) -> torch.Tensor`
- `run_part2_functional_fingerprints_and_collisions() -> dict`
- `run_part3_combining_small_networks() -> dict`
- `run_part4_self_contained_rate_distortion() -> dict`
- `run_part5_axiom_rootsum_and_marb_v24() -> dict`
- `main() -> None`

### scripts/study_shared_invariant2_and_dynamics2_slt.py
Phase C Study 2: `SHARED-INVARIANT-2`, `LEARNING-DYNAMICS-2`, & `SINGULAR-LEARNING-GEOMETRY-0` (§2E, §2F, §2G, §5, §6, §7, §11).

- `_spearman_abs(a: np.ndarray, b: np.ndarray) -> float`
- `_so2_rotational_variation(trunk_fn, radii: tuple[float, ...]=(0.5, 1.0, 1.4), n_angles: int=64) -> float` — Direct rotational non-invariance ratio:
- `_eval_4task_targets(suite: str, x: np.ndarray) -> np.ndarray`
- `class SharedBottleneck4Task` (latent, forward)
- `class Independent4Task` (forward)
- `class OracleR2Heads` (forward)
- `run_shared_invariant2() -> dict[str, Any]` — §2F & §5: 5-seed, 5-split replication with depth/param-matched controls & negative controls.
- `_exact_full_hessian_eigh(loss_scalar: torch.Tensor, params: list[torch.Tensor]) -> tuple[float, float, float]` — Compute exact full symmetric Hessian `H` via autograd and `torch.linalg.eigh`
- `_power_iter_abs_top(loss_scalar: torch.Tensor, params: list[torch.Tensor], n_iter: int=25) -> float`
- `run_learning_dynamics2() -> dict[str, Any]` — §2E, §2G, §6, & §11: Full Hessian eigh EoS, multi-task/ladder divergence, & 19M audit.
- `run_singular_learning_geometry0() -> dict[str, Any]` — §7 `SINGULAR-LEARNING-GEOMETRY-0`: Watanabe RLCT (`lambda`) vs `d / 2`, algebraic
- `main() -> None`

### scripts/study_shared_spectral_complex_time_and_gradflow.py
Phase I `§§9, 10, 11, 12 SHARED-SPECTRAL-0-COMPLEX-TIME-0-IMAGINARY-PROJ-0-AND-GRADFLOW-0`: Driver script executing:   1. `COMPLEX-TIME-OPERATOR-0` & `COMPLEX-TIME-SINGULARITY-0` (§9)   2. `SHARED-SPECTRAL-CALCULUS-0` (§10)   3. `IMAGINARY-TIME-PROJECTION-0` (§11)   4. `GRADIENT-FLOW-SPECTRAL-0` (§12)

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `main() -> None`

### scripts/study_sparse_kron_amortization_and_streamed_mod5_census.py
Phase P Suite 6 Driver — Passive Resistor Sparse-vs-Kron Observable Amortization Benchmark and Multi-Chunk Compiled C++23 Streamed Mod-5 `G_400` Stage-1/2/3 Survivor Census (`§§22, 24`).

- `main() -> None`

### scripts/study_structural_grokking_and_mechanisms.py
Phase E Priority 3 (`§5 STRUCTURAL-GROKKING-0`): Measures mathematical relationship emergence before, during, and after behavioral generalization, distinguishing:   - `t_memorize`: training-data fit (`train_acc >= 0.99` or `train_rmse <= 0.02`),   - `t_structure(R, eps)`: first checkpoint where compact representation `R` extracted     from model outputs meets frozen accuracy & post-discovery stability,   - `t_mechanism`: first checkpoint where internal causal restricted-Fourier sufficiency     exceeds `0.70` (with matched irrelevant-frequency ablation intact),   - `t_generalize`: held-out threshold crossing (`unseen_acc >= 0.85` or `test_rmse <= 0.03`),   - `t_certify`: independent `289/289` exact modular or `axiom_sym` symbolic equivalence.

- `_git_sha() -> str`
- `roundtrip_arith_encode_categorical_probs(probs_n_by_k: np.ndarray, targets_n: np.ndarray, total_quant: int=4096) -> dict[str, Any]` — Encode `targets_n` (`int` in `0..K-1`) under predictive distributions `probs_n_by_k`
- `class ModSymmetricMLP` (forward_from_emb_matrix, forward)
- `_real_dft_basis_p(p_mod: int) -> tuple[np.ndarray, list[list[int]]]` — Orthonormal real DFT basis `Q in R^{p x p}` grouping DC `0` and `k=1..(p-1)//2`
- `_evaluate_modular_causal_fourier_controls(model: ModSymmetricMLP, a_te: torch.Tensor, b_te: torch.Tensor, y_te: torch.Tensor, a_all: torch.Tensor, b_all: torch.Tensor, q_dft: np.ndarray, freq_groups: list[list[int]], rng: np.random.Generator) -> dict[str, Any]` — Run all 4 causal mechanism controls on `model` at current checkpoint:
- `_modular_portfolio_census(pred_grid_17x17: np.ndarray, true_grid_17x17: np.ndarray) -> dict[str, Any]`
- `run_modular_grokking_and_causal_suite() -> dict[str, Any]`
- `_continuous_1d_portfolio_complexity_probe(x_1d: np.ndarray, y_pred_1d: np.ndarray) -> dict[str, Any]` — Measure polynomial degree (`<= 12`), Fourier K_95 modes, Padé [3/3] RMSE, and spline knots (`<= 17`)
- `run_continuous_and_retained_crystal_census() -> dict[str, Any]`
- `main() -> None`

### scripts/study_structural_grokking_predict_and_dynamical_atlas.py
Phase F Priority 5 & Priority 9b: - `§3.3 & §10 STRUCTURAL-GROKKING-PREDICT-1`:     * Preserves Phase E's registered 80% negative (`0/3`) and exploratory 85% positive (`3/3`) arms.     * Fixes every §3.3 probe/intervention confound: strictly orbit-disjoint Fourier probe splits,       seeded random orthogonal `128 -> 16` hidden projections + `L2` ridge (`alpha=1.0`),       explicitly defined group-shift observable Hankel matrix `[H_mod]_{a,b}` on `Z_17 x Z_17`,       BOTH dimension-matched AND L2-energy-matched causal Fourier ablations + random `O(17)`       subspace controls, and a step-0 direct `F_17` bivariate-polynomial data-discovery baseline.     * Prospective grokking onset prediction: freezes a 2-feature early indicator (`step = 250`,       while `heldout_acc < 0.20`) on a 6-run calibration cohort and evaluates untouched on 15       held-out runs (`3` fresh seeds x `{50%, 75%, 80%, 85%, 90%}` orbits, accounting for       right-censored trajectories) against `train_loss` and `weight_norm` baselines. - `§11 DYNAMICAL-REPRESENTATION-ATLAS-0`:     * Separates 4 evolution axes (training regime, matrix-free JVP depth-wise residual Jacobians,       teacher-forced vs finite-context autoregressive rollouts, and source-system dynamics) across       all 5 retained `530k`-param `L=8, d=64` `MicroLM` crystals in `checkpoints/confirmed/`       plus untrained `W_0` across 6 mathematical/chaotic/ambiguous prompt classes.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `class SymmetricModMLP` (forward_with_hidden)
- `_build_real_dft_basis(p_mod: int=17) -> tuple[np.ndarray, list[tuple[str, int]]]` — Orthonormal `p x p` real DFT basis `[DC, cos(k=1), sin(k=1), ..., cos(k=8), sin(k=8)]`.
- `_make_orbit_split(p_mod: int, train_orbit_frac: float, seed: int, randomize_labels: bool=False) -> dict[str, Any]` — Zero-mirror unordered orbit split of `Z_p^2 / S_2` (`153` orbits for `p = 17`).
- `_direct_f17_bivariate_poly_discovery_from_train_data(train_pairs: np.ndarray, train_labels: np.ndarray, test_pairs: np.ndarray, test_labels: np.ndarray, p_mod: int=17) -> dict[str, Any]` — Step-0 Direct Algebraic Discovery Baseline (§3.3 & §10):
- `_evaluate_checkpoint_diagnostics(model: SymmetricModMLP, split: dict[str, Any], q_rand_proj: np.ndarray, q_rand_o17: np.ndarray, b_dft: np.ndarray, ridge_alpha: float=1.0) -> dict[str, Any]` — Compute orbit-disjoint ridge Fourier R^2, explicit group-shift Hankel spectrum,
- `_train_mod17_trajectory(orbit_frac: float, seed: int, checkpoints: tuple[int, ...], q_rand_proj: np.ndarray, q_rand_o17: np.ndarray, b_dft: np.ndarray, randomize_labels: bool=False) -> dict[str, Any]`
- `run_structural_grokking_predict_1() -> dict[str, Any]`
- `_load_retained_microlm_crystals() -> dict[str, nn.Module]`
- `_build_6_task_token_sequences() -> dict[str, np.ndarray]` — 6 controlled length-24 token prompts in vocab `0..39` representing distinct source structures.
- `_matrix_free_depth_jacobian_diagnostics(model: nn.Module, seq_np: np.ndarray, n_probes: int=8) -> dict[str, Any]` — Matrix-free directional perturbation propagation `delta h_{l+1} ≈ J_l delta h_l`
- `run_dynamical_representation_atlas_0() -> dict[str, Any]`
- `main() -> None`

### scripts/study_structural_maturity_and_qwen38_jacobian_probe.py
Phase G Priority 6 & Priority 7a (`§15 STRUCTURAL-MATURITY-0` & `§16 QWEN38-JACOBIAN-PROBE-0`, `100%` `scipy`-free):

- `_file_sha256(path: Path) -> str`
- `_sha256_bytes(b: bytes) -> str`
- `_git_head() -> str`
- `_spearman_rho_np(x: np.ndarray, y: np.ndarray) -> float` — Pure-NumPy Spearman rank correlation (`scipy`-free, average-rank tie handling).
- `_harrell_concordance_index(event_times: np.ndarray, event_observed: np.ndarray, fast_maturity_scores: np.ndarray) -> float` — Right-censored Harrell C-index (`100%` `scipy`-free):
- `class BilinearModularNet` (hidden, forward)
- `_direct_f17_bivariate_deg2_solve(train_pairs: np.ndarray, train_y: np.ndarray, p_mod: int=17) -> np.ndarray` — Exact step-0 finite-field `GF(17)` interpolation of `c0 + c1 a + c2 b + c3 a^2 + c4 ab + c5 b^2 (mod 17)`
- `_build_orbit_disjoint_split(p_mod: int, family: str, orbit_frac: float, seed: int) -> dict[str, Any]` — Partition the `153` unordered `{a, b}` symmetry orbits of `Z_17 x Z_17` cleanly into
- `_extract_8_continuous_maturity_features(model: BilinearModularNet, split: dict[str, Any], family: str, p_mod: int=17) -> dict[str, float]` — Compute all 8 pre-registered continuous structural maturity observables at probe checkpoint.
- `_run_single_modular_trajectory(family: str, orbit_frac: float, seed: int, probe_step: int=180, max_steps: int=2400, grok_acc_bar: float=0.85) -> dict[str, Any]`
- `run_structural_maturity_suite() -> dict[str, Any]`
- `_rms_norm(x: torch.Tensor, g: torch.Tensor, eps: float=1e-06) -> torch.Tensor`
- `_l2_norm(x: torch.Tensor, eps: float=1e-06) -> torch.Tensor`
- `_apply_partial_rope(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int=64, theta: float=10000000.0) -> torch.Tensor`
- `class ReadOnlyArmCReader` (read_fp32)
- `_load_vendor_slice(st_path: Path, key: str) -> tuple[torch.Tensor, torch.Tensor]`
- `run_qwen38_jacobian_probe_suite() -> dict[str, Any]`
- `main() -> None`

### scripts/study_structural_recovery_task_repair_symmetry_and_portfolio.py
Phase L `PRE-REG STRUCTURAL-RECOVERY-0-TASK-REPAIR-0-SYMMETRY-RESIDUAL-0-AND-PORTFOLIO-0`: Executes:   1. `STRUCTURAL-INFORMATION-RECOVERY-0` (`§3`): cold CRC32-checked binary container `WRPR\x01`,      separating Contract A (`||E - E_hat||_F`) vs Contract B (`sqrt(E_x[||J (E - E_hat) x||_2^2])`)      and separating Arm 1 (`Blind_From_Quantized_Only`: Voronoi-cell twin non-identifiability,      i.i.d. uniform/Gaussian null, misleading-prior degradation, POCS manifold recovery),      Arm 2 (`Decoder_Side_Info_Conditional_Expectation`: `E[E | Z]` conditional-variance floor),      and Arm 3 (`Encoder_Assisted_Cold_WRPR` vs matched-byte 5-bit uniform quantization).   2. `TASK-WEIGHTED-RESIDUAL-REPAIR-0` (`§4`): singular-metric Moore-Penrose Weighted      Eckart-Young-Mirsky (`||G^{1/2}(E - E_hat)C_x^{1/2}||_F^2`) across 8 matched-byte arms      + nonlinear `tanh` OOD covariance-shift Tikhonov damping control.   3. `SYMMETRY-RESIDUAL-OPERATOR-DECOMPOSITION-0` (`§13`) &      `ADAPTIVE-REPRESENTATION-ERROR-PORTFOLIO-0` (`§5`): Frobenius-orthogonal `D_4` Reynolds      commutant decomposition `A = A_sym + E_break` and 4-stage progressive error portfolio.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_trainability_boundary_zoom_and_precision.py
Phase S Suite 3 Driver: TRAINABILITY-BOUNDARY-ZOOM-0 & Misiurewicz Tip Precision Control.

- `main() -> int`

### scripts/study_transformer_emergence_lab_optimizer_mobius_and_interactions.py
Phase O — Suite 5 Driver: `PRE-REG PHASE-O-SUITE-5-TRANSFORMER-EMERGENCE-LAB-OPT-MOBIUS-AND-INTERACTION-ATLAS`

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/study_wc4_qualification_generalization_2d.py
WEIGHT-CIRCUIT-4: Mathematical qualification of Wiener-Hermite Legendre contractions, 8-family generalization, double negative controls, 2D zero-grid circuits, and functional representation rate-distortion (`PRE-REG WEIGHT-CIRCUIT-4-QUALIFICATION-AND-2D`).

- `_gl_quadrature_1d(n_pts: int=256, max_deg: int=12)` — External ground-truth Gauss-Legendre nodes/weights and orthonormal P_tilde_0..max_deg on [-1, 1].
- `_eval_mlp_1d_f64(weights: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor`
- `run_section1_qualification() -> dict`
- `eval_target_8_unseen(family: str, coeffs: tuple[float, float, float], x: torch.Tensor, half_width: float=2.0) -> torch.Tensor`
- `_fit_custom_1d_batch(specs: list[tuple[str, int, tuple[float, float, float], int]], eval_fn, half_width: float=2.0, steps: int=600) -> tuple[list[list[torch.Tensor]], list[float]]`
- `_build_custom_1d_split(families: tuple[str, ...], eval_fn, n_per_fam: int, seed: int, tag: str, exclude: set, half_width: float=2.0, wider_params: bool=False) -> list[wc1.CircSubject]`
- `run_section2_generalization_and_2d() -> dict`
- `run_section3_functional_representations() -> dict`
- `main() -> int`

### scripts/study_wc5_prospective_and_budget.py
WEIGHT-CIRCUIT-5: Prospective 5-seed (`3,000`-subject) spectral qualification, failed-fit resampling audit, parameter-range OOD test, direct zero-classifier functional reconstruction across domains L in {1, 2, 3}, corrected x^5 Legendre identity check, and wall-clock computational budget comparison (`PRE-REG WEIGHT-CIRCUIT-5-PROSPECTIVE`).

- `_gl_quadrature_1d(n_pts: int, max_deg: int)`
- `_eval_mlp_1d_f64(weights: list[torch.Tensor], x: torch.Tensor) -> torch.Tensor`
- `_extract_direct_spatial_grid(weights: list[torch.Tensor], k_pts: int, L: float=2.0) -> torch.Tensor`
- `train_frozen_wc5_classifier(x_tr: torch.Tensor, y_tr: torch.Tensor, eval_sets: dict[str, torch.Tensor], y_te: torch.Tensor, seed: int, n_classes: int=4, *, epochs: int=350, lr: float=0.004, wd: float=0.001, seed_offset: int=500) -> tuple[dict[str, float], dict[str, torch.Tensor]]` — Frozen prospective classifier specified in PRE-REG WEIGHT-CIRCUIT-5-PROSPECTIVE.
- `build_norm_matched_split_with_audit(n_subjects: int, seed: int, split_tag: str, exclude: set[tuple[str, tuple[float, float, float]]], *, mse_threshold: float | None=0.008, coeff_drawer=None) -> tuple[list[wc1.CircSubject], dict]` — Build sphere-projected Regime N subjects while recording exact candidate/rejection counts.
- `_paired_ci_stats(arm_preds_concat: torch.Tensor, ref_preds_concat: torch.Tensor, y_concat: torch.Tensor, arm_seed_accs: list[float], ref_seed_accs: list[float], rng_seed: int=20261205) -> dict` — Exact paired per-subject McNemar/bootstrap 95% CI (N = 1,000 test subjects) + 5-seed paired t-interval.
- `_make_gauge_and_broken_twins(subs: list[wc1.CircSubject], seed_tag: int)`
- `_extract_all_frozen_arms(weights_list: list[list[torch.Tensor]]) -> dict[str, torch.Tensor]`
- `run_part1_prospective_cohort_a() -> dict` — 5 fresh seeds (101..105), 600 subjects/seed = 3,000 subjects (400 train / 200 test per seed).
- `run_part2_parameter_ood_and_reconstruction() -> dict` — True parameter-subinterval OOD + direct zero-classifier functional reconstruction across domains L in {1, 2, 3}.
- `run_part3_wallclock_budget() -> dict` — Measure exact extraction + reconstruction wall-clock cost (us/network) vs direct K-point spatial evaluation.
- `main() -> None`

### scripts/study_wc6_rep_vs_extraction_and_adaptive_rd.py
Study B (2026-12-06): `WEIGHT-CIRCUIT-6` Representation vs Extraction Factorial (§3), Adaptive Mathematical Representations (§4), Infinite-Dimensional Hilbert Decay & Distinct Dimension Concepts (§6), and Unified Information-Geometry Accounting (§8).

- `_fit_multinomial_logreg_exact(x_tr: np.ndarray, y_tr: np.ndarray, n_classes: int=4, C: float=1.0, max_iter: int=250) -> tuple[np.ndarray, np.ndarray, np.ndarray]` — Exact convex L2-regularized multinomial logistic regression via standardized features
- `_predict_logreg(x: np.ndarray, model: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray`
- `_fit_ridge_classifier(x_tr: np.ndarray, y_tr: np.ndarray, n_classes: int=4, alpha: float=1.0)`
- `_predict_ridge(x: np.ndarray, model) -> np.ndarray`
- `_eval_4fam_targets(fam: np.ndarray, amp: np.ndarray, freq: np.ndarray, phase: np.ndarray, x_grid: np.ndarray) -> np.ndarray` — Evaluate 4 genuinely `(amp, freq, phase)`-sensitive mathematical families on `x_grid` (`[G]`):
- `_fit_batched_mlps_norm_matched(y_targets: np.ndarray, x_grid: np.ndarray, seed: int, hidden: int=16, steps: int=550, mse_cap: float=0.015) -> tuple[list[list[torch.Tensor]], np.ndarray]` — Vectorized training of `N` independent `1 -> 16 -> 16 -> 1` tanh MLPs in parallel on `x_grid`,
- `_eval_mlp_grid_f64(ws: list[torch.Tensor], x_grid: np.ndarray) -> np.ndarray`
- `_extract_wc6_factorial_features(ws_list: list[list[torch.Tensor]], domain_L: float=2.0) -> dict[str, np.ndarray]` — Extract matched 7D & 16D factorial feature matrices isolating:
- `run_part1_wc6_factorial() -> dict[str, Any]`
- `run_part2_adaptive_bases_and_hilbert_geometry() -> dict[str, Any]`
- `main() -> None`

### scripts/study_weight_circuit_v3_spectral.py
Weight-circuit derivative cliff & global spectral invariants (`WEIGHT-CIRCUIT-3`).

- `_extract_function_ceiling_32pt(weights: list[torch.Tensor]) -> torch.Tensor` — Explicit Function-Space Ceiling ONLY (evaluates MLP at 32 grid points on [-2, 2];
- `run_analytical_sobolev_cliff_diagnostics() -> dict` — Quantify why L^2([-2, 2]) training leaves high-order pointwise derivatives at x=0
- `main() -> int`

### scripts/study_weight_space_circuits.py
WEIGHT-CIRCUIT-1 & EXACT-OPT-HILBERT-0 constructive mathematical studies.

- `class CircSubject`
- `eval_target_4(family: str, coeffs: tuple[float, float, float], x: torch.Tensor) -> torch.Tensor`
- `draw_coeffs_4(rng: random.Random) -> tuple[float, float, float]`
- `project_batch_norms_inplace(bw: list[torch.Tensor]) -> None`
- `fit_batch_mlps(specs: list[tuple[str, int, tuple[float, float, float], int]], norm_matched: bool, steps: int=500) -> tuple[list[list[torch.Tensor]], list[float]]`
- `build_paired_split(n_subjects: int, seed: int, split_tag: str, exclude: set[tuple[str, tuple[float, float, float]]]) -> tuple[list[CircSubject], list[CircSubject]]`
- `extract_norms6(weights: list[torch.Tensor]) -> torch.Tensor`
- `extract_norm_spec14(weights: list[torch.Tensor]) -> torch.Tensor`
- `train_and_eval_feature_mlp(x_tr: torch.Tensor, y_tr: torch.Tensor, eval_sets: dict[str, torch.Tensor], y_te: torch.Tensor, seed: int, n_classes: int=4) -> tuple[dict[str, float], dict[str, torch.Tensor]]`
- `train_and_eval_weight_reader(train_subs: list[CircSubject], eval_weight_lists: dict[str, list[list[torch.Tensor]]], y_te: torch.Tensor, *, canonical: bool, augment: bool, seed: int) -> tuple[dict[str, float], dict[str, torch.Tensor]]`
- `run_weight_circuit_study() -> dict`
- `exact_rational_gaussian_elim(a_in: list[list[fractions.Fraction]], b_in: list[fractions.Fraction]) -> tuple[list[fractions.Fraction], int]`
- `run_exact_opt_hilbert_study() -> dict`
- `main() -> None`

### scripts/study_wpol_v2_learned_search_kl_uncertainty_and_live_meta.py
Phase N `PRE-REG WPOL-COLD-PARITY-1-LEARNED-SEARCH-0-KL-UNCERT-1-AND-LIVE-META-1`: Executes:   1. `WPOL-FINAL-ALLOCATION-COLD-PARITY-1` (`§3.2`) & `WRPR` Screening Soundness Audit (`§3.5`):      cold-subprocess elementwise verification (`0` `s2`, `0` post-decode edits) of all 30 (`3 x 10`)      `WPOL` policy containers (`120,960` individual group assignments across `Qwen3.8-27B` and      `4,096`-block 2D `D_4`/spiky operators) + `100%` unscreened brute-force verification of      Eckart–Young–Mirsky lower-bound pruning in `WRPR`.   2. `LEARNED-MATHEMATICAL-SEARCH-EVALUATOR-0` (`§7`) & `EXHAUSTIVE-COVERAGE-VS-ENUMERATION-0` (`§8`):      AlphaZero-style 2-layer policy + value evaluator trained on disjoint univariate Family A (`0`      fixture IDs, `100%` of training + inference wall time charged), benchmarked across 10 search      arms (`BFS`, `Exhaustive`, `Dijkstra`, `Best-First`, `A*`, `Beam-8`, `PUCT/MCTS`, `Shared-DAG`,      `Learned Policy+Value`, `Learned + Certified B&B` with anytime `[L, U]` gaps) on 12 held-out      bivariate, rational, and deceptive local-simplification trap tasks, plus exact generating-function      AST counts up to `cost <= 18` and exact bottom-up Tree-DP coverage of `210,066,388,901` trees.   3. `UNCERTAINTY-AWARE-KL-TREE-SEARCH-1` (`§9`) & `LIVE-CHARGED-META-SELECTION-1` (`§26 & §3.5`):      `[LCB, UCB]` confidence-interval dyadic KL tree discovery across `N_cal in {2..64}` with      concealed bimodal parents, adaptive variance-weighted calibration allocation, and 3-way epistemic      classification, plus `100%` live-timed (`perf_counter`) and cold-byte-charged meta-selection      across 6 selectors and 6 representation families on frozen ID + shifted OOD worlds.

- `_file_sha256(path: Path) -> str`
- `_git_head() -> str`
- `_git_branch() -> str`
- `main() -> None`

### scripts/sweep_lookup.py
Sweep prompt-lookup hyperparams (max_ngram x num_draft) on the StaticCache + CUDA graphs path.

- `main() -> None`

### scripts/sweep_lookup_mlx.py
Sweep prompt-lookup hyperparams (max_ngram x num_draft) on MLX.

- `greedy_reference(model, ids: list[int], n: int) -> list[int]`
- `main() -> None`

### scripts/tabula_rasa_r0.py
Tabula rasa round 0 (spec: 2026-07-07-tabula-rasa-design.md): the AlphaZero-way lineage's first harvest. NO hand-crafted knowledge: random k=1 dives with restarts, eval = count_ops ONLY (no unsolved- weighting — that's HCE knowledge), no proposer, no NNUE. Only the verifier survives (the game rules). Winning paths from whatever random search solves become the from-scratch lineage's first training data.

- `class _Timeout`
- `count_ops_eval(state: State) -> float`
- `random_proposer(seed: str)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `solve_r0(root, seed)`
- `path_rows(root, history)`
- `main(per_cell: int) -> None`

### scripts/tabula_rasa_r1.py
Tabula rasa round 1 (spec: 2026-07-07-tabula-rasa-design.md): the from-scratch lineage's first expert-iteration step. The proposer trained ONLY on round-0 random-search wins (proposer_tr_r1.pt) drives the search; eval stays count_ops (no HCE/NNUE — knowledge must come from the lineage's own data, only the verifier is given). Race vs the round-0 random engine on FRESH problems (r0 roots excluded by srepr), harvest r1 wins for the next round's curriculum.

- `class _Timeout`
- `count_ops_eval(state: State) -> float`
- `load_tr_proposer()`
- `random_proposer(seed: str)`
- `solve_r0(root, seed)`
- `solve_r1(root, prop)`
- `path_rows(root, history)`
- `main(per_cell: int) -> None`

### scripts/tabula_rasa_r2.py
Tabula rasa round 2: r2 proposer (trained on rounds 0+1) vs r1 proposer, head-to-head on FRESH problems (roots from both prior rounds excluded). The from-scratch lineage's curve: r0 random 112 -> r1 138 (+26). Does round 2 keep climbing, or plateau early like the mature lineage's 40v40? Eval stays count_ops (lineage purity); winners harvested for a possible round 3.

- `class _Timeout`
- `count_ops_eval(state: State) -> float`
- `load_proposer(ckpt: str)`
- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `solve_with(root, prop)`
- `path_rows(root, history)`
- `main(per_cell: int) -> None`

### scripts/task_arithmetic.py
Task-arithmetic experiments 1-3 (see the 2026-07-06 spec).

- `perplexity(model, tok) -> float`
- `run(model, tok, problems, adapter, scale, label)`
- `main() -> None`

### scripts/task_composition.py
Task-arithmetic experiment 4: composition (see 2026-07-06 spec).

- `skill_acc(model, tok, problems) -> float`
- `main() -> None`

### scripts/tournament_birth.py
Alphabet tournament: parameterized discrete-weight birth. Contestants (real-valued bracket): B {+-1}, T {0,+-1}, M4 {-1,0,1,2}, M5 {0,+-1,+-2}, P2 {0,+-.5,+-1,+-2,+-4}. STE + fp32 latents (the proven recipe); absmean-family scaling.

- `quantize(w: torch.Tensor) -> torch.Tensor`
- `class AlphaLinear` (forward)
- `main() -> None`

### scripts/train_calculus.py
LoRA fine-tune Qwen2.5-0.5B-Instruct on generated, sympy-verified calculus.

- `encode(tok, problem)` — input_ids + labels (-100 on everything but the answer tokens).
- `cut_batches(examples, batch_size, token_budget)` — Batch boundaries over length-sorted examples, cut by token budget
- `batches(examples, pad_id, batch_size, device, epoch=0, token_budget=TOKEN_BUDGET)` — Length-bucketed (little padding) but order-shuffled (decorrelated):
- `main() -> None`

### scripts/train_dispatcher.py
Dispatcher net: root features + rule-fire syndromes -> which brain (policy vs markov), trained on dual-arm dominance labels (gen_dispatch_labels.py — winner by (solved, wall), the FA Law).

- `main(labels: list[Path], epochs: int, out: Path) -> None`

### scripts/train_magic_estimator.py
Train the magic estimator: 20 structural features -> hardness.

- `spearman(a: list[float], b: list[float]) -> float`
- `class Estimator` (forward)
- `main(labels: Path, epochs: int, out: Path) -> None`

### scripts/train_magic_llm.py
(d) LLM-trunk magic estimator: the 0.5B proposer trunk replaces the 20 hand features. Same labels, same seed-parity split as the MLP (train_magic_estimator.py, rho 0.855 baseline), integrand string in, log2(1+nodes) + solved out. Frozen trunk by default (--unfreeze-lora for the joint version). Note the Bayes-floor finding: the 20 features already carry ~99% of explainable variance, so this tests whether a language trunk converts that variance to rank accuracy better than a 64x64 MLP — capacity, not representation.

- `spearman(a, b)`
- `main(labels: Path, epochs: int, batch: int, unfreeze: bool) -> None`

### scripts/train_mathnative.py
Phase 1: pretrain the math-native micro-model on the farmed diet.

- `load_rows(v2: bool=False, v21: bool=False, v22: bool=False, gen4: bool=False, l8: bool=False, gen7: bool=False, diet: str | None=None)`
- `main(v2: bool=False, d: int=384, layers: int=8, ffn: int=1536, out: str | None=None, heads: int=6, v21: bool=False, fast: bool=False, budget: int=24576, lr: float=LR, fp32: bool=False, nopack: bool=False, v22: bool=False, gen4: bool=False, epochs: int=3, l8: bool=False, gen7: bool=False, diet: str | None=None) -> None`

### scripts/train_nnue.py
NNUE-moment training: probe-labeled on-policy states -> tiny MLP. Spec: 2026-07-07-nnue-eval-design.md. Labels are log2(nodes-to-solve), probes capped (200 nodes / 60 s wall, BaseException alarm — the calibration guards). Loss is reported but the race (bench_nnue.py) is scored by running the eval inside the search.

- `class _Timeout`
- `_alarm(signum, frame)`
- `class NnueEval` (forward)
- `_root(rng: random.Random, level: int, kind: str) -> sp.Expr`
- `collect_states(split: str, per_cell: int, cap: int, exclude_roots: set[str] | None=None) -> tuple[list[State], set[str]]` — On-policy states from searches over problems seeded
- `label(state: State) -> float`
- `spearman(xs, ys)`
- `main(per_cell: int, train_cap: int, eval_cap: int) -> None`

### scripts/train_proposer.py
Proposer SFT: choose the winning move number given state + legal moves. Recipe verbatim from scripts/train_calculus.py (LoRA r=16 all proj linears, loss on answer tokens only, length-sorted token-budget batches, per-epoch cut shuffle, cosine schedule). Spec: 2026-07-07-move-proposer-design.md. Runs on CUDA (3080) or MPS.

- `encode(tok, row)`
- `cut_batches(examples, batch_size, token_budget)`
- `batches(examples, pad_id, device, epoch)`
- `move_accuracy(model, tok, rows, device, k=(1, 3))`
- `main(extra_data: list[str] | None=None, out_path: Path=OUT, base_data: str='data/proposer_train.jsonl', eval_data: str='data/proposer_eval.jsonl') -> None`

### scripts/train_syndrome_decoder.py
Syndrome decoder: (20 features + 14 rule-fire syndromes) -> opening rule of the winning derivation. The decoding half of the qLDPC analogy: syndromes localize the deviation; the decoder names the correction.

- `main(labels: Path, epochs: int) -> None`

### scripts/train_syndrome_policy.py
Per-state syndrome policy: (20 features + 14 syndromes + prev-rule one-hot) -> next rule. The policy-side NNUE-vs-LLM rematch.

- `main(labels: Path, epochs: int, no_synd: bool=False) -> None`

### scripts/train_ternary.py
Ternary-from-birth (BitNet-style QAT) — the wiring-thesis re-ask.

- `ternary(w: torch.Tensor) -> torch.Tensor`
- `class TernaryLinear` (forward)

### scripts/train_tf32x3.py
Error-compensated TF32 birth (Markidis 2018 / Ootomo-Yokota 2022 style): every Linear matmul runs as 3 TF32 tensor-core products (hi*hi + hi*lo + lo*hi) instead of 1 fp32 CUDA-core product — ~fp32 accuracy (CPU-verified: 1.15e-4 vs fp32's 1.01e-4 max err, raw TF32 7.8e-2) at tensor-core throughput. Both forward and backward compensated. Parity arm 4: gate + wall decide adoption; pre-registered honestly — 3 TF32 matmuls may net SLOWER than 1 fp32 on GA102, the arm measures it.

- `_split(x: torch.Tensor)`
- `_mm3(a, b)`
- `class _CompLinear` (forward, backward)
- `class TF32x3Linear` (forward)

### scripts/train_value_head.py
Fused value head (Artin's architecture, 2026-07-08): one trunk, two heads, one forward pass. The transformer body replaces NNUE's 20 hand-crafted features — the value head is a tiny MLP (d_model->64->1) on the last hidden state of the state string, trained on the same probe labels (log2 nodes-to-solve) the NNUE used. The LM head keeps ranking moves; value now comes ~free from the hidden state the ranker already computed. AlphaZero's policy+value fusion on a language trunk.

- `class _Timeout`
- `_alarm(signum, frame)`
- `gen_labels(per_cell: int, cap: int) -> None`
- `train_head(epochs: int, batch: int, unfreeze_lora: bool=False, layer: int=-1, split_seed: int=0) -> None`

### scripts/train_weight_reader.py
Three-arm weight-space reader experiment (see the 2026-07-06 spec).

- `_make(args)`
- `build(n, seed, exclude=frozenset())`
- `main() -> None`

### scripts/validity_autopsy.py
Validity autopsy: WHERE do the ~38% invalid steps go wrong?

- `classify(cand: str, cur: str, visited: set, valids: list, sp) -> str`
- `main(ckpt: str, d: int, layers: int, ffn: int, heads: int, n: int, out: str) -> None`

### scripts/verify_coverage_inventory.py
CI Verifier for `docs/phase_ad_coverage_inventory.json` (Phase AD9).

- `validate_coverage_inventory(payload: dict[str, Any], repo_root: Path=REPO_ROOT) -> list[str]`
- `main() -> int`

### scripts/verify_lean_typed_trig.py
Independent Lean 4 kernel qualification for opt-in typed Mathlib Real trig mode.

- `_find_lake() -> str`
- `_load_axiom_sym()`
- `_run_lean_source(lake_bin: str, content: str, timeout_s: float=120.0) -> tuple[bool, str]`
- `_verify_batch(lake_bin: str, batch: list[tuple[str, str]]) -> tuple[list[str], list[tuple[str, str, str]]]`
- `main() -> int`

### scripts/verify_width_claim_registry.py
Typed Claim Registry & Audit Verifier for Modular-Addition Minimum-Width Theorems (AC0 / P0 / P1).

- `validate_claim_entry(entry: dict[str, Any], known_lean_decls: set[str] | None=None) -> list[str]`
- `audit_draft_and_bridge_text(manuscript_text: str, bridge_text: str) -> list[str]` — Audit manuscript and bridge source text for the P0/P1 defects identified on ede73d58.
- `legacy_ede73d58_skip_claim_entry() -> dict[str, Any]` — The historical flawed ede73d58 skip-width claim row, preserved to verify AC0 rejects it.
- `main() -> int`

## scratch/

### scratch/absorb_1e5.py
Absorption decider: LR 1e-5 (the pilot's regime), 25-min STE burst on cuda, late layers, band 98M. Counts fp32 updates where w+delta == w (learning lost to rounding). Paired proxy pre/post.

- `class TLin` (forward)

### scratch/adjudicate_zx.py
Adjudicate axiom's ZX sample batch (relay 2026-07-26-0 protocol).

- `parse(s: str)` — -> (ins, outs, spiders {label: (color, phase8)}, edges
- `to_pyzx(ins, outs, spiders, edges)`
- `_sem_worker(cur, nxt, q)`
- `semantic(cur, nxt, wall=30)`
- `replay_fuse(ins, outs, spiders, edges, site)`
- `replay_id(ins, outs, spiders, edges, site)`
- `replay_color(ins, outs, spiders, edges, site)`
- `structural(row)`
- `main()`

### scratch/anatomy.py
Unified crystal anatomy (2026-07-29 spec: slack-restoration). One env-parameterized census: CELLS=heads,rank,snap on any MicroLM checkpoint. Frozen originals: head_census.py, rank_read.py, snap_alloc.py (07-29, d56).

- `gate(sd, label)`
- `snap(w, q_max)`
- `truncate(W, r)`

### scratch/answerform0_censor0.py
ANSWER-FORM-0 + CENSOR-0 — the two desk residues of the EMITTER-DIVERGES suspect list (RULE-ABLATE bank, RIFF-LEDGER L5281; ATOM-DOSE-LADDER-1 L29662).

- `_heur_slot(sp)` — The in-process sympy heurisch slot, verbatim from the frozen
- `_af_worker(cur, nxt_sympy, level, q)`
- `_c_worker(seed, q)`
- `rolling(jobs, worker, wall_s, out_path, tag)` — Spawn-per-job rolling pool; kill at wall; stream rows.
- `main()`

### scratch/arithcode_poc.py
Standalone deterministic integer arithmetic coding proof of concept.

- `class BitWriter` (write_bit, finish)
- `class BitReader` (read_bit)
- `class IntArithEncoder` (encode_symbol, finish)
- `class IntArithDecoder` (decode_symbol)
- `_cum_from_counts(counts: Sequence[int]) -> list[int]`
- `encode_static_o0(symbols: Sequence[int], vocab: int) -> tuple[bytes, dict]` — Static order-0 archive: magic(4B) + vocab(2B) + n(4B) + freqs(4B*V) + bits.
- `decode_static_o0(archive: bytes) -> list[int]`
- `_rescale_if_needed(counts: list[int], limit: int=1 << 20) -> None`
- `encode_prequential(symbols: Sequence[int], vocab: int, order: int=2) -> tuple[bytes, dict]` — Online/prequential integer order-k archive: zero model bytes transmitted.
- `decode_prequential(archive: bytes) -> list[int]`
- `build_math_fixture(n_problems: int=120, seed: int=2026) -> tuple[list[int], int]` — Deterministic mathematical token fixture using MathTokenizer (V=40).
- `main() -> None`

### scratch/assets_classify.py
Classify every docs/assets/*.png into the figure taxonomy.

- `classify(name: str) -> str`
- `main() -> None`

### scratch/atlas_precompute.py
Precompute for the expert-atlas animatic (storyboard 2026-08-13).

- `main() -> None`

### scratch/atomtraj_census.py
ATOM-DIET-TRAJECTORY-1 census (pre-reg RESULTS L66546, sealed by AMENDMENT -SEAL L66822). Loads every snapshot of every birth, computes the literal 59-key P8 / C8 / centroid law against the birth's own step_0, the paired treatment displacements T_s and the six within-arm displacements at every snapshot, the S1 / S1b / S2 / S3 bars at snapshot 15,420, F1 / F2 from the post-hoc gate rows, the descriptive lag tables (delta_h(t) = W[t+h] - W[t], lag_h(t) = cos(delta_h(t), delta_h(t+h)) on grid snapshots) and the per-tensor IPR / effective-rank tables. Writes logs/atomtraj1/census.json (bar inputs and per-snapshot tables) and logs/atomtraj1/census_tensors.json (per-tensor tables, sha256 recorded in census.json). Refuses to overwrite. Bars are evaluated exactly as written in the pre-reg; nothing here is adaptive.

- `l2(a, b)`
- `cos(a, b)`
- `objects(sd, sd0)` — P8, C8 (dict), centroid, per-tensor stats for the 40 block 2-D tensors.
- `flat2d(sd)`
- `separation(paired, within)`
- `main()`

### scratch/atomtraj_pins.py
ATOM-DIET-TRAJECTORY-1 pin derivation (pre-reg RESULTS 2026-09-07). Zero training. Reproduces every constant the pre-reg freezes from the frozen curric functions, the frozen shard, the pinned torch scheduler and two existing seed-3 stock checkpoints:

- `state_digest(sd)` — Canonical tensor digest: keys sorted, each tensor as float32
- `stream_digest(enc, stream)`
- `encode_flagged(rows, tok)`
- `p8_c8(sd, sd0)`
- `arm_order()`
- `main()`

### scratch/atomtraj_qual.py
ATOM-DIET-TRAJECTORY-1 qualification ladder (pre-reg RESULTS L66546, items 1 to 5), stock-only on the permanently excluded smoke seed 11. Runs, in order, and writes logs/atomtraj1/qual.json:   1. the source-invariant tests (pytest tests/test_atomtraj_source_invariant.py);   2. DRYRUN of both arms at a registered seed (stream digests, counts;      no output);   3. CPU deterministic emission-neutrality probe: SMOKE=1 DEVICE=cpu      SMOKE_STEPS=300, EMIT=1 v EMIT=0, seed 11: final state_digest,      optimizer-state digest and torch RNG digest must be identical;   4. path-isolated mps smoke: SMOKE=1 stock seed 11 capped at 1,100      steps (snapshots 0, 463, 1,028, 1,100), then the post-hoc gate      runner, census and verifier in SMOKE mode;   5. disk preflight (>= 15 GB free). Refuses to run if qual.json exists. A re-run after a failed attempt needs the previous smoke outputs set aside first (rename checkpoints/atomtraj1_smoke/ and logs/atomtraj1/smoke.jsonl to an _attemptN_* name; the driver's refuse-if-exists guards are unconditional).

- `run(cmd, env=None, must=True)`
- `main()`

### scratch/atomtraj_verify.py
Independent verifier for ATOM-DIET-TRAJECTORY-1 (pre-reg RESULTS L66546, sealed by AMENDMENT -SEAL L66822). Shares no code with scratch/atomtraj_census.py: its own literal key law, its own digest of each snapshot, its own distances, bars and descriptive tables. Checks the instrument sources against the launch commit (git show, never the working tree), recomputes the six stream digests and the counts from the frozen curric functions, checks completeness, the state_digest equality laws, the frozen execution order against recorded start times, the gate dict sums, and every census number within 1e-9 relative. Writes logs/atomtraj1/verify_receipt.json (refuses to overwrite).

- `chk(c, m)`
- `digest(sd)`
- `close(a, b, tol=1e-09)`
- `my_objects(sd, sd0)`
- `l2(a, b)`
- `main()`

### scratch/attractor_census.py
Free-running iteration census (PRE-REG ATTRACTOR-0, 2026-08-10).

- `greedy_step(model, tok, prompt_ids)`
- `norm(s)`
- `main()`

### scratch/attractor_census2.py
Free-running census, THROUGH answer-form + n_succ join (PRE-REG ATTRACTOR-0B-JOIN, 2026-08-10).

- `_nsucc_worker(cur, q)`
- `n_succ_isolated(cur)` — Fork, join with deadline, SIGKILL — the solve_isolated pattern.
- `greedy_step(model, tok, prompt_ids)`
- `norm(s)`
- `main()`

### scratch/basics_census0.py
BASICS-CENSUS-0 — how much EXPLICIT arithmetic/algebra the stock diet already states on its own rows (desk census, no model).

- `main()`

### scratch/basics_probe0.py
BASICS-PROBE-0 — does the 19M already do arithmetic without ever being shown an arithmetic row? (desk probe, frozen checkpoint)

- `_poly(rng, deg, cmax=9)`
- `gen_expand(i)` — Resident family, farm_algebra's level-1 expand shape, held-out
- `gen_arith(i)` — Absent family: the coefficient arithmetic calculus performs.
- `gen_numsum(i)` — Near-format: the shape of the 12 incidental diet rows.
- `correct(pred, truth)` — Oracle equality: parse and compare exactly. No simplify.
- `main()`

### scratch/basin_probe.py
BASIN-1: routing basin radius v usage. CPU. Usage: SEED=1 python scratch/basin_probe.py

- `main()`

### scratch/bench_prefill_gemm.py
Fused tiles against the decode-once float32 GEMM path on the real arm C matrices: the measured crossover per distinct shape, the per-matrix decode and GEMM times, and the numerics of the new reduction order against the fused kernel and the float64 oracle. Both paths are the production resident (llmopt/lab/qmetal.py) with the switch set per call, so the timings are the times a tower would see.

- `provenance() -> dict`
- `main() -> None`

### scratch/bench_qmetal_ab.py
A/B benchmark of the W4 kernel generations v3 (control) and v4 on the same Mac, the same arm C artifact and identical inputs, alternating the two versions to spread thermal and run-order effects across both arms.

- `provenance() -> dict`
- `main() -> None`

### scratch/bench_qmetal_ab_s16.py
A/B benchmark of the S16 kernel generations: the CONTROL generation (the shipped kernels, QMETAL_VERSION 4: W4 v4 dispatch, the original S16 kernel) against the CANDIDATE generation (QMETAL_VERSION 5: the same W4 dispatch, the S16 v5 kernel) on the same Mac, the same arm C artifact and identical inputs, alternating the two so that thermal and run-order effects fall on both arms. Modelled on scratch/bench_qmetal_ab.py (the W4 v3 against v4 receipt); the S16 version is switched on EVERY resident, which changes nothing for the W4 residents (generation 5 dispatches W4 exactly as generation 4).

- `provenance() -> dict`
- `main() -> None`

### scratch/bench_qmetal_serve_v5.py
Serving-path guard for the kernel generation 5 default flip (Artin's GO of 2026-10-22, item 1 and item 3): generation 4 (the qualified control) against generation 5 (the S16 v5 kernel) through the ACTUAL serving configuration, on the same Mac, the same arm C artifact and identical real-token inputs. The earlier A/B (scratch/bench_qmetal_ab_s16.py) measured greedy decode at contexts 126 and 1,024 without the serving memory configuration; the qualification census's 2,048-token reading (130 ms median, 162 p90 over 16 steps after a one-shot fused prefill) was not a paired serving-path comparison. This driver is.

- `refuse(path)`
- `sha_bytes(b: bytes) -> str`
- `sha_array(a) -> str`
- `provenance(mode: str) -> dict`
- `system_signals() -> dict` — Memory pressure and the thermal limits macOS exposes without root.
- `apply_serving(chunk: int)`
- `load_tower()`
- `compiled_kernels() -> list`
- `one_round(model, residents, ids, ctx, steps, cfg, keep_arrays: bool)` — Fresh cache, serving prefill of ids[:ctx], STEPS teacher-forced
- `cross(a, b) -> dict`
- `mode_ab()`
- `mode_release()`
- `mode_compare()`
- `main()`

### scratch/bf16_entropy_census.py
Track B1 of the GO of 2026-10-22 (LOSSLESS-BF16-FEASIBILITY-0): the information-theoretic baseline of the ORIGINAL Qwen3.8-27B BF16 weights, measured on the exact 16-bit patterns of the two retained, sha-verified vendor shards (model-00007-of-00018: layers 21 (part), 22 and 23; model-00018-of-00018: lm_head and the MTP tensors). No float32 conversion anywhere: every statistic is a function of the uint16 bit pattern. No download, no write to the shards.

- `classify(name: str) -> str`
- `safetensors_header(path: str)`
- `tensor_view(path: str, hdr: dict, base: int, name: str) -> np.ndarray`
- `H_bits(counts: np.ndarray) -> float`
- `block_entropy_bits(sym: np.ndarray, tile: int, nsym: int, width_bits: int) -> tuple[float, float]` — (sum of per-block zeroth-order entropies in bits, sum of dictionary
- `census_tensor(mm: np.ndarray, n_limit: int | None=None) -> dict`
- `main() -> None`

### scratch/bf16_lossless_bench.py
Track B2 of the GO of 2026-10-22 (LOSSLESS-BF16-FEASIBILITY-0): practical REVERSIBLE encodings of the original BF16 weights, measured on the exact bytes of the two retained, sha-verified vendor shards, with every compressor/decompressor pair proved exact by comparing the recovered bytes with the original bytes (never a float tolerance). Deterministic: single-threaded zstd, static models built from the tensor's own histogram, fixed block sizes, no randomness.

- `rss_bytes() -> int`
- `build_huff_lib() -> ctypes.CDLL`
- `huffman_lengths(counts: np.ndarray, max_len: int=56) -> np.ndarray` — Code lengths of a Huffman code for the 256 symbols (zero for unused
- `run_zstd(data: bytes, level: int) -> tuple[bytes, float]`
- `run_unzstd(comp: bytes) -> tuple[bytes, float]`
- `method_zstd(u: np.ndarray, level: int) -> dict`
- `method_byteplane(u: np.ndarray, level: int) -> dict`
- `method_bitshuffle(u: np.ndarray, level: int) -> dict`
- `split_exp_sm(u: np.ndarray)`
- `join_exp_sm(ex: np.ndarray, sm: np.ndarray) -> np.ndarray`
- `method_dfloat11(u: np.ndarray, lib) -> dict`
- `_rans_streams(sym: np.ndarray, probs: np.ndarray)`
- `_rans_decode(model, streams, n)`
- `_probs(counts: np.ndarray) -> np.ndarray`
- `method_rans_exp(u: np.ndarray) -> dict`
- `method_rans_16(u: np.ndarray) -> dict`
- `main() -> None`

### scratch/bf16_lossless_obs.py
Observations adapter for PRE-REG LOSSLESS-BF16-FEASIBILITY-0: derives the registered measurements from the census receipt (scratch/bf16_entropy_census.py) and the benchmark receipt (scratch/bf16_lossless_bench.py) in committed code, with the text-model parameter budget read from the pinned arm C manifest (the digest chain is checked), and writes the observations document the adjudicator reads.

- `budget() -> dict`
- `main(entropy_path: str, bench_path: str, prereg_path: str) -> None`

### scratch/birth19m_arith.py
BASICS-DIET-1 birth driver (pre-reg RESULTS L30355, amended L30429): stock diet + 6,000 sympy calculus atoms, with or without the 2,545-row arithmetic shard.

- `encode_flagged(rows, tok)` — C.encode_with_levels verbatim, carrying the source tag.
- `load_shard(path, band)`
- `main()`

### scratch/birth19m_atoms.py
ATOM-DIET-1 instrument run (pre-reg RESULTS 2026-08-14): the phase19m recipe with ONE variable changed — the atom shard (data/micromodel_atoms_shard0.jsonl, rule-tagged engine one-ply solves) shuffled into the stock stream. Thin sibling of the frozen birth19m_curric.py (results-cited, not edited): imports its helpers and its assert_noop, which must PASS on the STOCK enc in-process before training. Stream = the trainer's own shuffle (stock_epoch_stream) over the AUGMENTED length-sorted enc, truncated per epoch to the STOCK batch count; steps_total pinned to the stock value (asserted == 15,420) so schedule and compute match the booked control (m015300, 64/120) exactly. The driver re-applies the D2 gate-band excision to atom rows (defense in depth) and logs per-epoch atom-batch exposure. BIRTH_SEED=2, fp32, mps, 3 epochs, standard 120 gate. Checkpoint checkpoints/gallery19m_atoms_s2.pt; receipt appended to logs/atomdiet1/arms.jsonl.

- `encode_flagged(rows, tok)` — The trainer's text/encode/filter path (C.encode_with_levels
- `main()`

### scratch/birth19m_atoms_dose.py
ATOM-DOSE-LADDER-1 instrument (pre-reg RESULTS 2026-08-14): dose arm births off the axiom-emitted shard. Thin sibling of the frozen birth19m_atoms_ladder.py (results-cited, not edited) with SHARD, NROWS, and LABEL lifted to envs; recipe, dose mechanics, no-op precondition, and gate verbatim. The arm takes the first NROWS rows of the string-seeded shuffle random.Random("dose-ladder-1") over the shard (nested doses: smaller N is a strict subset of larger). BIRTH_SEED via SEED env. Checkpoint checkpoints/gallery19m_{LABEL}_s{SEED}.pt; receipt appended to logs/atomdose1/arms.jsonl.

- `encode_flagged(rows, tok)` — The trainer's text/encode/filter path (C.encode_with_levels
- `main()`

### scratch/birth19m_atoms_ladder.py
ATOM-DIET-LADDER-1 instrument (pre-reg RESULTS 2026-08-14): paired stock/atoms births at matched 15,420-step horizon. Sibling of the frozen birth19m_atoms.py (results-cited, not edited) with SEED and ARM lifted to envs; the recipe, dose mechanics, no-op precondition, and gate are otherwise verbatim. ARM=stock trains the plain stock enc (the true matched-horizon control the original comparison lacked); ARM=atoms interleaves the frozen shard data/micromodel_atoms_shard0.jsonl via stock_epoch_stream over the augmented enc, truncated per epoch to the stock batch count. Checkpoint checkpoints/gallery19m_{ARM}_s{SEED}.pt; receipt appended to logs/atomladder1/arms.jsonl.

- `encode_flagged(rows, tok)` — The trainer's text/encode/filter path (C.encode_with_levels
- `main()`

### scratch/birth19m_atoms_rule.py
RULE-ABLATE-1 instrument (thin sibling of the frozen dose driver; RECEIPTS repointed to logs/ruleablate1/ so nothing appends into frozen receipts). Original docstring follows.

- `encode_flagged(rows, tok)` — The trainer's text/encode/filter path (C.encode_with_levels
- `main()`

### scratch/birth19m_atoms_traj.py
ATOM-DIET-TRAJECTORY-1 instrument (pre-reg RESULTS L66546, sealed by AMENDMENT -SEAL L66822): paired stock/atoms births at the matched 15,420-step horizon with snapshot emission. Sibling of the results-cited scratch/birth19m_atoms_ladder.py (not edited): the recipe, dose mechanics, no-op precondition and training loop are verbatim. Changes: (i) snapshots saved at the frozen schedule (step 0, 463, then every 1,028 to 15,420); (ii) the arm's three actual token-id batch-stream digests are asserted against the pinned values before the first optimizer step; (iii) unique output paths under checkpoints/atomtraj1/; (iv) non-finite loss aborts; (v) NO gate runs in this file (post-hoc gates: scratch/birth19m_atoms_trajgate.py). Every receipt field is derived from the artifacts this process opened or wrote.

- `sha256_file(p)`
- `git_head()`
- `git_dirty()`
- `now()`
- `save_snapshot(model, step, record)` — Save the state dict (CPU float32) as step_{n:05d}.pt and record the
- `main()`

### scratch/birth19m_atoms_trajgate.py
ATOM-DIET-TRAJECTORY-1 post-hoc gate runner (pre-reg RESULTS L66546). Runs only after ALL registered trainings are complete: loads the saved snapshots at the frozen gate steps (2,056 / 5,140 / 10,280 / 15,420), checks each file's canonical state_digest against the birth receipt, runs the standard 120 gate (llmopt.lab.gate.gate_eval) and appends one row per gated snapshot. No training state is touched. Real mode refuses to run with fewer than six birth rows and refuses if gates.jsonl exists.

- `main()`

### scratch/birth19m_backsched.py
BACKWARD-SCHEDULE-1 instrument run (pre-reg RESULTS 2026-08-13): the phase19m recipe with ONE variable changed — the OneCycle lr sequence is served REVERSED in time (anneal-first, warm-last). Same D2 excision, BIRTH_SEED, arch, diet, epochs, device as the booked phase19m birth; milestone tee kept so the backwards phase portrait comes free. Paired control is the BOOKED m015300 gate 64/120.

- `_stock_lr_sequence(opt, max_lr, total_steps, pct_start)` — The stock OneCycle per-step lr values, computed on a dummy
- `class SequenceLR`
- `patched_onecycle(opt, max_lr, total_steps, pct_start=0.3, **kw)`
- `_assert_noop()`
- `excised_load_rows(*a, **kw)`
- `capture_build(*a, **kw)`
- `tee_step(self, *a, **kw)`

### scratch/birth19m_caf.py
CREDIT-ANCHOR-FRONTIER-1 birth driver (pre-reg RESULTS L69122, sealed by AMENDMENT -PRECISION L69223). Sibling of the results-cited WRITER-DFA-1 driver scratch/birth19m_dfa.py (frozen; its bp and dfa branches survive here verbatim) which is itself the stock ATOM-DIET-TRAJECTORY-1 recipe. The credit writer is the only scientific switch:

- `sha256_file(p)`
- `git_head()`
- `git_dirty()`
- `now()`
- `save_snapshot(model, step, record)` — Save the state dict (CPU float32) as step_{n:05d}.pt and record the
- `write_receipt(row, launch_commit)`
- `main()`

### scratch/birth19m_curric.py
CURRICULUM-1 instrument run (pre-reg RESULTS 2026-08-13): the phase19m recipe with ONE variable changed — the ORDER rows enter the stream. Two treatment arms over the same D2-excised gen4 diet, same BIRTH_SEED=2 init, same stock OneCycle length and shape (steps_total computed exactly as the trainer's nopack branch computes it):

- `load_excised_rows()`
- `encode_with_levels(rows, tok)` — The trainer's text/encode/filter path with the level tag
- `stock_epoch_stream(n_enc, ep)`
- `level_batches(levels, shuffle_key)` — Per-level BS-slices of the (already length-sorted) enc,
- `assert_noop(enc)` — Capture the REAL trainer epoch-1 stream (shuffle recorder +
- `main()`

### scratch/birth19m_curric_rev.py
REV-LADDER-1 instrument run (pre-reg RESULTS 2026-08-14): the CURRICULUM-1 cap arm with the ladder REVERSED — hard-first L8,L4,L6,L7,L5,L3,L2,L1. Thin sibling of the frozen birth19m_curric.py (results-cited, not edited): imports its helpers and its assert_noop, which must PASS in-process before training (receipt tee'd by the launcher to logs/curric1/ noop_rev.log). Same BIRTH_SEED=2, 15,420 steps, stock OneCycle, mps; level-pure batches, within-level shuffled, stream truncated to the stock per-epoch count (truncation falls on L1's tail, ~0.3% of that level). Appends arm="rev" to logs/curric1/rev.jsonl (arms.jsonl is a frozen receipt).

- `main()`

### scratch/birth19m_curric_swap.py
SWAP-LADDER-1 instrument run (pre-reg RESULTS 2026-08-14): the hard-first ladder with ONE swap — L3 and L4 exchange positions: L8,L3,L6,L7,L5,L4,L2,L1. Thin sibling of the frozen birth19m_curric.py (results-cited, not edited): imports its helpers and its assert_noop, which must PASS in-process before training (receipt tee'd by the launcher to logs/curric1/ noop_swap.log). Same BIRTH_SEED=2, 15,420 steps, stock OneCycle, mps; level-pure batches, within-level shuffled, stream truncated to the stock per-epoch count (truncation falls on L1's tail, ~0.3% of that level). Appends arm="swap" to logs/curric1/swap.jsonl (arms.jsonl is a frozen receipt).

- `main()`

### scratch/birth19m_dfa.py
WRITER-DFA-1 birth driver (pre-reg RESULTS L68321, sealed by AMENDMENT -SEAL L68543 and -PRECISION L68644). Sibling of the results-cited ATOM-DIET-TRAJECTORY-1 driver scratch/birth19m_atoms_traj.py (stock arm; not edited): the recipe, the pinned stock batch stream, the 17-snapshot cadence, the receipt law and the aborts are verbatim. The only scientific switch is the credit writer:

- `sha256_file(p)`
- `git_head()`
- `git_dirty()`
- `now()`
- `save_snapshot(model, step, record)` — Save the state dict (CPU float32) as step_{n:05d}.pt and record the
- `write_receipt(row, launch_commit)`
- `main()`

### scratch/birth19m_fb.py
FROZEN-BACKBONE-1 birth driver. Sibling of the results-cited CREDIT-ANCHOR-FRONTIER-1 driver scratch/birth19m_caf.py (frozen; every branch survives here verbatim; the DFA branches are never selected under the FB law). Two arms per fresh paired seed, same byte-identical W_0 and the exact stock stream:   FULL   MODE=bp: ordinary backprop over all parameters (the stock recipe).   FROZEN MODE=zero K_BP=4: emb + blocks 0..3 frozen exactly at W_0,          blocks 4..7 + norm + head trained by ordinary backprop          (dfa_credit.freeze_lower; the freeze law re-verified at the end). FB=1 seeds 24, 25, 26 only, LR 3e-4, 15,420 steps, 17 snapshots; paths checkpoints/frozenbb1/ and logs/frozenbb1/births.jsonl. SMOKE=1: seed 11, checkpoints/frozenbb1_smoke/, logs/frozenbb1/smoke.jsonl. Everything else (QUAL / DISCOVERY branches, hybrid / dfa modes) is inherited and refused under FB=1.

- `sha256_file(p)`
- `git_head()`
- `git_dirty()`
- `now()`
- `save_snapshot(model, step, record)` — Save the state dict (CPU float32) as step_{n:05d}.pt and record the
- `write_receipt(row, launch_commit)`
- `main()`

### scratch/birth19m_phase.py
PHASE-PORTRAIT-1 instrument run: a fresh 19M-class birth with STEP-LEVEL milestone saves INCLUDING optimizer state, so a true per-neuron (angle, angular-velocity) phase portrait exists — position from the weights, momentum from Adam's exp_avg, velocity from adjacent milestones. The pendulum riff's residue (RIFF-LEDGER 2026-08-13), instrument-grade.

- `excised_load_rows(*a, **kw)`
- `capture_build(*a, **kw)`
- `tee_step(self, *a, **kw)`

### scratch/birth19m_sg.py
SYNTHETIC-GRADIENT-WRITER-1 qualification birth driver. Sibling of the results-cited FROZEN-BACKBONE-1 driver scratch/birth19m_fb.py (frozen; the stock loop lines and the bp / dfa / hybrid / zero branches survive here verbatim; the DFA branches are never selected under the SG law). Arena (AMENDMENT -ARENA L70126, AMENDMENT -SEAL): emb + blocks 0..3 frozen exactly at W_0 (dfa_credit.freeze_lower(model, 4), re-verified at the end), blocks 4..7 credited by the synthetic-gradient law of scratch/sg_credit.py, norm + head by the true CE gradient with x_8 detached.

- `sha256_file(p)`
- `git_head()`
- `git_dirty()`
- `now()`
- `save_snapshot(model, step, record)` — Save the state dict (CPU float32) as step_{n:05d}.pt and record the
- `save_pred_snapshot(preds, step, record)`
- `load_constants()` — The fixed arena constants s_4..7 of OBSERVATION SG-PREDICTOR-AUDIT-0,
- `write_receipt(row, launch_commit)`
- `main()`

### scratch/birth19m_sg7.py
SG-BOUNDARY-BLOCK7-1 qualification birth driver. Sibling of the results-cited SYNTHETIC-GRADIENT-WRITER-1 driver scratch/birth19m_sg.py (frozen; the stock loop lines and the bp / dfa / hybrid / zero branches survive here verbatim; the SG-1 branch is replaced by the SG7 branch). Arena: emb + blocks 0..3 frozen exactly at W_0 (dfa_credit.freeze_lower (model, 4), re-verified at the end); blocks 4..6 by EXACT backprop; block 7 by the LOCAL synthetic-credit law of scratch/sg7_credit.py; norm + head by the exact CE gradient (PRE-REG SG-BOUNDARY-BLOCK7-1).

- `sha256_file(p)`
- `git_head()`
- `git_dirty()`
- `now()`
- `save_snapshot(model, step, record)` — Save the state dict (CPU float32) as step_{n:05d}.pt and record the
- `save_pred_snapshot(preds, step, record)`
- `load_constants()` — The fixed arena constant s_7 of OBSERVATION SG-PREDICTOR-AUDIT-0 (block
- `write_receipt(row, launch_commit)`
- `main()`

### scratch/birth19m_snaps.py
Gallery instrument run: a fresh 19M-class birth with PER-EPOCH snapshots, so the 113M-style growth render (plot_neurons --displace, the recovered whisper-zoom instrument) exists for the 19M line as [R]-reproducible (Artin's ask 2026-08-08; the frozen crystal-era files have no surviving pair). Also feeds the calibrated internet-vs-native displacement comparison (qwen_displace_extract.py made the internet pair).

- `excised_load_rows(*a, **kw)`
- `tee_save(obj, f, *a, **kw)`

### scratch/birth19m_softnext.py
SOFT-NEXT-1 instrument (pre-reg RESULTS 2026-08-15): branch distributions attached to conflicted rows. Two arms (ARM env: control | soft), BIRTH_SEED 2, 15,420 steps, cuda bf16 autocast (falls back mps/cpu for smoke tests). Same rows, batches, and step count in both arms — the ONE variable is the training target at branch tokens:

- `build_conflict_tries(rows, tok)` — Group diet rows by whitespace-stripped cur; for groups with
- `main()`

### scratch/birth19m_softspeed.py
SOFT-SPEED-1 instrument (pre-reg RESULTS 2026-08-15, commit be3b8e4): collapse each conflicted cur group (>= 2 distinct nxt in the excised diet) into ONE soft-target row and train MATCHED EPOCHS, so the ~13% diet cut becomes a ~13% step cut. Two arms (ARM env):

- `conflict_groups(rows)` — cur-key -> list of row indices, conflicted keys only.
- `collapse(rows, tok)` — -> (soft_rows, weight_of, soft_targets_of, n_conf_rows)
- `encode_indexed(rows, tok)` — encode_with_levels' text/filter path with the source row
- `main()`

### scratch/birth19m_xterm.py
XTERM-DIET-1 birth driver (pre-reg RESULTS 2026-08-16, L30565): stock diet + 6,000 sympy calculus atoms, with or without the cross-term-decomposed expand shard.

- `encode_flagged(rows, tok)` — C.encode_with_levels verbatim, carrying the source tag.
- `load_shard(path, band)`
- `main()`

### scratch/blackhole_b0.py
BLACK HOLE MoEs B0+B1+B2 (pre-reg 2026-07-29 close): capacity atlas + dial-routed streaming pack + function-space spot check of Qwen3-30B-A3B. One shard on disk at a time (download -> process -> DELETE — the C7 OOM lesson, applied to disk). Zero calibration. Atlas rows to logs/blackhole_atlas.jsonl; packed parts to checkpoints/blackhole_q3_parts/ (codes npz per shard). Env: START/END shard 1-indexed bounds. __main__-guarded.

- `group_of(name)`
- `pack_codes(w, sigma_law)` — -> (codes int16, scales fp32 [rows], bits, err). sigma_law:
- `main()`

### scratch/boundary_or_bulk.py
Boundary-or-bulk regression on the completed 0.5M->400M grid.

- `n_params(path)`
- `spearman(xs, ys)`
- `affine_r2(xs, ys)`
- `main()`

### scratch/build_dist_diets.py
Build the rung-3 paired diets (spec 2026-07-28, 3-arm design).


### scratch/build_merged_diet.py
Build data/merged_diet.jsonl (schedule-law queue item 1): gen-6 cumulative corpus (v22 + l8 + gen4 sidecar) + the L9a shard, with L1-L3 rationed to 45% (the gen-7 lesson). Stable string seed.


### scratch/caf_actpost.py
DFA-LOWER-HARM-DESK-0, part 2: the frozen ACT observable (entropy H_l and effective rank r_l, scratch/dfa_act.py act_vector) on the nine seed-23 frontier arms at six snapshots (0, 463, 1028, 3084, 8224, 15420), and the sealed alignment A_l / magnitude ratio Q_l (scratch/dfa_align.py align_snapshot) on the three lr 3e-4 hybrids at the same snapshots, defined only for the DFA blocks 0..7-k (the BP segment's entries are reported as null). Emphasis: the DFA -> BP boundary, i.e. r at the output of block 7-k (the BP segment's input) and at the output of block 8-k. Zero training, CPU float64, frozen 256-row probe. Rows stream to logs/dfaharm0/act_rows.jsonl, tables to logs/dfaharm0/actpost.json (refuses to overwrite). SMOKE=1: smoke hybrid k = 2 and zero k = 2 arms, steps 0 and 300, 2 probe chunks, receipt logs/dfaharm0/smoke.jsonl.

- `main()`

### scratch/caf_leakage_smoke.py
CREDIT-ANCHOR-FRONTIER-1 writer-integrity smoke (AMENDMENT -PRECISION L69223 F1 / F2 / F3-freeze), on the WRITER-DFA-1 deterministic CPU float32 fixture (torch.manual_seed(11) W_0; the first four probe rows for the objective checks; the first stock batch of epoch 0 for the one-step driver comparisons). Frozen tolerance TOL = 1e-7 (max abs diff); bit-exact (torch.equal) where the paths execute the same ops. Any failure is an implementation BLOCKER. Writes logs/writercaf1/leakage.json (refuses to overwrite), exit 1 on any failure.

- `ok(name, cond, **info)`
- `fixture_model(tok)`
- `maxdiff(a, b)`
- `run_driver(script, mode, k_bp, dump, stamp, s='1', lr='3e-4')`
- `main()`

### scratch/caf_prune.py
CREDIT-ANCHOR-FRONTIER-1 artifact disposition (Artin direction 2026-09-09, after DFA-LOWER-HARM-DESK-0 is booked): digest inventory of every file under checkpoints/writercaf1/ against logs/writercaf1/qual.jsonl (file sha256 and canonical state digest re-read), written to logs/writercaf1/prune_inventory.json (refuses to overwrite); then keep, per arm: for the three zero controls and the three lr 3e-4 hybrids final.pt and step_00463.pt (plus feedback.pt where present); one canonical W_0 = qual_hybrid_k1_s23_S1_lr0.0003/step_00000.pt; remove everything else (the lr 1e-4 hybrids entirely, the other snapshots). Any digest mismatch aborts before anything is removed. To be copied into scratch/ and run only after the desk is booked (no repo edits while a run is live).

- `main()`

### scratch/caf_qualgate.py
CREDIT-ANCHOR-FRONTIER-1 qualification gates and the frozen selection (PRE-REG L69122 item 2, AMENDMENT -PRECISION L69223 F3). Reads the QUAL birth rows in logs/writercaf1/qual.jsonl (hybrid cells and zero-credit controls, seed 23), gates every finished arm with gate_eval on mps (120), appends kind=gate rows, and writes logs/writercaf1/qual_selection.json (refuses to overwrite): per k the hybrid cells (1, 3e-4) and (1, 1e-4); STABLE iff final gate > 0; FLOOR iff final gate >= 24; the ladder's candidate = the smallest k with a hybrid cell at or above the floor, its best cell (highest gate, ties lr 3e-4 first); zero-credit controls are gated and reported descriptively and never enter the selection. The script gates whatever k values have both hybrid cells present; the caller decides (per the ladder) whether the next k is born. Selection is written ONLY when a candidate exists or every k is complete without one (FRONTIER-CLOSED); an incomplete frontier exits 3 with no artifact.

- `main()`

### scratch/cal_dilute.py
CAL-DK-2 (pre-reg 2026-07-30): diet dilution. Train the dense d64h8 recipe with fraction DILUTE of rows' targets swapped among the corrupted subset (fluent, determined-looking, WRONG rows). Usage: DILUTE=0.1 SEED=1 python scratch/cal_dilute.py Then: CKPT=checkpoints/cal_dilute_10_s1.pt python scratch/cal_dk_probe.py

- `main()`

### scratch/cal_dk_probe.py
CAL-DK-1 (pre-reg 2026-07-30): does the crystal know when it doesn't know? Teacher-forced token-level reliability + per-level (3..7) confidence-v-accuracy on the d64h8 EMA crystal, Mac. Usage: python scratch/cal_dk_probe.py

- `main()`

### scratch/calib_probe.py
Calibration probe (spec 2026-07-28 rung 1): flips-per-token under a Q-lattice snap. Teacher-forced greedy argmax on a fixed 400-row probe set; count positions where the snapped twin's argmax differs from the unsnapped model's. Control arm: Q=0 (no snap) must read exactly 0 flips. Also reports the logit-margin distribution at flip sites (the snap-anatomy read: flips should sit at tiny margins). Usage: calib_probe.py <ckpt> <d> <layers> <ffn> <heads> [Q=16]

- `rat_snap(sd, Q)`
- `flips_per_token(ckpt, d, layers, ffn, heads, Q=16, dev=None)`

### scratch/callspan_arms.py
Call-span paired arms (pre-reg 2026-07-29 night: Leg B first read). Pilot 500 (axiom, sha de6c9f15): plain v span hints, same rows, d64, 20 ep; held-out greedy next-step exact match. Atoms pinned in sidecar order. MPS.

- `text(r, span)`
- `run_arm(span)`

### scratch/capacity_meter.py
THE CAPACITY METER (pre-reg 2026-07-29 late night): M = span_bits - code_entropy at per-row step sigma/2 — the fixed-width penalty the sigma grid pays to the worst outlier. At-capacity (Gaussian) weights: M ~ 1.5-2 bits; heavy tails inflate M. Decision rule: M small -> sigma-law allocator; M large -> max-anchored/calibrated. Cells: house crystals, SmolLM2-1.7B, DeepSeek-V3 layer-30 routed experts (fp8 block-dequant, as the 07-17 gauge). Desk only. Run on 3080 with MODELS=qwen for the Qwen cell. __main__-guarded.

- `meter(w)` — w [out, in] fp -> (M bits, kurtosis), per-row sigma/2 step.
- `report(tag, tensors)`
- `house(path, keys=None)`
- `hf_linears(st_path, want, limit=64)`
- `main()`

### scratch/ce400.py
CE-400: fixed-sample CE proxy (the standing instrument from the CE-gate study). Usage: ce400.py <ckpt> <label>


### scratch/ce_gate_study.py
The CE-gate study (pre-reg 2026-07-26, RESULTS.md).

- `mean_ce(model)`
- `coverage(model)`

### scratch/ceiling_probe_cuda.py
Ceiling probe: which L7/L8 integrals can a checkpoint actually solve? Same machinery as gate_eval but per-problem printout.


### scratch/chain_carry.py
CHAIN-CARRY ABLATION (Artin's carry hypothesis, spec'd 2026-07-21): same content, format ablated, equal TOKEN budget, both arms from scratch (d384/8L/3ep). Arm 'chains' = cur->nxt pairs as-is. Arm 'oneshot' = reconstructed root->final-answer rows (chains followed by nxt->cur linkage), upsampled to equal tokens. Gate both. If chains >> oneshot, capability numbers carry a format dividend. Usage: chain_carry.py <chains|oneshot>


### scratch/champ_cuda_probe.py
*(no docstring)*


### scratch/checkers0.py
CHECKERS-0 instrument (pre-reg RESULTS 2026-08-14): bounded search v greedy material on an exact win-in-K oracle. English draughts, forced captures, mandatory multi-jump chains, promotion ends the move. Pure CPU, no deps beyond stdlib.

- `start_board()`
- `dirs(piece)`
- `on(r, c)`
- `_promote(piece, r)`
- `_capture_chains(bd, pos, piece, side)` — All maximal-continuation capture chains from pos. Each chain
- `legal_moves(bd, side)` — List of successor boards. Captures mandatory.
- `key(bd, side)`
- `solve(bd, side, depth, memo, counter, budget)` — 1 iff side to move forces a win within depth plies.
- `class _Budget`
- `material(bd, side)`
- `draw_positions()`
- `main()`

### scratch/churn_judge_eval.py
CHURN-JUDGE-1 fit/eval (committed so the booked verdict is re-derivable — it was a desk computation on 2026-08-04).

- `load()`
- `dataset(crest, full, seeds)`
- `auc(score, y)` — Rank-sum AUC: P(score(pos) > score(neg)).
- `main()`

### scratch/ckpt_delete_pass.py
Checkpoint DELETE pass (Artin sign-off 2026-08-08 on logs/triage/revive_cite_plan.md). Builds per-host rm manifests for the signed DELETE-AFTER-SIGNOFF families, with the safety interlock Artin mandated: the manifest carries the inventory sha256 and the executor re-hashes each file AT DELETE TIME — mismatch means stop that row, keep the file, report. Classifier class is never the interlock.


### scratch/ckpt_inventory.py
Checkpoint triage INVENTORY (Artin GO 2026-08-07; banked 51GB thread). READ-ONLY: walks checkpoints/ emitting one jsonl row per file (path, bytes, mtime, sha256). Deletion decisions happen elsewhere, with provenance, on Artin review — this script cannot modify anything.


### scratch/ckpt_triage_table.py
Checkpoint triage TABLE builder (Artin GO 2026-08-07; follows ckpt_inventory.py). READ-ONLY desk step: joins the two machine inventories (logs/triage/{mac,wsl}_inventory.jsonl), dedups by sha256, and classifies every path against the evidence record (docs/RESULTS.md + docs/REPRODUCE.md + jobs/*.cmd basename grep).


### scratch/clade_stream_d256.py
Clade-gated streaming pilot, arm G (pre-reg 2026-07-26).

- `probe_band(band: tuple[int, ...]) -> float` — Verified 1-ply valid fraction on fresh band states.

### scratch/comp_ladder.py
COMP-LADDER-1 instrument run (pre-reg RESULTS 2026-08-13): the phase19m recipe with the OneCycle schedule COMPRESSED — the full stock shape (warmup, peak, anneal) squeezed into N = RATIO x 15,420 steps, training stopped at step N by this driver (save, gate, exit). The arm trains on fewer tokens too; that is the product being priced, per the pre-reg fence.

- `_stock_lr_sequence(max_lr, total_steps, pct_start)`
- `class SequenceLR`
- `patched_onecycle(opt, max_lr, total_steps, pct_start=0.3, **kw)`
- `_assert_noop()`
- `excised_load_rows(*a, **kw)`
- `capture_build(*a, **kw)`
- `class _Done`
- `stop_step(self, *a, **kw)`

### scratch/complex_birth.py
Complex-FFN birth driver (spec 2026-07-26-complex-zx-program).


### scratch/complex_model.py
Complex-FFN model builder (spec 2026-07-26-complex-zx-program, Leg A).

- `set_alpha(a: str) -> None`
- `g5_quantize(wr: torch.Tensor, wi: torch.Tensor)` — Nearest of {0, ±s, ±is} on each complex weight; STE outside.
- `gn_quantize(wr: torch.Tensor, wi: torch.Tensor, phases: int)` — Nearest of {0} u {s*e^(2*pi*i*k/phases)}: exact roots of unity.
- `zi_quantize(wr: torch.Tensor, wi: torch.Tensor, Q: int=6)` — Gaussian-integer rational lattice (RIFF 2026-07-27, Artin):
- `quantize_pair(wr: torch.Tensor, wi: torch.Tensor)` — Route (re, im) through the alphabet named by _ALPHA.
- `_q(w: torch.Tensor, pair_dim: int) -> torch.Tensor` — STE-quantize a real matrix whose pair_dim halves are (re, im).
- `build_complex_model(vocab_size: int, d: int=384, layers: int=8, heads: int=6, ffn: int=1536, ctx: int=512)`

### scratch/complex_nnue.py
Complex-weight NNUE vs real twin on magic labels (pre-reg below).

- `class ComplexEstimator` (modrelu, forward)
- `class RealEstimator` (forward)
- `run(model, name, xtr, ystr, yctr, xte, yste, ycte, test, epochs=200)`
- `tensors(rs)`

### scratch/complexify_control.py
Symmetry ladder S2 (pre-reg 2026-07-28): complexification control. Double wfloor d256 -> d512 by W(+)W on every linear (block layout); the doubled gates commute with J_half by theorem (asserted). Same function in real arithmetic; fp last-bit ties permitted per amended bar. No training — pure control gate.

- `blockdiag(W)`

### scratch/confluence.py
Metabolic-vs-champion confluence: where did 471 signed rows land? Per-matrix ||dW||, effective rank of delta, top-layer localization, ternary flip census (would the 1.58-bit deployment even change?).


### scratch/corner_snap.py
The compression corner (pre-reg 2026-07-28 night): rational- snap (direct, exact-best p/q, q <= Q) x {dense wfloor d256, circulant-8x substrate}, Q in {8, 16}. Paired gates on one device. Delta-of-deltas reads orthogonality of the bits and sharing compression axes. Snap code inlined from scratch/rational_snap.py (same operator, no subprocess).

- `snap_sd(sd, Q)`

### scratch/crossfoster_chain.py
VERIFIED-ENDOGENOUS-DATA-CROSSFOSTER-1, CHAIN-DESK stage (PRE-REG VERIFIED-ENDOGENOUS-DATA-CROSSFOSTER-1-CHAIN-DESK). Zero training. Asks whether ITERATING the verified donor transition law amplifies the small one-step donor difference (OBSERVATION -DONOR: 6.9 % of matched rows) into a materially distinct endogenous history. Donors unchanged:   A = forward OneCycle final, checkpoints/gallery19m_phase_s2.pt   B = backward OneCycle final, checkpoints/gallery19m_backsched_s2.pt (seed-2 W_0; state digests asserted against logs/writertraj0/census.json exactly as in scratch/crossfoster_donor.py, whose loader is reused).

- `adjudicate(n_rows_projected, specific_min_side)` — Pure stage law. CHAIN-INACCESSIBLE if the projection is short of
- `root_order()`
- `ply_seeds(root_index, t, w)`
- `walk_chain(model, tok, dev, root_cur, root_index)` — One donor's verified chain from root_cur under the frozen law.
- `first_divergence(edges_a, edges_b, l_pair)` — Smallest 1-based ply t <= l_pair with norm(state_A[t]) != norm(state_B[t]); None if none.
- `project(chains, n_rows)` — Chain-dose projection: retained (root, L_pair) pairs in order; append
- `readouts(chains, taken, libs)`
- `main()`

### scratch/crossfoster_chain_determinism_probe.py
CHAIN-DESK determinism probe (receipted form of the 2026-09-13 /tmp probe): samples 8 texts from donor A on 30 probe roots (band 8,950,000; sample seeds 7,950,000 + 1000 * i + b) with llmopt.lab.gate.sample_wave_lp on the default device, twice within the process, and appends one row {digest, within_process_ mismatch, pid, device} to logs/crossfoster1/chain_determinism_probe.jsonl. Run it twice: two rows with equal digests = cross-process bit-exactness of the sampler's texts. Usage: .venv/bin/python scratch/crossfoster_chain_determinism_probe.py

- `main()`

### scratch/crossfoster_donor.py
VERIFIED-ENDOGENOUS-DATA-CROSSFOSTER-1, donor-library stage (PRE-REG VERIFIED-ENDOGENOUS-DATA-CROSSFOSTER-1-DONOR). Zero training. Builds the two matched donor libraries D_A = G(W_A) and D_B = G(W_B) from the two function-matched seed-2 specimens of WRITER-TRAJECTORY-CENSUS-0:   A = forward OneCycle final, checkpoints/gallery19m_phase_s2.pt   B = backward OneCycle final, checkpoints/gallery19m_backsched_s2.pt (both from the seed-2 W_0; state digests asserted against logs/writertraj0/census.json; the census receipts are the shared-W_0 and function-band evidence and are re-read, never recomputed, here).

- `adjudicate_size(retained)`
- `adjudicate(retained, overlap_rows, n_rows)` — Pure stage law: DONOR-INACCESSIBLE if fewer than N_RETAIN roots are
- `sha256_file(p)`
- `root_order()` — Fixed order in which EVERY prefix carries the population's level
- `load_donor(name, tok, dev)`
- `generate_for_root(model, tok, dev, cur, root_index)` — All distinct PASS candidates of one donor for one root, in sampling
- `teacher_forced_ce(model, tok, rows, dev)` — Mean CE over eligible label positions of the trainer's encoding of
- `main()`

### scratch/crystal_recreate_test.py
Provenance falsification test for docs/assets/neurons-19m.png's RIGHT panel (Artin's ask 2026-08-08): recreate it two ways and let the pixels decide.

- `lora_delta(p)`

### scratch/d2_verify.py
d2 endpoint verification (amendment 2026-07-28): are the fp64- masters and exact-dd arms' endpoints WEIGHT-identical, or only count/outcome-identical as booked? Three reads: (1) element-wise state_dict equality; (2) deployed ternary sign-map (flip-SET) equality; (3) calib_probe fingerprints on both. Runs on the 3080 (checkpoints live there); CPU-safe.

- `tern_sign(w)`

### scratch/desert_v2.py
Desert test v2 — cross-grammar composition probe (union eq coefficient iv).

- `sample_step(cur, temp=0.7)`
- `verify(cur, pred, q)`

### scratch/detbwd_diet.py
Deterministic mini-crystal birth on the REAL MATH DIET (queued by Artin 2026-08-01 pre-compact): the multi-block integer model (detbwd_mb anatomy, V=40 = MathTokenizer vocab) trained with true next-token CE on gen-4 diet windows — the bridge from random-target demos to the actual curriculum.

- `draw_windows()` — First NWIN strictly-encodable diet rows with >= T+1 tokens,
- `main()`

### scratch/detbwd_gravmoe.py
Deterministic gravmoe pair (spec 2026-08-01-deterministic- gravmoe): the mb bridge model with each Body's FFN split into E=4 experts behind an integer switch_top1 router (multiplicative top_p gate, fx3 convention), plus an integer gravity relaxation every K optimizer steps. All arms share seed/init/windows; the only variable is lambda = LN/LD.

- `class MoBody` (fwd, bwd)
- `_require_sha(label, observed, expected)`
- `assert_gate_diet_sha(path)`
- `assert_gate_row_shas(ids)`
- `find_split(full, mark)` — Index just past the LAST 'Step: ' marker, or None.
- `answer_region(full, mark, terminator_ids)` — Return (first answer token, first newline/EOS token).
- `token_accuracy_counts(generated, full, region)`
- `assert_disjoint_prompts(ids, splits, cut)`
- `loss_dlogits(pp, tgt, eye, boost, region=None)`
- `loss_proxy(pp, tgt, region=None)`
- `draw_complete(n, diet_path=None)` — First n diet rows whose FULL text fits T+1 tokens (padded
- `_fork_call(worker, args, timeout)`
- `_sympy_worker(sender, a, b)`
- `sympy_assess(a, b, timeout=10)`
- `sympy_equiv(a, b, timeout=10)`
- `gate(m, ids, truths, tok, tab, label)` — Free-run validity gate: prefix through 'Step: ', greedy
- `class GMB` (param_items, bwd)
- `relax(wide)` — The gravity event, per spec: per body, kinds order, mean
- `agreement(m, wins, tab)` — Pairwise % of probe tokens where expert outputs agree:
- `twin_fp64(m, tok, tgt, tops, masks=None)` — fp64 autograd twin. ALL discrete decisions come from the
- `build_model()`
- `run_loss(m, wins, tab, t_exp, regions=None)` — Exact cycle-mean loss over the 8 windows (no training).
- `main()`

### scratch/detbwd_mb.py
Deterministic-birth MULTI-BLOCK reference (queued 2026-08-01): N transformer bodies chained by dx0 + embedding and TIED head at the ends — the full mini-LM anatomy, all int64, at the R2b contract (SHIFT=12 default here, GBOOST=256, PQ, ACT_CLAMP, constant lr 1/1000).

- `class Body` (fwd, bwd)
- `class MB` (param_items, fwd, bwd)
- `twin_fp64(m, tok, tgt)`
- `main()`

### scratch/detbwd_plateau.py
PLATEAU-BREAK driver (LOCKSTEP Leg A rung 3, spec 2026-08-06-3080-lockstep-window.md; design pass 2026-08-07).


### scratch/detbwd_r1.py
Deterministic-birth R1a (pre-reg 2026-07-31 night): integer FFN forward + BACKWARD, the first training-side rung.

- `rdiv(x, d)` — Round-half-away integer divide (pack_decode convention).
- `build_tables()`
- `lut(t, xq, hi_pos)` — Table lookup with per-table saturation: beyond +TS the
- `int_mm(a, w)` — [..., K] x [N, K] -> [..., N] in int64 exact (sum-reduce).
- `ffn_fwd(xq, wg, wu, wd, t_silu)`
- `ffn_bwd(dy, xq, wg, wu, wd, cache, t_dsilu)`
- `main()`

### scratch/detbwd_r1b.py
Deterministic-birth R1b (pre-reg 2026-07-31 night): integer ATTENTION forward + backward — softmax via exp table, jacobian in fixed point.

- `build_exp_table()`
- `exp_lut(t, x)` — x <= 0 in Q units; below -TSE -> 0 (exp(-8) < 1/2Q).
- `attn_fwd(xq, wq, wk, wv, wo, t_exp)`
- `attn_bwd(dy, xq, wq, wk, wv, wo, cache)`
- `main()`

### scratch/detbwd_r2_adamw.py
Deterministic-birth R2 (pre-reg 2026-07-31 evening): fixed-point AdamW + a mini end-to-end INTEGER training loop, trajectory-hashed.

- `isqrt(x)` — Exact integer sqrt, elementwise (torch has no int sqrt).
- `isqrt_newton(x)` — Exact floor-sqrt via Newton (fast, deterministic).
- `class IntAdamW` (step)
- `loss_and_grads(xq, tgt, wg, wu, wd, ts, td)`
- `main()`

### scratch/detbwd_r2b.py
Deterministic-birth R2b (pre-reg 2026-08-01 pre-dawn): FULL transformer block trained end-to-end in int64 — adds the three missing integer pieces: rmsnorm backward, rope backward, CE gradient at the head. One block (n1 -> single-head causal attn -> residual -> n2 -> FFN -> residual -> n3 -> head), fixed random next-token targets, IntAdamW at the R3a pin (Q_w = Q<<8, lr 1/1000). Checks: fp64-twin cosines on every param grad (composite, the R1b lesson), rerun determinism sha, falling loss, trajectory sha for the cross-device/cross-lab legs. Usage: python scratch/detbwd_r2b.py

- `rope_tables()`
- `rope_fwd(x, cos, sin)`
- `rope_bwd(dx, cos, sin)`
- `rms_fwd(x, g)`
- `rms_bwd(dy, x, g, isq)`
- `softmax_rows(s, t_exp, scale=None)`
- `softmax_bwd(p, dp, scale=None)`
- `class Block` (fwd, bwd)
- `twin_fp64(blk, x, tgt)` — Smooth fp64 autograd twin; returns grads dict keyed like w.
- `main()`

### scratch/detbwd_r3_qw.py
Deterministic-birth R3a (pre-reg 2026-07-31 late night): pin the wide weight accumulator Q_w. Weights carried at Q_w = Q << SHIFT; rdiv back to Q at the matmul boundary; update applies at Q_w resolution so production-scale lr (1e-3) survives quantization. Usage: python scratch/detbwd_r3_qw.py   (SHIFT sweep in-process)

- `class IntAdamWQw` (step)
- `run(shift)`
- `main()`

### scratch/determinability_census.py
Determinability census (PRE-REG DATA-CEIL rung A, 2026-08-10).

- `enumerate_moves(cur, expr)` — -> [(rule_name, child_sstr)]; axiom bridge (deadline-walled,
- `main()`

### scratch/dfa_act.py
WRITER-DFA-1 ACT observable (PRE-REG L68321 item 6 (vii), S10 of L68543, P3 of L68644): on the frozen 256-row probe batch, teacher-forced, CPU float64, for each block l: H_l = mean over the 6 heads and the unmasked input tokens with position 0 excluded of the entropy (nats) of the explicitly recomputed causal softmax attention row (keys <= t, 1 / sqrt(d_head) scaling, key padding masked); r_l = effective rank of the residual-stream covariance at the block output over the unmasked input tokens (position 0 included): center by the feature mean, C = (1/N) sum (x - mu)(x - mu)^T, lambda = eigvalsh(C) in float64, negative eigenvalues with |lambda| <= 1e-10 lambda_max clamped to 0 (any more negative -> NOT-RESOLVABLE), p = lambda / sum lambda, r = exp(-sum p log p) (0 log 0 = 0); zero mass -> NOT-RESOLVABLE. ACT = (H_0..H_7, r_0..r_7) in R^16; distances are L2. The manual forward is self-checked against the model's own forward in float64 (max abs logit diff recorded, must be <= 1e-8).

- `load_sd(p)`
- `rope(q, k, pos0=0)` — Verbatim formula of build_model's rope (float32 angle table, as the model computes it).
- `block_manual(b, x, m)` — Block.forward with the softmax written out; returns (x_out, entropy (B, H, T)).
- `effective_rank(n, sx, sxx)`
- `act_vector(sd, tok, rows, n_chunks=None)`
- `dist(u, v)`
- `main()`

### scratch/dfa_align.py
WRITER-DFA-1 alignment diagnostic (PRE-REG L68321 item 3, S4 / S9 of L68543, P2 of L68644): for the DFA arm at each of its 17 snapshots (and the control arm alongside, descriptively, with the DFA arm's feedback matrices), on the frozen 256-row probe batch, CPU float64: delta^DFA_l = B_l e and delta^BP_l = dL / dx_{l+1} (torch.autograd.grad, read-only). Eligible entries = probe positions carrying a label (label != -100); masked positions are excluded. Registered number = cosine of the two flattened eligible-entry vectors per block, accumulated over 32-row chunks as exact dot products and squared norms; zero norm of either -> NOT-RESOLVABLE (null), no epsilon. The true gradient never updates any arm. Writes logs/writerdfa1/align.json (refuses to overwrite). SMOKE=1: the newest smoke DFA birth, 2 chunks, appends kind=align to logs/writerdfa1/smoke.jsonl.

- `load_sd(p)`
- `align_snapshot(sd, Bs, tok, rows, n_chunks=None)`
- `main()`

### scratch/dfa_credit.py
WRITER-DFA-1 credit machinery (PRE-REG RESULTS L68321, sealed by AMENDMENT -SEAL L68543 and AMENDMENT -PRECISION L68644). Shared by the birth driver (scratch/birth19m_dfa.py), the writer-integrity smoke (scratch/dfa_leakage_smoke.py) and the offline diagnostics (scratch/dfa_align.py). Zero side effects at import.

- `build_feedback(s, d=D_MODEL, n_out=N_OUT, n_blocks=N_BLOCKS, seed_base=FEEDBACK_SEED_BASE)` — Eight fixed feedback matrices (CPU float32), U(-1, 1) * s / sqrt(n_out).
- `feedback_digest(Bs)`
- `causal_mask(ids, attn_mask)` — The MicroLM.forward mask: causal AND key padding, bool (B, 1, T, T).
- `forward_blocks(model, ids, attn_mask, detach)`
- `ce_loss(logits, labels)`
- `dfa_objective(model, Bs, ids, attn_mask, labels)` — Returns dict(loss, e, deltas, outs, logits, x0, total). Only
- `bp_hidden_errors(model, ids, attn_mask, labels)` — Read-only diagnostic: the true backprop hidden error dL/dx_{l+1} at
- `block_params(model, l)`
- `forward_hybrid(model, ids, attn_mask, k_bp)` — Blocks 0..7-k_bp: every block input after x_0 detached (DFA law).
- `hybrid_objective(model, Bs, ids, attn_mask, labels, k_bp)` — total = L + sum_{l < 8-k_bp} <B_l e, x_{l+1}>; total.backward() gives
- `freeze_lower(model, k_bp)` — Zero-credit control: blocks 0..7-k_bp and emb frozen at W_0

### scratch/dfa_depthclass.py
WRITER-DFA-1 depth x module-class census (PRE-REG L68321 item 6 (viii), B2 of L68543, P4 of L68644: MANDATORY conditional on FUNCTION-BAND pass). For the DFA and the control specimen: the 8 x 5 table D_{l,c} = gate(full) - gate(blocks.{l}.{c}.weight reverted to W_0) over c in {qkv, o, gate, up, down}, 40 gates per specimen, 80 gates, rows appended to logs/writerdfa1/gates.jsonl (op=revert_cell), the table to logs/writerdfa1/depthclass.json (refuses to overwrite). Descriptive: no cell bar, no cell selection. Requires depend.json with band_pass.

- `main()`

### scratch/dfa_harm_desk.py
DFA-LOWER-HARM-DESK-0 transplants (zero training). For each k in {1, 2, 4} on the CREDIT-ANCHOR-FRONTIER-1 seed-23 specimens (VERDICT RESULTS L69409): H = the lr 3e-4 hybrid final (blocks 0..7-k DFA-trained, top k + norm / head BP; gate 0), Z = the same-seed zero-credit control final (emb + blocks 0..7-k frozen at W_0, top k + norm / head BP; gate 28 / 55 / 62), W_0 = the shared seed-23 init (step_00000.pt, digest-checked on both arms). Exact boundary partition of the frontier: LOWER = emb.weight + every tensor of blocks 0..7-k; TOP = blocks 8-k..7 + norm.g + head.weight.   T1  ZERO-TOP <- HYBRID-LOWER : TOP from Z, LOWER from H   T2  HYBRID-TOP <- W0-LOWER   : TOP from H, LOWER from W_0 (= Z's lower, asserted) Each transplant is gated once with llmopt.lab.gate.gate_eval on mps (the standard 120). Endpoints (H full = 0, Z full = 28 / 55 / 62) are fixed observations from qual.jsonl and are not re-gated. Readings registered: COLLAPSE iff T1 gate < 24; RESCUE iff T2 gate > 0. Rows stream to logs/dfaharm0/gates.jsonl, table to logs/dfaharm0/harm.json (refuses to overwrite). SMOKE=1: the seed-11 smoke arms (hybrid k = 2 and zero k = 2, 300 steps) at the 8-prompt proxy tier, receipts logs/dfaharm0/smoke.jsonl.

- `load(p)`
- `lower_keys(k)`
- `transplant(top_sd, lower_sd, k)`
- `main()`

### scratch/dfa_leakage_smoke.py
WRITER-DFA-1 writer-integrity smoke (AMENDMENT -PRECISION L68644 P1): mechanical gradient-leakage invariants of the DFA credit path and BP-mode parity of the driver against the stock training step, on a deterministic CPU float32 fixture (torch.manual_seed(11) model, the first four rows of the frozen probe batch for the invariants; the first stock batch of epoch 0 for the one-step parity). Frozen tolerance TOL = 1e-7 (max abs diff) for the head / norm gradient check and the parity checks; everything else is bit-exact (torch.equal). Any failure is an implementation BLOCKER. Writes logs/writerdfa1/leakage.json (refuses to overwrite) and exits non-zero on any failed invariant.

- `ok(name, cond, **info)`
- `fixture_model(tok)`
- `maxdiff(a, b)`
- `main()`

### scratch/dfa_postmortem.py
WHY-DFA-FAILED-DESCRIPTIVE-0: zero-training postmortem of the four WRITER-DFA-1 qualification arms (seed 21, checkpoints/writerdfa1/qual_*; VERDICT WRITER-DFA-1 RESULTS L68802). CPU, frozen 256-row probe (logs/writerdfa1/probe.json), existing snapshots only. For every cell, every saved snapshot and every block:

- `update_norms(sd, w0)`
- `main()`

### scratch/dfa_probe.py
WRITER-DFA-1 frozen probe batch (AMENDMENT -SEAL S8, -PRECISION P5e): 256 rows drawn by random.Random("writerdfa1-probe") from the length-sorted encoded D2-excised stock diet (C.encode_with_levels(C.load_excised_rows(), tok)); row ids = indices into that list. logs/writerdfa1/probe.json records the row ids, the sha256 of the JSON token lists, the diet size and the commit; it is committed before any qualification birth and every consumer (leakage smoke, ACT, alignment) re-derives the rows and asserts the digest.

- `probe_rows(tok=None, assert_digest=True)` — Returns (row_ids, token_lists, digest). Asserts against probe.json when it exists.
- `probe_tensors(rows, tok, device='cpu')` — Padded ids / mask exactly as the training loop builds them.
- `main()`

### scratch/dfa_prune.py
WRITER-DFA-1 qualification-set disposition (AMENDMENT CREDIT-ANCHOR- FRONTIER-1-PRECISION L69223 F5, Artin GO 2026-09-09): one final digest inventory of every file under checkpoints/writerdfa1/ against the birth receipts in logs/writerdfa1/qual.jsonl (file sha256 and canonical state digest re-read), written to logs/writerdfa1/prune_inventory.json (refuses to overwrite), then removal of every snapshot except step_00000.pt, step_00463.pt, final.pt and feedback.pt per arm. Receipts are untouched. Any digest mismatch aborts before anything is removed.

- `main()`

### scratch/dfa_qualgate.py
WRITER-DFA-1 qualification gates and the frozen selection (PRE-REG L68321 item 4, S5 of L68543, P5f of L68644). Reads the four QUAL birth rows in logs/writerdfa1/qual.jsonl, gates every cell that finished training (final.pt) with llmopt.lab.gate.gate_eval on mps (the standard 120), appends kind=gate rows to qual.jsonl, and writes logs/writerdfa1/qual_selection.json (refuses to overwrite): a cell is STABLE iff it finished with a finite loss and its final gate > 0; selection = the highest stable final gate, ties broken by lr 3e-4 before 1e-4, then s = 1, 0.25, 4; no stable cell -> selected null, stop = "DFA-UNSTABLE". Nothing about seed 2 is read here.

- `main()`

### scratch/dfa_trajcensus.py
WRITER-DFA-1 trajectory census (PRE-REG L68321 item 6 (i)-(ii), bar T-1 with the literal thresholds of L68543 B5): DFA v CTRL (shared W_0 = seed 2, asserted from both step_00000.pt files and the seed regeneration) at the 17 snapshots under the frozen tensor law of WRITER-TRAJECTORY-CENSUS-0 (scratch/writertraj_census.py pair_census, imported, not re-implemented): cumulative cosine C, relative divergence R, velocity cosine V, per set. T-1 fires iff C_final < 0.7771 AND R_final > 0.6677. Writes logs/writerdfa1/census.json (refuses to overwrite). Zero gates.

- `main()`

### scratch/dfa_verify.py
Independent verifier for WRITER-DFA-1 (pre-reg RESULTS L68321, sealed L68543 / L68644). Shares no computation with the instruments: its own literal tensor law, flatten / cosine / divergence, W_0 regeneration, feedback regeneration, bar evaluation against the literal thresholds. Checks, from the files: the two discovery birth receipts (17 snapshot file shas and state digests re-read, final == step_15420, shared W_0 == seed-2 regeneration, stream digests == the pinned stock digests, launch commit == code_commit and clean tree, feedback matrices regenerated from the seed law with the frozen s and digest-matched, the DFA (s, lr) == the frozen qualification selection, control lr 3e-4); the qualification receipts (four births, gate dicts, the selection law re-applied); census.json (C and R at 15,420 recomputed, T-1); gates.jsonl (dicts sum, five levels, unique labels, provenance, band recomputed, dependence profiles and distances, swap losses and median, DEP-DEPTH / DEP-CLASS / COMPAT against 9.85 / 10.34 / -7, one revert and one swap reconstructed by digest); depthclass.json when present (80 rows, cells recomputed, one cell reconstructed); act.json (distance and ACT-1 recomputed against act_envelope.json, self-checks, digests); align.json (digests, feedback digest, cosines in [-1, 1]). Writes logs/writerdfa1/verify_receipt.json (refuses to overwrite).

- `chk(c, m)`
- `close(a, b, tol=1e-09)`
- `digest(sd)`
- `sha(p)`
- `load(p)`
- `regen(seed)`
- `feedback(s)`
- `keys_law()`
- `flat(sd, keys)`
- `main()`

### scratch/distortion_collapse.py
THE DISTORTION COLLAPSE (pre-reg 2026-07-29 eve): one curve for the quantization axis. For every logged snap cell, recompute the induced normalized distortion x = param-weighted mean of (W - Wq)^2 / sigma_t^2 over ALL params (unsnapped tensors contribute 0), and pair with the BOOKED solves (y = solves / control). Claim: y = f(x), geometry/location/width-blind, knee at x ~ (0.5-1.0 sigma)^2 / 12 = 0.02-0.08. Desk only, no gates. Solves below are transcribed from logs/ (snap_alloc*.log, polar_snap*.log, snap_q*_gate.log). __main__-guarded.

- `load(p)`
- `rat_snap(w, qm)`
- `x_of(sd, snapped)`
- `polar_q(W, mstep, na)`
- `uni_q(W, u)`
- `main()`

### scratch/dual_probe.py
Dual-crystal probe: math gate + physics probe on ONE vocab-41 model (the blackboard monolith control). Usage: dual_probe.py <ckpt>

- `_equiv(q, pred, gold)`
- `equiv(pred, gold, deadline=10)`

### scratch/duo_mine.py
Duo miner (overnight flywheel): duo wave over a fresh band (spec 2026-07-22-duo-substrate, exp 1): per ply, B/2 samples from TERNARY + B/2 from CHAMPION (budget-matched vs a single model's B), merged and oracle-verified. Same 200-probe rarity battery as gate_rarity.py (same seeds, same census).

- `skeleton(e: str) -> str`
- `binof(n)`

### scratch/duo_wave.py
Duo-substrate mixed wave (spec 2026-07-22-duo-substrate, exp 1): per ply, B/2 samples from TERNARY + B/2 from CHAMPION (budget-matched vs a single model's B), merged and oracle-verified. Same 200-probe rarity battery as gate_rarity.py (same seeds, same census).

- `skeleton(e: str) -> str`
- `binof(n)`

### scratch/e2_logit_check.py
E2 closure (relay -28-5 loop): reproduce axiom's pinned 20-prompt battery logits with torch fp32 on the house scorer. Asserts (1) their token ids decode to their meta text via the house tokenizer (tokenization parity), (2) final-position logits agree within 1e-4 elementwise. PASS arms E3.


### scratch/e3_battery.py
E3 battery (axiom GO 2026-07-29, 50 rows): exact-mode paired GREEDY gate. House side: 50 fresh gate-style prompts (seed band disjoint from battery20 and the GATE band), fp32 eager greedy continuations (<=64 tokens, stop at eos) from the S2 scorer. Axiom decodes the same prompts in exact mode and diffs token- identically. Emits data/e3_battery50{,_meta.jsonl,_greedy.txt} + sha256 pins.


### scratch/emission_wall_pair.py
Rung-1 bar (iii), in-diet form: does prefix move the operand-complexity emission wall? (spec 2026-07-25-native-transformer; poly_chain5 psub/padd rows are OUT-OF-DIET for gen-4 twins — bridge law + naked-forms lesson — so the wall is read on generator-drawn in-language states instead.)

- `load(ckpt)`
- `greedy(model, ids, max_new=160)`
- `main()`

### scratch/engine_scale_export.py
ENGINE-SCALE-1 per-cell export (PRE-REG 2026-08-07, RESULTS L22317).

- `export_one(out_path: str) -> None` — Child: env already carries NBLK/FFN/NWIN; emit one .bin and
- `main() -> None`

### scratch/ex1_swap.py
EX-ANAT-1 swap builder (IDENTITY battery rung 1, spec 2026-08-06-identity-battery.md, frozen design a-d; Artin GO).

- `_assert_lens_env_clean()`
- `recall(kset)`
- `setcov(kset, ref)`
- `main()`

### scratch/ex2_build.py
EX-ANAT-2 one-sided arm builder v2 (IDENTITY battery rung 2, sharpened by VERDICT EX-ANAT-1B; Artin GO, Mac).

- `_assert_lens_env_clean()`
- `recall(kset)`
- `setcov(kset, ref)`
- `ranked(pool, l, is_v, vonly)`
- `main()`

### scratch/ex3_build.py
EX-ANAT-3 subject builder (provenance repair, 2026-08-07 review: the cited keep-sets were built by inline heredocs — this commits the exact recipe; BYTE-IDENTITY against the existing cited artifacts is asserted before this file may serve as their provenance).

- `_assert_lens_env_clean()`
- `invariants(counts, vonly)`
- `emit(name, obj)`
- `main()`

### scratch/ex4_build.py
EX4-UNIF subject builder (PRE-REG EX4-UNIF, RESULTS L23592; ex3_build.py is results-cited/frozen — imported, never edited).

- `del_set(deleted)`
- `report(name, deleted)`
- `main()`

### scratch/ex4_mask_census.py
EX4 mask-composition census (desk, observation-only, zero GPU).

- `deleted_slots(keepset)`
- `main()`

### scratch/ex5_build.py
EX5-LAYERMATCH subject builder (the missing control cell after EX4-UNIF: fixed layer profile, rank-unrestricted identity).

- `rank_family(j)`
- `layer_family(j)`
- `main()`

### scratch/ex5_manifest.py
EX5 mask manifest (desk): the committed identity record for the six EX5 deletion masks, so the prereg's operands consume a COMMITTED artifact rather than ephemeral gitignored checkpoint files.

- `sha(p)`
- `deleted_slots(path)`
- `main()`

### scratch/ex5_observe.py
EX5-LAYERMATCH-0 observations builder: derives every registered measurement from the streamed receipts (logs/ex5/qual.jsonl + logs/ex5/ex5.jsonl) and writes the observations document the machine adjudicator consumes. All definitions are the pre-reg's: Delta_m = sum over seeds 4001/5002/6003 of (gate_m - gate_full128); a mask CLEARS +21 when Delta >= 21 AND per-seed deltas same-sign 3/3.

- `main()`

### scratch/ex5_traj_census.py
EX5 carrier TRAJ anatomy census (desk, observation-only, hypothesis generation ONLY — outcome-conditioned desk findings gate nothing and register nothing; GPT-seat feature list, house freeze).

- `mask_slots(name)`
- `main()`

### scratch/ex5_traj_rider.py
EX5-TRAJ-ANATOMY-0 prompt-normalized rider (desk, zero-cost, frozen by the commit carrying this file before any value is read).

- `mask_slots(name)`
- `main()`

### scratch/ex5_traj_rider2.py
EX5 TRAJ rider v2 — prompt_tail-corrected (desk, frozen by this commit before any value is read; hypothesis generation only).

- `mask_slots(name)`
- `main()`

### scratch/ex6_observe.py
EX6-PHASE-0 observations builder: derives every registered measurement from logs/ex6/qual.jsonl (v2 rows) + logs/ex6/ex6.jsonl for the machine adjudicator. Delta_mode = sum over seeds 7001/8002/9003 of (gate_mode - gate_none), per the pre-reg.

- `main()`

### scratch/ex6_phase.py
EX6-PHASE-0 driver: phase-scoped named-80 deletion (PRE-REG EX6-PHASE-0 in docs/RESULTS.md; machine copy docs/preregs/ex6-phase-0.json). The frozen moe_gt1_arm2 machinery is imported, never edited; the ONLY new instrument code is the phase-scoped router patch below.

- `instrument_phase(model, keep, mode)`
- `main()`

### scratch/ex6b43_decomp.py
EX6-B43 decomposition census (the NEXT INSTRUMENT of OBSERVATION EX6-B43-CONTROL-DESK-0): the full local counterfactual of the B43 mask, computed inside ONE outcome-blind native execution per problem.

- `instrument(model, keep)`
- `main()`

### scratch/ex6b43_idcensus.py
EX6-B43 identity census (registered observable (a) of VERDICT EX6-DEPTH-1): WHICH outside-keepset expert(s) does the B43 router natively select at z1 — and what replacement enters under the mask?

- `instrument(model, keep)`
- `main()`

### scratch/ex6b43_knife.py
EX6-B43-KNIFE-0 driver (frozen pre-launch): exact activation-component knife at (block-position 43, z1) per PRE-REG EX6-B43-KNIFE-0 — is the deletion vector d_del sufficient and necessary for the B43 +20?

- `instrument(model, keep, arm, hnorm_sink=None)` — Frozen ex6depth1 gate math on every call (float32 zeros/mask
- `census_verdict(census, n_moe, arm)` — Temporal law per module AND knife flags exactly (z1, bp43)
- `run_arm(model, tok, problems, keep, seed, arm, log_path, sealed_stdout=None)`
- `main()`

### scratch/ex6depth.py
EX6-DEPTH-0 driver (frozen pre-launch): z1 depth-band masks per PRE-REG EX6-DEPTH-0 — where along the 48 MoE layers does z1-routing healing live?

- `pred_for(arm)` — (phase, band_pos) -> masked. band_pos = order of appearance
- `instrument(model, keep, pred)` — Frozen ex6temporal wrapped-gate math; mask decision =
- `census_verdict(census, n_moe, arm)` — Temporal law per module AND masked flags match the arm's
- `run_arm(model, tok, problems, keep, seed, arm, log_path, sealed_stdout=None, log_demand=False)`
- `main()`

### scratch/ex6depth1.py
EX6-DEPTH-1 driver (frozen pre-launch): z1 single-block masks per PRE-REG EX6-DEPTH-1 — does the late band's +19 localize to the routing decisions at blocks 43 and 46?

- `pred_for(arm)` — (phase, band_pos) -> masked. band_pos = order of appearance
- `instrument(model, keep, pred)` — Frozen ex6temporal wrapped-gate math; mask decision =
- `census_verdict(census, n_moe, arm)` — Temporal law per module AND masked flags match the arm's
- `run_arm(model, tok, problems, keep, seed, arm, log_path, sealed_stdout=None, log_demand=False)`
- `main()`

### scratch/ex6loc.py
EX6-LOC-0 driver (frozen pre-launch): native-path localization 2x2 per PRE-REG EX6-LOC-0 — which physical component of the EX6-PROMPT mask carries the +47 crest.

- `main()`

### scratch/ex6loc_rider.py
EX6-LOC-0 rescue-typology rider (desk, frozen pre-read of the typology): per-level mechanism split of the booked factorial from the existing perprob stream — no new inference.

- `main()`

### scratch/ex6med.py
EX6-MED-0 driver (frozen pre-launch): 2x2 mediation factorial per PRE-REG EX6-MED-0 (docs/RESULTS.md) — prompt-state {NONE, PROMPT-masked} x forced first token {z_NONE, z_PROMPT} on the frozen EX6 stack (scratch/moe_gt1_arm2.py gate, seeds 7001/8002/9003, named-80 keepset).

- `instrument(model, keep, pred)` — Frozen ex6_phase wrapped-gate math, mask decision = pred(phase).
- `prompt_text(tok, p)`
- `cap_pass(model, tok, keep, START)`
- `gen_forced(model, tok, text, forced)` — Forced launch: prompt ids + forced ids as one prompt, decode
- `cells_pass(model, tok, keep, START)`
- `main()`

### scratch/ex6med2.py
EX6-MED-0 run-2 cells driver (frozen pre-launch): the registered stepwise-decode fallback after run 1's qualification failure (AMENDMENT EX6-MED-0-QUALFAIL — the appended-position batch seam broke token identity on 12/240 diagonals).

- `eos_set(tok)`
- `stepwise(model, tok, ids, forced, budget)` — Batch prompt through a prompt cache, feed `forced` as a true
- `native_ids(model, tok, keep, text, S, budget)`
- `main()`

### scratch/ex6med_idaudit.py
EX6-MED-0 exact-token-ID diagonal audit (frozen pre-treatment- read; run AFTER the cells run completes and BEFORE any treatment value is opened — it regenerates, it reads no cells.jsonl rows).

- `main()`

### scratch/ex6med_idaudit2.py
EX6-MED-0 exact-token-ID diagonal audit v2 (frozen pre- treatment-read; supersedes the unrun v1, scratch/ex6med_idaudit.py, which compared only the min-length prefix and would pass an equal-prefix / different-length pair; v1 stays frozen unedited).

- `main()`

### scratch/ex6temporal.py
EX6-TEMPORAL-0 driver (frozen pre-launch): isolated temporal masks z1 v z2 v z3 per PRE-REG EX6-TEMPORAL-0 — is the launch step a special locus, or the first point on an early-token sensitivity curve?

- `instrument(model, keep, pred)` — Frozen ex6_phase wrapped-gate math; mask decision = pred(phase),
- `census_verdict(census, n_moe)` — 48/48 modules: prompt-batch reset then z1, z2, z3 in order.
- `run_arm(model, tok, problems, keep, seed, arm, log_path, sealed_stdout=None)`
- `main()`

### scratch/exact1_small_cells.py
EXACT1-SMALL: d8/d16 ladder+anchor cells on axiom's ENGINE-EXACT-1.

- `put_tensor(b, name, v)`
- `make_tables(T, DH, **_)` — Fixture-style synthetic tables (identity rope, silu/exp ramps)
- `make_init(T, D, DH, F, V, seed_str)` — 11 KEYS tensors at shipped Q9 scale, then x [T,D], then tgt
- `run_arm(name, obj, steps, budget)`

### scratch/exact_twin_d56.py
d56 exact twin (pre-reg 2026-07-29 night): snap EVERY floating tensor (incl. emb, head, 1D norm gains) to best-rational Q<=16, gate, and report per-tensor-class snap error in sigma units (blockwise-rule diagnostic). Desk, MPS.

- `snap(w, q_max)`

### scratch/exchange_test.py
THE EXCHANGE TEST (pre-registered 2026-07-23): train the v4 organism on axiom's engine-farmed chains at OUR stuck states, re-probe the SAME fixed seeds (55_000_000, cuda — device law), must beat 2/12. v4 measured self-practice at +1/12 (no gradient at true walls); the exchange supplies exactly the missing gradient. 10/12 walls have chains; ceiling = 12/12, bar = >=3/12, headline read = how many of the 10 taught walls flip.

- `ternary(w)`
- `class TLin` (forward)
- `try_state(cur0, seed0, plies=8)`
- `probe(tag)`

### scratch/export_axnn.py
E2: export a MicroLM crystal to AXNN v1.1 (proposed extension: cfg ffn="swiglu" + fused-qkv + rmsnorm-no-bias + rope + SEPARATE (untied) head — every convention DECLARED per the AXNN doctrine).


### scratch/export_mb_ref.py
Export the multi-block deterministic-birth reference for axiom's leg: init bytes (all params in param_items order, then tok, then tgt; int64 LE) + milestone trajectory digests at the R2b contract grown by n_blocks (SHIFT=12, GBOOST=256, constant lr 1/1000, 1000 steps, NBLK=2, seed 17). Artifacts land in scratch/detbwd_mb_ref/ (committed — small). Usage: .venv/bin/python scratch/export_mb_ref.py

- `main()`

### scratch/export_r2b_ref.py
Export the R2b full-birth reference for axiom's C++ leg (relay 2026-08-01-0): init bytes in seed-17 draw order + the reference trajectory digests at the amended contract (SHIFT=12, constant lr 1/1000, 1000 steps). Artifacts land in scratch/detbwd_r2b_ref/ (committed — small). Usage: python scratch/export_r2b_ref.py

- `main()`

### scratch/farm_arith.py
BASICS-DIET-1 farm: the one-ply ARITHMETIC shard (pre-reg RESULTS 2026-08-15, L30355). Sibling of the frozen scripts/farm_algebra.py — never an edit to it.

- `gen(family, i)` — One row: (cur, nxt, level, think). Exact by construction.
- `main()`

### scratch/farm_atoms.py
ATOM-DIET-1 farm (pre-reg RESULTS 2026-08-14): rule-tagged atom shard — engine one-ply solves, one indivisible verified rewrite per row. Self-contained forked worker (the solve_isolated timebox law; expert_iter_steps stays frozen): make_integrate(level, seed), engine solve budget 200, keep only true one-ply solves (len(history) == 1) with cur AND nxt in-language (tokenizer roundtrip). Guards at farm time: D2 gate-band exclusion on norm(cur)/norm(nxt), corpus-cur dedup against the excised stock diet (no new one-to-many ambiguity), (cur, nxt) dedup within the shard. Rows stream incrementally to data/micromodel_atoms_shard0.jsonl; rule-tag distribution printed.

- `_worker(level: int, seed: int, q) -> None`
- `main() -> None`

### scratch/farm_atoms_axiom.py
ATOM-DOSE-LADDER-1 farm (pre-reg RESULTS 2026-08-14): rule-tagged one-ply atoms emitted by the AXIOM engine (axiom-first law; the sympy farmer scratch/farm_atoms.py is frozen evidence and this is its bridge-native successor, not a fork of it). Seed band 72M — band 71M is SPENT by the frozen shard0.

- `_worker(level: int, seed: int, q) -> None`
- `main() -> None`

### scratch/farm_dist_rows.py
Distribution rows (spec 2026-07-28 rung 3): for each diet cur, enumerate the engine's verified-valid moves (successors: sympy- verified, non-identity by construction), weight by MarkovPrior (rule-name unigram, @site stripped, unseen = 0.5*median — the proposer's own convention), emit ALL of them as weighted rows. Rows STREAM out incrementally (the killed-worker doctrine). sympify here runs on farm-certified diet strings, not model text.

- `enumerate_moves(cur, expr)` — -> [(rule_name, child_sstr)]; axiom bridge (deadline-walled,

### scratch/farm_xterm.py
XTERM-DIET-1 farm: the cross-term-decomposed expand shard (pre-reg RESULTS 2026-08-16, L30565). Sibling of the frozen scratch/farm_arith.py — never an edit to it.

- `_parts(rng)`
- `_inter(a, b, c, d)` — Intermediate text: ends evaluated, cross term literal.
- `gen(family, i)` — One row: (cur, nxt, level, think). Exact by construction.
- `main()`

### scratch/farmer_probe.py
FARMER PROBE (pre-reg 2026-07-29: escalation-engine cell 6, Artin's reverse-self-learner riff). A full-reverse d64 birth (sym_birth REV=2, SKIP_GATE) plays farmer: sample predecessor candidates for NOVEL band expressions (gate-band + 50k offset, disjoint from the gate), verify each by FORWARD rule application (fork-boxed verify_wave: cand -> seed must be a valid step), and score verified-distinct-NOVEL yield per 1000 samples + wall time. Novel = candidate absent from the entire gen-4 corpus (cur+nxt). Usage: CKPT=checkpoints/sym_birth_dense_revfarm_ema.pt        .venv/bin/python scratch/farmer_probe.py


### scratch/fb_gate.py
FROZEN-BACKBONE-1 post-hoc gates and the replication law (PRE-REG FROZEN-BACKBONE-1). Reads logs/frozenbb1/births.jsonl (six FB birth rows: FULL and FROZEN at seeds 24, 25, 26), gates every final with llmopt.lab.gate.gate_eval on mps (the standard 120), appends kind=gate rows, computes delta_s = gate_FROZEN_s - gate_FULL_s per seed and writes logs/frozenbb1/replication.json (refuses to overwrite): CONTROL-ADEQUATE precondition (AMENDMENT FROZEN-BACKBONE-1-CONTROL- ADEQUATE): every FULL arm must finish finite and gate >= 24 (the house floor). If any FULL gate is below 24 the verdict is NOT-RESOLVABLE-CONTROL: gates and deltas are reported descriptively and REPLICATES / KILLED is not scored. Otherwise the sealed law applies unchanged: REPLICATES iff delta_s >= -7 on all three pairs, KILLED iff any delta_s < -7. Individual gates, deltas and the mean are booked descriptively; no averaging rescues a failed pair. adjudicate() is the pure form of the law (unit-tested in tests/test_fb_control_adequate.py). Also the frozen ACT vector (scratch/dfa_act.py act_vector) on the six finals, descriptive.

- `adjudicate(pair_gates)` — pair_gates: {seed: (gate_full, gate_frozen)} for the three seeds.
- `main()`

### scratch/fb_prune.py
FROZEN-BACKBONE-1 artifact disposition (AMENDMENT SYNTHETIC-GRADIENT- WRITER-1-ARENA fold 7, Artin direction 2026-09-10, after OBSERVATION SG-PREDICTOR-AUDIT-0 is booked and receipt-complete): digest inventory of every file under checkpoints/frozenbb1/ against logs/frozenbb1/births.jsonl (file sha256 and canonical state digest re-read), written to logs/frozenbb1/prune_inventory.json (refuses to overwrite); then keep, per arm, step_00463.pt and final.pt, plus one W_0 anchor per seed (step_00000.pt of the FULL arm; the FROZEN arm's step_00000 is the same W_0 by the pair assertion of fb_gate.py and is removed); remove every other snapshot. Any digest mismatch aborts before anything is removed. Usage: .venv/bin/python scratch/fb_prune.py

- `main()`

### scratch/fig_magic_scatter.py
Gallery: magic-estimator held-out scatter (predicted vs measured).

- `class Estimator` (forward)
- `spearman(a, b)`
- `main(out: Path) -> None`

### scratch/first_moment_erasure.py
FIRST-MOMENT-ERASURE-1 instrument (PRE-REG RESULTS L74943): selective first-moment erasure on the reproducible stock-OneCycle writer A ALONE, at the validated A@7200 arena, against the PINNED Stage-0 A control of OPTIMIZER-MEMORY-ABLATION-1 (VERDICT -STAGE-0 L74856). Not a rescue or completion of OMA1: no writer-B code path, no two-writer adjudication.

- `sha256_file(p)`
- `check_pins(pins=PINS, root='.')` — {path: (expected, actual)} for every mismatch; empty means all pinned sources are byte-identical to the seal.
- `leg_path_sha(module=OMA, symbols=LEG_PATH_SYMBOLS)`
- `locked_sha(lock, rel)`
- `data_file_shas()` — sha256 of every corpus file the trainer's load_rows reads (recorded; the probe digest is the content assertion).
- `assert_provenance(stage0, desk, lock, anchor_sha_on_disk, threads, torch_version, numpy_version)` — Every registered-mode provenance assertion, pure (no state created): the receipt shas against the source literals AND the
- `verify_control(stage0, root=None, horizons=HORIZONS)` — {h: {path, receipt_digest, file_digest, status}} for the pinned C snapshots of writer A, read from the Stage-0 receipt's
- `control_ok(v)`
- `single_writer_label(adj)`
- `mode_treat(tok, enc, starts, info, segs, d, held, rec, stream)`
- `main()`

### scratch/first_moment_erasure_ladder.py
FIRST-MOMENT-ERASURE-LADDER-1 instrument (PRE-REG RESULTS L75312, AMENDMENT -PRE-INSTRUMENT L75568): a perturbation-magnitude ladder on the first moment of writer A at the validated A@7200 arena, run as FIVE fresh continuous CPU-deterministic legs 7201..15420 (the full remaining schedule): the native control C and exp_avg <- (1 - eps) exp_avg for eps in {1e-3, 1e-2, 1e-1, 1}. Writer A only; no writer-B code path.

- `undefined(reason)`
- `apply_eps(opt, eps)` — exp_avg <- (1 - eps) exp_avg on every tensor; eps = 1 and eps = EPS_TWIN go through OMA.apply_arm (Z / E) so the fresh e1 /
- `cosine(a, b)`
- `finite_or_none(x)`
- `horizon_metrics(W0, WC, W, eps_of=None)` — Per-horizon readouts from flats: W0 anchor, WC control, W = {arm: flat} for the four eps arms. Zero-norm law applied;
- `group_shares(dev, segs)`
- `preflight_law(m1, n_pred=N_PRED)` — BAR 1 + directional resolution on the one-step metrics dict (horizon_metrics at h = 1). Returns (ok, detail).
- `regime(mH, preflight_ok)` — BAR 2 at H (first match wins): FORGOTTEN / REGIME-UNRESOLVED / MAGNITUDE-SCALED PERSISTENT / NONLINEAR DIRECTION-SHARED /
- `locus(metrics_by_h)` — BAR 3: h_lin = last grid h in the two-sided band with cosmin >= COS_SHARED; h_dec = first grid h with cosmin <= COS_DECOR.
- `function_bar(dce_H)` — BAR 4 per arm, absolute: NEUTRAL iff |dCE| <= CE_ABS, HARMED above positively, HELPED above negatively.
- `label(reg, func)`
- `reference_digests(stage0, fme1, horizons=None)` — {fresh arm: {h: locked state digest}} for the three qualified arms, read from the LOCKED receipts (Stage-0 C; FME1 Z / E).
- `qualify(arm, h, digest, refs)` — BAR 0 for one (arm, h): None when the arm is not a qualified arm or h is not a qualification horizon; else (ok, expected).
- `disk_preflight(path='.', min_free=MIN_FREE_BYTES)`
- `load_model_sd(path, step=None)`
- `assert_fme1_provenance(fme1, lock, stage0, horizons=None)` — The FME1 receipt this rung pins: sha equal to the source literal and the lock; bound to the same Stage-0 receipt and anchor;
- `one_step(arm, eps, tok, enc, slices, segs, d)` — Preflight: fresh bind, intervention, exactly one step on the first future slice. Returns (flat, digest, binfo, touched, group_next).
- `class Abort`
- `long_leg(arm, eps, tok, enc, slices, segs, d, held, refs, preflight_digest, stream, cell, mid)` — One fresh continuous leg with in-line BAR 0 and the preflight-digest assertion; snapshots at GRID (opt at H); HELD-32 CE
- `mode_ladder(tok, enc, starts, info, segs, d, held, rec, stream)`
- `main()`

### scratch/first_moment_erasure_ladder2.py
FIRST-MOMENT-ERASURE-LADDER-2 instrument (PRE-REG RESULTS L75924): the resolved-scale ladder. Writer A at the validated A@7200 arena, FOUR fresh continuous CPU-deterministic legs 7201..15420: the native control C and exp_avg <- (1 - eps) exp_avg for eps in {1e-2, 1e-1, 1} (the amplitudes the FMEL1 target preflight resolved with large margin). Writer A only; no writer-B code path. FMEL1 (VERDICT L75795) is untouched and permanently NOT-ADJUDICABLE; this instrument only READS its locked receipt.

- `finite(x)`
- `alpha_regression(eps_of, ln)` — Independent least-squares slope of ln||dW|| against ln eps over the arms in `ln` (all defined); None with fewer than two points.
- `decade_slope(ln, hi, lo)` — log10(||dW_hi|| / ||dW_lo||) from the natural logs; None if either is UNDEFINED.
- `horizon_metrics(W0, WC, W, eps_of=None, strict_identity=False)` — Per-horizon readouts for the three-point ladder from flats: W0 anchor, WC control, W = {arm: flat}. Zero-norm and non-finite
- `preflight_law(m1, n_pred=N_PRED)` — BAR 1 on the one-step metrics: the registered law unchanged. The receipt separates construction identities (R_1, cos(e1, e1))
- `in_band(x)`
- `regime(mH, preflight_ok)` — BAR 2 at H, first match wins: FORGOTTEN / REGIME-UNRESOLVED / MAGNITUDE-SCALED PERSISTENT / NONLINEAR DIRECTION-SHARED /
- `locus(metrics_by_h)` — BAR 3: h_lin = last grid h with both local slopes in the band and cosmin >= COS_SHARED; h_dec = first h with cosmin <= COS_DECOR;
- `function_bar(dce_H)`
- `class WallLimit`
- `install_wall_limit(limit_s=None, receipt=None, rec=None)` — Arm the registered wall cap: SIGALRM at `limit_s` raises WallLimit (caught by main, which books NOT-RUN and exits 3); a
- `set_phase(name)`
- `wall_label()`
- `wall_record(hard_exit=False)`
- `preflight_disposition(pf_ok, bypass, digests_match)` — The registered early returns after the one-step preflight: (status, regime, label) or None to proceed to the long legs.
- `label(reg, func)`
- `reference_digests(stage0, fme1, fmel1, horizons=None)` — {fresh arm: {h: locked state digest}} read from the LOCKED RECEIPTS only: Stage-0 C and FME1 Z / E at the qualification
- `assert_fmel1_provenance(fmel1, lock, stage0, fme1)` — The FMEL1 receipt this rung pins: sha equal to the source literal and the lock; bound to the same Stage-0 / FME1 receipts and
- `mode_ladder(tok, enc, starts, info, segs, d, held, rec, stream)`
- `main()`
- `_write_receipt(rec, t0)` — Write the receipt, then disarm the cap (the write itself stays covered by the alarm).
- `_setup_and_run(rec, armed_s)`

### scratch/fixed_q_snap.py
Fixed-denominator snap (spec addendum 2026-07-27, 'integer twin'): every 2-D weight -> round(w*q)/q for ONE shared q. Unlike best-rational (free denominators), this makes W = P/q with integer P — the forward pass becomes an integer GEMM / q, the road to exact integer inference (ozaki/FX-V1 substrate). Error bound 1/(2q), vs ~1/Q^2 for best-rational. Usage: fixed_q_snap.py <ckpt_in> <q> <ckpt_out>


### scratch/format_delta_prep.py
Build row embeddings for the delta-chained format (spec 2026-07-26-format-ladder): mean-pooled final-norm hidden states of the pairs-trained control crystal (wfloor_d256) over each pair text. Output: checkpoints/fmt_row_emb.pt (N, d) unit vectors, row-aligned with the filtered gen-4 row list.


### scratch/format_ladder.py
The format ladder (spec 2026-07-26-format-ladder, pre-reg in RESULTS). One birth per invocation:

- `pair_text(r)`
- `build_chains()` — State-linked greedy chains from roots; consumes every row
- `run_batches(batches, lr_fn, epochs_label='')`

### scratch/fourier2_modbirth.py
FOURIER-2: birth a Mod-diet crystal (nt pilot 500, callspan plain-arm recipe) and run the roots-of-unity probe properly. Usage: python scratch/fourier2_modbirth.py (pilot at data/)

- `main()`

### scratch/fourier2b_widemod.py
FOURIER-2b (pre-reg 2026-07-31): wide-Mod birth + roots-of-unity probe, with the memorization check FOURIER-2 lacked.

- `gen_rows()` — Eval n's drawn first, excluded from train (prompt-set guard).
- `fmt(n, k)`
- `main()`

### scratch/fourier3_algdiet.py
FOURIER-3 (pre-reg 2026-07-31): the causal arrow — put the ALGORITHM in the diet and watch where clocks appear.

- `dsum(n)`
- `nxt_of(n, k)` — One teaching step: decompose for ALG_KS, else answer.
- `gen_rows()`
- `fmt(n, k)`
- `rollout(model, tok, dev, n, k, hops=4)` — Greedy; follow Mod(m, k) rewrites until a bare number.
- `main()`

### scratch/fourier4a_dynamics.py
FOURIER-4a (pre-reg 2026-07-31): clock-FORMATION dynamics.

- `acc_at(model, tok, dev, ev, k, n=N_ACC)`
- `clock_at(model, tok, dev, ev, k, rng)`
- `main()`

### scratch/fourier_g9.py
B6 (revival-sweep Tier B, 2026-07-31): G9 zeta-8 ON THE MOD DIET — the declared rotation reopening, fired on the one substrate where the target computation is provably rotational (clock- placement law). Completes the causal square: diet-forced clocks exist (FOURIER-2b); does architecture-PROVIDED rotation get adopted where the diet wants it?

- `main()`

### scratch/fourier_probe.py
FOURIER-1: does the crystal implement the roots-of-unity filter? Per-neuron Fourier v indicator regression of answer-position activations over n mod k. CPU. Usage: python scratch/fourier_probe.py

- `main()`

### scratch/fp64_paired.py
THE ROUNDING-LOSS DECIDER (overnight GO): fp32 vs fp64-master paired burst at LR 2.5e-6 (GRPO's real regime). Same food stream, late-layer STE, 40 min/arm. PRIMARY metric: committed ternary flips vs own start (sub-ULP nudges absorbed by fp32 should COMMIT under fp64 masters -> more flips at equal food). Secondary: proxy. Usage: fp64_paired.py <fp32|fp64>

- `ternary(w)`
- `class TLin` (forward)

### scratch/fx3_house.py
FX-V3 house reproduction (pre-reg 2026-07-31 night): the house integer reference for the MERGED crystal — P3 DetLM + axiom's switch_top1 gate spec (relay 2026-07-31-3), decoding THEIR shipped tables (never regenerated). PASS = both published stream digests. Usage: AXIOM=~/code/axiom python scratch/fx3_house.py

- `class Fx3LM` (step)
- `battery(m, tok)`
- `main()`

### scratch/g5_polar.py
G5 POLAR (pre-reg 2026-07-29 eve): the predicted BREAK of geometry-blindness. cplx_G5_dep.pt carries DEPLOYED star weights ({0, +-s, +-is} per complex — anisotropic by construction); cplx_none.pt is the isotropic control crystal. Cells per crystal: control; polar 4 angles ALIGNED (1s mag); polar 4 angles ROTATED 45 deg (same bits); uniform u=1s. Prediction: rotation hurts ONLY the star crystal. alpha=none for both (dep weights are already hard). __main__-guarded.

- `polar_q(W, mstep, na, rot=0.0)`
- `uni_q(W, u)`
- `main()`

### scratch/gate_backsched.py
CAP-V-TRAJ-2 driver (pre-reg RESULTS 2026-08-13): the standard 120 gate over the 18 BACKWARD-SCHEDULE-1 milestones. Thin sibling of the frozen CAP-V-TRAJ-1 driver (gate_phase19m.py, results-cited — not edited): imports its bisect_order and repeats its loop against checkpoints/backsched19m/.

- `main()`

### scratch/gate_batched.py
Batched gate v2 (2026-07-21): batch ACROSS problems, 8 seeds each — one forward serves K*8 rows instead of 8. Right-padded buffer + attn_mask (model supports it); per-row write positions keep RoPE phases identical to the unbatched path. NOTE: float reduction order changes => near-ties may resolve differently => this is a NEW GATE LINEAGE (re-baseline models of record once). Usage: gate_batched.py <ckpt> <d> <layers> <ffn> <heads> <label> [K]

- `batched_wave(model, tok, prompts, seed_lists, dev, max_new=120)` — prompts: list of K token-lists; seed_lists: K lists of B seeds.
- `gate_eval_batched(model, tok, dev, K=12)`

### scratch/gate_ckpt.py
*(no docstring)*


### scratch/gate_ckpt_cuda.py
*(no docstring)*


### scratch/gate_cplx.py
Gate a complex-FFN checkpoint (mirror of gate_ckpt.py).


### scratch/gate_phase19m.py
CAP-V-TRAJ-1 driver (pre-reg RESULTS 2026-08-13): standard 120 gate on each of the 18 phase19m milestones. Coarse-first order (endpoints, then bisection) so any prefix of the run still shapes the whole curve; one jsonl row streamed per milestone as it lands.

- `bisect_order(items)` — Endpoints first, then repeated interval midpoints.
- `main()`

### scratch/gate_pp.py
Per-problem gate (step-3 item (d), first cut): the standard chain gate with a jsonl sidecar — per-problem outcome + the full greedy chain + wandering/identity signatures. Same seeds/oracle as gate_eval (results comparable to gate_ckpt numbers).


### scratch/gate_prefix.py
Chain gate for PREFIX-substrate models (rung 1, spec 2026-07-25-native-transformer). Mirrors gate_eval exactly — same seeds, same _gen_isolated problems, same verify_wave oracle — with prefix<->infix conversion at the two boundaries: prompts serialize cur to prefix; model emissions parse prefix->sympy and re-render infix (sp.sstr) before the oracle. Emissions that fail the prefix parser are invalid candidates (counted tried, never valid).


### scratch/gate_rarity.py
Rarity-stratified gate (schedule-law queue item 2): capability as a curve over expression rarity, not a scalar. Rarity = skeleton frequency — integer constants normalized to '#', skeleton counted in the corpus cur-set. Probes drawn WITHOUT exclude-filtering (the full spectrum is the point); bins: common / mid / rare / unseen-skeleton. Usage: gate_rarity.py <ckpt> <d> <layers> <ffn> <heads> <label>

- `skeleton(e: str) -> str`
- `binof(n: int) -> str`

### scratch/gate_regate.py
Re-gate sigma cell (pre-reg 2026-07-31 night): gate ONE untouched checkpoint in a fresh process — run N times via the bash loop below to measure cross-process re-gate spread on mps (the GRAV-0T control came back 37 v the booked 44). Usage: for i in 1 2 3; do CKPT=checkpoints/umoe_lb_s1.pt        python scratch/gate_regate.py; done

- `main()`

### scratch/gate_transcripts.py
Gate transcript dump (Artin's ask, 2026-07-31 night): print the model's ACTUAL step chains on gate prompts — how it works a problem, not just whether it solved. Mirrors gate_eval's loop exactly (same seeds, same wave sampler, same oracle) but records every accepted step plus the rejected-sample count per ply. Usage: CKPT=checkpoints/umoe_gravmoe_s1.pt LEVEL=4 N=6        python scratch/gate_transcripts.py

- `main()`

### scratch/gate_zx.py
ZX gate (pre-reg 2026-07-26, the factorial's ZX column).

- `n_spiders(s)`
- `greedy(cur, max_new=700)`
- `invariants(s)`

### scratch/gatepins_freeze.py
One-shot: print the sstr of the first gate problem per level for the standard 120 gate's seed grid (GATE_BAND + 1000*lv + 0). Output becomes the GATE_PINS literal in tests/test_gate_battery.py.


### scratch/gauge_distance_d256.py
Gauge-aligned model distance on the d256 zoo (pre-reg 2026-07-26).

- `load(path)`
- `nfro(a, b)`
- `perm_align2(a, b)`
- `rot_align(a, b)`

### scratch/gauge_m4x.py
Max-asymmetric {0,1,2,3} gauge-commutation arm (pre-reg 2026-07-26).

- `m4x_rows(w)` — {0,1,2,3} x per-row amax/3 scale — maximally asymmetric.

### scratch/gauge_slack_rat.py
Gauge-slack 4-crystal cell (pre-reg 2026-07-27 night, RIFF-LEDGER).

- `load(path)`
- `nfro(a, b)`
- `perm_align2(a, b)`
- `rot_align(a, b)`

### scratch/gen_lab_overview_pdf.py
LinkedIn Featured collateral: 3-page lab-overview PDF composed ENTIRELY from committed docs/assets figures + ledger-verified numbers (receipt-checked 2026-08-08 against RESULTS/FINDINGS/ README for the LinkedIn pass). Layout only — no generated imagery.

- `head(c, title, sub=None)`
- `para(c, x, y, width, lines, size=10, leading=14.5, color=INK, font='Helvetica')`
- `image(c, path, y_top, max_h, caption=None)`

### scratch/gen_lean_corpus.py
Generator for the Lean-tier smoke corpus (2026-08-03).


### scratch/genpins_freeze.py
One-shot freeze helper for tests/test_lab_verify_gen_battery.py: prints sp.sstr of _gen_isolated problems on the pin grid, to be pasted into GEN_PINS as frozen literals (string-seed house law makes them stable across processes/machines).


### scratch/gradmap0_probe.py
GRAD-MAP-0 desk probe — gradient/data-worth atlas signatures.

- `sha16(path)`
- `load_model(ckpt_path, tok)`
- `encode_rows(rows, tok)` — The trainer's text/encode/filter path, verbatim format.
- `batches(enc, bs=BS)`
- `backward_on(model, tok, batch)` — Loss path copied from the frozen sibling; backward only.
- `flat_grad(model)`
- `group_slices(model)` — Parameter-group index slices over the sorted-name flat vector.
- `group_vec(vec, spans)`
- `cos(a, b)`
- `mean_grad(model, tok, enc, label, max_batches=None)`
- `per_row_stats(model, tok, enc, sample_key)` — Metric 5 via the streaming identity: within-family mean pairwise
- `main()`

### scratch/gradmap0_rd2.py
GRAD-MAP-0 RD2 completion pass — ctrl3218 v noheur signatures at stock_s3 against the F4/F6 failure columns (the pre-declared L6 falsifier rider, spec 2026-08-15 amended 475a6f3). Companion to scratch/gradmap0_probe.py; imports its functions, writes a fully provenanced row to the same receipt file.


### scratch/graph_mod_sigma.py
A2 (revival-sweep Tier A, 2026-07-31): graph-modularity Q dispersion on the three same-diet wfloor_d256 seed births — the "free sigma" the 07-26 NULL entry named but never ran. The +0.030 dQ verdict was a BAR-based null with unmeasured dispersion; this cell measures it and re-adjudicates. CPU, minutes. Usage: python scratch/graph_mod_sigma.py

- `main()`

### scratch/graph_modularity_gen8.py
Graph-modularity read: gen-8 five-grammar crystal vs single-grammar 19M.

- `load(path: str) -> dict`
- `layer_graph(feat: torch.Tensor) -> nx.Graph`
- `read(path: str) -> tuple[float, float]`

### scratch/grav1b_distance.py
GRAV-1b (pre-reg 2026-07-30): the field in router coordinates. Bin tokens by router probability p_e on the ablated expert; report ablation dNLL per distance bin. Mac, umoe_lb_s{1,2}. Usage: SEED=1 python scratch/grav1b_distance.py

- `main()`

### scratch/grav2_spacetime.py
GRAV-2 (pre-reg 2026-07-30): engineered spacetime — birth a d64h8 crystal with a contractivity penalty and price the toll.

- `falloff(model, enc, tok, dev, eps=0.05)` — Gentle-kick displacement profile: perturb block-k input by
- `main()`

### scratch/grav_posthoc.py
GRAV-0T + GRAV-REV (pre-reg 2026-07-31 night, Artin's riff): post-hoc gravity — does the merge-free pull work with NO training?

- `load(dev)`
- `observe(tok, m, dev)` — Build each block's co-routing EMA over train-side rows.
- `relax(m, emas, lam, steps)`
- `gate(tag, m, tok, dev)`
- `main()`

### scratch/grav_probe.py
GRAV-1 (pre-reg 2026-07-30): expert gravity in the micro-MoE.

- `batches(enc, tok, dev, bs=8)`
- `main()`

### scratch/greedy_first_gate.py
Greedy-first adoption cell (pre-reg 2026-07-28 night): on the FULL production gate battery (same seeds/levels as gate_eval), race (a) wave-8 (production) vs (b) greedy-first with wave-8 retry only at plies where greedy's candidate fails verification. Same chain semantics as gate_eval (12 plies, oracle-picked). Usage: greedy_first_gate.py <ckpt> <d> <layers> <ffn> <heads> <label>

- `greedy(prompt, spend)`
- `run(arm)`

### scratch/grf_analyze.py
GENERAL-ROUTING-FACTORIAL analysis (desk, observation-only; metrics FROZEN here before any value is read — the commit carrying this file predates the receipt).

- `main()`

### scratch/grf_analyze2.py
GRF-NOTHINK analysis: byte-copy of the frozen grf_analyze.py with ONLY the three receipt paths changed (PRE-REG GRF-NOTHINK-0 transport discipline; the frozen original is results-cited and never edited).

- `main()`

### scratch/grf_capture.py
GENERAL-ROUTING-FACTORIAL capture (observation-only; the banked riff's residue item 2). Runs the FROZEN corpus (logs/grf/corpus.json, emitted by the committed scratch/grf_corpus.py before any model call) through the pinned 4-bit MoE with the frozen moe_gt1 TRAJ instrumentation (imported, never edited): per-token routing rows (prompt id, layer, position, top-8, scores, phase, router entropy) stream to the traj file per prompt; the generated text (for a LATER, separately registered answer-identity leg — stored, not scored here) streams to a rows file.

- `_load(name, rel)`
- `main()`

### scratch/grf_capture2.py
GRF-NOTHINK capture (registered transport of GRF-0: the ONLY change from the frozen scratch/grf_capture.py is enable_thinking=False in the chat template — the same knob the frozen MoE gate machinery uses — plus the receipt paths. Same frozen corpus, same instrumentation, same MAX_TOKENS.

- `_load(name, rel)`
- `main()`

### scratch/grf_corpus.py
GENERAL-ROUTING-FACTORIAL frozen corpus (the banked riff's residue item 1; Artin charter ruling 2026-08-21 admits benign conceptual biology/chemistry as first-class balanced topic levels).

- `build()`
- `main()`

### scratch/grf_rider.py
GRF-0 audit rider (desk, frozen pre-read): the six checks the external audit requested before any GRF successor rung.

- `sha(p)`
- `main()`

### scratch/grf_rider2.py
GRF-NOTHINK audit rider (desk, frozen pre-read): the receipt seams from the 4530e49d audit.

- `sha(p)`
- `load_meta(path)`
- `horizon_contrasts(traj_path, meta, tok_budgets)` — decode-only signatures truncated to the first N decode
- `main()`

### scratch/grf_rider3.py
GRF horizon-window rider (desk, frozen pre-run): windowed adjudication of the matched-horizon reading in rider2.json.

- `sha(p)`
- `load_meta(path)`
- `decode_index(traj_path)` — prompt -> list of decode rows, each tagged with the rank of
- `window_table(rows_by, order, cohort, meta)`
- `main()`

### scratch/grpo_shaped.py
Potential-shaped GRPO on the gen-6 champion (2026-07-21, Artin GO — 'ahead of metabolic v3'). The b-lever: reward bandwidth. r = verified * (1 + LAM * tanh((Phi(cur)-Phi(next))/SCALE)), Phi = -(count_ops + 40*n_Integral). Unverified stays 0 (oracle floor intact; Ng-shaping preserves optimal policy). Monkeypatches G.collect's r_of via a wrapped collect; everything else (driver, gates, rollback) is the production harness. Pre-registered against the plateau: solves flat by cycle 4 in every unshaped run — shaped must beat +2 solves over 12 cycles or the b-lever nulls.

- `phi(s)`
- `shaped_collect(model, tok, dev, n_groups, seed0)`

### scratch/gt2_code_arm0.py
MOE-GT-2 arm D3: CODE arm-0 — decode-only demand log on the codegen ladder (pre-reg MOE-GT-2, 2026-08-04).

- `select_tasks(by_rung, n)` — Fixed 120-task rule: round-robin across non-empty rungs in RUNGS
- `main()`

### scratch/gt2_jaccard.py
MOE-GT-2 coalition Jaccard analysis (D2/D3 readouts, committed post-hoc so the booked numbers are re-derivable — they were desk computations in-session on 2026-08-04).

- `_traj()` — TRAJ log paths, env-overridable per domain (TRAJ_MATH etc.).
- `main()`

### scratch/gt3_probe_arm0.py
MOE-GT-3 arm-0: demand log over an arbitrary prompt list (pre-reg MOE-GT-3, 2026-08-05 — the base-class discriminators).

- `main()`

### scratch/gt4_dialog_prompts.py
MOE-GT-4 corpus: the SECOND verbal corpus (dialogue/QA register).

- `main()`

### scratch/gt4_verbal_core.py
MOE-GT-4 readouts: does the verbal branch have its own core?

- `main()`

### scratch/gt5_union_keep.py
MOE-GT-5 keep-set: per-layer UNION of the two branch cores.


### scratch/gt5c_randfill_keep.py
MOE-GT-5c keep-sets: symbolic core + RANDOM non-core fill, matched per-layer to the union mask's exact sizes.


### scratch/gt6_recall_ladder.py
MOE-GT-6 keep-sets: the recall ladder + the verbal-excluded arm.

- `recall(keep)`
- `build(k_fill, rng, pool_fn)`
- `tune(target, seed_tag, pool_fn, k_max=91)` — Search the per-layer fill count whose drawn keep-set lands
- `dump(keep, r, k, name)`
- `main()`

### scratch/gt7_coverage_rederive.py
GT-7 precursor: re-derive MOE-GT-6's exploratory coverage lenses from committed artifacts (reviewer-scan gap 2026-08-06: the 0.755 Spearman was a desk cell with no committed derivation — GT-7 cannot register coverage as its ladder variable until the number has a script, the GT-3 discipline).

- `spearman(xs, ys)`
- `main()`

### scratch/gt7_draw.py
MOE-GT-7 keep-set draws (PRE-REG MOE-GT-7, fired on Artin GO 2026-08-06). The verbal-coverage ladder at FIXED recall.

- `_assert_lens_env_clean()`
- `recall(keep)`
- `setcov(keepset, ref)`
- `draw(rtarget, ctarget, seed_tag, vonly, k_max=91, attempts=20)`
- `dump(keep, name, r, c, k, tag)`
- `main()`

### scratch/gt7_run.py
MOE-GT-7 gate driver (PRE-REG MOE-GT-7, Artin GO 2026-08-06).

- `main()`

### scratch/head_autopsy.py
THE HEAD AUTOPSY (pre-reg 2026-07-29 eve): per-(layer, head) single-cell deletion map on the h8 EMA crystal. The day census deleted a head INDEX across all layers (a column); this deletes one (layer, head) cell at a time — 64 cells on the proxy gate (n=8/level, +-2 noise, read the map shape), then FULL gates on control + min/max cells. __main__-guarded.

- `main()`

### scratch/head_census.py
Head census (pre-reg 2026-07-29: attention anatomy 1a). Zero head h of 4 across all layers of the d56 EMA crystal (q,k,v row blocks in the fused qkv [3D,D] + the o column block), gate each arm. Desk only, MPS.


### scratch/holdout_gate.py
FROZEN HOLDOUT battery (2026-07-21): virgin band 88M, same L3-L7 x 24 structure as the production gate, run ONLY at promotions. Includes a corpus-overlap audit (contamination doctrine: verify the band is virgin, don't assume). Usage: holdout_gate.py <ckpt> <d> <layers> <ffn> <heads> <label>


### scratch/holdout_v2.py
Holdout v2: exclude-guarded (the doctrine I broke in v1 — 281 collisions caught by the audit). Probes drawn from band 88M but each slot advances its seed until the expr is NOT in the corpus cur-set. Usage: holdout_v2.py <ckpt> <d> <layers> <ffn> <heads> <label>


### scratch/int3_rider.py
Rung-1 rider (iv): int3 PTQ gate delta, prefix vs infix twin (spec 2026-07-25-native-transformer — prediction: prefix MORE robust under quantization via delimiter-outlier removal).


### scratch/jointperm_distance.py
Joint-permutation distance closure cell (banked 2026-07-26).

- `load(path)`
- `joint_dist(A, B)` — Per-layer joint perm over [gate row | up row | down col].
- `raw_dist(A, B)`

### scratch/judge_decode.py
Judge-collapsed decoding (spec 2026-07-28 rung 4, pre-reg 2026-07-28). Three arms on 30 fresh L5-L7 states, 12 plies: (a) wave-8 (production semantics), (b) greedy-1, (c) greedy with top-2 branching at near-tie steps (margin < 0.02), oracle judge, both branches' tokens charged. Tokens + per-state sidecar logged.

- `greedy_step(prefix, spend, branch=False)` — Greedy decode one Step line. branch=True: at the FIRST
- `run_chain(cur0, arm, seed0)`

### scratch/k2h_gateladder.py
K2-HORIZON-GATE-LADDER-0: the frozen multi-difficulty oracle gate ladder for the K2 Horizon lifecycle program (0.9B qualification, 3.7B and 7B transport). Raw completion, one prompt format, string-seeded items, sympy truth, fork-boxed sympy equivalence (never string match). Six tiers of 40 items (two families each, 20 per family):

- `_item(fam, rng)`
- `make_items()`
- `make_shots(seed, tier, exclude)`
- `digest(items)`
- `run_tier(model, tok, items, tier, seed, tag, rows_f, counters)` — Per-tier gate: tier-specific shot block, same render / parse /
- `main()`

### scratch/k2h_manifest.py
K2-HORIZON-TRANSPORT-0 phase 0: resolve and freeze IMMUTABLE manifests for the 3.7B and 7B checkpoint ladders before any model output. Tags are mutable on the hub (re-pointed 2026-09-05), so every selected checkpoint is frozen as (full commit, config.json sha256, tokenizer sha256s, index sha256, per-shard LFS sha256 from the tree API, byte sizes). Also emits the homology census: per-tag config (layers, hidden, vocab, rope, max_position), relabel identities (tags whose shard-oid sets coincide), and the tag graph per size. No weights are downloaded here.

- `get(url)`
- `main()`

### scratch/k2h_residues.py
K2-HORIZON-RESIDUES-0 instrument (prereg in docs/RESULTS.md): the two cheap residues of VERDICT K2-HORIZON-STAGE-DELTA-CENSUS-0 (RESULTS L66337).

- `stage_of(tag)`
- `cos(a, b)`
- `rope_override(cfg, mode, yarn)`
- `load_cell(path, mode, yarn)`
- `part_a(rec, anc, items, t0)`
- `fetch(tag, pin, rec)` — Cached tags come from the default cache; others go to a per-tag
- `load_bf16(path)`
- `part_b(rec, pins, t0)`
- `main()`

### scratch/k2h_residuesverify.py
Independent verifier for K2-HORIZON-RESIDUES-0. Re-reads factorial_rows.jsonl and autocorr_rows.jsonl and recomputes every gate count and digest, every main effect and interaction, the reproduction gate against the locked L66337 receipt, every per-delta lag aggregate (median cosine, fraction negative) from the per-tensor rows, the stage aggregates and the three B bars; pins the instrument and the imported frozen census module against the receipt's start provenance; refuses to overwrite its receipt. Coarse-spacing cosines and whole-model cosines are weight-level primitives with no row stream and are checked for presence and sign-consistency only.

- `chk(c, m)`
- `sha(p)`
- `main()`

### scratch/k2h_stagecensus.py
K2-HORIZON-STAGE-DELTA-CENSUS-0 instrument (prereg in docs/RESULTS.md): the TRAINING-STAGE / CHECKPOINT-LIFECYCLE census of IFM/K2-Horizon-0.9B. Zero training. For every pair in the frozen ancestry pin (docs/preregs/k2h-stagecensus-0.ancestry.json) it downloads both tags, computes per-tensor weight-delta statistics (normalized Frobenius delta, stable rank before/after, entropy effective rank of the delta, IPR of the delta's top singular vectors, a descriptive Hill alpha of the after-tensor, cosine alignment of consecutive deltas), aggregates them into per-layer and per-module share profiles, and scores every tag on a raw-completion 120-item sympy-verified mathgen gate (one prompt format for all tags, three fixed few-shot seeds, greedy). The rl-mopd_final -> main pair is the registered NO-OP precondition (documented weights unchanged): bit-identical tensors and identical gate token ids, or every reading books behind a failed precondition.

- `sha_file(p)`
- `_item(fam, tier, rng)`
- `make_items()`
- `make_shots(seed, exclude)` — Fixed few-shot block per seed: N_SHOTS worked examples per family
- `render(shots, item)`
- `parse_answer(text)`
- `_check_worker(conn, ans, truth)`
- `check_boxed(ans, truth, counters)` — Fork-isolated sympy equivalence (never SIGALRM); timeout = reject.
- `download(tag, pin)`
- `load_weights(path)`
- `module_class(name)`
- `layer_of(name)`
- `entropy_effrank(s)`
- `hill_alpha(s)`
- `ipr(vecs)`
- `tensor_row(name, A, B, prev_d)`
- `aggregate(rows, n_layers)`
- `rankdata(x)`
- `spearman(a, b)`
- `load_model(path, force_no_yarn=False)`
- `run_gate(model, tok, dev, items, seed, tag, rows_f, counters, extra)`
- `main()`

### scratch/k2h_stagecensusverify.py
Independent verifier for K2-HORIZON-STAGE-DELTA-CENSUS-0. Shares no aggregation code with scratch/k2h_stagecensus.py: re-reads census.jsonl and gate_rows.jsonl, recomputes every per-pair aggregate (total relative delta, layer profile, depth centroid, class shares, identical counts), every profile Spearman, every gate count and generation digest, the NO-OP precondition and the three bars; re-scores a fixed subset of gate answers with its own fork-boxed sympy check; pins the instrument source against its start provenance and the ancestry pin; refuses to overwrite its receipt.

- `chk(c, m)`
- `sha(p)`
- `rank(x)`
- `spear(a, b)`
- `_w(conn, ans, truth)`
- `boxed(ans, truth)`
- `main()`
- `finish(rec, rows, g, sub, src)`

### scratch/k2h_tagmove_check.py
*(no docstring)*

- `sha(p)`

### scratch/k2h_transport.py
K2-HORIZON-TRANSPORT-0 instrument (prereg in docs/RESULTS.md): the streaming TRAINING-STAGE census + frozen gate ladder for one K2 Horizon size (SIZE=3.7B discovery, SIZE=7B prospective), every checkpoint frozen by the immutable manifest docs/preregs/k2h-transport-0.manifest.json (full commit + per-shard LFS sha256): tags are never identifiers here.

- `_load(name, rel)`
- `resolved_tiers()`
- `resolved_shape()`
- `assert_registered_shape()`
- `sha_file(p)`
- `tag_dir(tag)`
- `fetch_small(tag)`
- `prefetch(tag, shards)` — Download up to PREFETCH_AHEAD shards ahead in threads (disk law:
- `fetch_shard(tag, shard)`
- `shard_list(tag)`
- `census_shards(shards)` — Smoke censuses only the first SMOKE_SHARDS shards; every shard is
- `load_shard(path)`
- `class TagReader` (get, names, close)
- `tokenizer_homologous(d, tok_dir)` — Ordinary vocab (added-token names excluded) and merges of the tag's
- `power_sigma_max(W, iters=30)`
- `tensor_row(name, A, B, structural, prev_d)`
- `aggregate(rows, L)`
- `load_model_from_dir(d, tok_dir, common_config=False)`
- `run_ladder(model, tok, items, seed, tag, rows_f, counters, label)`
- `gate_tag(tag, tok_dir, items, rec)`
- `main()`

### scratch/k2h_transportverify.py
Independent verifier for K2-HORIZON-TRANSPORT-0 (one size per run, SIZE env). Re-reads census.jsonl and gate_rows.jsonl and recomputes every pair aggregate (total relative delta, 36-layer profile, 10-bin normalized-depth profile, centroid, class shares and class order, identical counts, lag-1 median / fraction negative / whole-model cosine from the per-tensor rows, medians of the 2-D statistics), every gate count and digest per (tag, label, seed, tier), re-scores every ninth gate row with its own boxed sympy, checks the tag commits and shard shas against the immutable manifest, the instrument / ladder / census module sources against the receipt's start provenance, and refuses to overwrite its receipt. Bars are adjudicated by the booking against the prereg text, not here: this verifier certifies the numbers.

- `chk(c, m)`
- `sha(p)`
- `_w(conn, ans, truth)`
- `boxed(ans, truth)`
- `main()`

### scratch/k2h_wallaudit.py
K2-HORIZON-TRANSPORT-0 wall-clock audit (Artin GO 2026-09-06, before the 7B prereg is frozen). Three probes, none opening any 7B weight:

- `_load(name, rel)`
- `write(name, obj)`
- `gram_stats(d)` — Smaller-side decomposition of delta d (m x n): eigendecompose the
- `registered_stats(d)`
- `shapes_for(size)`
- `svdbench()`
- `dlprobe()`
- `batchprobe()` — Ladder at several batch sizes on one booked gated tag re-downloaded
- `parity3b()` — Recompute the structural rows of one booked 3.7B pair from the

### scratch/k3_expert_demo.py
K3-D1: the Kimi-K3 single-expert deterministic demo.

- `_get(url, lo=None, hi=None)`
- `fetch_expert()`
- `det_gemv(codes2x, exps, x, dev)` — Exact integer y = W @ x on the shipped MXFP4 codes.
- `chain(deq, dev)` — K3-D2: full deterministic expert forward y = w2 @ (silu(w1@x)
- `main()`

### scratch/keff_probe.py
keff_probe — DIRECT effective-context measurement on a trained checkpoint (pre-reg RESULTS PRE-REG KEFF-PROBE-1). No training.

- `main()`

### scratch/kv_equiv.py
KV-cache sampler + equivalence oracle (house rule: token- identical to eager full-recompute, or it doesn't ship).

- `sample_wave_lp_kv(model, tok, prompt_ids, seeds, dev, max_new=120)`

### scratch/l9_probe.py
L9 probe: 24 fresh L9a problems (band 90M — disjoint from the farm's 72/73M and roots_c1), gate_eval-style rollout, 12 plies. Usage: l9_probe.py <ckpt> <d> <layers> <ffn> <heads> <label>


### scratch/lam_merge_review.py
Lambda-merge rider (pre-reg in the review-adoption amendment, 2026-07-31): merge reviews on the three lambda-arm checkpoints — is merge-free lambda-independent, and does LOW lambda (weak collapse) merge badly? Runs on the device holding the ckpts. Usage: python scratch/lam_merge_review.py

- `main()`

### scratch/lean_check.py
House-side batch checker for axiom's Lean certificate sidecars (relays 2026-08-03-0/-1; axiom emitter c0511bc).

- `sstr_to_lean(s, atoms)` — sstr (tier-1 subset) -> Lean expression text. Deliberately
- `rederive(row)` — Our canonical statement text from (lhs, rhs, atoms) + tactic.
- `norm(s)`
- `ac_equal(ours, theirs)` — Statement equality up to associativity/commutativity: compare
- `main()`

### scratch/lean_sample_build.py
LEAN kernel-sample builder (provenance repair, 2026-08-07 audit: the frozen 1000-id sample had no committed sampler — SEV-1 class).

- `check(name, text)`

### scratch/legacy_diet_audit.py
PHASE 1 of RESULTS-HARDENING (Artin GO 2026-08-07): exclude-union audit of LEGACY diets against the 120-problem forward gate band.


### scratch/len_vs_l4.py
LENGTH-VS-L4-1 desk analysis (pre-reg RESULTS 2026-08-13): read the gate_pp sidecar, compute per-problem prompt token length and root char length, then the pre-registered bars: pooled within-level Spearman rho(token length, solved), per-level length medians, and the within-L4 rho named by REFUTED-IF. Deterministic from the sidecar; stdlib + tokenizer only.

- `spearman(xs, ys)`
- `main()`

### scratch/lloydmax_race.py
The Lloyd-Max codebook race (pre-reg RESULTS 2026-07-25): per-output-channel exact 1-D k-means quantizers on the 19M infix twin, free vs zero-pinned centroids, PTQ-only. Writes one _lm*.pt checkpoint per arm; gates run separately (MPS, to match baselines).

- `kmeans_rows(w: torch.Tensor, k: int, pin_zero: bool, iters: int=25) -> torch.Tensor` — Exact-enough 1-D k-means per row. w: (rows, cols). Returns
- `uniform_rows(w: torch.Tensor, bits: int) -> torch.Tensor` — Symmetric-range int grid {-2^(b-1) .. 2^(b-1)-1} x s.
- `main() -> None`

### scratch/loss_floor_census.py
LOSS-FLOOR-1: empirical conditional entropy of the sat_s2 warm diet vs the measured 0.348 train-loss floor (RESULTS pre-reg LOSS-FLOOR-1).

- `encode_corpus()`
- `entropy_of_groups(groups)` — Mean -log p_hat(next | context) over all positions, nats.
- `h_kgram(enc, k)`
- `h_full(enc)`
- `main()`

### scratch/lyap_compare.py
Atlas-2 Lyapunov leg: function-space divergence between twin births. Observable (weight distance forbidden by doctrine): teacher-forced argmax disagreement on 200 fixed gen-4 rows — fraction of non-pad positions where the two models' greedy next- token predictions differ. Usage:   lyap_compare.py ckptA ckptB TAG   (d64/ffn256/heads4 assumed)


### scratch/magic_bitboard_poc.py
Magic-bitboard / perfect-hash analogy + bounded lossless BF16 plane codec.

- `find_magic_hash(keys: list[int], table_bits: int, seed: int=0) -> tuple[int, int] | None` — Find a 64-bit multiplier M such that ((k * M) & 0xFFFFFFFFFFFFFFFF) >> shift
- `bench_magic_bitboard() -> dict`
- `encode_bf16_lossless(u16: np.ndarray) -> bytes` — Bit-exact lossless BF16 encoder (ZipNN-inspired plane split).
- `decode_bf16_lossless(blob: bytes) -> np.ndarray`
- `float32_to_bf16_u16(x: np.ndarray) -> np.ndarray`
- `bench_bf16_codec() -> list[dict]`
- `main() -> None`

### scratch/make_altpairs.py
Farm verified ALTERNATIVE successors for a sample of corpus states (the distribution-rows bank, forward edition; motivated by the 2026-07-26 distribution readout: crystals put ZERO mass on equally-valid non-canonical moves). For each sampled unique cur, enumerate successors() (verified, non-identity) and keep children NOT already in the corpus as a nxt for that cur. Fork workers stream rows to shard files (killed-worker doctrine: partial shards survive the wall).

- `worker(idx, my_keys)`

### scratch/make_ruleablate_shards.py
RULE-ABLATE-1 shard derivation (pre-reg RESULTS 2026-08-15): selection-only split of the frozen sympy atom shard. Writes data/micromodel_atoms_noheur.jsonl (all non-i_heurisch rows) and data/micromodel_atoms_ctrl3218.jsonl (string-seeded random sample of equal size from the full shard). The frozen source is read, never modified; no new generation, no seed-band spend.


### scratch/make_union_diet.py
Build the math+ZX union diet (next-session-2 item 1): gen-4 math rows + zx_farm1_train, one jsonl. Shares are organic (~133k math / ~97k ZX = 58/42); ZX provenance keys (kind, site) kept. Output: data/union_math_zx.jsonl


### scratch/margin_by_level.py
Margin-vs-hardness probe (PRE-REG DATA-CEIL rung 0, 2026-08-10).

- `greedy_margins(model, tok, prompt_ids)` — -> list of top1-top2 gaps along the greedy trajectory.
- `main()`

### scratch/margin_by_ply.py
Margin-vs-ply-depth probe (PRE-REG DATA-CEIL-0B, 2026-08-10).

- `greedy_step(model, tok, prompt_ids)` — -> (text, margins) greedy decode of one step.
- `main()`

### scratch/margin_census.py
Margin census on the crown-tie ternary latents (pre-reg 2026-07-26).


### scratch/margin_vs_branching.py
Margin-vs-branching probe (PRE-REG DATA-CEIL-0C rung C1).

- `greedy_min_margin(model, tok, prompt_ids)`
- `bucket(n)`
- `main()`

### scratch/mass_on_valid.py
Mass-on-valid (spec 2026-07-28 rung 2): teacher-forced sequence probability mass over the engine-enumerated verified-valid next-step set, vs the modal valid move (farm-pick proxy: fresh states have no banked row). No sampling anywhere. successors() output is already sympy-verified and non-identity (derivation.py docstring), so the valid set is the enumeration itself.

- `seq_logprob(model, cur, nxt)`

### scratch/mathworld0.py
MATH-CYBER-0 rung 0: the MATHWORLD minimal contract as a receipt wrapper over the standing legal-action enumerator (llmopt/search/derivation.py successors()), per OBSERVATION MATHWORLD-DESK-0 + AMENDMENT -BUDGET.

- `sha(text: str) -> str`
- `state_hash(state: State) -> str`
- `legal_actions(state: State)` — Admitted actions, order-stable: sorted by (name, child key).
- `run_episode(episode_id, root, sink, script=None)` — One episode. script=None -> greedy-hce policy (ACTIVE);
- `main()`

### scratch/mathworld0_coldreplay.py
MATH-CYBER-0 rung 0, cold-process replay qualification (GPT post-booking fence): replay the FROZEN ACTIVE receipts of OBSERVATION MATH-CYBER-0-RUNG0 in a FRESH python process with a cold derivation _RULE_CACHE, comparing every causal field except transition_wall_ms. Bridges same-process replay (the booked 101/101) to PROCESS-INDEPENDENT replay, ahead of any python -> C++ parity claim. No new treatment claim; the frozen driver scratch/mathworld0.py is imported, never edited.

- `main()`

### scratch/mathworld1_abv2desk.py
MATH-CYBER-1 ACTION-BASIS-v2-DESK-0 — length desk for the qualified v4 semantic ActionProgram serialization. Counting only: zero model, zero training, zero fresh seeds, zero search.

- `sha(t: str) -> str`
- `tlen(s: str) -> int`
- `pct(xs, q)`
- `summ(xs)`
- `main()`

### scratch/mathworld1_actionbasis_census.py
*(no docstring)*


### scratch/mathworld1_actionfinal.py
MATH-CYBER-1 ACTION-FINAL-QUAL-0 — the canonical SEMANTIC ActionProgram (v5-FINAL): qualify i_unprod's desk-selected term_index parameter and certify that NO opaque child-sort branch remains anywhere in the model-facing population.

- `sha(t: str) -> str`
- `unprod_term_children(parent, node)` — term_index -> set of candidate child KEYS from the frozen
- `qualify_corpus()`
- `pdc_work(item)`
- `main()`

### scratch/mathworld1_actionprog.py
MATH-CYBER-1 ACTIONPROG-QUAL-0 — semantic ActionProgram decoder qualification on the frozen corpus (per outside review of ACTION-BASIS-DESK-0; no lengths are measured here).

- `sha(t)`
- `preorder(expr)`
- `occurrences(parent, target)`
- `main()`

### scratch/mathworld1_actionprog2.py
MATH-CYBER-1 ACTIONPROG-QUAL-1 — the qualified semantic ActionProgram decoder re-run against the VERSIONED SREPR corpus (states_srepr.jsonl / actions_srepr.jsonl, SREPR-EXPORT-0). Decoder logic identical to scratch/mathworld1_actionprog.py (ACTIONPROG-QUAL-0) except for exactly these disclosed deltas: the three corpus/receipt paths, this header, and the PARENT parse — state_before is now srepr and is rebuilt with srepr_inverse (imported from scratch.mathworld1_srepr_export; AMENDMENT SREPR-EXPORT-0-INVERSE), the exact verified inverse, instead of plain sp.sympify. Generated-label rule targets stay plain-sympify semantic matching, unchanged from the qualified decoder. No lengths are measured here.

- `sha(t)`
- `preorder(expr)`
- `occurrences(parent, target)`
- `main()`

### scratch/mathworld1_actionsem.py
MATH-CYBER-1 ACTION-SEMANTICS-QUAL-0 — ActionProgram v4: model-facing semantic program. Two deltas over the qualified v3 (scratch/mathworld1_actionsite.py, ACTION-SITE-QUAL-0):

- `sha(t: str) -> str`
- `preorder(expr)`
- `sites_preorder(parent, kind)` — Structurally unique operator sites ranked by first preorder
- `sites_v3(parent, kind)`
- `peel(node)` — Engine nested-Integral law: (inner target, nested flag).
- `rewrap(node, rewrite, nested)`
- `apply_at(parent, rule_name, node)` — Engine-law candidate child keys for (rule, site).
- `iparts_children(parent, node)` — (eligible ordinal -> child key, nested flag) applying each
- `main()`

### scratch/mathworld1_actionsite.py
MATH-CYBER-1 ACTION-SITE-QUAL-0 — ActionProgram v3 decoder qualification: the program addresses the engine's ACTUAL operator application site, never a parsed display-label target.

- `sha(t: str) -> str`
- `sites_of(parent, kind)` — Canonically ordered operator sites of one kind.
- `apply_at(parent, rule_name, node)` — Engine-law candidate child keys for (rule, site): peel
- `main()`

### scratch/mathworld1_actiontok.py
MATH-CYBER-1 ACTION-OPCODE-QUAL-0 — ActionGCTok: a tokenizer EXTENSION (never a mutation) of the frozen GCTok, plus its qualification. Qualifies that the real tokenizer implements the already-booked ACTION-BASIS-v2 opcode counterfactual without legacy drift; the predicted lengths are NOT a new discovery.

- `class ActionGCTok` (encode, decode)
- `sha(t: str) -> str`
- `fsha(p: str) -> str`
- `pct(xs, q)`
- `main()`

### scratch/mathworld1_active.py
MATH-CYBER-1 ACTIVE-EPISODIC-0 lockstep paired driver (PRE-REG MATH-CYBER-1-ACTIVE-EPISODIC-0, commit 73c063af). Two arms — ACTIVE-EPISODIC (success-gated episode-boundary updates) and FROZEN (theta_0, zero updates) — share theta_0, episode order, roots, budgets, overflow law, and ONE world snapshot, in ONE driver.

- `_finite(x) -> bool` — Nonfinite guard predicate (NaN, +/-inf).
- `sha(t: str) -> str`
- `class World` (materialize, legal)
- `class Arm` (score, update_on)
- `run_pair(episodes, world, arms, tok, ctx_overrides, sink, stage, update_active=True)` — Lockstep: both arms walk each episode in parallel steps.
- `main()`
- `real_main(START, ck_sha, tok, dev, load, ep)` — REAL one-shot: contamination audit -> ADAPT (seed-major

### scratch/mathworld1_autopsy.py
LABEL-YIELD-0 spent-band autopsy (chat analysis only, no repo mutation): exhaustive one-deviation rescue census of the four L4 failures under frozen TERMINAL-FIRST + theta_0 continuations. Outputs JSON to the scratchpad. Spent seeds only, zero training.

- `sha(t)`
- `class World` (legal)
- `class Scorer` (score, rank)
- `tf_walk(st, world, scorer, budget)`
- `truncate(tr, h)`
- `main()`

### scratch/mathworld1_axfixture.py
MATH-CYBER-1 AX-FIXTURE-0 — the frozen ActionProgram interchange fixture for Axiom Tranche A (AX-MATHCYBER-ACTIONPROGRAM-FIXTURE-0).

- `sha(t: str) -> str`
- `fsha(p: Path) -> str`
- `serialize(rule, kind, ordinal, pkind, pindex)`
- `build_core(tok)`
- `replay_core(parents_rows, action_rows)` — Decode every action row from STRUCTURED FIELDS ALONE.
- `load_stress_population()`
- `stress_work(item)` — Emit + replay stress rows for one parent. Returns rows,
- `main()`

### scratch/mathworld1_birth.py
MATH-CYBER-1 theta_0 one-shot birth (PRE-REG MATH-CYBER-1-THETA0-BIRTH-0; prereg commit 6d013acf, BEFORE any weight existed). Grammar-closed tokenizer (ATOMS ids 0..39 + 256 UTF-8 byte-fallback ids = vocab 296), base diet only (micromodel_chains_shard*.jsonl + step_chains.jsonl), SEQ cap 512 (drops counted), build_model(296, ctx=4096), fp32 mps, BIRTH_SEED=9001, AdamW lr 3e-4 wd 0.01, OneCycle pct_start 0.03, clip 1.0, BS=32 nopack (length-sorted enc, per-epoch random.Random(ep) shuffle of batch starts — the historic stream), EPOCHS=3, final-epoch weights = theta_0, NO selection of any kind.

- `class GCTok` (encode)
- `main()`

### scratch/mathworld1_cayley.py
MATH-CYBER-1-RENDER-ATLAS-CAYLEY-LANDSCAPE-0 — zero-logit Cayley-graph landscape analysis of the booked render atlases (definitions frozen at RESULTS L65753; prereg L65895). Banks A (component geometry at the frozen NEAR / MAJORITY / STRONG thresholds), B (Cayley distances and widest-path barriers, set-to-set conventions), C (steepest-ascent basins per field and under the frozen lexicographic maximin tuple), D (edge-conflict field, local Pareto optimality, common-monotone paths) and K (2 x 2 similarity), run on the four discovery atlases and then unchanged on the eight fresh atlases (never pooled). No model, no logit; torch is never imported.

- `gate(cond, msg)` — Local gate (the svpbirth gate would import torch; this analysis
- `fsha(p)`
- `build_graph()`
- `bfs_dist(adj, sources, allowed=None)`
- `components(adj, S)`
- `comp_diameter(adj, c)`
- `widest(adj, field, A, Z)` — Max over endpoint pairs of the bottleneck value; ties -> ascending (a, z);
- `ascend(adj, key)` — Steepest ascent: move to the strictly better neighbor with the max key,
- `analyze(cohort, spec, adj, edges, rid, pol)`
- `pearson(x, y)`
- `spearman(x, y)`
- `main()`

### scratch/mathworld1_cayleyverify.py
Independent recount for MATH-CYBER-1-RENDER-ATLAS-CAYLEY-LANDSCAPE-0. Separate code (no import from mathworld1_cayley): rebuilds the Cayley graph from the manifest by inversion-distance-1 test (not by generator application), then for both cohorts recomputes from the policy tables: component counts and sizes at the three thresholds, R488 same-component flags and within-threshold path lengths, all anchor/optimum-set Cayley distances, widest-path bottleneck values (by threshold scan with an independent union-find connectivity check), steepest-ascent terminals and basin sizes for B and T and the joint tuple, edge-conflict counts and histogram, local-Pareto flags, monotone-path existence (both rules), and the bank-K node/edge correlations and Jaccards. Compares to DISCOVERY.json / FRESH.json; writes verify_receipt.json.

- `chk(c, m)`
- `inv_dist(p, q)`
- `main()`

### scratch/mathworld1_census.py
MATH-CYBER-1 interface census (AMENDMENT MATH-CYBER-1-DESK-0 -INTERFACE): full L4-7 pass over every legal action recorded in the frozen rung-0 ACTIVE receipts. For each of the 101 decisions the walk re-enumerates the legal set (asserting legal_action_set_hash equality row-by-row against logs/mathworld0/active.jsonl — a binding check, abort on mismatch) and, for every (parent, child) action, measures under the stock MathTokenizer (base ATOMS vocab, strict mode):

- `sha(t: str) -> str`
- `main()`

### scratch/mathworld1_cl1cost.py
MATH-CYBER-1 CLOSED-LOOP-1 SEARCH-COST-PROXY-DESK-0 — execute the frozen development desk (prereg 4dab4fc2d7cf00248d9fa59c824d1aa2526247d6, RESULTS L60564).

- `terms(s: str) -> int` — Frozen parser-free depth-0 additive-term count.
- `ic(s: str) -> int`
- `proxies(parent: str, child: str)`
- `rerank_top1(cands, key_score)` — Standing tie law: max score, ties -> smallest factor
- `_sweep_worker(level, seed, root_cur, want_children, q)` — Fork target: rebuild root, enumerate its stable legal
- `sweep_root(row, want_children)` — Fork-isolated per-root sweep; drain queue with timeout
- `main()`

### scratch/mathworld1_cl1pop.py
MATH-CYBER-1 CLOSED-LOOP-1 population builder (prereg 082d4bc6, materialization stage ONLY). Materializes, qualifies, freezes, and hashes the exact 96-root population (24 per level L4-L7; per-level deterministic seed scan from 500000 with the frozen skip-and-continue law). OUTCOME-BLIND by construction: this module imports NO checkpoint, NO scoring/ranking function, NO run_episode, NO hce, NO random policy — only sympy, make_integrate (fork-isolated: L4+ construction is the named hang class), and the engine's State/is_solved for the frozen depth-0 structural filter.

- `gate(cond, msg)`
- `fsha(p)`
- `ssha(s)`
- `_worker(level, seed, q)` — Fork target: materialize root, canonical cur, depth-0
- `materialize(level, seed, timeout=None)` — Returns (result_or_None, failure_mode_or_None). Queue is
- `build_exclusion()` — Pure in-memory build; caller creates OUTDIR and writes
- `main()`

### scratch/mathworld1_cl1run.py
MATH-CYBER-1 CLOSED-LOOP-1 JOINT-THREE-ARM-RUN-0 — execute the frozen CLOSED-LOOP-1 experiment (prereg 082a.. entry MATH-CYBER-1-CLOSED-LOOP-1-PREREG-0, prereg commit 082d4bc6ed32207a0d0b1fd5d85a56af0a9e4caf) on the sealed 96-root population (manifest sha 50c05794...).

- `fsha(p) -> str`
- `ssha(s: str) -> str`
- `rebuild_root(row)` — Root identity: sympify(sstr) is NOT an identity (reparse
- `rng_choice(root_sha, depth, k)` — Frozen C RNG law (execution-order-independent).
- `b_score_decision(model, dev, parent, acts)` — Arm B one decision: programs + factor codes + total-lp
- `run_arm(arm, root, root_sha, model, dev, sink, row_index, level)` — One episode under one arm. Streams the full trajectory
- `main()`

### scratch/mathworld1_cl1splice.py
MATH-CYBER-1 CLOSED-LOOP-1 POLICY-SPLICE-DESK-0 — execute the frozen splice prereg (96940b89d699c0478bab3e5d50358c99c36d0770, RESULTS L59878) with the two record amendments carried as factual/provenance corrections only (HEAD 62058c7e).

- `run_cell(cell, root, row, model, dev, sink, forced0)` — One splice cell. forced0 = None for anchors (natural
- `main()`

### scratch/mathworld1_cycle.py
MATH-CYBER-1 CYCLE-ESCAPE-DESK-0 (PRE-REG booked at edef875c). CYCLE-ESCAPE controller = TERMINAL-FIRST + theta_0 + per-episode memory M: State.key() -> set of action identities already emitted from that state this episode. On an EXACT repeated state, mask exactly the already-emitted identities and choose among the remainder (terminal override first, then theta_0 argmax over the remaining set; overflow law over the remaining set); no actions remaining = CYCLE_EXHAUSTED. First visits are never masked. Budget 12, charged wall 60 s, ctx 4096. Depth receipts: EXACT(d) / LOWER_BOUND(12) / CYCLE_EXHAUSTED / CENSORED / model_ctx_overflow / dead_end — never collapsed. Population: the 15 spent argmax-controller failures. Divergence color: per episode, step of first divergence from the recorded failed trajectory + cause (terminal_override v mask v none). Zero training; d(s', M) receipts are controller-hash scoped.

- `sha(t)`
- `class World` (legal)
- `class Scorer` (score, rank)
- `cycle_escape_walk(root, world, scorer, sink, eid, inject_delay_s=0.0)` — One CYCLE-ESCAPE episode. Returns episode dict.
- `recorded_hashes(eid, stage)`
- `main()`

### scratch/mathworld1_decisionatlas.py
MATH-CYBER-1-RENDER-ATLAS-DECISION-ATLAS-0 — bank J of L65753 (prereg RESULTS L66047): the state-level decision-boundary atlas of the twelve booked render atlases, read from the untracked sha-anchored chunk streams. For every checkpoint, renderer and frozen state the top action (strict top-1 over the four candidate total-sums, exact tie = TIE) is recovered, gated against the verifier-checked policy tables (T and top_census, 720 / 720), and analysed on the Cayley graph: per-state boundary edges, render-invariant states, correct-set components, SIN_LOW v COS_LOW anatomy, per-edge flip counts, pair-partner co-flip Jaccard, anchor readouts. Streams are re-hashed at entry against the booked aggregates, opened read-only, never rewritten. No model, no logit; torch is never imported (the strict top-1 rule is a verbatim local copy of scratch/mathworld1_prband2score.top1_of, whose module imports torch; the copy is checked against that module's source text at entry).

- `top1_of(scores)` — scores: dict sem->float. Returns (winner or None, tie flag,
- `check_top1_identity()`
- `sha_stream(p)`
- `parse_stream(path, limit=None)` — Returns (states, sums, counts): states[s] = {pair_id, theta, gold};
- `analyze_ck(ck, states, sums, adj, edges, pol_rows, anchors, smoke=False)`
- `main()`

### scratch/mathworld1_decisionatlasverify.py
Independent verifier for MATH-CYBER-1-RENDER-ATLAS-DECISION-ATLAS-0 (prereg RESULTS L66047). Shares no code with scratch/mathworld1_decisionatlas.py: re-hashes the twelve streams, parses them with its own loop and its own strict top-1 (exact float ties = TIE), rebuilds the Cayley graph by inversion distance, recounts per-state boundary edges, invariant states, correct-set components (own DFS), wrong-action census, per-edge flip counts and histogram, zero-flip fraction, theta medians, pair-partner and non-partner Jaccard medians, anchor action strings, and the policy-table T / B / top_census gates, then compares every quantity with the instrument's JSON. Refuses to overwrite its receipt. Writes logs/mathworld1/decisionatlas/verify_receipt.json.

- `chk(c, m)`
- `inv_dist(p, q)`
- `med(v)`
- `main()`

### scratch/mathworld1_execbench.py
MATH-CYBER-1 execution pricing under REAL K/length profiles (outside-review ask after SCOREQAL-0: the accepted path is full teacher-forced scoring; SCOREQAL's "full" bench was SERIAL B=1 repeated K times — batching was never priced). RANDOM-WEIGHT mechanics only, no capability claims.

- `class ByteFallbackTok` (encode)
- `microbatches(items, budget)` — Greedy pack (idx, ids) into padded microbatches under a
- `score_batch(model, batch, prefix_lens, dev)` — batch: list of (idx, full_ids); returns {idx: score}.
- `main()`

### scratch/mathworld1_export.py
MATH-CYBER-1 semantic corpus exporter for the axiom interchange layer (AX-MATHWORLD-REPLICA-DESK-0, axiom spec docs/specs/2026-08-22-mathworld-interchange.md frozen through their 9d4933c). Cold-process re-walk of the frozen rung-0 ACTIVE receipts that emits the SEMANTIC payloads the hash-only receipts cannot carry: sympy sstr text of every state, rule_target, and legal-set child, plus the four backend-local binding fields byte-equal to the frozen rows.

- `sha(t: str) -> str`
- `assert_frozen_world()`
- `split_label(label: str)` — (rule, rule_target sstr | None) from an enumerator label.
- `main()`

### scratch/mathworld1_frontier.py
MATH-CYBER-1 FRONTIER-DESK-0 one-deviation repairability census (PRE-REG MATH-CYBER-1-FRONTIER-DESK-0, commit 4b2ae5af).

- `sha(t: str) -> str`
- `class World` (materialize, legal)
- `class Scorer` (score, rank_candidates)
- `run_continuation(start_state, world, scorer)` — Frozen theta_0 greedy walk from start_state at the MAXIMUM
- `truncate(trace, horizon)` — Outcome of the memoized max-horizon continuation when only
- `load_recorded(eid, stage)` — Recorded FROZEN decision rows for one root, step order.
- `reconstruct(eid, root, rec, world, scorer)` — Binding replay of the recorded trajectory. Returns
- `fork_root(eid, root, rec, world, scorer, sink, max_forks_per_site=None)`
- `main()`

### scratch/mathworld1_liveness.py
MATH-CYBER-1 theta_0 CALIBRATION liveness qualification (PRE-REG MATH-CYBER-1-THETA0-BIRTH-0). Frozen test: CALIBRATION seeds 9100-9109 x L4-7 (40 episodes), 12-decision budget, 60 s per-episode wall safety cap; policy = serial B=1 full teacher-forced scoring of every legal candidate (score = sum log p over child tokens incl. terminating newline), argmax, tie-break (score, rule name, child key); overflow law: any candidate sequence > 4096 tokens -> decision unscorable, episode model_ctx_overflow. NO hce anywhere in the model arm. Bar: >= 1/40 solved; full result reported either way.

- `sha(t: str) -> str`
- `main()`

### scratch/mathworld1_longctx_census.py
MATH-CYBER-1 TRAIN-sidecar long-context exposure census (AMENDMENT MATH-CYBER-1-DESK-0-DESIGN band freeze: TRAIN = seeds 9200-9249, generated here for the first time; disjoint from CALIBRATION 9100-9109 and the ungenerated ADAPT/HOLDOUT bands).

- `main()`

### scratch/mathworld1_longctx_census2.py
MATH-CYBER-1 TRAIN-band exposure census v2 (outside-review correction of OBSERVATION MATH-CYBER-1-LONGCTX-0): the v1 census pooled ALL legal siblings at greedy-visited states — that is CANDIDATE-SCORING exposure, not training-target exposure. This re-walk of the frozen TRAIN band (seeds 9200-9249, L4-7, frozen world constants) separates two populations and adds incidence:

- `main()`

### scratch/mathworld1_matsub.py
MATH-CYBER-1 MATCHED-SUBSET-MATERIALIZE-0 — the ONE neutral paired artifact for the PDC matched population.

- `sha(t: str) -> str`
- `fsha(p) -> str`
- `vis(key: str) -> str`
- `derive_programs(item)` — One parent: (cur, {nxt: rule}) -> per-nxt canonical program
- `load_population()`
- `overlap_sets()`
- `main()`

### scratch/mathworld1_matsub2.py
MATH-CYBER-1 MATCHED-SUBSET-MATERIALIZE-0-CENSOR — amended re-materialization under the general engine-irreproducible-emission censoring law and a DETERMINISTIC hash-seed ladder.

- `pair_at_seed(cur, want, seed)`
- `alt_edge_exists(cur, nxt, seed)` — ANY current legal edge (any rule) whose child prints nxt,
- `main()`

### scratch/mathworld1_morphology.py
MATH-CYBER-1-RENDER-ATLAS-MORPHOLOGY-0 — zero-logit plateau-quotient and morphology analysis of the twelve booked render-atlas fields (definitions frozen at RESULTS L65937 / L65753; prereg L65989). Step P0 (plateau partition, quotient graph, quotient local maxima, quotient steepest ascent) runs first; then banks E (robustness radius), F (distance-to-optimum profile), H (total variation, Dirichlet energy, Laplacian spectrum, 200 string-seeded relabelings as a reference), I (Pareto-front geometry). The four discovery atlases and the eight fresh atlases are analysed separately and never pooled. Graph builder, gates, BFS and component helpers are imported from the frozen scratch/mathworld1_cayley.py (not edited). No model, no logit; torch is never imported.

- `union_find_plateaus(adj, x)` — Plateaus = connected components of equal-value induced subgraphs.
- `p0(adj, x, vertex_level_list)`
- `anchor_flow(res, anchors)`
- `radius(adj, S, v)`
- `spearman(x, y)`
- `shell_stats(vals)`
- `bank_f(adj, opt, B, T)`
- `tv_q(edges, x)`
- `spectral(U, lam, x, k_cuts)`
- `pareto(vecs)`
- `analyze(cohort, spec, adj, edges, U, lam, cay)`
- `main()`

### scratch/mathworld1_morphologyverify.py
Independent verifier for MATH-CYBER-1-RENDER-ATLAS-MORPHOLOGY-0 (prereg RESULTS L65989). Shares no code with scratch/mathworld1_morphology.py: rebuilds the Cayley graph from the manifest by inversion distance, finds plateaus with its own union-find, recounts quotient maxima, interior maxima and classes, re-runs quotient ascent, recomputes radii, the distance profile Spearman, total variation and zero-change fractions, the Laplacian spectrum through scipy.linalg.eigh (with orthonormality, reconstruction and Parseval checks), the 200 string-seeded relabelings, and the Pareto fronts, then compares every quantity with the instrument's JSON. Writes logs/mathworld1/morphology/verify_receipt.json.

- `chk(c, m)`
- `inv_dist(p, q)`
- `avg_rank(v)`
- `spearman(x, y)`
- `main()`

### scratch/mathworld1_nestedswap.py
MATH-CYBER-1-RENDER-ATLAS-NESTED-SWAP-DECOMPOSITION-0 — bank M (prereg RESULTS L66224): the 360 matched swaps of a role pair (orientation "X before Y", delta = x(r') - x(r), L66198) split exactly into 15 cells of 24 by gap and endpoint slot; sums of squares partitioned into between-gap, between-slot-within-gap and within-cell parts (identity gated), and within each cell by the role occupying each free position; gap-5 interior-order readout and gap-4 outside-role x interior-order tables for HI_D<->W; the nested decomposition on B for all 15 pairs as the frame. Discovery and fresh cohorts separately, never pooled. Graph builder, gates and pins imported from the frozen scratch/mathworld1_cayley.py. No model, no logit; torch is never imported.

- `mean(v)`
- `ss(v, m=None)`
- `cells_for(roles, idx, X, Y)` — {(g, s): [(r, r_prime, order_of_r_prime)]} in the orientation X before Y.
- `decompose(cells, x, X, Y, full=False)`
- `main()`

### scratch/mathworld1_nestedswapverify.py
Independent verifier for MATH-CYBER-1-RENDER-ATLAS-NESTED-SWAP-DECOMPOSITION-0 (prereg RESULTS L66224). Shares no code with scratch/mathworld1_nestedswap.py: own manifest read, own matched-swap cells by gap and slot, own sums of squares (total / gap / slot / within and role-at-position within cells), own gap-5 and gap-4 tables, own bar recomputation; instrument source checked against its start provenance, inputs against the instrument's entry pins and the receipt lock; refuses to overwrite its receipt.

- `chk(c, m)`
- `sha(p)`
- `mean(v)`
- `main()`

### scratch/mathworld1_pdcov.py
MATH-CYBER-1 PROGRAM-DIET-COVERAGE-0 — census: how much of theta0's EXACT historical birth diet deterministically relabels from (cur, nxt) into the fully-qualified v4 ActionProgram under the pinned engine? Zero model, zero training, zero fresh seeds, zero search evaluation, zero MAGIC.

- `sha(t: str) -> str`
- `_legal(cur: str)` — Materialize the deployed legal set for one parent string.
- `_programs_for(parent, rule, child_key)` — All v4 programs producing child_key under (rule).
- `work(item)`
- `_rt_ok(cur: str) -> bool`
- `_subtype_nomatch(parent, legal, nxt)`
- `main()`

### scratch/mathworld1_prband.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-MATERIALIZATION-0 — materialize, or mechanically NO-FIRE, the fresh N=96 prior-resistant ranking band frozen by PRE-REG MATH-CYBER-1-PRIOR-RESISTANT-EVAL-DESIGN-PREREG-0 (cb098ee5, RESULTS L62655). ZERO checkpoint access, ZERO scoring, ZERO masks, ZERO training; every law below is the prereg's.

- `build_pr()`
- `ctup(c)`
- `cand_sig(cands)`
- `sha(s)`
- `field(r, name)` — Value of |name=...| in base_signature, 'n/a' if absent.
- `gold_class(t)`
- `group_ceiling(states)` — states: list of (codes tuple-set, gold). Exhaustive over
- `global_ceiling(states)` — states: list of (codes list, gold). Every global order of the
- `ceiling_report(rows, label)`
- `main()`

### scratch/mathworld1_prband2atlas.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-ASSESSMENT-0 model-blind exhaustive global role-permutation render atlas.

- `render_id(perm)`
- `manifest()` — All 6! global role permutations in itertools order over ROLES.
- `prep_states(P)`
- `poly_degree(t)`
- `render_policy(job)` — One policy over every state; runs inside a fork worker.
- `main()`

### scratch/mathworld1_prband2atlasagg.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-SCORING-0 aggregation over the four complete checkpoint chunks (RESULTS L65585). Runs ONLY after scratch/mathworld1_prband2atlasscore.py has closed all four chunks with verdict CHUNK COMPLETE and passing RAW replay / MASK0 / anchor gates; refuses otherwise.

- `sgn(x)`
- `top1(scores)`
- `avg_rank(xs)`
- `spearman(xs, ys)`
- `iqr(v)`
- `dist(v)`
- `pareto(vecs)`
- `main()`

### scratch/mathworld1_prband2atlasfresh.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-FRESH-SEED-PREVALENCE-0 Stage-B scorer: the complete 720-policy atlas on the EIGHT frozen fresh checkpoints (adopt-not-fork of scratch/mathworld1_prband2atlasscore.py: its atlas authority / anchor / subset-digest gates, constants and MASK0 law are IMPORTED and reused; only the checkpoint source (the Stage-A freeze receipt), the replay reference (the Stage-A stream's FULL RAW rows, since the tracked raw_scores.jsonl has no fresh rows) and the anchor expectations (Stage-A T/B of index 12 and 488) differ). Checkpoint-major in freeze-receipt order, ascending atlas_index, per-policy flush, chunk receipts with stream sha, partial chunks set aside without authority, LP vectors on the frozen 16-policy subset only.

- `main()`

### scratch/mathworld1_prband2atlasfreshagg.py
Stage-B aggregation for RENDER-ATLAS-FRESH-SEED-PREVALENCE-0 (adopt-not-fork of scratch/mathworld1_prband2atlasagg.py: same metric, maximin, tier, optimum, near-set, regret, Pareto, Spearman, basin-width and anatomy code paths, applied to the EIGHT fresh checkpoints; plus the prevalence readouts, R488's position in each fresh atlas, and the twelve-checkpoint descriptive SET intersections computed against the discovery policy table without pooling scores). Refuses unless all eight chunks are CHUNK COMPLETE with passing replay / MASK0 / anchor gates.

- `pareto(vecs)` — Nondominated set over vectors of ANY common length (the
- `main()`

### scratch/mathworld1_prband2atlasfreshverify.py
Independent verifier for RENDER-ATLAS-FRESH-SEED-PREVALENCE-0 (adapted from scratch/mathworld1_prband2atlasverify.py; imports no aggregate function). From the eight chunk streams, the discovery policy table, the freeze receipt and the Stage-A stream alone: completeness (720 x 96 x 4 FULL + 16 x 96 x 4 MASK0 per chunk), every T / B in the fresh policy table, Stage-A replay of index 12 (both writes) exact, MASK0 spread, LP re-sum on every lps-bearing row and the lps policy set == frozen 16, anchor reproduction of 12 and 488 against the Stage-A aggregate, fresh maximin winner and tie set, tiers over 8, optima / near sets / 8-way intersection, R488 ranks, regret winner, Pareto fronts, all 28 Spearman pairs, basin counts, twelve-way tier counts and near intersection, priors.

- `chk(c, m)`
- `sha(p)`
- `ranks(v)`
- `rho(x, y)`
- `main()`

### scratch/mathworld1_prband2atlasscore.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-SCORING-0 execution scorer (adopt-not-fork of scratch/mathworld1_prband2cf.py).

- `sgn(x)`
- `load_atlas(P)` — Atlas authority gates; returns manifest rows, policies rows,
- `main()`

### scratch/mathworld1_prband2atlasverify.py
Independent verifier for MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-SCORING-0.

- `chk(cond, msg)`
- `sha(p)`
- `ranks(v)`
- `rho(x, y)`
- `main()`

### scratch/mathworld1_prband2branch.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-PRODUCTION-DESIGN-ASSESSMENT-0 — READ-ONLY census over the burned V2 desk artifact (logs/mathworld1/prband2desk/bases.jsonl): every variant x e_lo branch cell (six), with roles taken from the persisted source-term / guessed-A semantics, the branch's own correct-guess coordinates, the authoritative full-legal-set teacher, strict classification by theta, exact cand_sig_id capacity, and the state-blind fixed-ranking ceiling under balance. Plus the exact training-support matrix for (i_unprod, I, ordinal in {0,1}, term_index 0..5) from the two pinned training files (74,860 rows): whole-coordinate, rule+param, rule+site, program_text counts, FACTOR and PARAM-FIRST codes with per-position symbol counts. No parent generated, no rule call, no model. Writes logs/mathworld1/prband2desk_verify/branch_census.json and support_matrix.json (refuse-if-exists).

- `fsha(p)`
- `tup(c)`
- `branch(rows, vt, e_lo)`
- `main()`

### scratch/mathworld1_prband2cf.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-NUISANCE-COUNTERFACTUAL-0 execution scorer (adopt-not-fork of scratch/mathworld1_prband2score.py).

- `sgn(x)`
- `view_gates(P, views)` — Frozen pre-score artifact gates, per view, 96/96 (or the smoke
- `classify(dR, dK, dL, g)` — Frozen per-state flags and class.
- `main()`

### scratch/mathworld1_prband2cf_verify.py
Independent verifier for MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2- NUISANCE-COUNTERFACTUAL-0. Reconstructs every aggregate from the raw per-token lps in logs/mathworld1/prband2cf/cf_scores.jsonl with its own code (no scorer aggregate function imported), and checks:

- `sha(s)`
- `sgn(x)`
- `main()`

### scratch/mathworld1_prband2desk.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-CROSSOVER-DESK-0 — execute the frozen controlled-crossover feasibility desk (PRE-REG ...V2-CROSSOVER- DESK-0, 488e8b23, RESULTS L63579). ZERO checkpoint access, ZERO scoring, ZERO training, ZERO production materialization.

- `build_desk()`
- `smoke_bases()`
- `hce_of(expr)`
- `anatomy(base, D, v)` — Per-candidate recomputation + i_unprod role trace.
- `classify(prim, block_ok, e_lo)`
- `main()`

### scratch/mathworld1_prband2desk_verify.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-CROSSOVER-DESK-0 — INDEPENDENT VERIFIER. Reconstructs the frozen desk (PRE-REG 488e8b23) from raw WITHOUT importing any aggregate from the driver: own bank enumeration, own base/burn uniqueness, own overlap sets, a FULL re-qualification of all 192 parents (qualify_parent), own term ordering + role trace, own signature function, own HCE from child expressions, own min_hce_ties, own strict A/B classification, own B1-B7 and decision, own robustness census; then compares against the driver's per-row artifacts. Zero checkpoint access. Writes logs/mathworld1/prband2desk_verify/verify_receipt.json.

- `check(cond, msg)`
- `h(s)`
- `tup(c)`
- `sig_of(cands)`
- `hce(e)`
- `main()`

### scratch/mathworld1_prband2fresh.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-FRESH-SEED-0 Stage-A validation scorer (adopt-not-fork of the atlas scorer scratch/mathworld1_prband2atlasscore.py, RESULTS L65695).

- `sgn(x)`
- `load_model(path, sha_exp, dev)`
- `metrics(sc, states, pairs)` — sc: {state_i: {sem: sum}}. Explicit pair_id join.
- `main()`

### scratch/mathworld1_prband2freshagg.py
Frozen Stage-A analysis for RENDER-ATLAS-FRESH-SEED-0 (RESULTS L65695). Reads the scorer receipt and the raw score stream (FULL rows), recomputes every metric from the sums with an explicit pair_id join, and writes aggregate.json: per checkpoint RAW / R488 T, B, A0, B0, ties, censuses, deltas; seed-pair minima and deltas; MAJORITY floor labels, PAIR-MAJORITY count / 4 and the frozen transfer label; secondary tiers; sign-only RAW comparator; the seven registered priors adjudicated; MASK0 sanity carried from the receipt. Never pools old with fresh; never pools to N = 768.

- `main()`

### scratch/mathworld1_prband2freshfreeze.py
FRESH-CHECKPOINT FREEZE RECEIPT for RENDER-ATLAS-FRESH-SEED-0 (RESULTS L65695). Written only after all four fresh training receipts exist; records, for 4 seeds x 2 representations, the checkpoint path, sha256, attempt, init sha, training instrument commit and sha, adopted-instrument sha, runtime, and the training receipt sha. Refuse-if-exists. No model is opened.

- `fsha(p)`
- `main()`

### scratch/mathworld1_prband2freshprompts.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-FRESH-SEED-0 model-blind validation prompt extraction (prereg-time instrument).

- `_no_load(*a, **k)`
- `main()`

### scratch/mathworld1_prband2freshverify.py
Independent verifier for RENDER-ATLAS-FRESH-SEED-0 Stage A. Reconstructs from the raw score stream alone (no scorer / aggregator import): 16 FULL cells and 16 MASK0 cells complete, explicit pair_id pairing, T / B / A0 / B0 / ties, RAW-R488 deltas, MAJORITY and PAIR-MAJORITY, secondary tiers, comparator labels, priors, MASK0 sanity, old-checkpoint replay (exact) with join == adjacency, LP re-sum on every row, checkpoint sha binding to the freeze receipt. Writes verify_receipt.json.

- `chk(c, m)`
- `sha(p)`
- `main()`

### scratch/mathworld1_prband2nuis.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-NUISANCE-COUNTERFACTUAL-ASSESSMENT-0 render-only view assessment (model-blind desk).

- `_no_load(*a, **k)`
- `classify_terms(f)` — Six integrand terms -> {role: term}, plus family roles.
- `render(terms)` — Join term strings the way SymPy's printer does: unary minus
- `view_string(order, table, D)`
- `surface(cur_v, order_terms)`
- `check_view(row, parent, f, cur_v)` — Parse + identity + candidate-law reproduction for one view.
- `ceiling(states, feat)` — Best fixed-class mapping feature-value -> theta: top-1 count
- `main()`

### scratch/mathworld1_prband2prod.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-PRODUCTION-MATERIALIZATION-0 — execute the frozen production prereg (PRE-REG ...V2-PRODUCTION-0, fd78a82b, RESULTS L64343). ZERO checkpoint access, ZERO scoring, ZERO training. Adopt-not-fork of scratch/mathworld1_prband2desk.py (skeleton, qualification, anatomy, signature, burn sets).

- `build_horizon()`
- `smoke_horizon()`
- `burned_sets()`
- `support_check()`
- `arm_gates(v, target_A, target_B, witness_id, witness, expect)` — Section C gates on one qualified arm's anatomy row. Returns
- `main()`

### scratch/mathworld1_prband2prod_verify.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-PRODUCTION-MATERIALIZATION-0 — INDEPENDENT VERIFIER. Reconstructs the frozen production design (PRE-REG fd78a82b) from raw without importing the producer's selection, ceiling, or decision code (shared rule engine, qualify_parent and the codecs are allowed): own horizon and 72 pair keys, own 432-parent burn census and uniqueness, own overlap checks from the authoritative sources, full re-qualification of all 432 parents, own signature function, own HCE from child expressions, own unique-teacher / gap / mapping gates, own pair eligibility, own pair_sha selection, own 24-order theorems, own encoding roundtrips, own companion mapping; then compares to the producer's per-row artifacts. Writes logs/mathworld1/prband2prod_verify/ verify_receipt.json (refuse-if-exists), recording its own commit and file sha.

- `check(cond, msg)`
- `h(s)`
- `tup(c)`
- `sig_of(cands)`
- `hce(e)`
- `rows(p)`
- `main()`

### scratch/mathworld1_prband2score.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-SCORING-EXECUTION-0 — execute the frozen scoring prereg (PRE-REG ...V2-SCORING-0, ee9dfa5c, RESULTS L64865) on the frozen RAW N=96 matched-pair primary artifact. Adopt-not-fork: the token-lp law is scratch/mathworld1_respath.py masked_token_lps (the svpfoheld token_lps law plus the loop-skip block mask; mask 255 = FULL, mask 0 = MASK0), the model load law is svpfoheld's (build_model(340, ctx=4096), weights_only load, param count gate, eval, mps). No new scoring semantics.

- `fsha(p)`
- `ctup(c)`
- `top1_of(scores)` — scores: dict sem->float. Returns (winner or None, tie flag,
- `baselines(P)`
- `cell_metrics(rows_cell, P, arm)` — rows_cell: {state_idx: {sem: {'sum':..}}}. P: population rows.
- `main()`

### scratch/mathworld1_prband2score_verify.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-SCORING-EXECUTION-0 — INDEPENDENT METRIC RECONSTRUCTION from the raw per-token log-prob receipt (logs/mathworld1/prband2score/raw_scores.jsonl). Imports nothing from the scorer: own 9-token sums, own semantic association, own strict top-1 / SCORE-TIE, own A/B accuracy, pair classes, top-action switches, target margins d = S(A0) - S(B0), flip classes with the frozen 1e-05 noise bound, MASK0 spreads and sanities, FULL-v-MASK0 tables, the 2 x 2 matrix, and the F0 / F_LEN / F_SIGN / F_ORDER baselines from the frozen primary artifact. Writes logs/mathworld1/prband2score_verify/verify_receipt.json.

- `check(c, m)`
- `fsha(p)`
- `main()`

### scratch/mathworld1_prband_anat.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-MATERIALIZATION-0 — descriptive census anatomy of the NO-FIRE horizon (read-only over logs/mathworld1/prband/horizon_census.jsonl; no law, no selection, no model). Writes logs/mathworld1/prband_verify/anatomy.json (refuse-if-exists): per-signature gold census, lowest-index rule counts and exception shapes, within-k co-occurrence, parity-v-k alignment, gold-class-v-k table, the a-states of the two mixed signatures, and the companion (after) side of the same quantities.

- `side(rows, pick)`
- `main()`

### scratch/mathworld1_prband_hce.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-V2-CROSSOVER-ASSESSMENT-0 — candidate-level HCE anatomy of the burned V1 horizon, recomputed from the persisted child expressions in logs/mathworld1/prband/qualified_blocks.jsonl (read-only; no new parent, no rule call, no model). For every variant of every block: every i_unprod candidate's HCE terms (unsolved atoms, count_ops, plies constant), the winner's HCE gap, tie count, whether the winner is the lowest term index / smallest child ops / smallest residual ops, and per-candidate structure (guessed A, residual r, the source term f.args[i], its monomial degree and whether it is the T'-type term). Writes logs/mathworld1/prband_verify/hce_anatomy.jsonl + summary json.

- `unsolved(e)`
- `main()`

### scratch/mathworld1_prband_verify.py
MATH-CYBER-1 PRIOR-RESISTANT-EVAL-MATERIALIZATION-0 — INDEPENDENT VERIFIER. Reconstructs the frozen design (PRE-REG ...-DESIGN- PREREG-0, cb098ee5) from the RAW materialization artifacts under logs/mathworld1/prband/ WITHOUT reusing the selector's derived tables: own horizon enumeration, own signature function, own bucket / capacity / walk / selection, own ceiling enumeration, own overlap sets, and a full re-qualification (qualify_parent) of every selected primary and companion parent. Zero checkpoint access, zero scoring. Writes logs/mathworld1/prband_verify/ verify_receipt.json (refuse-if-exists). PRBAND_VERIFY_DIR overrides the input directory (smoke self-test); PRBAND_SMOKE=1 makes the smoke-only deviations report-only.

- `check(cond, msg)`
- `h(s)`
- `sig_of(cands)` — Independent signature: 5-tuples from the candidate rows,
- `rows(p)`
- `main()`

### scratch/mathworld1_regret.py
MATH-CYBER-1 REGRET-LDS-DESK-0 (PRE-REG booked at 5e7c2cbc). Rank-weighted limited-discrepancy GRAPH search over the realized world snapshot: edge cost = rank-1 (rank-only, never raw scores; no cross-parent score comparison), frontier popped by (path_discrepancy, path_depth, State.key()), TERMINAL-FIRST hard override at expansion (terminal edges cost 0 and carry rank tag "T"), depth cap 12 (nodes at depth 12 never expand), transposition table on full State.key() with the registered strictly-lower-cost reopen law, overflow-unscorable states book state-censored (search continues), 300 s charged instrument wall per episode, unique-expansion ladder 12/24/48/96 with primary read at 96. Zero training; frozen theta_0 ranks siblings only.

- `sha(t)`
- `class World` (legal)
- `class Scorer` (score, rank)
- `regret_search(root, world, scorer, sink, eid, inject_delay_s=0.0)` — One REGRET-LDS episode. Returns episode dict.
- `_root_edge(table, k)` — First edge under the root on k's current backpointer
- `_path(table, solved)`
- `_finish(eid, outcome, solved, stats, charged, sink, ladder_solves, table)`
- `main()`

### scratch/mathworld1_regret_walllift.py
MATH-CYBER-1 REGRET-WALLLIFT-0 (PRE-REG booked at d30e84f4). Closure re-read of the three REGRET-LDS-DESK-0 wall-censored roots under a lifted 3600 s emergency wall, with world successor-materialization time and theta_0 scoring time accumulated SEPARATELY (their sum is the charged wall the kill checks). Every search law preserved from the parent (mathworld1_regret.py): Rank-weighted limited-discrepancy GRAPH search over the realized world snapshot: edge cost = rank-1 (rank-only, never raw scores; no cross-parent score comparison), frontier popped by (path_discrepancy, path_depth, State.key()), TERMINAL-FIRST hard override at expansion (terminal edges cost 0 and carry rank tag "T"), depth cap 12 (nodes at depth 12 never expand), transposition table on full State.key() with the registered strictly-lower-cost reopen law, overflow-unscorable states book state-censored (search continues), 3600 s emergency wall per episode, unique-expansion ladder 12/24/48/96 with primary read at 96. Zero training; frozen theta_0 ranks siblings only.

- `sha(t)`
- `class World` (legal)
- `class Scorer` (score, rank)
- `regret_search(root, world, scorer, sink, eid, inject_delay_s=0.0)` — One REGRET-LDS episode. Returns episode dict.
- `_root_edge(table, k)` — First edge under the root on k's current backpointer
- `_path(table, solved)`
- `_finish(eid, outcome, solved, stats, walls, sink, ladder_solves, table, scorer)`
- `main()`

### scratch/mathworld1_respath.py
MATH-CYBER-1 RESIDUAL-PATH-CENSUS-0 — exhaustive 2^8 = 256 whole-block passthrough census (frozen prereg 5b48c02a2c32a1f72f385f4c0e36cbdc279cb73b, RESULTS L61222).

- `fsha(p) -> str`
- `ctup(c)`
- `load_pop(pop)`
- `masked_token_lps(model, dev, cur, conts, mask_id)` — token_lps law with a whole-block mask: skipped blocks
- `heldout_ref_top1(arm)` — Re-derive per-state top-1 from the frozen heldout raw
- `calibration_ref_top1(arm)`
- `score_state(lps, pop, label)` — Per-state scores + top1 + rr + margin under the
- `main()`

### scratch/mathworld1_respath20.py
MATH-CYBER-1 RESIDUAL-PATH-ROUTING-REPLICATION-0 — the seed-20001 replication of the exhaustive 256-mask census (frozen prereg 5d69d303d8a355f9719b0bb4242ed686b2d9fc09, RESULTS L61903). Adopt-not-fork copy of the results-cited scratch/mathworld1_respath.py: the ONLY deltas are the five frozen seed-20001 reference pins, the four booked baseline totals, the fresh namespace, and the ADDED calibration score-drift rider registered in the prereg.

- `fsha(p) -> str`
- `ctup(c)`
- `load_pop(pop)`
- `masked_token_lps(model, dev, cur, conts, mask_id)` — token_lps law with a whole-block mask: skipped blocks
- `heldout_ref_top1(arm)` — Re-derive per-state top-1 from the frozen heldout raw
- `calibration_ref_top1(arm)` — Also returns per-state reference sum_lp lists for the
- `score_state(lps, pop, label)` — Per-state scores + top1 + rr + margin under the
- `main()`

### scratch/mathworld1_retrolabel.py
MATH-CYBER-1 RETRO-LABELER-QUAL-0 — failure-triggered retrospective-credit labeler, mechanism qualification on outcome-spent data (PRE-REG MATH-CYBER-1-RETRO-LABELER-QUAL-0, booked at 61fdbc96).

- `sha(t: str) -> str`
- `class World` (legal)
- `class Scorer` (score, rank_candidates)
- `terminal_first_walk(root_state, world, scorer, budget, inject_delay_s=0.0)` — One frozen TERMINAL-FIRST + theta_0 walk. steps keep the
- `label_episode(eid, stage, root, world, scorer, sink, inject_fork_step=None)`
- `main()`

### scratch/mathworld1_rolecensus.py
MATH-CYBER-1-RENDER-ATLAS-ROLE-CENSUS-0 — bank G of L65753 (prereg RESULTS L66095): the role-position / order-grammar census of the twelve booked render atlases. Model-free conditioning of the booked T, B, A0_correct and B0_correct on where each of the six structural term roles sits in the rendering: role x position means, W-position and negative-bearing-role censuses, precedence and adjacency effects, an additive role-position least-squares fit, and the local probe of the 120 Cayley edges moving W from position 0 to position 1. Discovery and fresh cohorts separately, never pooled. Graph builder, gates and pins imported from the frozen scratch/mathworld1_cayley.py. No model, no logit; torch is never imported.

- `load_roles()`
- `design(pos, w_only=False)`
- `r2(X, y)`
- `analyze_ck(ck, rows, roles, pos, edges)`
- `main()`

### scratch/mathworld1_rolecensusverify.py
Independent verifier for MATH-CYBER-1-RENDER-ATLAS-ROLE-CENSUS-0 (prereg RESULTS L66095). Shares no code with scratch/mathworld1_rolecensus.py: own manifest read, own role-position means, precedence and adjacency effects, own least squares through the normal equations with a pseudo-inverse, own W-first-to-second edge list by inversion distance, own family censuses, own bar recomputation; pins the instrument source against its start provenance and every input against the instrument's entry pins; refuses to overwrite its receipt.

- `chk(c, m)`
- `inv_dist(p, q)`
- `main()`

### scratch/mathworld1_scoreqal.py
MATH-CYBER-1 cached-scorer qualification + runtime microbench (AMENDMENT MATH-CYBER-1-SUBSTRATE-DESK-0-KV registration). NO TRAINED MODEL: a fresh random-weight MicroLM (seeded birth, BIRTH_SEED=77, stock base vocab) is the instrument — the qualification tests SCORER MECHANICS, not capability.

- `full_score(model, ids_prefix, ids_child, dev)`
- `cached_score(model, past, prefix_len, ids_child, dev)` — past = KV of the causal prefix prefill; T=1 steps only.
- `main()`

### scratch/mathworld1_srepr_export.py
MATH-CYBER-1 SREPR-EXPORT-0 — versioned srepr interchange re-export of the frozen rung-0 corpus (per outside GO 2026-08-24).

- `sha(t: str) -> str`
- `fsha(p: Path) -> str`
- `assert_frozen_world()`
- `split_label(label: str)`
- `_build(node)`
- `srepr_inverse(s: str)` — Exact inverse of sp.srepr on this corpus: rebuilds the expr
- `qualified_srepr(st: State) -> str` — State.key() with the round-trip identity asserted, or abort.
- `main()`

### scratch/mathworld1_stateobs.py
MATH-CYBER-1 STATE-OBSERVABILITY-DESK-0 — is the evaluation structure that str(expr) omits ACTION-RELEVANT on the 26 SREPR-newly-bound decisions, or interchange-only?

- `sha(t: str) -> str`
- `legal_profile(expr)` — (label multiset, child-key multiset, terminal key set,
- `diff_fields(pe, pv, chosen_hash)` — Names of behavioral fields that differ between the two
- `main()`

### scratch/mathworld1_substrate_desk.py
MATH-CYBER-1 fresh-substrate desk (no model loaded, no vocab shipped): price a GRAMMAR-CLOSED tokenizer — the existing ATOMS multi-char vocabulary plus a deterministic single-byte fallback token per uncovered character — against (a) the 725 calibration actions of the frozen rung-0 trajectories and (b) the standing MathNative base training diet.

- `sha(t: str) -> str`
- `main()`

### scratch/mathworld1_svpadj.py
MATH-CYBER-1 SVP-ADJUDICATION-0 — mechanical scoring of the completed STATE and PROGRAM births on the frozen 72-decision primary band under the SVP-DESIGN-0 law. Zero training, zero generation, zero world/sympy anywhere: frozen candidate BYTES are teacher-force scored, nothing else.

- `protect_9001_adj()` — The booked seed-9001 adjudication artifacts stay
- `fsha(p) -> str`
- `mcnemar_exact(b, c)` — Exact two-sided binomial McNemar. b = only-A-correct,
- `score_decision(model, dev, cur, conts)` — Teacher-force one decision: one batch, all candidates.
- `rank_metrics(scores, label_idx)` — Pessimistic top-1 + rank of the labeled candidate.
- `main()`

### scratch/mathworld1_svpbirth.py
MATH-CYBER-1 SVP-BIRTH-0 — the paired STATE-v-PROGRAM birth driver (production) + the path-isolated MPS backward smoke.

- `gate(cond, msg)` — Hard exit that survives python -O (never a bare assert).
- `fsha(p) -> str`
- `sha_b(b: bytes) -> str`
- `batch_plan(row_ids)` — The SVP-DESIGN-0 target-blind law, verbatim.
- `encode_row(r, view)`
- `make_batch(rows, view, dev)`
- `masked_loss(logits, ids, mask)`
- `load_arms(dev)`
- `protect_9001()`
- `preflight()`
- `env_block(dev)`
- `make_opt(model, total_steps)`
- `train_step(model, opt, sched, ids, mask)`
- `smoke()`
- `production()`

### scratch/mathworld1_svpcalscore.py
MATH-CYBER-1 SVP-GRID-CALIBRATION-SCORE-15001 — ONE scoring run of the two sealed seed-15001 checkpoints on the frozen COVERED-CALIBRATION artifact ONLY. This file has ZERO path or string dependency on the sealed test artifact: it opens exactly covered_calibration.jsonl (sha-gated), and the sealed sibling is neither named nor read anywhere here. Zero training, zero checkpoint mutation, zero sympy, zero legal-set/HCE recomputation; frozen candidate bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpcalscore16.py
MATH-CYBER-1 SVP-GRID-CALIBRATION-SCORE-16001 — ONE scoring run of the two sealed seed-16001 checkpoints on the frozen IN-SUPPORT COVERED-CALIBRATION artifact ONLY (96 covered-I0 strict states over {t2,t3} x {c-IN,c-OUT}). This file has ZERO path or string dependency on the sealed test artifact or the secondary robustness artifact: it opens exactly covered_calibration.jsonl (sha-gated pre- and post-run) and the sealed siblings are neither named nor read anywhere here. Zero training, zero checkpoint mutation, zero sympy; frozen candidate bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpcalscore17.py
MATH-CYBER-1 SVP-GRID-CALIBRATION-SCORE-17001 — ONE scoring run of the two sealed seed-17001 checkpoints on the frozen IN-SUPPORT COVERED-CALIBRATION artifact ONLY (96 covered-I0 strict states over {t2,t3} x {c-IN,c-OUT}). This file has ZERO path or string dependency on the sealed test artifact or the secondary robustness artifact: it opens exactly covered_calibration.jsonl (sha-gated pre- and post-run) and the sealed siblings are neither named nor read anywhere here. Zero training, zero checkpoint mutation, zero sympy; frozen candidate bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpcalscore18.py
MATH-CYBER-1 SVP-GRID-THREE-ARM-CALIBRATION-SCORE-18001 — ONE scoring run of the three sealed seed-18001 checkpoints (FACTOR / HASH-P1 / HASH-P2) on the frozen covered-calibration artifact ONLY (af1a4aa1..., the same 96 covered-I0 strict states scored by the 16001/17001 chain). Applies the frozen ALL-THREE competence gate of PERMUTATION-REPLICATION-PREREG-0 (7976613b): per arm c-IN covered >= 36/48 AND c-OUT covered >= 36/48 AND no {term x regime} cell < 12/24 — ALL THREE arms pass => CALIBRATION FIRED (a later explicit GO gains the KNOWN-SET permutation heldout authority); ANY arm fails ANY bar => PERMUTATION-REPLICATION-NOT-REACHED, STOP, no heldout for any subset, no rescue, no threshold change. Twelve arm x term x regime cells reported. Calibration differences across arms are DESCRIPTIVE ONLY — a gate, not a representation contest.

- `fsha(p) -> str`
- `ctup(c)`
- `rederive_p2_realization_sha()`
- `main()`

### scratch/mathworld1_svpchal.py
MATH-CYBER-1 SVP-STRICT-GRID-CHALLENGE-DESIGN-0 — materialize + qualify the FINAL prospective strict-recombination challenge under the frozen law (prereg committed with this driver BEFORE any byte is generated). Zero model/checkpoint access, zero inference; scoring happens under the NEXT GO only.

- `fsha(p) -> str`
- `build_horizon()`
- `qualify_parent(f_t, D)` — svpeval3-mirrored candidate law on one constructed parent.
- `main()`

### scratch/mathworld1_svpchal2.py
MATH-CYBER-1 SVP-STRICT-GRID-CHALLENGE-DESIGN-1 — successor to the booked DESIGN-0 NO-FIRE: SAME matched-grid scientific and inferential law re-registered unchanged, larger completely fresh constructor horizons, one materialization, qualify, mechanical fill gate, mechanical selection, frozen challenge bytes. Zero model/checkpoint access; scoring is a separate GO. DESIGN-0 stays booked as a legitimate preregistered NO-FIRE, and its 240 bases (720 parent variants) are BURNED here alongside the 566 pilot parents.

- `build_horizon1()`
- `smoke_horizon()` — Six BURNED DESIGN-0 bases, one per {family x term}, first
- `main()`

### scratch/mathworld1_svpchalscore.py
MATH-CYBER-1 SVP-STRICT-GRID-CHALLENGE-SCORE-0 — ONE joint scoring run: the three sealed seed-12001 checkpoints scored on the frozen DESIGN-1 challenge bytes under the preregistered law (274310c2). Zero training, zero checkpoint mutation, zero challenge regeneration, zero sympy, zero legal-set re-enumeration, zero HCE recomputation; frozen candidate bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpcode.py
MATH-CYBER-1 SVP-CODE-QUALIFY-0 — the FACTOR-OPAQUE / HASH-OPAQUE encoding pair, defined and qualified BEFORE any birth prereg or third-band materialization. Zero training, zero checkpoint access, zero new band.

- `fsha(p) -> str`
- `in_domain(rule, sk, so, pk, pi)`
- `factor_symbols(rule, sk, so, pk, pi)` — F(A): 8 base-8 symbols, factor boundaries preserved.
- `factor_decode(sym)`
- `sym_to_int(sym)`
- `int_to_sym(v)`
- `_round(i, x)`
- `feistel(v, inverse=False)`
- `hash_symbols(rule, sk, so, pk, pi)`
- `hash_decode(sym)`
- `main()`

### scratch/mathworld1_svpcovdesk.py
MATH-CYBER-1 SVP-ACTION-COVERAGE-DESK-0 — outcome-independent census of exact semantic whole-action tuple coverage: training target actions (73,324 rows) onto the labeled and all-candidate actions of BOTH frozen eval bands. No model scores consumed, no model loaded, no training. Prices whether an OPAQUE whole-action categorical code would confound the causal control with OOV exposure.

- `fsha(p) -> str`
- `tup(d)`
- `band_census(path, n_expected, train_tup, train_txt)`
- `main()`

### scratch/mathworld1_svpdcl.py
MATH-CYBER-1 SVP-DECODE-CONSTRAINT-LADDER — LEGAL-TRIE GREEDY (L) instrument, the ONE new measurement of the frozen U -> L -> R ladder (prereg DECODE-CONSTRAINT-LADDER-PREREG-0, commit 3b5f1742). U and R are FROZEN AUTHORITIES, never rerun.

- `gate(cond, msg)`
- `fsha(p)`
- `ctup(c)`
- `serialize(arm, fc)` — Candidate serialization from the stored factor_code.
- `load_pop(which)`
- `rank_vectors()`
- `load_u()` — Frozen U authority: per (seed, arm, pop, block).
- `u_exclusion_gate(u, popB)`
- `support_matrix()`
- `qual_main()`
- `run_main()`
- `main()`

### scratch/mathworld1_svpdesign.py
MATH-CYBER-1 STATE-v-PROGRAM DESIGN-0 — design-qualification smoke harness. Verifies the five frozen design mechanisms with ZERO training: (1) frozen-init determinism + pin, (2) target-blind batch-plan determinism, (3) sequence-cap census, (4) prefix-masked per-row-normalized CE arithmetic v an independent hand loop, (5) one forward pass per arm (no backward, no optimizer).

- `sha_bytes(b: bytes) -> str`
- `fsha(p) -> str`
- `state_bytes(model) -> bytes`
- `batch_plan(row_ids)` — Target-blind plan: row_id-sorted, per-epoch seeded shuffle,
- `masked_loss(logits, ids, mask)` — Prefix-masked per-row-normalized continuation CE.
- `encode_row(tok, r, view)`
- `main()`

### scratch/mathworld1_svpdiet.py
MATH-CYBER-1 SVP-GRID-DIET-DESIGN-0 — balanced covered-grid TRAINING augmentation + a completely fresh, separately sealed calibration/heldout evaluation pair for the i_unprod site x term grid. ZERO model/checkpoint access; the paired birth is the next GO. The two held-out whole actions (i_unprod I1 term_index 2 and 3) receive ZERO training target rows — hard-gated at emission and re-gated over the final bytes.

- `f3_bases(tag, Ps, Cs, polys)`
- `f4_bases(tag, P1s, freqs)`
- `d0_qualified_by_stratum()` — (family, term) -> qualified DESIGN-0 blocks sorted by
- `smoke_slice(terms)`
- `chosen_cand(row)`
- `emit_train_row(fam, sig, variant, D, vrow)`
- `main()`

### scratch/mathworld1_svpdiet2.py
MATH-CYBER-1 SVP-GRID-EVAL-DESIGN-1 — EVAL-ONLY successor to the booked SVP-GRID-DIET-DESIGN-0 EVAL NO-FIRE (CH-F4|t2 22 v N=24). The frozen augmentation / manifest / batch plan / calibration gate / scoring law / seeds are untouched; this GO materializes ONLY the fresh calibration/heldout pair under the verbatim matched-block law. ZERO model/checkpoint access.

- `smoke_slice()`
- `main()`

### scratch/mathworld1_svpdiet3.py
MATH-CYBER-1 SVP-GRID-IN-SUPPORT-CONFIRMATORY-DESIGN-0 — materialize the fresh successor confirmatory eval envelope with polynomial-form nuisance held INSIDE demonstrated training support (the CH-F3-NUISANCE-DESK-0 mechanism answer), plus the independent P-OUT covered-robustness artifact. ZERO training, ZERO scoring, ZERO checkpoint access; seed-16001 is a later GO. The old sealed heldout stays retired and is not named here.

- `build_f3(tag, Ps, Cs, kpolys)`
- `smoke_slice()`
- `main()`

### scratch/mathworld1_svpeval.py
MATH-CYBER-1 SVP-EVALBAND-0 — materialize + qualify the frozen primary evaluation band (seeds 9600-9619 x L4-L7, 80 episodes) under the exact 101-corpus trajectory law (mathworld0 greedy-hce, 12-decision budget, 60s wall cap), emitting a SEMANTIC treatment-neutral candidate artifact: every legal candidate carries child_sstr AND its canonical FINAL ActionProgram + program_text. Zero model, zero training.

- `sha(t: str) -> str`
- `fsha(p) -> str`
- `run_episode(root)` — The 101-corpus ACTIVE law verbatim: greedy-hce, 12-decision
- `stable_legal_set(state)` — COMPLETE-LEGAL-SET operational law: enumerate twice with a
- `derive_program(parent, rule, child_key, accepted)` — AX-FIXTURE program derivation, keyed by exact child key.
- `main()`

### scratch/mathworld1_svpeval2.py
MATH-CYBER-1 SVP-GENERALIZATION-BAND-0 — materialize + qualify the SECOND, untouched task-sampling evaluation band (seeds 9700-9719 x L4-L7, 80 episodes) under the exact SVP-EVALBAND-0 trajectory law (mathworld0 greedy-hce, 12-decision budget, 60s wall cap), before ANY trained model touches it. Zero model inference, zero training.

- `fsha(p) -> str`
- `main()`

### scratch/mathworld1_svpeval3.py
MATH-CYBER-1 SVP-FACTOR-HASH-DESIGN-0 — materialize + qualify the THIRD untouched evaluation band (seeds 9800-9819 x L4-L7, 80 episodes) under the exact first-band trajectory law, with the qualified FACTOR/HASH code bars added. Zero model inference, zero training, zero checkpoint access.

- `fsha(p) -> str`
- `main()`

### scratch/mathworld1_svpfbcredit.py
MATH-CYBER-1 SVP-FIELD-BLOCK-CREDIT-DESK-0 — POSTHOC DESCRIPTIVE mechanism desk over the two EXISTING raw stage-3 token-score artifacts (seed 19001 svpfoheld + seed 20001 svpfoheld20). No model inference, no training, no new scoring, no new population; seeds never pooled. Families:

- `fsha(p)`
- `cums(vecs)`
- `gold_top(cum, li, k)`
- `margin(cum, li, k)`
- `q(vals)`
- `med(vals)`
- `main()`

### scratch/mathworld1_svpfhadj.py
MATH-CYBER-1 SVP-FACTOR-HASH-SCORE-0 — ONE joint scoring run: the three sealed seed-12001 checkpoints (CANONICAL-340 / FACTOR / HASH) teacher-force scored on the frozen third band (69 primary decisions) under the preregistered law. Zero training, zero generation, zero sympy, zero re-enumeration; frozen candidate bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpfhbirth.py
MATH-CYBER-1 SVP-FACTOR-HASH-BIRTH-0 — the frozen three-arm mechanism birth: CANONICAL-340 / FACTOR-OPAQUE / HASH-OPAQUE from ONE bit-identical shared vocab-340 init (seed 12001), one target-blind batch plan, one frozen optimization law. ZERO scoring; no dependency on the third band anywhere in this file.

- `fsha(p) -> str`
- `state_bytes(seed)`
- `ensure_init()`
- `load_rows()`
- `encode_row(r, view)`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpfocal.py
MATH-CYBER-1 SVP-FIELD-ORDER-CALIBRATION-SCORE-19001 — ONE scoring run of the two sealed seed-19001 field-order checkpoints (CANONICAL / PARAM-FIRST) on the frozen covered-calibration artifact ONLY (af1a4aa1..., the same 96 covered-I0 strict states). Stage 2 of the frozen FIELD-ORDER protocol (prereg 3ac5a70e). No heldout scoring, no token-onset values, no accuracy(k)/k_step, no completion or relocation endpoint.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpfoclrepl.py
MATH-CYBER-1 SVP-FIELD-ORDER-REPLICATION-CALIBRATION- SCORE-20001 — ONE scoring run of the two sealed seed-20001 field-order REPLICATION checkpoints (CANONICAL / PARAM-FIRST) on the frozen covered-calibration artifact ONLY (af1a4aa1..., the same 96 covered-I0 strict states). Stage 2 of the frozen seed-20001 replication protocol (replication prereg 732a5312; scoring law byte-adopted from the booked seed-19001 calibration instrument scratch/mathworld1_svpfocal.py — deltas are checkpoint paths/pins, fresh output namespace, and replication provenance only). No heldout scoring, no token-onset values, no accuracy(k)/k_step, no completion or relocation endpoint.

- `fsha(p) -> str`
- `ctup(c)`
- `main()`

### scratch/mathworld1_svpfofresh.py
MATH-CYBER-1-PRIOR-RESISTANT-EVAL-V2-RENDER-ATLAS-FRESH-SEED-0 fresh seeded paired training realizations (RESULTS L65695).

- `fsha(p)`
- `guard()` — Source-identity + constant guard on the adopted module.
- `census_applicable()` — Choice B (L65695): adopt the booked census; recheck every
- `make_init(path)`
- `main()`

### scratch/mathworld1_svpfoheld.py
MATH-CYBER-1 SVP-FIELD-ORDER-KNOWN-SET-HELDOUT-ONSET-SCORE- 19001 — stage 3 (final scoring stage) of the frozen FIELD-ORDER protocol (prereg 3ac5a70e), under live calibration authority (FIELD-ORDER CALIBRATION FIRED, receipt byte-pinned). ONE joint prefix-scoring run of the two sealed seed-19001 checkpoints (CANONICAL / PARAM-FIRST) on the 96 frozen strict heldout primary states; BOTH registered endpoints derive from the SAME raw per-(arm, state, candidate, k) token log-probabilities:   S_j(k) = sum_{t<=k} log p(token_t | prompt, token_<t),   payload tokens 1..8, EOS = token 9, arm-specific   serialization, equal prefix lengths, no normalization. COMPLETION (k=9 only, frozen symmetric law): ORDER-DAMAGE iff CANONICAL > PARAM-FIRST and exact two-sided McNemar p < .05; ORDER-REVERSAL symmetric; else NO-DIRECTIONAL-SEPARATION (NOT equivalence). MECHANISM: per arm accuracy(k) pessimistic, gain(k) = accuracy(k) - accuracy(k-1) with accuracy(0)=0, k_step = EARLIEST argmax gain(k); CANONICAL-ONSET-ALIGNED iff k_step == 8; PARAM-FIRST-ONSET-ALIGNED iff k_step == 3; ONSET-RELOCATED iff BOTH. INSTRUMENT COHERENCE: the k=9 per-state top-1 vector is computed ONCE and consumed by both endpoints; any divergence between derivations is INSTRUMENT FAILURE. INTERPRETIVE MAP (frozen, mechanical): A NO-DIRECTIONAL-SEPARATION + ONSET-RELOCATED => SEMANTIC-SOCKET (strongest available from this known-set intervention; null is not equivalence); B ORDER-DAMAGE + ONSET-RELOCATED => ORDER-LOAD-BEARING + SOCKET-MOVES; C ORDER-DAMAGE + NOT-RELOCATED => ORDER-LOAD-BEARING, no socket support; D NO-DIRECTIONAL-SEPARATION + NOT-RELOCATED => MIXED; E ORDER-REVERSAL => SIGNIFICANT ORDER REVERSAL, onset beside it. Asymmetric single-arm alignment reported as its exact cell, never called relocation.

- `fsha(p) -> str`
- `ctup(c)`
- `binom_minlik_p(k_obs, n)` — Exact two-sided p under Binomial(n, 0.5).
- `token_lps(model, dev, cur, conts)` — Per-token logprob vectors (len 9) per candidate.
- `cums(vecs)`
- `gold_top(cum, li, k)` — Pessimistic: gold strictly above every rival at k.
- `main()`

### scratch/mathworld1_svpfohrepl.py
MATH-CYBER-1 SVP-FIELD-ORDER-REPLICATION-KNOWN-SET-HELDOUT- ONSET-SCORE-20001 — stage 3 (final adjudicating stage) of the frozen seed-20001 replication protocol (replication prereg 732a5312; scoring law byte-adopted from the booked seed-19001 stage-3 instrument scratch/mathworld1_svpfoheld.py — deltas are 20001 pins/paths and replication provenance only), under live calibration authority (FIELD-ORDER-REPLICATION CALIBRATION FIRED, receipt byte-pinned). ONE joint prefix-scoring run of the two sealed seed-20001 checkpoints (CANONICAL / PARAM-FIRST) on the 96 frozen strict heldout primary states; BOTH registered endpoints derive from the SAME raw per-(arm, state, candidate, k) token log-probabilities:   S_j(k) = sum_{t<=k} log p(token_t | prompt, token_<t),   payload tokens 1..8, EOS = token 9, arm-specific   serialization, equal prefix lengths, no normalization. COMPLETION (k=9 only, frozen symmetric law): ORDER-DAMAGE iff CANONICAL > PARAM-FIRST and exact two-sided McNemar p < .05; ORDER-REVERSAL symmetric; else NO-DIRECTIONAL-SEPARATION (NOT equivalence). MECHANISM: per arm accuracy(k) pessimistic, gain(k) = accuracy(k) - accuracy(k-1) with accuracy(0)=0, k_step = EARLIEST argmax gain(k); CANONICAL-ONSET-ALIGNED iff k_step == 8; PARAM-FIRST-ONSET-ALIGNED iff k_step == 3; ONSET-RELOCATED iff BOTH. INSTRUMENT COHERENCE: the k=9 per-state top-1 vector is computed ONCE and consumed by both endpoints; any divergence between derivations is INSTRUMENT FAILURE. INTERPRETIVE MAP (frozen, mechanical): A NO-DIRECTIONAL-SEPARATION + ONSET-RELOCATED => SEMANTIC-SOCKET (strongest available from this known-set intervention; null is not equivalence); B ORDER-DAMAGE + ONSET-RELOCATED => ORDER-LOAD-BEARING + SOCKET-MOVES; C ORDER-DAMAGE + NOT-RELOCATED => ORDER-LOAD-BEARING, no socket support; D NO-DIRECTIONAL-SEPARATION + NOT-RELOCATED => MIXED; E ORDER-REVERSAL => SIGNIFICANT ORDER REVERSAL, onset beside it. Asymmetric single-arm alignment reported as its exact cell, never called relocation.

- `fsha(p) -> str`
- `ctup(c)`
- `binom_minlik_p(k_obs, n)` — Exact two-sided p under Binomial(n, 0.5).
- `token_lps(model, dev, cur, conts)` — Per-token logprob vectors (len 9) per candidate.
- `cums(vecs)`
- `gold_top(cum, li, k)` — Pessimistic: gold strictly above every rival at k.
- `main()`

### scratch/mathworld1_svpforder.py
MATH-CYBER-1 SVP-FIELD-ORDER-MATERIALIZATION-CENSUS-BIRTH- 19001 — stage 1 of the frozen FIELD-ORDER protocol (prereg 3ac5a70e): PARAM-FIRST implementation + qualification, the HARD-STOP pre-training structural census, the descriptive exposure census, and (only when every gate has passed) the two-arm seed-19001 BIRTH. No calibration, no heldout scoring, no token-onset scoring, no verdict.

- `fsha(p) -> str`
- `ctup(c)`
- `pf_encode(tup)`
- `pf_decode(sym)`
- `encode(arm, tup)`
- `sep_position(gold, rivals)` — Earliest prefix position at which gold is distinguishable
- `load_rows()`
- `run_census()`
- `state_bytes(seed)`
- `make_init()`
- `ensure_init()`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpforepl.py
MATH-CYBER-1 SVP-FIELD-ORDER-REPLICATION-MATERIALIZATION- INTEGRITY-BIRTH-20001 — stage 1 of the frozen FIELD-ORDER REPLICATION protocol (replication prereg 732a5312, adopting world + laws byte-for-byte from prereg 3ac5a70e). INIT-ONLY replication: seed 20001 is the SOLE changed scientific variable; every training-law line is carried over from the booked seed-19001 instrument scratch/mathworld1_svpforder.py unchanged. This file re-runs qualification, the HARD-STOP pre-training structural census, the descriptive exposure census, and (only when every gate has passed) the two-arm seed-20001 BIRTH. No calibration, no heldout scoring, no token-onset scoring, no verdict.

- `fsha(p) -> str`
- `ctup(c)`
- `pf_encode(tup)`
- `pf_decode(sym)`
- `encode(arm, tup)`
- `sep_position(gold, rivals)` — Earliest prefix position at which gold is distinguishable
- `load_rows()`
- `run_census()`
- `state_bytes(seed)`
- `make_init()`
- `ensure_init()`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpfreeact.py
MATH-CYBER-1 SVP-FREE-ACTION-1 — ONE-STEP greedy free- generation transport instrument (prereg FREE-ACTION-1-PREREG-0, commit e87471f6). Two modes:

- `gate(cond, msg)`
- `fsha(p)`
- `ctup(c)`
- `teacher_tokens(arm, tup)`
- `safe_decode(arm, syms)` — Caught-predicate semantic decode (prereg blocker law):
- `load_pop(which)`
- `rank_vectors_held()` — Heldout k=9 pessimistic top-1 per (seed, arm, block) from
- `rank_vectors_cal()`
- `derive_groups()` — Re-derive rescue-group memberships from the pinned raws
- `build_replay_cache(pops)` — One successors() call per (population, state) — block_ids
- `resolve(parent, accepted, tup)` — replay_core resolution, verbatim logic; any failure ->
- `qual_main()`
- `run_main()`
- `main()`

### scratch/mathworld1_svpgbirth.py
MATH-CYBER-1 SVP-GRID-BIRTH-15001 — the frozen PAIRED FACTOR/HASH production birth over the GRID-DIET combined population (74,860 rows = 73,324 natural + 1,536 balanced covered-grid augmentation), one target-blind batch plan (7,020 updates), one frozen optimization law, ONE bit-identical shared vocab-340 init (seed 15001). ZERO evaluation scoring; this file has no path or string dependency on any evaluation artifact — the two frozen eval shas appear ONLY as opaque provenance literals copied into the receipt (EVAL_PROVENANCE below), never as paths, and nothing here opens, parses, or counts them.

- `fsha(p) -> str`
- `state_bytes(seed)`
- `ensure_init()`
- `load_rows()`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpgbirth16.py
MATH-CYBER-1 SVP-GRID-BIRTH-16001 — the FIRST production birth of the revised IN-SUPPORT-CONFIRMATORY protocol (not a replication claim): the frozen PAIRED FACTOR/HASH production birth over the GRID-DIET combined population (74,860 rows = 73,324 natural + 1,536 balanced covered-grid augmentation), one target-blind batch plan (7,020 updates), one frozen optimization law, ONE bit-identical shared vocab-340 init (seed 16001). ZERO evaluation scoring; this file has no path or string dependency on any evaluation artifact — the frozen IN-SUPPORT eval shas (calibration / sealed heldout / secondary robustness) appear ONLY as opaque provenance literals copied into the receipt (EVAL_PROVENANCE below), never as paths, and nothing here opens, parses, counts, or scores them. Successor fix folded (BIRTH-15001 disclosed deviation): the shared init is materialized by a DEDICATED PRE-STEP (SVPGB16_MAKE_INIT=1, which builds+gates+writes the init and exits); smoke and production REFUSE if the init is absent, so smoke never writes any production path.

- `fsha(p) -> str`
- `state_bytes(seed)`
- `make_init()`
- `ensure_init()`
- `load_rows()`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpgbirth17.py
MATH-CYBER-1 SVP-GRID-BIRTH-17001 — the seed-17001 INIT-ONLY replication birth under the frozen law of REPLICATION-17001-PREREG-0 (cd6db7e3): the frozen PAIRED FACTOR/HASH production birth over the GRID-DIET combined population (74,860 rows = 73,324 natural + 1,536 balanced covered-grid augmentation), one target-blind batch plan (7,020 updates), one frozen optimization law, ONE bit-identical shared vocab-340 init (seed 17001). ZERO evaluation scoring; this file has no path or string dependency on any evaluation artifact — the frozen IN-SUPPORT eval shas (calibration / sealed heldout / secondary robustness) appear ONLY as opaque provenance literals copied into the receipt (EVAL_PROVENANCE below), never as paths, and nothing here opens, parses, counts, or scores them. Successor fix folded (BIRTH-15001 disclosed deviation): the shared init is materialized by a DEDICATED PRE-STEP (SVPGB17_MAKE_INIT=1, which builds+gates+writes the init and exits); smoke and production REFUSE if the init is absent, so smoke never writes any production path.

- `fsha(p) -> str`
- `state_bytes(seed)`
- `make_init()`
- `ensure_init()`
- `load_rows()`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpgbirth18.py
MATH-CYBER-1 SVP-GRID-THREE-ARM-BIRTH-18001 — the BIRTH stage of the frozen permutation-replication protocol (PERMUTATION-REPLICATION-PREREG-0, commit 7976613b): ONE shared fresh seed-18001 initialization, THREE equal-compute arms over the frozen GRID-DIET population (74,860 rows, batch plan f55e9fee..., 7,020 updates/arm):   FACTOR   = frozen factor code (unchanged)   HASH_P1  = frozen P1 Feistel (unchanged)   HASH_P2  = the immutable qualified P2 realization              (svpp2qual; realization pin 952f332d..., re-derived              and gated at entry — the salt/mapping can NEVER              change) ZERO evaluation scoring; no calibration/heldout/P-OUT access; eval shas appear ONLY as opaque provenance literals. This is a NEW three-arm instrument, not a mechanical sibling of the two-arm births; its common training law (rows, plan, model, optimizer, scheduler, masks, label censoring, per-batch equal-compute gates, init pre-step, path-isolated smoke) is carried from the booked BIRTH-17001 law with the two-arm order law replaced by the frozen six-cycle.

- `fsha(p) -> str`
- `rederive_p2_realization_sha()` — Re-derive the P2 realization pin over the canonical
- `state_bytes(seed)`
- `make_init()`
- `ensure_init()`
- `load_rows()`
- `make_batch(rows, view, dev)`
- `load_arm_models(dev, init_sha)`
- `run(plan, rows_by_id, dev, init_sha, n_steps, tag)`
- `main()`

### scratch/mathworld1_svpgenadj.py
MATH-CYBER-1 SVP-GENERALIZATION-SCORE-0 — ONE joint scorer: all three paired births (9001, 10001, 11001 in that fixed order) teacher-force scored on the frozen SECOND band (79 primary decisions, seeds 9700-9719) under the byte-frozen first-band scoring law. Zero training, zero generation, zero sympy/world.

- `fsha(p) -> str`
- `pin_all()`
- `main()`

### scratch/mathworld1_svpgeodesk.py
MATH-CYBER-1 SVP-BIJECTION-GEOMETRY-DESK-0 — ONE static code-geometry census over the frozen world, per the definitions FROZEN at the desk prereg (commit 178db461) BEFORE any value was computed. POSTHOC hypothesis generation only. Zero model inference, zero checkpoints, zero torch, zero new permutations, zero training, zero fresh population. Arms: FACTOR / HASH-P1 (stored codes) / HASH-P2 (derived from the immutable realization, re-derivation gated == 952f332d...).

- `fsha(p) -> str`
- `ctup(c)`
- `code_of(arm, tup)`
- `rederive_p2()`
- `feistel_trace(tup, which)` — (round, input-half) pairs traversed under forward encode.
- `stat5(vals)`
- `pair_geo(a, b)`
- `main()`

### scratch/mathworld1_svpgriddesk.py
MATH-CYBER-1 SVP-STRICT-GRID-CONSTRUCTIBILITY-DESK-0 — SACRIFICIAL exact-engine constructibility pilot for the 3 latent strict cells (semantic-support result frozen at b2199346). Zero model/checkpoint access, zero inference, zero training, zero scoring. Pilot parents are BURNED: they may never enter a final challenge.

- `sha16(t: str) -> str`
- `fsha(p) -> str`
- `ckey(cell)`
- `build_space()` — The frozen product grids, in deterministic order.
- `intended_cell(parent, node, target_rule)` — Deterministic pre-teacher intent: within the target rule at
- `run_attempt(fam, target_rule, sig, target_f, distract)`
- `main()`

### scratch/mathworld1_svpgriddesk2.py
MATH-CYBER-1 SVP-STRICT-GRID-CONSTRUCTIBILITY-DESK-0, SPACE-2 — second frozen constructor space, committed BEFORE its first run. Space v1 (scratch/mathworld1_svpgriddesk.py, receipt svpgriddesk_receipt.json) resolved C-on-that-space: i_heurisch (op-capped sympy.integrate) closed every site because the v1 "hard" terms all have special-function antiderivatives (Ei, Si, Fresnel S, erfi). SPACE-2 uses the blockers i_heurisch actually gates on (rules.py: count_ops > 100, or integrand containing an inner Integral) — the shape of the natural states where i_unprod trained. Same success definition, same A/B/C/D thresholds and precedence as v1 (docstring of the v1 driver), applied to THIS space. Zero model access; pilot parents BURNED.

- `build_space2()`
- `main()`

### scratch/mathworld1_svpgriddesk3.py
MATH-CYBER-1 SVP-STRICT-GRID-CONSTRUCTIBILITY-DESK-0, SPACE-3 — third frozen constructor space, committed BEFORE its first run. SPACE-2 (svpgriddesk2_receipt.json) established teacher-selection constructibility (143/148 successes, term indices 0-4) but every success landed at site ordinal 0: the op-blocker distractor always sorts AFTER the target in canonical Add order, so held-out I1 cells stayed at zero (C-on-space-2). SPACE-3 replaces the distractor axis with SMALL heurisch-proof integrands that sympy cannot integrate (sp.integrate returns an unevaluated Integral, filtered by i_heurisch's own F.has(Integral) gate): x**x and 1/(x + log(x)) sort BEFORE the target (target ordinal 1 — the held-out band), sin(sin(x)) sorts AFTER it (target ordinal 0 — matched covered controls from the SAME family/parameters). Same success definition and A/B/C/D thresholds/precedence as v1 (docstring of scratch/mathworld1_svpgriddesk.py), applied to THIS space. Zero model access; pilot parents BURNED.

- `build_space3()`
- `main()`

### scratch/mathworld1_svpgriddesk4.py
MATH-CYBER-1 SVP-STRICT-GRID-CONSTRUCTIBILITY-DESK-0, SPACE-4 — fourth frozen constructor space, committed BEFORE its first run. SPACE-3 (svpgriddesk3_receipt.json) achieved 216/216 U-F3v3 family successes (216 of its 220 attempts; the 4 non-successes are secondary P-F3 rows) with both held-out cells rich (I1 term2 48 / term3 28) and all six covered controls hit, but resolved D TOO-SCARCE mechanically: every success came from the single U-F3v3 family and the frozen feasibility clause requires >= 2 families. SPACE-4 adds the SECOND family — the two-pair construction (U-F2 lineage) ported to the small non-integrable distractors — so the frozen >= 2 family clause becomes satisfiable. Verdict computed over the UNION of SPACE-3 and SPACE-4 successes (both spaces frozen pre-run; union law stated here before this space runs). SPACE-2 (svpgriddesk2_receipt.json) established teacher-selection constructibility (143/148 successes, term indices 0-4) but every success landed at site ordinal 0: the op-blocker distractor always sorts AFTER the target in canonical Add order, so held-out I1 cells stayed at zero (C-on-space-2). SPACE-3 replaces the distractor axis with SMALL heurisch-proof integrands that sympy cannot integrate (sp.integrate returns an unevaluated Integral, filtered by i_heurisch's own F.has(Integral) gate): x**x and 1/(x + log(x)) sort BEFORE the target (target ordinal 1 — the held-out band), sin(sin(x)) sorts AFTER it (target ordinal 0 — matched covered controls from the SAME family/parameters). Success definition and A/B/C/D thresholds/precedence from v1 (docstring of scratch/mathworld1_svpgriddesk.py), applied to the SPACE-3 union SPACE-4 success set per the union law above. Zero model access; pilot parents BURNED.

- `build_space4()`
- `main()`

### scratch/mathworld1_svpheldout16.py
MATH-CYBER-1 SVP-GRID-HELDOUT-SCORE-16001 — ONE joint strict heldout scoring run of the two sealed seed-16001 checkpoints on the frozen heldout_test16 artifact, under CALIBRATION-FIRED authority verified mechanically from the frozen calibration receipt before the heldout bytes are opened. The secondary P-OUT robustness artifact is neither named by path nor read anywhere in this file. Zero training, zero checkpoint mutation, zero sympy, zero candidate regeneration; frozen bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `binom_minlik_p(k_obs, n)` — Exact two-sided p under Binomial(n, 0.5): sum pmf(k) over
- `score_rows(rows, arms, dev)` — Blind-score rows for both arms; label consumed only after
- `hard_gates(recs)`
- `structure_gates(rows, role, n_expect)`
- `main()`

### scratch/mathworld1_svpheldout17.py
MATH-CYBER-1 SVP-GRID-HELDOUT-SCORE-17001 — ONE joint strict heldout scoring run of the two sealed seed-17001 checkpoints on the frozen heldout_test16 artifact, under CALIBRATION-FIRED authority verified mechanically from the frozen calibration receipt before the heldout bytes are opened. The secondary P-OUT robustness artifact is neither named by path nor read anywhere in this file. Zero training, zero checkpoint mutation, zero sympy, zero candidate regeneration; frozen bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `binom_minlik_p(k_obs, n)` — Exact two-sided p under Binomial(n, 0.5): sum pmf(k) over
- `score_rows(rows, arms, dev)` — Blind-score rows for both arms; label consumed only after
- `hard_gates(recs)`
- `structure_gates(rows, role, n_expect)`
- `main()`

### scratch/mathworld1_svpheldout18.py
MATH-CYBER-1 SVP-GRID-KNOWN-SET-PERMUTATION-HELDOUT-SCORE- 18001 — ONE joint three-arm heldout scoring run of the sealed seed-18001 checkpoints (FACTOR / HASH-P1 / HASH-P2) on the frozen heldout_test16 artifact, under CALIBRATION-FIRED authority verified mechanically from the frozen three-arm calibration receipt before the heldout bytes open. The secondary P-OUT artifact is neither named by path nor read. Zero training, zero checkpoint mutation, zero sympy, zero candidate regeneration; frozen bytes + the immutable P2 law only.

- `fsha(p) -> str`
- `ctup(c)`
- `binom_minlik_p(k_obs, n)` — Exact two-sided p under Binomial(n, 0.5): sum pmf(k) over
- `spearman(a, b)` — Spearman rho with average ranks (n=4 descriptive).
- `rederive_p2_realization_sha()`
- `score_rows(rows, arms, dev)` — Blind-score rows for all three arms; label consumed only
- `hard_gates(recs)`
- `structure_gates(rows, role, n_expect)`
- `pairwise(recs, calmap, hx)` — The frozen joint law for FACTOR v one HASH arm.
- `main()`

### scratch/mathworld1_svpldesk.py
MATH-CYBER-1 SVP-LENGTH-CONTROL-DESK-0 — desk-only triage of the length/factorization mechanism from FROZEN score artifacts. No model inference, no training, no checkpoint load, no task generation. Bands stay separate surfaces throughout.

- `fsha(p) -> str`
- `rank_metrics(scores, li)` — The booked pessimistic law, restated for desk use on
- `load_rows()` — Returns {band: {seed: [row,...]}} with rows in band file
- `main()`

### scratch/mathworld1_svpnuisdesk.py
MATH-CYBER-1 SVP-GRID-CH-F3-NUISANCE-DESK-0 — post-hoc mechanism diagnostic of the booked SUPPORT-NOT-LEARNED verdict: is the CH-F3 covered-cell collapse associated with parameter EXTRAPOLATION (P degree / trig frequency beyond the trained augmentation envelope), or is covered competence low even INSIDE the envelope? Descriptive/mechanistic only; can never rescue CALIBRATION-SCORE-15001 or grant heldout authority. The sealed test artifact is neither named nor read anywhere here.

- `build_cell(cell, Ps, Cs)`
- `main()`

### scratch/mathworld1_svpp2qual.py
MATH-CYBER-1 SVP-GRID-P2-MATERIALIZATION-QUALIFICATION-0 — the FIRST and FINAL realization of HASH-P2 under the frozen law of PERMUTATION-REPLICATION-PREREG-0 (commit 7976613b3fef18f54d953ac0404f377e5c74031b). ONE invocation: implement the salt-changed Feistel exactly as frozen, qualify it exhaustively, record the preregistered descriptive realization census, write the receipt. NO model initialization, training, checkpoint creation, calibration/heldout scoring, or model inference anywhere in this file.

- `_round2(i, x)`
- `feistel2(v, inverse=False)`
- `hash2_symbols(rule, sk, so, pk, pi)`
- `hash2_decode(sym)`
- `fsha(p) -> str`
- `main()`

### scratch/mathworld1_svppoutscore16.py
MATH-CYBER-1 SVP-GRID-POUT-ROBUSTNESS-SCORE-16001 — ONE scoring run of the two sealed seed-16001 checkpoints on the frozen SECONDARY P-OUT robustness artifact pout_robustness.jsonl (72 fresh covered-I0 states on the degree-11 two-term P class: 48 t2 PRIMARY + 24 t3 CONTROL, separately adjudicated, never pooled). Applies the secondary law frozen at IN-SUPPORT- CONFIRMATORY-DESIGN-0 verbatim: hypothesis FACTOR > HASH on the 48 t2 states, exact two-sided McNemar alpha .05; SECONDARY-FACTOR-WIN iff p < .05 AND F top1 > H top1, otherwise SECONDARY-INCONCLUSIVE (no symmetric HASH-win label is registered; a significant reverse split books INCONCLUSIVE with the direction disclosed). This scorer can never modify the strict heldout verdict or any seed-17001 law. Zero training, zero checkpoint mutation, zero sympy; frozen bytes only.

- `fsha(p) -> str`
- `ctup(c)`
- `binom_minlik_p(k_obs, n)` — Exact two-sided p under Binomial(n, 0.5): sum pmf(k) over
- `arm_stats(recs)`
- `main()`

### scratch/mathworld1_svprep.py
MATH-CYBER-1 SVP-REPLICATION-DESIGN-0 — freeze the two additional paired-birth inits (seed law 9001 + 1000k, k=1,2 -> 10001, 11001) BEFORE any replication outcome exists. Zero training.

- `fsha(p) -> str`
- `state_bytes(seed, vocab)`
- `main()`

### scratch/mathworld1_svpsemdesk.py
MATH-CYBER-1 SVP-SEMANTIC-SUPPORT-QUAL-0 — semantic-factor support census amending the marginal-field convention of SVP-SUPPORT-OPPORTUNITY-DESK-0. Support-analysis ontology only: R = rule, S = (site_kind, site_ordinal), P = (param_kind, param_index); the trained FACTOR encoding is untouched. No model loaded, no scores consumed, no training, no new task generation.

- `fsha(p) -> str`
- `tup(d)`
- `rsp(t)`
- `class Support` (add, semantic_class, marginal_class, flags)
- `tkey(t)`
- `band_census(path, n_expected, sup)`
- `main()`

### scratch/mathworld1_svpsuppdesk.py
MATH-CYBER-1 SVP-SUPPORT-OPPORTUNITY-DESK-0 — outcome-independent census of the frozen training/eval support behind the FACTOR/HASH null: exact semantic tuple frequency structure of the 73,324 training targets (entropy, effective support, HHI, per-coordinate and joint supports) plus a five-class OOV hierarchy over every labeled action, rival action, and decision in all three frozen eval bands. No model loaded, no scores consumed, no training, no new task generation.

- `fsha(p) -> str`
- `tup(d)`
- `quantile(sorted_vals, q)`
- `classify(t, train_tup, train_rules, field_support)`
- `band_census(path, n_expected, train_tup, train_rules, field_support)`
- `main()`

### scratch/mathworld1_svptokdesk.py
MATH-CYBER-1 SVP-TOKEN-CHANNEL-DESK-0 — identifiability census of ActionProgram token channels: which token IDs carry rule / site kind / site ordinal / param kind / param index / separators in the 73,324 training program targets, and how much each ID is ALSO exposed through STATE-view text (state targets + shared prompts). Pure counting; no model, no training.

- `fsha(p) -> str`
- `main()`

### scratch/mathworld1_svptokonset.py
MATH-CYBER-1 SVP-HASH-TOKEN-ONSET-PROBE-0 — ONE execution of the analysis law frozen at TOKEN-ONSET-PROBE-DESIGN-0 (commit b46bc71f): per-token cumulative-score anatomy of the SEVEN existing checkpoints (HASH-P1 s16001/s17001/s18001, HASH-P2 s18001, FACTOR s16001/s17001/s18001 as the descriptive rider) on the exact 96 strict heldout primary states, stored candidate sets/order, standing prompt. POSTHOC anatomy on known outcomes — no prediction, no causation, no new descriptor, no redesign.

- `fsha(p) -> str`
- `ctup(c)`
- `rederive_p2()`
- `token_lps(model, dev, cur, conts)` — Per-token logprob vectors (len 9) per candidate — the
- `gold_class(cum, li, k)` — Decision class at k: gold-top / tied / gold-beaten,
- `summarize_kstar(kstars)`
- `main()`

### scratch/mathworld1_terminal.py
MATH-CYBER-1 TERMINAL-DOMINANCE-0 terminal-miss census (PRE-REG MATH-CYBER-1-TERMINAL-DOMINANCE-0, commit a3759d06).

- `sha(t: str) -> str`
- `class World` (legal)
- `class Scorer` (score, rank_candidates)
- `load_recorded(source, eid, stage)`
- `census_episode(eid, band, root, rec, outcome, world, scorer, sink, tamper_step=None)` — Replay + terminal census. Returns episode summary.
- `main()`

### scratch/mathworld1_transposition.py
MATH-CYBER-1-RENDER-ATLAS-TRANSPOSITION-RESPONSE-0 — bank L (prereg RESULTS L66175; design L66150): matched transposition response of the twelve booked render atlases. For every unordered role pair the 360 matched in-place swaps (other four roles fixed) decompose the bank-G precedence effect exactly into 120 direct adjacent transpositions (Cayley edges) and 240 non-adjacent swaps; the instrument gates that identity, then reports direct v non-adjacent means, sign counts, slot / context / gap dependence, the state-level flip anatomy of the direct HI_D<->W edges from the booked decision matrices, and per-edge checkpoint agreement with the bank-D counts of L65907 reproduced as a gate. Discovery and fresh cohorts separately, never pooled. Graph builder, gates and pins imported from the frozen scratch/mathworld1_cayley.py. No model, no logit; torch is never imported.

- `mean(v)`
- `matched(roles, idx, X, Y)` — All 360 matched swaps in the orientation 'X before Y': list of
- `analyze_ck(ck, x, roles, idx, edges, da, anchors)`
- `main()`

### scratch/mathworld1_transpositionverify.py
Independent verifier for MATH-CYBER-1-RENDER-ATLAS-TRANSPOSITION-RESPONSE-0 (prereg RESULTS L66175). Shares no code with scratch/mathworld1_transposition.py: own manifest read, own matched-swap construction (swap the two roles in place), own identity check against a directly computed precedence effect, own direct / non-adjacent / slot / gap means and sign counts, own decision-matrix flip and pair-status anatomy, own checkpoint agreement and bank-D counts, own bar recomputation; instrument source checked against its start provenance, inputs against the instrument's entry pins and the receipt lock; refuses to overwrite its receipt.

- `chk(c, m)`
- `sha(p)`
- `main()`

### scratch/mathworld1_unprod_probe.py
*(no docstring)*

- `sha(t)`
- `probe(args)`
- `main()`

### scratch/mathworld1_unprodsem.py
MATH-CYBER-1 I-UNPROD-SEMANTICS-DESK-0 — can i_unprod's opaque child-sort branch be replaced by a compact rule-native semantic parameter (the i_parts.u_choice analogue)? Zero model, zero training, zero fresh seeds.

- `sha(t: str) -> str`
- `trace_unprod(f, x)` — Instrumented replica of the frozen i_unprod loop: yields
- `work(item)`
- `main()`

### scratch/mathworld1_yield.py
MATH-CYBER-1 LABEL-YIELD-0 — sacrificial fresh-band census of retrospective-credit label supply (PRE-REG MATH-CYBER-1-LABEL-YIELD-0 as AMENDED by -DEDUP, 020a0d25).

- `sha(t: str) -> str`
- `class World` (legal)
- `class Scorer` (score, rank_candidates)
- `terminal_first_walk(root_state, world, scorer, budget)`
- `label_episode(eid, root, world, scorer, sink)` — Walk + labeler; per-fork rows carry the dedup fact key.
- `contamination_audit(episodes, exclude_bands=())` — Exact-match of root strings v birth diet + prior bands +
- `main()`

### scratch/mathworld1_zdpdesk.py
MATH-CYBER-1 ZERO-DEPTH-PRIOR-ASSESSMENT-0 desk census over booked artifacts only (population files, residual-census raws, training corpus): Q2 state-invariance, Q3-Q5 evaluation geometry + 5040-order brute force, Q6 training Markov marginals, Q7 gain/harm, Q9 R feasibility. No model, no mask, no training. Output logs/mathworld1/zdp/desk_census.json (booked at RESULTS L62394).

- `load(pop)`
- `load_raw(path)`
- `code_of(r)`
- `markov_score(seq, arm)`

### scratch/matryoshka_r1.py
Matryoshka rung 1 (pre-reg 2026-07-28 night): joint loss CE(W) + CE(STE P_C8(W)) — one crystal whose OWN circulant projection must also work. 1 warm epoch from wfloor d256 on MPS. Implementation: parametrize gate weights with a toggleable STE projection (flag off -> raw W; flag on -> W + (P(W)-W) .detach(), i.e. forward uses P(W), gradient flows to W). Gates BOTH tiers at the end; saves the single weight tensor.

- `shift_perm(n, sh, dev)`
- `class TierP` (project, forward)

### scratch/matryoshka_r2.py
Matryoshka rung 2 (pre-reg 2026-07-29 night): 3-tier ladder in one tensor. Joint loss CE(W) + CE(STE P_C2(W)) + CE(STE P_C8(W)) on gate weights, 1 warm epoch from the d56 EMA crystal. Gates all three tiers. MPS.

- `shift_perm(n, nb, sh, dev)`
- `class TierP` (project, forward)

### scratch/metabolic_d2.py
DISAGREEMENT #2 test — exact vs fp64 accumulation at the validity level (v5-mini, 2 of the 4 race arms). ONE variable: arm fp64 accumulates AdamW steps into fp64 masters (rounds 2^-53/step); arm dd accumulates via two-sum double-double (EXACT — absorption structurally impossible). Identical manual AdamW, food stream, seeds. Streaming: every row eaten once, no epochs. Usage: metabolic_d2.py <ckpt> <worklist> <minutes> <fp64|dd>

- `ternary(w)`
- `class TLin` (forward)
- `opt_step()` — manual AdamW, identical both arms except accumulation
- `sign_state()`
- `try_state(cur0, seed0, plies=8)`
- `probe(tag)`

### scratch/metabolic_hot.py
HOT METABOLISM (2026-07-21, Artin GO): map the safe-plasticity frontier. Pilot harness + LR ladder: start 3e-5, x1.8 every 20 stable cycles; immune system: proxy gate n=8 every 5 cycles, 2 consecutive drops >5 -> ROLLBACK + halve LR (frontier found). Optional --late: freeze layers 0-7 (confluence shortcut: delta mass is 8-11-heavy; backward stops at layer 8). Band 95M (fresh). ~150 cycles.


### scratch/metabolic_v3.py
METABOLIC V3 — the stacked LLMUE session (spec: four banked upgrades, one run, separately toggleable via env):

- `ternary(w)`
- `class TLin` (forward)

### scratch/metabolic_v4.py
METABOLIC V4 — practice food + persistence census (spec 2026-07-23-metabolic-v4, v4.1 revisions). Single arm, fp64 masters ON, LR 1e-5 (hot-but-guarded), food = stuck-state worklist cycled + fresh unseen-biased problems; rollouts START at the stuck cur; new stuck states eaten in-session; skip-pair banking on resolutions; pre/post resolution probes (paired); flip census every 20 min.

- `ternary(w)`
- `class TLin` (forward)
- `sign_state()`
- `try_state(cur0, seed0, plies=10)` — One duo... single-model rollout from a state. Returns
- `probe_worklist(tag, seed_base)`

### scratch/metabolic_v5.py
METABOLIC V5 session 1 (spec 2026-07-23-metabolic-v5; dd arm retired per disagreement-2 verdict). fp64 masters, streaming, long horizon. Three jobs in one session:   (1) practice: worklist = p1 residue + p2 deep states (14), stuck       food + fresh L6-9, paired PRE/POST fixed-seed probes;   (2) MINER V2: bank ALL verified steps outcome-tagged (solved /       unsolved) -> data/practice_rows_v5.jsonl — the failed-step       shard the gen-9 solved-only-leak A/B needs;   (3) fresh-wall logging: zero-verified fresh roots -> axiom       exchange format, data/stuck_states_v5.jsonl (morning relay). Usage: metabolic_v5.py <ckpt> <worklist> <minutes>

- `ternary(w)`
- `class TLin` (forward)
- `opt_step()`
- `sign_state()`
- `try_state(cur0, seed0, plies=8)`
- `probe(tag)`

### scratch/metallicity_diets.py
METALLICITY-1 diet grades — the same cloud at four refinements.

- `base_rows() -> list[dict]`
- `write(name: str, rows: list[dict]) -> str`
- `main() -> None`

### scratch/mezo_signal_desk.py
MEZO-SIGNAL-DESK-0: zero-training feasibility desk for a zeroth-order (MeZO / SPSA) credit writer over the frozen-random-backbone arena (PRE-REG MEZO-SIGNAL-DESK-0). Nothing trains; no gate is read; no birth.

- `rademacher(n, g)`
- `perturbation(family, params, seed)` — A flat +-1 perturbation over the trainable vector. vanilla: iid
- `effective_dim(family, params)`
- `class Evaluator` (loss, grad)
- `pearson(a, b)`
- `fidelity(d_fd, d_bp)`
- `cos(a, b)`
- `estimator(zs, ds, idx)`
- `virtual_step(ev, w, base_loss)`
- `run_state_batch(model, ids, mask, labels, label)`
- `adjudicate(rec)` — Pure. Returns the FD precondition, per-family BAR-SIGNAL and verdict.
- `main()`

### scratch/mlp_permutation_study.py
SwiGLU intermediate-neuron permutation: mechanical companion to scratch/leancheck/MlpPermutation.lean (Phase C of the 2026-10-19 round).

- `git_head()`
- `git_dirty()`
- `fit_codebook(Wn, rng, k=256, iters=12, samples=1 << 18)` — k-means codebook over 4-weight vectors of the block-normalised matrix.
- `quantize_w4_proxy(W, rng)` — Block-128 e8m0 scale, then nearest codebook vector per 4 weights (codebook fitted on this matrix).
- `silu(t)`
- `mlp(Wg, Wu, Wd, X, dtype)` — X[N, d] -> [N, d] with gate silu, all in dtype (numpy matmul order).
- `permute(Wg, Wu, Wd, perm)`
- `exact_section(rng)`
- `ulps(a, b)`
- `float_section(rng)`
- `e8m0(blocks)` — Per-block power-of-two scale: smallest 2^e with max|block| <= 2^e (zero block -> 2^-127).
- `quantize_block16(W, levels)` — Block-128 along the input dimension, e8m0 scale, nearest of 16 levels (levels in [-1, 1]).
- `rel_fro(A, B)`
- `arm_c_levels(art)` — The 16 half levels of an arm C S16 payload (the first S16 entry in
- `grouping_perms(Wd, rng, n_random=3)`
- `grouping_section(name, Wg, Wu, Wd, X, levels, rng, codec)`
- `sources(rng, art)`
- `main()`

### scratch/moe_gt1.py
MOE-GT-1 arm 0: the full-residency oracle run (pre-reg 2026-08-03).

- `instrument(model)` — Class-patch every sparse-MoE block to record top-k picks, router
- `tail_share(mass_row, frac=0.25)` — Share of total router mass carried by the top-`frac` experts.
- `main()`

### scratch/moe_gt1_arm2.py
MOE-GT-1 arm 2: residency replay at 50% / 25% / 12.5% (pre-reg 2026-08-03).

- `keep_sets_from_counts(counts, frac, top_k)` — Per-layer keep-sets at fraction `frac`. RULE env selects the
- `open_loop_recall(counts, keep)` — Count-weighted fraction of arm-0 TRUE demand inside the keep-set.
- `instrument(model, keep)` — Class-patch: masked routing (kept experts only) + closed-loop
- `_oracle_start()`
- `check_isolated(p, expr, wall=20)` — Timeboxed oracle check via a persistent SUBPROCESS line-server
- `run_gate(model, tok, problems, frac, state=None)`
- `main()`

### scratch/muon_3ep_d256.py
Muon at the STANDARD 3-epoch schedule (null-revival mix, pre-reg 2026-07-28 night): the Muon crater (10/34) was measured only in single-pass streaming with LR coupled to the surprise rider; the banked variants row says published Muon wins live at standard schedules. One cell: control construction (length-sorted BS=32, shuffled batch order, 3ep) with Muon (ns5 orthogonalized momentum) on 2-D interior weights, AdamW (OneCycle 3e-4) on embeddings/head/ norms. Comparator wfloor_d256 65 (same construction, all-AdamW).

- `ns5(g, steps=5)`

### scratch/night30_mac.py
NIGHT-30b Mac chain (pre-reg 2026-07-30): B3 K2 depth curve -> B4 entangled-experts MI (OLMoE) -> P6 entropy accounting of the Qwen3 parts. Streaming discipline; K2 shards deleted after B3. __main__-guarded.

- `b3()`
- `b4()`
- `p6()`
- `main()`

### scratch/nineteen_m_displace.py
The 19M in the crystal's displacement style (Artin's ask 2026-08-08). No training pair exists on disk until the snap birth lands, but the rational-snap family gives a real displacement of one 19M: snap19m_q32 (~base to ~1e-3, the Q=64/32 parity regime) -> snap19m_q4 (the cracked regime). Panel = "what 1/Q^2-coarse quantization moves", drawn with the crystal recipe: PCA plane of the base-proxy, displacement segments, inferno, mean-disp footer.

- `verify_deletion_stats()` — The OBSERVATION Q4-DELETION-RENDER numbers, committed

### scratch/onecycle_component_audit.py
ONECYCLE-SCHEDULER-COMPONENT-AUDIT-0 (Phase 1 of the 2026-09-14 GO): zero-training, mechanical audit of WHAT the two booked writers' schedulers actually changed in the AdamW param groups, under the installed torch.

- `_stock_lr_sequence(opt, max_lr, total_steps, pct_start)` — The stock OneCycle per-step lr values, computed on a dummy
- `class SequenceLR`
- `assert_verbatim()`
- `dummy_adamw()`
- `table(kind)` — Per-step optimizer fields USED for step s (read before opt.step), s = 1..TOTAL, plus the post-run state.
- `summarize(rows)`
- `milestone_parity(paths, rows)`
- `main()`

### scratch/optimizer_geometry_desk.py
OPTIMIZER-GEOMETRY-DESK-0 (PRE-REG in RESULTS): zero-training desk on the geometric transformation the actual AdamW writer applies between the task gradient and the parameter write, at stored (W_s, optimizer_state_s) of the WRITER-TRAJECTORY-CENSUS-0 pair. No persistent parameter update, no birth.

- `clip_coef(row_norm)`
- `virtual_families(gblk, W, m, v, step_next, lr, beta1, beta2, wd, eps=1e-08)` — gblk: (n, d_t) float64 RAW gradients of one tensor; W, m, v: (d_t,) float64 stored state; rows already clipped by the caller.
- `rel_err(a, b)`
- `build_opt(model)`
- `bind_state(model, ckpt, dev)` — Load model + optimizer state from a milestone; assert structure. Returns (opt, step, group_record).
- `registered_probe_digest(tok)` — The UGC0 probe law at its registered size (64 slices, FIT 32 / HELD 32), independent of the SMOKE constants.
- `sched_rows(family_kind, s)` — (used_for_step_s, for_step_s_plus_1) from the audited tables: rows are [step, lr, beta1, beta2, wd, last_epoch].
- `opt_state_digest(opt)`
- `cosine_gram(K)`
- `distortion(Kx, Ky)`
- `family_pass(specs, segs, n, d, deltas=None)` — specs: {"A": {"mm": path, "sd": model_sd(cpu), "opt_sd": opt state dict (cpu), "next": {lr,beta1,beta2,wd}, "step": s, "norms": (n,) raw row norms}, "B": {...}}.
- `family_geometry(K, Kg, fit, held)`
- `adjudicate(cells, pairs_late)` — cells: {(spec, s): family_geometry output}; pairs_late: pair overlaps at the late state {family: {"raw": {k: S}}}.
- `synthetic_parity(seed=0)`
- `scale_err(diff, ref)` — max |diff| relative to the scale of the reference tensor (max |ref|), the registered parity metric.
- `real_parity(tok, dev, batches, dtype=torch.float64, device='cpu', tol=None)` — One real trainer step on the non-target seed-6 model (backward, clip, AdamW.step, in `dtype` on `device`) from a saved
- `_real_step(model, tok, batch, dev, opt, sch, return_raw_grads=False)`
- `main()`

### scratch/optimizer_memory_ablation.py
OPTIMIZER-MEMORY-ABLATION-1 instrument (PRE-REG RESULTS L74310, AMENDMENT -PRE-INSTRUMENT L74620): selective first-moment erasure at a stored interior milestone of the stock-OneCycle (A) and backward-SequenceLR (B) writers, continued on the byte-identical future stream.

- `receipt_path(mode)`
- `stream_path(mode)`
- `epoch_position(step, n_enc, bs=BS)` — 1-based trainer step -> (epoch, position) under the stock nopack loop (E = n_enc // bs steps per epoch).
- `epoch_order(starts, ep)`
- `leg_slices(starts, n_enc, first_step, n_steps)` — The (start, end) enc slices consumed by steps first_step .. first_step + n_steps - 1, epoch crossings handled.
- `future_stream(tok)`
- `batch_tensors(tok, batch, dev)`
- `loss_of(model, ids, mask)`
- `make_sched(kind, opt)`
- `group_record(opt)`
- `resume_sched(kind, opt, anchor, serialized)` — Fresh scheduler stepped (anchor - 1) times must equal the serialized group EXACTLY; then the pending step (the tail of
- `apply_arm(opt, arm)` — C: native. Z: selective first-moment erasure (exp_avg <- 0; exp_avg_sq, step counter, weights untouched).
- `assert_no_dropout(model)`
- `sd_cpu(model)`
- `flat(sd, segs, d)`
- `sd_equal(sd1, sd2)`
- `run_leg(model, opt, sched, tok, enc, slices, dev, horizons, on_step=None)` — The trainer's loop verbatim (backward, clip 1.0, opt.step, guarded sched.step, zero_grad) over `slices`; snapshots at
- `held_ce(model, tok, held, dev)`
- `clipped_grad(model, tok, batch, dev, segs, d)` — The trainer's gradient on one batch (backward from the trainer's loss), flattened under the law in the MODEL's dtype
- `bar1_law(model, opt, c, segs, step_next, grp, eps=1e-08)` — a_carry_given_batch, u_C, a_C, a_Z per the amended law (float64, GLOBAL). Returns the norms and n_pred plus, for the
- `virtual_u(model, opt, c, segs, d, step_next, grp, eps=1e-08)` — The native (C) update u_C per tensor under the virtual law, flattened float64 (for P0.c).
- `readout(W_anchor, W_C, W_X, segs)`
- `adjudicate(w)` — w: per-writer dict {n_Z: {h: v}, n_E: {h: v}, dCE_Z: {h: v}, dCE_E: {h: v}, n_pred: float, h_end: int}. Pure; literal thresholds; inclusive.
- `program_label(per_writer)`
- `p0d(rho_cpu, rho_env, dce)`
- `git_state()`
- `now()`
- `base_record(mode, tok, stream_info, dev_cpu, dev_mps)`
- `bind(writer, tok, dev)` — Model + optimizer from the anchor milestone (OGD0 bind_state), serialized group captured BEFORE any scheduler exists.
- `load_target(writer)`
- `mode_desk_bar1(tok, enc, starts, info, segs, d, dev_cpu, rec, stream)`
- `snapshot_dir(writer, arm)`
- `save_snap(writer, arm, h, sd, opt=None)`
- `one_leg(writer, arm, tok, enc, slices, dev, segs, d, stream, rec_cell, keep_opt_at_end=False, horizons=None)`
- `mode_stage0(tok, enc, starts, info, segs, d, dev_cpu, dev_mps, held, rec, stream)`
- `mode_stage1(tok, enc, starts, info, segs, d, dev_cpu, held, rec, stream, stage0)`
- `build_smoke_anchor(tok, enc, starts, info, dev)` — seed-6 W_0 + WARM real steps of the epoch-0 stream under the stock scheduler -> checkpoints/oma1_smoke/*/m000003.pt
- `main()`

### scratch/oracle_worker.py
Standalone oracle worker for timeboxed p.check (MOE-GT-6 v3).


### scratch/ozaki_2b_bisect.py
*(no docstring)*


### scratch/ozaki_2b_check.py
2b re-check with an EXACT verifier (Fraction arithmetic — the first checker itself rounded: c*2^74 > 2^53).


### scratch/ozaki_2b_debug.py
*(no docstring)*


### scratch/ozaki_2b_ident.py
*(no docstring)*


### scratch/ozaki_cuda.py
Ozaki rung 2a (cuda, 3080): the wall-clock race. Slices of s=8 bits are exactly representable in TF32's 11 significant bits and the tensor-core accumulator is full fp32 — with block<=256 along K, partial sums stay <= 2^24 = exactly representable: TENSOR CORES AS EXACT INTEGER UNITS. Race: sliced-exact (full + triangular) vs native fp64 (rationed 1/64 on gaming cards) vs fp32/TF32. Error scored against a CPU fp64 reference (itself ~1e-16).

- `slices_of(F, s)`
- `sliced_matmul(A, B, s=S, block=BLOCK, tri=None)`
- `bench(name, fn, n=3)`

### scratch/ozaki_cuda2.py
Ozaki rung 2a-v2 (3080): lift the wall floor with the three named fixes. (1) WEIGHT slices amortized (static in inference/metabolism — timed loop slices only the activation side); (2) recombination grouped per (i+j) diagonal — fp64 elementwise falls 36 -> ~13 ops per block; (3) int8 tensor cores (torch._int_mm, int32 accumulate: exact at s=6 with row-wide blocks, products*N <= 2^25 << 2^31). Same error scoring vs CPU fp64 reference as v1.

- `slices_of(F, s)`
- `prep(M, s, block, side)` — block-align + slice; returns per-block (exp, [slices])
- `sliced_v2(Bmat, Aprep, s, block, tri=None, int8=False)`
- `bench(name, fn, n=3)`

### scratch/ozaki_cuda3.py
Ozaki rung 2a-v3 (3080): three lifts on the v2 crossover. (A) fp16 TENSOR CORES as exact integer units (s=8 slices exact in     fp16's 11-bit mantissa; fp32 accumulate; 2x TF32 rate on Ampere). (B) recombination bottleneck fix: per-diagonal partial sums carried     as fp32 (exact: diagonal sums of s=6 int products stay < 2^24     within a block-diagonal), converted to fp64 ONCE per block. (C) ZERO-ROUNDING OUTPUT: double-double (two-float64) accumulation     via elementwise two-sum on GPU, spot-verified against exact     big-integer arithmetic — deviation must be 0, not small.

- `slices_of(F, s)`
- `prep(M, s, block, side)`
- `run(Bmat, Aprep, s, block, tri=None, mm='fp32', dd=False)`
- `bench(name, fn, n=3)`
- `to_int(M)`

### scratch/ozaki_cuda4.py
Ozaki rung v4 (3080): two escalations past the v3 crossover. (A) RNS-GEMM (Chinese Remainder Theorem): integers represented by     residues mod k small primes — multiplication is CHANNEL-LOCAL     (k matmuls, NO cross products, no carries) vs slicing's k^2.     Reconstruction: Garner mixed-radix digits (all mod-p arithmetic     exact in fp64), assembled into double-double with 26-bit-split     radix constants (every elementwise product exact by construction). (B) fp64-INPUT exact matmul via int8 slicing — the product of two     fp64 matrices carries ~106+ bits of true detail: fp128-grade     linear algebra on a gaming card, spot-verified vs big integers.

- `to_fixed(M)`
- `rns_gemm(IA, IB)` — returns dd (hi, lo) of the EXACT integer product matrix
- `_split26(x)` — split python int into exact <=26-bit*2^shift fp64 chunks
- `slices_of(F, s)`
- `exact64(A, B, s=6)`
- `to_int64(M)`
- `big(M)`

### scratch/ozaki_cuda5.py
Ozaki v5 — THE STAY-IN-RNS PIPELINE (the exactness endgame test). A 4-layer linear chain computed ENTIRELY in residue space: residues stay < p (int8) at every depth while the positional value grows 16 -> ~124 bits; one Garner exit at the end. Sized correctly this time: 16-bit fixed-point inputs/weights (known growth: b_{i+1} = b_i + 16 + 11), 20 primes (M ~ 2^133 > 2^125 needed). Arms: (a) native fp64 chain (fast, WRONG — rounds every layer); (b) RNS single-exit (the lazy pipeline); (c) RNS exit-every-layer (what naive use would do); (d) fractional-CRT cheap estimate (the lazy exit for decisions). Truth: full big-int chain at N=128; walls at N=2048.

- `make(N, seed)`
- `to_rns(I)`
- `rns_matmul(rW, rX)` — one layer, all channels; residues in -> residues out (int8)
- `garner(rX)`
- `frac_crt(rX)` — fractional CRT: value/M mod 1 ~= sum r_i*w_i mod 1 — one fp64
- `fp64_chain()`

### scratch/ozaki_cuda6.py
Ozaki v6 — EXACT vs fp256 (which exists only as software). fp64-input matmul, N=128. Arms:   (a) our pipeline: int8-TC slices + 6-COMPONENT expansion exit       (~318 bits >> fp256's 237) — spot-verified vs big integers       (deviation must be 0);   (b) mpmath at 256-bit (dps=77) on CPU — the only way fp256 exists;       its rounding error vs the same big-int truth is measured too. Scored on both axes: exactness and wall.

- `slices_of(F, s)`
- `exact_expansion(A, B, s=6)`

### scratch/ozaki_fused.py
Fused Ozaki recombination kernel (Triton, cuda). The measured bottleneck: 36-64 separate elementwise passes (scale + two-sum per slice-pair), each a full N^2 fp64 round-trip. This kernel does the whole recombination in ONE pass: per element, loop pairs in registers, two-sum locally, write hi/lo once. Exactness preserved (every op identical, just fused). Race: v2 int8 full-exact with looped recombination vs fused; bar = beat native fp64's ~41 ms.

- `recombine_kernel(P, SC, EA, EB, HI, LO, n_pairs, NN, NCOL, BLOCK: tl.constexpr)`
- `slices_of(F, s)`
- `prep(M, s, dim)`
- `exact_fused(A, B, s=6)`
- `exact_looped(A, B, s=6)`
- `bench(name, fn, n=3)`

### scratch/ozaki_rung1.py
Ozaki rung 1: block-aligned int-sliced matmul, CPU reference. Proves EXACTNESS (not 'better'): ground truth = exact integer arithmetic on the fp32 inputs (every fp32 is a dyadic rational, so the true product is computable exactly in Python ints). Arms:   (a) plain fp32 matmul   (b) naive bitmask slicing, fp32 partials (the midnight 2x floor)   (c) aligned int-slice, int64 accumulation (the real scheme)   (d) aligned slice, s=7, fp32 accumulation (the MPS-ready variant:       fp32 units as exact fixed-point accumulators, 2s+log2(b)<=24) Alignment granularity swept: whole-row vs block-32.

- `exact_ref(A, B)`
- `relerr(C, P, sh)`
- `report(name, C)`
- `naive_slice(M, k=3, s=8)`
- `aligned_matmul(A, B, s, k, block, acc)` — A row-blocks share an exponent; B col-blocks share an exponent.

### scratch/ozaki_rung1b.py
Ozaki rung 1b: ADAPTIVE aligned int-slicing — slice until residual is exactly zero (finite mantissas terminate), so the transform is error-FREE by construction; only the fp64 recombination rounds. Metric: normwise (max abs err / max abs true) + worst entrywise.

- `to_int(M)`
- `err(C)`
- `slices(F, s)`
- `aligned(A, B, s, block, acc, adaptive=True, k=None)`

### scratch/ozaki_rung2bc.py
Ozaki rungs 2b+2c (CPU). 2b: recombine partials into a Shewchuk EXPANSION (exact two-sum chain) instead of one fp64 — the last rounding site removed; verify vs exact integer reference. 2c: chain matmuls L layers deep (linear net, no nonlinearity so the exact reference stays computable): fp32 error compounds per layer; exact pipeline carries the expansion between layers — error should stay at the OUTPUT-format floor regardless of depth.

- `two_sum(a, b)`
- `exp_add(e, x)`
- `to_int(M)`
- `slices(F, s)`
- `aligned_partials(A, B, s=8, block=32)` — yield (scaled partial matrices) — each exactly representable
- `dd_chain(mats)`

### scratch/p2_crown_draws.py
HARDENING-P2 R8: the crown tie at three fresh problem-set draws (PRE-REG HARDENING-P2). Both crown artifacts gated PAIRED per draw at G.GATE_BAND offsets +1M/+2M/+3M, one session, one device. Deterministic for frozen weights; paired per-draw deltas only.


### scratch/p3_autopsy.py
HARDENING-P3 R2 wrapper (autopsy leg): per-(layer,head) deletion map on a FRESH-SEED h8 crystal — frozen scratch/head_autopsy.py untouched (it is __main__-guarded; we import, point CKPT at the seed's EMA checkpoint, and run main()). The autopsy READS only — no save-redirect needed. After the driver's own map + min/max/ctrl full gates, two FIXED-CELL full gates (L1h7, L1h4 — the original crystal's extremes) answer the secondary identity question: do the named cells transport across seeds, or is only the STRUCTURE (sparse critical circuit) seed-stable?

- `drop(li, h)`

### scratch/p3_bits.py
HARDENING-P3 R9 wrapper: the bits-dimension 19M row pooled at n=3 — frozen drivers untouched (tournament_birth.main for the ternary arm; train_mathnative.main for the fp32 comparator), with the standard hard gates: D2 excision on load_rows (patched BEFORE either driver binds it), refuse-if-exists on every OUT, seed via BIRTH_SEED env.

- `excised_load_rows(*a, **kw)`

### scratch/p3_ffnslack.py
HARDENING-P3 R3 wrapper: ffn-slack ENDPOINTS (d56 f224 v f128) on the D2-EXCISED diet — frozen driver scratch/sym_birth.py untouched (import-and-override, the p3_umoe_soft/p3_grav2 pattern). train_mathnative.load_rows is patched BEFORE sym_birth's from-import binds it, so the excision covers the driver's diet verbatim.

- `excised_load_rows(*a, **kw)`

### scratch/p3_grav2.py
HARDENING-P3 R6 wrapper: GRAV-2 contractivity-tax paired births on the D2-EXCISED diet (frozen driver grav2_spacetime.py untouched; import-and-override, the p3_umoe_soft pattern). OUT names collide with the originals at SEED=1 — this wrapper REFUSES SEED values whose checkpoint already exists (cited-evidence guard) unless OTAG-style suffixing is added upstream; run seeds 2/3/4.

- `excised_load_rows(*a, **kw)`

### scratch/p3_quat.py
HARDENING-P3 R7 wrapper: the quaternionic 4x conversion toll gets n=3 warm-epoch seeds — frozen scratch/quat_convert.py untouched (import-and-override; the driver runs at import).

- `class RedirectedRandom`
- `redirected_seed(s)`
- `excised_load_rows(*a, **kw)`
- `redirected_save(obj, path, *a, **kw)`

### scratch/p3_stream2x2.py
HARDENING-P3 R4 wrapper: the cooldown small-delta cell of the streaming 2x2 gets n=3 paired seeds — frozen driver scratch/streaming_birth_d256.py untouched (import-and-override).

- `excised_load_rows(*a, **kw)`
- `redirected_save(obj, path, *a, **kw)`

### scratch/p3_umoe_soft.py
HARDENING-P3 R5 wrapper: UMOE soft-routing seeds on the D2-EXCISED diet (frozen driver umoe_conserve.py untouched — import-and-override; the loader filter is the Phase-1 law applied at load time, receipt printed).

- `excised_load_rows(*a, **kw)`

### scratch/pack_baselines.py
PACKED CRYSTAL C3 (pre-reg 2026-07-29 eve): GPTQ/AWQ/HQQ honest table on d64h8 EMA. Baselines from llmopt/quantize/methods.py on every block Linear; calibration activations hooked from 24 prompts at GATE_BAND+500_000 seed offsets (never the gate band). Arms: {rtn,gptq,awq,hqq} x {5,3} bits -> full gate + mean DeltaKL v fp logits + calibration wall-time. C1 controls reused (fp 58, packed 58). __main__-guarded.

- `calib_prompts(tok)`
- `capture(model, prompts, dev)` — -> {key: X [n, in]} inputs of every block Linear + fp logits.
- `main()`

### scratch/pack_c6.py
PACKED CRYSTAL C6 (pre-reg 2026-07-29 night, Artin's GO): external validity on Qwen2.5-0.5B (3080). Arms: sigma-pack (q=ceil(2/sigma) per tensor, closed form) v HQQ (matched bits, group 64) v RTN. Score: mean DeltaKL/token v fp16 on 16 fixed prompts + perplexity on a fixed README slice + per-arm quantization wall-time. Fake-quant only. __main__-guarded.

- `sigma_pack(w)`
- `sigma_pack_row(w)` — C6b/C6c: per-output-row sigma — still closed-form, zero
- `main()`

### scratch/pack_c7.py
PACKED CRYSTAL C7 (pre-reg 2026-07-29 late, Artin's GO): the at-capacity transport claim. OLMoE-1B-7B: sigma[row] v rtn v hqq fake-quant on ROUTED EXPERT tensors (control arm: same on dense attention tensors). Capacity meter reads both groups first. DeltaKL on 16 fixed prompts + README-slice ppl + wall-times. Mac 36GB / MPS. __main__-guarded.

- `sigma_row(w)`
- `group_of(name)`
- `main()` — Streaming design (v2 after the OOM kill): the model is

### scratch/pack_crystal.py
THE PACKED CRYSTAL C0+C1 (pre-reg 2026-07-29 eve): real bytes for the sigma-law. C0: per-tensor denominator q_t = ceil(2/sigma_t) (grid step <= sigma/2, below the knee), codes = round(W*q_t) packed to ceil(log2(span)) bits, one (q_t, offset) per tensor -> .npz + reader. Norms/emb/head stay fp32 (tiny, never snapped). C1: full gates on packed v fresh fp control, same device — bar: within sigma (~3.5). Reports bits/wt, Shannon entropy of the code stream (Gaussian-capacity check), artifact bytes v fp32/fp16. __main__-guarded.

- `pack_tensor(w)` — -> (packed bytes, q, minc, bits, shape, entropy_bits_total)
- `unpack_tensor(packed, q, minc, bits, shape)`
- `pack_crystal(sd, path)` — Pack all 2-D block weights; passthrough the rest. Returns stats.
- `load_crystal(path)`
- `main()`

### scratch/pack_decode.py
P3 THE DETERMINISTIC DECODE (pre-reg 2026-07-30): fixed-point twin of the MicroLM forward on the packed d64h8 crystal. Every op is exact integer arithmetic or a SHIPPED-table lookup — no libm in the path. GEMMs run on the exact-fp32 integer carrier with hi/lo splitting (every partial < 2^24, printed). Tables are generated once (CPU) and saved to checkpoints/p3_tables.pt — ship the SAME file to every device. Usage:   python scratch/pack_decode.py tables   # generate + save tables   python scratch/pack_decode.py hash     # 40-tok greedy battery hash   python scratch/pack_decode.py gate     # full gate (capability price) __main__-guarded.

- `make_tables()` — CPU, once. Shipped — never regenerated per device.
- `rdiv(x, d)` — round-half-away integer division, exact + deterministic.
- `isqrt_newton(n, iters=30)` — integer sqrt of int64 scalar tensor via Newton; exact floor.
- `class DetLM` (gemm, rmsnorm, rope, attn, step, gemm_embed, greedy)
- `cmd_hash()`
- `class GateShim` (forward, eval)
- `cmd_gate()`
- `cmd_battery()` — A1 gate-pooling cell (revival-sweep Tier A, 2026-07-31):

### scratch/pack_determinism.py
PACKED CRYSTAL C4 (pre-reg 2026-07-29 night): cross-device determinism. Hash A: integer-GEMM outputs of every block Linear's sigma-law codes x a fixed integer activation battery, accumulated via fp64 matmul (all partials integers < 2^53 -> EXACT, reduction- order-invariant) — must match across devices. Hash B: fp32 full forward logits on a fixed prompt battery — expected to differ. Greedy token streams reported alongside. Run on each machine at the same commit; compare printed hashes. __main__-guarded.

- `main()`

### scratch/pack_gemv.py
PACKED CRYSTAL C2 (pre-reg 2026-07-29 night): dequant-fused sigma-pack GEMV. Runtime format: int8 codes (byte-aligned twin of the 5-bit disk pack) + ONE fp scale per tensor (1/q_t). Kernel in int4_gemv v3 style: one simdgroup per row, char4 weight + half4 activation loads, simd_sum, scale once per row. Correctness v fp reference, then bench v fp16 GEMV at crystal AND large shapes; bandwidth-model prediction printed next to measured. mx.eval every timed iteration (lazy-graph scar). __main__-guarded.

- `pack8(w)` — fp [N, D] -> (codes int8, scale). sigma-law: q = ceil(2/std),
- `crystal8_gemv(x, codes, scale)`
- `bench(fn, iters=200)`
- `main()`
- `pack5(w)` — fp [N, D] (D % 6 == 0) -> (words uint32 [N, D/6], scale,
- `crystal5_gemv(x, words, scale, d)`
- `main5()`

### scratch/pack_p2a.py
P2a-v2 THE ANALYTIC-CLIP ALLOCATOR (pre-reg 2026-07-29 close): zero-calibration span attack on SmolLM2-1.7B (Mac). Arms: rtn per-row absmax | sigma-clip k in {4,6,8} (grid over +-min(absmax, k*sigma), outliers saturate) | hqq. DeltaKL + README ppl + wall-time, C6 harness form. __main__-guarded.

- `grid_q(w, rng, bits)` — Per-row symmetric uniform grid over [-rng, rng]; saturate.
- `main()`

### scratch/pack_rans.py
P6-v2 (pre-reg 2026-07-30): rANS the packed artifacts — the entropy bound as real bytes. constriction static-Categorical rANS per tensor (frequency table stored alongside, overhead counted). Cells: house packed_*.npz crystals; Qwen3 blackhole parts. Every stream verified by exact roundtrip. __main__-guarded.

- `rans_bytes(codes, verify=True)` — codes int array -> (compressed bytes incl. table, entropy
- `house()`
- `qwen()`
- `main()`

### scratch/pack_tiered.py
PACKED CRYSTAL C5 (pre-reg 2026-07-29 night): the tiered pack. matryoshka_d56_3tier.pt -> nested artifact: non-gate tensors packed once (C0 rule); gate.weight payloads nested — tier-8 base = numel/8 orbit representatives of P_C8, tier-2 payload = numel/2 delta v the QUANTIZED tier-8 prediction, dense payload = full delta v reconstructed tier-2. Each payload sigma-law-quantized on its own sigma. Desk identity check, then full gates on all three packed tiers (booked fp tiers: 57/57/48). __main__-guarded.

- `perm(n, nb, s)`
- `project(W, nb)`
- `recon(rep, nb, n_out)` — rep [n_out/nb, n_in] (rows i%nb==0 of a C_nb-invariant W).
- `squant(x)` — sigma-law quantize; -> (xq, q, bits, nbits_total)
- `main()`

### scratch/paper_figs.py
Publication PDF figures for the entropy-bound packing paper.

- `_save(fig, name: str) -> Path`
- `fig_packing_curve()`
- `fig_capacity_meter()`
- `fig_quant_knee()`
- `fig_symmetry_toll()`

### scratch/perturbation_response_gram_desk.py
PERTURBATION-RESPONSE-GRAM-DESK-0: zero-training Gram desk on the booked RANDOM-DIRECTION-CONTROL-1 snapshots (C / R1 / R2 / R3) and the locked FIRST-MOMENT-ERASURE-LADDER-2 eps = 1e-1 snapshots (M), writer A, anchor 7200, the 12 registered horizons.

- `class Abort`
- `class WallLimit`
- `sha256_file(p)`
- `git(*args)`
- `now()`
- `finite(x)`
- `segments(sd)` — [(key, start, end, group)] over the 59 registered tensors in sorted-key order, shapes from the state dict itself.
- `flat(sd, segs, d)`
- `group_index(segs)`
- `cosine(a, b)`
- `gram_stats(vecs, names)` — Normalized Gram of the named vectors: cosine matrix, eigenvalues (descending), top / trace, participation rank
- `gram_block(vecs_by_arm, gidx)` — Global + per-group + random-only Gram readouts for {arm: vec}.
- `windows(grid)`
- `window_vector(dev_of, arm, h_from, h_to)` — dev_arm(h_to) - dev_arm(h_from); None when either horizon is absent from the loaded grid.
- `lag_matrix(inc_a, inc_b)` — cos(D_a(i), D_b(j)) over all window pairs (rows i = a's windows, columns j = b's windows).
- `named_cells(dev_of, gidx)` — The registered lag cells: for each R arm, the cosine of the two window vectors globally and per group.
- `load_receipts()`
- `snapshot_refs(rdc1, fmel2, grid)` — {arm: {h: {path, sha256, state_digest}}} for C / R1 / R2 / R3 from RDC1 and M from FMEL2's eps = 1e-1 arm; every
- `verify_files(refs)`
- `load_flat(ref, arm, h, segs, d)`
- `install_wall_limit(seconds)`
- `main()`
- `finish(rec, t0)`

### scratch/phase4_rewrite.py
One-shot Phase 4 rewriter: replace the default-accelerator idiom with pick_device() in the FREE files listed by phase4_sites.py.

- `insert_import(text: str) -> str`
- `main() -> None`

### scratch/phase4_sites.py
One-shot Phase 4 survey: device-idiom sites x CODEMAP class. Output drives the migration list; only class UNCITED or package rows are migrated. --bootstrap lists sys.path.insert sites instead.


### scratch/phase4_unboot.py
One-shot Phase 4.3: delete sys.path.insert bootstrap lines in the UNCITED files passed as args. Handles the one-line form and the two-line continuation form (open paren balance). py_compile checks the result; reverts the file on failure.


### scratch/phase5_deadcode.py
One-shot Phase 5 dead-code sweep (report only, no edits): AST walk of llmopt/ (vendor excluded) collecting module-level def/class names, then grep the whole repo (llmopt, scripts, scratch, tests) for references. Prints names with zero references outside their own definition line. Triage is the caller's job — battery-pinned bodies and __getattr__-reached names are NOT safe to delete on this signal alone.


### scratch/phase_portrait_precompute.py
PHASE-PORTRAIT-1 precompute: milestones -> data/anim/phase.npz.

- `gate_rows(sd: dict) -> torch.Tensor`
- `main() -> None`

### scratch/phys_probe.py
Physics rung 1 probe: greedy emission on held-out phys steps (seeds 17-19), sympy-equivalence in t, fork-isolated. No math gate — the physics expert is vocab-41, a separate model class by design. Usage: phys_probe.py <ckpt>

- `_equiv(q, pred, gold)`
- `equiv(pred, gold, deadline=10)`

### scratch/pincer_dist_probe.py
Pincer distribution readout (Artin's quantum-frame ask, 2026-07-26 night; pre-reg in RESULTS): the engine enumerates the COMPLETE legal move set for a state (the classical superposition, exact by construction); each crystal supplies a distribution over it (teacher-forced sequence log-probs, no generation). Question: are the amplitudes CALIBRATED — does model mass track which moves actually lead to the root (fork-isolated engine solves as value labels)?

- `_solve_worker(expr_s, q)`
- `solve_isolated(expr_s)`
- `load(ckpt)`
- `seq_logp(model, prefix, targets)` — Raw (T=1) summed log-prob of each target continuation after
- `spearman(xs, ys)`

### scratch/pincer_dist_report.py
Aggregate logs/pp_dist_probe.jsonl (pincer distribution readout). Every dimension the sidecar carries, reported against chance: per-model calibration (mass-on-solving v uniform baseline, top-1 v chance, Spearman, entropy), per-level split, per-rule-family solve rates + model mass, calibration deciles (pooled children: predicted mass v realized solve freq), length bias. Pure read — no model, no oracle.


### scratch/pincer_labels_v2.py
Pincer label prep v2 — the MIGRATED replacement for pincer_r1b_labels.py (migration mandated by the results-hardening spec: the v1 driver calls successors() IN-PROCESS under derivation.py's SIGALRM box — the one true checkpoint-selection carrier left in the program. SIGALRM cannot box sympy; rows whose replay hangs vanish silently and the MISS class is undercounted).

- `_worker(cur_s, nxt_s, q)` — Replay one row; runs in a fork, killed from outside.
- `classify(names)` — Verbatim v1 decision structure (behavior-guarded).
- `main()`

### scratch/pincer_r0.py
Pincer R0: conjecture-leg readout (spec 2026-07-26-reverse-llmue-pincer.md, cell R0; pre-reg in RESULTS).


### scratch/pincer_r0b.py
R0b: collapse-ordered readout (pre-reg in RESULTS 2026-07-26 late). The honest Grover residue: does checking candidates in descending model-mass order reach the first verified solution in fewer ORACLE CALLS than random/sampling order? All candidates are oracle-checked once (instrument cost, not protocol cost); orders are then evaluated on the recorded truth.

- `seq_logp(prefix, targets)`

### scratch/pincer_r1_indist.py
Pincer R1a-INDIST (Phase-4 row 1 of the results-hardening false-null hunt; pre-reg in RESULTS before fire): the R1a peeling probe re-run on IN-DISTRIBUTION prompts.

- `_mint_child(prob, q)` — One forward engine step; first encodable child (fork).
- `main()`

### scratch/pincer_r1_probe.py
Pincer R1 backward-validity probe (spec 2026-07-26-reverse-llmue-pincer.md, cell R1; pre-reg in RESULTS).


### scratch/pincer_r1b_labels.py
Pincer R1b prep: (t, rule, child)-label recovery by engine replay (spec 2026-07-26-reverse-llmue-pincer.md amendment 1/2).


### scratch/pincer_r8.py
Pincer R8: meet v1 — full protocol (conjecture + peel + meet) vs let-it-finish forward re-roll at equal sampled-token budget (spec amendment 3; pre-reg in RESULTS 2026-07-26 night).

- `load(p)`
- `wave(model, cur, seeds, arm)`
- `chain_search(model, root, seed0, arm, goal=None, plies=12)` — Greedy verified chain (gate discipline); if goal set given,

### scratch/place1_gravity.py
PLACE-1 (pre-reg 2026-07-30): inference-time gravity — co-routing prefetch v popularity on real OLMoE traces. Mac, after UMOE-3. Usage: python scratch/place1_gravity.py

- `collect()`
- `main()`

### scratch/polar_snap.py
POLAR-SPLIT SNAP (pre-reg 2026-07-29 day: escalation-engine cell 4). cplx_none.pt (unconstrained complex FFN, d384/f1536/h6): quantize the complex gate/up weights |c| COARSE x arg(c) FINE v uniform re/im grids, both expressed in sigma units (sigma law rider), bits/complex MEASURED as log2(#distinct values used). Fence: gate+up only (the complex-paired tensors); qkv/o/down untouched. Desk, MPS.

- `split(W)`
- `snap_uniform(sd, u)`
- `snap_polar(sd, mstep, na)`
- `gate(sd, tag, bits=None)`

### scratch/practice_mine.py
PRACTICE MODE, model-side (the mirror of axiom's arg-10): duo-wave rollouts that (1) BANK verified steps from ALL attempts — solved or not (the solved-only leak fix, Artin) — tagging rows by outcome so the gen-8 A/B can split them; (2) LOG stuck states — the exact cur where every unsolved attempt died — to a worklist in axiom's format ({id, level, root, from, why, plies}), ready for the stuck-state exchange AND as maximum-surprise metabolic v4 food.

- `skeleton(e)`
- `binof(n)`

### scratch/probe_int_device_parity.py
Probe: are the integer-battery primitives bit-identical off the CPU?

- `pick_device(argv)`
- `primitives(dev, tensors)` — Every integer op the battery's forward and backward chain uses.
- `main()`

### scratch/prologue_arms.py
Zero-birth prologue arms (Opus-5 reviewer, 2026-07-25): S4 symmetry-without-zero PTQ, sparsity control at ternary's zero-fraction, and the gauge-commutation checkpoint pair.

- `s4_rows(w)` — {±1/3, ±1} x per-channel absmax: symmetric, 2 bits, NO zero.
- `ternary_rows(w)` — Absmean ternary (reference zero-fraction source).
- `sparse_rows(w)` — fp32 magnitudes, pruned to the SAME zero-fraction ternary
- `gauge_flip(sd)` — Sign-flip gauge on half the FFN hidden units: flip rows of
- `main()`
- `m4_rows(w)` — Asymmetric M4-style PTQ {-1,0,1,2} x per-channel scale — the

### scratch/ptq4_arms.py
Scalar 4-bit PTQ arms (the tournament's missing bracket point): P4 powers-of-two ladder, LM-16-zero (k-means), NF4-style quantile codebook — all per-output-channel, on the 19M infix twin. Rides the Lloyd-Max race harness; gates run separately on MPS.

- `p4_rows(w: torch.Tensor) -> torch.Tensor` — {0, ±1/4, ±1/2, ±1, ±2, ±4, ±8} x per-channel unit (absmax/8):
- `nf4_rows(w: torch.Tensor, k: int=16) -> torch.Tensor` — Equal-mass quantile codebook per channel (NF4-style, but on
- `main() -> None`

### scratch/qcuda_tower_qualify.py
qcuda-tower qualification ladder, steps a-c (3080; spec 2026-08-19-qcuda-tower-runtime).

- `_fsha(rel)`
- `synth_case(R, C, exps, seed)` — exps: explicit uint8 array (len n//128) — edge claims name
- `main()`

### scratch/qmetal_dep_check.py
Does the ablation stand-in of scratch/qwen_metal_breakdown.py really keep its upstream work alive? The stand-in returns x[..., :1] * 0.0 + c. MLX evaluates lazily and prunes anything the requested output does not depend on, so the question is whether the multiply by zero is folded away. Three timings of mx.eval on identical shapes, medians of REPEATS:   upstream   y = A @ x          (a large float32 matmul, the upstream work)   standin    z = (A @ x)[..., :1] * 0.0 + c   constant   w = c              (no upstream at all) If standin is within a few percent of upstream and far above constant, the dependence is preserved and the breakdown's attribution stands as approximate (overlap and dispatch sharing remain). A second check runs the real stand-in class on a fused W4 linear from arm C layer 0: the time of eval(standin(res.gemm(x))) against eval(res.gemm(x)). Receipt logs/qmetal/dep_check_<commit>.json (refuse-if-exists).

- `main() -> None`

### scratch/qmetal_oracle_dump.py
Dump the CPU oracle's full fp32 logits for one prompt plus recorded rollout tokens (the census runtime: transformers streamed decode of arm C, scratch/qwen_e0_spec_census.py construction). Receipt for the Metal-path parity check; refuse-if-exists. Env: PROMPT_IDX (default 0), STEPS (default 8), ART_DIR, VENDOR_DIR, TEACHER_DIR, OUT.

- `main() -> None`

### scratch/qmetal_prefill_kernel_study.py
Prefill operator study for the arm C Metal tower: why one fused launch over a tile of 8 activations costs almost eight single-activation launches, what each stream of the fused kernel costs at tile 8, and what the realistic alternatives (decode a matrix once, multiply with the framework GEMM) achieve on the same matrices. TIMING ONLY: the ablation variants compute wrong values by construction, the dense and framework alternatives are references for a design decision, nothing here is a parity claim and no frozen kernel or codec is touched.

- `provenance() -> dict`
- `ablation_variant(codec: str, name: str) -> str` — Frozen v3 source with one stream removed (scratch/qmetal_traffic_probe
- `main() -> None`
- `floor(prov, art, vdir, chunk, rounds, out)`

### scratch/qmetal_s16_obs.py
Observations adapter for PRE-REG QWEN-METAL-S16-V5-0: derives every registered measurement from the A/B receipt and the qualification summary in committed code (never hand-typed), refusing partial or smoke inputs, and writes the observations document the adjudicator reads.

- `main(ab_path: str, qual_path: str, prereg_path: str) -> None`

### scratch/qmetal_s16_probe.py
S16 lookup probe for the fused Metal kernels, TIMING plus a bit-identity guard. The shipped S16 kernel (llmopt.lab.qmetal._S16_SRC, the kernel every generation 1 to 4 runs for S16) expands the 16-entry level table into a per-lane float array and indexes it at run time with each nibble; the decode breakdown (OBSERVATION QWEN-METAL-DECODE-BREAKDOWN-0) left that family unexplained: unmoved by removing its activation loads, 9 percent from its code stream. This probe compiles controlled variants of the frozen source and times each on real arm C S16 matrices at a T = 1 decode workload. The frozen kernels are not modified.

- `provenance() -> dict`
- `single_row(table: str, *, word_expr='cr[j]', exp_expr='(uint)exps[row * blocks_per_row + c0 / 128]', x_load='const device float4* x4 = (const device float4*)(x + c0);\n        float4 xa = x4[0], xb = x4[1];', uniform=False) -> str`
- `share_rows(table: str, nr: int, uniform=False) -> str`
- `u4_rows(table: str) -> str` — 128-bit code loads: lane owns four consecutive words (32 weights) per
- `variant_source(name: str) -> str`
- `share_of(name: str) -> int`
- `main() -> None`

### scratch/qmetal_serve_v5_obs.py
Observations adapter for PRE-REG QWEN-METAL-S16-V5-DEFAULT-0: derives every registered measurement from the serving-path A/B receipt (scratch/bench_qmetal_serve_v5.py, MODE=ab) in committed code, refusing partial or smoke inputs, and writes the observations document the adjudicator reads.

- `main(ab_path: str, prereg_path: str) -> None`

### scratch/qmetal_traffic_probe.py
W4 activation-traffic ceiling probe for the fused Metal kernels, TIMING ONLY. Controlled variants of the frozen v3 W4 GEMV source (and the S16 source) remove one memory stream at a time; their outputs are wrong by construction and nothing here makes a numerical claim. The frozen kernels in llmopt.lab.qmetal are not modified; variants are compiled from edited copies of their source strings.

- `provenance() -> dict`
- `w4_variant(name: str) -> str`
- `s16_variant(name: str) -> str`
- `main() -> None`

### scratch/qmetal_w4_probe.py
W4 T = 1 bottleneck probe for the fused Metal kernels, TIMING plus a bit-identity guard, in the shape of the S16 lookup probe (scratch/qmetal_s16_probe.py). The shipped W4 kernel under generations 4 and 5 at tiles 1 and 2 is v4 (llmopt.lab.qmetal._W4_V4_SRC): one simdgroup owns ROWS4 = 4 consecutive rows, stages the 2 KB codebook as half4 in threadgroup memory once per row group, loads each 16-wide activation chunk once for the four rows, and per index word gathers four half4 codebook entries, scales the word's partial dot by the block's power-of-two scale and accumulates per exponent class; simd_sum per row. The generation 3 probe (OBSERVATION QWEN-METAL-DECODE-BREAKDOWN-0) measured v3 (one row per simdgroup) and the share4 variant that became v4; nothing has measured v4's own composition. This probe compiles controlled variants of a skeleton that reproduces v4's per-row operation sequence exactly and times each on real arm C W4 matrices at a T = 1 decode workload with REAL one-token activations captured from the qualified tower (the input to each probed matrix at one decode step of a real prompt). The frozen kernels are not modified.

- `provenance() -> dict`
- `rows_source(cb: str, nr: int, *, exp='dev', x_load=X_DEV, word_expr='ir[k][j]') -> str`
- `u2_source(nr: int=4) -> str` — 64-bit index loads: a lane owns two consecutive words (32 weights) per
- `variant_source(name: str) -> str`
- `share_of(name: str) -> int`
- `capture_activations(art: str, vdir: str, paths: list[str]) -> dict` — Build the qualified tower, run a real prompt (prefill then one decode
- `main() -> None`

### scratch/quat_commutant.py
Symmetry ladder S1 cell 1 (pre-reg 2026-07-28): quaternionic anti-commutant mass of FFN gate matrices. Structures I,J,K = left quaternion-unit action on 4-channel groups (I^2=J^2=K^2=-1, IJ=K); P(W) = (W - IWI - JWJ - KWK)/4; anti-mass = 1 - ||P(W)||^2/||W||^2 (0.75 = fully generic, 0 = exactly quaternionic-linear). Synthetic controls run FIRST (must read 0.0 / ~0.75) — instrument fence. Real crystals: adjacent 4-grouping + 20 random-grouping nulls.

- `quat_structs(n, perm)` — Three anticommuting structures on 4-tuples
- `project(W, So, Si)` — Commutant projection: group-average over {1,-I..,-J..,-K..}.
- `anti_mass(W, So, Si)`
- `gates(sd, layers)`

### scratch/quat_convert.py
Symmetry ladder S1 cells 2-3 (pre-reg 2026-07-28): project the wfloor d256 gates onto the quaternionic commutant (deletes 75% of gate mass), gate the projected init, then warm-train 1 epoch. Arm a: lambda=0; arm b: commutation penalty summed over I,J,K, ramped 0.1->1.0. R3 recipe verbatim otherwise. Usage: ARM=a|b python scratch/quat_convert.py


### scratch/qwen_alttok_derive.py
QWEN-ALTTOKEN-CONTROL-0 phase-1 derivation (DERIVATION-ONLY, no treatment): the five BLe-gap-matched non-vendor control tokens at the frozen HEADSWAP-IMPULSE loci, per the registered rule (PRE-REG + AMENDMENT -FREEZE-PROTOCOL in docs/RESULTS.md; rule and gate in docs/preregs/qwen-alttoken-control-0.params.json).

- `_load(name, rel)`
- `main()`

### scratch/qwen_attrib_adjudicate.py
QWEN-ATTN-ATTRIB-1 observations builder + deterministic reading.

- `_m(value, metric, population, aggregation, provenance='')`
- `build_observations(rc: dict, comp: dict) -> dict` — rc: {arm: score receipt} for B,C,F,L,Q; comp: {arm: compose
- `resolution(outcomes: dict, meas: dict) -> tuple`
- `main()`

### scratch/qwen_battery_run.py
QWEN-INFERENCE-BASELINE-0, phase E: score the frozen battery (scratch/evalsets/qwen_battery_v2.json by default; COLLECTION names another file; v1 is the superseded first freeze kept as a record) ONCE on the local arm C engine (llmopt.lab.qserve) under the collection's frozen rules (greedy, enable_thinking False, no system prompt, 384 output tokens per turn, context cap 8,192), each task in a fresh replay session, every turn's prompt ids, generated ids, text, stop reason, timings and memory recorded, every verdict by the committed validators (llmopt.lab.qbattery.score; code tasks in the sandbox, HOLD when the sandbox is unavailable). Plumbing failures (an exception, a context refusal, a sandbox failure) are recorded as "error" apart from model failures. Receipt logs/qwen_battery/results.json (refuse-if-exists; OUT overrides). THINK=1 enables the pinned template's thinking control and scores the final answer after the last </think> (qbattery.score_thinking; an unclosed block is a fail with no final answer); BUDGET=N overrides the per-turn budget; both are recorded in execution_config and the frozen rules are copied unchanged. SMOKE=1 scores the first task of each kind into logs/qwen_battery/smoke/results.json.

- `main() -> None`

### scratch/qwen_ble2_adjudicate.py
QWEN-BLE-FREEGEN-2 adjudicator: fail-closed row gate, then bars.

- `gate_rows(rows)` — Fail-closed row gate; returns the violation list (empty =
- `adjudicate(rows)` — Recomputed counts + bar outcomes. Only call after gate passes.
- `main()`

### scratch/qwen_ble2_autopsy.py
Unregistered autopsy probe: regenerate selected BLE-FREEGEN-2 xhigh rows with FULL token-ID + text capture (the frozen screen rows persist only parsed fields — banked forward fix TRAJECTORY-SIDECAR).

- `_load(name, rel)`
- `main()`

### scratch/qwen_blem_perf.py
BLEM-DECODE-PERF probe (observation-only, gates nothing; the banked riff's phase 1). Three sections, each streamed as it lands:

- `_load(name, rel)`
- `state_tensors(obj, path='state', _seen=None)` — (path, tensor) pairs reachable from a cache object.
- `physicals(past)`
- `decode(model, past, cur, n)`
- `main()`

### scratch/qwen_blem_perf2.py
BLEM-DECODE-PERF phase-2 probe (observation-only): the exact cross-tower reproduction. Build BLe, prefill the frozen item-0 prefix to the HOMEO boundary, serialize the state to CPU with value statistics per tensor (fraction of fp32 subnormals, min |nonzero|, max |x|, mean |x|); free BLe; build BLem; restore that BLe state and decode 64 tokens (the HOMEO HOT configuration, timed); then prefill the same prefix natively under BLem and decode 64 (the RH configuration, timed); value stats for the native BLem state too. Receipt: logs/qwenblemperf/perf2_receipt.json.

- `_load(name, rel)`
- `value_stats(past, st)`
- `main()`

### scratch/qwen_blem_perf3.py
BLEM-DECODE-PERF phase-3 probe (observation-only): is the 7x emergent with decode length or host-RAM pressure? BLem tower, the HOMEO item-0 boundary state (cross: BLe-generated), decode 1024 tokens with per-64-token segment rates, two arms:   A. cross state, no ballast   B. cross state, WITH ballast — two extra deep copies of the CPU      state resident (the HOMEO Phase-B RAM condition: three saved      states on a 16GB host) Then C: native BLem state, no ballast, 1024 tokens (control). Receipt: logs/qwenblemperf/perf3_receipt.json.

- `_load(name, rel)`
- `decode_segments(model, past, cur, total, seg)`
- `main()`

### scratch/qwen_capacity27b.py
QWEN-CAPACITY-METER-1: the 27B cell — M = span_bits - code_entropy per family x projection on the PINNED vendor checkpoint, streaming.

- `group_of(name)`
- `main()`

### scratch/qwen_cheap_readout.py
QWEN-CHEAP-READOUT-0 driver: arm-state candidate-set census (PRE-REG in docs/RESULTS.md; bank CHEAP-READOUT-CENSUS).

- `_load(name, rel)`
- `rk_mk(t_logits_f32, obj_logits, v_live, ks=KS)` — R_k = P(teacher top1 in obj top-k); M_k = mean teacher mass
- `rk_by_margin(t_logits_fp16, obj_logits, v_live, ms)` — Margin-stratified R_256 on the frozen MARGIN_EDGES bins;
- `main()`

### scratch/qwen_cuda_rung0.py
CUDA leg rung 0: toolchain + VRAM budget receipt (3080/WSL).

- `add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr)`
- `main() -> int`

### scratch/qwen_cuda_rung1.py
CUDA leg rung 1: single-tensor w4 decode on device, bit-exact parity against the canonical decoder (llmopt.lab.qcodec.dec_w4).

- `w4_decode_kernel(idx_ptr, cb_ptr, scale_ptr, out_ptr, n, BLK: tl.constexpr)` — One program per 128-element block: out[i] = fp32(cb[idx, lane])
- `gpu_dec_w4(buf: bytes, shape) -> np.ndarray`
- `_payload(R, C, seed=3, exp_lo=120, exp_hi=132)`
- `_edge_payload(R, C, exp_val)`
- `main() -> int`

### scratch/qwen_cuda_rung2.py
CUDA leg rung 2: one fused w4 decode+GEMV on a real projection.

- `w4_gemv_kernel(idx_ptr, cb_ptr, scale_ptr, x_ptr, y_ptr, C, nb_row, BLK_C: tl.constexpr)` — One program per output row: decode the row's w4 blocks in
- `main() -> int`

### scratch/qwen_cuda_rung3.py
CUDA leg rungs 3+4: artifact A resident in VRAM, per-layer GPU decode, full-tower forward — per-layer hidden-state error and backend-agreement KL against the CPU reference computed in the SAME process.

- `w4_decode_kernel(idx_ptr, cb_ptr, exp_ptr, out_ptr, n, BLK: tl.constexpr)`
- `class W4Gpu` (decode)
- `_fixture_gate()` — rung-1 parity set re-run against THIS kernel (in-kernel
- `build(device: str)` — Meta model + per-layer decode hooks. device='cpu' is the
- `forward1(model, ids, device)`
- `main()`

### scratch/qwen_cuda_rung4.py
CUDA leg rung 4: FUSED tower — every w4 Linear executes as a fused decode+GEMV from the resident compressed payload; no fp32 weight materialization in the decode phase.

- `w4_decode_kernel(idx_ptr, cb_ptr, exp_ptr, out_ptr, n, BLK: tl.constexpr)`
- `s16_gemv_kernel(code_ptr, lv_ptr, exp_ptr, x_ptr, y_ptr, C, BLK_C: tl.constexpr)` — s16 fused GEMV: HIGH nibble = EVEN element (qcodec
- `w4_gemv_kernel(idx_ptr, cb_ptr, exp_ptr, x_ptr, y_ptr, C, BLK_C: tl.constexpr)` — One program per output row, fused decode+dot, fp32 acc.
- `class W4Gpu` (decode_rows, gemv)
- `class S16Gpu` (gemv)
- `class FusedW4Linear` (forward)
- `_gates()`
- `build()`
- `main()`

### scratch/qwen_cycle_impulse.py
QWEN-CYCLE-IMPULSE-0 driver: cycle-triggered temperature impulse on BLe xhigh trajectories (PRE-REG frozen parameters — detector, impulse, escape — live in docs/RESULTS.md; any change is a new registration).

- `_load(name, rel)`
- `detector_fire(ids, t)` — PRE-REG detector: at generated position t (1-based count of
- `string_seed(tag)`
- `run_one(model, tok, ep, it, temp, seed, eos)`
- `main()`

### scratch/qwen_deepchat_diag.py
QWEN-EFFORT-AND-DEEPCHAT-0, study B: a bounded, read-only diagnostic of the empty completions seen in the eight-turn thinking-off travel conversation of VERDICT QWEN-CHAT-DEFAULT-0 (three consecutive immediate stops on turns 5 to 7 in both modes). The frozen conversations are the travel transcript and two fixed controls (debug, recipe) exactly as in scratch/qwen_incr_perf.CONVERSATIONS; no prompt is adapted to an output.

- `sha(ids)`
- `markers(ids)`
- `margin(rec, stop_ids)`
- `row_of(r, eng)`
- `fused_first_logits(eng, ids)` — the same prompt through the fused (non-GEMM) prefill path: top-16 on the final position.
- `compare_topk(a, b)`
- `main() -> None`

### scratch/qwen_deepchat_obs.py
Observations adapter for PRE-REG QWEN-DEEPCHAT-0 as amended by AMENDMENT QWEN-DEEPCHAT-0-ADAPTER (study B of the GO QWEN-EFFORT-AND-DEEPCHAT-0): derives the registered diagnostic measurements from the receipt of scratch/qwen_deepchat_diag.py in committed code. Bar 2 re-renders every replay turn's transcript as a ChatML string built BY HAND from the user texts and the decoded replies (the thinking-off form: an empty think block opens each assistant turn), tokenises it with the pinned tokenizer WITHOUT the chat template, and compares the sha256 of the ids with the session's recorded prompt sha256; the conjunct counts later incremental turns that fell back. Bar 3's offset conjunct compares the incremental session's measured offset with replay's on each turn.

- `chatml_sha(tok, turns, k)` — sha256 of the ids of a hand-built thinking-off ChatML transcript up to the user turn k (0-based).
- `main(receipt_path, prereg_path)`

### scratch/qwen_default1_obs.py
Observations adapter for PRE-REG QWEN-LOW-DEFAULT-1: derives the registered measurements from the integration-smoke receipt (scratch/qwen_default1_smoke.py) in committed code.

- `main(receipt_path, prereg_path)`

### scratch/qwen_default1_smoke.py
QWEN-LOW-DEFAULT-1: the fresh integration smoke of the corrected operational cache contract under the promoted defaults (Session and CLI: enable_thinking True, reasoning_effort low, 768 tokens, incremental reuse under the exact-prefix check with replay fallback, greedy, generation 5).

- `sha(ids)`
- `run_tests()`
- `session_rows(eng, sess, turns)`
- `main() -> None`

### scratch/qwen_displace_extract.py
Extract one gate_proj matrix from HF-cached Qwen2.5-0.5B base and Instruct into plot_neurons-compatible .pt files, so the --displace (central-lattice whisper-zoom) view can render an INTERNET-trained model's post-training displacement next to the closed-system natives' (the chaos-vs-structure tell, Artin's ask 2026-08-08; generator-loss lesson: this adapter is COMMITTED).


### scratch/qwen_e0_disagreement_census.py
E0 disagreement census: where and how the compressed arm C departs from the teacher on the 4,722 preserved teacher-greedy positions (read-only analysis of frozen evidence; nothing is trained, fitted or tuned here).

- `git_head()`
- `git_dirty()`
- `sha_file(p)`
- `sha_array_file(path)` — sha256 of the array's bytes (the teacher manifest hashes a.tobytes(), not the .npy file).
- `bins(v, edges)`
- `q(a)`
- `main()`

### scratch/qwen_e0_preflight.py
E0 preflight (instrument only, no bar is read): on the Mac CPU reference runtime, show that the single-sequence unpadded forward the census uses reproduces the left-padded batched forward the teacher rollouts were generated under, on arm C itself, for two prompts of different lengths; re-derive every prompt from the chat template and compare with the stored input_ids; and account eos on every rollout.

- `main() -> None`

### scratch/qwen_e0_recompute.py
Independent recomputation of the E0 measurements from the raw rows (logs/qwen_e0/<arm>/positions.jsonl), for comparison with summary.json before adjudication. Reads rows only; writes nothing.

- `main(path='logs/qwen_e0/C')`

### scratch/qwen_e0_spec_census.py
E0: greedy speculative-acceptance census for one compressed arm against the 24 preserved teacher-greedy rollouts (logs/qwenteacher_v2).

- `fsha(p: str) -> str`
- `git_commit() -> str`
- `margin_bin(m: float) -> int`
- `main() -> None`

### scratch/qwen_effort_obs.py
Observations adapter for PRE-REG QWEN-EFFORT-0 (study A of the GO QWEN-EFFORT-AND-DEEPCHAT-0): derives the registered measurements from the two effort receipts (scratch/qwen_battery_run.py under THINK=1 BUDGET=768 with EFFORT low and medium) against the historical controls (the frozen no-thinking baseline logs/qwen_battery/results_v2.json and the xhigh 768 receipt logs/qwen_battery/results_v2_think768.json), in committed code. Every thinking receipt's verdicts are recomputed from its stored replies and token ids with the committed amended scorer (qbattery.score_thinking); the baseline's are read as stored. The honest count is pass rows over all 46 tasks (error and hold rows are non-passes). Reasoning tokens count to the LAST </think>; an unterminated turn is one with no </think> id.

- `rescored(r, tasks_by_id, thinking)`
- `per_task(r, tasks_by_id, status, why, thinking)`
- `summary(r, tasks_by_id, status, thinking)`
- `main(base_path, xhigh_path, low_path, med_path, prereg_path)`

### scratch/qwen_effort_probe.py
QWEN-EFFORT-0 overnight probe: does the reasoning_effort knob change oracle-checked answer quality, and by how much?

- `make_items(n)` — String-seeded sympy items with machine-checkable answers.
- `parse_answer(text)`
- `check(ans, truth)` — sympy symbolic equivalence, never string match; int family
- `main()`

### scratch/qwen_effort_quant.py
QWEN-EFFORT-QUANT-0: does compression damage the deliberation loop before it damages answers?

- `_load(name, rel)`
- `main()`

### scratch/qwen_effort_tower.py
Free-generation screen on the QCUDA-TOWER runtime (the BLE-FREEGEN-2 instrument; spec 2026-08-19-qcuda-tower-runtime).

- `_load(name, rel)`
- `main()`

### scratch/qwen_family_probe.py
QWEN-FAMILY-PROBE-0: cheapest acceptable RATE per non-FFN family.

- `dp_levels(count, ssum, ssq, K)` — Exact optimal K-level scalar on the frozen binning (vectorized
- `probe_tensor(fam, name)` — Two passes over row-chunks so 1.27B-param tensors fit VRAM:
- `main()`

### scratch/qwen_gdn_kernel_qual.py
QWEN-GDN-KERNEL-0: qualification of mlx-lm's Metal GatedDeltaNet recurrence kernel as a substitute for the Python reference loop the released arm C serving path runs today (VERDICT QWEN-PREFILL-WALL-0 found the loop selected by the vendor's training-mode flag). Nothing here changes a default: the implementation is selected per measured call through llmopt.lab.qgdn.recurrence_path, whose receipt counts which implementation EXECUTED; the baseline arm LOOP runs today's code path unchanged.

- `sha_ids(ids)`
- `fsha(p)`
- `mem()`
- `selected(path)` — The selector for one arm; the caller records sel.receipt() after the block.
- `record_dispatch(receipt, sel, label)`
- `dnet_layers(model)`
- `state_errors(cache_a, cache_b, model)` — Per DeltaNet layer: normalized errors of the recurrent state and the conv state of cache_a against cache_b.
- `worst(errs, key='state')`
- `prose(seed, n_words)`
- `fixed_prompt(eng, seed, target)`
- `topk(row, k=16)`
- `top1_margin(z)` — argmax and the gap to the runner-up of a float64 vector.
- `teacher_rollouts(eng)`
- `stage_layers(eng, receipt)`
- `full_head_rows(eng, ids, p_len, n_gen, path)` — Chunked full-head prefill of ids through one arm; returns (float32 [n_gen, v_live] logits at the generated positions, cache, wall, selector).
- `stage_census(eng, receipt)`
- `greedy_run(eng, prompt, n_steps, path, feed=None, snaps=None)` — Prefill prompt (serving path), then n_steps greedy decode (or teacher-forced on feed); per step the argmax,
- `stage_decode(eng, receipt)`
- `run_prefill(eng, ids, path, decode=0, instrument=False)`
- `top16_diff(x, ref)`
- `preflight_ok(extra_gb)`
- `stage_heldout(eng, receipt)`
- `stage_cachehist(eng, receipt)`
- `main()`

### scratch/qwen_gdn_obs.py
Observations adapter for PRE-REG QWEN-GDN-KERNEL-0: derives the registered measurements from the five stage receipts of scratch/qwen_gdn_kernel_qual.py in committed code (never hand-written).

- `dispatch_ok(d)` — One selector receipt: the selected implementation executed, the other never, at least one call.
- `main(rdir, prereg_path)`
- `emit(prereg, valid, reasons, meas, diag, rdir, commit=None, contrasts=None)`

### scratch/qwen_gdn_promote.py
QWEN-GDN-PROMOTE-0: the acceptance run of the promoted serving default for the arm C GatedDeltaNet recurrence (llmopt.lab.qserve.DEFAULT_RECURRENCE "kernel", selected by name per layer through llmopt.lab.qtower. select_recurrence; the Python loop stays selectable as "loop"). VERDICT QWEN-GDN-KERNEL-0 qualified the kernel against the loop under the qualification instrument (llmopt.lab.qgdn.recurrence_path forcing a path process-wide); this run measures the PROMOTED CODE (the per-instance selection the Engine and the CLI actually use) and leaves the default in place only if every registered gate fires (any other outcome reverts the default to "loop" in the HOLD commit).

- `fsha(p)`
- `sha_ids(ids)`
- `mem()`
- `model_pin(vendor_dir, art_dir, info)` — The exact model artifact and configuration this run served.
- `engine_block(eng)`
- `load_engine()`
- `class arm`
- `stage_tests(eng, receipt)` — eng is None here: the suites load their own engines.
- `topk(row, k=16)`
- `run_prefill(eng, ids, name, receipt, label, decode=0)`
- `top16_diff(x, ref)`
- `fixed_prompt(eng, seed, target)`
- `stage_heldout(eng, receipt)`
- `classify_divergence(eng, receipt, prompt_ids, prefix_ids, kernel_tok, loop_tok, label)` — Both arms' logits at the divergent position, re-read along the SAME path
- `first_divergence(a, b)`
- `compare_streams(eng, receipt, label, prompt_ids, kernel_ids, loop_ids)` — Classify the first divergence of two generated streams from one prompt
- `stage_cache(eng, receipt)`
- `run_collection(eng, receipt, label, coll, thinking, effort, budget, system, name='DEFAULT')` — Every task as a fresh replay session under the arm; rows like
- `compare_tasks(eng, receipt, rows, ref_rows, label)` — Per task: the ids of every turn against the reference rows (by id); the
- `stage_battery(eng, receipt)`
- `cli_task(task, name, outdir)` — One scripts/qwen_chat.py process for one task and arm; returns the
- `stage_cli(eng, receipt)` — eng is None at entry: the subprocesses hold the tower; an engine is
- `main()`

### scratch/qwen_gdn_promote_collection.py
QWEN-GDN-PROMOTE-0: the fresh CLI collection (scratch/evalsets/ qwen_battery_v4_cli.json), 16 tasks drawn from the v3 generators (llmopt.lab.qbattery3) under a fresh stable string seed, with an exclusion guard: no task whose FIRST user turn appears in the v1, v2 or v3 collections is kept (the farm skill's exclude= rule; a two-turn task's second turn is one of four fixed v3 question templates and is not the instance). Code and instruction tasks are not drawn (their templates and function lists are fixed menus already exhausted by v3; a fresh instance there would repeat a prompt). The arithmetic, structured, two-turn and termination families are fresh INSTANCES of v3 templates, so this collection confirms behaviour on unread prompts, not on an unrelated benchmark. Written once; a run records the file's sha256 and never edits it.

- `build(seed: str=SEED) -> dict`

### scratch/qwen_gdn_promote_obs.py
Observations adapter for PRE-REG QWEN-GDN-PROMOTE-0: derives the registered measurements from the five stage receipts of scratch/qwen_gdn_promote.py in committed code (never hand-written).

- `fsha(p)`
- `engine_ok(e)`
- `main(rdir, prereg_path)`
- `emit(prereg, valid, reasons, meas, diag, rdir, commit=None, contrasts=None)`

### scratch/qwen_geometry_capture.py
QWEN-LOSSY-GEOMETRY-0, stage 1: the frozen inputs of the local representation study. For the selected layer-22 matrices (mlp.gate_proj [17408, 5120] and mlp.down_proj [5120, 17408], both W4; linear_attn. in_proj_qkv [10240, 5120], S16; gate_proj and up_proj share an input and up_proj is reported through gate_proj's captures) this driver:   1. verifies vendor shard 7's pin (sha256 and size) and reads the      ORIGINAL BF16 tensors from it (exact uint16 patterns widened to      float32, which is exact for BF16);   2. reads the arm C payloads of the same tensors from the artifact under      the digest chain, checks the manifest entries (codec, shape, length      formula), the exponent-scale range and the canonical decoder output      (llmopt.lab.qcodec.decode_entry) against the original (relative      Frobenius error of arm C, the control's figure);   3. builds the qualified tower (generation 5 default) and runs the 24      teacher rollouts (prompt plus recorded continuation, teacher-forced)      through the serving prefill path (prefill_chunked, chunk 256, GEMM),      recording the input of each selected module at EVERY position;      prompts are split by index into a development set (0 to 11) and a      blocked evaluation set (12 to 23) before any candidate is built;   4. writes the captures as float32 .npy files under DUMP (machine-local,      untracked; sha256 in the receipt) and the receipt      logs/qwen_geometry/capture.json (refuse-if-exists). Nothing in the artifact, the shards or the kernels is modified. Env: ART_DIR, VENDOR_DIR, SHARD_DIR, OUT_DIR (logs/qwen_geometry), SMOKE=1 (2 prompts, 32 tokens each, OUT_DIR logs/qwen_geometry/smoke).

- `sha_file(p)`
- `bf16_to_f32(u16: np.ndarray) -> np.ndarray`
- `main() -> None`

### scratch/qwen_geometry_obs.py
Observations adapter for PRE-REG QWEN-LOSSY-GEOMETRY-0: derives the registered measurements from the eval receipt (scratch/qwen_geometry_quant.py MODE=eval) and the transform receipt (scratch/qwen_geometry_transform.py) in committed code.

- `main(eval_path, xform_path, prereg_path)`

### scratch/qwen_geometry_quant.py
QWEN-LOSSY-GEOMETRY-0, stage 2: local representation candidates and their reconstruction fidelity, at arm C's effective bitrate, on the frozen captures of scratch/qwen_geometry_capture.py. No kernel, no model, no artifact is changed; everything here is numpy and torch on the captured tensors and activations.

- `bf16_to_f32(u16: np.ndarray) -> np.ndarray`
- `hadamard(b: int) -> np.ndarray`
- `rotate_rows(W: np.ndarray, s: np.ndarray, H: np.ndarray) -> np.ndarray` — (W diag s) H_blk along the last axis, float64.
- `rotate_x(X: np.ndarray, s: np.ndarray, H: np.ndarray) -> np.ndarray`
- `e8m0_max(Wb: np.ndarray) -> np.ndarray` — arm C's block scale: the power of two at or above the block's max |w| (float64).
- `e8m0_rms(Wb: np.ndarray) -> np.ndarray` — the power of two nearest the block's RMS (the HIGGS-style normalisation under the one-byte scale).
- `_assign(V: torch.Tensor, Cb: torch.Tensor, wdiag: torch.Tensor | None=None, chunk: int=1 << 18) -> torch.Tensor` — nearest centroid (optionally under a diagonal metric wdiag [d]).
- `kmeans(V: torch.Tensor, k: int, seed: int, iters: int, wdiag: torch.Tensor | None=None) -> torch.Tensor` — k-means++ on a 2^18 sample, then `iters` Lloyd iterations over all of V; centroids rounded to fp16.
- `gaussian_codebook(d: int, k: int, seed: int, scale_spread: bool) -> torch.Tensor` — data-free: k-means on 2^20 synthetic d-vectors ~ N(0, sigma^2 I) with sigma = 2^u,
- `lloyd_max(v: torch.Tensor, levels: int, seed: int, iters: int, w: torch.Tensor | None=None) -> torch.Tensor` — 16-level scalar quantiser by Lloyd iterations (optionally weighted); levels rounded to fp16.
- `quantize_vq(Wn: np.ndarray, Cb: np.ndarray, d: int, wdiag: np.ndarray | None=None) -> tuple[np.ndarray, np.ndarray]`
- `candidate_w4(W: np.ndarray, how: str, seed: int, s: np.ndarray | None, H: np.ndarray, xw: np.ndarray | None) -> dict` — returns reconstruction in the ORIGINAL basis (float64) plus storage and the rotated reconstruction if any.
- `candidate_s16(W: np.ndarray, how: str, seed: int, s: np.ndarray | None, H: np.ndarray, xw: np.ndarray | None) -> dict`
- `fidelity(W: np.ndarray, rec: dict, Xs: list[np.ndarray], s, H, want32: bool) -> dict` — per-prompt sums in float64; row and position distributions pooled.
- `bootstrap_ratio(cand: list[dict], ctrl: list[dict], boot: int, seed: int) -> dict`
- `main() -> None`

### scratch/qwen_geometry_transform.py
QWEN-LOSSY-GEOMETRY-0, stage 3: what the input rotation costs on Apple Metal as it would be placed in the serving decode step, measured, not assumed. The rotation x' = H_blk (s * x) is a sign flip and a block Walsh-Hadamard transform of the activation vector right before a fused linear launch; it is exact in the reals (scratch/leancheck/InputRotation.lean) and this driver measures its float32 wall on this Mac as MLX operations (no fused Metal kernel is built in this phase): block sizes 128 and 1024, two implementations (a batched matmul against the dense block Hadamard, and the butterfly), one token (T = 1) and the prefill tile (T = 256), synced median of REPEATS and pipelined per-call time over QUEUE queued calls. Then the step-level projection: one transform per DISTINCT input vector per layer when every linear map is rotated (gate and up share theirs; in_proj_qkv, in_proj_z, in_proj_a, in_proj_b share theirs; q, k, v share theirs; out_proj, o_proj and down_proj have their own), 4 per layer, 256 per decode step, against the measured 100.2 ms step and a 240 us W4 launch; and the metadata: one sign bit per input channel per rotated matrix (shareable by matrices with the same input) and nothing else (the Hadamard is implicit). Receipt logs/qwen_geometry/transform.json (refuse-if-exists). Env: REPEATS (50), QUEUE (32), OUT.

- `main() -> None`

### scratch/qwen_head_restore.py
QWEN-HEAD-RESTORE-0: does replacing only arm C's compressed S16 lm_head with the vendor's original BF16 lm_head improve teacher agreement when every preceding layer stays compressed? Head-only substitution on the frozen arm C final-norm hidden states; nothing is trained, fitted, calibrated or selected on any outcome.

- `git_head()`
- `git_dirty()`
- `sha_file(p)`
- `sha_array_file(path)` — sha256 of the array's bytes (the teacher manifest hashes a.tobytes()).
- `refuse(path)`
- `receipt_path(mode)`
- `require_clean_tree()` — A real receipt records code_commit; the tree must be that commit.
- `repo_root()`
- `provenance(mode)`
- `rss_peak_bytes()`
- `load_manifest()`
- `head_payload(man)`
- `teacher_manifest()`
- `e0_rows()`
- `census_receipt()`
- `dump_paths(rec)`
- `s16_head_device(buf, entry)` — Arm C's head decoded to float32 on the device through the kernels'
- `s16_head_f32(buf, entry)` — The decoded head only; the resident's device payload is released.
- `s16_rows_cpu(buf, entry, r0, r1)`
- `vendor_shard_path()`
- `bf16_head_host()`
- `logits_chunks(W, hidden, round_hidden_bf16=False)` — Yields (start, logits[n, V_LIVE] float32 host) for CHUNK_ROWS of hidden rows.
- `mode_preflight()`
- `load_model()`
- `serving()`
- `mode_opener()`
- `class _RecordingHead`
- `corpus_blocks(tokens, nl2)` — Block of each position: the number of paragraph breaks at or before it.
- `mode_corpus()`
- `vendor_metadata()`
- `mode_fetch()`
- `teacher_side(zt, teacher_token)`
- `class _Set`
- `build_sets(pre, cor)`
- `correspondence(sets, arms_s16)` — The float32 recompute of the S16 head on the stored hidden rows against the
- `score_arm(sets, W, round_hidden=False, prod=False)`
- `q(a)`
- `bins(x, edges)`
- `summarize(sets, arms, tside_by_set)` — Paired summaries of every arm against the primary reference s16_f32; the primary contrast is bf16_f32 v s16_f32.
- `observations(summ, rec, prereg_path)`
- `mode_score()`
- `mode_runtime()` — Serving cost of a resident bfloat16 head against the S16 head: 1,024-token
- `main()`

### scratch/qwen_headswap_impulse.py
QWEN-HEADSWAP-IMPULSE-0 driver: single vendor-top1 token injected at each of the 5 registered vendor/BLe disagreement points on BLe greedy xhigh replays (PRE-REG in docs/RESULTS.md; frozen injection table in docs/preregs/qwen-headswap-impulse-0.params.json).

- `_load(name, rel)`
- `detector_fires(ids, start_at)` — All fire positions of the frozen 32-gram detector over ids,
- `recheck_vendor_tokens(inj)` — Recompute each vendor top1 from the attested slice + pinned
- `run_branch(model, tok, ep, it, frozen_ids, inj, eos)`
- `main()`

### scratch/qwen_homeo_actuator.py
QWEN-HOMEO-ACTUATOR-0 driver: one-band precision escalation (BLe -> BLem) applied at the first frozen-detector fire of each frozen loop trajectory (PRE-REG + AMENDMENT -REFRESH in docs/RESULTS.md; constants and boundary semantics pinned in docs/preregs/qwen-homeo-actuator-0.params.json).

- `_load(name, rel)`
- `detector_fires(ids, start_at)` — All fire positions of the frozen 32-gram detector over ids,
- `_move_state(obj, device, _seen=None)` — Deep-copy a cache/state object with every tensor moved to
- `prefill(model, ids_all)` — Teacher-forced chunked prefill of ids_all[:-1]; returns
- `continue_greedy(model, past, cur, n_max, eos)`
- `sidecar(name, row, ids)`
- `score_row(arm, item, t, cont, frozen_prefix, ep, tok, eos, wall)` — Outcome primitives for one high-arm branch.
- `main()`

### scratch/qwen_homeo_adjudicate.py
QWEN-HOMEO-ACTUATOR-0 independent offline adjudicator: every bar count, the event table, the sanity-gate exactness, and both escape counts recomputed from the token-ID sidecars alone (PRIMITIVE-EVIDENCE — the producer's in-run outcome fields are non-authoritative and only compared against, never used). Correctness decodes each sidecar's ids with the vendor tokenizer and runs answer extraction + sympy equivalence implemented HERE, never the producer's parse_answer/check helpers (the item generator is shared deliberately — it defines the frozen task; the scoring path is not). Equivalence is per-family: exact zero difference for diff/expand, modulo an additive constant for the int family only (the producer applies the constant allowance to all families; disagreements surface as producer_mismatches). Receipt shape is hard-checked: exactly 9 sidecars, unique arm x item cells over {REFRESH-LOW,HOT-HIGH,REFRESH-HIGH} x items. Both artifact chains (BLe and BLem, 18 shards each) verified against their qualified digest files.

- `_load(name, rel)`
- `extract_answer(text)` — Independent extraction: the last ANSWER: line's expression.
- `oracle(ans, truth, family)` — Independent sympy equivalence: exact zero for diff/expand,
- `detector_fires(ids, start_at)`
- `verify_chain(art_dir, chain_file)`
- `main()`

### scratch/qwen_hsimpulse_adjudicate.py
QWEN-HEADSWAP-IMPULSE-0 independent offline adjudicator: every bar count, P1 check, and outcome class recomputed from the token-ID sidecars alone (PRIMITIVE-EVIDENCE — the producer's in-run outcome fields are non-authoritative and are only compared against, never used). Also: orbit classification (ORIGINAL-ORBIT-REJOIN v NEW-RECURRENCE v NO-RECURRENCE), CYCLE-comparable gap<=300 fields, and full 18-shard BLe artifact verification against the qualified digest chain.

- `_load(name, rel)`
- `detector_fires(ids, start_at)`
- `orbit_class(item, ids, pos, frozen_ids, fires_post)` — ORIGINAL-ORBIT-REJOIN: the item's original exact cycle
- `verify_shards()`
- `_tt(ids)`
- `main()`

### scratch/qwen_hsimpulse_color.py
QWEN-HEADSWAP-IMPULSE-0 tail-period color producer (descriptive, gates nothing). The committed reproduction of the ad-hoc pass that wrote logs/qwenhsimpulse/impulse_color.json: if that file already exists, this script recomputes everything from the sidecars and ASSERTS equality with the existing receipt (repro mode); otherwise it writes the file.

- `tail_period(ids, cap=400, window=800)`
- `main()`

### scratch/qwen_incr_obs.py
Observations adapter for PRE-REG QWEN-CHAT-DEFAULT-0: derives the registered measurements from the incremental-against-replay receipt (scratch/qwen_incr_perf.py) in committed code.

- `main(receipt_path, prereg_path)`

### scratch/qwen_incr_perf.py
QWEN-CHAT-DEFAULT-0, part A: the registered comparison of incremental cache reuse against full-transcript replay on realistic multi-turn conversations, both modes from a fresh engine state per conversation, one process, the serving defaults (kernel generation 5, the 2 GiB cache limit, chunk-256 GEMM prefill, fused cached decode, greedy).

- `run_conversation(eng, spec, mode)`
- `main() -> None`

### scratch/qwen_ioattrib_adjudicate.py
QWEN-IO-ATTRIB-1 observations builder + registered resolution.

- `_m(value, metric, population, aggregation, provenance='')`
- `build_observations(rc: dict, comp: dict) -> dict`
- `resolution(outcomes: dict, meas: dict) -> tuple`
- `main()`

### scratch/qwen_layer_restore.py
QWEN-LAYER-RESTORE-0: one bounded layer-restoration pilot on arm C.

- `git_head()`
- `git_dirty()`
- `sha_file(p)`
- `sha_array_file(path)`
- `refuse(path)`
- `receipt_path(name)`
- `require_clean_tree()`
- `repo_root()`
- `provenance(mode)`
- `rss_peak_bytes()`
- `load_manifest()`
- `vendor_index()`
- `target_names(idx)`
- `payload(e)`
- `armc_tensor(man, name)` — The arm C tensor decoded to float32 in the vendor layout (no load conventions applied).
- `vendor_shard_path()`
- `vendor_tensor(name, expect_shape)`
- `source_tensors(source, man, names)` — {vendor name: float32 array in the vendor layout} for one layer from
- `vendor_ready()` — The fetch receipt says ok and the shard on disk still has the pinned sha.
- `l2norm_override()` — The tower's exact-l2norm override of mlx-lm's GatedDeltaNet (the same
- `load_model()`
- `serving()`
- `set_path(root, path, value)`
- `install_dense(model, tensors)` — Install {vendor name: float32 array (vendor layout)} into the tower:
- `_tap_class()`
- `class _RecordingHead`
- `install_taps(model, boundaries)` — Taps for the named boundaries (inNN: input of layer NN; outNN: output;
- `drain(store, rows)` — Move the stored chunk arrays to host as float32 [rows, D] and clear.
- `teacher_manifest()`
- `e0_rows()`
- `validation_contexts(tok=None)` — corpus ids (356), prefix ids (6 lists), with the retokenisation and
- `corpus_blocks(tokens, nl2)`
- `e0_contexts(tman)` — [(prompt_id, prompt ids, generated ids)] in E0 row order.
- `mode_preflight()`
- `vendor_metadata()`
- `run_prefill(model, ids, store=None, chunk=CHUNK)` — One sequence through prefill_chunked with a fresh cache; returns the
- `mode_capture()`
- `dense_layer(L, tensors)` — A standalone mlx-lm DecoderLayer for layer L holding the given vendor
- `layer_forward(layer, L, x_np, chunk=None)` — Run one standalone layer over [n, D] float32 rows from a zero state:
- `mode_oracle_mlx()`
- `mode_fetch()`
- `census_dump_ok(cen, l_name)`
- `teacher_side(zt, teacher_token)`
- `new_stats(n)`
- `fill_stats(arr, i, z, zt, teacher_token, next_token=None)`
- `mode_score()`
- `q(a)`
- `bins(x, edges)`
- `load_scores()`
- `contrast(ra, rb, blocks, set_name)`
- `mode_summarize()`
- `observations(summ, rec)`
- `mode_sensitivity()`
- `main()`

### scratch/qwen_layer_restore_propagation.py
Counterfactual perturbation-propagation analysis for the SELECTED PAIR (layers 22 and 23) of VERDICT QWEN-LAYER-RESTORE-0, on the captures that verdict already booked. No vendor bytes are read, no model runs, nothing is fitted or selected on any outcome: every statistic below is a descriptive summary of the booked CONTROL and GROUP arrays.

- `q(x, qs=QS) -> dict`
- `rank(x)`
- `spearman(a, b) -> float`
- `bin_index(x, edges)`
- `main() -> None`

### scratch/qwen_layer_restore_torch.py
QWEN-LAYER-RESTORE-0, the torch half of the one-layer oracle.

- `git_head()`
- `git_dirty()`
- `sha_file(p)`
- `main()`

### scratch/qwen_lband_adjudicate.py
QWEN-LBAND-1 observations builder + registered resolution.

- `_frozen_chain_sha(arm: str)` — Chain identity of a frozen source arm, derived from its
- `compose_admissibility(a, c, rc_a, frozen) -> list` — Fail-closed checks that compose_<a>.json records the exact
- `_m(value, metric, population, aggregation, provenance='')`
- `build_observations(rc: dict, comp: dict) -> dict`
- `resolution(outcomes: dict) -> tuple`
- `main()`

### scratch/qwen_loop_state.py
QWEN-LOOP-STATE-0 driver: observation-only greedy regeneration of the three frozen BLe xhigh loop trajectories with sparse pre-head hidden-state capture (PRE-REG in docs/RESULTS.md; frozen capture sets, anchors, and precondition shas live in docs/preregs/qwen-loop-state-0.json).

- `_load(name, rel)`
- `first_fire(ids)` — First position where the frozen 32-gram detector fires on the
- `capture_positions(pj, frozen_ids)` — Frozen capture set per item id -> sorted position list, plus
- `run_item(model, tok, it, cap_pos, full_pos, eos)`
- `main()`

### scratch/qwen_loop_state_adjudicate.py
QWEN-LOOP-STATE-0 adjudicator: preconditions + bars recomputed from the persisted primitives (npz arrays + rows), never from the driver's in-run numbers (PRIMITIVE-EVIDENCE doctrine).

- `load(rid)`
- `cosines(arr, rid)` — Bar-1 primitive: cosine(h_p, h_{p+kL}) for k in {1,2} over the
- `item3_pairs(arr, pj)` — Bar-2 primitives: per successive-anchor pair x offset, top1
- `main()`

### scratch/qwen_loop_state_color2.py
QWEN-LOOP-STATE-0 second descriptive color pass (unregistered, gates nothing; external-review asks, 2026-08-20): recomputed from the SAME sha-pinned npz primitives as the booked verdict, written to a NEW receipt (loopstate_color2.json) — the booked observations file is frozen and is not touched.

- `load(rid)`
- `main()`

### scratch/qwen_loop_state_headswap.py
QWEN-LOOP-STATE-1-HEADSWAP driver: vendor lm_head v BLe s16 lm_head on the IDENTICAL captured loop states of the booked QWEN-LOOP-STATE-0 run (PRE-REG in docs/RESULTS.md; machine projection docs/preregs/qwen-loop-state-1-headswap.json).

- `load_npz(rid, booked_sha)`
- `vendor_head()` — Vendor lm_head.weight, fp32 (the CHEAP-READOUT vendor-control
- `ble_head_rows()` — BLe's s16 lm_head as a lazy row decoder from the artifact
- `vendor_top1(Wv, h)` — argmax over the full vocab, chunked over head rows.
- `main()`

### scratch/qwen_lowchat.py
QWEN-LOW-RELEASE-0, phase 4: the deep-conversation reliability gate. Four eight-turn conversations with fixed user turns, each run under two configurations at identical 768-token budgets: NOTHINK (enable_thinking False) and LOW (enable_thinking True, reasoning_effort low). The conversations: the previously exposed travel transcript (a regression diagnostic, its user turns unchanged from scratch/qwen_incr_perf.py) and three new preregistered ones (planning with revisions, a programming discussion, follow-up factual questions). Every turn carries a mechanical check of whether the reply ADDRESSES the turn (a required word or number, a line or sentence count, a format), so success is never non-empty text alone.

- `addressed(check, final: str) -> tuple`
- `sha(ids)`
- `margin(rec, stop_ids)`
- `run(eng, conv, cfg, mode)`
- `longest_empty_run(rows)`
- `main() -> None`

### scratch/qwen_margin_census.py
Teacher margin-bin census (AMENDMENT QWEN-MODEL1-TREE-PINS item 2) — teacher-only per-bin position counts, booked once with the teacher lock, before any arm scores.

- `margins(a)`
- `bins(m)`
- `main() -> int`

### scratch/qwen_metal_breakdown.py
End-to-end decode breakdown of the arm C Metal tower by ABLATION, not by summing synchronized kernel times. Each configuration replaces one family of modules with a stand-in of negligible cost (a constant output of the right shape, or the identity), then the full teacher-forced decode step is timed end to end under the same pipelined execution the real tower uses. The marginal cost of a family is the end-to-end time of the full tower minus the time with that family removed; because GPU work overlaps and the framework overhead is shared, the marginal costs are not expected to add to the total, and the residual is reported as such. Stand-in outputs make the model's numbers meaningless; nothing here is a correctness claim. Stand-ins keep a cheap data dependence on their input: MLX evaluates lazily and prunes anything the requested logits do not depend on, so a pure constant would silently remove the upstream tower.

- `main() -> None`

### scratch/qwen_metal_chunked.py
Chunked prefill for the arm C Metal tower: the prompt is fed to the qualified model in consecutive chunks through the same cache objects the one-shot path and cached decode use, every chunk's outputs and cache state are evaluated before the next chunk is built, and the one-shot path stays available as the reference.

- `cache_arrays(cache)` — Every array a cache list holds (for mx.eval and for comparison).
- `prefill_oneshot(model, ids, cache)`
- `prefill_chunked(model, ids, cache, chunk, keep_logits=False)` — Feed ids in consecutive chunks; evaluate each chunk's logits and the
- `main() -> None`

### scratch/qwen_metal_prefill_head.py
Final-position vocabulary projection for the chunked prefill of the arm C Metal tower, and the 4,096-token chunk-size comparison.

- `real_tokens(n: int) -> list[int]` — The E0 teacher records (prompt + rollout) concatenated, first n.
- `prefill(model, ids, cache, chunk, head='full', stats=None)` — Chunked prefill with the head applied to every position (full), to the
- `compare_logits(a, b)`
- `compare_caches(c1, c2)`
- `class _Snap`
- `snapshot_cache(cache)`
- `residents_of(model)`
- `decode_after(model, cache, ids_next)`
- `main() -> None`

### scratch/qwen_metal_prefill_serve_ab.py
Final bounded A/B and E0 recount for the hardened prefill entry point (llmopt.lab.qprefill.prefill_chunked with matmul="gemm" against the fused-only control, under the serving memory configuration).

- `sha_file(p)`
- `refuse(path)`
- `git_head()`
- `git_dirty()`
- `provenance(mode, arm=None)`
- `load_model()`
- `apply_cache_limit()`
- `mode_ab()`
- `mode_compare()`
- `mode_census()`
- `main()`

### scratch/qwen_metal_qual.py
Metal-versus-CPU qualification of arm C over the frozen E0 teacher-greedy contexts. Separate from QWEN-METAL-TOWER-0 (one prompt, 78 positions) and from E0 itself, whose receipts under logs/qwen_e0/C are read, never rewritten.

- `fsha(p: str) -> str`
- `git_commit() -> str`
- `margin_bin(m: float) -> int`
- `quantiles(xs) -> dict`
- `build_metal_model(art: str, vdir: str)` — Arm C through the mlx-lm Qwen3.5 architecture with fused linears.
- `main() -> None`

### scratch/qwen_metal_tower.py
Arm C on Metal: the mlx-lm Qwen3.5 architecture with every w4 / s16 matrix served by the fused decode-and-multiply kernels (llmopt.lab.qmetal), raw tensors decoded once, no decoded weight matrix ever materialized.

- `provenance() -> dict` — Code and library identity of the run: short HEAD, whether the tree was
- `main() -> None`

### scratch/qwen_mips_census.py
QWEN-MIPS-CENSUS-0 driver: exact Cauchy-Schwarz branch-and-bound top-256 over k-means-clustered decoded W4 lm_head rows (PRE-REG in docs/RESULTS.md; machine projection docs/preregs/ qwen-mips-census-0.json). Mac, CPU, plain .venv — no model load.

- `string_seed(tag)`
- `load_head()`
- `kmeans(W, K, seed)` — Minibatch k-means, k-means++ init on a sample, fp32 assign /
- `certify_query(zrow, h, C, radii, groups)` — Branch-and-bound for one query (fp32 scores, fp64 bounds).
- `topk_ids_tie(z_row)`
- `main()`

### scratch/qwen_mlp_capture.py
QWEN-MLP-COUPLED-0, stage 1: a NEW, versioned, reproducible evaluation collection and the frozen inputs of layer 22's MLP captured from the unchanged arm C model (generation 5 default) on it.

- `sha_file(p)`
- `arithmetic_prompts(seed: str, n: int) -> list[dict]`
- `assign_splits(prompts: list[dict]) -> None`
- `main() -> None`

### scratch/qwen_mlp_coupled.py
QWEN-MLP-COUPLED-0, stage 2: the complete gated MLP of layer 22 under three weight sets on identical captured inputs, with the vendor's MLP semantics (y = down(silu(gate x) * up x), mlx_lm Qwen3NextMLP; float32 in the tower) verified against PyTorch and MLX evaluations.

- `bf16_to_f32(u16)`
- `silu64(g)`
- `mlp64(Wg, Wu, Wd, X)`
- `main() -> None`

### scratch/qwen_mlp_obs.py
Observations adapter for PRE-REG QWEN-MLP-COUPLED-0: derives the registered measurements from the eval receipt (scratch/qwen_mlp_coupled.py MODE=eval) and the dev receipt (the candidate's identity check) in committed code.

- `main(eval_path, dev_path, prereg_path)`

### scratch/qwen_model1_score.py
QWEN-MODEL1-TREE scorer: X/K for one artifact arm v the locked teacher.

- `log_softmax(logits: np.ndarray) -> np.ndarray` — Row-wise log-softmax in fp64 with max subtraction (-METRIC 7).
- `mean_ce(logits: np.ndarray, ids, v_live: int) -> float` — Mean CE over logits[:-1] v ids[1:], live vocab. NaN/inf REFUSE.
- `mean_forward_kl(t_logits: np.ndarray, a_logits: np.ndarray, v_live: int) -> float` — Mean over positions of KL(teacher || arm), live vocab, on the
- `perturb_ulp(a_fp16: np.ndarray, up: bool) -> np.ndarray` — Move every fp16 value one ulp toward +/- inf (the registered
- `sensitivity_floor(fn, rec_fp16: np.ndarray) -> float` — max |fn(perturbed) - fn(record)| over the +-1ulp perturbations.
- `margin_bin(m: float)`
- `teacher_margins_top1(t_logits_fp16: np.ndarray, v_live: int)` — Teacher top1 ids and (top1-top2) logit margins, fp32 upcast,
- `flip_table(t_top1, margins, a_top1)` — Per-margin-bin flip counts: [n_positions, n_flips] per bin.
- `sha_arr(a: np.ndarray) -> str`
- `fsha(p: str) -> str`
- `refuse_list_checks(man: dict, tok, smoke: bool)` — The -METRIC (8) scorer refuse-list, fail-closed.
- `load_record(name: str, man_rec: dict) -> np.ndarray`
- `main()`

### scratch/qwen_model2_adjudicate.py
QWEN-MODEL2-ALLOC-1 observations builder + adjudication.

- `_m(value, metric, population, aggregation, provenance='')`
- `_frozen_chain_sha(arm)`
- `compose_violations(a, c, rc_a, frozen)`
- `build_observations(rc, comp)`
- `main()`

### scratch/qwen_prefill_obs.py
Observations adapter for PRE-REG QWEN-PREFILL-WALL-0: derives the registered measurements from the held-out receipt of scratch/qwen_prefill_wall.py (STAGE=heldout) in committed code.

- `main(receipt_path, prereg_path)`

### scratch/qwen_prefill_wall.py
QWEN-PREFILL-WALL-0: the user-facing first-token latency of the released arm C serving path (generation 5, chunk-256 GEMM prefill, final-position head, 2 GiB allocator-cache limit, greedy), measured, decomposed and probed on a small registered design space. The qualified kernels and the serving defaults are not changed; every variant here is a diagnostic in this process only.

- `prose(seed: str, n_words: int) -> str`
- `fixed_prompt(eng, seed: str, target: int) -> list` — Chat-rendered ids (thinking off) of a plain-prose request whose length lands within 8 of target.
- `sha(ids)`
- `mem()`
- `prefill_instrumented(model, ids, cache, chunk, matmul='gemm')` — The prefill_chunked loop with per-chunk CPU-issue and GPU-completion times.
- `topk(lg, k=16)`
- `top16_diff(x, ref)` — largest absolute logit difference over the ids shared by the two top-16 lists; 99 if they share none
- `decode_steps(model, cache, first, n)`
- `run_prefill(eng, ids, chunk, matmul='gemm', decode=0, instrument=False, clear_pool=True)` — One measured prefill through the qualified call (and optionally the instrumented replica and a decode).
- `preflight_ok(extra_gb: float) -> dict`
- `stage_baseline(eng, receipt)`
- `stage_decomp(eng, receipt)`
- `stage_design(eng, receipt)`
- `stage_heldout(eng, receipt)`
- `main() -> None`

### scratch/qwen_qualify.py
Thin CLI over llmopt.lab.qartifact — the qualification ladder.

- `main()`

### scratch/qwen_recompose.py
QWEN-ATTN-ATTRIB-1 recomposer: build arm F/L/Q as a KEY-LEVEL byte recomposition of two frozen WHOLE-0T artifacts (PRE-REG QWEN-ATTN-ATTRIB-1; the MODEL1-TREE recomposition rules ride: no Lloyd, no DP retraining, no recompression — every payload byte is copied from an already-frozen artifact).

- `promoted_keys(base_man: dict, donor_man: dict, mark: str, layers=None) -> list` — Keys the donor holds at a different codec than the base AND
- `compose(base_man: dict, donor_man: dict, promote: set, read_base, read_donor, write_shard) -> dict` — Pure core: returns the new manifest. read_*(entry) -> bytes;
- `_sha(p)`
- `main()`

### scratch/qwen_release_obs.py
Observations adapter for PRE-REG QWEN-LOW-RELEASE-0: derives the nine registered measurements from the three v3 battery receipts (arms A, B, C written by scratch/qwen_battery_run.py with COLLECTION=qwen_battery_v3.json) and the conversation receipt (scratch/qwen_lowchat.py), in committed code. Every battery verdict is RECOMPUTED from the stored replies with the committed validators (qbattery.score for A and B; qbattery.score_thinking for C, the final answer after the last </think>), the code tasks re-run in the sandbox; rows whose status differs from the stored verdict are listed. The honest count is pass rows over all 60 tasks (error and hold rows are non-passes; a hold invalidates the measurement). Evaluator errors are listed apart from model failures.

- `rescore(r, tasks_by_id, thinking)`
- `battery_summary(r, tasks_by_id, status, thinking)`
- `main(a_path, b_path, c_path, chat_path, prereg_path)`

### scratch/qwen_residual_census.py
QWEN-RESIDUAL-STRUCTURE-0: weight-space census of R = W_vendor - decode(A).

- `fsha(p)`
- `w4_parts(buf: bytes, shape)` — Scales, codebook, and group indices of a w4 payload (layout
- `cond_mean_stats(Wv: np.ndarray, buf: bytes, shape)` — Level-1 ceiling: variance reduction from the exact per-code
- `tail_energy(R: np.ndarray, frac=0.01)`
- `svd_fracs(R: np.ndarray)`
- `main()`

### scratch/qwen_residual_loo.py
Leave-one-out family-pool cosine for RESIDUAL-STRUCTURE-0 (post-hoc color registered in AMENDMENT -EXECUTION item 3; never feeds bar 5).

- `main()`

### scratch/qwen_rk_adjudicate.py
QWEN-RK-CENSUS-0 observations builder + adjudication.

- `main()`

### scratch/qwen_rk_census.py
QWEN-RK-CENSUS-0: is the 2-bit artifact a faithful ROUTER?

- `frozen_token_lists()`
- `capture(build_model, tag)` — Run the frozen sequences through a model, capturing down_proj
- `build_vendor()`
- `build_arm()`
- `analyze()`
- `main()`

### scratch/qwen_rk_rider.py
QWEN-RK-CENSUS-0 descriptive rider (post-verdict, never a gate).

- `main()`

### scratch/qwen_runtime0r.py
QWEN-RUNTIME-0R minimal CPU reference: decode a WHOLE-0T artifact per layer and generate.

- `_payload(e)`
- `decode(name)` — SINGLE decode path: llmopt.lab.qcodec (the canonical module
- `build()`
- `main()`

### scratch/qwen_serve_perf.py
QWEN-INFERENCE-BASELINE-0, phase D: the user-facing performance and reliability of the local arm C engine (llmopt.lab.qserve), measured as a user sees it, not as isolated kernel time.

- `main() -> None`

### scratch/qwen_stream_probe.py
QWEN-STREAM-PROBE-0: does the 0S codec ranking transport to a DENSE model's FFN? Descriptive, single layer, 3080.

- `_tok()`
- `_get(url, out=None)`
- `ensure(fname)`
- `load_tensor(name)`
- `T(x)`
- `e8m0(Wb)`
- `nearest(Wn, lv)`
- `assign(V, C, chunk=1 << 18)`
- `kmeans(Vn, seed)`
- `stack_train(Vn, stages, tag)`
- `vq(Vv, st)`
- `perms(seed, pi, nb, inverse=False)`
- `op_parts(D, W, seed)`
- `main()`

### scratch/qwen_teacher_pass.py
QWEN-MODEL-1 teacher-baseline pass (frozen procedure, SPEC.md).

- `build_streamed_model()`
- `sha(a: np.ndarray) -> str`
- `main()`

### scratch/qwen_teacher_sidecar.py
Teacher v2d SIDECAR: cached-v-uncached gate on the locked rollout record (AMENDMENT QWEN-MODEL1-TREE-PINS item 3).

- `main() -> int`

### scratch/qwen_think_obs.py
Observations adapter for PRE-REG QWEN-THINKING-BATTERY-0 as amended by AMENDMENT QWEN-THINKING-BATTERY-0-RULES: derives the registered measurements from the three battery receipts (the frozen no-thinking baseline logs/qwen_battery/results_v2.json and the two thinking configurations written by scratch/qwen_battery_run.py under THINK=1 with BUDGET 384 and 768) in committed code. The baseline's stored verdicts are the booked ones and are read as stored; each thinking receipt's verdicts are RECOMPUTED from its stored replies and token ids with the committed amended scorer (qbattery.score_thinking: the final answer after the last </think>, a reopened block no final answer, the two-turn kind scored on its second turn), the code tasks re-run in the sandbox, and every row whose status differs from the stored one is listed. The honest count is pass rows over all 46 tasks (error and hold rows are non-passes).

- `rescored(r, tasks_by_id, thinking)` — (status by task id, changed rows) with the thinking receipts recomputed under the amended scorer.
- `diagnostics(r, tasks_by_id, status, thinking)`
- `main(base_path, t384_path, t768_path, prereg_path)`

### scratch/qwen_topset_census.py
TOPSET-OVERLAP census (observation-only, gates nothing; the banked spec of 2026-08-20, run per its own text): BLe v vendor top-set geometry at the five frozen loop-state h, BEFORE any alternate-token redesign is chosen. Reuses the frozen qwen_alttok_derive machinery by import (never edited); logits recomputed the identical chunked way.

- `_load(name, rel)`
- `spearman(ra, rb)`
- `main()`

### scratch/qwen_tower_ladder.py
qcuda-tower qualification ladder, steps d-g (3080; spec 2026-08-19-qcuda-tower-runtime; GO 2026-08-19).

- `_fsha(rel)`
- `rcpt_path(name)`
- `write_rcpt(p, obj)`
- `load_r4()`
- `man_and_payload()`
- `prompt_ids()`
- `step_d()` — 2-layer hidden-state stub: the SAME two early layers built
- `step_e_old()`
- `build_tower()` — Full BLe build through the qcuda_tower dispatcher.
- `mem_obs()`
- `step_e_new()`
- `greedy2(model, ids)` — Two greedy tokens WITH cache; returns (tok1, tok2, logits2).
- `step_f_old()`
- `step_f_new()`
- `step_g()`
- `step_mem()` — Memory-growth qualification (spec: M(N) = weights + KV/state(N)

### scratch/qwen_tree_adjudicate.py
QWEN-MODEL1-TREE observations builder + mechanical tree walker.

- `_m(value, metric, population, aggregation, provenance='')`
- `build_observations(rc: dict) -> dict` — rc = {"A": receipt, "B": receipt, "C": receipt} -> observations.
- `step_state(outcomes: dict, ids) -> str` — 'Y' all fire / 'N' any no-fire / 'U' otherwise-unresolved.
- `walk(outcomes: dict) -> tuple` — outcomes: {bar_id: 'FIRE'|'NO-FIRE'|'UNRESOLVED'} -> (branch,
- `main()`

### scratch/qwen_w4_roofline.py
QWEN-W4-PREFILL-ROOFLINE-0: where the first-token wall of the PROMOTED arm C serving path (generation 5, chunk-256 decode-once GEMM prefill, the Metal GatedDeltaNet recurrence kernel as the default since VERDICT QWEN-GDN-PROMOTE-0, final-position head, 2 GiB allocator-cache limit) goes now that the recurrence is gone, and what any W4 matrix design could still remove. Assessment and bounded measurement only: the qualified kernels, the codec, the serving defaults and every frozen receipt are untouched; every stand-in here computes wrong values by construction and is a timing instrument in this process only.

- `tm_(fn, n=5, pipelined=1)` — Median wall of fn over n repeats after one warm call; pipelined > 1
- `provenance(eng)`
- `shape_census(model, tokens_per_chunk: int) -> dict` — Every fused resident of the tower by codec and shape: count, payload
- `stage_decomp(eng, receipt)`
- `stage_micro(eng, receipt)`
- `main() -> None`

### scratch/qwen_w4_roofline_obs.py
Observations adapter for PRE-REG QWEN-W4-PREFILL-ROOFLINE-0: derives every registered measurement from the two receipts of scratch/qwen_w4_roofline.py (logs/qwen_w4_roofline/decomp.json and micro.json) in committed code and writes the observations document scripts/adjudicate.py reads. Validity floors: no smoke receipt, no dirty tree, one commit, the promoted default (DEFAULT_RECURRENCE "kernel" in code, the engine on the kernel on every DeltaNet layer, the kernel the only recurrence executed in every counted block), the pinned model (revision from the teacher manifest, the chain sha of the artifact on disk), every W4 matrix on the GEMM path, the development prompt at 1,024 tokens, T = 256 present in the microbenchmark. A smoke receipt still yields measurements (for pipeline inspection) but measurement_valid is False, so every bar books UNRESOLVED.

- `fsha(p)`
- `main(rdir, prereg_path)`

### scratch/qwen_whole0t.py
QWEN-WHOLE-0T compiler (PRE-REG RESULTS L32776 + -0T-ARMS).

- `classify(name, shape)` — -> (family, {arm: codec}) per the frozen role/rate tables.
- `enc_w4(W, name)` — Per-tensor W4: returns (payload bytes, recon fn parts, meta).
- `enc_s16(W, name)`
- `main()`

### scratch/random_direction_control.py
RANDOM-DIRECTION-CONTROL-1 instrument (PRE-REG RESULTS L76553, AMENDMENT -PRE-INSTRUMENT L76847): the family's direction control on writer A at the validated A@7200 arena. FOUR fresh continuous CPU-deterministic legs 7201..15420: the native control C (asserted bit-exact against the locked FMEL2 C at all 12 grid horizons) and three seeded random exp_avg perturbations R1 / R2 / R3, compared against the booked FMEL2 eps = 1e-1 moment-axis arm M, whose 12 snapshots are LOCKED COMPARISON VECTORS (file sha and state digest asserted against logs/fmel2/ladder.json before use; never resumed as state). Writer A only; no writer-B code path.

- `draw(seed, d)` — q ~ N(0, I) in float64 exp_avg coordinates, flat order, from a CPU torch.Generator seeded with the frozen seed.
- `flat_digest(x)`
- `k_map(opt, model, c, segs, d, step_next, grp, eps=ADAM_EPS)` — K = -lr beta1 / (bc1 D) elementwise (float64 flat), D = sqrt((beta2 v + (1 - beta2) c^2) / bc2) + eps, from the bound
- `k_stats(K, zero_v, segs)` — Descriptive: per-group write-metric effective dimension n_eff = (sum K^2)^2 / sum K^4, zero-variance coordinate count, |K| range.
- `construct(q, K, m, segs, m_eps=M_EPS)` — AMENDMENT L76847 per group: dm_M = -m_eps m, v_M = K dm_M; q_perp = q - (<K q, v_M> / ||v_M||^2) dm_M;
- `dm_quantiles(dm)`
- `untouched_digest(opt, model, segs)` — sha256 over exp_avg_sq bytes and the Adam step counters in flatten order plus the group record: the state the intervention
- `apply_dm(opt, model, dm, segs, d)` — exp_avg <- float32(float64(exp_avg) + dm) on every tensor (dm None = control, nothing touched). Returns (tensors touched,
- `preflight_law(dev, devM, shares, sharesM)` — BAR 1 on the realized one-step deviations: dev = {arm: flat}, devM the moment-axis flat, shares / sharesM the group shares.
- `horizon_metrics(W0, WC, W, WM)` — Per-horizon readouts from flats: W0 anchor, WC fresh control, W = {R arm: flat}, WM the locked moment-axis snapshot.
- `growth(metrics_by_h)` — Fill G_r(h) = ||dW_r(h)|| / ||dW_r(1)||, G_M(h) and A_r(h) = G_r / G_M in place; UNDEFINED when a h = 1 norm is zero / missing.
- `regime(A_H, preflight_ok)` — BAR 2 at H, first match wins: REGIME-UNRESOLVED / DIRECTION-GENERIC / MOMENT-SPECIFIC / RANDOM-DOMINANT / MIXED.
- `direction(cosM_H)` — BAR 3 (reported, descriptive only): DIRECTION-SHARED-LATE / DIRECTION-INDEPENDENT-LATE / MIXED-DIRECTION; a terminal UNDEFINED
- `h_amp(G_by_h)` — First grid h with G >= H_AMP_G over {h: G} (UNDEFINED horizons skipped); None = not reached.
- `label(reg, dirlab, func)`
- `preflight_disposition(pf_ok, bypass, c_digest_match)` — Early returns after the one-step preflight: a fresh C h = 1 digest differing from the locked FMEL2 C digest is a substrate
- `reference_digests(fmel2, horizons=None)` — BAR 0 references from the LOCKED FMEL2 receipt only: {"C": {h: state digest}} at every grid horizon, and the M snapshot
- `verify_m_files(mrefs)` — File sha of every comparison-vector snapshot against the locked receipt (a pure read; digests are asserted when loaded).
- `load_m(mrefs, h)`
- `assert_fmel2_provenance(fmel2, lock, stage0, fme1, fmel1, horizons=None)` — The FMEL2 receipt this rung pins: sha equal to the source literal and the lock; bound to the same Stage-0 / FME1 / FMEL1
- `class WallLimit`
- `install_wall_limit(limit_s=None, receipt=None, rec=None)` — Arm the registered wall cap: SIGALRM at `limit_s` raises WallLimit (caught by main, which books NOT-RUN and exits 3); a
- `set_phase(name)`
- `wall_label()`
- `wall_record(hard_exit=False)`
- `desk_bind(tok, enc, slices, segs, d)` — One bind that is never stepped: the clipped first-batch gradient c, the K map, m, the untouched-state digest and the group
- `one_step_r(dm, tok, enc, slices, segs, d, untouched_ref)` — Preflight: fresh bind, intervention, exactly one step on the first future slice. Returns (flat, digest, binfo, touched, group,
- `long_leg_r(arm, dm, tok, enc, slices, segs, d, held, refs, preflight_digest, stream, cell, mid)` — L1.long_leg with apply_eps(opt, eps) replaced by apply_dm(opt, model, dm, segs, d) and the C qualification at every grid
- `mode_control(tok, enc, starts, info, segs, d, held, rec, stream)`
- `main()`
- `_write_receipt(rec, t0)`
- `_setup_and_run(rec, armed_s)`

### scratch/rank_read.py
Rank read (pre-reg 2026-07-29: attention anatomy 1b). SVD of all qkv/o weights of the d56 EMA crystal: singular-value decay, then truncation gates at rank r in {48,32,24,16}. Desk only, MPS.

- `truncate(W, r)`

### scratch/rat_deploy.py
Deploy a born-rational (RAT_Q) crystal: apply the SAME snap the STE trained through (s * best p/q, q <= Q, s = per-tensor absmean) to every 2-D weight — the output IS the trained function, exactly on-lattice. Usage: rat_deploy.py <ckpt_in> <Q> <ckpt_out>


### scratch/rat_repair.py
Snap+repair (RIFF 2026-07-27, precision-as-thin-film): take a snapped crystal, FREEZE every 2-D tensor (the exact lattice stays exact), train only the 1-D parameters (norms/biases — the 'thin precise film') briefly on the birth diet, save. If a few thousand precise params recover the snap deficit, precision is a small additive budget, not a per-weight property. Usage: rat_repair.py <ckpt_in> <diet_jsonl> <steps> <ckpt_out> Env: VOCAB_EXTRA (must match birth), shape via D/LAYERS/FFN/HEADS.


### scratch/rational_snap.py
Rational-snap distillation (RIFF 2026-07-27, Artin's infinite-precision push, rung a): snap every 2-D weight of a gated crystal to the nearest fraction p/q with denominator q <= Q, then gate the snap. Asks "do trained weights want simple exact numbers?" as a COMPRESSION question (precision doctrine stays closed; E3 is its sole reopening).


### scratch/rev2_d768.py
REVIVE track item 3 wrapper: the d768 ternary-v-fp32 crossover gets n=3 SAME-DEVICE paired seeds (the p3_bits pattern at d768; p3_bits itself is R9-cited and stays frozen).

- `excised_load_rows(*a, **kw)`

### scratch/rev3_crown.py
REVIVE track item 2 wrapper: CROWN-TIE BIRTHS — the production crown tie (gen6_grown fp32 76 v merged_grown ternary 75, booked 2026-07-23; draw-noise leg closed by HARDENING-P2 R8 "tiebreak still needs births") gets n=3 SAME-DEVICE fresh birth pairs.

- `excised_load_rows(*a, **kw)`
- `_gate(ckpt, d, layers, heads, ffn)`

### scratch/rev4_zx45.py
HARDENING-P4 row 2 wrapper: the 45M ZX scale-lever null gets its seed ladder. The 45M union verdict (2026-07-27: ZX 36 = +0.8 sigma inside the 19M seed fence mean 32.7 sd ~4.2) was n=1 on a gate class with a measured 8-point seed swing — the highest-value seed-starved null in the file after pincer. This wrapper reruns the FROZEN recipe (night_45m_union.sh: union diet math gen-4 + zx_farm1, vocab-47, fp32, d512/L12/ffn2048/h8, 3ep) at fresh seeds; the pooled 3-seed read (booked s1=36 + fresh) goes against the 19M fence per the original pre-reg's own framing.

- `excised_load_rows(*a, **kw)`

### scratch/rot_commutant.py
Rotational snap R1 (pre-reg 2026-07-28): anti-commutant mass of FFN gate matrices under channel-pairing complex structures. W_a = (W + J_out W J_in)/2; mass = ||W_a||^2/||W||^2 (0.5 = no rotational structure; 0 = fully complex-linear). Real crystals: adjacent pairing + 20 random-pairing nulls. Complex-FFN arms: native half-split pairing (positive control, expect ~0).

- `J_perm(n, perm)` — Block rotation: pairs (perm[2k], perm[2k+1]); J e_a = e_b,
- `J_half(n)`
- `anti_mass(W, Jo, Ji)`
- `gates(sd, layers)`

### scratch/rot_convert.py
Rotational snap R3 (pre-reg 2026-07-28): warm-train the t=1.0 projected wfloor for 1 epoch; arm a: lambda=0 (does SGD restore the anti-commutant?); arm b: commutation penalty ramped 0.1->1.0. Reports gate + final anti-mass. Usage: ARM=a|b rot_convert.py


### scratch/rot_snap_anatomy.py
Rotational snap R2 (pre-reg 2026-07-28): gate wfloor_d256 with gate matrices projected toward the commutant — W - t*W_a under adjacent pairing, t in {0.25, 0.5, 1.0}. Fence: gate matrices only (attention/up/down untouched). Flips-probe fingerprint per t rides (vs the unmodified model, teacher-forced argmax diff).

- `project(sd, t)`
- `gate(sd, tag)`

### scratch/rotinstr_control.py
A3 (revival-sweep Tier A, 2026-07-31): rotation-instrument POSITIVE CONTROL. Run the weight-side rotation instruments (weight-FFT euler lenses + anti-commutant mass) on the FOURIER-2b crystal, the one substrate with a CONFIRMED activation clock (276/512 periodic neurons at k=5). Two informative outcomes:   - instruments read NULL here too -> weight-side lenses are blind     to activation clocks (the old spontaneous-rotation nulls said     nothing about representations);   - instruments FIRE -> the old nulls were DIET statements (no     forced periodic computation), per the clock-placement law. CPU, minutes. Usage: python scratch/rotinstr_control.py

- `ks_uniform(theta)`
- `phase_stat(W)`
- `fft_stat(W)`
- `J_perm(n, perm)`
- `anti_mass(W, Jo, Ji)`
- `main()`

### scratch/routedb_basis.py
ROUTE-BASIS census (EXPERTDB rung 3, desk, observation-only; representation, information boundary, priors, and metrics FROZEN here before any value is read). Frozen rung-1 module imported for traces/expert bytes, never edited.

- `phase2(ph)`
- `signatures()` — per (domain, prompt): prefill vec, decode vec (counts).
- `nmf(X, r, iters=200, seed='route-basis-0')`
- `project(x, Hm, iters=200)`
- `topk_table(vec, k)`
- `coverage(table, dec_vec)`
- `main()`

### scratch/routedb_replay.py
ROUTE-DB rung 1: frozen-trace expert-cache replay (desk, observation-only, zero model cost — the EXPERTDB bank's pricing rung). POLICIES AND PRICING CONSTANTS ARE FROZEN HERE, before any replay value is read (the commit carrying this file predates the receipt).

- `expert_bytes()` — Per-expert bytes from safetensors headers (fused switch_mlp
- `load_events(path)` — [(prompt, pos, phase, [per-layer topk])] token events.
- `replay(events, policy, k)`
- `prefetch_census(events)` — Previous-token same-layer predictor at lookahead d (the
- `main()`

### scratch/routedb_replay2.py
ROUTE-DB rung 2: within-domain prompt-holdout replay with the three -SIM corrections (desk, observation-only; design frozen by this commit before any value is read). routedb_replay.py is results-cited/frozen — imported for load_events/expert_bytes, never edited.

- `phase2(ph)`
- `fit_tables(events, k)` — Train-prompt top-K tables: plain and per-phase.
- `replay(events, policy, k, t_plain, t_phase, eb)`
- `main()`

### scratch/routedb_time.py
ROUTE-TIME-0 driver (desk, frozen pre-run): finite-horizon next-use prediction over the six frozen route traces, per PRE-REG ROUTE-TIME-0 (docs/RESULTS.md).

- `dec(ph)`
- `build_rows(events)` — Single causal pass. Returns feature matrix X, next-use gap T,
- `fit_logistic(X, y, iters=150, lr=0.1)`
- `predict(w, mu, sd, X)`
- `auc(score, y)`
- `qualify(events, X, T, EI, LE, rng)`
- `closed_loop(events, w, mu, sd, k, eb)` — K=32 replay, learned eviction: evict cached expert with
- `main()`

### scratch/routedb_time0r.py
ROUTE-TIME-0R (desk, frozen pre-run): isolated-stream rerun closing the three seams the outside audit found in the frozen scratch/routedb_time.py (results-cited, imported never edited):

- `closed_loop_protected(train_events, test_events, policy, w, mu, sd, k, eb)` — Replay test_events with warm start fit on train_events.
- `main()`

### scratch/rulepolicy0_census.py
RULE-POLICY-0 rung 0 — label-coverage census (/desk shape).

- `enumerate_moves(cur, expr)` — -> [(rule_name, child_sstr)]; axiom bridge (deadline-walled,
- `canon(s)`
- `main()`

### scratch/saturation_s2.py
SATURATION-1 cell (a): +1 warm epoch at fixed food on a COPY of the grown-s2 champion (PRE-REG SATURATION-1). Crown artifact frozen; this trains checkpoints/sat_s2.pt (epochs=4 resumes the 3-ep state one epoch). Then the standard gate, dict printed. Usage: .venv/bin/python scratch/saturation_s2.py

- `_load_rows(*a, **k)`

### scratch/saturation_s2b.py
SATURATION-1 cell (b): +1 epoch on WIDENED rations (AMENDMENT SATURATION-1-CELL-B). Warm corpus + 20% gen-8 slice, string-seeded. Usage: .venv/bin/python scratch/saturation_s2b.py

- `_load_rows(*a, **kw)`

### scratch/scaffold_review.py
Overnight scaffold review: MERGE-1 on gravmoe_s{S}, channel ablation on channel_s{S} (S env, default 2; missing files skip). CPU. Runs as part of overnight chains.

- `gate(m, tok)`
- `main()`

### scratch/scorer_s1_battery.py
S1: the frontier battery + persistent value cache (spec 2026-07-27-calibrated-scorer; pre-reg in RESULTS).

- `add(lv, s)`
- `_worker(idx, exprs)`

### scratch/scorer_s2_data.py
S2 data farm (calibrated-scorer spec): training rows for the listwise scorer. Stratified sample of unique corpus states -> full legal enumeration -> per-child value labels (cache-aware fork solves, budget 150, 8s walls, 6 workers, streamed shards) + the replayed true-move label where the corpus row matches a legal child (the R1b 68%). Every solve extends the permanent value cache.

- `_enum_worker(idx, items)`
- `_worker(idx, exprs)`

### scratch/scorer_s2_train.py
S2 trainer (calibrated-scorer spec): the listwise objective race. State + enumerated legal set -> distribution in ONE forward pass (teacher-forced seq log-probs, softmax over the set, zero generation). Two arms, one variable (the target distribution):

- `targets(ch, true_idx, arm)`
- `batch_logps(model, state, ch, grad=False)` — Summed seq logp of each child continuation (padded batch).
- `run_arm(arm)`
- `spearman(xs, ys)`
- `eval_battery(name, score_fn)`

### scratch/seed_audit.py
RNG seed audit (spec 2026-08-12 Phase 6.4). Report-only.

- `classify(line: str) -> str`
- `main() -> None`

### scratch/series_probe.py
Series rung 1 probe: greedy next-partial-sum emission on the 142 held-out steps (seeds 17-19), scored by sympy polynomial equivalence in fork-isolated workers (the solve_isolated doctrine). Also runs the standard 120 gate for the paired regression read vs seedvar-1 (65). Usage: series_probe.py <ckpt>

- `_equiv(q, pred, gold)`
- `equiv(pred, gold, deadline=10)`

### scratch/sg7_credit.py
SG-BOUNDARY-BLOCK7-1 credit law (PRE-REG SG-BOUNDARY-BLOCK7-1): a LOCAL boundary writer for block 7 only, over the frozen-random-backbone arena.

- `alibi_slopes(n_heads)`
- `allowed_mask(arm, key_real)` — [B, T, T] bool: query i may read key j.
- `class Attn` (forward)
- `class SeqSG` (forward)
- `class LocalSG` (forward)
- `build_local_predictor(mu, sd, seed)`
- `n_params(m)`
- `input_stats(model, ids_list, mask_list, labels_list)` — (mu, sd) per feature of [x_8, e] over the eligible tokens of the given
- `sg7_forward(model, ids, attn_mask)` — Returns (outs, x7, x8_T, x8_L, logits). outs[l] = x_{l+1} for l < 7
- `sg7_step_terms(model, pred, ids, attn_mask, labels, const7)` — Steps 1 to 3 at the pre-update pair (W_t, phi_t). Returns the dict
- `forced_total(model, ids, attn_mask, labels)` — The forced-delta^BP endpoint objective: total with hat_delta_7 :=

### scratch/sg7_integrity_smoke.py
SG-BOUNDARY-BLOCK7-1 integrity smoke: mechanical checks of the SG7 credit law (scratch/sg7_credit.py) on three arena states, one 32-row probe chunk, fp32 CPU; the only optimizer steps are on in-memory copies. States: a fresh seed-11 W_0 (no checkpoint) and the retained seed-27 frozen-BP control at steps 463 and 15,420 (checkpoints/sgwriter1, digests asserted against logs/sgwriter1/qual.jsonl; read-only).

- `grads(params)`
- `same(a, b)`
- `fresh(sd, tok, seed, perturb=0.0, mu=None, sdv=None)`
- `control_grads(model, ids, mask, labels)`
- `run_state(sd, tok, rows, const7, label)`
- `main()`

### scratch/sg7_qualgate.py
SG-BOUNDARY-BLOCK7-1 qualification gate and law (PRE-REG SG-BOUNDARY-BLOCK7-1). Reads logs/sgbb7/qual.jsonl, gates every finished ungated birth with llmopt.lab.gate.gate_eval on mps (the standard 120), appends kind=gate rows, and applies the pure law adjudicate():

- `adjudicate(control, cell)` — control / cell: None (not run) or {'finite': bool, 'gate': int|None}.
- `main()`

### scratch/sg7_scale_census.py
SG-BOUNDARY-BLOCK7-1 desk census (zero training): the per-feature scale of the LOCAL predictor's inputs x_8 and e = dL/dlogits across the retained seed-27 frozen-BP control snapshots (digests asserted against logs/sgwriter1/qual.jsonl), over the eligible tokens of the frozen probe's FIT chunks 0, 2, 4, 6 (the same tokens the birth's W_0 input statistics use). Receipts the drift that justifies dropping the desk's +-5 input clip for the online predictor. Writes logs/sgbb7/x8_scale_census.json (refuses to overwrite). Usage: .venv/bin/python scratch/sg7_scale_census.py

- `main()`

### scratch/sg_credit.py
SYNTHETIC-GRADIENT-WRITER-1 credit law (PRE-REG SYNTHETIC-GRADIENT- WRITER-1 L69765, AMENDMENT -ARENA L70126, OBSERVATION SG-PREDICTOR-AUDIT-0 constants, AMENDMENT -SEAL folds A and B). The per-block synthetic hidden error

- `class LinearSG` (forward)
- `class MLPSG` (forward)
- `build_predictors(family, sg_blocks, seed, d=D_MODEL, n_out=N_OUT)` — One predictor per SG block, deterministic init from `seed` (the
- `writer_forward(model, ids, attn_mask, sg_blocks)` — The writer-state forward. Every SG block sees a DETACHED input (block
- `teacher_targets(model, ids, attn_mask)` — Forward over DETACHED PARAMETER CONSTANTS (functional_call); the
- `true_hidden_errors(model, ids, attn_mask, labels, sg_blocks)` — delta^BP_l = dL/dx_{l+1} for l in sg_blocks at the CURRENT W via the
- `normalized_mse(g_out, targets, consts, elig, sg_blocks)` — FOLD B: per block the mean over eligible positions and hidden
- `alignment(hat_delta, targets, elig, sg_blocks)` — Descriptive: cosine between the applied credit and delta^BP over the
- `sg_step_terms(model, preds, ids, attn_mask, labels, sg_blocks, consts)` — Steps 1 to 3 of the frozen order at the pre-update pair (W_t, phi_t):
- `run_sg_step(T, model_params, phi, model_opt, pred_opt, model_sched=None, pred_sched=None, steps_total=None, skip_pred_update=False)` — Steps 4 to 9 of the frozen order on the terms T of sg_step_terms.

### scratch/sg_crosspos_desk.py
SG-CROSSPOS-REPRESENTABILITY-0: zero-main-model-training desk on the retained seed-27 frozen-BP control of SYNTHETIC-GRADIENT-WRITER-1 (PRE-REG SG-CROSSPOS-REPRESENTABILITY-0). Nothing in the main model trains; no gate is read; no birth.

- `alibi_slopes(n_heads)`
- `allowed_mask(arm, key_real)` — [B, T, T] bool: query i may read key j.
- `class Attn` (forward)
- `class SeqSG` (forward)
- `n_params(m)`
- `seq_arrays(model, tok, rows, chunk_ids, consts)` — Per chunk: full padded sequences H[l] [B, T, 384] (x_{l+1}), E [B, T, 40]
- `fit_stats(fit, l)`
- `inputs(c, l, mu, sd)`
- `sse_ssy(pred, c, l)`
- `evaluate(pred_model, chunks, l, mu, sd, arm)`
- `fit_arm(fit, held, l, arm, seed)` — One offline fit. Returns the receipt dict for (block, arm).
- `adjudicate(rec)` — BAR-1 over LATE_STEPS x SG_BLOCKS of the control's reverse_causal
- `main()`

### scratch/sg_failure_desk.py
SG-FAILURE-DESK-0: zero-main-model-training desk on the retained SYNTHETIC-GRADIENT-WRITER-1 qualification snapshots (PRE-REG SG-FAILURE-DESK-0). Nothing trains; no gate is read; no birth.

- `rms(v)`
- `cos_pooled(a, b)`
- `ratio(y, yhat)`
- `ridge_fit(X, Y, lam)` — W = (X^T X + lam I)^-1 X^T Y in float64; lam 0 -> least squares by
- `gcv_ridge(X, Y)` — Ridge with lambda chosen by generalized cross-validation on the FIT
- `rf_features(HE, gen_seed=RF_SEED, width=RF_WIDTH)`
- `rf_design(X_lin, mu, sd)` — The richer oracle's design: [X_lin (incl. bias), relu(Z Omega + b)] with
- `state_arrays(model, tok, rows, chunk_ids, consts)` — Per state: for the chunks given, the eligible-position arrays
- `param_grad_cosines(model, tok, rows, chunk_ids, preds, consts)` — cos(J^T hat_delta, true frozen-top BP gradient) per SG block, gradients
- `load_state(b, step, tok)`
- `load_preds(b, step)`
- `predictor_eval(preds, arrays, consts)` — phi on [h, e] of `arrays` v the targets of `arrays`, per block.
- `oracle_fits(fit, held)`
- `main()`

### scratch/sg_failure_labels.py
SG-FAILURE-DESK-0 descriptive labels, computed from the desk receipt (logs/sgfail0/desk.json) by the sealed thresholds (PRE-REG L70972, AMENDMENT -AUDIT L71096); pure functions over the receipt, no checkpoint is read. Per cell, medians over desk steps >= 463 and blocks 4..7:   linear   = median HELDOUT linear_lstsq held_ratio      GOOD <= 0.5, POOR >= 0.9   richer   = median min(linear_lstsq, rf_ridge_gcv)     GOOD <= 0.5 (while linear > 0.5)   online   = median online_match ratio                   BAD >= 0.9   collapse TARGET: baseline_mse_held < 1e-4 on some block, some step >= 463            RANK:   rank_held[4..7] < 3 on some block, some step >= 463            READOUT: head.weight Frobenius or norm.g L2 outside [0.5x, 2x] of                     the control's at the same step            SG-ONLY: a collapse readout on an SG cell not on the control at that step   branches A: linear GOOD and online BAD;  B: linear not GOOD and richer GOOD;            C: linear POOR and richer POOR;  D: any SG-only collapse. Also the per-lag online prev / next medians, the nonstationarity medians, the block-parameter-gradient cosine range, the MLP coincidence readout (at the first step with baseline_mse_held < 1e-4: rank keys 4..7 and head / norm norms v the control), and the registered-prior inputs. Writes logs/sgfail0/labels.json (refuses to overwrite). Usage: .venv/bin/python scratch/sg_failure_labels.py [desk.json] [labels.json]

- `med(xs)`
- `steps_ge(states, lo=463)`
- `labels(rec)`
- `main()`

### scratch/sg_integrity_smoke.py
SYNTHETIC-GRADIENT-WRITER-1 integrity smoke (AMENDMENT -ARENA fold 5 checks (a) to (g), AMENDMENT -SEAL fold A check (h) and the two endpoint checks (i), (j)); mechanical; the only optimizer steps it takes are on a COPY of a smoke checkpoint. Cases: the frozenbb1_smoke FROZEN final (seed 11; arena shape: emb + blocks 0..3 frozen, SG blocks 4..7, arena constants) and the FULL final in full-stack mode (SG blocks 0..7, full-stack constants), each with LINEAR and MLP-256, one 32-row probe chunk.

- `load_model(sd, tok)`
- `grads_of(params)`
- `same(a, b)`
- `fresh(sd, tok, arena, family, sg_blocks)`
- `run_case(sd, tok, ids, mask, labels, sg_blocks, consts, family, arena)`
- `main()`

### scratch/sg_qualgate.py
SYNTHETIC-GRADIENT-WRITER-1 qualification gates and the sealed ladder law (AMENDMENT -SEAL). Reads logs/sgwriter1/qual.jsonl, gates every finished ungated birth with llmopt.lab.gate.gate_eval on mps (the standard 120), appends kind=gate rows, and applies the pure law adjudicate():

- `adjudicate(control, cells)` — control: None (not run) or {'finite': bool, 'gate': int|None}.
- `main()`

### scratch/sg_target_audit.py
SG-PREDICTOR-AUDIT-0: zero-main-model-training audit of the true backprop hidden-error targets delta^BP_l = dL/dx_{l+1} on the retained FROZEN-BACKBONE-1 states (PRE-REG SG-PREDICTOR-AUDIT-0). Nothing trains; no gate is read; predictor capacity is not chosen here.

- `arena_blocks(arm)`
- `forward_with_hidden(model, ids, mask)` — Attached forward returning (outs, logits): outs[l] = x_{l+1}.
- `reduce_vectors(v)` — v: (N, D) float64, one row per eligible token. Returns the registered
- `audit_state(sd, tok, rows, blocks, n_chunks=None)`
- `geo_mean(xs)`
- `constants(states)` — Registered rule: s_l = geometric mean of RMS_l(delta) over the FROZEN
- `main()`

### scratch/sgbb7_keepset_prune.py
Housekeeping prune of checkpoints/sgbb7/ (Artin GO 2026-09-11 22:34 EDT, after VERDICT SG-BOUNDARY-BLOCK7-1): KEEP for BOTH cells step_00000 (W_0), step_00463, step_03084, step_05140, step_15420 and final.pt, plus the SG7 cell's matching pred_step_ files and pred_final.pt; REMOVE the other 12 model snapshots per cell and the other predictor snapshots. Every file is sha256- and state-digest-matched against logs/sgbb7/qual.jsonl before anything is removed; any mismatch or unreceipted file ABORTS. Inventory to logs/housekeeping/sgbb7_keepset_prune_<date>.json (refuses to overwrite). Usage: .venv/bin/python scratch/sgbb7_keepset_prune.py

- `expected(b, name)`
- `keep(p)`
- `main()`

### scratch/sgbb7_smoke_prune.py
Housekeeping prune of the three SMOKE checkpoint trees (Artin GO 2026-09-11, after SG-FAILURE-DESK-0): checkpoints/frozenbb1_smoke/, checkpoints/sgwriter1_smoke/, checkpoints/sgwriter1_smoke_seal2/. For every file under each tree the sha256 (and, for step_/final/pred_ files, the canonical state digest) is re-read and matched against the smoke receipt that booked it (logs/frozenbb1/smoke.jsonl, logs/sgwriter1/smoke.jsonl, logs/sgwriter1/smoke_seal2.jsonl); the inventory is written to logs/housekeeping/smoke_prune_inventory_<date>.json (refuses to overwrite); any mismatch or any file without a receipt row ABORTS before anything is removed; on 0 mismatches every file and the trees are removed. The registered checkpoints/sgwriter1/ and checkpoints/frozenbb1/ keep sets are never touched. Usage: .venv/bin/python scratch/smoke_prune.py

- `expected(b, name)`
- `main()`

### scratch/sgwriter1_keepset_prune.py
Housekeeping prune of checkpoints/sgwriter1/ to the compact keep set proposed in OBSERVATION SG-FAILURE-DESK-0 and approved with the SG-CROSSPOS-REPRESENTABILITY-0 GO (executes only after that desk is booked and receipt-complete). KEEP per cell: step_00463, step_03084, step_05140, step_15420 and the matching pred_step_ files; the control's step_00000 (the shared W_0). REMOVE everything else (the other 12 snapshots per cell, final.pt / pred_final.pt whose state digests equal step_15420's, the remaining pred_step_ files). Every file under the tree is sha256- and state-digest-matched against logs/sgwriter1/qual.jsonl before anything is removed; any mismatch or unreceipted file ABORTS. The inventory (every file, kept or removed, with its digests) is written to logs/housekeeping/sgwriter1_keepset_prune_<date>.json (refuses to overwrite). Usage: .venv/bin/python scratch/sgwriter1_keepset_prune.py

- `expected(b, name)`
- `keep(p)`
- `main()`

### scratch/smoke_prune.py
Housekeeping prune of the three SMOKE checkpoint trees (Artin GO 2026-09-11, after SG-FAILURE-DESK-0): checkpoints/frozenbb1_smoke/, checkpoints/sgwriter1_smoke/, checkpoints/sgwriter1_smoke_seal2/. For every file under each tree the sha256 (and, for step_/final/pred_ files, the canonical state digest) is re-read and matched against the smoke receipt that booked it (logs/frozenbb1/smoke.jsonl, logs/sgwriter1/smoke.jsonl, logs/sgwriter1/smoke_seal2.jsonl); the inventory is written to logs/housekeeping/smoke_prune_inventory_<date>.json (refuses to overwrite); any mismatch or any file without a receipt row ABORTS before anything is removed; on 0 mismatches every file and the trees are removed. The registered checkpoints/sgwriter1/ and checkpoints/frozenbb1/ keep sets are never touched. Usage: .venv/bin/python scratch/smoke_prune.py

- `expected(b, name)`
- `main()`

### scratch/snap_alloc.py
Snap allocation (pre-reg 2026-07-29: attention anatomy 1c). Rational snap at Q=16 (below the (16,24] knee) applied to attention-only v gate-only v both, on the d56 EMA crystal. Allocation-of-accuracy read for the bits-portfolio riff. Desk only, MPS.

- `snap(w, q_max)`

### scratch/snap_anatomy.py
Sensitivity-wall anatomy (Artin 2026-07-27: "find WHERE the wall lives"): single-tensor Q=16 snap ablation on the 19M crystal. For each 2-D tensor alone-snapped (rest fp32), measure teacher-forced divergence vs control on gen-4 rows: mean KL + argmax-flip rate. Localization instrument (CPU, no gate contention with the births); top culprits earn real gates later. House pre-reg guess: head/attn out-projections carry the wall, ffn interiors tolerant.

- `snap(w)`

### scratch/softprompt1.py
SOFT-PROMPT-1: is there capability behind the tokenizer?

- `with_virtual_tokens(ckpt, d, layers, ffn, heads, dev)` — Model whose vocab is V+P: rows [:V] are the frozen checkpoint,
- `diet_batches(tok, n_steps, bs=24, seq_cap=192)` — CE batches from the standard diet (same rows the ckpt was
- `train_prefix(model, tok, prefix_ids, dev, steps)`
- `gate_with_prefix(model, tok, dev, prefix_ids)` — The standard 120 gate, prompts prefixed with the virtual ids.
- `main() -> None`

### scratch/softprompt_sampler_probe.py
Why a bit-identical model gates differently behind the virtual-token harness (AMENDMENT SOFT-PROMPT-1-SAMPLER).

- `_load_softprompt()`
- `part1_model() -> None`
- `part2_sampler(n_seeds: int=200, rollout: int=30) -> None`

### scratch/soup_gate.py
Night-28b soup instrument: plain parameter mean of N checkpoints (same shape), then gate. Usage:   soup_gate.py TAG d layers ffn heads ckpt1 ckpt2 [ckpt3 ...] VOCAB_EXTRA rides (atom order must match the births).


### scratch/ssm_star.py
SSM-STAR (pre-reg RESULTS PRE-REG SSM-STAR-1): minimal selective state-space model in the micro-star family — the house's first SSM.

- `build_ssm_model(vocab_size: int, d: int=64, layers: int=8, heads: int=4, ffn: int=256, ctx: int=512)` — heads accepted for signature parity; SSM has no heads.
- `main()`

### scratch/star_profile.py
Tensor-class ternary sensitivity profile (PRE-REG STAR-PROFILE-1, 2026-08-10). Star frame: precision belongs to interfaces/core; traversal tolerates {-1,0,1}.

- `ternary(w)` — absmean ternary — row-scale for 2D (train_ternary.py's form),
- `main()`

### scratch/strassen_bench.py
Bounded test of a small-block bilinear algorithm against the framework GEMM on the prefill shapes (Phase D of the 2026-10-19 round).

- `git_head()`
- `git_dirty()`
- `effective_levels(m, k, n, levels)` — Recursion depth the scheme reaches: it stops when a dimension is odd or below 64.
- `split2(A, lib)`
- `strassen(A, B, lib, levels)` — A[m, k] @ B[k, n] with Winograd's 7-product scheme, recursing `levels`
- `temporaries_bytes_model(m, k, n, levels, itemsize=4)` — A counting model, not a measurement: block sums (4 of A's quarter, 4
- `mult_ratio(levels)`
- `time_fn(fn, evaluate, rounds)`
- `main()`

### scratch/stream_wdistill0.py
STREAM-WDISTILL-0 (pre-reg RESULTS 2026-08-16, L30921).

- `_get(url, lo=None, hi=None)`
- `revision()` — The checkpoint revision actually being read (provenance, derived).
- `header(shard)` — (name -> entry) for one shard, from its safetensors header only.
- `is_routed_layer(name, layer)`
- `main()`

### scratch/stream_wdistill0s.py
STREAM-WDISTILL-0S: fair scalar baseline + width decomposition (pre-reg RESULTS L31503; amendments -0S-DESIGN, -0S-CONTROL, -0S-SPEC, -0S-METRIC; executable projection docs/preregs/stream-wdistill-0s.json).

- `e8m0_scale(Wb)` — Per-block exponent-only scale, ROUND UP (pinned -0S-DESIGN (4)):
- `blocks(W)`
- `nearest_level(Wn, levels)` — Nearest level, ties AWAY FROM ZERO (pinned -0S-SPEC (4)):
- `s2_levels_dp(count, ssum, ssq)` — Exact optimal 4-level scalar quantizer on the frozen binning.
- `block_perms(shuf_seed, proj_idx, expert, n_blocks, inverse=False)` — Independent permutation per block (-0S-SPEC (2)): one seeded
- `apply_perm(Wn_blocks, P)`
- `main()`

### scratch/stream_wdistill1.py
STREAM-WDISTILL-0 PASS 1 + PASS 2 (pre-reg RESULTS L30921; amendments -BUDGET L31031, -CONTRACT L31106, -ARITH L31182, -READING).

- `_get(url, lo=None, hi=None, tries=4)`
- `manifest()`
- `stream_expert(e, proj)` — Range-fetch + exact dequant -> fp32 [out, in]. Nothing cached.
- `ser_bytes(parts, meta)` — Exact artifact size: JSON manifest (counted) + raw LE buffers.
- `pick_rank(bytes_of_r, B, hi)` — Largest r whose MEASURED serialized size is <= B (dry-run).
- `q_int8_rows(M)` — int8 + per-row fp16 scale (the frozen coefficient dtype).
- `deq_int8_rows(q, s)`
- `spectral_ratio(D, W, seed)` — ||D||_2 / ||W||_2 by seeded power iteration (fixed iters).
- `op_parts(D, W, seed)` — Seeded isotropic-probe operator error, returned as (num2, den2)
- `kmeans(V, K, seed, iters)`
- `assign(V, C, chunk=1 << 16)`
- `main()`

### scratch/streaming_birth_d256.py
Streaming-birth A/B, arm S (RIFF-LEDGER 2026-07-24 "Streaming birth").

- `template_refresh(model)`
- `ns5(G, steps=5)`

### scratch/streamwd_complete.py
STREAM-WDISTILL-0 completion pass — closes the two receipt-auditor BLOCKERs on logs/streamwd/pass12_B1.jsonl before booking.

- `live_revision()`
- `bytes_A()` — 2-bit codes + fp16 per-block scale, block 128 on the packed axis.
- `bytes_B(stages)` — Per-projection residual VQ: 8-bit indices per 32-weight vector
- `main()`

### scratch/streamwd_v2.py
STREAM-WDISTILL harness v2 — SPEED PROTOTYPE (shard cache + GPU).

- `resolve_shard() -> str` — The shard holding LAYER's routed experts, from the official
- `shard_path() -> str`
- `ensure_shard() -> str`
- `manifest()`
- `stream_expert(e, proj)`
- `T(x)`
- `e8m0_scale_t(Wb)`
- `nearest_level_t(Wn, levels)`
- `assign_t(V, C, chunk=1 << 18)`
- `kmeans_t(Vn, K, seed, iters)` — v1's kmeans (kmeans++ subsample init + Lloyd + fp16 rounding),
- `vq_recon_t(Vv, stack)`
- `block_perms(shuf_seed, proj_idx, expert, n_blocks, inverse=False)`
- `spectral_ratio_t(D, W, seed)`
- `op_parts_t(D, W, seed)`
- `main()`

### scratch/successors_acceptance.py
Successors-bridge acceptance (house side; axiom spec 2026-07-27-successors-bridge, relay -28-2). 500 string-seeded gen-4-band roots (L1-L8), house derivation.successors vs axiom_sym.successors, E4-taxonomy decomposition: - MATCH: child sets equal (sympy-srepr normalized) - HOUSE_ONLY / AXIOM_ONLY children (named, sampled) - I-FENCE: complex-carrier states skipped (axiom domain fence) - EXPIRED: axiom deadline states (censored, never counted false) Soundness leg: every axiom-only child re-verified on the HOUSE oracle (verify_edge) — axiom emissions must never fail it. Throughput logged both sides.

- `norm(e)`

### scratch/sym45.py
C8-retrofit at 45M (pre-reg 2026-07-28 ~5PM): project union_45m gates onto the C8 commutant (params/8), one warm epoch on the union diet, ramped permutation penalty. Prints projected-init math gate, then trains and saves; math+ZX final gates run via gate scripts after. cuda/bf16 autocast.

- `shift_perm(n, sh)` — index map: row r <- r shifted by sh within its 8-block.
- `project(W)` — C8 group average via double permutations (cheap, exact).
- `anti_mass(W)`

### scratch/sym_birth.py
Symmetry-at-birth (pre-reg 2026-07-28 night): C8 at d64, from SCRATCH. Arm dense = plain birth control; arm c8 = commutant- projected init + ramped generator penalty from step 0. Paired on one device, seed 1, lr 1.5e-3, bs 8, gen-4, 3 epochs. Usage: ARM=dense|c8 python scratch/sym_birth.py

- `_env(k, d)`
- `shift_reps(n)`
- `project(W, Ro, Ri)`
- `anti_mass(W, Ro, Ri)`

### scratch/sym_convert.py
Symmetry ladder S3/S4 (pre-reg 2026-07-28): generic group- average conversion. GROUP=z2 (sign involution, params/2) or circ8|circ16 (cyclic shifts within n-blocks, params/n). P(W) = avg_g R_o(g) W R_i(g)^T (orthogonal reps). Prints anti-mass read + nulls, projected-init gate, then warm-trains 1 epoch (ARM=a lambda=0 | ARM=b ramped generator penalty). Usage: GROUP=z2 ARM=b python scratch/sym_convert.py

- `reps(n, perm)` — Group elements as (n,n) orthogonal matrices on perm order.
- `project(W, Ro, Ri)`
- `anti_mass(W, Ro, Ri)`

### scratch/sym_spectrum.py
Symmetry spectrum (pre-reg 2026-07-29: Artin's superposition riff): isotypic decomposition of wfloor d256 gate weights under C8 conjugation into 5 real frequency bands; report band masses; gate CUMULATIVE reconstructions in descending-mass order. comp_k(W) = (1/8) sum_s w^{-ks} R^s W R^{-s}; real bands pair k with 8-k. Desk only (no training), MPS.

- `shift_perm(n, sh)`
- `conj_s(W, s)`
- `band(W, ks)` — Real isotypic component for the frequency set ks.

### scratch/synonym_test.py
Synonym gauge test: TWO label tokens per family on the frozen 19M readout (vocab 40 -> 55: <name> + 7x2 synonyms). Train rows pick either synonym 50/50. Gauge-law prediction: both fire near-equal off the same concept. Reports family-accuracy + per-synonym share.

- `label_of(s)`
- `_one(args)`
- `gen(n, band, exclude=None)`
- `encode(e)`

### scratch/tenet_d1_revgate.py
TENET D1: THE REVERSE GATE (spec 2026-08-05-tenet-battery.md).

- `rev_gate_eval(model, tok, dev, n=None, mode='start')` — Reverse gate: solves per level + per-candidate equivalence %.

### scratch/tenet_d2_revdiet.py
TENET D2: the certified reversed diet + exclude-union semantics (spec 2026-08-05-tenet-battery.md).

- `worker_main()` — Line server: json [cur, nxt] per line -> status.
- `class Replayer` (start, send, poll, check_sync, kill)
- `gate_band_exprs()`
- `main()`

### scratch/tenet_d3_budget.py
TENET D3: the budget accountant (spec 2026-08-05-tenet-battery.md deliverable D3; fixes PINCER R8's booked instrument defect — "my equal-budget fence was violated by my own design": the peeler's 154,641 sampled tokens rode ON TOP of the 27,053-token forward budget instead of being traded against it, 5.7x for +1 solve).

- `class BudgetAccountant` (remaining, debit, census)
- `charge(acct: BudgetAccountant, who: str, texts, tok_counts=None)` — Charge a sampled wave; return the texts, or [] if refused.

### scratch/tenet_mult_b32.py
MULT-0 B=32 leg (named follow-up of VERDICT MULT-0; Artin GO): is choice scarcity a BUDGET property (surface widens with samples) or a MODEL property (stays thin)? Wrapper only — sets G.B=32 then runs the cited census driver's path verbatim (tenet_mult_census is now booked evidence; never edited).


### scratch/tenet_mult_census.py
MULT-0: the verified-candidate MULTIPLICITY census (spec 2026-08-07-morning-specs.md item 3; rung 1 of the reverse-propose ladder, RIFF 2026-08-07; the pincer closure's fence made measurable).

- `mult_census(model, tok, dev, n=None, mode='poststep', log_f=None)`

### scratch/tenet_r1b_micro.py
TENET R1b-micro: the closed loop at matched budget (PRE-REG TENET-R1B-MICRO, 2026-08-06 — read it first; arms, ledger contract, and registered lines live there, not here).

- `tok_cost(tok, text)`
- `rev_score(rev_model, tok, cand, cur, dev)` — Cycle-consistency: teacher-forced logprob of CUR given CAND
- `run_problem(models, tok, dev, root, seed0)`
- `main()`

### scratch/tenet_w0.py
TENET W0: is reverse structure visible in weights? (pre-reg TENET-W0, 2026-08-05 — the battery's cheapest rung.)

- `_fit_xy(x_in, y_out, torch_seed)` — The subjects._fit loop on arbitrary (input, output) data —
- `make_inverse_twin(family, i, seed)` — Fit an MLP to the axis-swapped data of a fresh draw from
- `main()`

### scratch/tenet_w1_bridge.py
TENET W1 bridge: crystal-weight tokenizer + direction reader (spec 2026-08-05-tenet-battery.md rung W1; the reader-shape gap named by the 2026-08-06 reviewer scan — weightspace.reader is pinned to HIDDEN=16 MLP subjects and cannot read d64/L8 crystals).

- `load_subject(ckpt)` — [8, 256, 64] gate-weight stack from a sym_birth checkpoint.
- `tokenize(gates, rng)` — Sample TOK_PER_BLOCK neurons/block -> [8*T, 64] + block ids.
- `class DirectionReader` (forward)
- `main()`

### scratch/tenet_w1_population.py
TENET W1 population build (spec 2026-08-05-tenet-battery.md, W1 prerequisite; Artin GO 2026-08-06, 3080 window into 17:00 EST).

- `birth(seed, direction)`
- `main()`

### scratch/tenet_w1_relational.py
TENET W1-R: the RELATIONAL weight reader (Artin riff banked 2026-08-06 late; the licensed new representational hypothesis after the W1-S surface-exhaustive null).

- `load_subject(ckpt_or_sd)` — [7, 256, 256] cross-layer alignment stack C_l, or its
- `tokenize(subj, rng)`
- `class DirectionReader` (forward)
- `main()`

### scratch/tenet_w1_surfaces.py
TENET W1-S: the feature-surface ladder on the EXISTING W1 population (queued by Artin 2026-08-06 behind the GT-7 booking; LOCKSTEP spec C4 rung 1). VERDICT TENET-W1 read direction at chance (10/20) from FFN GATE rows; the rider proved the instrument sound (randinit control 20/20). Question: does direction live in any OTHER weight surface at this scale?

- `load_surface(ckpt)`
- `surface_from_model(m)` — The same stacking applied to a live model's state dict
- `tokenize(gates, rng)`
- `class DirectionReader` (forward)
- `main()`

### scratch/ternary_control.py
Deploy-ternarize the NNUE-metabolized latents, honest gate + L9 probe on cuda. Doctrine: gate the DEPLOYED 1.58-bit snapshot.


### scratch/ternary_gate.py
Deploy-ternarize the NNUE-metabolized latents, honest gate + L9 probe on cuda. Doctrine: gate the DEPLOYED 1.58-bit snapshot.


### scratch/ternary_session2.py
Ternary compounding session #2 (Mac, MPS lineage, paired gates): the doctrine-composed organism — STE ternary latents, LATE layers only (8-11), LR 1e-4 cap, ABSOLUTE-anchor tripwire, fp32-vs-fp64 update-absorption instrument riding along. Pre/post MPS gates make it a clean paired delta.

- `ternary(w)`
- `class TLin` (forward)

### scratch/tier_escalate.py
3-rung escalation policy (pre-reg 2026-07-29 night: cell 1). matryoshka_d56_3tier.pt: per gate row eighth -> half -> dense, escalate on oracle-fail. TierP inlined (module-level-script scar). Desk, MPS.

- `shift_perm(n, nb, sh, dev)`
- `class TierP` (forward)
- `try_row(lv, i, nb)`

### scratch/tier_retry.py
Tier-retry controller (pre-reg 2026-07-29: attention-core Leg 0). d56 matryoshka pair: attempt each gate row on the CHEAP tier (commutant projection, 1/8 gate params); on failure retry the same row on the DENSE tier. Oracle-fail = the free difficulty signal. Reports retry solves, the overlap census, and effective gate-params per row. Desk only, MPS.

- `shift_perm(n, sh, dev)`
- `class TierP` (project, forward)
- `try_row(lv, i, tier_on)` — One gate row under the given tier; same seeds as gate_eval.

### scratch/train_fp64.py
fp64 end-to-end birth (the rounding-loss-veil A/B, banked 2026-07-17): all weights/activations/optimizer double precision on CPU. One variable vs seedvar-1 (fp32, same seed/diet). If the gate moves >=3, matmul/update rounding at fp32 costs capability at birth — the veil is real. If flat, fp32 birth arithmetic is above the noise floor and precision stays an ONLINE-only knob.


### scratch/traj_accept.py
TRAJ acceptance driver (spec 2026-08-06-lab-traj-session.md, tiers 2 / 3a / 3b): runs the FROZEN scratch drivers with ONLY the instrument swapped for llmopt.lab.traj.patch_moe_router — corpus, chat template, oracle path, and every row-write remain the frozen code by import, so any byte difference is the unified patch's.


### scratch/umoe_conserve.py
UMOE-1 (pre-reg 2026-07-30): micro-MoE conservation 3-arm. First house MoE births. d64 h8 L8, FFN -> 4 experts (SwiGLU ffn_e=128) + top-1 switch router per block; gen-4 diet, 3 epochs, seed 1, all arms one device (3080).

- `class MoEFFN` (forward)
- `rope(q, k, pos0=0)`
- `moe_forward(self, x, mask, past=None)` — Block.forward twin with the FFN swapped for self.moe.
- `build()`
- `probes(model, enc, dev)` — corr / MI / meter on the trained model.
- `main()`

### scratch/update_geometry_census.py
UPDATE-GEOMETRY-CENSUS-0 (PRE-REG in RESULTS): zero-training LOSS-GRADIENT GEOMETRY census on the WRITER-TRAJECTORY-CENSUS-0 pair. No training, no optimizer step, no parameter mutation, no generated data, no gate.

- `unit_gram(K, rows_a, rows_b=None)` — Gram of unit-normalized rows: K_ab / sqrt(K_aa K_bb).
- `centered_gram(K, fit_rows)` — Gram of all rows after subtracting the FIT-panel mean m from every row:
- `cross_centered(Kxx, Kyy, Kxy, fit_x, fit_y)` — Cross-Gram between X rows centered by X's FIT mean and Y rows centered by Y's FIT mean:
- `coherent_fraction(K, rows)` — Q = ||mean_i g_i||^2 / mean_i ||g_i||^2 over the given rows.
- `fit_spectrum(Kff, ks)`
- `held_capture(Kff, Kfh, Khh_diag, ks)` — C_k(h) = ||P_k h||^2 / ||h||^2, P_k = top-k right singular subspace of the FIT rows.
- `subspace_overlap(Kxx, Kyy, Kxy, ks)` — S_k = tr(P_X P_Y) / k = ||V_Xk^T V_Yk||_F^2 / k, V_X = X^T U_X L_X^{-1/2}:
- `projection_fraction(Kff, c, v_norm2, ks)` — ||P_k v||^2 / ||v||^2 for a vector v given c = X_fit v and ||v||^2.
- `geometry_from_grams(K, fit, held, ks, Kxy_self=None)` — All single-specimen readouts from the full 64 x 64 Gram K (rows: fit then held indices).
- `pair_overlap_from_grams(KX, KY, KXY, fit_x, fit_y, ks)`
- `adjudicate(final, w0, pair_final, ks_present)` — Pure ladder. final: {"A": geom, "B": geom} (geometry_from_grams output), w0: geom, pair_final: pair_overlap (raw S_k A/B).
- `load_sd(p)`
- `w0_seed(seed)`
- `build(tok, dev)`
- `flatten_law(model)` — (offsets, d, segments) for the sorted-key tensor law; segments = [(key, start, end, group)].
- `probe_batches(tok)`
- `grad_row(model, tok, batch, dev, segs, d)` — One probe batch: the trainer's CE, backward, gradient flattened under the law. Returns (float32 row, loss, n_labels).
- `cell_gradients(model, tok, batches, dev, segs, d, path)` — Write the (n, d) float32 memmap; keep row 0 in float64 for the parity check. Returns receipts.
- `reduce_grams(path, n, d, segs, other=None, vec=None)` — Float64 per-tensor-block reductions over the memmap: K (n x n) global and per group; cross-Gram with `other`
- `write_reference(path, n, d, seed)` — Synthetic isotropic Gaussian rows (float32) through the identical memmap + reductions.
- `sha256_file(p)`
- `parity(direct, K)` — Relative error of the memmap float32 Gram v the float64 direct row-0 inner products.
- `flat_vec(sd_next, sd_prev)`
- `specimen_plan()`
- `main()`

### scratch/v4flash_anatomy.py
V4-Flash offline anatomy: streamed experts -> instruments -> lake.

- `main() -> None`

### scratch/v4flash_census.py
CENSUS (unregistered, free): what is actually IN DeepSeek-V4-Flash's 48 shards? Headers only -- ~8 MB of range reads, no weights.

- `is_routed(name)` — Routed expert weight or scale -- NOT the always-on shared expert.
- `main()`

### scratch/v4flash_f1b.py
F1b (PRE-REG V4-F1): boot the VENDOR's model.py over the kernel twin — truncated architecture, RANDOM weights, no downloads beyond the sha-pinned vendor source (checkpoints/v4flash_vendor/, fetched from the HF repo; model.py sha c0c19e6c9fa439ba matches the rung-D pin).

- `load_vendor_model_module()`
- `boot_args(mod)`
- `init_random(model, n_routed, gen)` — The vendor model has no init (inference-only, torch.empty).
- `run(dev, mod, args, tokens)`
- `main()`

### scratch/v4flash_f1c.py
F1c (PRE-REG V4-F1): REAL weights into the vendor model — embed + layers 0-2 (all hash-routed, so expert demand is EXACT from tid2eid), prefill + one decode step on cpu and mps.

- `_get(url, lo=None, hi=None)`
- `index_map()` — tensor name -> (shard file, [lo, hi]) from per-shard headers of
- `fetch(man, name)` — Sha-side-cached byte-range fetch with the length assert.
- `tensor(man, name)`
- `demanded_experts(man, ids)` — Exact per-layer expert demand for hash layers, from tid2eid.
- `load_real(model, man, demand)` — Load embed + layers 0-2 dense + demanded experts; zero the head.
- `run(dev, mod, args, man, demand, ids)`
- `main()`

### scratch/v4flash_f1d.py
F1d (PRE-REG V4-F1): DeepSeek-V4-Flash GENERATES TOKENS ON THE MAC — full 43-layer dense path resident, K experts/layer subset-resident, greedy decode, tok/s and RSS measured, text logged verbatim.

- `manifest()`
- `tensor(man, name)`
- `rss_gb()`
- `class ExpertProvider` (load, ensure_hash)
- `choose_residents(man)` — Score layers, two rules:
- `load_dense(model, man, dev)` — Everything except routed experts, straight onto dev.
- `install_batched_moe(mod)` — F1e arm 5 (RIDER 3): batch the <= 6 hit experts of a SINGLE-TOKEN
- `check_batched_equiv(model, dev)` — Equivalence bar (RIDER 3): patched vs vendor MoE on a real
- `install_recall(model, mod, orig_bias)` — F2a READOUT 2: per score-layer per token, log the UNMASKED top-6
- `main()`

### scratch/v4flash_header.py
RUNG -1 (spec 2026-08-02-v4flash-lossless-recode): read a DeepSeek-V4-Flash safetensors HEADER by HTTP byte-range and report the tensor inventory — names, dtypes, shapes, and the implied fp4 scale granularity. Costs well under 1 MB; downloads no weights.

- `_get(url, lo=None, hi=None)`
- `read_header(shard)`
- `group_of(n)` — Coarse tensor class, from the name alone.
- `main()`

### scratch/v4flash_router.py
RUNG R (pre-reg V4-RUNG-R + 2B-ROUTER): read DeepSeek-V4-Flash's MoE router for free — 2 MB of gate weights and 1 KB of bias, no inference.

- `bf16_to_f32(raw, shape)` — safetensors BF16 -> float32 (upper 16 bits of the f32 word).
- `read_router(shard, layer)`
- `null_cosines(n, d, rng, reps=1)` — Matched null: cosines among n random Gaussian vectors in R^d.
- `main()`

### scratch/v4flash_rung0.py
RUNGS 0/0b/1/2c/3 (pre-reg V4-RUNG-0/1): entropy and lossless rANS of DeepSeek-V4-Flash's shipped fp4 expert stream, from byte-range fetches only.

- `_get(url, lo=None, hi=None)`
- `header(shard)`
- `fetch(url, base, name, spec, cache)` — Byte-range fetch one tensor, sha-pinned on disk.
- `nibbles(raw)` — Unpack packed fp4 bytes to 16-symbol codes, low nibble first.
- `entropy(sym, k)` — Order-0 empirical entropy in bits, and the probability vector.
- `kl(p, q)` — KL(p || q) in bits, over the support of p.
- `main()`

### scratch/v4flash_rung2b.py
RUNG 2b (pre-reg V4-RUNG-2B): are DeepSeek-V4-Flash experts closer to each other UP TO A PERMUTATION than they are coordinate-wise?

- `load_expert(idx, hdr, url, base)` — Integer weights on the shared dyadic lattice, per projection.
- `hidden_cost(a, b)` — Squared-distance cost between hidden units of two experts.
- `permute(ref, perm)` — Apply a hidden-unit permutation to a reference expert.
- `resid_entropy(e, ref)` — Order-0 entropy in bits/param of the exact integer residual.
- `raw_entropy(e)`
- `main()`

### scratch/v4flash_rung2b_router.py
RUNG 2b-ROUTER (pre-reg V4-RUNG-R + 2B-ROUTER): the retest VERDICT V4-RUNG-2B could not do.

- `pairs_from_router()` — Top-NPAIR by raw gate-key cosine (the pre-registered rule), plus
- `measure(a, b, hdr, url, base, rng)` — Residual entropy of expert a against expert b, three alignments.
- `main()`

### scratch/v4flash_rungA.py
RUNG A (pre-reg V4-RUNG-A): a full DeepSeek-V4-Flash expert forward run ENTIRELY IN INTEGERS on the vendor's shipped fp4 codes, hash-locked across backends. Ported from the certified K3-D2 chain (scratch/k3_expert_demo.py:99-151); RECEIPT V4-RUNG-MINUS-1 established the two formats are byte-identical, so only constants and the activation change.

- `_get(url, lo=None, hi=None)`
- `header()`
- `cached(name, hdr=None, url=None, base=None)` — Blob bytes, sha-pinned. Byte-range fetches on a cold cache so the
- `decode(proj, hdr, url, base)` — Shipped bytes -> (codes2x [out, din] int64, exps [out, g] int64).
- `det_gemv(codes2x, exps, x, dev, chunk=512)` — Exact integer y = W @ x on the shipped codes. Per-group-32 int64
- `rdiv(v, d)` — Round-half-away-from-zero integer division (house convention).
- `to_scale_A(y, e)` — Requant det_gemv output (scale 2^(e-1), x already at A) to A.
- `main()`

### scratch/v4flash_rungd.py
RUNG D (pre-reg V4-RUNG-D + S0; rewritten after AMENDMENT RUNGD-0803): how much of DeepSeek-V4-Flash's routing survives deleting the shared router key direction, and under WHICH input model?

- `vendor_scoring()` — Confirm the score function, top-k, and the ABSENCE of group routing.
- `shared_directions(W)` — Four defensible definitions of "the" shared key direction.
- `score(X, W, bias)` — Vendor scores for selection: sqrt(softplus(X W^T)) + bias.
- `topk_sets(S, k)` — Top-k indices per row (sorted, so the sets are canonical).
- `agreement(X, W, Wd, bias, k)`
- `main()`

### scratch/v4flash_rungd2.py
RUNG D2 (pre-reg V4-RUNG-D2): measure <u,x> on DeepSeek-V4-Flash's REAL traffic by inverting its trained load-balancing bias. No forward pass.

- `input_norm(shard, layer)` — ||ffn_norm.weight|| -- the length the gate's input actually has.
- `perp_basis(u, n, rng, gain)` — n unit vectors orthogonal to u, shaped by the layer's channel gains.
- `imbalance(W, bias, X, topk)` — Coefficient of variation of expert load under top-k selection.
- `main()`

### scratch/v4flash_s0.py
RUNG S0 (pre-reg V4-RUNG-D + S0): is the entropy-coded form of a DeepSeek-V4-Flash expert EXECUTABLE, or only an archive?

- `vendor_shape()` — Route width, layer count and shared-expert bytes -- READ, not typed.
- `blob(name, nbytes=None)` — Cached bytes, cache-integrity checked, cold-fetching if absent.
- `nibbles(raw)`
- `bench(sym, nrep)` — Encode once, decode nrep times; return (bytes, best decode s, enc s).
- `main()`

### scratch/v4flash_twin.py
F1a (PRE-REG V4-F1): pure-torch twin of DeepSeek-V4-Flash's inference/kernel.py — the six tilelang kernels plus the Hadamard rotation — so the vendor's model.py runs unmodified on Mac CPU/MPS.

- `_pow2_ceil_log2(x)` — 2^ceil(log2(x)) exactly, via the vendor's own IEEE bit trick
- `_rne_to_grid(x, grid)` — Round to nearest grid value, ties to even CODE INDEX — which is
- `_quant_values(x, grid)` — |x| RNE'd onto grid, sign restored, fp32.
- `_f8_to_f32(a)` — fp8 e4m3 tensor -> fp32 values, device-pure (uint8 LUT gather).
- `_e8m0_to_f32(s)` — e8m0 byte -> 2^(b-127), bit-constructed (MPS-safe, no ldexp).
- `_f32_to_e8m0(s)` — Exact power-of-two fp32 -> e8m0 byte: the exponent field IS the
- `_scale_f32(s)` — Any scale tensor (f32 / e8m0) -> fp32, device-pure.
- `_unpack_fp4(b)` — [.., K//2] packed e2m1 (any 1-byte view) -> [.., K] fp32.
- `act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False)` — Vendor contract: per-(row, block) amax (floor 1e-4); scale
- `fp4_act_quant(x, block_size=32, inplace=False)` — Per-(row,32) amax (floor 6*2^-126); scale 2^ceil(log2(amax/6))
- `_deq_act(a, a_s, group=128)` — Quantized activations (fp8 on cpu, bf16 grid values on mps) +
- `fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32)` — C = A_fp8[M,K] @ B_fp8[N,K]^T; A per-1x128 scales, B per-128x128
- `fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32)` — C = A_fp8[M,K] @ B_fp4[N,K]^T; B packed 2 codes/byte along K
- `sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale)` — q [b,s,h,d], kv [b,n,d] (K==V latent), idx -1 masked; the sink
- `hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-06)` — pre=sigmoid(m0*s0+b0)+eps; post=2*sigmoid(m1*s1+b1); comb =
- `hadamard_transform(x, scale=1.0)` — Sylvester-order Walsh-Hadamard along the last dim (power of 2).
- `install()` — Register the twin as `kernel` and `fast_hadamard_transform` so
- `_smallest_pow2_geq(v)`
- `_bars(dev)`

### scratch/verify_intbirth_prims.py
House-side acceptance of axiom's intbirth PRIMITIVE layer (relay 2026-08-01-3): rebuild the R2b training loop from intbirth.Block / AdamW / rdiv alone, house-authored composition, and check all 8 r2b_ref.json milestone digests + losses. This is also the shape the multi-block reference will take (dx0 chaining, one AdamW over the concatenated param list).


### scratch/vmasm.py
vm-asm closed system (code continent rung 1): straight-line mini-ISA over r0-r3, one-rule rewrite chains, EXACT symbolic oracle (programs are polynomial register maps; sympy decides equivalence). Emits diet + probe with standing doctrine: stable string seeds, determinable one-rule rows, every row oracle-verified before write. Usage: vmasm.py <n_train_rows> <out_prefix>

- `run(prog)` — Symbolic execution -> tuple of 4 polynomial maps.
- `show(prog)`
- `gen(rng, n)`
- `step(prog)` — One rule application, first match. Returns (nxt, rule) or None.
- `farm(n_rows, seed_base, exclude=None)`
- `parse(s)`

### scratch/vmasm_probe.py
vm-asm rung 1 probe: greedy emission on 401 held-out steps. Score: pred parses AND is symbolically equivalent to cur AND differs from cur (a valid productive rewrite — any equivalent answer accepted, string match never used). Exact-gold reported separately. Usage: vmasm_probe.py <ckpt>


### scratch/vrm_ab.py
Valuation-routed metabolism v0: committee-gated per-neuron plasticity, one-variable A/B (see RIFF-LEDGER 2026-07-21). Mask: per-layer FFN committee probe; per-family top-5% neurons = heavy -> LR x0.2, rest x1.5, field normalized to mean 1.0 (equal average LR vs uniform arm). Arms: uniform vs routed, same 8k rows, 1 epoch, honest 120-gate each. Baseline 19m_v21 = 64.

- `committee_masks()`
- `load_rows(n=8000)`
- `run_arm(name, masks, rows)`

### scratch/weight_fft_euler.py
Weight-FFT euler read (pre-reg 2026-07-26, RESULTS.md).

- `ks_uniform(theta)`
- `phase_stat(W)`
- `fft_stat(W)`

### scratch/writertraj_census.py
WRITER-TRAJECTORY-CENSUS-0, STAGE 0 (pre-reg RESULTS L67576): the zero-training trajectory-derivative census. Loads the forward (phase19m) and backward (backsched19m) OneCycle milestones of the shared seed-2 initialization and the four same-writer rerun pairs of ATOM-DIET-TRAJECTORY-1 (first run v repair), flattens every checkpoint under the frozen tensor law (GLOBAL, BLOCK 0..7, OUTSIDE, eight CLASSES, sorted-key float64), and computes for each pair at each matched step: cumulative cosine C, velocity cosine V (native grid spacing h), velocity norms and ratio, relative divergence R, acceleration cosine and norms. W_0 for the writer pair is the canonical seed-2 model construction (torch.manual_seed(2) then build_model on CPU); its canonical state digest is recorded, and the step-1 milestone distances are recorded as consistency checks only. Writes logs/writertraj0/census.json (refuses to overwrite) with the S0 bar booleans computed from the sealed laws. No gate runs here.

- `load_model_sd(p)`
- `flat(sd, keys)`
- `cos(a, b)`
- `w0_seed(seed)`
- `series(paths_by_step, w0)` — paths_by_step: {step: path}. Returns per-set dict of {step: Delta flat} lazily via generator of (step, sd).
- `pair_census(name, stepsX, pathsX, stepsY, pathsY, w0X, w0Y, sets)` — Compute all pair quantities at common steps. Memory: two flats per set per step.
- `median(xs)`
- `nearest(step, grid)` — Nearest grid step; ties broken to the smaller step.
- `mid_median(pc, key)` — Median of the GLOBAL quantity over the 12 matched times of the 1,028
- `main()`

### scratch/writertraj_depend.py
WRITER-TRAJECTORY-CENSUS-0, STAGE 0B (pre-reg RESULTS L67576, sealed by AMENDMENT -SEAL L67810): finished-model learned-update DEPENDENCE profiles and cross-writer component COMPATIBILITY. Specimens: A = checkpoints/gallery19m_phase_s2.pt, B = checkpoints/gallery19m_backsched_s2.pt (shared W_0 = the canonical seed-2 construction), N1 = checkpoints/atomtraj1/stock_s6/step_15420.pt (first run), N2 = <repair worktree>/checkpoints/atomtraj1/stock_s6/step_15420.pt (repair), W_0 = their byte-identical step_00000.pt (seed-6 regeneration recorded as a check). For each specimen: gate(full), gate(W_0) once per seed, and for each of the nine groups (BLOCK 0..7, OUTSIDE) and eight CLASSES, gate(model with that group's delta reverted to W_0); D_l = gate(full) - gate(reverted). Swaps: for each block l, the recipient with block l's delta taken from the donor (A <- B, B <- A, N1 <- N2, N2 <- N1); swap loss = gate(hybrid) - gate(recipient full). Every gate is llmopt.lab.gate.gate_eval on mps (the standard 120). Rows stream to logs/writertraj0/gates.jsonl; bars D-0, D-1, D-2 to logs/writertraj0/depend.json. Refuses to overwrite. Runs only after census.json exists (STAGE 0 preserved first).

- `load_sd(p)`
- `w0_seed(seed)`
- `class Gater` (gate)
- `revert(sd, w0, keys)`
- `swap(recipient, donor, w0r, w0d, keys)` — Recipient with group keys replaced by W_0(recipient) + delta_donor.
- `main()`

### scratch/writertraj_verify.py
Independent verifier for WRITER-TRAJECTORY-CENSUS-0 (pre-reg RESULTS L67576, sealed by AMENDMENT -SEAL L67810). Shares no computation with writertraj_census.py or writertraj_depend.py: its own literal tensor law, its own flatten / cosine / divergence code, its own W_0 regeneration, its own bar evaluation. Recomputes every GLOBAL, BLOCK, OUTSIDE and CLASS quantity at every step for every pair from the checkpoint files, all four S0 bars and the matched-time set, the dependence values from the gate rows (gate dicts summing, five levels, each level <= 24), the swap losses and D-0 / D-1 / D-2, and checks the instrument sources by git show at the census commit. Writes logs/writertraj0/verify_receipt.json (refuses to overwrite).

- `chk(c, m)`
- `close(a, b, tol=1e-09)`
- `digest(sd)`
- `keys_law()`
- `load(p)`
- `flat(sd, keys)`
- `cosf(a, b)`
- `regen(seed)`
- `median(xs)`
- `main_null2()` — Null-strengthening verification (PRE-REG WRITER-DEPENDENCE-NULL-2): recompute
- `main()`

### scratch/xterm_probe.py
XTERM-DIET-1 probe — sibling of the frozen basics_probe0.py (pre-reg RESULTS 2026-08-16, L30565). Same three arms, same seeds, same sampler, same oracle, PLUS the canonical-form counter the pre-reg pins: sympify silently evaluates (3*4 + 2*5), so a prediction counts as FULLY-EVALUATED only if its text is already sympy-canonical (norm(pred) == norm(sstr(sympify(pred)))). Intermediate-form corrects are counted separately, never inside a bar. All BAR scoring is on the fully-evaluated counts.

- `_n(s)`
- `fully_evaluated(pred)` — True iff pred's TEXT is already sympy-canonical — an
- `main()`

## llmopt/

### llmopt/__init__.py
llmopt — an oracle-verified mathematics and physics ML lab.

- `__getattr__(name)`

### llmopt/archive.py
Self-contained lossless archive for mathematical corpora (MARC v1).

- `class BitWriter` (write_bit, finish)
- `class BitReader` (read_bit)
- `class IntArithEncoder` (encode_symbol, finish)
- `class IntArithDecoder` (decode_target, consume_interval, decode_symbol)
- `_cum_from_counts(counts: Sequence[int]) -> list[int]`
- `class BijectiveMathTokenizer` (mine, serialize_dict, deserialize_dict, encode, decode)
- `class _PPMNode` (bump)
- `_encode_ppmc_tokens(tokens: Sequence[int], vocab: int, max_order: int=3) -> tuple[bytes, float]`
- `_decode_ppmc_tokens(payload: bytes, n_tokens: int, vocab: int, max_order: int=3) -> list[int]`
- `_scan_json_value_end(line: bytes, pos: int) -> int` — Return end offset of the JSON value starting at line[pos], or -1.
- `_parse_jsonl_row_spans(line: bytes) -> tuple[list[bytes], list[bytes]] | None` — Split a flat JSON object line into (seps[C+1], vals[C]) with exact
- `_candidate_refs(grid: list[list[bytes]], r: int, c: int, n_cols: int) -> list[bytes]`
- `_encode_cell_with_refs(val: bytes, refs: list[bytes], copy_params: bytearray) -> bytes`
- `_try_pack_structured_jsonl(raw: bytes) -> tuple[bytes, bytes] | None` — Return (schema_header, transformed_stream) if raw is a uniform-template
- `_parse_schema_header(buf: bytes, offset: int, raw_len: int, allow_odd_cp: bool=False) -> tuple[int, int, list[bytes], bytes | None, bytes, int]`
- `_unpack_structured_jsonl(schema_and_rest: bytes, offset: int, col_stream: bytes, raw_len: int) -> tuple[bytes, int]`
- `_extract_schema_keys(seps: Sequence[bytes]) -> list[str]`
- `_syntax_col_order(keys: Sequence[str]) -> list[int]`
- `_canon_poly_expr(expr_s: str) -> str`
- `_translate_to_lean_expr(expr_s: str, atom_items: Sequence[tuple[str, str]]) -> str`
- `_predict_lean_json_cells(lhs_b: bytes, rhs_b: bytes, tactic_b: bytes, atoms_b: bytes) -> tuple[bytes, bytes] | None`
- `_lcp_lcs(val: bytes, pred: bytes) -> tuple[int, int]`
- `_escape_literal_bytes(data: bytes, out: bytearray) -> None`
- `_encode_cell_mode5(val: bytes, refs: list[bytes], col_hist: list[bytes], col_hist_idx: dict[bytes, int], pred_pair: tuple[bytes, bytes] | None, copy_params: bytearray) -> bytes`
- `_build_mode5_refs(grid: list[list[bytes]], r: int, c: int, decoded_cols: Sequence[int], matched_prev_row: int, pred_pair: tuple[bytes, bytes] | None) -> list[bytes]`
- `_try_pack_syntax_jsonl(raw: bytes) -> tuple[bytes, bytes, dict] | None`
- `_unpack_syntax_jsonl(schema_and_rest: bytes, offset: int, col_stream: bytes, raw_len: int) -> tuple[bytes, int]`
- `compress_marc(raw: bytes, mode: int=MODE_STRUCT_REWRITE_PPMC, order: int=3, allow_passthrough: bool=True) -> tuple[bytes, dict]` — Compress raw bytes into a self-contained MARC v1 archive.
- `decompress_marc(archive: bytes, max_output_bytes: int=DEFAULT_MAX_OUTPUT_BYTES) -> bytes` — Decompress a MARC v1 archive back to exact raw bytes.
- `sha256_hex(data: bytes) -> str`

### llmopt/equivalence_formal.py
Formal equivalence verification, weight-space gauge canonicalization, and bijective coset serialization across five representation classes.

- `class Verdict`
- `class EquivalenceVerdict`
- `_frac_mat(mat) -> list[list[Fraction]]`
- `_frac_vec(vec) -> list[Fraction]`
- `_matmul_q(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]`
- `_matvec_q(a: list[list[Fraction]], x: list[Fraction]) -> list[Fraction]`
- `_vecadd_q(a: list[Fraction], b: list[Fraction]) -> list[Fraction]`
- `_mat_inv_q(a: list[list[Fraction]]) -> list[list[Fraction]]` — Exact Gauss-Jordan inverse over Q; raises ValueError if singular.
- `_mat_rank_q(a: list[list[Fraction]]) -> int`
- `class RationalLinearMLP` (from_numbers, eval_exact, end_to_end_affine, apply_gl_gauge, layer_ranks)
- `verify_rational_linear_equivalence(net_a: RationalLinearMLP, net_b: RationalLinearMLP) -> EquivalenceVerdict` — Decide exists x in Q^d : net_a(x) != net_b(x) with exact completeness.
- `canonical_poly_q(terms: dict[Monomial, int | Fraction], n_vars: int) -> PolyDict`
- `eval_poly_q(poly: PolyDict, point: list[Fraction]) -> Fraction`
- `_find_nonzero_point_q(diff_poly: PolyDict, n_vars: int) -> list[Fraction]` — Deterministic constructive root-avoiding witness for a nonzero polynomial over Q.
- `verify_polynomial_equivalence(poly_a: PolyDict, poly_b: PolyDict, n_vars: int) -> EquivalenceVerdict`
- `schwartz_zippel_error_bound(total_degree: int, grid_size: int) -> Fraction` — Upper bound d / |S| on false-equivalence probability for uniform draw from S^n.
- `construct_grid_vanishing_polynomial(grid_points: list[int | Fraction]) -> PolyDict` — Construct P(x) = prod_{g in grid_points} (x - g), which vanishes at EVERY point
- `class AffinePiece1D` (eval_at)
- `class RationalReLU1DNet` (from_numbers, eval_exact, apply_monomial_gauge, exact_affine_decomposition)
- `verify_rational_relu_1d_equivalence(net_a: RationalReLU1DNet, net_b: RationalReLU1DNet, lo: int | Fraction=Fraction(-4, 1), hi: int | Fraction=Fraction(4, 1)) -> EquivalenceVerdict` — Exact cell-LP equivalence check for 1D rational ReLU networks over [lo, hi].
- `_float_lex_key(val: float) -> tuple[int, float]` — Signed lexicographic key treating -0.0 and +0.0 consistently as 0.0.
- `_perm_to_lehmer(perm: list[int]) -> int` — Bijective Lehmer factorial-number-system index in [0, H! - 1].
- `_lehmer_to_perm(idx: int, h: int) -> list[int]`
- `_signs_to_mask(signs: list[int]) -> int`
- `_mask_to_signs(mask: int, h: int) -> list[int]`
- `class HyperoctahedralCanonResult`
- `canonicalize_tanh_mlp_hyperoctahedral(weights: list[Any], *, max_tie_group_enum: int=6) -> HyperoctahedralCanonResult` — Compute the exact lexicographic canonical representative of a 1 -> H -> H -> 1
- `invert_hyperoctahedral_coset(canonical_weights: list[Any], coset_index: int) -> list[Any]` — Exact inverse of `canonicalize_tanh_mlp_hyperoctahedral`: given `theta_canon` and
- `check_sussmann_irreducibility(weights: list[Any], tol: float=1e-12) -> tuple[bool, list[str]]` — Check Sussmann (1992) / Fefferman (1994) irreducibility conditions on 1 -> H1 -> H2 -> 1 tanh MLP.
- `reduce_tanh_mlp_exact(weights: list[Any]) -> tuple[float, list[tuple[float, float, list[tuple[float, float]]]]]` — Reduce a 1 -> H1 -> H2 -> 1 tanh MLP into a canonical Sussmann-reduced functional signature:
- `_iv_tanh(z, iv)` — Sound single-occurrence outward-rounded interval enclosure for tanh(z):
- `_eval_tanh_mlp_iv(weights: list[Any], x_iv, iv)` — Certified outward-rounded interval evaluation of 1 -> H1 -> H2 -> 1 tanh MLP.
- `verify_tanh_mlp_equivalence(weights_a: list[Any], weights_b: list[Any], *, domain: tuple[float, float]=(-2.0, 2.0), dps: int=45, n_probes: int=33) -> EquivalenceVerdict` — Formal three-valued equivalence verifier for 1 -> H1 -> H2 -> 1 tanh MLPs:
- `class Gate`
- `class BooleanCircuit` (add_input, add_const, add_not, add_and, add_or, add_xor, eval_bits)
- `build_ripple_carry_adder(n_bits: int, *, bug_bit: int | None=None) -> BooleanCircuit` — Build an n-bit unsigned Ripple-Carry Adder producing n+1 sum bits (LSB first).
- `build_carry_lookahead_adder(n_bits: int) -> BooleanCircuit` — Build an n-bit hierarchical Carry-Lookahead Adder (4-bit Kogge/CLA groups)
- `encode_miter_tseitin_cnf(ckt_a: BooleanCircuit, ckt_b: BooleanCircuit) -> tuple[int, list[tuple[int, ...]], list[int]]` — Encode the combinational miter `exists x : ckt_a(x) != ckt_b(x)` into equisatisfiable CNF.
- `dpll_solve_cnf(num_vars: int, clauses: list[tuple[int, ...]], *, max_decisions: int=200000) -> tuple[Verdict, dict[int, bool] | None, dict[str, int]]` — Deterministic iterative DPLL SAT solver with unit propagation and Jeroslow-Wang branching.
- `verify_boolean_circuit_equivalence(ckt_a: BooleanCircuit, ckt_b: BooleanCircuit, *, max_decisions: int=200000) -> EquivalenceVerdict` — Solve `exists x in {0,1}^n : ckt_a(x) != ckt_b(x)` via Tseitin CNF + DPLL.

### llmopt/intmath.py
The certified integer core of the deterministic-birth program.

- `rdiv(x, d)` — Round-half-away integer division, exact + deterministic.
- `int_mm(a, w)` — [..., K] x [N, K] -> [..., N], exact int64 (order-free sum).
- `isqrt_newton(x, iters=40)` — Exact elementwise floor-sqrt for all non-negative int64 tensors
- `mean_square_q32(x, dim, q=Q, eps32=EPS32)` — Mean square in Q16-squared units without false int64 overflow.
- `rms_isqrt_q16(x, dim, q=Q, eps32=EPS32)` — Q16 magnitude for integer RMSNorm, exact floor square root.
- `build_silu_tables()` — Shipped-bytes doctrine: build ONCE on cpu, pin the shas.
- `build_exp_table()` — exp on [-TSE, 0] in Q units, values at Q scale.
- `table_sha(t)`
- `lut(t, xq, hi_pos)` — Table lookup with per-table saturation: beyond +TS the value
- `class IntAdamW` (step)

### llmopt/reproduce.py
One-command reproduction of pinned llmopt results.

- `class ReproduceInputError`
- `class PinSchemaError`
- `_require_file(path, what: str, expected_rel: str)`
- `_load_pins() -> dict`
- `_arm_env(arm: str, pin: dict) -> dict[str, str]` — Resolve the pin schema plus its declared gravmoe cell contract.
- `available() -> dict[str, dict]`
- `_runner_env(spec: dict, base: dict[str, str] | None=None) -> dict[str, str]` — Remove ambient experiment knobs before applying the pinned contract.
- `reproduce(name: str) -> int`
- `main(argv: list[str] | None=None) -> int`

### llmopt/rootsum_lean.py
Formal Lean 4 polynomial-ring and companion-matrix trace certificates (`0` `sorry`) for Lazard-Rioboo-Trager algebraic `RootSum` antiderivatives produced by `axiom`.

- `_q_trim(p: list[Fraction]) -> list[Fraction]`
- `_q_add(a: list[Fraction], b: list[Fraction]) -> list[Fraction]`
- `_q_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]`
- `_q_scale(s: Fraction, a: list[Fraction]) -> list[Fraction]`
- `_q_mul(a: list[Fraction], b: list[Fraction]) -> list[Fraction]`
- `_q_deriv(a: list[Fraction]) -> list[Fraction]`
- `_q_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]`
- `_q_xgcd(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction], list[Fraction]]` — Extended Euclidean algorithm in Q[t]: returns `(g_monic, u, v)` with `u*a + v*b == g_monic`.
- `_q_gcd(a: list[Fraction], b: list[Fraction]) -> list[Fraction]`
- `_clear_poly_to_z(p: list[Fraction]) -> tuple[list[int], int]` — Return `(p_int, scale_den > 0)` such that `p_int[i] == scale_den * p[i]` in Z and gcd of `p_int` is 1 (if nonzero).
- `class RatFnX` (zero, one, from_q, make, is_zero, inv, deriv_x)
- `_rx_trim(p: list[RatFnX]) -> list[RatFnX]`
- `_rx_add(a: list[RatFnX], b: list[RatFnX]) -> list[RatFnX]`
- `_rx_sub(a: list[RatFnX], b: list[RatFnX]) -> list[RatFnX]`
- `_rx_mul(a: list[RatFnX], b: list[RatFnX]) -> list[RatFnX]`
- `_rx_divmod(a: list[RatFnX], b: list[RatFnX]) -> tuple[list[RatFnX], list[RatFnX]]`
- `_rx_xgcd(a: list[RatFnX], b: list[RatFnX]) -> tuple[list[RatFnX], list[RatFnX], list[RatFnX]]`
- `class RootSumTermSpec`
- `_eval_ast_ratfn_x(node: ast.AST, var_x: str='x') -> RatFnX`
- `_eval_ast_bivar_poly_qxt(node: ast.AST, var_x: str, var_t: str) -> list[list[Fraction]]` — Parse polynomial in Q[x][t] (allowing rational scalar divisions, no x or t in denominators).
- `_bivar_q_trim(p: list[list[Fraction]]) -> list[list[Fraction]]`
- `_bivar_q_add(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]`
- `_bivar_q_mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]`
- `parse_antiderivative_structure(anti_str: str, var_x: str='x') -> tuple[RatFnX, list[RootSumTermSpec]]` — Decompose an `axiom` antiderivative string into:
- `lean_rootsum_trace_prelude() -> str` — Self-contained Lean 4 prelude (`0` `sorry`) defining formal integer polynomial rings
- `_fmt_poly_z(p: list[int]) -> str`
- `_fmt_bivar_z(biv: list[list[int]]) -> str`
- `_fmt_real_poly(p: list[int], var: str='x') -> str`
- `class LeanRootSumCertificate`
- `build_rootsum_lean_certificate(integrand_str: str, antiderivative_str: str, theorem_name: str, var_x: str='x') -> LeanRootSumCertificate` — Construct an assumption-transparent, zero-`sorry`, zero-`native_decide` Lean 4 certificate

### llmopt/runlog.py
llmopt.runlog — standard run logging with honest wallclock.

- `class ElapsedFormatter` (format)
- `get_logger(name='llmopt', level=None, stream=None, fmt=DEFAULT_FMT)` — Idempotent: repeated calls return the same configured logger.
- `timed(label, log=None, level=logging.INFO)` — Context manager: logs '<label> done in <t>s' on exit,

### llmopt/window_artifact.py
Validation and decoding for committed gravmoe training windows.

- `load_contiguous_windows(windows_path: Path, contract_path: Path, sequence_length: int) -> list[list[int]]` — Load ``tok[T] ++ tgt[T]`` records as contiguous ``T+1`` rows.

## llmopt/lab/

### llmopt/lab/__init__.py
llmopt.lab — permanent instruments, adopted from the scripts that proved them (spec 2026-08-05-llmopt-lab-extraction.md; CODEMAP is the move gate). Since Phase 3 (2026-08-12) these are the CANONICAL bodies: the originating scripts are re-export shims (line-count-preserving where RESULTS line-cites them), and behavior is pinned by booked-number batteries (tests/test_lab_*_battery*, test_gate_battery, test_lab_adoption). New code imports from here.


### llmopt/lab/anatomy.py
Moved to llmopt.figures.anatomy (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/catalog.py
catalog.py — model-checkpoint catalog rows (logs-doctrine EXHAUST).

- `read_arch(path: str)` — House-format arch from state-dict shapes; None otherwise.
- `parent_ids(name: str, siblings) -> list` — Filename-lineage parents (basenames) present in `siblings`.
- `scan_checkpoint(path: str, repo_root: str, cited_names, siblings=None, want_sha: bool=True, want_arch: bool=True) -> dict`

### llmopt/lab/claimlint.py
Claim linter: prose verdict language checked against machine objects.

- `class Finding`
- `_deny_rules() -> list[dict]`
- `lint_text(text: str, outcomes: list | None=None) -> list[Finding]` — Lint prose. `outcomes` is an optional list of BarOutcome from

### llmopt/lab/config.py
lab.config — typed env-var config for arm drivers (spec 2026-08-05-llmopt-lab-extraction module 2). Kills the typo-takes-default class: 237 bare os.environ.get sites across 65+ scratch files meant a misspelled knob silently ran the WRONG EXPERIMENT with a clean exit. Here the contract is loud both ways:

- `class ConfigError`
- `_cast(name: str, raw: str, typ) -> object`
- `class LabConfig` (from_env, echo)

### llmopt/lab/figstyle.py
Moved to llmopt.figures.figstyle (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/figsvg.py
Moved to llmopt.figures.figsvg (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/figures.py
Moved to llmopt.figures.figures (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/gate.py
lab.gate — the standard 120 gate. CANONICAL BODY since 2026-08-12 (Phase 3 module 5): scripts/step_grpo_micro.py re-exports sample_wave_lp and gate_eval from here via a LINE-COUNT-PRESERVING shim (RESULTS cites lines 65 and 184 inside the original bodies, so the shim keeps those line numbers and quotes the cited fragments in place). Behavior is pinned by tests/test_gate_battery.py (the booked SOFT-PROMPT-1-SAMPLER replay + gate problem-grid pins) and tests/test_lab_adoption.py (shim-binds + lineage-constant + line anchors).

- `class GateSpec`
- `apply_spec(spec: GateSpec) -> None` — Point the module constants at a lineage. Single-threaded use.
- `sample_wave_lp(model, tok, prompt_ids, seeds, dev, max_new=120)` — KV-cached (2026-07-22): token-identical to the eager
- `gate_eval(model, tok, dev, n=None)` — Honest chain gate. n<GATE_N = cheap proxy tier (same seeds,
- `gate_checkpoint(ckpt: str, d: int, layers: int, ffn: int, heads: int, label: str, device: str | None=None, spec: GateSpec | None=None)` — The scratch/gate_ckpt.py behavior as a callable: load a house

### llmopt/lab/gen.py
lab.gen — fork-isolated problem generation. CANONICAL BODY since 2026-08-12 (Phase 3 module 4); scripts/bench_step_tokens.py is a re-export shim for _gen_isolated. Originally adopted verbatim from that script 2026-08-06. Behavior pinned by tests/test_lab_adoption.py (shim identity) and the string-seed pin grid in tests/test_lab_verify_gen_battery.py.

- `_gen_isolated(level: int, seed: int, wall: int=45)`

### llmopt/lab/hash.py
lab.hash — ONE digest semantics for the lab package (grok-seat cross-check adoption, 2026-08-11: three helpers with three semantics landed in one night — catalog 8MiB-chunk file sha, merge 1MiB-chunk file sha, runfiles short git sha WITHOUT a cwd anchor, which reports whatever repo the CALLER happens to be standing in).

- `sha256_file(path: str | Path, chunk: int=CHUNK) -> str` — Streaming file sha256, hex. Chunk size never changes the digest.
- `git_sha(short: bool=False) -> str` — HEAD of THIS repo (anchored to this file, never the caller's
- `class PinMismatch`
- `sha256_array_payload(path: str | Path, rows_per_chunk: int | None=None) -> str` — ARRAY PAYLOAD digest of an .npy file: sha256 of the array's element
- `pinned_file_check(path: str | Path, pinned_file_sha256: str, pinned_size_bytes: int | None=None) -> dict` — FILE-digest check of a pinned file. Every field names its kind:
- `pinned_array_payload_check(path: str | Path, pinned_array_payload_sha256: str) -> dict` — ARRAY-PAYLOAD-digest check of a pinned .npy array: array_payload_sha256
- `require_pinned_file(path: str | Path, pinned_file_sha256: str, pinned_size_bytes: int | None=None) -> dict` — pinned_file_check that REFUSES (PinMismatch) unless ok: the fresh

### llmopt/lab/jsonl.py
lab.jsonl — one jsonl read/write semantics (grok-seat cross-check adoption, 2026-08-11: 40+ hand-rolled open/loads loops across scripts/ and scratch/, each with its own blank-line, encoding, and partial-write behavior).

- `read_jsonl(path: str | Path)` — List of rows. Blank lines skipped; malformed rows raise with
- `write_jsonl(path: str | Path, rows) -> None` — Atomic full-file write (tmp+rename, same directory).
- `append_jsonl(path: str | Path, row) -> None` — One row, appended and flushed — the streaming shape for

### llmopt/lab/keepsets.py
lab.keepsets — keep-set / coalition algebra. CANONICAL BODY since 2026-08-12 (Phase 3 module 1); scratch/gt2_jaccard.py is a re-export shim over these symbols and keeps only its CLI. Originally adopted verbatim from that file 2026-08-06. Guarded by tests/test_lab_keepsets.py (shim identity + synthetic battery + full acceptance against the booked stats and the byte-frozen checkpoints/gt2_*_arm0_decode.json dumps).

- `_frac(frac=None)`
- `_flag(name, default, value=None)`
- `decode_counts(path, pred=lambda r: True, gate_only=None, drop_tail=None)` — DROP_TAIL=1 (default) drops the FIRST decode-phase row per
- `keep(counts, n=128, top_k=8, frac=None)`
- `jmean(ka, kb)`
- `coverage(demand, kp)` — Count-weighted fraction of `demand` routed inside keep-set kp.

### llmopt/lab/lake.py
Moved to llmopt.runs.lake (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/layer_restore.py
Pure-numpy helpers of a layer-restoration study on the Qwen3.5 arm C tower (scratch/qwen_layer_restore.py, QWEN-LAYER-RESTORE-0).

- `_layer_of(name: str)`
- `layer_tensor_map(weight_map: dict, layer: int) -> dict` — {tensor name: shard file} for exactly the given decoder layer.
- `shard_coverage(weight_map: dict) -> dict` — {shard: {"complete": [layers whose every tensor is in this shard],
- `sanitize_vendor_tensor(name: str, arr: np.ndarray) -> np.ndarray` — The conventions mlx-lm's Qwen3.5 sanitizer applies to vendor
- `mlx_param_path(name: str) -> str` — Vendor tensor name -> the mlx-lm Model parameter path (the tower's
- `boundary_stats(a, b) -> dict` — Difference statistics of two [n, d] activation matrices (a is the
- `rel_frobenius(a, b) -> float`
- `causal_additive_mask(n: int) -> np.ndarray`

### llmopt/lab/locator.py
lab.locator — logical artifact locators instead of machine-local paths.

- `_worktrees(cwd: Path | None=None) -> list[Path]`
- `worktree(role: str, cwd: Path | None=None) -> Path` — Resolve a role to a directory (environment first, then git, then the axiom sibling rule).
- `_check_relative(relative_path: str) -> str` — Fail closed: a locator names an artifact by a plain repo-relative path.
- `locator(role: str, relative_path: str, commit: str | None=None, digest: str | None=None) -> dict` — The tracked form of an artifact reference (fail-closed on the path form).
- `resolve(loc: dict | str, cwd: Path | None=None) -> Path` — A locator dict (or a plain repo-relative string, role main) to a runtime path.
- `repo_relative(path: str | Path, role: str='main', cwd: Path | None=None) -> str` — A runtime path expressed relative to a role's root (for receipts that must
- `role_of(path: str | Path, cwd: Path | None=None) -> str | None` — Which known role's root contains the path, if any.

### llmopt/lab/logit_stats.py
Per-position and paired statistics for a head-substitution study.

- `log_softmax64(z) -> np.ndarray`
- `position_stats(z_cand, z_teacher, teacher_token: int, top_ids, k_top: int=8) -> dict`
- `slope_on_teacher(z_cand_top, z_teacher_top) -> float`
- `paired_counts(agree_a, agree_b) -> dict`
- `_binom_two_sided(k: int, n: int) -> float` — Exact two-sided sign-test p-value: P(X <= min(k, n-k)) + P(X >= max(k, n-k)) under X ~ Bin(n, 1/2).
- `block_deltas(agree_a, agree_b, blocks) -> dict`
- `block_bootstrap_delta_points(agree_a, agree_b, blocks, n_boot: int=10000, seed: int=0) -> dict` — Percentile bootstrap of the paired agreement delta (points of the
- `bf16_bits_to_f32(u16) -> np.ndarray`
- `f32_to_bf16_bits(x, chunk: int=1 << 24) -> np.ndarray` — Round to nearest even in the bf16 grid; NaN payloads keep the quiet
- `round_to_bf16(x) -> np.ndarray`
- `safetensors_header(path)` — (header dict, byte offset of the data section).
- `read_bf16_bits(path, name: str, expect_shape=None) -> np.ndarray` — The named BF16 tensor of a safetensors file as its raw uint16 bits,
- `read_bf16_tensor(path, name: str, expect_shape=None) -> np.ndarray` — The named BF16 tensor as float32 (an exact widening).
- `s16_row_slice_payload(buf: bytes, shape, r0: int, r1: int) -> bytes` — The S16 payload of rows [r0, r1) of a [R, C] matrix, in the same

### llmopt/lab/merge.py
Merge API over house .pt state dicts — average / task_vector / shell_graft.

- `_sha256(path: str) -> str`
- `_git_sha() -> str`
- `_load(path: str)`
- `_check_out(out: str, *inputs: str) -> None`
- `_check_match(a: dict, b: dict, la: str, lb: str) -> None`
- `_row(op: str, out: str, inputs: list[str], alpha, arch=None, label=None) -> dict`
- `is_ternary_lattice(sd: dict, min_numel: int=16) -> bool` — True if any 2D weight looks absmean-lattice / ternary-quantized:
- `average(a: str, b: str, out: str, alpha: float=0.5, *, shared_lineage: bool=False, arch: dict | None=None, label: str | None=None) -> dict` — out = (1-alpha)*a + alpha*b. REFUSES unless the caller asserts
- `task_vector(base: str, a: str, b: str, out: str, alpha: float=1.0, *, arch: dict | None=None, label: str | None=None) -> dict` — out = base + alpha*((a-base) + (b-base)). PROBE-GRADE: no booked
- `shell_graft(small: str, large_arch: dict, out: str, *, seed: int=6, arch: dict | None=None, label: str | None=None) -> dict` — Grow `small` into large_arch's FFN shells function-preservingly.
- `gate_cmd(row: dict, device: str) -> str` — Return (never run) the shell command for the standing 120-problem

### llmopt/lab/metrics.py
Typed metrics: a number that knows what population it describes.

- `class MetricContractError`
- `class Metric` (relative_to)
- `class DescriptiveContrast`
- `cross_population_difference(a: Metric, b: Metric, purpose: str) -> DescriptiveContrast` — Difference two metrics ACROSS populations, descriptively.
- `_finite_real(x, what: str) -> float` — A finite int or float; bool, None, str, NaN and inf are refused.
- `adjudicate(observed, bar_value: float, direction: str='below', required_population: str | None=None, fence: float | None=None) -> str` — FIRE / NO-FIRE / UNRESOLVED for a registered bar. Refuses non-evidence.

### llmopt/lab/oracle.py
lab.oracle — the boxed oracle, v3.2 lineage (spec 2026-08-05-llmopt-lab-extraction module 1). Parent side of the subprocess line-server in lab/oracle_worker.py; behavior ported line-for-line from scratch/moe_gt1_arm2.check_isolated (which stays frozen — booked verdicts cite it).

- `class CheckResult` (timed_out)
- `class Oracle` (check, close)

### llmopt/lab/oracle_worker.py
Standalone oracle worker for timeboxed p.check (MOE-GT-6 v3). CANONICAL BODY since 2026-08-12 (Phase 3 module 2); scratch/oracle_worker.py is a re-export shim kept as the by-path entry point. Originally adopted from that file. Behavior guarded by tests/test_lab_oracle.py (shim identity + typed failure paths).

- `main()`

### llmopt/lab/prereg.py
Machine-readable pre-registration: bars a program can adjudicate.

- `class PreregSchemaError`
- `class RegistrationMismatchError`
- `class ObservationsContractError`
- `_no_duplicate_keys(exc)`
- `registration_digest(doc: dict) -> str` — sha256 over the adjudicable content of a pre-reg: name,
- `class BarOutcome`
- `_require(cond: bool, msg: str) -> None`
- `_validate_fence(fence, where: str) -> None` — {"width": finite nonnegative real, "unit": non-empty str}.
- `_fence_width(obj: dict) -> float | None`
- `_fence_reason(observed: float, bar: float, fence: dict) -> str`
- `_measured(m: dict, where: str) -> float` — The measurement's value as a float, refusing anything that is
- `validate(doc: dict) -> dict` — Validate a pre-reg document; returns it unchanged on success.
- `verify_operands(doc: dict, root: str | Path) -> None` — OPERAND-PROVIDER law, v1: every registered operand's provider
- `load(path: str | Path, operand_root: str | Path | None=None) -> dict` — Load + validate; when the document carries operands, also
- `load_observations(path: str | Path) -> dict` — Read an observations JSON file, refusing duplicate keys (the
- `unlocked_receipts(doc: dict, lock: dict) -> list[str]` — Receipt paths the pre-reg declares that docs/receipts.lock.json
- `check_observations(prereg: dict, obs: dict) -> None` — Observations-side contract: shape, registration identity,
- `adjudicate_refutation(prereg: dict, obs: dict, bar_outcomes: list | None=None) -> str | None` — Score the structured refutation clause, if the pre-reg has one.
- `adjudicate_prereg(prereg: dict, obs: dict) -> list[BarOutcome]` — Deterministic adjudication of every bar against observations.

### llmopt/lab/provenance.py
Start-state run provenance, captured at process ENTRY.

- `_root() -> str`
- `_git(*args: str) -> str`
- `artifact_identity(art_dir: str) -> dict` — Weight-artifact identity for a receipt: the RESOLVED absolute
- `start_provenance(critical_files, artifacts=None) -> dict` — Capture at process entry: short HEAD, the LITERAL
- `completion_commit() -> str` — Short HEAD at receipt-write time; recorded beside (never

### llmopt/lab/qartifact.py
WHOLE-0T artifact qualification as a LIBRARY, not a workflow.

- `class QualifyError`
- `_no_dup_pairs(pairs)`
- `_sha(path)`
- `verify_chain(art_dir: str, chain_path: str | None, allow_unchained: bool=False) -> dict` — Rung 0. Returns {'checked': n} or raises.
- `load_index(vendor_index: str) -> set`
- `estimate_runtime_peak(man: dict) -> int` — Shared cost model for the CPU reference runtime: compressed
- `available_memory() -> int | None`
- `resource_preflight(man: dict) -> dict`
- `qualify_artifact(art_dir: str, vendor_index: str, chain_path: str | None=None, allow_unchained: bool=False, preflight: bool=True) -> dict` — Full ladder; returns the manifest + a report dict. The ONLY
- `load_manifest_verified(art_dir: str, vendor_index: str, chain_path: str | None=None, **kw) -> dict`

### llmopt/lab/qbattery.py
The functional-quality battery for the local Qwen3.8-27B arm C (QWEN-INFERENCE-BASELINE-0): task generators (seeded, versioned), validators (programs, never a text match where several answers are right) and an isolated code runner. The frozen collection a run scores is scratch/evalsets/qwen_battery_v2.json, written from these generators (v1, the first freeze, is kept as a record of its three audit-found defects: a wrong expected answer, a non-integer percentage, a rounding tie); a run records the collection's sha256 and never edits it.

- `gen_arith(r: random.Random, n: int) -> list`
- `gen_json(r: random.Random, n: int) -> list`
- `gen_code(r: random.Random, n: int) -> list`
- `gen_instruct(r: random.Random, n: int) -> list`
- `gen_twoturn(r: random.Random, n: int) -> list`
- `gen_degen(r: random.Random, n: int) -> list`
- `build(seed: str=SEED) -> dict`
- `_last_int(text: str) -> Optional[int]`
- `_first_json(text: str)`
- `_code_block(text: str) -> Optional[str]`
- `check_arith(task, replies) -> tuple[bool, str]`
- `check_json(task, replies) -> tuple[bool, str]`
- `sandbox_available() -> bool`
- `run_code_sandboxed(code: str, tests: list, time_limit_s: int=10) -> dict` — Run the candidate code plus the tests in a deny-default macOS sandbox:
- `check_code(task, replies) -> tuple[Optional[bool], str]`
- `check_instruct(task, replies) -> tuple[bool, str]`
- `check_twoturn(task, replies) -> tuple[bool, str]`
- `check_degen(task, replies, results) -> tuple[bool, str]`
- `split_final(text: str) -> tuple` — (reasoning, final) at the LAST </think> of a thinking-mode reply;
- `format_ok(task: dict, final: str) -> Optional[bool]` — Output-format compliance of a final answer under the task's contract:
- `score_thinking(task: dict, replies: list, results: list) -> dict` — The frozen validators applied to the final answers of thinking-mode
- `score(task: dict, replies: list, results: list) -> dict`

### llmopt/lab/qbattery3.py
The v3 confirmation collection for QWEN-LOW-RELEASE-0: 60 fresh tasks whose families and prompt templates differ from the exposed v2 battery (llmopt.lab.qbattery, which keeps its own generators frozen). The kinds and validators are shared with v2 (qbattery.score dispatches by kind; the new instruction and termination checks are the v3 branches of check_instruct and check_degen); the task families are new:

- `gen_arith(r: random.Random, n: int) -> list`
- `gen_json(r: random.Random, n: int) -> list`
- `gen_code(r: random.Random, n: int) -> list`
- `gen_instruct(r: random.Random, n: int) -> list`
- `gen_twoturn(r: random.Random, n: int) -> list`
- `gen_degen(r: random.Random, n: int) -> list`
- `build(seed: str=SEED) -> dict`
- `overlap_report(v3: dict, v2: dict) -> dict` — Template-level and family-level overlap with v2, stated explicitly.

### llmopt/lab/qcodec.py
Canonical WHOLE-0T payload decoders (the one shared decode path).

- `expected_len(codec: str, shape) -> int`
- `dec_raw(buf: bytes, shape, dtype: str) -> np.ndarray`
- `_scales(buf: bytes, nb: int) -> np.ndarray`
- `_shape_contract(codec, shape)`
- `dec_w4(buf: bytes, shape) -> np.ndarray`
- `dec_s16(buf: bytes, shape) -> np.ndarray`
- `decode_entry(buf: bytes, entry: dict) -> np.ndarray` — Decode one manifest entry {codec, shape, dtype?}.

### llmopt/lab/qcodec_fast.py
Optimized WHOLE-0T decoders, parity-fixtured against qcodec.

- `class W4Rows` (rows)
- `class S16Rows` (rows)

### llmopt/lab/qcuda.py
CUDA decode primitives for the compressed-artifact tower.

- `class _NoTriton` (constexpr, jit)
- `class _NoTritonKernel`
- `require_triton() -> None` — Raise the clear error before doing any GPU work.
- `w4_decode_kernel(idx_ptr, cb_ptr, exp_ptr, out_ptr, n, BLK: tl.constexpr)`
- `s16_gemv_kernel(code_ptr, lv_ptr, exp_ptr, x_ptr, y_ptr, C, BLK_C: tl.constexpr)` — s16 fused GEMV: HIGH nibble = EVEN element (qcodec
- `w4_gemv_kernel(idx_ptr, cb_ptr, exp_ptr, x_ptr, y_ptr, C, BLK_C: tl.constexpr)` — One program per output row, fused decode+dot, fp32 acc.
- `class W4Gpu` (decode_rows, gemv)
- `class S16Gpu` (gemv)
- `class FusedW4Linear` (forward)

### llmopt/lab/qcuda_tower.py
Reusable CUDA tower: codec dispatch + FusedS16Linear + residency plan.

- `s16_decode_kernel(code_ptr, lv_ptr, exp_ptr, out_ptr, n, BLK: tl.constexpr)` — Row-decode for s16 payload slices: HIGH nibble = EVEN element
- `s16_decode_rows(pay: S16Gpu, lo: int, hi: int)` — Decode rows [lo, hi) of an S16Gpu payload to fp32 on device.
- `class FusedS16Linear` (forward)
- `route_codec(codec: str) -> str` — Total, fail-closed codec routing. 'excluded' tensors are not
- `runtime_bytes(entry: dict) -> int` — Bytes the SELECTED representation occupies at runtime (the
- `plan_residency(entries, free_bytes: int, reserve_frac: float=0.15)` — Sum planned runtime bytes over manifest entries and refuse if
- `expected_compressed(manifest: dict) -> dict` — Manifest keys that MUST run compressed: every 2D w4/s16 entry.
- `verify_routes(model, manifest: dict, name_fn=None, dedicated_routes=None) -> dict` — The executable invariant, as EXACT CONSERVATION (not merely
- `fused_module(entry: dict, buf: bytes)` — Materialize the fused module for a manifest entry (CUDA).

### llmopt/lab/qgdn.py
Explicit selection of the GatedDeltaNet recurrence implementation for the arm C Metal tower, with proof of dispatch in the receipt.

- `_modules()`
- `_file_sha(path: str) -> str`
- `check_vendor() -> dict` — Refuse unless the installed mlx-lm has the dispatch this module
- `class DispatchCount` (as_dict, assert_exclusive)
- `class recurrence_path` (receipt)
- `normalized_errors(a, b, rel_floor: float=0.001) -> dict` — Error of array ``a`` against reference ``b`` (numpy or mlx arrays),

### llmopt/lab/qmetal.py
Fused Metal decode-and-multiply for the frozen WHOLE-0T payloads (Apple silicon, mx.fast.metal_kernel). Companion of llmopt.lab.qcuda.

- `require_mlx() -> None`
- `gemm_scope_state()` — None outside any gemm_scope, else the innermost scope's value (in
- `gemm_scope(enabled: bool)` — Scope the decode-once GEMM dispatch to the calls made inside it.
- `_kernel(name: str, version: int)`
- `_decode_kernel(name: str)`
- `_check_shape(codec: str, shape, buf_len: int, version: int=None)`
- `class _Resident` (decode_f32, gemv, gemm, payload_bytes)
- `class W4Metal`
- `class S16Metal`
- `path_counts(residents) -> dict` — Summed per-path call counters of an iterable of residents (a run's
- `resident(buf: bytes, entry: dict)` — Build the resident form for a manifest entry of codec w4 or s16.

### llmopt/lab/qprefill.py
Chunked prefill for the fused-linear mlx-lm towers (adopted from scratch/qwen_metal_chunked.py and scratch/qwen_metal_prefill_head.py, OBSERVATIONS QWEN-METAL-CHUNKED-PREFILL-0 and QWEN-METAL-PREFILL-STUDY-0).

- `class ServingConfig`
- `configure_serving_memory(cfg: ServingConfig=ServingConfig()) -> int` — Apply cfg.cache_limit_bytes to the MLX allocator cache of this
- `memory_report() -> dict` — MLX's own accounting: active_bytes (arrays alive on the device),
- `_check_ids(ids) -> list`
- `cache_arrays(cache)` — Every array a cache list holds (for mx.eval and for comparison).
- `split_body_head(model)`
- `prefill_chunked(model, ids, cache, chunk: int=256, head: str='final', on_chunk=None, matmul='gemm')` — Prefill ids (a list of token ids, one unpadded prompt) into cache in
- `class _NoScope`

### llmopt/lab/qrope.py
RoPE value oracle — exact expectations, no thresholds.

- `expected_inv_freq(theta: float, dim: int) -> np.ndarray`
- `check_inv_freq(actual, theta: float, dim: int, rtol: float=1e-05) -> None`
- `check_cos_sin(cos, sin, theta: float, dim: int, positions=POSITIONS, rtol: float=0.0001) -> None` — cos/sin: [..., n_pos, dim] as emitted by the rotary module

### llmopt/lab/qscore.py
X/K scoring core for the Qwen artifact tree (lab adoption).

- `log_softmax(logits: np.ndarray) -> np.ndarray` — Row-wise log-softmax in fp64 with max subtraction (-METRIC 7).
- `mean_ce(logits: np.ndarray, ids, v_live: int) -> float` — Mean CE over logits[:-1] v ids[1:], live vocab. NaN/inf REFUSE.
- `mean_forward_kl(t_logits: np.ndarray, a_logits: np.ndarray, v_live: int) -> float` — Mean over positions of KL(teacher || arm), live vocab, on the
- `perturb_ulp(a_fp16: np.ndarray, up: bool) -> np.ndarray` — Move every fp16 value one ulp toward +/- inf (the registered
- `sensitivity_floor(fn, rec_fp16: np.ndarray) -> float` — max |fn(perturbed) - fn(record)| over the +-1ulp perturbations.
- `margin_bin(m: float)`
- `teacher_margins_top1(t_logits_fp16: np.ndarray, v_live: int)` — Teacher top1 ids and (top1-top2) logit margins, fp32 upcast,
- `flip_table(t_top1, margins, a_top1)` — Per-margin-bin flip counts: [n_positions, n_flips] per bin.
- `sha_arr(a: np.ndarray) -> str`
- `fsha(p: str) -> str`
- `teacher_receipt_block(man_t: dict, teacher_dir: str) -> dict` — Teacher provenance block for a scorer receipt, with the renamed

### llmopt/lab/qserve.py
Local inference for the qualified Qwen3.8-27B arm C (QWEN-INFERENCE- BASELINE-0): a library entry point that loads the frozen artifact under its digest chain, serves greedy generation on the qualified Metal path (generation 5 kernels, chunk-256 GEMM prefill with the final-position head, fused cached decode, the explicit 2 GiB allocator-cache limit) and keeps exact token accounting across turns.

- `class InputError`
- `class ContextLimitError`
- `class GenerationResult`
- `cache_offset(cache) -> Optional[int]` — The token offset the KV cache objects report (every KV layer must
- `split_thinking(text: str) -> tuple` — (reasoning_content, content): the pinned template renders a past
- `_check_ids(ids) -> list`
- `class Engine` (select_recurrence, render_chat, generate_ids, chat)
- `class Session` (reset, ask)

### llmopt/lab/qtower.py
The qualified arm C Metal tower, ADOPTED verbatim from scratch/qwen_metal_qual.py (build_metal_model, fsha, NORM_SHIFT_SUFFIXES; the construction of scratch/qwen_metal_tower.py frozen as the QWEN-METAL-TOWER-0 record and qualified in OBSERVATION QWEN-METAL-QUAL-0): the mlx-lm qwen3_5 architecture with the fused W4/S16 linears (llmopt.lab.qmetal) in place of every quantised nn.Linear, raw tensors with the sanitizer conventions (the +1 norm shift, the conv1d axis), the host-decoded embedding, and the exact HF l2norm on the DeltaNet q and k installed by rewriting mlx-lm's GatedDeltaNet.__call__ source under a guard that REFUSES if the vendor source changed. Nothing here changes numerical semantics; the scratch original stays in place as the frozen record and tests/test_qtower_adoption.py pins the two bodies equal.

- `fsha(p: str) -> str`
- `build_metal_model(art: str, vdir: str)` — Arm C through the mlx-lm Qwen3.5 architecture with fused linears.
- `selected_gdn_class()` — The SelectedGatedDeltaNet class (built once per process from the
- `_vendor_call_source(qwen3_5) -> str` — The GatedDeltaNet.__call__ body as written in the installed module
- `select_recurrence(module, path: str) -> dict` — Select the recurrence implementation for every GatedDeltaNet inside
- `recurrence_of(module) -> dict` — {"loop": n, "kernel": n, "unselected": n} over the GatedDeltaNet

### llmopt/lab/runfiles.py
Moved to llmopt.runs.runfiles (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/runlog.py
Moved to llmopt.runs.runlog (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/shards.py
Streamed big-model weights -> instruments -> lake, as one call each.

- `dequant(packed, scale)` — MXFP4-pack -> (codes2x int64 [out,in], exps int64 [out,groups],
- `v4flash_manifest(cache: str=V4FLASH_CACHE) -> dict` — The cached safetensors index: tensor name ->
- `_cached_bin(cache: str, name: str) -> np.ndarray`
- `list_v4flash_experts(cache: str=V4FLASH_CACHE, proj: str='w1') -> list[tuple[int, int]]` — (layer, expert) pairs whose packed weight AND scale for `proj`
- `v4flash_expert(layer: int, expert: int, proj: str='w1', cache: str=V4FLASH_CACHE)` — One routed expert's projection, exactly dequantized to a
- `iter_v4flash_experts(sample: int | None=None, seed: int=0, proj: str='w1', cache: str=V4FLASH_CACHE)` — Yield ("L<l>E<e>", W fp32) one expert at a time — stream,
- `weigh(W, source: str, model: str='', proj: str='') -> dict` — Run the desk instruments on one weight matrix. Returns a flat

### llmopt/lab/spec_reference.py
Reference definitions for greedy speculative decoding and the quantities the E0 census reports. Pure Python and numpy; no model, no device.

- `greedy(T: Callable[[list], object], prompt: Sequence, n: int, eos=None) -> list` — n tokens of plain greedy decoding under the deterministic next-token
- `greedy_speculative(T: Callable[[list], object], propose: Callable[[list, int], list], prompt: Sequence, n: int, k: int, eos=None)` — Greedy speculative decoding: the proposer offers up to k tokens, the
- `emitted_from_tail(tail: Sequence[float]) -> float` — E[emitted] = sum_{j=0}^{k} P(A >= j), where tail[j] = P(A >= j) and
- `geometric_emitted(alpha: float, k: int) -> float` — (1 - alpha^(k+1)) / (1 - alpha): expected emitted tokens per block
- `speedup(alpha: float, k: int, c_draft: float, c_verify: float, c_teacher: float=1.0) -> float` — Throughput ratio of speculative over plain decoding under the
- `replay_blocks(teacher_argmax: Sequence, draft_argmax: Sequence, k: int) -> dict` — Accepted-prefix replay over two argmax streams recorded at the SAME
- `replay_cost(replay: dict, c_draft: float, c_verify: Callable[[int], float], c_commit: float=0.0, c_rollback: float=0.0, c_overhead_per_block: float=0.0) -> dict` — Charge every component of a speculative round to the replay:
- `top1_and_margin(z: np.ndarray) -> tuple[int, float]` — (argmax index, top-1 minus top-2). First index wins ties, matching
- `shift_aligned_sup_error(z: np.ndarray, zp: np.ndarray) -> float` — min over c of max_j |z_j + c - z'_j| = (max(d) - min(d)) / 2 with
- `worst_case_perturbation(z: np.ndarray, eps: float) -> np.ndarray` — The tightness construction: lower the argmax by eps and raise the
- `softmax(z: np.ndarray) -> np.ndarray`
- `probability_margin(p: np.ndarray) -> float` — p_max minus the second largest probability (mu in the flip lemma).
- `greedy_accept(p: np.ndarray, q: np.ndarray) -> bool` — Greedy law: accept iff the draft argmax equals the teacher argmax.
- `total_variation(p: np.ndarray, q: np.ndarray) -> float`
- `sampled_accept_prob(p: np.ndarray, q: np.ndarray) -> float` — Exact-sampling law (teacher p, draft q): acceptance probability is
- `kl(p: np.ndarray, q: np.ndarray) -> float` — Forward KL(p || q) in nats over the support of p.
- `position_stats(z_teacher: np.ndarray, z_draft: np.ndarray, teacher_token: int, topk: int=16) -> dict` — One census row for a teacher-greedy position: both logit vectors are
- `teacher_ambiguity(z_teacher_fp16: np.ndarray, recorded_token: int) -> dict` — Numerical register. The saved teacher logits are fp16 copies of the

### llmopt/lab/strict_json.py
Receipts that a strict JSON parser accepts.

- `strictify(obj)` — A copy of obj with non-finite floats as strings and numpy values as
- `dumps_strict(obj, indent=1) -> str`
- `write_strict(obj, path, indent=1, overwrite=False) -> None` — Write obj as strict JSON; refuses an existing path unless overwrite.

### llmopt/lab/traj.py
Moved to llmopt.runs.traj (Phase 5, 2026-08-12). This alias keeps old imports working with full fidelity (privates included).


### llmopt/lab/verify.py
lab.verify — the fast wave-verifier. CANONICAL BODY since 2026-08-12 (Phase 3 module 4); scripts/bench_verify_fast.py is a re-export shim that keeps only the parity bench. Originally adopted verbatim from that script 2026-08-06. Behavior pinned by tests/test_lab_adoption.py (shim identity + expected-verdict battery) and tests/test_lab_verify_gen_battery.py (booked Phase D 167/167 replay, RESULTS.md L2871).

- `_wave_worker(prev_s: str, cands: list[str], q) -> None` — One fork verifies a whole wave; verdicts streamed per candidate
- `verify_wave(prev_s: str, cands: list[str], wall: int=20) -> dict[str, tuple[bool, bool]]` — Levers 1+2: cache, then one streamed fork for the misses.

## llmopt/train/

### llmopt/train/__init__.py
llmopt.train — closed-system births, controlled diets, and comparable interventions.

- `__getattr__(name: str)`
- `__dir__() -> list[str]`

### llmopt/train/complex_ffn.py
Complex-valued SwiGLU-style FFN (modReLU + genuine complex multiply), promoted from scratch/complex_model.py.

- `class ComplexFFN` (forward)

### llmopt/train/fused_ce.py
Fused (chunked) cross-entropy for MLX — the Liger-style trick.

- `naive_ce(hidden: mx.array, weight: mx.array, targets: mx.array) -> mx.array` — Reference: full logits, mean CE over non-ignored targets.
- `_make_fused(c: int)`
- `fused_ce(hidden: mx.array, weight: mx.array, targets: mx.array, chunk: int=1024) -> mx.array` — Chunked CE: same value/grads as naive_ce, O(chunk*V)-class peak.

### llmopt/train/hebbian_moe.py
Hebbian-coupled MoE birth with a merge-free dense endpoint.

- `class HebbianCoupler` (observe, maybe_relax)
- `merge_experts(expert_params: list[list[torch.Tensor]]) -> list[torch.Tensor]` — Ship-time collapse: average E experts into one weight list.

### llmopt/train/lora.py
LoRA family: low-rank adapters on frozen linears, plus DoRA.

- `class LoRALinear` (forward, merge)
- `class DoRALinear` (forward)
- `apply_lora(model, target_names, *, r=8, alpha=16.0, cls=LoRALinear)` — Wrap every nn.Linear whose qualified name contains any of
- `trainable_fraction(model) -> float`

### llmopt/train/mathnative.py
Math-native micro-model: tokenizer + architecture (spec 2026-07-15-mathnative-micromodel). From-scratch decoder trained exclusively on closed-system chains — no pretraining, no habits.

- `class MathTokenizer` (encode, decode)
- `build_model(vocab_size: int, d: int=384, layers: int=8, heads: int=6, ffn: int=1536, ctx: int=512)` — Standard decoder: RMSNorm, RoPE, SwiGLU, untied head. ~19M.

### llmopt/train/packing.py
Sequence packing: fill fixed-length training rows with multiple documents instead of padding each to max length.

- `pack_greedy(lengths: Sequence[int], capacity: int) -> list[list[int]]` — First-fit-decreasing: returns bins of sequence indices.
- `pack_batch(seqs: Sequence[Sequence[int]], capacity: int, pad_id: int=0)` — Pack token sequences into rows. Returns dict of tensors:

### llmopt/train/population.py
Population LoRA for MLX: K adapters, ONE frozen base, one forward.

- `class PopLoRALinear`
- `apply_population_lora(model, k: int, *, r: int=16, alpha: float=32.0, targets=TARGETS) -> int` — Freeze the model, wrap every matching nn.Linear. Returns count.
- `population_loss(hidden: mx.array, head_weight: mx.array, targets: mx.array, k: int, chunk: int=1024) -> mx.array` — Sum of per-adapter mean CEs. hidden: (K*B, T, D) or (K*N, D);

### llmopt/train/preference.py
Preference-optimization losses: DPO, IPO, KTO, ORPO, SimPO, GRPO.

- `dpo_loss(pc, pr, rc, rr, *, beta: float=0.1)`
- `ipo_loss(pc, pr, rc, rr, *, beta: float=0.1)`
- `kto_loss(p, r, desirable, *, beta: float=0.1, kl_baseline=0.0)` — p, r: [n] policy/ref logprobs; desirable: [n] bool.
- `orpo_loss(pc, pr, chosen_ce, *, lam: float=0.5)` — chosen_ce: mean CE on chosen tokens (the SFT term). pc/pr are
- `simpo_loss(pc_norm, pr_norm, *, beta: float=2.0, gamma: float=1.0)` — pc_norm/pr_norm: length-normalized (per-token mean) logprobs.
- `grpo_advantages(rewards, group_ids)` — Z-score rewards within each prompt group (GRPO's critic-free
- `grpo_loss(logp_new, logp_old, advantages, *, clip: float=0.2, dual_clip: float=3.0)` — PPO-clip objective with group-relative advantages, per sequence.

### llmopt/train/ref_logprobs.py
Batch precompute and disk-cache reference (teacher) logprobs.

- `class RefLogprobs` (perplexity)
- `_cache_key(model_name: str, token_ids: Sequence[Sequence[int]], top_k: int) -> str`
- `precompute_ref_logprobs(model, token_ids: Sequence[Sequence[int]], *, model_name: str='', top_k: int=128, batch_size: int=8, cache_dir: str | Path | None=None, device: str | None=None) -> list[RefLogprobs]` — Run the reference model over all sequences, return per-sequence RefLogprobs.
- `kl_vs_ref(ref: RefLogprobs, new_logprobs) -> float` — Mean per-token KL(ref || new) estimated over ref's top-k support.
- `_save(path: Path, results: list[RefLogprobs], meta: dict) -> None`
- `_load(path: Path, n_seqs: int) -> list[RefLogprobs]`

### llmopt/train/task_vector.py
Task vectors from LoRA adapters: skill = weight delta, applied by arithmetic.

- `load_adapter(path: str | Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]` — Read the {module_path}.a / {module_path}.b flat dict saved by
- `apply_task_vector(model, adapter: dict, scale: float, *, r: int=16, alpha: float=32.0)` — Merge scale·(alpha/r)·B@A into each named Linear's weight.

## llmopt/search/

### llmopt/search/__init__.py
llmopt.search — symbolic derivation search and verified circuit reduction.

- `__getattr__(name: str)`
- `__dir__() -> list[str]`

### llmopt/search/axiom_oracle.py
Axiom oracle adapter — Phase A of the axiom backend (docs/superpowers/specs/2026-07-18-axiom-backend.md).

- `class AxiomOracle` (equivalent, stats)

### llmopt/search/axiom_slots.py
External-slot callbacks for axiom's hybrid engine config.

- `_heurisch_worker(node_s: str, q) -> None`
- `heurisch(node_sstr: str) -> list[str]`
- `_iv_atan(u, iv)` — Certified outward-rounded interval enclosure for strictly increasing atan(u) on R
- `_eval_iv_ast(expr, env, iv)` — Certified outward-rounded real interval evaluator over SymPy AST.
- `_equiv_worker(lhs: str, rhs: str, q) -> None`
- `equivalence(lhs_sstr: str, rhs_sstr: str) -> str`

### llmopt/search/benchkit.py
Shared bench harness helpers (spec 2026-08-12 §4.2), adopted verbatim from the six identical script copies (bench_control lineage for _root/_check; train_nnue/autopsy_int lineage for NnueEval + load_nnue). Divergent copies stay in place untouched: gen_proposer_data.py (_root without the int arm's simplify loop) and train_nnue.py (single-value _root).

- `_root(rng, level, kind)`
- `_check(kind, expr, truth)`
- `class NnueEval` (forward)
- `load_nnue(path: str)`

### llmopt/search/derivation.py
Derivation search: Stockfish-for-math foundations (roadmap #1).

- `class State` (key)
- `is_solved(state: State) -> bool`
- `hce(state: State) -> float` — Hand-crafted evaluation, v0. Lower is better.
- `_euler_rewrite(e: sp.Expr) -> sp.Expr` — The ceiling-mover (Artin's complex-numbers thread): rewrite trig
- `_subs_eval(e: sp.Expr) -> sp.Expr` — Back-substitute solved Subs carriers (from i_usub) — a visible ply.
- `_is_zero(d: sp.Expr, *, exact: bool=False) -> bool` — Bounded zero-test for edge verification.
- `verify_edge(parent: sp.Expr, child: sp.Expr, *, exact: bool=False) -> bool` — Oracle check: a legal move preserves the value. Integral edges
- `class _RuleTimeout`
- `_timeboxed(fn, *args, default)` — Run fn under a RULE_WALL timer, returning default on timeout or
- `successors(state: State, *, use_macros: bool=False, verify_p: float=1.0, only_rules: 'set[str] | None'=None, move_filter: 'Callable[[str], bool] | None'=None, exact: bool=False) -> Iterator[tuple[str, State]]` — Legal, non-identity, sympy-verified successor states. Rule moves
- `class SearchResult`
- `replay_verify(root: sp.Expr, history: tuple[str, ...], expected_expr: sp.Expr | None=None, *, exact: bool=True) -> bool` — Fully re-verify a winning path edge by edge (verify_p=1).
- `beam_search(expr: sp.Expr, *, width: int=8, max_plies: int=12, max_nodes: int | None=None, use_macros: bool=False, trace: list[State] | None=None, eval_fn: Callable[[State], float]=hce, proposer: Callable[[State, list[tuple[str, State]]], list[tuple[str, State]]] | None=None, propose_k: int | Callable[..., int] | None=None, verify_p: float=1.0, exact: bool=False, state_filter: 'Callable[[State], bool] | None'=None, select_fn: 'Callable[[list[State], int], list[State]] | None'=None, expand_rules: 'Callable[[State], set[str] | None] | None'=None, ply_hook: 'Callable[[int, list[State], int], bool] | None'=None) -> SearchResult` — Minimize hce over the rewrite tree. Returns the best solved

### llmopt/search/engine.py
The measured-best engines, as one import (integration of the 2026-07-06..08 racing results — see docs/RESULTS.md).

- `class SyndromePolicy` (load, proposer)
- `class MarkovPrior` (load, from_rows, proposer)
- `solve(expr: sp.Expr, *, budget: int=200, prior: MarkovPrior | None=None, llm_score_fn: Callable | None=None, use_macros: bool=True, magic: bool=True, ply_hook: Callable | None=None) -> SearchResult` — Solve with the measured-best configuration.

### llmopt/search/features.py
Structural features for the NNUE eval (spec: 2026-07-07-nnue-eval-design.md). Cheap, deterministic, pure — the NNUE lesson is cheap features + tiny net. State.plies is deliberately absent: probes restart fresh, so history cannot affect solvability and would leak the training label.

- `_depth(e: sp.Basic) -> int`
- `featurize(expr: sp.Expr) -> list[float]`

### llmopt/search/magic.py
The magic detector (RESULTS: 55v54 + replication, 71 certified cuts at int L4): Liouville/Risch as integration's Gottesman-Knill. sympy's risch_integrate PROVES integrands non-elementary in ~10ms on our death-state shapes; a state carrying a certified non-elementary Integral node is dead WITHIN THE ENGINE'S OPERATOR CLOSURE (no rule merges integral nodes, so split non-elementary siblings can never recombine — the mathematical loophole is closed by the move set). Pruning it is a theorem per cut: provably zero false positives.

- `_risch_dead(integrand: sp.Expr) -> bool`
- `is_dead(state: State) -> bool` — True iff the state contains a certified non-elementary

### llmopt/search/parallel.py
Problem-level parallelism for CPU benches (spec: 2026-07-07-engine-optimizations-design.md, O3).

- `default_jobs() -> int`
- `pmap(worker: Callable[[T], R], items: Sequence[T], jobs: int | None=None) -> list[R]` — Order-preserving parallel map. jobs=1 is a true serial bypass

### llmopt/search/proposer.py
Move proposer: a policy model in front of the classical searcher (spec: 2026-07-07-move-proposer-design.md). The searcher enumerates LEGAL moves; the model only ranks them — rank-not-generate keeps legality by construction. Ranking = likelihood of each numbered choice's answer tokens under the fine-tuned model.

- `build_prompt(state_str: str, labels: list[str]) -> str`
- `make_proposer(score_fn: ScoreFn)` — Wrap a scoring function into the beam_search proposer callable.
- `make_scoring_proposer(score_fn: ScoreFn)` — Like make_proposer, but returns (ranked_children, scores_desc)
- `entropy_k(k_min: int=1, k_max: int=6, temperature: float=1.0)` — Confidence-gated branching: peaked ranking -> deep (k_min);
- `hf_score_fn(model, tok, device: str) -> ScoreFn` — Score each candidate as the mean logprob of its answer tokens

### llmopt/search/rules.py
Primitive differentiation rewrite rules (HCE rung 1, spec 2026-07-06-hce-rung1-primitive-moves-design.md).

- `_unpack(node: sp.Derivative) -> tuple[sp.Expr, sp.Symbol] | None` — (f, x) for first-order single-variable Derivatives, else None.
- `d_const(node: sp.Derivative) -> list[sp.Expr]`
- `d_x(node: sp.Derivative) -> list[sp.Expr]`
- `d_sum(node: sp.Derivative) -> list[sp.Expr]`
- `d_product(node: sp.Derivative) -> list[sp.Expr]`
- `d_power(node: sp.Derivative) -> list[sp.Expr]`
- `d_chain_table(node: sp.Derivative) -> list[sp.Expr]`
- `d_quotient(node: sp.Derivative) -> list[sp.Expr]` — MACRO: textbook quotient rule. Redundant with d_product+d_power;
- `d_const_factor(node: sp.Derivative) -> list[sp.Expr]` — MACRO, data-certified: d_product -> d_const carries 14.8% of
- `_unpack_int(node: sp.Integral) -> tuple[sp.Expr, sp.Symbol] | None` — (f, x) for single-variable indefinite Integrals, else None.
- `i_const(node: sp.Integral) -> list[sp.Expr]`
- `i_inverse_trig(node: sp.Integral) -> list[sp.Expr]` — Inverse-trig antiderivatives (L5 autopsy 2026-07-09: the
- `_trace(msg: str) -> None`
- `i_sqrt_basis(node: sp.Integral) -> list[sp.Expr]` — sqrt-of-poly ansatz (L5 autopsy: root family 14/94 solved —
- `i_log_power(node: sp.Integral) -> list[sp.Expr]` — x**n * log(k*x)**m closed form (2026-07-09 frontier-gap autopsy:
- `i_transcend_div(node: sp.Integral) -> list[sp.Expr]` — Generator-shape splitter (2026-07-09 frontier-gap autopsy:
- `i_heurisch(node: sp.Integral) -> list[sp.Expr]` — sympy's integrator as a gated LEAF CLOSER (2026-07-11, Artin's
- `i_power(node: sp.Integral) -> list[sp.Expr]`
- `i_sum(node: sp.Integral) -> list[sp.Expr]`
- `i_const_factor(node: sp.Integral) -> list[sp.Expr]`
- `i_table(node: sp.Integral) -> list[sp.Expr]`
- `_usub_candidates(f: sp.Expr, x: sp.Symbol) -> list[sp.Expr]`
- `i_usub(node: sp.Integral) -> list[sp.Expr]` — u-substitution: if f == h(g)·g', rewrite to Subs(∫h(u)du, u, g).
- `i_parts(node: sp.Integral) -> list[sp.Expr]` — Integration by parts, stepwise: ∫u dv = u·∫dv − ∫(∫dv)·u'.
- `_unpack_lim(node: sp.Limit)` — (f, x, a, direction) for finite limits, else None.
- `l_direct(node: sp.Limit) -> list[sp.Expr]` — Continuity move: substitute when the value is finite/defined.
- `l_factor_cancel(node: sp.Limit) -> list[sp.Expr]` — 0/0 rational forms: cancel the common factor, emit a new Limit.
- `l_hopital(node: sp.Limit) -> list[sp.Expr]` — L'Hopital on 0/0: Limit(f/g) -> Limit(f'/g') with UNEVALUATED
- `i_apart(node: sp.Integral) -> list[sp.Expr]` — Partial fractions (ceiling-mover #2): rational integrands split
- `_linear_coeff(e: sp.Expr, x: sp.Symbol) -> sp.Expr | None` — Slope of e if e is linear in x (slope x-free), else None.
- `i_cyclic(node: sp.Integral) -> list[sp.Expr]` — Table macro (ceiling-mover #3): exp(ax+d)*sin/cos(bx+c) closed
- `i_unprod(node: sp.Integral) -> list[sp.Expr]` — Reverse product rule (ceiling-mover #4): sum integrands of the
- `i_ansatz_exp(node: sp.Integral) -> list[sp.Expr]` — Polynomial ansatz for P(x)·exp(w(x)) (ceiling-mover #4b): the
- `i_linear_basis(node: sp.Integral) -> list[sp.Expr]` — Bidirectional search v0, collapsed into linear algebra: d/dx is

### llmopt/search/zx_engine.py
T-count engine rung 1 (spec: 2026-07-08-tcount-engine-design.md): the derivation-engine chassis pointed at ZX diagrams.

- `tcount(g) -> int`
- `class ZXState` (key)
- `moves(state: ZXState, max_per_rule: int=8)` — (label, child) pairs. Each child is an independent graph copy.
- `_phase_teleport_macro(g) -> None` — Rung-5 winner as a macro move: teleport_reduce moves phases
- `macro_moves(state: ZXState)` — Whole-graph macro moves (the algebra-moves analog): pyzx's
- `zx_eval(state: ZXState) -> tuple`
- `best_first_zx(g0, budget: int=300, max_per_rule: int=8, edge_cap_factor: float=3.0)` — Minimize T-count by best-first over ZX rewrites. Returns the
- `verify_equal(c_or_g1, g2, qubits: int) -> bool` — Boundary oracle: exact tensor equality for small circuits.
