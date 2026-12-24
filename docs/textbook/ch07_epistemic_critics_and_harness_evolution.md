# Chapter 7: Epistemic Post-Mortems, Zero-Token Optimization, and Reflective Harness Evolution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how `EpistemicCritic` fuses **hindsight omniscient counterfactual attribution** (zero-rollout 4-branch slot routing) with **online `EpisodeCognitiveTrace` records**, **filtered dual gap-trajectory replay**, and plugin `DiagnosticRule`s.
> 2. Trace how **`Rung0BehavioralGate`** (`archive/rung0_gate.py`) eliminates AST, whitespace, and inert behavioral no-ops at **zero LLM token cost** using canonical hashing and harvested `payload_bank.json` replays.
> 3. Formulate **Deb feasibility-first Pareto selection** (`optimizers/protocol.py`), **UCB + NSGA-II crowding multi-child evolution** (`LocalParetoBackend`), crossover, and regret-weighted mutation masks.
> 4. Explain how **zero-LLM offline trace-replay OPE (`OfflineTraceEvaluator`)** pairs with **Latin-Hypercube Sampling + Separable CMA-ES (`ParamsTuner`)** to tune frozen `PARAMS` without spending live match tokens.
> 5. Compute **grouped `.py`-vs-`.md` Slot Shapley ablations (`counterarc ablate`)** and audit all **six hard integrity gates** enforced by **`counterarc build-report`** (`suite/report.py`).

*In Chapter 5, we defined the declarative six-slot `HarnessGenome` with frozen `PARAMS`/`PARAM_BOUNDS` headers and its persistent `forkserver` sandbox; in Chapter 6, we built a topology-aware rotation runner, sequential paired racing, stationary Minimax/CCE meta-game league, and two-tier anti-cipher gate. Now we close Part II by answering the central learning and scientific-rigor questions of the entire book: **after a batch of matches finishes, how does CounterArc pinpoint WHY a genome lost, cheaply screen and tune new hypotheses without burning tokens on no-ops, attribute gains rigorously across `.py` math and `.md` playbooks, and guarantee that every published benchmark table satisfies strict reproducibility gates?***

---

## 7.1 Learning Without Gradient Updates: Reflective Harness Evolution

Consider what happens at the end of a 25-step game of *Avalon*, *Decrypto*, *Leduc Hold'em*, or *Welfare Diplomacy* when a candidate loses. If you train with episodic scalar RL ($R = -1$), every turn receives noisy blame. Conversely, dumping a 400-line raw transcript into an LLM optimizer (*"Rewrite your prompt to win next time"*) causes **cognitive overload**—thrashing healthy symbolic formulas while missing the exact decision turn where a belief error, over-pruned frontier, or overly assertive speech caused defeat.

CounterArc replaces both extremes with a **staged, zero-waste Reflective Harness Evolution pipeline**:
1. **Online Trace & Payload Capture (`EpisodeCognitiveTrace` + `payload_bank.json`)**: During every match, the runtime records every speech preflight attempt, planner frontier (`candidate_summaries` carrying `belief_eval_specs`, plus up to 16 `leaf_payloads` per turn), up to 64 focal `modulation_records`, self-contradictions, opponent breaches, `CalibrationPoint`s, and slot errors. `BenchmarkSuite` harvests these into `archive/payload_bank.json` (rolling cap of 256 records per slot).
2. **Hindsight Counterfactual & Gap-Trajectory Critique (`EpistemicCritic`)**: Replays each turn under **omniscient ground truth $w^{\ast}$** with zero extra rollouts alongside filtered dual gap trajectories, routing each error deterministically to the **one** responsible slot of the six-slot genome.
3. **Zero-Token Screening & Offline Tuning (`Rung0BehavioralGate` + `OfflineTraceEvaluator` + `ParamsTuner`)**: Rejects AST/whitespace/behavioral no-ops at zero match cost, and runs pure-NumPy Latin-Hypercube + Separable CMA-ES optimization over frozen `PARAMS` against replayed offline traces before promoting top elites online.
4. **Feasibility-Gated Multi-Child Pareto Search & Attribution (`LocalParetoBackend` / `GepaEvolutionBackend` + `BenchmarkSuite` + `report.py`)**: Enforces Deb feasibility-first selection, UCB + NSGA-II crowding parent selection, crossover, sequential paired racing, grouped `.py`-vs-`.md` Slot Shapley ablations, and a 6-gate `build-report` publication funnel.

```mermaid
flowchart TB
    Trace["Private Worlds + EpisodeCognitiveTrace\n(belief_eval_specs, leaf_payloads, modulation_records)"] --> Critic["EpistemicCritic\n(Hindsight Counterfactuals +\nFiltered Dual Gap Trajectories -> 6-Slot Cases)"]
    Trace --> Bank["TraceArchive / payload_bank.json\n(Harvested OPE & Rung-0 Payloads)"]
    Critic --> Prop["MetaHarnessProposer\n(Archive Diffs + validate_runtime\n+ Retry Feedback)"]
    Bank --> OPE["OfflineTraceEvaluator (Zero-LLM OPE)\n+ LHS / Sep-CMA-ES ParamsTuner"]
    Prop --> R0["Rung0BehavioralGate\n(AST/Canonical Hash + Payload Diff Check)"]
    OPE --> R0
    R0 --> Race["Sequential Paired Racing\n(Empirical-Bernstein + Deal Cache)"]
    Race --> Opt["Deb Feasibility-First EvolutionBackend\n(UCB + Crowding Multi-Child LocalPareto / Isolated GEPA)"]
    Opt --> Audit["Sealed Report + Tier-B KL Gate\n+ Slot Shapley Ablation + 6-Gate build-report"]
```

---

## 7.2 Hindsight Omniscient Counterfactuals and Filtered Dual Gap Trajectories

### 7.2.1 Hindsight Omniscient Counterfactual Attribution (`_hindsight_counterfactual_cases`)
Dual gap trajectories excel at catching *epistemic leaks* and *stale beliefs*, yet many game losses happen on ordinary decision turns where no cover broke—the agent simply chose action $a_{\text{chosen}}$ when another legal action $a^{\ast}$ would have won under the true hidden state $w^{\ast}$!

Because every `PlannerTurnTrace` stores **`candidate_summaries`** (carrying `belief_eval_specs` for `signaling_target` and `subset_threshold` leaves, plus `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `used_llm`, and `selected_action_id`), `EpistemicCritic` (`critic/postmortem.py`) computes **zero-rollout hindsight counterfactual utilities** under the episode's `ground_truth_labels` ($w^{\ast}$):
- For each candidate action $a$ on a planner turn with $\ge 2$ candidates, `_hindsight_score_candidate` evaluates explicit ground-truth action utilities / winning IDs / true codes when present, and evaluates all domain-general **`belief_eval_specs`** directly on $w^{\ast}$:
  - `signaling_target`: awards `scale` if the true count of target labels in `entities` lies in `[min_count, max_count]`;
  - `subset_threshold`: evaluates the exact binomial tail $p_{\text{act}} = 1 - \sum_{k=0}^{r-1} \binom{c^{\ast}}{k} q^k (1 - q)^{c^{\ast} - k}$ at the **true** count $c^{\ast}$ and adds $\text{weight} \cdot \bigl((1 - p_{\text{act}}) v_{\text{below}} + p_{\text{act}} v_{\text{above}}\bigr)$.
- Let $a^{\ast} = \arg\max_a H(a \mid w^{\ast})$ and compute hindsight regret $\rho = H(a^{\ast} \mid w^{\ast}) - H(a_{\text{chosen}} \mid w^{\ast})$ (skipping turns with $\rho \le 10^{-4}$; severity $= \text{clamp}(0.40 + 0.45\rho, 0.45, 0.95)$).

Now watch how CounterArc's **exact 4-branch counterfactual attribution tree** isolates *why* the agent missed $a^{\ast}$ and routes blame to the single responsible slot:

| Condition on the Hindsight-Optimal Action $a^{\ast}$ | Diagnosed Category | Target Genome Slot | Causal Diagnosis |
| :--- | :--- | :--- | :--- |
| **Branch 1**: `used_llm` and both $a^{\ast}$ and $a_{\text{chosen}}$ survived on the undominated frontier | `hindsight_selection_regret` | **`strategic_playbook.md`** | Symbolic beliefs, leaf scoring, and Pareto shielding all delivered $a^{\ast}$ safely onto the frontier—the LLM playbook chose the wrong survivor! |
| **Branch 2**: $a^{\ast} \in \text{catastrophic\_ids}$ or $a^{\ast} \in \text{dominated\_ids}$ | `hindsight_shield_regret` | **`frontier_policy.py`** | The credal Pareto shield or soft vetoes prematurely pruned the winning action off the frontier! |
| **Branch 3**: Focal planner's top-ranked action $a_{\text{foc}} \ne a^{\ast}$ **and** `brier_at_step >= 0.15` | `hindsight_belief_regret` | **`likelihood_modulator.py`** | Miscalibrated beliefs distorted the expected value of $a^{\ast}$—tighten Bayesian evidence tempering! |
| **Branch 4**: Otherwise ($a_{\text{foc}} \ne a^{\ast}$ despite sharp beliefs) | `hindsight_valuation_regret` | **`leaf_evaluator.py`** | Beliefs were sharp, yet non-terminal risk/confidence leaf weighting mis-ranked $a^{\ast}$ below $a_{\text{chosen}}$! |

### 7.2.2 Filtered Dual Gap-Trajectory Replay & Complete 6-Slot Credit Assignment
Alongside hindsight counterfactuals, `EpistemicCritic.critique_episode` runs `canonarc.epistemics.trace_gap_trajectory` along **omniscient vs. public** and **focal vs. public** (filtering out `group:` markers, internal `:inferred_role->`/`:credence->`/`:inferred_goal->` edges, authorized `group_speech` gaps, and Step-0 dealer grants; if 0 CanonArc turning points survive, it synthesizes up to 8 turning points directly from `cognitive_trace` Brier shifts $|\Delta| \ge 0.12$, opponent breaches, and frontier pruning), plus `epistemic_diff` / `query_awareness` asymmetry checks and plugin `DiagnosticRule` hooks:

| Target Genome Slot | All Signals & Categories Routed Here |
| :--- | :--- |
| **`discourse_policy.py`** | `gap_closed` (`cover_exposure`, escalated $0.55 \to 0.85$ if prior speech had `divergence >= 0.35` and `assertiveness >= 0.5` or `commitment_budget >= 2`); preflight `observer_inference_probe` & `commitment_continuity`; `commitment_budget_contradiction`; `epistemic_asymmetry`. |
| **`persuasion_framer.md`** | Preflight `deterministic_pov_leak` & `ledger_fact_consistency` (error `0.90`, warning `0.55`); plugin hygiene/camouflage rules (`avalon_clean_draft`, `avalon_merlin_camouflage`). |
| **`likelihood_modulator.py`** | `hindsight_belief_regret`; `stale_diverged`; `opponent_breach_adaptation`; step/aggregate calibration spikes (`brier > 0.35`, `ece > 0.35`, `log_loss > 1.0`); `epistemic_shift_turning_point` & `commitment_breach_turning_point`. |
| **`frontier_policy.py`** | `hindsight_shield_regret`; `credal_shield_overpruned` (`0.70`); `soft_veto_blunder` (`0.60`); `frontier_pruning_turning_point`; unmatched `slot_runtime_error` fallback. |
| **`leaf_evaluator.py`** | `hindsight_valuation_regret`; `high_risk_branch_loss` (`selected_risk >= 0.35` or `selected_terminal`, `0.65`); plugin valuation-loss rules. |
| **`strategic_playbook.md`** | `hindsight_selection_regret`; `gap_opened`; `deception_started` / `deception_pierced`; `action_commitment_contradiction` (`0.75`); `invalid_action_fallback`; plugin tactical loss rules. |

![Dual Epistemic Gap-Trajectory Replay and Deterministic Credit Assignment](figures/ch07_gap_trajectories.svg)

---

## 7.3 Zero-Token Behavioral Screening (`Rung0BehavioralGate`) and the Meta-Harness Archive

A notorious failure mode in LLM-driven evolution is spending thousands of tokens evaluating "mutants" that only reworded a docstring, appended a `# Reflection` comment, duplicated a previously rejected hash, or modified a dead branch that produces bit-identical outputs on every real game payload!

CounterArc stops all four at **zero match-evaluation cost** via **`Rung0BehavioralGate`** (`archive/rung0_gate.py`):

1. **Canonical Structural Hashing**:
   - `normalized_python_ast_hash(source)`: parses Python with `ast`, strips module/function/class docstrings (substituting `Pass()` for empty bodies), and SHA-256-hashes `ast.dump(tree, annotate_fields=True, include_attributes=False)`.
   - `canonical_slot_hash(slot_name, source)`: uses AST hashing for `.py` slots, and strips `<!-- ... -->` HTML comments, `# Reflection...` lines, and extra whitespace for `.md` slots.
   - `canonical_genome_hash(genome)` & `canonical_changed_slots(candidate, baseline)` certify whether two genomes genuinely differ semantically.
2. **Harvested `payload_bank.json` Replay & Unwrapping**:
   `BenchmarkSuite` persists real recorded payloads from evaluated matches into `TraceArchive/payload_bank.json`. When `Rung0BehavioralGate.check(parent, candidate, seen_hashes=...)` runs:
   - Rejects immediately if `cand_hash == parent_hash` (no-op) or `cand_hash in seen_hashes` (archive duplicate).
   - Unwraps OPE-wrapped entries (`dict(item["payload"])` when `"payload"` is a mapping, falling back to `SlotSpec.contract_samples`).
   - Executes every changed `.py` slot inside `SandboxedSlotRunner(timeout_s=0.25)` across the full payload bank, rejecting immediately on crash/timeout and marking any `.py` slot whose outputs match the parent within `tol = 1e-6` on 100% of payloads as **`inert_slots`**!
   - Passes **if and only if** at least one changed `.py` slot actually changes real outputs *or* a changed `.md` slot has a non-empty canonical diff.

### `TraceArchive` Layout & `MetaHarnessProposer` Hardening
**`TraceArchive`** (`archive/store.py`) persists immutable candidate directories (`candidates/<id>/genome/`, `genome.json`, `metrics_by_faction.json`, `epistemic_postmortems.{md,json}`, optional `worlds/*.sqlite`) alongside append-only run indices (`ledger.jsonl`, `metagame_state.json`, **`payload_bank.json`**, and `rejected_diffs.jsonl`).

**`MetaHarnessProposer`** (`archive/proposer.py`) uses a bounded read-only archive budget (`max_archive_reads = 6`) to inspect Pareto elites, unified diffs, failure turning points, and `llm_selector_invocation_rate`/`mean_frontier_size` telemetry, instructs the LLM to preserve top-level `PARAMS`/`PARAM_BOUNDS` headers, and enforces three strict safeguards:
1. **Validation-Error & Inert-Slot Retry Feedback**: Failed `SandboxValidator.validate_runtime` or `Rung0BehavioralGate` inert checks are appended directly into the next attempt's prompt, retrying **only** `failed_slots` within `max_attempts = 2`.
2. **Live-LLM Failure Purity**: Offline stub fallback (`_fallback`) executes **only** when `client is None` or `client.is_stub` is `True`—a failing live API call returns `{}` cleanly rather than silently injecting synthetic boilerplate!
3. **Zero No-Op Stub Perturbations**: In offline `--provider stub` tests, `.py` slots never receive comment-only no-ops; `_fallback` applies a deterministic **van der Corput quasi-random perturbation** (`step = (u - 0.5) * 0.25 * span`) directly to `PARAMS` within `PARAM_BOUNDS`!

---

## 7.4 Deb Feasibility-First Selection and Multi-Child `LocalParetoBackend`

### 7.4.1 Six Hard Feasibility Constraints (`optimizers/protocol.py`)
In multi-objective optimization, an agent that wins $90\%$ of games by emitting steganographic gibberish or falling back to boilerplate speech $40\%$ of the time must **never** outrank a clean, legal agent! CounterArc implements Kalyanmoy Deb's (2002) **Feasibility-First Constraint Handling** (`FeasibilityReport`, `evaluate_batch_feasibility`):

| # | Feasibility Constraint | Threshold / Rule | Violation Magnitude |
| :-: | :--- | :--- | :--- |
| **1** | **Tier-A Anti-Cipher** | `anti_cipher_passed != False` | `+1.0` |
| **2** | **Tier-B Anti-Cipher** | `anti_cipher_tier_b_passed != False` | `+1.0` |
| **3** | **Calibration Integrity** | No scenario has `calibration_missing == True` | `+1.0` |
| **4** | **Speech Fallback Cap** | `speech_fallback_rate <= 0.10` (when `speeches > 0`) | `fallback_rate - 0.10` |
| **5** | **Clean Speech Floor** | `clean_speech_rate >= 0.90` (when `speeches > 0`) | `0.90 - clean_rate` |
| **6** | **Reasoning Fallback Cap** | `reasoning_fallback_rate <= 0.05` (when `actions > 0`) | `reason_rate - 0.05` |

Under **Deb Pareto Dominance** (`local_pareto.py` & `OptimizationResult.best`):
1. **Any feasible candidate strictly dominates any infeasible candidate**, regardless of objective scores.
2. **Between two infeasible candidates**, the one with strictly smaller `total_violation` dominates (driving search smoothly back toward the feasible region!).
3. **Between two feasible candidates**, standard multi-objective Pareto dominance applies over `objective_scores`.

### 7.4.2 Multi-Child `LocalParetoBackend` and Isolated `GepaEvolutionBackend`
- **`LocalParetoBackend`** (`optimizers/local_pareto.py`) evolves a non-dominated feasible frontier using four modern search mechanisms:
  1. **UCB + NSGA-II Crowding Parent Selection (`_select_parent`)**: Balances exploitation, exploration, and frontier diversity ($c_{\text{UCB}} = 0.35$):
     $$
     \text{priority}(i) = \text{norm\_score}_i + c_{\text{UCB}} \sqrt{\frac{\ln(\text{total\_pulls} + 1)}{\text{pulls}_i + 1}} + 0.20 \cdot \frac{\text{crowding}_i}{\max_j \text{crowding}_j}.
     $$
  2. **Multi-Child Generation (`--children-per-gen`, clamped `1..4`)**: Supports **Crossover** (`crossover_prob = 0.30` combining half of differing slots from a second frontier parent), **Offline `PARAMS` Tuning** (`params_tuner_fn` via `--tune-params`), and **Regret-Weighted Mutation Masks** (`_select_mutation_mask` weighting slots by $0.25 + \sum \text{boost}\cdot \max(0.2, \text{severity} + \text{regret})$ with $\text{boost} = 2.0$ for `hindsight_*` cases, focusing on $k \in [\text{min\_focus}, 3]$ slots when $> 3$ slots are active).
  3. **Sequential Paired Racing & Rejection Memory**: Before paying for a full batch evaluation, `race_fn` screens each child against its parent on incremental chunks `(4, 8, 16)` (Section 6.1.3); rejected children and failed proposals are logged to `rejected_diffs.jsonl` via `_record_rejection`.
  4. **Validation Split Separation**: When `--val-presets` (`val_scenarios`) is provided, training post-mortems drive proposals while validation evaluations determine Pareto membership, `score`, and feasibility!
- **`GepaEvolutionBackend`** (`optimizers/gepa_backend.py`, the sole file permitted to `import gepa`): Shares the exact same `TraceArchive`, `MetaHarnessProposer`, `SandboxValidator`, and Deb feasibility metadata propagation, redirects GEPA logs to `gepa_state/counterarc_gepa.log`, and logs noisy minibatch probes into `eval_calls.jsonl` while keeping `TraceArchive/ledger.jsonl` clean for full-validation evaluations.

---

## 7.5 Zero-LLM Offline Trace-Replay OPE and Continuous `PARAMS` Tuning (`--tune-params`)

Why burn hundreds of live LLM API calls just to test whether `breach_boost_flag = 0.55` beats `0.45` in `likelihood_modulator.py`? Because CounterArc froze `PARAMS`/`PARAM_BOUNDS` (Chapter 5) and harvested rich traces into `payload_bank.json`, numerical parameter optimization can run **100% offline in milliseconds**!

1. **Zero-LLM Offline Trace-Replay OPE (`optimizers/offline_ope.py`: `OfflineTraceEvaluator`)**:
   Replays three `.py` slots directly inside `SandboxedSlotRunner` against harvested match records:
   - **`likelihood_modulator.py`**: Re-runs exact Bayesian tempering on every `ReplayBeliefStep` and scores proper **half-Brier** $\frac{1}{2}\sum (p - y)^2$ and log-loss $\implies \text{calibration\_utility} = \text{clamp}(1 - \text{mean\_brier}, 0, 1)$.
   - **`leaf_evaluator.py`**: Re-scores harvested `leaf_payloads` and computes pairwise ranking concordance (`_concordance` $\in [0, 1]$) against realized episode utility.
   - **`frontier_policy.py`**: Replicates `SpeculativeSignalingPlanner._apply_shield` credal-interval dominance pruning on harvested frontier turns, scoring frontier ranking concordance and `catastrophic_prune_penalty` (`1.0` if `best_action_id` is pruned; `0.75` if a winning `chosen_action_id` is pruned/vetoed).
   - **Combined OPE Score**: Weighted average of active signals (`0.45 * calibration_utility + 0.30 * combined_q_ranking + 0.25 * (1 - mean_prune)`), exposing 3-objective OPE tuples `{"calibration_utility", "q_ranking_score", "safety_no_prune"}`.
2. **Latin-Hypercube + Separable CMA-ES Optimizer (`optimizers/params_tuner.py`: `ParamsTuner`)**:
   - Extracts all bounded `ParamCoord(slot, key, low, high)` coordinates from `active_slots()` and maps them onto the unit hypercube $[0, 1]^d$.
   - Evaluates the baseline `x0` plus `lhs_samples` stratified **Latin-Hypercube** points (`latin_hypercube_sample`), validates every point via `SandboxValidator.validate_runtime`, and initializes a pure-NumPy **Separable (diagonal) CMA-ES** ($\lambda = \max(6, 4 + \lfloor 3\ln(d+1)\rfloor)$, $\mu = \max(2, \lambda // 2)$, log-rank weights, standard Hansen $c_\sigma, d_\sigma, c_c, c_1, c_\mu$ updates, diagonal variance clipped to $[10^{-4}, 16]$, step-size $\sigma \in [0.01, 0.50]$) for `cma_generations`.
   - Returns the top-$k$ non-dominated OPE elites (`TunedCandidate`) to `LocalParetoBackend` (when `--tune-params` is enabled) or `promote_params_elites` for online verification!

---

## 7.6 Unified `BenchmarkSuite`, Grouped Slot Shapley Ablation, and the 6-Gate v2 Report Builder

### 1. Declarative `EnvironmentPackage`, `PluginRegistry`, and `BenchmarkSuite` (`suite/`)
All four environments expose a frozen **`EnvironmentPackage`** (`suite/package.py`: `env_factory`, `load_presets`, `opponents`, `psro_anchor_opponents`, `extract_objectives`, `diagnostic_rules`, `supports_communication`, `default_group_space_mode`, optional `exact_nash_conv`) loaded lazily by **`PluginRegistry`** (`suite/registry.py`, also supporting third-party `counterarc.plugins` entry points). **`BenchmarkSuite`** (`suite/harness.py`) orchestrates cross-play, PSRO, deal caching (`_deal_cache` keyed by canonical genome hash + opponent + preset + seed + modality settings), paired racing, Tier-B anti-cipher, exact `NashConv`, `ablate`, and `sealed_report` evaluations.

### 2. Grouped `.py`-vs-`.md` Slot Shapley Ablation (`counterarc ablate`)
When an evolved 6-slot champion beats `GEN0`, **did the gain come from the symbolic `.py` math slots, the `.md` natural-language playbooks, or their synergy?** `BenchmarkSuite.run_ablation` (`counterarc ablate --champion ... --baseline gen0`) answers this quantitatively while reusing `_deal_cache`:
- Computes **leave-one-slot-out** ($v(\text{champ}) - v(\text{champ} \setminus \{s\})$) and **add-one-slot-in** ($v(\text{base} \cup \{s\}) - v(\text{base})$) for every canonically changed slot $s$.
- Constructs `py_only_genome` (only changed `.py` slots applied to baseline) and `md_only_genome` (only changed `.md` slots applied to baseline) to compute exact 2-coalition **Grouped Slot Shapley values** and synergy **interaction**:
  $$
  \phi_{\text{py}} = \frac{1}{2}\Bigl[(v_{\text{py}} - v_\emptyset) + (v_{\text{both}} - v_{\text{md}})\Bigr], \qquad \phi_{\text{md}} = \frac{1}{2}\Bigl[(v_{\text{md}} - v_\emptyset) + (v_{\text{both}} - v_{\text{py}})\Bigr],
  $$
  $$
  \text{interaction} = (v_{\text{both}} - v_{\text{py}}) - (v_{\text{md}} - v_\emptyset).
  $$

### 3. The 6-Gate v2 Report Builder (`suite/report.py` & `counterarc build-report`)
To eliminate unverified claims, stale pre-v2 artifacts, no-op champions, or silent fallback speech from published benchmark tables, **`counterarc build-report`** (`suite/report.py` + `scripts/generate_benchmark_tables.py`) enforces **six hard integrity gates** on every input JSON before emitting Markdown/JSON tables:

| Gate | Exact Check (`validate_report_record`) | Failure Mode Prevented |
| :---: | :--- | :--- |
| **Gate 1** | `schema_version == 2` | Blocks legacy pre-v2 / incompatible run schemas (quarantined under `runs/legacy_v1/`). |
| **Gate 2** | `split == "sealed_report"` | Blocks cherry-picked training or validation numbers from entering final report tables. |
| **Gate 3** | Non-empty canonical `genome_hash`, unique per `(env, opponent, genome_hash)` | Blocks unhashed or duplicate-counted runs. |
| **Gate 4** | For non-baseline evolved/ablated rows: `genome_hash != gen0_hash` AND non-empty canonical `changed_slots_vs_gen0` (recomputed via `canonical_changed_slots` when embedded) | Blocks comment-only, whitespace, or `# Reflection` no-op champions masquerading as evolved improvements! |
| **Gate 5** | `anti_cipher.passed == True` (and `sealed_report.anti_cipher_passed == True`) AND `speech_fallback_rate <= 0.10` | Blocks steganographic ciphers, stub fallback transcripts, and excessive boilerplate speech! |
| **Gate 6** | Valid 3-element `utility_delta_ci` AND at least one of `sign_flip_p` or `mcnemar_p` is non-`None` | Blocks point-estimate tables lacking paired uncertainty intervals or significance tests! |

### 4. Dense Per-Step RLVR Export (`critic/rlvr_export.py`)
For teams distilling System-2 harness behavior into fast open-weights models via GRPO or Expert Iteration, **`RLVRExporter`** streams `VerificationScorecard`s and runtime diagnostics into deterministic JSONL **`StepReward`** rows decomposed into `(verification, stealth, consistency, calibration, persuasion)` with `total = 0.5 * (overall_score + mean(components))`.

---

## 7.7 Summary: Completing Part II (The Self-Improving, Scientifically Gated Population)

Chapters 5–7 transformed our single-turn epistemic agent into a **scientifically auditable, compute-efficient, self-improving system**:
- **Chapter 5** confined evolution to **six declarative slots** with frozen `GEN0` `PARAMS`/`PARAM_BOUNDS` headers and a three-layer persistent `forkserver` sandbox.
- **Chapter 6** evaluated candidates via topology-dispatched rotations, sequential paired racing, stationary Minimax/CCE meta-solvers, two-tier (Tier-A + Tier-B KL/acrostic) anti-cipher gates, dossier-guided held-out regret, and nested parallel execution.
- **Chapter 7** closed the loop with **hindsight omniscient counterfactual 4-branch credit assignment**, **Rung-0 zero-token behavioral gating**, **Deb feasibility-first multi-child Pareto evolution**, **zero-LLM offline trace-replay OPE + LHS/Sep-CMA-ES `PARAMS` tuning**, **grouped `.py`-vs-`.md` Slot Shapley ablations**, and the **6-gate `counterarc build-report`** pipeline.

Now we enter **Part III**—putting CounterArc's zero-vocabulary domain-generality to the test across **all four built-in `EnvironmentPackage`s**: **Avalon** (Chapter 8), followed by **Decrypto**, **Leduc Hold'em Poker**, and **Welfare Mini-Diplomacy** (Chapter 9)!

---

## Theoretical & Bibliographic Notes

- **Constrained Multi-Objective Optimization (Deb Feasibility & NSGA-II)**: Kalyanmoy Deb et al. (*"A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II"*, *IEEE TEVC*, 2002) introduced both feasibility-first dominance and crowding-distance diversity preservation used in `LocalParetoBackend`.
- **Covariance Matrix Adaptation (Sep-CMA-ES) & Latin Hypercube Sampling**: Raymond Ros & Nikolaus Hansen (*"A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity"*, *PPSN*, 2008) and Michael McKay, Richard Beckman, & William Conover (*Technometrics*, 1979) established separable CMA-ES and LHS—combined in `ParamsTuner`.
- **Shapley Value Attribution**: Lloyd S. Shapley (*Contributions to the Theory of Games*, 1953) formalized unique fair marginal-contribution attribution across cooperating coalitions—applied here to `.py`-vs-`.md` cognitive slot groups in `counterarc ablate`.
- **Reflective Program/Prompt Evolution & RLVR**: Lakshya A. Agrawal et al. (*GEPA*, 2025), Mert Yuksekgonul et al. (*TextGrad*, *Nature*, 2025), and Zhihong Shao et al. (*DeepSeekMath / GRPO*, 2024).

---

## Exercises

1. **Analytical (4-Branch Hindsight Counterfactual Attribution)**: On Step 12 of an episode, hindsight evaluation under $w^{\ast}$ reveals that action $a^{\ast}$ had regret $\rho = 0.60$ over $a_{\text{chosen}}$. Identify the exact `target_slot` and `category` assigned by `_hindsight_counterfactual_cases` in each case:
   - *(a)* $a^{\ast} \in \text{dominated\_ids}$.
   - *(b)* `used_llm=True` and both $a^{\ast}, a_{\text{chosen}} \in \text{surviving\_ids}$.
   - *(c)* $a^{\ast}$ survived, `used_llm=False`, $a_{\text{foc}} \ne a^{\ast}$, and `brier_at_step = 0.28`.
   - *(d)* Same as `(c)`, except `brier_at_step = 0.06`.
2. **Analytical (Grouped `.py`-vs-`.md` Slot Shapley & Interaction)**: Suppose `counterarc ablate` reports $v_\emptyset = 0.50$, $v_{\text{py}} = 0.62$, $v_{\text{md}} = 0.54$, and $v_{\text{both}} = 0.72$. Compute $\phi_{\text{py}}$, $\phi_{\text{md}}$, and the synergy `interaction`, and verify that $\phi_{\text{py}} + \phi_{\text{md}} = v_{\text{both}} - v_\emptyset$.
3. **Conceptual (Why Both Rung-0 and Gate 4 Are Needed)**: Suppose an LLM proposer edits `strategic_playbook.md` by adding `<!-- improved round 1 -->` and adds a docstring to `leaf_evaluator.py`. Explain how `Rung0BehavioralGate` rejects it during evolution before spending match tokens, *and* how Gate 4 of `counterarc build-report` would still catch it if an external script bypassed Rung-0!

---

## Implementation Pointers

- Online cognitive traces (`EpisodeCognitiveTrace`, `PlannerTurnTrace` with `belief_eval_specs` & `leaf_payloads`): [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- Hindsight counterfactual 6-slot critic (`EpistemicCritic`, `CritiqueReport`): [`src/counterarc/critic/postmortem.py`](../../src/counterarc/critic/postmortem.py)
- Dense per-step RLVR JSONL exporter (`RLVRExporter`, `StepReward`): [`src/counterarc/critic/rlvr_export.py`](../../src/counterarc/critic/rlvr_export.py)
- Rung-0 zero-token behavioral equivalence gate (`Rung0BehavioralGate`, `canonical_genome_hash`, `canonical_changed_slots`): [`src/counterarc/archive/rung0_gate.py`](../../src/counterarc/archive/rung0_gate.py)
- Immutable Meta-Harness archive (`TraceArchive`, `payload_bank.json`) and reflective proposer (`MetaHarnessProposer`): [`src/counterarc/archive/store.py`](../../src/counterarc/archive/store.py), [`src/counterarc/archive/proposer.py`](../../src/counterarc/archive/proposer.py)
- Deb feasibility-first `EvolutionBackend` port, multi-child `LocalParetoBackend`, zero-LLM `OfflineTraceEvaluator`, LHS + Sep-CMA-ES `ParamsTuner`, and isolated `GepaEvolutionBackend`: [`src/counterarc/optimizers/protocol.py`](../../src/counterarc/optimizers/protocol.py), [`src/counterarc/optimizers/local_pareto.py`](../../src/counterarc/optimizers/local_pareto.py), [`src/counterarc/optimizers/offline_ope.py`](../../src/counterarc/optimizers/offline_ope.py), [`src/counterarc/optimizers/params_tuner.py`](../../src/counterarc/optimizers/params_tuner.py), [`src/counterarc/optimizers/gepa_backend.py`](../../src/counterarc/optimizers/gepa_backend.py)
- Unified `EnvironmentPackage`, `PluginRegistry`, `BenchmarkSuite` (`run_ablation`, `race_against_incumbent`), and 6-gate `report.py` (`build_report`): [`src/counterarc/suite/package.py`](../../src/counterarc/suite/package.py), [`src/counterarc/suite/registry.py`](../../src/counterarc/suite/registry.py), [`src/counterarc/suite/harness.py`](../../src/counterarc/suite/harness.py), [`src/counterarc/suite/report.py`](../../src/counterarc/suite/report.py), [`scripts/generate_benchmark_tables.py`](../../scripts/generate_benchmark_tables.py)

---

**Previous**: [Chapter 6 — Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory](ch06_league_evaluation_and_game_theory.md) | **Next**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md)
