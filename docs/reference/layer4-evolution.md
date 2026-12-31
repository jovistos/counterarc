# Layer 4 Reference — `counterarc.critic`, `archive`, & `optimizers`

Layer 4 wraps the online runtime and league evaluator inside a **reflective, archive-grounded, multi-objective evolutionary lab** consisting of three cooperating subpackages:
1. **`counterarc.critic`**: 6-slot epistemic hindsight post-mortem attribution (`postmortem.py`) and zero-rollout omniscient counterfactual scoring (`counterfactual.py`).
2. **`counterarc.archive`**: Append-only filesystem lineage store (`TraceArchive`), archive-grounded LLM mutation proposer (`MetaHarnessProposer`), and zero-token Rung-0 behavioral equivalence gate (`Rung0BehavioralGate`).
3. **`counterarc.optimizers`**: Zero-dependency `EvolutionBackend` protocol, Deb's lexicographic feasibility gates, `LocalParetoBackend`, single-file isolated `GepaEvolutionBackend`, zero-LLM offline trace-replay evaluator (`OfflineTraceEvaluator`), and continuous `PARAMS` optimizer (`ParamsTuner`).

---

## 1. 6-Slot Epistemic Hindsight Critic (`critic/postmortem.py` & `counterfactual.py`)

### 1.1 `EpistemicCritic` — Eight-Source Causal Blame Attribution
Rather than handing a generic "you lost this match" transcript to a prompt optimizer, [`EpistemicCritic.critique_episode(...)`](../../src/counterarc/critic/postmortem.py) inspects the seat's exported `canonarc.World`, `EpisodeCognitiveTrace`, `SeatOutcome`, and omniscient `ground_truth_labels` / `HindsightTarget` ($w^*$) to emit up to `max_cases=64` severity-ranked [`ReflectiveCase`](../../src/counterarc/core/genome.py) diagnostics, each routed by `SlotRole` to the exact responsible slot of the 6-slot genome:

| Attribution Source | Condition Detected | Target Genome Slot(s) |
|---|---|---|
| **1. CanonArc Epistemic Gap Trajectories** (`trace_gap_trajectory`: Omniscient vs. Public & Focal vs. Public) | `"gap_closed"` (secret cover blown after high-assertiveness/budget speech) -> `discourse_policy.py` (`severity=0.85`); `"stale_diverged"` -> `likelihood_modulator.py`; `"gap_opened"` / `"deception_pierced"` / `"deception_started"` -> `strategic_playbook.md`. | `discourse_policy.py`, `likelihood_modulator.py`, `strategic_playbook.md` |
| **2. Epistemic Asymmetry Diff** (`epistemic_diff` & `query_awareness`) | Unclosed focal-vs-public awareness gaps at episode end. | `discourse_policy.py` |
| **3. Speech Preflight Failures** (`speech_turns[*].preflight_attempts`) | Failed `DeterministicPOVLeakRule` or `LedgerFactConsistencyRule` -> `persuasion_framer.md` (`0.90`); failed `ObserverInferenceProbeRule` or `CommitmentContinuityRule` -> `discourse_policy.py`. | `persuasion_framer.md`, `discourse_policy.py` |
| **4. Self-Contradictions & Opponent Breaches** | Self speech-to-action breach after `emitted_commitments > 0` -> `discourse_policy.py`, else `strategic_playbook.md`; observed `OpponentBreachEvent` -> `likelihood_modulator.py`. | `discourse_policy.py`, `strategic_playbook.md`, `likelihood_modulator.py` |
| **5. Online Planner Diagnostics** (`planner_turns`) | Empty shield (`credal_shield_overpruned`) or `soft_veto_blunder` -> `frontier_policy.py`; invalid LLM action fallback -> `strategic_playbook.md`; loss after `selected_risk >= 0.35` or terminal gamble -> `leaf_evaluator.py`. | `frontier_policy.py`, `strategic_playbook.md`, `leaf_evaluator.py` |
| **6. Zero-Rollout Omniscient Hindsight Counterfactuals** (`_hindsight_counterfactual_cases`) | Re-scores all `candidate_summaries` (`belief_eval_specs` exact binomial thresholds & signaling targets) under true hidden state $w^*$. When $a^*_{\text{hindsight}} \neq a_{\text{chosen}}$, routes via a **4-way causal tree** (below). | `strategic_playbook.md`, `frontier_policy.py`, `likelihood_modulator.py`, `leaf_evaluator.py` |
| **7. Calibration & Sandbox Errors** | Per-step or episode `brier_error > 0.35`, `log_loss > 1.0`, or `ece > 0.35` -> `likelihood_modulator.py`; `trace.slot_errors` -> matching `.py` slot. | `likelihood_modulator.py`, offending `.py` slot |
| **8. Plugin `DiagnosticRule`s** | Environment-supplied domain post-mortems (e.g., `avalon_merlin_camouflage`, `welfare_strategy`). | Slot specified by rule |

#### The 4-Way Hindsight Counterfactual Causal Tree
When omniscient re-scoring reveals hindsight regret $u(a^*_{\text{hindsight}} \mid w^*) - u(a_{\text{chosen}} \mid w^*) > 10^{-4}$:
1. **`used_llm` and both $a^*_{\text{hindsight}}, a_{\text{chosen}} \in \text{surviving\_ids}$** $\implies$ **`strategic_playbook.md`** (`hindsight_selection_regret`): the quantitative shield preserved the right move, so the LLM prompt picked poorly.
2. **$a^*_{\text{hindsight}} \in \text{catastrophic\_ids} \cup \text{dominated\_ids}$** $\implies$ **`frontier_policy.py`** (`hindsight_shield_regret`): the credal Pareto shield or soft veto mistakenly pruned the optimal move.
3. **Planner's top focal priority $\neq a^*_{\text{hindsight}}$ and step $\text{Brier} \ge 0.15$** $\implies$ **`likelihood_modulator.py`** (`hindsight_belief_regret`): miscalibrated beliefs misled the planner.
4. **Otherwise** $\implies$ **`leaf_evaluator.py`** (`hindsight_valuation_regret`): continuation/risk leaf valuation misranked the branches.

### 1.2 Typed `HindsightTarget` Counterfactuals (`critic/counterfactual.py`)
`hindsight_score_candidate` and `hindsight_best_action` combine `HindsightEvaluatorEnv.hindsight_targets()` (`optimal_action_ids_by_step`, `true_action_utilities_by_step`, `entity_labels`) with `belief_eval_specs` to score exact counterfactual action regret without extra rollouts.

---

## 2. Immutable Archive, Reflective Proposer, & Rung-0 Gate (`archive/`)

### 2.1 On-Disk `TraceArchive` Layout (`archive/store.py`)
Every evolutionary or exploitability run creates an atomic, append-only lineage directory under `runs/<run_id>/`:

```text
runs/<run_id>/
├── result.json                              # Schema v2 CLI summary + sealed_report + token usage
├── champion.json                            # Winning HarnessGenome snapshot (or best_response.json)
└── archive/
    ├── ledger.jsonl                         # Append-only CandidateRecord evaluation index
    ├── metagame_state.json                  # MetaGameLeague payoff matrices, counts, & equilibrium
    ├── payload_bank.json                    # Rolling bank (<=256/slot) of real match payloads + ground truth
    ├── rejected_diffs.jsonl                 # SHA-1 signatures & diagnostics of Rung-0 / race / invalid rejections
    ├── eval_calls.jsonl                     # (GEPA backend only) Per-minibatch evaluation call log
    └── candidates/
        └── gen_0001_cand_002/
            ├── genome.json                  # {genome_id, generation, parent_ids, content_hash, slots}
            ├── genome/                      # Exact source files for all 6 .py and .md slots
            │   ├── discourse_policy.py
            │   ├── frontier_policy.py
            │   ├── leaf_evaluator.py
            │   ├── likelihood_modulator.py
            │   ├── persuasion_framer.md
            │   └── strategic_playbook.md
            ├── metrics_by_faction.json      # Strictly seat-scoped PopulationAggregate per faction
            ├── epistemic_postmortems.md     # Human-readable CritiqueReport
            ├── epistemic_postmortems.json   # Structured ReflectiveCase list
            └── worlds/                      # Exported per-seat canonarc SQLite snapshots (*.sqlite)
```

### 2.2 `MetaHarnessProposer` (`archive/proposer.py`)
- Combines the parent genome's slot sources, `SlotSpec.contract_doc` specifications, `HARNESS_ARCHITECTURE_OVERVIEW`, the plugin's `domain_brief`, slot-grouped `ReflectiveCase`s, and **bounded read-only archive inspection** (`max_archive_reads=6` per `propose()` call: `list_pareto_elites`, `diff_genomes` unified diffs between current parent and top Pareto elite, `read_failure_turning_points`, and `llm_selector_invocation_rate` / `mean_frontier_size` telemetry).
- **Self-Repair Validation Loop (`max_attempts=2`)**: Validates every proposed `.py` slot through `SandboxValidator.validate_runtime`, rejects duplicate SHA-1 diff signatures in `_rejected`, and screens the candidate through `Rung0BehavioralGate`. If a slot fails AST/contract validation or Rung-0 sensitivity on attempt 1, the exact error messages are fed back into attempt 2 to repair only the failing slot(s).
- **Offline Stub Fallback**: When running offline (`client.is_stub == True`), appends reflection bullets to `.md` slots and applies deterministic quasi-random van der Corput perturbations across `PARAMS` bounds in `.py` slots (live LLM failures return `{}` rather than polluting live runs with synthetic perturbations).

### 2.3 `Rung0BehavioralGate` (`archive/rung0_gate.py`)
Executes in milliseconds with **zero LLM tokens** before any tournament matches are scheduled:
1. Computes `canonical_genome_hash(candidate)` (AST-normalized for `.py`, comment/whitespace-normalized for `.md`) and rejects if identical to `parent` or already present in `seen_hashes`.
2. Executes every modified `.py` slot on both `parent` and `candidate` via `SandboxedSlotRunner(timeout_s=0.25)` across up to 256 real harvested match payloads from `archive/payload_bank.json` (falling back to `SlotSpec.contract_samples` on Gen 0).
3. Rejects any Python mutation that crashes, times out, or produces **zero numerical output diffs (`|y_cand - y_par| < 1e-6`)** across all banked inputs (`inert_slots`), preventing dead/unreachable code branches from wasting API budgets!

---

## 3. Multi-Objective Optimizers & Offline Screening (`optimizers/`)

### 3.1 Deb's Lexicographic Feasibility Rules (`protocol.py`)
`evaluate_batch_feasibility(result)` checks five hard operational constraints on every evaluated candidate:
1. `anti_cipher_passed == True` (Tier-A hygiene)
2. `anti_cipher_tier_b_passed != False` (Tier-B KL & format gate, when run)
3. Zero `calibration_missing` flags
4. `speech_fallback_rate <= 0.10` and `clean_speech_rate >= 0.90` (on live non-stub speech runs)
5. `reasoning_fallback_rate <= 0.05` (`reasoning_fallbacks / actions`)

Pareto dominance (`_is_pareto_dominated`) and `OptimizationResult.best` enforce **Deb's feasibility hierarchy**: (1) any feasible candidate strictly dominates any infeasible candidate; (2) between two infeasible candidates, smaller `total_violation` dominates; (3) between two feasible candidates, multi-objective Pareto dominance over the plugin's 5–6 objective vector (plus optional `-ln(tokens_per_deal)` when `--cost-objective` is enabled) applies.

### 3.2 `LocalParetoBackend` (`local_pareto.py`)
Zero-dependency multi-objective evolutionary engine (`--backend local`):
- **Parent Selection (`_select_parent`)**: Combines normalized scalar score, Upper Confidence Bound exploration (`ucb_c * sqrt(ln(N + 1) / (n_i + 1))`, `ucb_c=0.35`), and normalized **NSGA-II crowding distance** (`+0.20 * crowding_i / max_crowding`) across the live feasible Pareto frontier.
- **Focused Regret-Weighted Slot Masks (`_select_mutation_mask`)**: When `children_per_gen > 1` (`--children-per-gen 1..4`), weights slots by accumulated `ReflectiveCase` severity (`2x` boost on `hindsight_*` counterfactual regret) and samples 1–3 high-regret slots per child so multi-slot mutations stay causally focused.
- **Three Offspring Operators**:
  1. **Reflective LLM Mutation**: `MetaHarnessProposer.propose(...)` + `Rung0BehavioralGate`.
  2. **Slot-Wise Pareto Crossover (`crossover_prob=0.30`)**: Recombines differing slots from two distinct Pareto elites when `len(frontier) >= 2`, verified by `Rung0BehavioralGate`.
  3. **Offline Continuous `PARAMS` Tuning (`--tune-params`)**: Runs `OfflineTraceEvaluator` + `ParamsTuner` on harvested `payload_bank.json`.
- **Sequential CRN Paired Racing (`race_fn`)**: Screens every child against its parent on prefix deal stages `(4, 8, 16)` via `MatchEvaluator.race_against_incumbent(..., early_stop_only=True)` before running full batch and validation evaluations.

### 3.3 Single-File Isolated `GepaEvolutionBackend` (`gepa_backend.py`)
Optional adapter (`pip install -e '.[gepa]'`, `--backend gepa`) bridging `gepa.api.optimize` to `EvolutionBackend`:
- Interleaves `.py` and `.md` slots (`discourse_policy.py`, `strategic_playbook.md`, `likelihood_modulator.py`, `persuasion_framer.md`, `frontier_policy.py`, `leaf_evaluator.py`).
- Logs noisy 2-deal GEPA minibatches separately to `archive/eval_calls.jsonl` and writes **only full validation-sized evaluations** into `TraceArchive/ledger.jsonl` so minibatch noise never corrupts the Pareto ledger.
- Redirects GEPA's progress logger to `runs/<run_id>/gepa_state/counterarc_gepa.log` so stdout remains clean machine-parseable JSON.

### 3.4 Zero-LLM Offline Policy Evaluation & Continuous Tuning (`offline_ope.py`, `params_tuner.py`)
- **`OfflineTraceEvaluator` (`offline_ope.py`)**: Replays harvested `payload_bank.json` records through `SandboxedSlotRunner` in milliseconds with **zero LLM calls or environment rollouts**:
  - `likelihood_modulator.py` (`ReplayBeliefStep`s with ground-truth `true_label`): Replays exact Bayesian tempered updates and scores proper half-Brier (`calibration_utility = 1 - mean_half_brier`) and log-loss.
  - `leaf_evaluator.py` (`ReplayLeafRecord`s): Computes pairwise ranking concordance (`_concordance` $\in [0, 1]$) between predicted leaf scores and realized deal utilities.
  - `frontier_policy.py` (`ReplayFrontierRecord`s): Replays credal Pareto pruning and soft vetoes, penalizing catastrophic prunes of winning/high-utility actions (`1 - mean_prune`) plus priority ranking concordance.
  - Combines active signals into `OfflineOPEScore.combined_score` (`0.45 * cal_utility + 0.30 * q_ranking + 0.25 * (1 - mean_prune)`, renormalized over active components).
- **`ParamsTuner` (`params_tuner.py`)**: Extracts all bounded continuous coordinates (`ParamCoord` over `[0, 1]^d`) from active Python slots' `PARAMS` / `PARAM_BOUNDS` headers via `extract_slot_params`, runs stratified **Latin-Hypercube Sampling** (`lhs_samples`) followed by **Separable (Diagonal) CMA-ES** (`cma_generations`), and materializes top non-dominated offline elites via AST byte-span splicing (`replace_slot_params`) for live online promotion!
