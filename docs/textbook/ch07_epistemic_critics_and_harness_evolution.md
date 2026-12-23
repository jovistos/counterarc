# Chapter 7: Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Contrast scalar gradient-based reinforcement learning with structured, weight-free **Reflective Harness Evolution**.
> 2. Explain how `EpistemicCritic` fuses **online `EpisodeCognitiveTrace` records** with **filtered dual gap-trajectory replay** (`omniscient` vs. `public` and `focal` vs. `public`) and plugin **`DiagnosticRule`s**.
> 3. Trace CounterArc v2's **six-slot deterministic credit assignment**, including how `gap_closed` cover collapses and commitment-budget contradictions route to `discourse_policy.py` while POV leaks route to `persuasion_framer.md`.
> 4. Describe how the immutable Meta-Harness filesystem archive (`TraceArchive`), Pareto-elite diffing tools, `rejected_diffs.jsonl`, and validation-error retry feedback prevent evolutionary amnesia.
> 5. Explain how `LocalParetoBackend`, single-file isolated `GepaEvolutionBackend`, `EnvironmentPackage`/`PluginRegistry`/`BenchmarkSuite`, and dense `RLVRExporter` close the learning loop without coupling layers.

*In Chapter 5, we defined the declarative six-slot `HarnessGenome` and its execution sandbox; in Chapter 6, we built a topology-aware rotation runner, generalized Minimax/CCE meta-game league, and parallel deal executor capable of scoring any candidate fairly. Now we close Part II by answering the central learning question of the entire book: **after a batch of matches finishes, how does CounterArc diagnose WHY a genome lost—and turn that diagnosis into a sharper next-generation genome?***

---

## 7.1 Learning Without Gradient Updates: The Credit-Assignment Bottleneck

Consider what happens at the end of a 25-step game of *Avalon*, *Decrypto*, or *Welfare Diplomacy* when a candidate loses. Suppose the candidate played Resistance in Avalon, passed three quests cleanly, and then lost at the very final step when the opposing Assassin correctly shot Merlin!

If you train an agent using episodic scalar RL ($R = -1$), every turn receives noisy blame. Conversely, dumping a 400-line raw transcript into an LLM optimizer (*"Rewrite your prompt to win next time"*) causes **cognitive overload**—the optimizer thrashes healthy Python heuristics while missing the single Round-2 speech where Merlin spoke too assertively despite high audience divergence.

CounterArc v2 replaces both extremes with **Reflective Harness Evolution**:
1. **Online Trace Capture (`EpisodeCognitiveTrace`)**: During the match itself, the runtime records every speech preflight attempt (including failing raw drafts and scorecards), every planner frontier decision, every self-contradiction, every observed opponent commitment breach, every per-step `CalibrationPoint`, and every slot runtime error (`runtime/trace.py`).
2. **Forensic Replay & 6-Slot Triage (`EpistemicCritic`)**: After the match, `EpistemicCritic` combines filtered dual gap-trajectory replay over the seat's private `canonarc.World` with `EpisodeCognitiveTrace` and plugin `DiagnosticRule`s, routing each failure strictly to the **one** responsible slot of the six-slot genome.
3. **Long-Term Scientific Memory (`TraceArchive` + `MetaHarnessProposer`)**: Every proposed mutation is grounded in an immutable archive of Pareto elites, unified diffs, and rejected-diff signatures, validated immediately via `SandboxValidator.validate_runtime`, and orchestrated by interchangeable `EvolutionBackend`s through the unified `BenchmarkSuite`.

```mermaid
flowchart LR
    Trace["Candidate Private Worlds\n+ EpisodeCognitiveTrace\n+ SeatOutcomes + DiagnosticRules"] --> Critic["EpistemicCritic\n(Filtered Dual Gap Trajectories\n+ 6-Slot Credit Assignment)"]
    Critic --> Cases["Slot-Targeted\nReflectiveCases"]
    Cases --> Archive["Meta-Harness TraceArchive\n(Immutable Dirs, Ledger,\nmetrics_by_faction, metagame_state,\nSQLite Worlds, rejected_diffs)"]
    Archive --> Proposer["MetaHarnessProposer\n(Bounded Read-Only Archive Tools\n+ validate_runtime + Retry Feedback)"]
    Cases --> Proposer
    Proposer --> Backend["EvolutionBackend\n(LocalParetoBackend or\nIsolated GepaEvolutionBackend)"]
    Backend --> NextGen["Validated 6-Slot Child Genome"]
    NextGen --> Trace
```

---

## 7.2 Online Traces and Filtered Dual Gap Trajectories

### 7.2.1 Structured Online Traces (`EpisodeCognitiveTrace`)
In CounterArc v1, post-mortems had to reconstruct failures partially from logs and summary counters. CounterArc v2 captures exact structured diagnostics online inside **`EpisodeCognitiveTrace`** (`runtime/trace.py`), which `drive_match` enriches with per-step `CalibrationPoint`s:
- **`speech_turns: tuple[SpeechTurnTrace, ...]`**: Records `step`, `stage_id`, `channel_id`, `scope`, the full `discourse_posture` dict (including `focal_audience_divergence` and `max_observer_shift`), every `PreflightAttemptTrace` (raw `draft_text`, `passed`, full `scorecard`, `sanitized_to`), `committed_text`, `sanitized`, and `emitted_commitments`.
- **`planner_turns: tuple[PlannerTurnTrace, ...]`**: Records `candidates_total`, `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `selected_action_id`, `fallback_used`, `selected_risk`, `selected_continuation`, `selected_terminal`, and `selected_priority`.
- **`self_contradictions`** (detected at `finish_match` via `canonarc.tom.ContradictionDetector`), **`observed_opponent_breaches`** (P1), **`calibration_points`** (step-level Brier & log-loss), and **`slot_errors`**.

### 7.2.2 Dual Gap-Trajectory Replay & Non-Diagnostic Filtering
Alongside `EpisodeCognitiveTrace`, `EpistemicCritic.critique_episode` (`critic/postmortem.py`) opens the candidate seat's isolated `canonarc.World` and runs `canonarc.epistemics.trace_gap_trajectory` from step `0` to `head_step` along **two observer pairs**:
1. **Omniscient vs. Public (`observer_a="omniscient"`, `observer_b=POVSpec.public()`)**: Catches objective table-level cover collapses and pierced deceptions.
2. **Focal Seat vs. Public (`observer_a=POVSpec.single(focal_id)`, `observer_b=POVSpec.public()`)**: Catches moments when Seat $i$'s own beliefs went stale or its personal informational asymmetry shifted.

Crucially, raw gap trajectories in multi-agent worlds produce predictable **benign structural artifacts**—such as a Step-0 dealer card grant, an authorized `group_speech` inside a private bilateral press channel, a `group:*` entity marker, or internal belief-tracker inference edges (`:inferred_role->`, `:credence->`, `:inferred_goal->`, `source == "inference"`). `_TurningPointMetadata` and `_keep_turning_point` **filter out all four non-diagnostic classes** before generating a single `ReflectiveCase`, ensuring the proposer never wastes mutations "fixing" legitimate game setup or authorized private press!

---

## 7.3 Deterministic Six-Slot Credit Assignment

Once filtered turning points, online `EpisodeCognitiveTrace` diagnostics, calibration spikes, and plugin `DiagnosticRule`s are collected, `EpistemicCritic` routes every finding deterministically to the **exact one of the six genome slots** responsible for that mechanism:

| Target Genome Slot | Diagnosed Signals & Categories Routed Here | Severity | Architectural Justification |
| :--- | :--- | :---: | :--- |
| **`discourse_policy.py`** | • `gap_closed` (`cover_exposure`): cross-referenced against the prior `SpeechTurnTrace`!<br>• Preflight `observer_inference_probe` & `commitment_continuity` issues<br>• `commitment_budget_contradiction` (self-contradiction after emitting $\ge 1$ commitments) | `0.55` (escalated to **`0.85`** if prior `divergence >= 0.35` & `assertiveness >= 0.5` or `budget >= 2`)<br>`0.90` / `0.55`<br>`0.75` | Governs quantitative rhetorical caution: scaling down assertiveness, lowering `commitment_budget`, and increasing `plausibility_weight` / `observer_shift_penalty` when focal and audience beliefs diverge! |
| **`persuasion_framer.md`** | • Preflight `deterministic_pov_leak` & `ledger_fact_consistency` issues (with exact offending `span` and `repair_hint`)<br>• Plugin communication-hygiene rules (e.g., `keyword_leak`, `cross_channel_leak`) | `0.90` (error) / `0.55` (warning) | Governs natural-language rhetorical habits so drafts stay grounded in public facts and avoid banned terms or ledger hallucinations. |
| **`likelihood_modulator.py`** | • `stale_diverged` turning points<br>• `opponent_breach_adaptation` (`observed_opponent_breaches`)<br>• Step-level or aggregate calibration errors (`brier > 0.25`, `log_loss > 1.0`, `ece > 0.25`) | `0.55`<br>`0.55`<br>clamped `[0.35, 1.0]` | Governs step-level Bayesian tempering (`evidence_sharpness`, `strategic_bias`, `noise_blend`, `mixture_decay`, `label_multipliers`). |
| **`frontier_policy.py`** | • `credal_shield_overpruned` (all candidates pruned)<br>• `soft_veto_blunder` (dominated action selected on fallback)<br>• Plugin frontier-ranking loss rules | `0.70`<br>`0.60` | Governs `credal_conservatism`, `dominance_epsilon`, `pareto_axes`, `terminal_safety_penalty`, `protect_top_priority`, `priority_scores`, and `soft_veto_ids`. |
| **`leaf_evaluator.py`** | • `high_risk_branch_loss` (lost after selecting an action with `selected_risk >= 0.35` or `selected_terminal=True`)<br>• Plugin continuation-loss rules | `0.65` | Governs non-terminal branch valuation (`value`, `confidence`, `support_weight`, `risk`, `domain_features`). |
| **`strategic_playbook.md`** | • `gap_opened` (`0.55`), `deception_started` (`0.65`), `deception_pierced` (`0.65`)<br>• `invalid_action_fallback` (`0.55`), `action_commitment_contradiction` (`0.75`)<br>• Plugin tactical loss rules (e.g., `terminal_identification`, `encryptor_match_loss`) | `0.55`–`0.90` | Governs high-level action selection over the undominated frontier. |
| *(Any offending slot)* | • `slot_runtime_error` (`trace.slot_errors`) matched by slot name | `0.70` | Pins runtime crashes or contract failures directly to the broken slot. |

![Dual Epistemic Gap-Trajectory Replay and Deterministic Credit Assignment](figures/ch07_gap_trajectories.svg)

*Reading Figure 7.1*: Replaying a candidate seat's private `canonarc.World` alongside `EpisodeCognitiveTrace` isolates distinct failure signatures across all six slots—`stale_diverged` and P1 opponent breaches route to `likelihood_modulator.py`, `gap_closed` (escalated to `0.85` when paired with an overly assertive prior `SpeechTurnTrace`) routes to `discourse_policy.py`, `deterministic_pov_leak` spans route to `persuasion_framer.md`, and healthy slots remain untouched!

> **End-to-End Walkthrough: Tracing a Cover Collapse to `discourse_policy.py`**
> Suppose a Resistance candidate passes 3 quests in *Avalon* yet loses to the Assassin at Step 18:
> 1. **Forensic Cross-Reference**: `EpistemicCritic` detects `gap_closed` at Step 16 on Merlin's world and checks `_speech_turn_before(trace, 16)`. That `SpeechTurnTrace` shows `focal_audience_divergence = 0.58`, `assertiveness = 0.72`, and `commitment_budget = 2`.
> 2. **Severity Escalation & Triage**: Because `divergence >= 0.35` and `assertiveness >= 0.5`, severity escalates from `0.55` to `0.85` and routes straight to **`discourse_policy.py`** with the explicit diagnosis: *"high audience divergence with aggressive posture: reduce assertiveness and commitment budget."* Meanwhile, if Brier calibration was sharp ($0.11 < 0.25$) and no planner fallbacks occurred, `likelihood_modulator.py`, `leaf_evaluator.py`, and `frontier_policy.py` receive zero blame.
> 3. **Surgical Mutation**: `MetaHarnessProposer` tightens `assertiveness` and `commitment_budget` in `discourse_policy.py` whenever `focal_audience_divergence` is high, validates the replacement via `SandboxValidator.validate_runtime`, and evaluates the child on the next generation!

---

## 7.4 The Meta-Harness Filesystem Archive and Archive-Grounded Proposer

To prevent generational amnesia, **`TraceArchive`** (`archive/store.py`) persists an immutable, append-only scientific notebook to disk for every run (`runs/<run_id>/archive/`):

- **Immutable Candidate Snapshots (`candidates/gen_XXXX_cand_YYY/`)**:
  - `genome/` & `genome.json` — raw source files of all six slots, `parent_ids`, and SHA-256 `content_hash`;
  - `metrics_by_faction.json` — strictly seat-scoped `PopulationAggregate` dicts keyed by `FactionId`;
  - `epistemic_postmortems.md` & `epistemic_postmortems.json` — human-readable and machine-structured `ReflectiveCase` reports;
  - `worlds/*.sqlite` — exported `canonarc` SQLite snapshots for offline forensic replay.
- **Append-Only Run Indices**:
  - `ledger.jsonl` — chronological index of every evaluated candidate's multi-objective vector, `primary_score`, hash, and lineage;
  - `metagame_state.json` — latest `MetaGameLeague` faction payoff tensors, observation counts, and equilibrium weights;
  - `rejected_diffs.jsonl` — SHA-1 fingerprints of every proposed update that failed validation or was marked rejected, preventing repeated dead-end mutations.

### How `MetaHarnessProposer` Synthesizes and Validates Six-Slot Mutations

Before mutating a set of `target_slots`, `MetaHarnessProposer` (`archive/proposer.py`) operates with a bounded read-only archive inspection budget (`max_archive_reads = 6`):
1. Calls **`list_pareto_elites()`**, **`diff_genomes(current, elite)`**, and **`read_failure_turning_points()`** to see exact unified code/text diffs separating the current parent from top Pareto elites.
2. Builds a structured prompt containing `HARNESS_ARCHITECTURE_OVERVIEW`, the plugin's `domain_brief`, the declarative `SlotSpec.contract_doc` for each requested slot, current slot sources, routed `ReflectiveCase`s (surfacing top batch failures if a slot had 0 direct tags), archive diffs, and any recent validation errors.
3. Validates every proposed `.py` slot immediately via **`SandboxValidator.validate_runtime(spec, candidate)`** (static AST + declarative contract samples) and checks `rejected_diffs.jsonl`.
4. **Validation-Error Retry Feedback**: If attempt 1 fails static AST or runtime contract validation, `MetaHarnessProposer` appends `PREVIOUS ATTEMPT FAILED VALIDATION` with the exact error strings onto attempt 2 so the LLM repairs syntax, banned names, or out-of-range keys immediately rather than blind-guessing! Offline `--provider stub` runs fall back cleanly to deterministic comment/bullet reflections.

---

## 7.5 Interchangeable Backends, Unified `BenchmarkSuite`, and RLVR Export

### 1. Interchangeable Multi-Objective Backends (`optimizers/`)
All evolution loops speak the zero-dependency **`EvolutionBackend`** protocol (`optimizers/protocol.py`: `OptimizationConfig`, `ScenarioResult`, `BatchEvalResult`, `CandidateRecord`, `OptimizationResult`):
- **`LocalParetoBackend`** (`optimizers/local_pareto.py`): Zero-dependency standard-library backend that validates updates with `SandboxValidator.validate_runtime`, tracks `proposer_validation_errors` in candidate metadata, maintains the exact multi-objective Pareto frontier (`pareto_front`), and selects parents by **deterministic round-robin rotation across all non-dominated Pareto elites** so breakthroughs on one objective (e.g., `Spies_WR`) are never discarded in favor of a single scalar mean! When `val_scenarios` are configured, candidates are ranked on validation scores while training post-mortems drive proposals.
- **`GepaEvolutionBackend`** (`optimizers/gepa_backend.py`): The **only** file in the entire repository permitted to `import gepa`. Adapts CounterArc cleanly to GEPA's `evaluate`, `make_reflective_dataset`, and `propose_new_texts` hooks while sharing the exact same `TraceArchive`, `MetaHarnessProposer`, `GenomeSchema`, and `SandboxValidator` (redirecting GEPA's logs to a file so CLI JSON stdout stays cleanly parseable).

### 2. Unified Suite Orchestration (`suite/`: `EnvironmentPackage`, `PluginRegistry`, `BenchmarkSuite`)
In CounterArc v1, each plugin maintained its own 750-line `experiment.py` harness duplicating cross-play, PSRO, archive, and exploitability glue. CounterArc v2 deletes every per-plugin `experiment.py` and replaces them with three clean Layer-5 components:
- **`EnvironmentPackage`** (`suite/package.py`): A declarative frozen dataclass exposed as `PACKAGE` in each plugin's `package.py`, supplying `env_factory`, `load_presets`, `default_presets`, `opponents: Mapping[str, OpponentSpec]`, `default_opponent`, `psro_anchor_opponents`, `extract_objectives`, `diagnostic_rules: tuple[DiagnosticRule, ...]`, `supports_communication`, and `default_group_space_mode`.
- **`PluginRegistry`** (`suite/registry.py`): Lazily loads the four built-in packages (`avalon`, `decrypto`, `leduc`, `welfare_diplomacy`) and discovers external plugins automatically via Python's `counterarc.plugins` entry-point group.
- **`BenchmarkSuite`** (`suite/harness.py`): Single environment-agnostic facade driving `run_crossplay`, `evaluate_batch` (`mode="crossplay"` or `"psro"`), `run_psro_step`, `run_exploitability`, automatic communication-slot gating (`effective_target_slots`), and parallel deal execution (`ParallelMatchExecutor`).

### 3. Dense Per-Step RLVR Export (`critic/rlvr_export.py`)
For practitioners who also wish to fine-tune open-weights models via GRPO or Expert Iteration, **`RLVRExporter`** streams `VerificationScorecard`s and runtime diagnostics into deterministic JSONL **`StepReward`** rows decomposed into inspectable components (`verification`, `stealth`, `consistency`, `calibration`, `persuasion`) with `total = 0.5 * (overall_score + mean(components))`.

---

## 7.6 Summary: Completing Part II (The Self-Improving Population)

Chapters 5–7 transformed our single-turn epistemic agent into a **scientifically auditable, self-improving system**:
- **Chapter 5** confined evolution to **six declarative, sandboxed slots** (`DEFAULT_COGNITIVE_SCHEMA`) with automatic communication-slot gating and a pure-math sandbox prelude.
- **Chapter 6** evaluated candidates fairly across arbitrary topologies via rotation designs, three paired statistical tests, Minimax / Max-Entropy CCE meta-solvers, channel-aware anti-cipher gating, generalized unilateral regret, and deterministic parallel execution.
- **Chapter 7** closed the loop by combining online `EpisodeCognitiveTrace` records with filtered dual gap-trajectory replay (`EpistemicCritic`), deterministic six-slot credit assignment, immutable `TraceArchive` memory, interchangeable Pareto/GEPA backends, and the unified `BenchmarkSuite`.

Now we enter **Part III**—putting CounterArc v2's zero-vocabulary domain-generality to the test on concrete environment packages: **Avalon** (Chapter 8) and **Decrypto** (Chapter 9), alongside a cross-domain synthesis spanning all four built-in environments!

---

## Theoretical & Bibliographic Notes

- **Quality-Diversity & Pareto Archives**: Jean-Baptiste Mouret & Jeff Clune (*MAP-Elites*, arXiv:1504.04909, 2015) and Kalyanmoy Deb et al. (*NSGA-II*, *IEEE TEVC*, 2002) demonstrated that maintaining diverse non-dominated archives prevents premature convergence onto brittle local optima.
- **Reflective Prompt & Program Evolution (GEPA & TextGrad)**: Lakshya A. Agrawal et al. (*"GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"*, 2025) and Mert Yuksekgonul et al. (*TextGrad*, *Nature*, 2025) showed that structured natural-language diagnostic traces paired with Pareto selection achieve dramatic sample-efficiency gains over scalar RL.
- **RL with Verifiable Rewards (RLVR / GRPO)**: Zhihong Shao et al. (*DeepSeekMath / GRPO*, 2024) established dense verifiable step rewards as a scalable driver for reasoning-model post-training.

---

## Exercises

1. **Conceptual (Why Filter Turning Points Before Routing?)**: In 4-power *Welfare Diplomacy*, Powers A and B exchange a secret DMZ proposal over bilateral channel `press:A-B` (`scope="group"`). In `trace_gap_trajectory(observer_a="omniscient", observer_b=POVSpec.public())`, that bilateral message opens a new gap (`gap_opened`) between truth and the public record! Explain how `_keep_turning_point` inside `critic/postmortem.py` prevents `EpistemicCritic` from mistakenly penalizing Power A for authorized bilateral diplomacy.
2. **Design (Six-Slot Credit-Assignment Precision)**: Trace which **exact** slot of `DEFAULT_COGNITIVE_SCHEMA` receives the `ReflectiveCase` in each of the following four scenarios (and verify that the other five slots remain untouched):
   - *(a)* A speaker's raw draft explicitly mentions `"Merlin"`, caught by `DeterministicPOVLeakRule` during preflight.
   - *(b)* A speaker has `focal_audience_divergence = 0.60`, speaks with `assertiveness = 0.70`, passes preflight, and two steps later `gap_closed` fires on their identity.
   - *(c)* An opponent breaks an explicit `support` pledge (`OpponentBreachEvent`), and the agent's posterior Brier error spikes to `0.36`.
   - *(d)* The candidate loses after selecting a non-terminal branch with `selected_risk = 0.55`.
3. **Systems (Deleting Per-Plugin `experiment.py` Glue)**: Explain how `EnvironmentPackage` (`suite/package.py`) and `PluginRegistry` (`suite/registry.py`) allow a third-party developer to ship a brand-new CounterArc environment in an external pip package via the `counterarc.plugins` entry point without editing `cli.py`, `BenchmarkSuite`, `MetaGameLeague`, or `EpistemicCritic`.

---

## Implementation Pointers

- Online cognitive traces (`EpisodeCognitiveTrace`, `SpeechTurnTrace`, `PreflightAttemptTrace`, `PlannerTurnTrace`): [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- Six-slot epistemic critic, turning-point filtering, and deterministic routing (`EpistemicCritic`, `CritiqueReport`): [`src/counterarc/critic/postmortem.py`](../../src/counterarc/critic/postmortem.py)
- Dense per-step RLVR JSONL exporter (`RLVRExporter`, `StepReward`): [`src/counterarc/critic/rlvr_export.py`](../../src/counterarc/critic/rlvr_export.py)
- Immutable Meta-Harness filesystem archive (`TraceArchive`): [`src/counterarc/archive/store.py`](../../src/counterarc/archive/store.py)
- Archive-grounded reflective proposer (`MetaHarnessProposer`): [`src/counterarc/archive/proposer.py`](../../src/counterarc/archive/proposer.py)
- Zero-dependency `EvolutionBackend` port, `LocalParetoBackend`, and isolated `GepaEvolutionBackend`: [`src/counterarc/optimizers/protocol.py`](../../src/counterarc/optimizers/protocol.py), [`src/counterarc/optimizers/local_pareto.py`](../../src/counterarc/optimizers/local_pareto.py), [`src/counterarc/optimizers/gepa_backend.py`](../../src/counterarc/optimizers/gepa_backend.py)
- Unified `EnvironmentPackage`, `PluginRegistry`, and `BenchmarkSuite`: [`src/counterarc/suite/package.py`](../../src/counterarc/suite/package.py), [`src/counterarc/suite/registry.py`](../../src/counterarc/suite/registry.py), [`src/counterarc/suite/harness.py`](../../src/counterarc/suite/harness.py)

---

**Previous**: [Chapter 6 — Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory](ch06_league_evaluation_and_game_theory.md) | **Next**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md)
