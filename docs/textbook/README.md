# CounterArc: Principles of Epistemic Multi-Agent Reasoning and Reflective Harness Evolution

*A Graduate-Level Conceptual Guide to the CounterArc Architecture*

---

## Preface

Imagine seating five frontier language models around a table to play a game of hidden loyalties, pairing two cooperative agents against an eavesdropping adversary to transmit coded messages in plain sight, placing two players across a heads-up poker table with exact Nash baselines, or seating four sovereign powers around a diplomacy map with bilateral private channels and a public summit. At first glance, modern language models seem tailor-made for such worlds: they read instructions fluently, argue persuasively, and reason flexibly over unstructured text. Yet the moment we move from **perfect-information** benchmarks—where every participant sees the same board—to **asymmetric, imperfect-information** environments, standard prompt-driven agents unravel in surprisingly systematic ways.

When an off-the-shelf language model is dropped into a strategic multi-agent setting with nothing more than a private role prompt and a flat, rolling transcript of public messages, four characteristic failure modes emerge almost immediately:

1. **Epistemic leakage and fragile-role exposure**: revealing private knowledge not only through blatant confessions, but through subtle presuppositions, loaded questions, or actions that make sense *only* to someone holding a secret—exposing fragile roles such as Merlin to terminal assassination.
2. **Uncalibrated inference**: treating erratic guesses, polite consensus-following, cheap-talk repetitions, broken promises, and sharp strategic tells as equally weighty evidence—causing beliefs to whipsaw on noise or stall in confusion.
3. **Coordination collapse**: symmetric allies colliding on simultaneous tasks (such as two undercover saboteurs both playing a sabotage card when only one was needed) because identical policies facing identical prompts cannot break symmetry without tipping off the table.
4. **Non-stationarity, reward hacking, and steganographic drift**: overfitting to a single training opponent, corrupting general-sum PSRO payoff tensors, slipping comment-only no-ops or fallback speech past loose evaluation scripts, or drifting during self-play into unnatural codeword shorthand or hidden acrostics.

Why do these four failures co-occur so reliably? Because a flat transcript collapses three fundamentally different things—*what is privately true*, *what is publicly defensible to a skeptical observer*, and *how strategic agents adapt over time*—into a single undifferentiated stream of tokens. Asking one autoregressive forward pass to untangle all three at once is asking the model to do combinatorial bookkeeping, game-theoretic lookahead, and zero-leak censorship implicitly inside its attention heads.

**CounterArc** takes a different path. Rather than hard-coding brittle heuristics for a single game, or hoping raw model weights will implicitly simulate Bayesian game theory, CounterArc constructs a **domain-general epistemic cognitive architecture** coupled with a **topology-aware empirical game-theoretic league**, a **zero-token offline replay and parameter-tuning pipeline**, and a **reflective, feasibility-gated multi-objective harness evolution loop**. Built strictly above the public `canonarc` world-state and epistemic-timeline API (`World.ephemeral()` and copy-on-write branching) in a **strict 5-layer import DAG**, CounterArc draws a crisp boundary between **immutable safety, topology, and decision invariants** (which never change) and a **bounded, declarative six-slot evolvable cognitive genome** (carrying frozen `PARAMS`/`PARAM_BOUNDS` contracts) that improves over generations from structured online traces, hindsight omniscient counterfactual post-mortems, and gated empirical evaluations.

### CounterArc Through Three Lenses: An Epistemic Cognitive Architecture Inside a Game-Theoretic Lab

Because CounterArc bridges cognitive agent design, multi-agent game theory, and hexagonal systems engineering, it helps to hold three concise, complementary descriptions of the system in mind:

- **Plain-English Lens**: *"A cognitive architecture that gives LLM agents Theory of Mind, leak-free memory, and game-theoretic planning across hidden-information games."*
- **Academic & Research Lens**: *"A domain-general epistemic cognitive architecture paired with an empirical game-theoretic evolution harness."*
- **Systems & Engineering Lens**: *"A 5-layer hexagonal cognitive runtime and tournament harness for imperfect-information multi-agent environments."*

In AI and cognitive science—from classical architectures such as ACT-R and Soar to modern language-agent taxonomies such as CoALA—a **cognitive architecture** specifies the fixed mental machinery of an agent, separating *how* memory, belief updating, planning, and communication interact from the rules of any single environment. Instead of treating an LLM prompt as the entire brain (the flat-transcript `A0` baseline), CounterArc treats the LLM as one component inside five dedicated cognitive faculties—**episodic & social memory** (`WorldMemoryAdapter`), **dual-space Theory-of-Mind belief tracking** (`HeterogeneousBeliefTracker`), **silent common-knowledge coordination** (`SymmetryCoordinator`), **executive signaling lookahead & selection** (`SpeculativeSignalingPlanner` + `FrontierActionSelector`), and **pragmatic, self-censored speech** (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)—parameterized by the six-slot cognitive genome (`DEFAULT_COGNITIVE_SCHEMA`) and logged into `EpisodeCognitiveTrace`.

Two architectural nuances sharpen how CounterArc differs from mainstream "LLM agent frameworks":

1. **An *Epistemic* (Theory-of-Mind) Cognitive Architecture, Not a Single-Agent Tool Loop**: Most popular LLM agent frameworks (ReAct, Reflexion, tool-calling state graphs) coordinate a single agent retrieving notes and invoking tools in a world without adversaries. CounterArc's cognitive design revolves entirely around **asymmetric information**—preventing private knowledge from leaking into public behavior while inferring what collaborators, spectators, and adversaries believe.
2. **One Agent's Mind (Layers 1–2) Wrapped Inside an Evolutionary & Game-Theoretic Laboratory (Layers 3–4)**:
   - **Layers 1–2 (`core` + `runtime`)** form the **epistemic cognitive architecture**—how one isolated seat perceives, updates beliefs, coordinates, plans, and speaks on a single turn (Part I of this book).
   - **Layers 3–4 (`league` + `critic` + `archive` + `optimizers`)** form the **empirical game-theoretic and evolutionary meta-harness**—pitting populations of cognitive genomes against one another under PSRO equilibria, running omniscient counterfactual post-mortems, and evolving bounded heuristics without letting domain rules leak inward (Part II of this book).
   - **Layer 5 (`suite` + `plugins` + `cli`)** connects concrete asymmetric-information domains across the hexagonal boundary (Part III of this book).

---

## How This Book Is Organized: The Three-Part Arc

Although each chapter can be consulted independently, the textbook is designed to be read as a continuous narrative divided into **three progressive movements**:

1. **Part I — Inside One Agent's Mind on One Turn (Chapters 1–4)**: We begin by isolating each participant inside its own physical epistemic timeline (`World.ephemeral()`, `fork()`) behind reflection-free ports (`EpisodeEnv`, `EpistemicParticipant`, and five optional `@runtime_checkable` sub-protocols including `CoarseLabelEnv`, `InfoSetSimulatorEnv`, `ProjectedFrontierEnv`, `CheckpointableEnv`, and `CompositionalActionEnv`), typed topologies (`GameTopology`), channels (`ChannelSpec`), anti-hindsight calibration timing (`StageSpec.calibration_timing`), and typed epistemic IR (Chapter 1); equip that participant with parallel `public`, `focal`, and opt-in subgroup/projected-adversary belief spaces (`--group-spaces {off,own,all}`, defaulting to `all`), **world-conditioned action likelihoods** (supporting retroactive inference), **credibility-weighted & echo-discounted `RelationalClaimOp` updates**, incoming opponent commitment-breach and cross-channel hypocrisy detection, and quantal-response likelihood synthesis (Chapter 2); show how those beliefs drive domain-neutral quota/partition symmetry coordination, two-step speculative signaling lookahead with **`terminal_utility` leaves**, **`FragileRoleSurvivalSpec` epistemic-exposure discounting** (enabling both Merlin camouflage and Servant decoy cover), credal-interval Pareto shielding, and frontier action selection (Chapter 3); and conclude the single-turn loop with **`preview_utterance` computed persuasion value**, audience-divergence-aware rhetorical posture (`discourse_policy.py`), and four-pillar verified speech with structured `speech_acts` auditing and fallback tracking (Chapter 4).
2. **Part II — From Single Turns to Evolvable, Scientifically Gated Populations (Chapters 5–7)**: Once a single agent can reason and speak safely, we ask how it can *improve* without reward hacking, no-op drift, or strategic collapse. We package tunable cognition into a declarative, sandboxed **six-slot cognitive genome** (`DEFAULT_COGNITIVE_SCHEMA`) with frozen `GEN0` `PARAMS`/`PARAM_BOUNDS` contracts, automatic communication-slot gating, a pure-math sandbox prelude, and a persistent `forkserver` worker pool with startup handshakes and error attribution (Chapter 5); evaluate candidates across topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`), paired statistics (McNemar, bootstrap CI, sign-flip), **Maurer–Pontil empirical-Bernstein / studentized-bootstrap sequential paired racing**, **stationary PSRO payoff tensors** with exact zero-sum Minimax / general-sum Max-Entropy CCE meta-solvers, **two-tier (Tier-A + Tier-B KL/acrostic) `FrozenListenerGate`** anti-steganography, **dossier-guided held-out unilateral regret (`ApproxNashConv`)**, and deterministic nested parallel execution (Chapter 6); and close the learning loop with **hindsight omniscient counterfactual post-mortems** (4-branch slot attribution), **Rung-0 zero-token behavioral equivalence gates**, **Deb feasibility-first Pareto selection**, **UCB + NSGA-II crowding multi-child evolution & crossover**, **zero-LLM offline trace-replay OPE + LHS/Sep-CMA-ES `PARAMS` tuning**, **grouped `.py`-vs-`.md` Slot Shapley ablations**, and a **6-gate `counterarc build-report`** publication pipeline (Chapter 7).
3. **Part III — Domain-Generality and Empirical Forensics in Action (Chapters 8–14)**: Finally, we watch the exact same unmodified core run four structurally distinct multi-agent benchmarks—5-to-7-player social deduction with Merlin camouflage & partial adversary projections in **Avalon** (Chapter 8), 3-player cooperative semantic encryption in **Decrypto**, exact 288-infoset `CFR+` / `NashConv` poker in **Leduc Hold'em**, and general-sum bilateral-press negotiation in **Welfare Mini-Diplomacy** (Chapter 9)—before examining empirical benchmark campaigns and metric atlases in Chapters 10–14 (`docs/benchmarks/`).

### Suggested Reading Tracks

- **First-Time Conceptual Read**: Follow Chapters 1 $\to$ 4 in order, paying special attention to the *Worked Walkthroughs*, *Figures*, and *Intuition* paragraphs before dwelling on edge-case formulas; then read Chapters 5–9 to see how sandboxing, empirical game theory, reflective evolution, and environment packages close the loop.
- **Game Theory & Empirical Evaluation Focus**: Skim Section 1.4, read Chapters 2, 3, and 6 in depth (especially sequential racing, stationary PSRO, Tier-B KL anti-cipher, and held-out regret), and study Chapters 8–14 (including exact Leduc `NashConv` and the 6-gate `build-report` pipeline).
- **Environment Plugin Author's Track**: Read Chapter 1 (5-layer DAG, `EpisodeEnv`, optional sub-protocols, typed epistemic IR, and visibility scopes), Section 4.4 (deterministic sanitizers), Section 7.6 (`EnvironmentPackage` & `PluginRegistry`), and Chapters 8–9 side by side as concrete adapter blueprints across all four built-in domains.

---

## Narrative Thread: One Turn and One Generation at a Glance

Before examining each subsystem under a microscope, it helps to hold the life cycle of **one decision turn** and **one evolutionary generation** in mind:

1. **Perceive (`observe`)**: An environment plugin (`EpisodeEnv`) emits typed `ObservationEvent`s tagged as `public`, `group`, or `chain` carrying six discriminated-union `epistemic_ops` (`ActionLikelihoodOp`—optionally world-conditioned—`SubsetConstraintOp`, `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, `CommitmentObservedOp`, and `RelationalClaimOp`). The match driver (`drive_match`) enforces anti-hindsight `calibration_timing` (`pre_observe` by default), scores both fine-grained and optional `CoarseLabelEnv` (Side Brier) calibration via `CalibrationEvaluator`, filters events so Seat $i$'s private `WorldMemoryAdapter` (`World.ephemeral()`) receives *only* what Seat $i$ is entitled to perceive, detects opponent commitment breaches and cross-channel `facade_reversal` hypocrisy via `ContradictionDetector`, and injects a read-only seat `BeliefView` into `env.legal_actions(...)` and `env.communication_goals(...)` (Chapters 1 & 2).
2. **Update Beliefs (`HeterogeneousBeliefTracker`)**: Hard `SubsetConstraintOp`s prune impossible worlds and reset `_ClaimHistoryLedger`; binomial count likelihoods and Markov transitions update dynamic spaces; soft `ActionLikelihoodOp`s (including world-conditioned likelihoods whose $L_1$ consensus component is strictly marginalized over `public_space`) and credibility-weighted, echo-discounted `RelationalClaimOp`s update *what the public table should believe* ($P_{\text{pub}}$), *what Seat $i$ privately believes* ($P_{\text{foc}}^{(i)}$), and any active *subgroup or projected adversary spaces* ($P_G$, with isolated per-space behavioral weights, action ledgers, and claim ledgers). Core skips forced 1-choice moves, owns strictly normalized $L_0/L_1/L_2$ actor-mixture updates, supports `snapshot()`/`fork()` zero-shared-state cloning, and delegates bounded step-level tempering to `likelihood_modulator.py` (Chapter 2).
3. **Coordinate, Look Ahead & Select (`SymmetryCoordinator` + `SpeculativeSignalingPlanner` + `FrontierActionSelector`)**: If Seat $i$ belongs to an active `scope="group"` coalition overlapping the public eligible roster on a simultaneous task, a SHA-256 hash of public history rotates the coalition ranking to resolve typed `QuotaCoordinationSpec` or `PartitionCoordinationSpec` directives silently (and strictly constrains the selector). Across legal `ActionCandidate`s, the planner weighs immediate public/adversary exposure and self-commitment breaches against approval-weighted continuation (`leaf_evaluator.py` for non-terminal leaves; direct `terminal_utility` for terminal moves) discounted by **`FragileRoleSurvivalSpec`** adversary identification risk—simultaneously motivating fragile-role camouflage and allied decoy cover—while Core removes catastrophic (`SubsetZeroGuard`) moves and runs an exact credal-interval Pareto shield parameterized by `frontier_policy.py` before handing the ranked frontier to `FrontierActionSelector` (Chapter 3).
4. **Preview Persuasion, Appraise Posture, Frame, Verify & Speak (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)**: On communication stages (`stage.channel is not None` or `modality in {"communication", "joint"}`), `CrediblePersuasionFramer` forks the belief tracker via `preview_utterance` to compute each goal's expected audience alignment delta, fragile-role identification risk delta, and lock-in cost; `discourse_policy.py` computes a quantitative `DiscoursePosture` from focal-vs-audience belief divergence and recipient breach rates; `VerifiedSpeechPipeline` drafts Best-of-$N$ structured utterances (`speech` + `speech_acts`) with `persuasion_framer.md`, audits drafts and `speech_acts` against four hard verification rules and a deterministic sanitizer, tracks `is_fallback` separately from sanitizations, trims commitments to budget, and records every preflight attempt into `EpisodeCognitiveTrace` (Chapter 4).
5. **Compete, Race, Audit, Tune & Evolve (`BenchmarkSuite` + `MetaGameLeague` + `EpistemicCritic` + `LocalParetoBackend`)**: Across topology-dispatched rotations executed deterministically with deal-level and optional nested actor-level concurrency (`ParallelMatchExecutor` + `InferenceSession`), `DuplicateMatchRunner` collects seat-scoped `SeatOutcome`s, paired statistics, and Tier-A/Tier-B `FrozenListenerGate` verdicts while `MetaGameLeague` maintains stationary PSRO payoff tensors and Minimax / Max-Entropy CCE mixtures (Chapter 6). Afterward, `EpistemicCritic` runs **hindsight omniscient counterfactual attribution** and dual gap-trajectory replay to route fixes to the six slots; `Rung0BehavioralGate` rejects AST/behavioral no-ops at zero token cost; `OfflineTraceEvaluator` + `ParamsTuner` (LHS + Sep-CMA-ES) tune frozen `PARAMS` purely offline; sequential paired racing prunes weak children early under Deb feasibility-first selection; `counterarc ablate` attributes gains via grouped `.py`-vs-`.md` Slot Shapley; and `counterarc build-report` enforces six hard integrity gates before publishing tables (Chapters 5 & 7).

---

## System Architecture Overview (Strict 5-Layer DAG)

```mermaid
flowchart TB
    subgraph L5["Layer 5: Suite, Plugins & CLI"]
        CLI["CLI (crossplay, evolve, ablate, exploit,\nnash-conv, build-report, inspect-archive)"]
        SUITE["BenchmarkSuite, PluginRegistry, ParallelMatchExecutor,\nDeal Cache, Slot Shapley Ablation & 6-Gate Report Builder"]
        PKG["EnvironmentPackages (EpisodeEnv)\nAvalon, Decrypto, Leduc (CFR+ / Exact NashConv), Welfare Diplomacy"]
    end

    subgraph L4["Layer 4: Critic, Archive & Optimizers"]
        CR["EpistemicCritic (Hindsight Counterfactuals +\n6-Slot Routing) & RLVRExporter"]
        AR["TraceArchive (payload_bank, rejected_diffs),\nRung0BehavioralGate & MetaHarnessProposer"]
        OPT["EvolutionBackend (Deb-Feasible Multi-Child LocalPareto,\nOfflineTraceEvaluator, LHS+CMA-ES ParamsTuner, Isolated GEPA)"]
    end

    subgraph L3["Layer 3: Empirical Game Theory (League)"]
        ROT["RotationDesign (FactionSwap /\nFocalFactionRotation / ProfileTable)"]
        DM["DuplicateMatchRunner, Paired Stats\n& Empirical-Bernstein / Bootstrap Paired Racing"]
        MG["Stationary MetaGameLeague (ZeroSumMinimax /\nMaxEntropyCCE) & Dossier/Held-Out Regret"]
        AC["2-Tier FrozenListenerGate\n(Tier-A Public+Group + Tier-B KL/Acrostic Probe)"]
    end

    subgraph L2["Layer 2: Per-Seat 6-Slot Cognitive Runtime"]
        MEM["WorldMemoryAdapter (World.ephemeral + fork)\n& Breach / Cross-Channel Hypocrisy Detector"]
        BEL["HeterogeneousBeliefTracker (fork, Multi-Space,\nConditioned Likelihoods, RelationalClaimOp, Preview)"]
        CRD["SymmetryCoordinator\n(Quota / Partition SHA-256 Rotation)"]
        PLN["SpeculativeSignalingPlanner (terminal_utility,\nFragileRoleSurvivalSpec, Credal Shield) & Selector"]
        SPC["CrediblePersuasionFramer (Computed Persuasion)\n& VerifiedSpeechPipeline (acts_verifier, is_fallback)"]
        TRC["EpisodeCognitiveTrace (belief_eval_specs,\nleaf_payloads, modulation_records)"]
    end

    subgraph L1["Layer 1: Core Contracts & Safety Kernel"]
        IR["GameTopology, ChannelSpec, StageSpec,\nTyped Epistemic IR & Reflection-Free Sub-Protocols"]
        SCH["6-Slot GenomeSchema (Frozen PARAMS/PARAM_BOUNDS)\n& Persistent forkserver Sandbox + Math Prelude"]
        DRV["Anti-Hindsight drive_match (Parallel Simultaneous),\nFine+Coarse Calibration, QBR & Thread-Safe LLMClient"]
    end

    CLI --> SUITE
    PKG --> SUITE
    SUITE --> L4
    SUITE --> L3
    SUITE --> L2
    L4 --> L1
    L3 --> L1
    L2 --> L1
    PKG --> L1
```

---

## Table of Contents

| Chapter | Title | Core Concepts Covered |
| :--- | :--- | :--- |
| **[Chapter 1](ch01_foundations_and_architecture.md)** | **Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation** | Imperfect-information failure modes, strict 5-layer DAG & 12 static CI invariants, reflection-free ports (`EpisodeEnv`, `EpistemicParticipant`) and 5 optional `@runtime_checkable` sub-protocols (`CoarseLabelEnv`, `InfoSetSimulatorEnv`, `ProjectedFrontierEnv`, `CheckpointableEnv`, `CompositionalActionEnv`), `GameTopology`, `ChannelSpec`/`StageSpec` (`calibration_timing`), typed epistemic IR (6 `BeliefUpdateOp` variants incl. `RelationalClaimOp`, `FragileRoleSurvivalSpec`, `terminal_utility`, `extract_relational_stances`), visibility scopes, per-seat `World.ephemeral()` isolation, anti-hindsight fine + coarse `CalibrationEvaluator`, parallel simultaneous dispatch, thread-safe `LLMClient`/`InferenceSession`. |
| **[Chapter 2](ch02_dual_space_belief_tracking.md)** | **Dual-Space Epistemic States and Heterogeneous Bayesian Filtering** | Public vs. focal belief spaces, opt-in subgroup & projected adversary lattices (`GroupSpaceSpec`, `--group-spaces {off,own,all}`), `TrackerSnapshot`/`fork()` & `MemorySnapshot`/`fork()`, hard `SubsetConstraintOp`, binomial `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, **world-conditioned action likelihoods** (and retroactive inference), **credibility-weighted & echo-discounted `RelationalClaimOp` updates** (`_ClaimHistoryLedger`), `UtterancePreview` / `preview_utterance` & `_identification_risk`, opponent commitment-breach and cross-channel `facade_reversal` hypocrisy tracking, `QuantalLikelihoodSynthesizer`, normalized $L_0/L_1/L_2$ mixtures & 5-control tempered modulation (`likelihood_modulator.py`), forced-action skipping, Beta-Bernoulli approval propensities, Bayes factors, TV shift, prior-capacity entropy gating. |
| **[Chapter 3](ch03_coordination_and_signaling.md)** | **Common-Knowledge Coordination, Speculative Signaling, and Action Selection** | Simultaneous symmetry breaking, `SymmetryCoordinator` (`active_groups()` intersection + SHA-256 rotation + strict selector enforcement for `QuotaCoordinationSpec`/`PartitionCoordinationSpec`), two-step signaling appraisal, transactional `timeline.speculate()`, commitment-breach auditing, **direct `terminal_utility` leaves** vs. non-terminal `leaf_evaluator.py` (`PointLeafSpec`/`CredalLeafSpec`/`SubsetThresholdLeafSpec`), **`FragileRoleSurvivalSpec` survival discounting** (Merlin camouflage + Servant decoy cover), Core credal-interval Pareto shield (`SubsetZeroGuard`, `frontier_policy.py` 7 controls + reserved `"exploration"` axis), `FrontierActionSelector`, expanded `PlannerTurnTrace`. |
| **[Chapter 4](ch04_credible_persuasion_and_verified_speech.md)** | **Credible Persuasion, Discourse Policy, and Verified Speech** | Private utility vs. audience plausibility, **`preview_utterance` computed persuasion value** (alignment gain, fragile-role identification delta, lock-in cost), quantitative rhetorical posture via `discourse_policy.py` (`DiscoursePosture`), channel-recipient breach scoping, speech-only `persuasion_framer.md` & `requires_communication` gating, harness-scaffolding confidentiality, public-only evidence retrieval, `VerifiedSpeechPipeline`, structured `SpeechActSpec` & `acts_verifier`, `CommitmentParser`, four hard verification rules, Best-of-$N$ posture-ranked drafting, deterministic sanitization, `is_fallback` tracking & `Clean_Draft_Rate`. |
| **[Chapter 5](ch05_bounded_genomes_and_sandboxing.md)** | **Bounded Six-Slot Genomes and Sandboxed Program Execution** | Immutable Core safety & decision invariants vs. evolvable cognition, declarative `SlotSpec` & `GenomeSchema` (`DEFAULT_COGNITIVE_SCHEMA`) for the six-slot `HarnessGenome`, **frozen `GEN0` `PARAMS`/`PARAM_BOUNDS` contract** (`extract_slot_params`, `replace_slot_params`, `validate_params_header`), channel-aware communication-slot gating, content-addressed SHA-256 immutability, Generation-0 priors, six-function pure-math sandbox prelude, static AST + generic declarative `validate_runtime`, restricted namespaces, POSIX timer & **persistent `forkserver` worker pool** with startup handshake and structured error attribution. |
| **[Chapter 6](ch06_league_evaluation_and_game_theory.md)** | **Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory** | Topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`), strictly seat-scoped `PopulationAggregate` (`side_brier_score`, `speech_fallback_rate`, `efficiency_neg_log_tokens`), paired statistics (`two_sided_mcnemar_p`, `paired_bootstrap_ci`, `paired_sign_flip_p`), **sequential paired racing** (Maurer–Pontil empirical Bernstein & studentized bootstrap), **stationary PSRO payoff tensors** & `MetaGameLeague` (`ZeroSumMinimaxSolver` / `MaxEntropyCCESolver`), **2-tier `FrozenListenerGate`** (Tier-A public+group + Tier-B acrostic/KL probe), **dossier-guided held-out `UnilateralRegretEvaluator`** (`ApproxNashConv` + Spearman rank calibration), deterministic `ParallelMatchExecutor` & nested actor concurrency. |
| **[Chapter 7](ch07_epistemic_critics_and_harness_evolution.md)** | **Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution** | Online `EpisodeCognitiveTrace` (`belief_eval_specs`, `leaf_payloads`, `modulation_records`), **hindsight omniscient counterfactual critic** (4-branch slot attribution) + filtered dual gap-trajectory replay, 6-slot deterministic credit assignment, **`Rung0BehavioralGate`** (AST/canonical hashing, `payload_bank.json` unwrapping), immutable `TraceArchive`, `MetaHarnessProposer`, **Deb feasibility-first selection**, **UCB + NSGA-II crowding multi-child `LocalParetoBackend`** (crossover, regret-weighted mutation masks, racing), **zero-LLM `OfflineTraceEvaluator` OPE** & **LHS + Sep-CMA-ES `ParamsTuner`**, isolated `GepaEvolutionBackend`, `EnvironmentPackage`/`PluginRegistry`/`BenchmarkSuite`, **grouped `.py`-vs-`.md` Slot Shapley (`counterarc ablate`)**, **6-gate `counterarc build-report`**, and dense `RLVRExporter`. |
| **[Chapter 8](ch08_case_study_avalon_plugin.md)** | **Case Study: The Avalon Imperfect-Information Benchmark** | Translating social-deduction rules to `EpisodeEnv` (`team_zero_sum`, `("resistance", "spies")`), mandatory public `discussion` channel, Night-0 visibility & **zero-leak partial adversary projections under Mordred/Oberon**, **world-conditioned action likelihoods** (and retroactive inference), **`FragileRoleSurvivalSpec` Merlin camouflage & Servant decoy cover**, discussion **`RelationalClaimOp` extraction**, belief-view `p_merlin` terminal utility, **`CoarseLabelEnv` (Side Brier)** & `_BinarySideBeliefView` anchors, `EnvironmentPackage` (`avalon_merlin_camouflage` rule), disjoint splits, five-objective evaluation, and full v2 CLI workflows. |
| **[Chapter 9](ch09_case_study_decrypto_plugin.md)** | **Case Study: Decrypto and Multi-Domain Plugin Architecture (Leduc Hold'em & Welfare Diplomacy)** | Validating domain-generality across three structurally distinct game families: **Decrypto** (`team_zero_sum`, `clue_broadcast`, three-tier `group:encoder\|decoder` & `group:interceptor`, POV-strict Interceptor invariance, internal 24-code Brier, Hungarian/A0 anchors), **Leduc Hold'em** (`zero_sum`, card-removal `SubsetConstraintOp`, 3-rank equivalence calibration, free-fold catastrophe, `CFR+` oracle, exact 288-infoset prefix-tree `counterarc nash-conv` via `fork()`), and **Welfare Mini-Diplomacy** (`general_sum`, `triad_3p`/`quad_4p`, bilateral `press` + public `summit`, `MarkovTransitionOp` stance drift, bilateral-vs-summit hypocrisy detection, `root_nash_welfare`), plus four-domain synthesis. |
| **[Chapter 10](../benchmarks/ch10_empirical_findings_and_genome_forensics.md)** | **Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons** | Archived empirical benchmark campaigns, zero-shot scaling curves, multi-generation GEPA learning trajectories, evolved genome forensics, and cross-model transfer diagnostics. |
| **[Chapter 11](../benchmarks/avalon/ch11_avalon_benchmark_atlas_and_metrics.md)** | **Understanding the Avalon Benchmark: An Intuitive Guide to Metrics and Final Results** | Intuitive metric guide and `v2.2` empirical benchmark atlas for *Avalon*. |
| **[Chapter 12](../benchmarks/decrypto/ch12_decrypto_benchmark_atlas_and_metrics.md)** | **Understanding the Decrypto Benchmark: An Intuitive Guide to Metrics and Final Results** | Intuitive metric guide and empirical benchmark atlas for *Decrypto*. |
| **[Chapter 13](../benchmarks/leduc/ch13_leduc_benchmark_atlas_and_metrics.md)** | **Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and v2.2 Results** | Intuitive metric guide and `v2.2` empirical benchmark atlas for *Leduc Hold'em*. |
| **[Chapter 14](../benchmarks/welfare_diplomacy/ch14_welfare_diplomacy_atlas.md)** | **Understanding the Welfare Diplomacy Benchmark: General-Sum PSRO, Bilateral Hypocrisy, and v2 Atlas** | General-sum $N \ge 3$ diplomacy, bilateral-vs-summit hypocrisy detection, stationary PSRO payoff tensors, and clean v2 gated baselines. |

---

## Notation Conventions

Throughout this textbook, every formal equation is accompanied by a plain-language interpretation. When reading derivations across chapters, the following unified notation applies:

| Symbol | Meaning | Intuitive Role |
| :--- | :--- | :--- |
| $\mathcal{N} = \{1, \dots, n\}$ | Finite set of participants (seats) in a match. | Who is sitting around the table. |
| $\mathcal{F}$ | Finite set of factions in a `GameTopology` (e.g., `("resistance", "spies")`, `("encryptor", "interceptor")`, `("player_0", "player_1")`, or $N$ sovereign powers). | Who competes or cooperates over utility. |
| $\mathcal{L}$ | Finite set of hidden role, card, stance, or behavioral-style labels. | The hidden types an agent might hold. |
| $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$ | Finite set of valid joint hidden-state assignments (worlds). | Every complete "who-is-what" configuration consistent with the rules. |
| $P_{\text{pub}}(\omega), \; P_G(\omega), \; P_{\text{foc}}^{(i)}(\omega)$ | Probability distributions over $\Omega$ in the public space, opt-in subgroup/adversary space $G \subset \mathcal{N}$, and seat $i$'s private focal space. | *What a neutral spectator, an intermediate coalition or adversary, and seat $i$ privately believe*. |
| $\Delta^{k}$ | The $k$-dimensional probability simplex $\{x \in \mathbb{R}_{\ge 0}^{k+1} : \sum_m x_m = 1\}$. | A valid probability distribution over $k+1$ discrete choices. |
| $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2$ | Per-actor mixture weights over $L_0$ (uniform), $L_1$ (public-consensus), and $L_2$ (strategic). | Online profile of *how* actor $j$ behaves (erratic, imitative, or informed). |
| $\alpha_j \in (0, 1)$ | Online Beta-Bernoulli approval propensity estimate for actor $j$. | How cooperative or agreeable actor $j$ has been on votes so far. |
| $\text{TV}(P, Q) \in [0, 1]$ | Average per-entity total-variation distance between two marginal belief tables. | How sharply an action or utterance shifts an observer's beliefs, or how far focal and audience beliefs diverge. |
| $p_{\text{id}} \in [0, 1]$ | Expected fragile-role identification risk $\max_S \sum_e P_{\text{foc}}(e \in L_{\text{frag}}) P_S(e \in L_{\text{frag}})$. | Expected probability that an adversary correctly identifies the seat holding a fragile hidden role. |
| $H_{\text{cap}}(P) \in [0, 1]$ | Prior-capacity-normalized Shannon entropy of a `ConstraintSpace` distribution. | Overall uncertainty ($0 =$ certainty, $1 =$ prior capacity). |
| $M^{(f)} \in [0, 1]^{K \times K}$ | Empirical normalized-utility payoff matrix for faction $f \in \mathcal{F}$ over a league pool of size $K$. | Faction-indexed head-to-head empirical performance tables. |
| $\sigma \in \Delta^{K-1}$ or $\Sigma \in \Delta^{K^2 - 1}$ | Equilibrium mixture weights (Minimax LP for zero-sum; Max-Entropy CCE joint distribution for general-sum). | Game-theoretically balanced opponent sampling weights. |
| $\mathcal{G} = (s_1, \dots, s_6)$ | A six-slot immutable `HarnessGenome` governed by declarative `SlotSpec` contracts and frozen `PARAMS`/`PARAM_BOUNDS`. | The bounded "DNA" of an agent (four pure Python functions + two Markdown guides). |

---

**Next**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation](ch01_foundations_and_architecture.md)
