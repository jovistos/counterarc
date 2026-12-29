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

1. **Part I — Inside One Agent's Mind on One Turn (Chapters 1–4)**: We isolate each participant inside its own physical epistemic timeline (`World.ephemeral()`, `fork()`) behind reflection-free ports (`EpisodeEnv`, `EpistemicParticipant`, five primary optional `@runtime_checkable` sub-protocols plus three turn-wiring protocols: `EmbedderAwareEnv`, `SpeechPreviewEnv`, and `ActorStimulusEnv`), typed topologies (`GameTopology`), channels (`ChannelSpec` with `discourse_mode`), anti-hindsight calibration (`StageSpec.calibration_timing`), and typed epistemic IR (`OutcomeBranchSpec.observation_op`, `frontier_enforcement`, `supersedes_kind`) (Chapter 1); equip that seat with dual `public`/`focal` and opt-in subgroup/projected-adversary belief spaces (`--group-spaces {off,own,all}`, defaulting to `all`), world-conditioned action likelihoods, scale-invariant prior-predictive surprisal, credibility-weighted & echo-discounted `RelationalClaimOp` updates, zero-LLM `appraise_speech_ops` speech appraisal, superseding turn-state memory, opponent breach/hypocrisy detection, and quantal-response synthesis (Chapter 2); drive silent quota/partition coordination, two-step speculative signaling lookahead with `terminal_utility` leaves, exact mutual-information Value of Information (`expected_info_gain`), `FragileRoleSurvivalSpec` exposure discounting (Merlin camouflage and Servant decoy cover), credal-interval Pareto shielding, advisory frontier enforcement, credal tie-set quantal frontier mixing (`--frontier-mix-tau`), and two-compartment `private_plan` action selection (Chapter 3); and close the turn loop with `preview_utterance` persuasion scoring, `discourse_mode`-aware framing, audience-aware rhetorical posture (`discourse_policy.py`), and four-pillar verified speech with two-compartment `private_plan` drafting, zero-LLM `SpeechPreviewEnv` Best-of-$N$ reranking, prior-trigram anti-repetition, structured `speech_acts`, and `is_fallback` auditing (Chapter 4).
2. **Part II — From Single Turns to Evolvable, Scientifically Gated Populations (Chapters 5–7)**: Once a single agent can reason and speak safely, we package tunable cognition into a declarative, sandboxed **six-slot cognitive genome** (`DEFAULT_COGNITIVE_SCHEMA`) with frozen `GEN0` `PARAMS`/`PARAM_BOUNDS` contracts, automatic communication-slot gating, a pure-math prelude, and a persistent `forkserver` worker pool (Chapter 5); evaluate candidates across topology-dispatched and declarative rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `CoalitionDefenseRotationDesign`, `HomogeneousSelfPlayDesign`, `ProfileTableDesign`), paired significance tests, empirical-Bernstein / studentized-bootstrap sequential racing, stationary PSRO payoff tensors (Minimax / Max-Entropy CCE), two-tier `FrozenListenerGate` anti-steganography (with two-utterance boilerplate-echo detection), held-out unilateral regret (`ApproxNashConv`), and deterministic parallel execution (Chapter 6); and close the learning loop with hindsight omniscient counterfactual post-mortems, zero-token `Rung0BehavioralGate` checks, Deb feasibility-first multi-child evolution (`LocalParetoBackend` & `.py`/`.md`-interleaved isolated `GepaEvolutionBackend`), offline OPE + LHS/Sep-CMA-ES `PARAMS` tuning, grouped `.py`-vs-`.md` Slot Shapley ablations, and the 6-gate `counterarc build-report` pipeline (Chapter 7).
3. **Part III — Domain-Generality and Empirical Forensics in Action (Chapters 8–14)**: We run the exact same unmodified core across four structurally distinct benchmarks—social deduction with Merlin camouflage, partial adversary projections, & `SpeechPreviewEnv` in **Avalon** (Chapter 8), semantic encryption with `signaling` mode, `CredalLeafSpec`, advisory guesses, & `Stealth_Rate` in **Decrypto**, exact 288-infoset `CFR+` / mixed-strategy `NashConv` poker with `CredalLeafSpec` & response-branch VoI in **Leduc Hold'em**, and general-sum bilateral-press negotiation with final-winter terminal utilities & bilateral pledge/betrayal tracking in **Welfare Mini-Diplomacy** (Chapter 9)—before analyzing empirical benchmark campaigns and metric atlases in Chapters 10–14 (`docs/benchmarks/`).

### Suggested Reading Tracks

- **First-Time Conceptual Read**: Follow Chapters 1 $\to$ 4 in order, paying special attention to the *Worked Walkthroughs*, *Figures*, and *Intuition* paragraphs before dwelling on edge-case formulas; then read Chapters 5–9 to see how sandboxing, empirical game theory, reflective evolution, and environment packages close the loop.
- **Game Theory & Empirical Evaluation Focus**: Skim Section 1.4, read Chapters 2, 3, and 6 in depth (especially sequential racing, stationary PSRO, Tier-B KL anti-cipher, and held-out regret), and study Chapters 8–14 (including exact Leduc `NashConv` and the 6-gate `build-report` pipeline).
- **Environment Plugin Author's Track**: Read Chapter 1 (5-layer DAG, `EpisodeEnv`, optional sub-protocols, typed epistemic IR, and visibility scopes), Section 4.4 (deterministic sanitizers), Section 7.6 (`EnvironmentPackage` & `PluginRegistry`), and Chapters 8–9 side by side as concrete adapter blueprints across all four built-in domains.

---

## Narrative Thread: One Turn and One Generation at a Glance

Before examining each subsystem under a microscope, it helps to hold the life cycle of **one decision turn** and **one evolutionary generation** in mind:

1. **Perceive (`observe`)**: `EpisodeEnv` emits scoped `ObservationEvent`s (`public`, `group`, `chain`) carrying six typed `epistemic_ops`. The match referee (`drive_match`) enforces anti-hindsight `calibration_timing` (`pre_observe` by default), scores fine and optional `CoarseLabelEnv` (Side Brier) calibration via `CalibrationEvaluator`, delivers only seat-entitled events into each seat's isolated `WorldMemoryAdapter` (`World.ephemeral()`), logs opponent commitment breaches and cross-channel `facade_reversal` hypocrisy via `ContradictionDetector`, and passes a read-only `BeliefView` into `env.legal_actions(...)` and `env.communication_goals(...)` (Chapters 1 & 2).
2. **Update Beliefs (`HeterogeneousBeliefTracker`)**: Hard `SubsetConstraintOp`s prune impossible worlds and reset `_ClaimHistoryLedger`, while binomial counts, Markov transitions, world-conditioned `ActionLikelihoodOp`s, and credibility-weighted / echo-discounted `RelationalClaimOp`s update `public_space` ($P_{\text{pub}}$), `focal_space` ($P_{\text{foc}}^{(i)}$), and active subgroup/adversary spaces ($P_G$). Core skips forced 1-choice moves, computes scale-invariant prior-predictive observation surprisal, maintains strictly normalized $L_0/L_1/L_2$ actor mixtures, supports zero-shared-state `fork()` and `appraise_speech_ops()`, and delegates bounded tempering to `likelihood_modulator.py` (Chapter 2).
3. **Coordinate, Look Ahead & Select (`SymmetryCoordinator` + `SpeculativeSignalingPlanner` + `FrontierActionSelector`)**: On simultaneous coalition tasks, a SHA-256 rotation of public history resolves `QuotaCoordinationSpec` or `PartitionCoordinationSpec` directives silently. Across legal `ActionCandidate`s, the planner weighs immediate exposure and self-breaches against approval-weighted continuation (`leaf_evaluator.py` for non-terminal leaves; direct `terminal_utility` for terminal moves) discounted by `FragileRoleSurvivalSpec` adversary identification risk, computes exact mutual-information `expected_info_gain` (VoI), strips catastrophic (`SubsetZeroGuard`) moves, and applies the exact credal-interval Pareto shield (`frontier_policy.py`) before handing the frontier (hard or `advisory`) to `FrontierActionSelector` with two-compartment `private_plan` JSON reasoning and optional credal tie-set quantal mixing (`--frontier-mix-tau`) (Chapter 3).
4. **Frame, Verify & Speak (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)**: On communication stages (`stage.channel is not None` or `modality in {"communication", "joint"}`), `CrediblePersuasionFramer` forks the tracker via `preview_utterance` to score alignment gain, identification-risk delta, and lock-in cost while adapting to `ChannelSpec.discourse_mode`; `discourse_policy.py` computes a quantitative `DiscoursePosture` from focal-vs-audience divergence and recipient breach rates; and `VerifiedSpeechPipeline` drafts Best-of-$N$ two-compartment utterances (`private_plan` + `speech` + `speech_acts`) with `persuasion_framer.md`, enforces four hard verification rules plus deterministic sanitization, reranks survivors using zero-LLM `SpeechPreviewEnv` appraisal, sanitization penalties, and prior-trigram anti-repetition, and tracks `is_fallback` separately into `EpisodeCognitiveTrace` (Chapter 4).
5. **Compete, Audit, Tune & Evolve (`BenchmarkSuite` + `MetaGameLeague` + `EpistemicCritic` + `LocalParetoBackend`)**: Across topology-dispatched rotations with deterministic parallel execution (`ParallelMatchExecutor` + `InferenceSession`), `DuplicateMatchRunner` collects seat-scoped outcomes, paired statistics, and Tier-A/Tier-B `FrozenListenerGate` verdicts while `MetaGameLeague` maintains stationary PSRO payoff tensors and Minimax / Max-Entropy CCE equilibria (Chapter 6). Afterward, `EpistemicCritic` routes hindsight counterfactual fixes to the six slots, `Rung0BehavioralGate` filters AST/behavioral no-ops at zero token cost, `OfflineTraceEvaluator` + `ParamsTuner` tune `PARAMS` offline, sequential paired racing prunes weak children under Deb feasibility-first selection, `counterarc ablate` runs grouped `.py`-vs-`.md` Slot Shapley, and `counterarc build-report` enforces six publication integrity gates (Chapters 5 & 7).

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
    CLI --> L4
    CLI --> L1
    PKG --> SUITE
    SUITE --> L4
    SUITE --> L3
    SUITE --> L2
    SUITE --> L1
    L4 --> L1
    L3 --> L1
    L2 --> L1
    PKG --> L1
```

---

## Table of Contents

| Chapter | Title | Core Concepts Covered |
| :--- | :--- | :--- |
| **[Chapter 1](ch01_foundations_and_architecture.md)** | **Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation** | Imperfect-information failure modes, strict 5-layer DAG & 12 static CI invariants, reflection-free ports (`EpisodeEnv`, `EpistemicParticipant`) and 5 primary + 3 turn-wiring `@runtime_checkable` sub-protocols (`EmbedderAwareEnv`, `SpeechPreviewEnv`, `ActorStimulusEnv`), `GameTopology`, `ChannelSpec` (`discourse_mode`)/`StageSpec` (`calibration_timing`), typed epistemic IR (6 `BeliefUpdateOp` variants, `FragileRoleSurvivalSpec`, `terminal_utility`, `observation_op`, `frontier_enforcement`, `supersedes_kind`, `extract_relational_stances`), visibility scopes, per-seat `World.ephemeral()` isolation, anti-hindsight fine + coarse `CalibrationEvaluator`, parallel simultaneous dispatch, thread-safe `LLMClient`/`InferenceSession`. |
| **[Chapter 2](ch02_dual_space_belief_tracking.md)** | **Dual-Space Epistemic States and Heterogeneous Bayesian Filtering** | Public vs. focal belief spaces, opt-in subgroup & projected adversary lattices (`GroupSpaceSpec`, `--group-spaces {off,own,all}`), `TrackerSnapshot`/`fork()` & `MemorySnapshot`/`fork()`, superseding turn-state memory (`supersedes_kind`), hard `SubsetConstraintOp`, binomial `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, **world-conditioned action likelihoods** (and retroactive inference), **credibility-weighted & echo-discounted `RelationalClaimOp` updates** (`_ClaimHistoryLedger`), `UtterancePreview` / `preview_utterance`, **zero-LLM `appraise_speech_ops` (`SpeechEpistemicAppraisal`)**, `_identification_risk`, opponent commitment-breach & cross-channel `facade_reversal` hypocrisy tracking, `QuantalLikelihoodSynthesizer`, normalized $L_0/L_1/L_2$ mixtures, **scale-invariant prior-predictive observation surprisal** (36 telemetry features) & 5-control tempered modulation (`likelihood_modulator.py`), forced-action skipping, Beta-Bernoulli approval propensities, Bayes factors, TV shift, prior-capacity entropy gating. |
| **[Chapter 3](ch03_coordination_and_signaling.md)** | **Common-Knowledge Coordination, Speculative Signaling, and Action Selection** | Simultaneous symmetry breaking, `SymmetryCoordinator` (`active_groups()` intersection + SHA-256 rotation + strict selector enforcement for `QuotaCoordinationSpec`/`PartitionCoordinationSpec`), two-step signaling appraisal, transactional `timeline.speculate()`, commitment-breach auditing, **direct `terminal_utility` leaves** vs. non-terminal `leaf_evaluator.py` (`PointLeafSpec`/`CredalLeafSpec`/`SubsetThresholdLeafSpec`), **exact mutual-information Value of Information (`expected_info_gain`)**, **`FragileRoleSurvivalSpec` survival discounting** (Merlin camouflage + Servant decoy cover), Core credal-interval Pareto shield (`SubsetZeroGuard`, `frontier_policy.py` 7 controls + `"exploration"` axis), **advisory frontier enforcement**, **credal tie-set quantal frontier mixing (`quantal_frontier_distribution`, `--frontier-mix-tau`)**, `FrontierActionSelector` (credal-interval formatting, `actor_stimulus`, two-compartment `private_plan`), expanded `PlannerTurnTrace`. |
| **[Chapter 4](ch04_credible_persuasion_and_verified_speech.md)** | **Credible Persuasion, Discourse Policy, and Verified Speech** | Private utility vs. audience plausibility, **`preview_utterance` computed persuasion value** (alignment gain, fragile-role identification delta, lock-in cost), **`discourse_mode` framing** (`persuasion`/`signaling`/`negotiation`) & `actor_stimulus` injection, quantitative rhetorical posture via `discourse_policy.py` (`DiscoursePosture`), channel-recipient breach scoping, speech-only `persuasion_framer.md` & `requires_communication` gating, harness-scaffolding confidentiality, public-only evidence retrieval, `VerifiedSpeechPipeline`, **two-compartment `private_plan` drafting**, structured `SpeechActSpec` & `acts_verifier`, `CommitmentParser`, four hard verification rules, **zero-LLM `SpeechPreviewEnv` + sanitization-penalty + prior-trigram-overlap Best-of-$N$ reranking**, deterministic sanitization, `is_fallback` tracking & `Clean_Draft_Rate`. |
| **[Chapter 5](ch05_bounded_genomes_and_sandboxing.md)** | **Bounded Six-Slot Genomes and Sandboxed Program Execution** | Immutable Core safety & decision invariants vs. evolvable cognition, declarative `SlotSpec` & `GenomeSchema` (`DEFAULT_COGNITIVE_SCHEMA`) for the six-slot `HarnessGenome`, **frozen `GEN0` `PARAMS`/`PARAM_BOUNDS` contract** (`extract_slot_params`, `replace_slot_params`, `validate_params_header`), channel-aware communication-slot gating, content-addressed SHA-256 immutability, Generation-0 priors, six-function pure-math sandbox prelude, static AST + generic declarative `validate_runtime`, restricted namespaces, POSIX timer & **persistent `forkserver` worker pool** with startup handshake and structured error attribution. |
| **[Chapter 6](ch06_league_evaluation_and_game_theory.md)** | **Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory** | Topology-dispatched & declarative rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `CoalitionDefenseRotationDesign`, `HomogeneousSelfPlayDesign`, `ProfileTableDesign`; `--rotation-mode`, `--candidate-policy`), strictly seat-scoped `PopulationAggregate` (`side_brier_score`, `speech_fallback_rate`, `efficiency_neg_log_tokens`), paired statistics (`two_sided_mcnemar_p`, `paired_bootstrap_ci`, `paired_sign_flip_p`), **sequential paired racing** (Maurer–Pontil empirical Bernstein & studentized bootstrap), **stationary PSRO payoff tensors** & `MetaGameLeague` (`ZeroSumMinimaxSolver` / `MaxEntropyCCESolver`), **2-tier `FrozenListenerGate`** (Tier-A public+group + 2-utterance boilerplate-echo check + Tier-B acrostic/KL probe), **dossier-guided held-out `UnilateralRegretEvaluator`** (`ApproxNashConv` + Spearman rank calibration), deterministic `ParallelMatchExecutor` & nested actor concurrency. |
| **[Chapter 7](ch07_epistemic_critics_and_harness_evolution.md)** | **Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution** | Online `EpisodeCognitiveTrace` (`belief_eval_specs`, `leaf_payloads`, `modulation_records`, `private_plan`, `action_distribution`), **hindsight omniscient counterfactual critic** (4-branch slot attribution) + filtered dual gap-trajectory replay, 6-slot deterministic credit assignment, **`Rung0BehavioralGate`** (AST/canonical hashing, `payload_bank.json` unwrapping), immutable `TraceArchive`, `MetaHarnessProposer` (`--proposer-reasoning-effort`, 16k default token floor), **Deb feasibility-first selection**, **UCB + NSGA-II crowding multi-child `LocalParetoBackend`** (crossover, regret-weighted mutation masks, racing), **zero-LLM `OfflineTraceEvaluator` OPE** & **LHS + Sep-CMA-ES `ParamsTuner`**, `.py`/`.md`-interleaved isolated `GepaEvolutionBackend`, `EnvironmentPackage`/`PluginRegistry`/`BenchmarkSuite`, **grouped `.py`-vs-`.md` Slot Shapley (`counterarc ablate`)**, **6-gate `counterarc build-report`**, and dense `RLVRExporter`. |
| **[Chapter 8](ch08_case_study_avalon_plugin.md)** | **Case Study: The Avalon Imperfect-Information Benchmark** | Translating social-deduction rules to `EpisodeEnv` (`team_zero_sum`, `("resistance", "spies")`), mandatory public `discussion` channel, **`SpeechPreviewEnv` zero-LLM discussion reranking**, Night-0 visibility & **zero-leak partial adversary projections under Mordred/Oberon**, **world-conditioned action likelihoods** (and retroactive inference), **`FragileRoleSurvivalSpec` Merlin camouflage & Servant decoy cover**, discussion **`RelationalClaimOp` extraction**, belief-view `p_merlin` terminal utility, **`CoarseLabelEnv` (Side Brier)** & `_BinarySideBeliefView` anchors, `EnvironmentPackage` (`avalon_merlin_camouflage` rule), disjoint splits, five-objective evaluation, and full v2 CLI workflows. |
| **[Chapter 9](ch09_case_study_decrypto_plugin.md)** | **Case Study: Decrypto and Multi-Domain Plugin Architecture (Leduc Hold'em & Welfare Diplomacy)** | Validating domain-generality across three structurally distinct game families: **Decrypto** (`team_zero_sum`, `signaling` `clue_broadcast`, `EmbedderAwareEnv`/`SpeechPreviewEnv`/`ActorStimulusEnv`, `supersedes_kind`, `CredalLeafSpec` & `advisory` guesses, three-tier `group:encoder\|decoder` & `group:interceptor`, POV-strict Interceptor invariance, internal 24-code Brier, 6 objectives with `Stealth_Rate`, Hungarian/A0 anchors), **Leduc Hold'em** (`zero_sum`, card-removal `SubsetConstraintOp`, 3-rank equivalence calibration, `CredalLeafSpec`, zero terminal signaling preview, Round-0 raise VoI, free-fold catastrophe, `CFR+` oracle, exact 288-infoset mixed-strategy `counterarc nash-conv` via `fork()`), and **Welfare Mini-Diplomacy** (`general_sum`, peaceful-cooperation `baseline_utility`, relative outcomes, final-winter `terminal_utility`, bilateral `press` + public `summit`, `MarkovTransitionOp` stance drift, bilateral pledge/betrayal counters & cross-channel hypocrisy detection, `root_nash_welfare`), plus four-domain synthesis. |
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
