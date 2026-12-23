# CounterArc: Principles of Epistemic Multi-Agent Reasoning and Reflective Harness Evolution

*A Graduate-Level Conceptual Guide to the CounterArc Architecture*

---

## Preface

Imagine seating five frontier language models around a table to play a game of hidden loyalties, pairing two cooperative agents against an eavesdropping adversary to transmit coded messages in plain sight, or placing four sovereign powers around a diplomacy map with bilateral private channels and a public summit. At first glance, modern language models seem tailor-made for such worlds: they read instructions fluently, argue persuasively, and reason flexibly over unstructured text. Yet the moment we move from **perfect-information** benchmarks—where every participant sees the same board—to **asymmetric, imperfect-information** environments, standard prompt-driven agents unravel in surprisingly systematic ways.

When an off-the-shelf language model is dropped into a strategic multi-agent setting with nothing more than a private role prompt and a flat, rolling transcript of public messages, four characteristic failure modes emerge almost immediately:

1. **Epistemic leakage**: revealing private knowledge not only through blatant confessions, but through subtle presuppositions, loaded questions, or actions that make sense *only* to someone holding a secret.
2. **Uncalibrated inference**: treating erratic guesses, polite consensus-following, broken promises, and sharp strategic tells as equally weighty evidence—causing beliefs to whipsaw on noise or stall in confusion.
3. **Coordination collapse**: symmetric allies colliding on simultaneous tasks (such as two undercover saboteurs both playing a sabotage card when only one was needed) because identical policies facing identical prompts cannot break symmetry without tipping off the table.
4. **Non-stationarity and steganographic drift**: overfitting to the quirks of a single training opponent, cycling in non-transitive leagues, or drifting during self-play into unnatural codeword shorthand that defeats the spirit of natural-language interaction.

Why do these four failures co-occur so reliably? Because a flat transcript collapses three fundamentally different things—*what is privately true*, *what is publicly defensible to a skeptical observer*, and *how strategic agents adapt over time*—into a single undifferentiated stream of tokens. Asking one autoregressive forward pass to untangle all three at once is asking the model to do combinatorial bookkeeping, game-theoretic lookahead, and zero-leak censorship implicitly inside its attention heads.

**CounterArc** takes a different path. Rather than hard-coding brittle heuristics for a single game, or hoping raw model weights will implicitly simulate Bayesian game theory, CounterArc constructs a **domain-general epistemic reasoning runtime** coupled with a **topology-aware empirical game-theoretic league** and a **reflective, multi-objective harness evolution loop**. Built strictly above the public `canonarc` world-state and epistemic-timeline API in a **strict 5-layer import DAG**, CounterArc draws a crisp boundary between **immutable safety, topology, and decision invariants** (which never change) and a **bounded, declarative six-slot evolvable cognitive genome** (which improves over generations from structured online traces and epistemic post-mortems).

---

## How This Book Is Organized: The Three-Part Arc

Although each chapter can be consulted independently, the textbook is designed to be read as a continuous narrative divided into **three progressive movements**:

1. **Part I — Inside One Agent's Mind on One Turn (Chapters 1–4)**: We begin by isolating each participant inside its own physical epistemic timeline behind reflection-free ports (`EpisodeEnv`, `EpistemicParticipant`), typed topologies (`GameTopology`), channels (`ChannelSpec`), and typed epistemic IR (Chapter 1); equip that participant with parallel `public` and `focal` Bayesian belief distributions—plus opt-in subgroup and projected adversary belief spaces (`--group-spaces`), incoming opponent commitment-breach tracking, and quantal-response likelihood synthesis—to separate private truth, coalition knowledge, and public plausibility (Chapter 2); show how those beliefs drive domain-neutral quota/partition symmetry coordination, two-step speculative signaling lookahead, credal-interval Pareto shielding, and frontier action selection (Chapter 3); and conclude the single-turn loop by computing an audience-divergence-aware rhetorical posture (`discourse_policy.py`) so every public or channel utterance is persuasively framed, commitment-budgeted, and deterministically verified against leaks (Chapter 4).
2. **Part II — From Single Turns to Evolvable Populations (Chapters 5–7)**: Once a single agent can reason and speak safely, we ask how it can *improve* without reward hacking or strategic collapse. We package the runtime's tunable cognition into a declarative, sandboxed **six-slot cognitive genome** (`DEFAULT_COGNITIVE_SCHEMA`, with automatic communication-slot gating on silent decks and a pure-math sandbox prelude, Chapter 5); evaluate candidates fairly across topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`), paired statistics (McNemar, bootstrap CI, sign-flip), exact zero-sum Minimax / general-sum Max-Entropy CCE meta-solvers, channel-aware anti-steganography gates, unilateral regret (`ApproxNashConv`), and deterministic parallel execution (`ParallelMatchExecutor`, Chapter 6); and close the learning loop with a 6-slot epistemic critic over online `EpisodeCognitiveTrace` records and private worlds, immutable archives, interchangeable Pareto backends, and unified `EnvironmentPackage` / `BenchmarkSuite` orchestration (Chapter 7).
3. **Part III — Domain-Generality and Empirical Forensics in Action (Chapters 8–14)**: Finally, we watch the exact same unmodified core run structurally distinct multi-agent benchmarks—5-to-7-player social deduction in **Avalon** (Chapter 8), 3-player cooperative semantic encryption and adversarial codebreaking in **Decrypto** (Chapter 9), alongside **Leduc Hold'em Poker** and **Welfare Mini-Diplomacy** packaged on the exact same `EnvironmentPackage` interface—before examining empirical benchmark campaigns and metric atlases in Chapters 10–14.

### Suggested Reading Tracks

- **First-Time Conceptual Read**: Follow Chapters 1 $\to$ 4 in order, paying special attention to the *Worked Walkthroughs*, *Figures*, and *Intuition* paragraphs before dwelling on edge-case formulas; then read Chapters 5–9 to see how sandboxing, empirical game theory, reflective evolution, and environment packages close the loop.
- **Game Theory & Empirical Evaluation Focus**: Skim Section 1.4, read Chapters 2, 3, and 6 in depth, and study the empirical scaling, meta-game, and scorecard analyses in Chapters 8–14.
- **Environment Plugin Author's Track**: Read Chapter 1 (5-layer DAG, `EpisodeEnv`, typed epistemic IR, and visibility scopes), Section 4.4 (deterministic sanitizers), Section 7.5 (`EnvironmentPackage` & `PluginRegistry`), and Chapters 8–9 side by side as concrete adapter blueprints.

---

## Narrative Thread: One Turn and One Generation at a Glance

Before examining each subsystem under a microscope, it helps to hold the life cycle of **one decision turn** and **one evolutionary generation** in mind:

1. **Perceive (`observe`)**: An environment plugin (`EpisodeEnv`) emits typed `ObservationEvent`s tagged as `public`, `group`, or `chain` carrying discriminated-union `epistemic_ops` (`ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, `CommitmentObservedOp`). The match driver (`drive_match`) filters those events so Seat $i$'s private `WorldMemoryAdapter` (`canonarc.World`) receives *only* what Seat $i$ is entitled to perceive, parses incoming commitments, detects opponent commitment breaches, and exposes a read-only seat `BeliefView` back to `env.legal_actions(...)` while scoring step-level calibration via `CalibrationEvaluator` (Chapters 1 & 2).
2. **Update Beliefs (`HeterogeneousBeliefTracker`)**: Hard `SubsetConstraintOp`s prune impossible worlds; binomial count likelihoods and Markov transitions update dynamic spaces; soft `ActionLikelihoodOp`s update *what the public table should believe* ($P_{\text{pub}}$), *what Seat $i$ privately believes* ($P_{\text{foc}}^{(i)}$), and any active *subgroup or projected adversary spaces* ($P_G$, with isolated per-space behavioral weights and action ledgers). Core automatically skips forced 1-choice moves, owns strictly normalized $L_0/L_1/L_2$ actor-mixture updates, and delegates bounded step-level tempering (including breach-driven `mixture_decay` and mean-normalized `label_multipliers`) to `likelihood_modulator.py` (Chapter 2).
3. **Coordinate, Look Ahead & Select (`SymmetryCoordinator` + `SpeculativeSignalingPlanner` + `FrontierActionSelector`)**: If Seat $i$ belongs to an active `scope="group"` coalition overlapping the public eligible roster on a simultaneous task, a SHA-256 hash of public history rotates the coalition ranking to resolve typed `QuotaCoordinationSpec` or `PartitionCoordinationSpec` directives silently. Across legal `ActionCandidate`s, the planner weighs immediate public/adversary exposure and commitment breaches against approval-weighted non-terminal continuation (`leaf_evaluator.py`), while Core unconditionally removes catastrophic actions (including `SubsetZeroGuard`) and runs an exact credal-interval Pareto dominance shield parameterized by `frontier_policy.py` before handing the ranked frontier to `FrontierActionSelector` (Chapter 3).
4. **Appraise Posture, Frame, Verify & Speak (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)**: On communication stages (`stage.channel is not None` or `modality in {"communication", "joint"}`), `discourse_policy.py` computes a quantitative `DiscoursePosture` (plausibility weight, assertiveness, information density, commitment budget, observer-shift penalty) from focal-vs-audience belief divergence and recipient breach rates. `CrediblePersuasionFramer` selects an undominated goal and retrieves public-only evidence; `VerifiedSpeechPipeline` drafts Best-of-$N$ structured utterances with `persuasion_framer.md`, audits every draft against four hard verification rules and a deterministic sanitizer, trims commitments to budget, and records every preflight attempt into `EpisodeCognitiveTrace` (Chapter 4).
5. **Compete, Audit & Evolve (`BenchmarkSuite` + `DuplicateMatchRunner` + `MetaGameLeague` + `EpistemicCritic`)**: Across topology-dispatched rotations (executed inline or concurrently via `ParallelMatchExecutor` with isolated `InferenceSession`s), seat-scoped `SeatOutcome` utilities, paired statistics (McNemar, bootstrap CI, sign-flip), and channel-aware anti-cipher verdicts are aggregated against a Minimax or Max-Entropy CCE equilibrium mixture (Chapter 6). Afterward, `EpistemicCritic` replays private timelines alongside online `EpisodeCognitiveTrace` records and plugin `DiagnosticRule`s to route surgical fixes to the responsible slot of the six-slot genome (Chapters 5 & 7).

---

## System Architecture Overview (Strict 5-Layer DAG)

```mermaid
flowchart TB
    subgraph L5["Layer 5: Suite, Plugins & CLI"]
        CLI["CLI (crossplay, evolve, exploit, inspect-archive)"]
        SUITE["BenchmarkSuite, PluginRegistry &\nParallelMatchExecutor (P3a)"]
        PKG["EnvironmentPackages (EpisodeEnv)\nAvalon, Decrypto, Leduc, Welfare Diplomacy"]
    end

    subgraph L4["Layer 4: Critic, Archive & Optimizers"]
        CR["EpistemicCritic (6-Slot Routing)\n& RLVRExporter"]
        AR["TraceArchive & MetaHarnessProposer"]
        OPT["EvolutionBackend\n(LocalParetoBackend / Isolated GepaEvolutionBackend)"]
    end

    subgraph L3["Layer 3: Empirical Game Theory (League)"]
        ROT["RotationDesign (FactionSwap /\nFocalFactionRotation / ProfileTable)"]
        DM["DuplicateMatchRunner &\nPaired Stats (McNemar, Bootstrap, Sign-Flip)"]
        MG["MetaGameLeague (ZeroSumMinimax /\nMaxEntropyCCE) & UnilateralRegretEvaluator"]
        AC["Channel-Aware FrozenListenerGate (P4)"]
    end

    subgraph L2["Layer 2: Per-Seat 6-Slot Cognitive Runtime"]
        MEM["WorldMemoryAdapter (canonarc.World)\n& P1 Opponent Breach Detector"]
        BEL["HeterogeneousBeliefTracker\n(Dual / Multi-Space L0/L1/L2)"]
        CRD["SymmetryCoordinator\n(Quota / Partition Hashing)"]
        PLN["SpeculativeSignalingPlanner &\nFrontierActionSelector"]
        SPC["CrediblePersuasionFramer &\nVerifiedSpeechPipeline (P4 Discourse)"]
        TRC["EpisodeCognitiveTrace"]
    end

    subgraph L1["Layer 1: Core Contracts & Safety Kernel"]
        IR["GameTopology, ChannelSpec, StageSpec,\nTyped Epistemic IR & Reflection-Free Ports"]
        SCH["6-Slot GenomeSchema (SlotSpec) &\nAST + Runtime Sandbox + Math Prelude"]
        DRV["Scope-Filtered drive_match,\nCalibrationEvaluator, QBR (P2) & Thread-Safe LLMClient"]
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
| **[Chapter 1](ch01_foundations_and_architecture.md)** | **Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation** | Imperfect-information failure modes, strict 5-layer DAG & reflection-free ports (`EpisodeEnv`, `EpistemicParticipant`), `GameTopology`, `ChannelSpec`/`StageSpec`, typed epistemic IR (`ActionCandidate`, `ObservationEvent.epistemic_ops`, `BeliefView`, `SeatOutcome`), observation visibility scopes (`public`, `group`, `chain`), per-seat `World` isolation, `CalibrationEvaluator`, thread-safe `LLMClient`/`InferenceSession`, static architectural invariants. |
| **[Chapter 2](ch02_dual_space_belief_tracking.md)** | **Dual-Space Epistemic States and Heterogeneous Bayesian Filtering** | Public vs. focal belief spaces, opt-in subgroup & projected adversary lattices (`GroupSpaceSpec`, `--group-spaces {off,own,all}`), exact finite `ConstraintSpace`, hard `SubsetConstraintOp`, binomial `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, P1 opponent commitment-breach tracking, P2 `QuantalLikelihoodSynthesizer`, normalized $L_0/L_1/L_2$ mixtures & 5-control tempered modulation (`likelihood_modulator.py` incl. `mixture_decay` & `label_multipliers`), forced-action skipping, Beta-Bernoulli approval propensities, Bayes factors, TV shift, prior-capacity entropy gating. |
| **[Chapter 3](ch03_coordination_and_signaling.md)** | **Common-Knowledge Coordination, Speculative Signaling, and Action Selection** | Simultaneous symmetry breaking, `SymmetryCoordinator` (`active_groups()` intersection + SHA-256 public-history rotation + `QuotaCoordinationSpec`/`PartitionCoordinationSpec`), two-step signaling appraisal, speculative timeline branching, commitment-breach auditing, terminal zero-continuation & non-terminal `leaf_evaluator.py` (`PointLeafSpec`/`CredalLeafSpec`/`SubsetThresholdLeafSpec`), Core credal-interval Pareto dominance shield (`SubsetZeroGuard`, `frontier_policy.py` 7 controls), `FrontierActionSelector`. |
| **[Chapter 4](ch04_credible_persuasion_and_verified_speech.md)** | **Credible Persuasion, Discourse Policy, and Verified Speech** | Private utility vs. audience plausibility, quantitative rhetorical posture via `discourse_policy.py` (`DiscoursePosture`: `plausibility_weight`, `assertiveness`, `information_density`, `commitment_budget`, `observer_shift_penalty`), channel-recipient breach scoping, speech-only `persuasion_framer.md` & `requires_communication` gating, harness-scaffolding confidentiality, public-only evidence retrieval, `VerifiedSpeechPipeline`, structured `SpeechActSpec` & `CommitmentParser`, four hard verification rules, Best-of-$N$ posture-ranked drafting, deterministic sanitization, `SpeechTurnTrace`. |
| **[Chapter 5](ch05_bounded_genomes_and_sandboxing.md)** | **Bounded Six-Slot Genomes and Sandboxed Program Execution** | Immutable Core safety & decision invariants vs. evolvable cognition, declarative `SlotSpec` & `GenomeSchema` (`DEFAULT_COGNITIVE_SCHEMA`) for the six-slot `HarnessGenome` (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `discourse_policy.py`, `strategic_playbook.md`, `persuasion_framer.md`), channel-aware communication-slot gating, content-addressed SHA-256 immutability, Generation-0 priors, pure-math sandbox prelude, static AST + generic declarative `validate_runtime`, restricted namespaces, POSIX timer & child-process wall-clock sandboxing. |
| **[Chapter 6](ch06_league_evaluation_and_game_theory.md)** | **Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory** | Topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`), strictly seat-scoped `PopulationAggregate`, paired statistics (`two_sided_mcnemar_p`, `paired_bootstrap_ci`, `paired_sign_flip_p`), `MetaGameLeague` dispatching `ZeroSumMinimaxSolver` (HiGHS LP) and `MaxEntropyCCESolver` (min-regret LP + SLSQP max-entropy CCE), channel-aware `FrozenListenerGate`, `UnilateralRegretEvaluator` (`ApproxNashConv`), deterministic `ParallelMatchExecutor`. |
| **[Chapter 7](ch07_epistemic_critics_and_harness_evolution.md)** | **Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution** | Online `EpisodeCognitiveTrace` + dual gap-trajectory replay & non-diagnostic filtering, 6-slot deterministic credit assignment (`EpistemicCritic` + plugin `DiagnosticRule`s), immutable filesystem `TraceArchive` (`metrics_by_faction.json`, `metagame_state.json`), Pareto-elite diffing, rejected-diff memory, validation-error retry feedback, `LocalParetoBackend` vs. isolated `GepaEvolutionBackend`, unified `EnvironmentPackage`/`PluginRegistry`/`BenchmarkSuite`, dense `RLVRExporter`. |
| **[Chapter 8](ch08_case_study_avalon_plugin.md)** | **Case Study: The Avalon Imperfect-Information Benchmark** | Translating social-deduction rules to `EpisodeEnv` (`team_zero_sum`, `("resistance", "spies")`), mandatory public `discussion` channel, Night-0 visibility and role pinning, cloak-gated subgroup/adversary belief spaces, typed proposals/votes/quests/assassination (`SubsetThresholdLeafSpec`, `SubsetZeroGuard`, `QuotaCoordinationSpec` with public roster intersection), `EnvironmentPackage`, disjoint splits, anchors (`Naive`, `A0`, `Shallow`, `Random`), five-objective evaluation. |
| **[Chapter 9](ch09_case_study_decrypto_plugin.md)** | **Case Study: The Decrypto Theory-of-Mind and Codebreaking Benchmark** | Validating domain-generality across a second game family (`team_zero_sum`, `("encryptor", "interceptor")`), mandatory public `clue_broadcast` channel, three-tier `group:encoder\|decoder` & projected `group:interceptor` belief spaces, POV-strict Interceptor invariance, internal 24-code multi-class Brier calibration, zero-leak keyword/code sanitization, Hungarian-assignment (`Naive`) and `A0` anchors, `EnvironmentPackage`, cross-domain synthesis across all four built-in environments. |
| **[Chapter 10](../benchmarks/ch10_empirical_findings_and_genome_forensics.md)** | **Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons** | Archived empirical benchmark campaigns, zero-shot scaling curves, multi-generation GEPA learning trajectories, evolved genome forensics, and cross-model transfer diagnostics. |
| **[Chapter 11](../benchmarks/ch11_avalon_benchmark_atlas_and_metrics.md)** | **Understanding the Avalon Benchmark: An Intuitive Guide to Metrics and Final Results** | Intuitive metric guide and empirical benchmark atlas for *Avalon*. |
| **[Chapter 12](../benchmarks/ch12_decrypto_benchmark_atlas_and_metrics.md)** | **Understanding the Decrypto Benchmark: An Intuitive Guide to Metrics and Final Results** | Intuitive metric guide and empirical benchmark atlas for *Decrypto*. |
| **[Chapter 13](../benchmarks/ch13_leduc_benchmark_atlas_and_metrics.md)** | **Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and Final Results** | Intuitive metric guide and empirical benchmark atlas for *Leduc Hold'em*. |
| **[Chapter 14](../benchmarks/ch14_welfare_diplomacy_atlas.md)** | **Understanding the Welfare Diplomacy Benchmark: General-Sum PSRO, Bilateral Hypocrisy, and v2 Atlas** | General-sum $N \ge 3$ diplomacy, bilateral-vs-summit hypocrisy detection, stationary PSRO payoff tensors, and clean v2 gated baselines. |

---

## Notation Conventions

Throughout this textbook, every formal equation is accompanied by a plain-language interpretation. When reading derivations across chapters, the following unified notation applies:

| Symbol | Meaning | Intuitive Role |
| :--- | :--- | :--- |
| $\mathcal{N} = \{1, \dots, n\}$ | Finite set of participants (seats) in a match. | Who is sitting around the table. |
| $\mathcal{F}$ | Finite set of factions in a `GameTopology` (e.g., `("resistance", "spies")`, `("encryptor", "interceptor")`, or $N$ powers). | Who competes or cooperates over utility. |
| $\mathcal{L}$ | Finite set of hidden role, card, stance, or behavioral-style labels. | The hidden types an agent might hold. |
| $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$ | Finite set of valid joint hidden-state assignments (worlds). | Every complete "who-is-what" configuration consistent with the rules. |
| $P_{\text{pub}}(\omega), \; P_G(\omega), \; P_{\text{foc}}^{(i)}(\omega)$ | Probability distributions over $\Omega$ in the public space, opt-in subgroup/adversary space $G \subset \mathcal{N}$, and seat $i$'s private focal space. | *What a neutral spectator, an intermediate coalition, and seat $i$ privately believe*. |
| $\Delta^{k}$ | The $k$-dimensional probability simplex $\{x \in \mathbb{R}_{\ge 0}^{k+1} : \sum_m x_m = 1\}$. | A valid probability distribution over $k+1$ discrete choices. |
| $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2$ | Per-actor mixture weights over $L_0$ (uniform), $L_1$ (public-consensus), and $L_2$ (strategic). | Online profile of *how* actor $j$ behaves (erratic, imitative, or informed). |
| $\alpha_j \in (0, 1)$ | Online Beta-Bernoulli approval propensity estimate for actor $j$. | How cooperative or agreeable actor $j$ has been on votes so far. |
| $\text{TV}(P, Q) \in [0, 1]$ | Average per-entity total-variation distance between two marginal belief tables. | How sharply an action "surprises" or shifts an observer's beliefs, or how far focal and audience beliefs diverge. |
| $H_{\text{norm}}(P) \in [0, 1]$ | Prior-capacity-normalized Shannon entropy of a `ConstraintSpace` distribution. | Overall uncertainty ($0 =$ certainty, $1 =$ prior capacity). |
| $M^{(f)} \in [0, 1]^{K \times K}$ | Empirical normalized-utility payoff matrix for faction $f \in \mathcal{F}$ over a league pool of size $K$. | Faction-indexed head-to-head empirical performance tables. |
| $\sigma \in \Delta^{K-1}$ or $\Sigma \in \Delta^{K^2 - 1}$ | Equilibrium mixture weights (Minimax LP for zero-sum; Max-Entropy CCE joint distribution for general-sum). | Game-theoretically balanced opponent sampling weights. |
| $\mathcal{G} = (s_1, \dots, s_6)$ | A six-slot immutable `HarnessGenome` governed by declarative `SlotSpec` contracts. | The bounded "DNA" of an agent (four pure Python functions + two Markdown guides). |

---

**Next**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation](ch01_foundations_and_architecture.md)
