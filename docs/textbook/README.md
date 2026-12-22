# CounterArc: Principles of Epistemic Multi-Agent Reasoning and Reflective Harness Evolution

*A Graduate-Level Conceptual Guide to the CounterArc Architecture*

---

## Preface

Imagine seating five frontier language models around a table to play a game of hidden loyalties, or pairing two cooperative agents against an eavesdropping adversary to transmit coded messages in plain sight. At first glance, modern language models seem tailor-made for such worlds: they read instructions fluently, argue persuasively, and reason flexibly over unstructured text. Yet the moment we move from **perfect-information** benchmarks—where every participant sees the same board—to **asymmetric, imperfect-information** environments, standard prompt-driven agents unravel in surprisingly systematic ways.

When an off-the-shelf language model is dropped into a strategic multi-agent setting with nothing more than a private role prompt and a flat, rolling transcript of public messages, four characteristic failure modes emerge almost immediately:

1. **Epistemic leakage**: revealing private knowledge not only through blatant confessions, but through subtle presuppositions, loaded questions, or actions that make sense *only* to someone holding a secret.
2. **Uncalibrated inference**: treating erratic guesses, polite consensus-following, and sharp strategic tells as equally weighty evidence—causing beliefs to whipsaw on noise or stall in confusion.
3. **Coordination collapse**: symmetric allies colliding on simultaneous tasks (such as two undercover saboteurs both playing a sabotage card when only one was needed) because identical policies facing identical prompts cannot break symmetry without tipping off the table.
4. **Non-stationarity and steganographic drift**: overfitting to the quirks of a single training opponent, or drifting during self-play into unnatural codeword shorthand that defeats the spirit of natural-language interaction.

Why do these four failures co-occur so reliably? Because a flat transcript collapses three fundamentally different things—*what is privately true*, *what is publicly defensible to a skeptical observer*, and *how strategic agents adapt over time*—into a single undifferentiated stream of tokens. Asking one autoregressive forward pass to untangle all three at once is asking the model to do combinatorial bookkeeping, game-theoretic lookahead, and zero-leak censorship implicitly inside its attention heads.

**CounterArc** takes a different path. Rather than hard-coding brittle heuristics for a single game, or hoping raw model weights will implicitly simulate Bayesian game theory, CounterArc constructs a **domain-general epistemic reasoning runtime** coupled with an **empirical game-theoretic league** and a **reflective, multi-objective harness evolution loop**. Built above the `canonarc` world-state and epistemic-timeline engine, CounterArc draws a crisp boundary between **immutable safety and rules invariants** (which never change) and a **bounded, five-slot evolvable cognitive genome** (which improves over generations from structured epistemic post-mortems).

---

## How This Book Is Organized: The Three-Part Arc

Although each chapter can be consulted independently, the textbook is designed to be read as a continuous narrative divided into **three progressive movements**:

1. **Part I — Inside One Agent's Mind on One Turn (Chapters 1–4)**: We begin by isolating each participant inside its own physical epistemic timeline (Chapter 1), equip that participant with parallel `public` and `focal` Bayesian belief distributions—plus opt-in subgroup and projected adversary belief spaces (`--group-spaces`)—to separate private truth, coalition knowledge, and public plausibility (Chapter 2), show how those beliefs drive silent coalition coordination and two-step signaling lookahead (Chapter 3), and conclude the single-turn loop by ensuring every public word is persuasively framed and deterministically verified against leaks (Chapter 4).
2. **Part II — From Single Turns to Evolvable Populations (Chapters 5–7)**: Once a single agent can reason and speak safely, we ask how it can *improve* without reward hacking or strategic collapse. We package the runtime's tunable cognition into a sandboxed five-slot genome (Chapter 5), evaluate candidates fairly inside paired duplicate leagues governed by Policy-Space Response Oracles (PSRO) and anti-steganography gates (Chapter 6), and close the learning loop with an epistemic critic that replays private timelines to propose targeted, archive-grounded mutations (Chapter 7).
3. **Part III — Domain-Generality and Empirical Forensics in Action (Chapters 8–13)**: Finally, we watch the exact same unmodified core run structurally distinct multi-agent benchmarks—5-to-7-player social deduction in **Avalon** (Chapter 8), 3-player cooperative semantic encryption and adversarial codebreaking in **Decrypto** (Chapter 9), and 2-player imperfect-information betting against an exact tabular CFR+ Nash oracle in **Leduc Hold'em Poker** (Chapter 13)—inspecting archived `runs/` campaigns in **Chapter 10** for zero-shot scaling curves, multi-generation GEPA learning trajectories, real evolved Python/Markdown genome diffs, and cross-model transfer diagnostics, and concluding with intuitive first-principles metric guides and complete benchmark syntheses for **Avalon** (**Chapter 11**), **Decrypto** (**Chapter 12**), and **Leduc Hold'em** (**Chapter 13**).

### Suggested Reading Tracks

- **First-Time Conceptual Read**: Follow Chapters 1 $\to$ 4 in order, paying special attention to the *Worked Walkthroughs*, *Figures*, and *Intuition* paragraphs before dwelling on edge-case formulas; then read Chapters 6, 7, and 10–13 to see how evaluation, intuitive scorecard diagnostics, and evolution close the empirical loop.
- **Game Theory & Empirical Evaluation Focus**: Skim Section 1.4, read Chapters 2, 3, and 6 in depth, and study the empirical scaling, PSRO, GEPA, exact CFR+ Nash, `ApproxNashConv`, and scorecard analyses in Sections 8.4, 9.4, and Chapters 10–13.
- **Environment Plugin Author's Track**: Read Chapter 1 (protocols and visibility scopes), Section 4.4 (deterministic sanitizers), and Chapters 8–9 side by side as concrete adapter blueprints.

---

## Narrative Thread: One Turn and One Generation at a Glance

Before examining each subsystem under a microscope, it helps to hold the life cycle of **one decision turn** and **one evolutionary generation** in mind:

1. **Perceive (`observe`)**: An environment plugin emits rules events tagged as `public`, `group`, or `chain` (using canonical `ActionObservationSpec` payloads shared across lookahead and commit). The match driver filters those events so Seat $i$'s private `canonarc.World` receives *only* what Seat $i$ is entitled to perceive, and exposes a read-only seat `BeliefView` back to `plugin.legal_actions(...)` (Chapter 1).
2. **Update Beliefs (`HeterogeneousBeliefTracker`)**: Hard logical constraints prune impossible worlds; soft observations update *what the public table should believe* ($P_{\text{pub}}$), *what Seat $i$ privately believes* ($P_{\text{foc}}^{(i)}$), and any active *subgroup or projected adversary spaces* ($P_G$, with isolated per-space behavioral weights and action ledgers). Core automatically skips forced 1-choice moves, owns strictly normalized $L_0/L_1/L_2$ actor-mixture updates, and delegates bounded step-level likelihood tempering to `likelihood_modulator.py` (Chapter 2).
3. **Coordinate & Look Ahead (`CommonKnowledgeCoordinator` + `SpeculativeSignalingPlanner`)**: If Seat $i$ belongs to an informed group facing a simultaneous task, a hash of public history assigns collision-free roles silently. Across legal moves, the planner weighs immediate public exposure against approval-weighted non-terminal continuation (`leaf_evaluator.py`), while Core unconditionally removes catastrophic actions and runs an exact 3-objective credal-interval Pareto dominance shield parameterized by `frontier_policy.py` (Chapter 3).
4. **Frame, Verify & Speak (`CrediblePersuasionFramer` + `VerificationService`)**: On speech stages only, Seat $i$ combines `persuasion_framer.md` with a public-evidence brief to argue for the most publicly plausible undominated goal using exclusively public facts, under a fixed harness-confidentiality system prompt. Four hard verification rules and a deterministic sanitizer guarantee zero secret leakage at the broadcast boundary (Chapter 4).
5. **Compete & Audit (`DuplicateMatchRunner` + `PSROLeague` + `EpistemicCritic`)**: Across paired duplicate deals against an equilibrium mixture of opponents, seat-scoped metrics and public intelligibility are scored (Chapter 6). Afterward, the critic replays Seat $i$'s private world to pinpoint *where* epistemic gaps opened or closed, routing surgical fixes to the responsible slot of the five-slot genome (Chapters 5 & 7).

---

## System Architecture Overview

```mermaid
flowchart TB
    subgraph Env["Environment Boundary (Domain-Specific Plugins)"]
        P["MultiAgentEnvPlugin\n(Avalon, Decrypto, Leduc, Welfare Diplomacy)"]
    end

    subgraph Core["Universal Match & Safety Core"]
        D["Scope-Filtered Match Driver"]
        S["AST & Wall-Clock Sandbox"]
    end

    subgraph Runtime["Per-Seat Private Runtime (One Isolated World per Seat)"]
        W["Private Epistemic Timeline\n(canonarc.World)"]
        B["Dual / Multi-Space Heterogeneous\nBelief Tracker (--group-spaces)"]
        C["Common-Knowledge\nCoordinator"]
        SP["Speculative Two-Step\nSignaling Planner"]
        PR["Credible Persuasion &\nVerified Speech Pipeline"]
        G["5-Slot HarnessGenome"]
    end

    subgraph League["Empirical Game Theory & Evaluation"]
        DM["Paired Duplicate Runner\n(Seat-Scoped Metrics + McNemar)"]
        PSRO["PSRO League &\nExact LP Meta-Nash"]
        AC["Frozen-Listener\nAnti-Cipher Gate"]
        EX["Bounded Best-Response\nApproxNashConv"]
    end

    subgraph Evo["Reflective Evolution Loop"]
        CR["Epistemic Critic\n(Gap Trajectories & Routing)"]
        AR["Meta-Harness Archive\n(Immutable Snapshots + Ledger)"]
        OPT["Pareto Evolution Backend\n(Local Pareto / Isolated GEPA)"]
    end

    P <--> D
    D --> W
    W --> B
    W --> C
    B --> SP
    C --> SP
    SP --> PR
    G --> S --> B
    G --> S --> SP
    G --> PR
    PR --> D

    D --> DM
    DM --> PSRO
    DM --> AC
    DM --> EX
    DM --> CR
    W --> CR
    CR --> AR
    AR --> OPT
    OPT --> G
```

---

## Table of Contents

| Chapter | Title | Core Concepts Covered |
| :--- | :--- | :--- |
| **[Chapter 1](ch01_foundations_and_architecture.md)** | **Foundations of Epistemic Multi-Agent Systems and Hexagonal Isolation** | Imperfect-information failure modes, ports-and-adapters isolation, universal stage models, canonical `ActionObservationSpec` payloads, read-only seat `BeliefView`, observation visibility scopes (`public`, `group`, `chain`), per-seat `World` isolation, static architectural invariants. |
| **[Chapter 2](ch02_dual_space_belief_tracking.md)** | **Dual-Space Epistemic States and Heterogeneous Bayesian Filtering** | Public vs. focal belief spaces, opt-in subgroup & projected adversary lattices (`GroupSpaceSpec`, `--group-spaces {off,own,all}`), exact finite `ConstraintSpace`, hard cardinality constraints, binomial & Markov transitions, normalized $L_0/L_1/L_2$ mixtures & tempered modulation (`likelihood_modulator.py`), forced-action skipping, Beta-Bernoulli approval propensities, Bayes factors, total-variation shift, entropy-gated goal inversion. |
| **[Chapter 3](ch03_coordination_and_signaling.md)** | **Common-Knowledge Coordination and Speculative Two-Step Signaling** | Simultaneous symmetry breaking, public-history hashing, deterministic role rotation, two-step signaling appraisal, speculative timeline branching, commitment-breach auditing, terminal zero-continuation & non-terminal `leaf_evaluator.py`, Core 3-objective credal-interval Pareto dominance & `frontier_policy.py`. |
| **[Chapter 4](ch04_credible_persuasion_and_verified_speech.md)** | **Credible Persuasion, Epistemic Verification, and Zero-Leak Speech** | Private utility vs. public plausibility, intent-first persuasion framing, speech-only `persuasion_framer.md` modality isolation, harness-scaffolding confidentiality, public-only evidence retrieval, structured commitments, four hard verification rules, best-of-$N$ drafting, preflight and unconditional deterministic sanitization. |
| **[Chapter 5](ch05_bounded_genomes_and_sandboxing.md)** | **Bounded Evolvable Genomes and Sandboxed Program Execution** | Immutable Core safety & decision invariants vs. evolvable cognition, the five-slot `HarnessGenome` (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `strategic_playbook.md`, `persuasion_framer.md`), content-addressed immutability, Generation-0 priors, static AST + runtime property validation (`validate_runtime`), restricted namespaces, POSIX timer and child-process wall-clock sandboxing. |
| **[Chapter 6](ch06_league_evaluation_and_game_theory.md)** | **Paired Evaluation, PSRO Leagues, and Empirical Game Theory** | Duplicate deals, strictly seat-scoped attribution, exact two-sided McNemar test, Policy-Space Response Oracles (PSRO), faction-split payoff matrices, exact LP Meta-Nash equilibrium, frozen-listener anti-cipher gate, bounded best-response `ApproxNashConv`. |
| **[Chapter 7](ch07_epistemic_critics_and_harness_evolution.md)** | **Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution** | Dual gap-trajectory replay, turning-point taxonomy, deterministic slot credit assignment, immutable filesystem archive, Pareto-elite retrieval, rejected-diff memory, validation-error retry feedback, Local Pareto vs. isolated GEPA backends, dense RLVR reward export. |
| **[Chapter 8](ch08_case_study_avalon_plugin.md)** | **Case Study: The Avalon Imperfect-Information Benchmark** | Translating social-deduction rules to universal stages, night-phase visibility and role pinning, cloak-gated subgroup/adversary belief spaces, quest cardinality constraints, disjoint `train`/`val`/`holdout` splits, baseline anchors (`Naive` and `A0`), five-objective evaluation. |
| **[Chapter 9](ch09_case_study_decrypto_plugin.md)** | **Case Study: The Decrypto Theory-of-Mind & Codebreaking Benchmark** | Validating domain-generality across a second game family, 3-player cooperative-encryption vs. interception mechanics, three-tier `group:encoder\|decoder` pragmatic belief space, POV-strict Interceptor invariance, lexical/embedding clue modeling, zero-leak keyword/code sanitization, Hungarian-assignment (`Naive`) and `A0` anchors, five-objective evaluation. |
| **[Chapter 10](ch10_empirical_findings_and_genome_forensics.md)** | **Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons** | Zero-shot 7-player *Avalon* variant scaling & tactical hygiene vs. `A0`, multi-generation *Decrypto* GEPA trajectories & `--group-spaces own` synergy (`93.8%` WR), `ApproxNashConv = 0.00` exploitability audits, real evolved Python/Markdown diffs (`belief_features.py`, `rollout_scorer.py`, Two-Gate `strategic_playbook.md`), Base-Model Capacity Co-Adaptation (`DeepSeek-Flash` vs. `Gemma-4-12B`), `FrozenListenerGate` templating diagnostics. |
| **[Chapter 11](ch11_avalon_benchmark_atlas_and_metrics.md)** | **Understanding the Avalon Benchmark: An Intuitive Guide to Metrics and Final Results** | Intuitive meaning of every *Avalon* metric (`Good`/`Evil` paired duplicate `WR`, quest-race vs. Merlin-survival funnel, `mcnemar_p`, `Side Brier` vs. `4-Role Brier` calibration scale, offensive vs. defensive Assassin rates, tactical & speech hygiene), final `DeepSeek-Flash` head-to-head results (`75.0%` vs. `Naive`, `62.5%` `GEN0` vs. `A0`, `80.0%` evolved `GEN1` vs. `A0` on locked holdout), and combinatorial scaling (`5p` $\to$ `6p` $\to$ zero-shot `7p Mordred`). |
| **[Chapter 12](ch12_decrypto_benchmark_atlas_and_metrics.md)** | **Understanding the Decrypto Benchmark: An Intuitive Guide to Metrics and Final Results** | Intuitive meaning of every *Decrypto* metric (`Encryptor`/`Interceptor` paired duplicate `WR`, dual-wall `Decode_Acc` clarity vs. `Stealth_Rate` opacity tightrope, 8-turn & zero-shot 10-turn endurance, `0.479` 24-code multi-class Brier scale & surface lexical camouflage, `ApproxNashConv`, zero-leak & `FrozenListenerGate` hygiene), final `DeepSeek-Flash` holdout results (`93.8%` `GEPA v1 + Group` [`30–2`, `87.5%` Encryptor WR, `126/136` rds, $p = 0.00012$], `87.5%` `GEPA v2 + Group`, `75.0%` `GEPA 2-Aud. + Group` [`96.0%` Stealth], `65.6%` dual-space `GEPA 2-Aud.`, `ApproxNashConv = 0.00`), and `DeepSeek-Flash` vs. `Gemma-4-12B` capacity co-adaptation. |
| **[Chapter 13](ch13_leduc_benchmark_atlas_and_metrics.md)** | **Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and Final Results** | Intuitive meaning of every *Leduc Hold'em* metric (`mbb/hand` chip EV vs. binary `WR` and the Calling-Station Paradox, exact `288`-infoset tabular `CFR+` Nash oracle [`NashConv = 2.14 mbb/hand`] vs. `ApproxNashConv`, sunk-cost `EV_vs_fold` pricing, `0.333` 3-rank hole-card Brier scale, zero-leak `table_talk` hygiene), final `DeepSeek-Flash` results (`-37.5 mbb/hand` evolved `GEN1` vs. `CFR+` on locked OOD holdout, `+175.0` to `+208.3 mbb/hand` vs. `Naive`, `+416.7` vs. `RLCard V1`, `+260.4` vs. matched `A0`, `ApproxNashConv = 0.000`), and `+520.8 mbb/hand` zero-shot CoT-to-genome rule distillation onto 14-token `Gemma-4-12B`. |

---

## Notation Conventions

Throughout this textbook, every formal equation is accompanied by a plain-language interpretation. When reading derivations across chapters, the following unified notation applies:

| Symbol | Meaning | Intuitive Role |
| :--- | :--- | :--- |
| $\mathcal{N} = \{1, \dots, n\}$ | Finite set of participants (seats) in a match. | Who is sitting around the table. |
| $\mathcal{L}$ | Finite set of hidden role or behavioral-style labels. | The hidden types an agent might hold. |
| $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$ | Finite set of valid joint hidden-state assignments (worlds). | Every complete "who-is-what" configuration consistent with the rules. |
| $P_{\text{pub}}(\omega), \; P_G(\omega), \; P_{\text{foc}}^{(i)}(\omega)$ | Probability distributions over $\Omega$ in the public space, opt-in subgroup/adversary space $G \subset \mathcal{N}$, and seat $i$'s private focal space. | *What a neutral spectator, an intermediate coalition, and seat $i$ privately believe*. |
| $\Delta^{k}$ | The $k$-dimensional probability simplex $\{x \in \mathbb{R}_{\ge 0}^{k+1} : \sum_m x_m = 1\}$. | A valid probability distribution over $k+1$ discrete choices. |
| $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2$ | Per-actor mixture weights over $L_0$ (uniform), $L_1$ (public-consensus), and $L_2$ (strategic). | Online profile of *how* actor $j$ behaves (erratic, imitative, or informed). |
| $\alpha_j \in (0, 1)$ | Online Beta-Bernoulli approval propensity estimate for actor $j$. | How cooperative or agreeable actor $j$ has been on votes so far. |
| $\text{TV}(P, Q) \in [0, 1]$ | Average per-entity total-variation distance between two marginal belief tables. | How sharply an action "surprises" or shifts an observer's beliefs. |
| $H_{\text{norm}}(P) \in [0, 1]$ | Normalized Shannon entropy of a `ConstraintSpace` distribution. | Overall uncertainty ($0 =$ certainty, $1 =$ maximum ambiguity). |
| $G, E \in [0, 1]^{K \times K}$ | Empirical Good-side and Evil-side win-rate matrices over a PSRO pool of size $K$. | Faction-specific head-to-head empirical performance tables. |
| $\sigma_r, \sigma_c \in \Delta^{K-1}$ | Row and column Meta-Nash equilibrium mixtures of the combined meta-game. | Game-theoretically balanced opponent sampling weights. |
| $\mathcal{G} = (s_1, \dots, s_5)$ | A five-slot immutable `HarnessGenome`. | The bounded "DNA" of an agent (three Python functions + two Markdown guides). |

---

**Next**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and Hexagonal Isolation](ch01_foundations_and_architecture.md)
