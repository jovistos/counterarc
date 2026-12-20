# CounterArc: Principles of Epistemic Multi-Agent Reasoning and Reflective Harness Evolution

*A Graduate-Level Conceptual Guide to the CounterArc Architecture*

---

## Preface

Modern language-model agents struggle in strategic multi-agent environments characterized by **asymmetric, imperfect information**—settings where participants hold private secrets, communicate in natural language, form coalitions, and take sequential or simultaneous actions under uncertainty. When a standard prompt-driven model is dropped into such a setting with only a rolling transcript, it exhibits four characteristic failure modes:

1. **Epistemic leakage**: revealing private knowledge through direct statements, presuppositions, or unnatural action patterns.
2. **Uncalibrated inference**: treating noisy, consensus-following, and strategically deceptive actions as equally informative evidence.
3. **Coordination collapse**: symmetric allies colliding on simultaneous tasks because they lack a shared symmetry-breaking convention.
4. **Non-stationarity and steganographic drift**: overfitting to a single opponent or inventing opaque codewords during self-play.

**CounterArc** addresses these failures not by hard-coding domain heuristics for a single game, nor by relying solely on raw language-model weights, but by constructing a **domain-general epistemic reasoning runtime** coupled with an **empirical game-theoretic league** and a **reflective, multi-objective harness evolution loop**. Built above the `canonarc` world-state and epistemic-timeline engine, CounterArc separates immutable safety and rules boundaries from a bounded, evolvable five-slot agent genome.

This textbook explains the theoretical foundations, mathematical models, game-theoretic formulations, and architectural principles underlying CounterArc. Its emphasis is conceptual: each chapter introduces the formal problem, derives the governing equations or invariants, illustrates the mechanics through worked examples, and concludes with study questions and pointers to the corresponding source modules for readers who wish to inspect the implementation.

---

## System Architecture Overview

```mermaid
flowchart TB
    subgraph Env["Environment Boundary (Domain-Specific Plugins)"]
        P["MultiAgentEnvPlugin\n(e.g., Avalon, Decrypto)"]
    end

    subgraph Core["Universal Match & Safety Core"]
        D["Scope-Filtered Match Driver"]
        S["AST & Wall-Clock Sandbox"]
    end

    subgraph Runtime["Per-Seat Private Runtime (One Isolated World per Seat)"]
        W["Private Epistemic Timeline\n(canonarc.World)"]
        B["Dual-Space Heterogeneous\nBelief Tracker"]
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
| **[Chapter 1](ch01_foundations_and_architecture.md)** | **Foundations of Epistemic Multi-Agent Systems and Hexagonal Isolation** | Imperfect-information failure modes, ports-and-adapters isolation, universal stage models, observation visibility scopes (`public`, `group`, `chain`), per-seat `World` isolation, static architectural invariants. |
| **[Chapter 2](ch02_dual_space_belief_tracking.md)** | **Dual-Space Epistemic States and Heterogeneous Bayesian Filtering** | Public vs. focal belief spaces, exact finite `ConstraintSpace`, hard cardinality constraints, $L_0/L_1/L_2$ behavioral mixtures, online evidence updates, Beta-Bernoulli approval propensities, Bayes factors, total-variation shift, entropy-gated goal inversion. |
| **[Chapter 3](ch03_coordination_and_signaling.md)** | **Common-Knowledge Coordination and Speculative Two-Step Signaling** | Simultaneous symmetry breaking, public-history hashing, deterministic role rotation, two-step signaling appraisal, speculative timeline branching, commitment-breach auditing, terminal discipline, Pareto dominance shielding. |
| **[Chapter 4](ch04_credible_persuasion_and_verified_speech.md)** | **Credible Persuasion, Epistemic Verification, and Zero-Leak Speech** | Private utility vs. public plausibility, intent-first persuasion framing, public-only evidence retrieval, structured commitments, four hard verification rules, best-of-$N$ drafting, preflight and unconditional deterministic sanitization. |
| **[Chapter 5](ch05_bounded_genomes_and_sandboxing.md)** | **Bounded Evolvable Genomes and Sandboxed Program Execution** | Immutable safety boundaries vs. evolvable cognition, the five-slot `HarnessGenome`, content-addressed immutability, Generation-0 priors, static AST validation, restricted namespaces, POSIX timer and child-process wall-clock sandboxing. |
| **[Chapter 6](ch06_league_evaluation_and_game_theory.md)** | **Paired Evaluation, PSRO Leagues, and Empirical Game Theory** | Duplicate deals, strictly seat-scoped attribution, exact two-sided McNemar test, Policy-Space Response Oracles (PSRO), faction-split payoff matrices, exact LP Meta-Nash equilibrium, frozen-listener anti-cipher gate, bounded best-response `ApproxNashConv`. |
| **[Chapter 7](ch07_epistemic_critics_and_harness_evolution.md)** | **Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution** | Dual gap-trajectory replay, turning-point taxonomy, deterministic slot credit assignment, immutable filesystem archive, Pareto-elite retrieval, rejected-diff memory, Local Pareto vs. isolated GEPA backends, dense RLVR reward export. |
| **[Chapter 8](ch08_case_study_avalon_plugin.md)** | **Case Study: The Avalon Imperfect-Information Benchmark** | Translating social-deduction rules to universal stages, night-phase visibility and role pinning, quest cardinality constraints, disjoint `train`/`val`/`holdout` splits, baseline anchors (`Naive` and `A0`), five-objective evaluation. |
| **[Chapter 9](ch09_case_study_decrypto_plugin.md)** | **Case Study: The Decrypto Theory-of-Mind & Codebreaking Benchmark** | Validating domain-generality across a second game family, 3-player cooperative-encryption vs. interception mechanics, POV-strict Interceptor invariance, lexical/embedding clue modeling, zero-leak keyword/code sanitization, Hungarian-assignment (`Naive`) and `A0` anchors, five-objective evaluation. |

---

## Notation Conventions

Throughout this textbook, we adopt the following standard notation:

| Symbol | Meaning |
| :--- | :--- |
| $\mathcal{N} = \{1, \dots, n\}$ | Finite set of participants (seats) in a match. |
| $\mathcal{L}$ | Finite set of hidden role/type labels assignable to seats. |
| $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$ | Finite set of joint hidden-state assignments (worlds) tracked by a `ConstraintSpace`. |
| $P_{\text{pub}}(\omega), \; P_{\text{foc}}^{(i)}(\omega)$ | Exact probability distributions over $\Omega$ in the public space and seat $i$'s private focal space. |
| $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2$ | Per-actor behavioral mixture weights over $L_0$ (uniform), $L_1$ (public-consensus), and $L_2$ (strategic) components. |
| $\alpha_j \in (0, 1)$ | Online Beta-Bernoulli approval propensity estimate for actor $j$. |
| $\text{TV}(P, Q)$ | Average per-entity total-variation distance between two marginal belief tables. |
| $H_{\text{norm}}(P) \in [0, 1]$ | Normalized Shannon entropy of a `ConstraintSpace` distribution. |
| $G, E \in [0, 1]^{K \times K}$ | Empirical Good-side and Evil-side win-rate matrices over a PSRO policy pool of size $K$. |
| $\sigma_r, \sigma_c \in \Delta^{K-1}$ | Row and column Meta-Nash equilibrium mixtures of the combined empirical meta-game. |
| $\mathcal{G} = (s_1, \dots, s_5)$ | A five-slot immutable `HarnessGenome`. |
