# Chapter 8: Case Study — The Avalon Imperfect-Information Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how the Avalon social-deduction game is mapped onto CounterArc's domain-general stage, observation, and belief-space protocols.
> 2. Trace how asymmetric night-phase visibility (Merlin, Percival, Morgana, Mordred, Oberon, Assassin, Servants, Minions) translates into `chain` and `group` events and initial `ConstraintSpace` pins.
> 3. Understand how quest outcomes and votes map to exact `SubsetCountConstraint` updates and behavioral `ActionObservation` likelihoods.
> 4. Describe the experimental hygiene of disjoint `train`/`val`/`holdout` role-permutation decks, external baseline anchors (`Naive` and `A0`), and the five-objective evaluation vector.
> 5. Follow an end-to-end conceptual trace of cross-play, PSRO evolution, and exploitability auditing.

---

## 8.1 Why Avalon Is a Canonical Testbed for Epistemic Reasoning

*The Resistance: Avalon* is an ideal first environment plugin for CounterArc because it simultaneously stresses every subsystem introduced in Chapters 1–7:

- **Asymmetric private & group knowledge**: Different roles receive radically different night-phase information, creating genuine multi-level epistemic partitions.
- **Sequential and simultaneous stages**: Discussion, team proposals, and assassination are sequential; team ballots and secret quest cards are simultaneous.
- **The Persuasion Paradox**: Merlin knows who Evil is, yet must persuade Good teammates using *only* publicly defensible arguments—because if Merlin appears suspiciously well-informed, the Assassin can win the game for Evil at the terminal assassination stage even after Good completes three quests.
- **Simultaneous coalition coordination**: Two informed evil players on a 1-fail quest must coordinate without side-channel communication to avoid a catastrophic double-fail.

CounterArc vendors an **instance-isolated** Avalon rules engine (`plugins/avalon/engine.py`, adapted from `jonathanmli/Avalon-LLM` / AvalonBench, Light et al., 2023, arXiv:2310.05036; Light et al., ICLR 2025, arXiv:2408.10635) and wraps it in `AvalonEnvPlugin`, keeping every Avalon term strictly behind the plugin boundary.

---

## 8.2 Mapping Avalon Variants and Night Visibility to Universal Scopes

CounterArc supports four canonical player-count and role variants:

| Variant | Players | Role Composition | Quest Team Sizes | Fails Required |
| :--- | :---: | :--- | :---: | :---: |
| **`5p_standard`** | 5 | 1 Merlin, 1 Assassin, 1 Minion, 2 Servants | $(2, 3, 2, 3, 3)$ | $(1, 1, 1, 1, 1)$ |
| **`6p_percival_morgana`** | 6 | 1 Merlin, 1 Percival, 2 Servants, 1 Assassin, 1 Morgana | $(2, 3, 4, 3, 4)$ | $(1, 1, 1, 1, 1)$ |
| **`7p_mordred`** | 7 | 1 Merlin, 1 Percival, 2 Servants, 1 Assassin, 1 Morgana, 1 Mordred | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ |
| **`7p_oberon`** | 7 | 1 Merlin, 3 Servants, 1 Assassin, 1 Minion, 1 Oberon | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ |

At step $0$ (`initial_observations`), `AvalonEnvPlugin` translates the night phase into universal `ObservationEvent`s and exact initial `ConstraintSpace` pins:

1. **Private Role Assignment (`scope="chain"`, `chain=(seat,)`)**: Every seat learns its own hidden role and faction. In its `focal_space`, its own column is pinned to `(role,)`.
2. **Informed Evil Coalition (`scope="group"`, `group_members=informed_evil`)**: All evil roles *except Oberon* share a single `group` event naming the informed evil seats. This establishes **common knowledge within the evil coalition**, enabling `CommonKnowledgeCoordinator` (Chapter 3) to break symmetry deterministically on simultaneous quest stages. Oberon is excluded from the group event, faithfully modeling its isolation.
3. **Merlin's Vision (`scope="chain"`, `chain=(merlin_seat,)`)**: Merlin privately observes all evil seats *except Mordred*. In Merlin's `focal_space`, visible evil seats are pinned to evil labels; Mordred remains indistinguishable from Good seats in Merlin's initial pin set.
4. **Percival's Ambiguous Vision (`scope="chain"`, `chain=(percival_seat,)`)**: Percival privately observes the unordered pair of seats holding `{Merlin, Morgana}` without knowing which is which. In Percival's `focal_space`, those two seats are pinned to `("Merlin", "Morgana")` while all other seats exclude those two labels.

Notice that **`public_space` receives none of these night-phase pins**—it starts with only the common-knowledge role counts of the variant, representing the exact prior of an uninformed public observer.

---

## 8.3 Stage Flow, Constraints, and Broadcast Safety

Each round of Avalon cycles through five universal stage phases:

```mermaid
stateDiagram-v2
    [*] --> discussion : Sequential (each seat speaks)
    discussion --> team_proposal : Sequential (current leader)
    team_proposal --> team_vote : Simultaneous (all seats approve/reject)
    team_vote --> discussion : Rejected (< 5 rejections, leader rotates)
    team_vote --> quest_vote : Approved (or 5th proposal hammer)
    quest_vote --> discussion : Match continues (< 3 successes & < 3 failures)
    quest_vote --> assassination : 3 Quest Successes (Sequential: Assassin)
    quest_vote --> [*] : 3 Quest Failures (Evil wins)
    assassination --> [*] : Terminal (Hit Merlin = Evil wins, Miss = Good wins)
```

During `apply(decisions)`, the plugin emits domain-general payloads that automatically drive CounterArc's core runtime:

- **Quest outcomes $\to$ Exact Hard Constraints**: When a team $T$ returns $k$ failure cards, the plugin attaches a `subset_constraint` requiring at least $k$ evil seats on $T$ (and exact counts when applicable). Every agent's `HeterogeneousBeliefTracker` applies this `SubsetCountConstraint` to *both* `public_space` and `focal_space`.
- **Proposals and votes $\to$ Behavioral Action Observations**: Public actions emit `action_observations` carrying per-label `public_label_likelihoods`, `strategic_label_likelihoods`, and `approval` booleans—driving the $L_0/L_1/L_2$ mixture filter and Beta-Bernoulli approval propensities $\alpha_j$.
- **Quest voting $\to$ Coordination Metadata**: Quest `ActionCandidate`s include `coordination` metadata (`required_failures`, `on_team`, `fail_action`, `pass_action`) so informed evil seats invoke `CommonKnowledgeCoordinator.sabotage_assignments()` without the core runtime ever knowing what a "quest" is.
- **Discussion $\to$ Per-Stage Sanitizer**: `sanitizer_for(actor, stage)` supplies `AvalonDraftSanitizer` configured with the current `num_players` and legal `team_size`, ensuring both unconditional boundary cleanup (stripping role names like *Merlin* or *Morgana* and private phrases like *"my hidden teammate"*) and issue-driven roster-size repair.
- **Assassination $\to$ Terminal Discipline**: Assassination candidates are flagged `terminal=True`, forcing `SpeculativeSignalingPlanner` to assign zero continuation value and focus purely on calibrated posterior identification.
- **Loss & Assassination Post-Mortems**: When candidate Good completes 3 quests but loses to a terminal assassination, `AvalonBenchmark` emits a targeted `merlin_cover_pierced` reflective case routed directly to `persuasion_framer.md` alongside the game's `public_events` digest, teaching the genome to disguise Merlin's public rhetoric while letting uninformed Good seats carry focal accusations.

---

## 8.4 Experimental Hygiene: Disjoint Splits, Anchors, and Multi-Objective Scoring

To prevent overfitting and enable rigorous scientific evaluation, the Avalon benchmark enforces three experimental safeguards:

### 1. Disjoint Deterministic Role-Permutation Decks (`train`, `val`, `holdout`)
For each variant, `build_split_decks()` enumerates all unique role permutations, shuffles them once with a fixed seed, and slices **strictly disjoint prefixes** into three splits:

| Split | `5p_standard` | `6p_percival_morgana` | `7p_oberon` | `7p_mordred` | Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train`** | 8 | 4 | 0 | 0 | Reflective evolution and PSRO training. |
| **`val`** | 4 | 2 | 0 | 0 | Model/backend selection and hyperparameter validation. |
| **`holdout`** | 15 | 10 | 5 | 5 | Locked final evaluation—including **zero-shot transfer** to 7-player Mordred and Oberon variants never seen during training! |

An additional compatibility loader supports the upstream 15-preset 5-player cross-play benchmark (`crossplay15`).

### 2. External Baseline Anchors
To measure absolute progress rather than mere self-play drift, CounterArc includes two self-contained external anchors with zero CounterArc runtime imports:
- **`NaiveRuleOpponent` (`naive`)**: A deterministic, instance-isolated rule-based baseline with exact combinatorial team preferences for uninformed good roles, perfect-knowledge play for Merlin, and coordinated heuristic play for evil roles.
- **`FlatTranscriptLLMOpponent` (`A0`)**: The canonical flat-transcript LLM baseline (private role header + rolling 80-line public transcript + strict JSON parsing), isolating the exact value added by CounterArc's epistemic architecture when both sides use the same underlying LLM.

### 3. The Five-Objective Evaluation Vector
Every paired duplicate match produces a five-dimensional Pareto objective vector:

$$\mathbf{f}(\mathcal{G}) = \Bigl(\underbrace{\text{Good\_WR}}_{\text{Good win rate}}, \; \underbrace{\text{Evil\_WR}}_{\text{Evil win rate}}, \; \underbrace{\text{Assassin\_Acc}}_{\text{Terminal ID accuracy}}, \; \underbrace{1 - \text{Brier}}_{\text{Posterior calibration}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{Zero-leak first-try rate}}\Bigr).$$

Optimizing this Pareto vector simultaneously rewards winning as both factions, accurately identifying Merlin at the terminal stage, maintaining well-calibrated role posteriors, and speaking safely without leaning on the sanitizer fallback.

---

## 8.5 End-to-End Lifecycle: Cross-Play, PSRO Evolution, and Exploitability

Putting all eight chapters together, CounterArc exposes four high-level experimental workflows through its CLI:

1. **External Cross-Play (`counterarc crossplay`)**: Evaluates a genome (e.g., `gen0` or an evolved champion) in paired duplicate deals against `naive`, `a0`, or another genome, reporting strictly seat-scoped Good/Evil win rates, Brier calibration, blunder counters, exact McNemar $p$-value, and anti-cipher pass status.
2. **Reflective Evolution (`counterarc evolve`)**: Runs either `crossplay` mode (against a fixed anchor) or `psro` mode (against the exact LP Meta-Nash mixture of a growing policy pool) using either `local` Pareto search or the isolated `gepa` backend. Every candidate is archived with its five-slot genome, seat-scoped metrics, dual gap-trajectory post-mortems, and SQLite worlds, outputting a final `champion.json`.
3. **Exploitability Audit (`counterarc exploit`)**: Freezes a `champion.json` target and runs a bounded $M$-step best-response search against it, reporting empirical `ApproxNashConv` to verify that gains are game-theoretically robust.
4. **Forensic Inspection (`counterarc inspect-archive`)**: Inspects any run's immutable ledger, Pareto frontier, genome diffs, and epistemic turning points offline.

---

## 8.6 Summary

The Avalon plugin demonstrates the full power of CounterArc's hexagonal design:
- Complex domain rules—four canonical variants, asymmetric night vision, secret quest ballots, and terminal assassination—are expressed cleanly through universal stages, scopes, constraints, and likelihood payloads.
- Disjoint splits (including unseen 7-player holdout variants), paired duplicate deals, external `Naive`/`A0` anchors, and five-objective Pareto evaluation turn a notoriously noisy social-deduction game into a rigorous, reproducible benchmark for epistemic multi-agent reasoning.

In Chapter 9, we verify CounterArc's domain-generality directly by examining a second, structurally distinct environment plugin: **Decrypto**.

---

## Study Questions

1. Why does the `holdout` split include `7p_mordred` and `7p_oberon` variants that have $0$ presets in `train` and `val`? What property of CounterArc's architecture does this test?
2. Trace how a 5-player Avalon game with Merlin and Assassin exercises *all five* objectives in $\mathbf{f}(\mathcal{G})$ (`Good_WR`, `Evil_WR`, `Assassin_Acc`, `Calibration_1_minus_Brier`, `Clean_Draft_Rate`).
3. Suppose you wanted to add a *third* environment plugin to CounterArc—for example, a multi-party negotiation or secret-agenda diplomacy game. Which components of CounterArc would you reuse unchanged, and what exact methods and data structures would your new plugin need to implement?

---

## Implementation Pointers

- Avalon `MultiAgentEnvPlugin` stage adapter and visibility/belief seeding: [`src/counterarc/plugins/avalon/plugin.py`](../../src/counterarc/plugins/avalon/plugin.py)
- Vendored instance-isolated Avalon rules engine: [`src/counterarc/plugins/avalon/engine.py`](../../src/counterarc/plugins/avalon/engine.py)
- Deterministic variant decks and disjoint splits: [`src/counterarc/plugins/avalon/presets.py`](../../src/counterarc/plugins/avalon/presets.py)
- External `Naive` and `A0` baseline anchors: [`src/counterarc/plugins/avalon/opponents.py`](../../src/counterarc/plugins/avalon/opponents.py)
- Benchmark orchestration (cross-play & PSRO) and five-objective scoring: [`src/counterarc/plugins/avalon/experiment.py`](../../src/counterarc/plugins/avalon/experiment.py)
- CLI entrypoints: [`src/counterarc/cli.py`](../../src/counterarc/cli.py)
