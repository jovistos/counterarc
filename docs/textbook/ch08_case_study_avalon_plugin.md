# Chapter 8: Case Study — The Avalon Imperfect-Information Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why *The Resistance: Avalon* simultaneously stresses every epistemic, game-theoretic, and communicative layer built in Chapters 1–7.
> 2. Trace how asymmetric Night-0 roles (Merlin, Percival, Morgana, Mordred, Oberon, Assassin, Servants, Minions) translate cleanly into `chain` and `group` events and initial `ConstraintSpace` pins.
> 3. Follow a complete round of Avalon across all five stages, seeing how domain events drive `SubsetCountConstraint`s, $L_0/L_1/L_2$ updates, silent sabotage coordination, and zero-leak speech sanitization without leaking a single Avalon word into the core.
> 4. Explain the experimental design of disjoint `train`/`val`/`holdout` role-permutation splits (including zero-shot transfer to unseen 7-player roles), external `Naive` and `A0` anchors, and the five-objective Pareto vector.

*Welcome to **Part III** of the textbook! Over the past seven chapters, we built an entire epistemic reasoning and evolutionary stack under one self-imposed constraint: **zero domain vocabulary in the core**. Not once did `HeterogeneousBeliefTracker`, `CommonKnowledgeCoordinator`, `SpeculativeSignalingPlanner`, `CrediblePersuasionFramer`, `PSROLeague`, or `EpistemicCritic` import a rule about knights, quests, or codewords.*

*Now it is time to plug real multi-agent worlds into our hexagonal port (`MultiAgentEnvPlugin`) and watch every abstract equation come alive! We begin with CounterArc's first benchmark domain—**The Resistance: Avalon**—tracing how rich social-deduction intrigue maps onto universal stages, visibility scopes, and probability constraints.*

---

## 8.1 Why Avalon Is a Canonical Crucible for Epistemic Reasoning

If you wanted to design a single game from scratch to break naive language-model agents, you could hardly do better than *The Resistance: Avalon* (Don Eskridge, 2012; popularized as an LLM benchmark in *AvalonBench*, Light et al., 2023).

At its core, a small Loyal majority (**Good**) must complete **3 out of 5 quests** while an infiltrated Saboteur minority (**Evil**) tries either to sabotage **3 quests** *or*—even if Good succeeds on 3 quests!—to win at the very last second by having the **Assassin** correctly shoot **Merlin** (Good's secretly informed seer). Look at why those rules create a four-way vice grip that simultaneously exercises Chapters 1 through 4:

1. **Multi-Layered Epistemic Asymmetry (Chapters 1–2)**: Loyal Servants see nothing; informed Evil teammates share common knowledge of one another (unless one of them is the isolated **Oberon**!); **Merlin** privately sees Evil (except the cloaked **Mordred**!); and **Percival** sees two candidates `{Merlin, Morgana}` without knowing which is the true seer and which is the Evil impostor!
2. **Interleaved Sequential and Simultaneous Stages (Chapters 1 & 3)**: Open table speeches, team proposals, and final assassination are **sequential**; team approval ballots and secret quest cards are **simultaneous**.
3. **Silent Sabotage Anti-Coordination (Chapter 3)**: Whenever two informed Evil allies land together on a 1-fail quest, playing `fail` simultaneously exposes both of them, while playing `pass` simultaneously hands Good a free point.
4. **The Ultimate Persuasion Paradox (Chapter 4)**: Merlin *must* steer uninformed Good teammates away from Evil players—yet if Merlin's speeches or votes outrun what `public_space` can justify, the Assassin tracks that total-variation exposure straight to a terminal assassination victory!

CounterArc vendors an **instance-isolated** Avalon state machine (`plugins/avalon/engine.py`, adapted from `jonathanmli/Avalon-LLM` with zero shared global state so parallel matches never interfere) behind `AvalonEnvPlugin`.

---

## 8.2 Translating Night-0 Visibility Into Universal Scopes and `ConstraintSpace` Pins

CounterArc supports four progressively richer Avalon configurations, scaling from 5-player core deduction up to 7-player hidden-cloak and blind-ally variants:

| Variant | Seats | Exact Role Deck | Quest Team Sizes | Required Fails | Key Epistemic Twist |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`5p_standard`** | 5 | 1 Merlin, 2 Servants vs. 1 Assassin, 1 Minion | $(2, 3, 2, 3, 3)$ | $(1, 1, 1, 1, 1)$ | Canonical 60-world deduction + Merlin cover game. |
| **`6p_percival_morgana`** | 6 | 1 Merlin, 1 Percival, 2 Servants vs. 1 Assassin, 1 Morgana | $(2, 3, 4, 3, 4)$ | $(1, 1, 1, 1, 1)$ | Percival must disambiguate `{Merlin, Morgana}` from behavior! |
| **`7p_mordred`** | 7 | 1 Merlin, 1 Percival, 2 Servants vs. 1 Assassin, 1 Morgana, 1 Mordred | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ | **Mordred** is invisible to Merlin; Quest 4 requires **2 fails**! |
| **`7p_oberon`** | 7 | 1 Merlin, 3 Servants vs. 1 Assassin, 1 Minion, 1 Oberon | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ | **Oberon** is Evil, visible to Merlin, *but excluded from the Evil group*! |

Watch how `AvalonEnvPlugin.initial_observations()` translates every single nuance of Avalon's "Night Phase" at Step 0 using **nothing more than Chapter 1's three universal scopes (`public`, `group`, `chain`) and Chapter 2's initial `ConstraintSpace` pins**:

1. **Common-Knowledge Variant Header (`scope="public"`)**: Announces the seat list and role-count composition to all seats. Every seat initializes its **`public_space`** with all valid permutations of that deck (e.g., $|\Omega| = 60$ equally likely worlds in `5p_standard`, $P_{\text{pub}}(\omega) = 1/60$). *Crucially, `public_space` receives zero Night-0 pins!*
2. **Own Role Card (`scope="chain", chain=(seat,)`)**: Every seat learns its own dealt role and pins column `seat` to `(own_role,)` in its private **`focal_space`**.
3. **Informed Evil Coalition (`scope="group", group_members=informed_evil`)**: Every Evil player *except Oberon* receives a single shared `group` event naming `informed_evil`. Notice two consequences that happen **automatically** in the core runtime with zero Avalon-specific code:
   - First, in each informed Evil player's `focal_space`, those seats are pinned to informed-Evil labels (and non-Oberon other seats are pinned away from informed-Evil labels).
   - Second, `CommonKnowledgeCoordinator` (Chapter 3) detects the `scope="group"` episode on their timelines and immediately activates collision-free SHA-256 role rotation among `informed_evil`—while **Oberon**, excluded from `group_members`, cannot coordinate silently with them, matching tabletop rules faithfully!
4. **Merlin's Asymmetric Vision (`scope="chain", chain=(merlin_seat,)`)**: Why does Merlin receive a `chain` event rather than a `group` event? Because the Evil players *do not see Merlin seeing them*! In Merlin's `focal_space`, every visible Evil seat (Assassin, Minion, Morgana, Oberon) is pinned to visible-Evil labels, while in `7p_mordred`, **Mordred** remains unpinned alongside the Loyal Servants—forcing even Merlin to use Bayesian $L_0/L_1/L_2$ filtering to spot Mordred!
5. **Percival's Ambiguous Pair (`scope="chain", chain=(percival_seat,)`)**: Percival receives a private `chain` observation naming two seats $\{s_a, s_b\}$. In Percival's `focal_space`, $s_a$ and $s_b$ are constrained to `("Merlin", "Morgana")` while all other seats exclude both labels—cutting $|\Omega|$ down sharply while leaving the vital 50–50 question (*"Which of the two is the real Merlin and which is Morgana?"*) to behavioral inference!
6. **Opt-In Subgroup & Projected Adversary Spaces (`AvalonEnvPlugin.group_space_specs()`, `--group-spaces {off,own,all}`)**:
   When the opt-in `--group-spaces` flag is enabled (Section 2.6), `AvalonEnvPlugin` exposes two additional exact role spaces without importing any runtime classes into the plugin:
   - **`group:informed_evil` (`kind="own"`, `role="ally_audience"`)**: For informed Evil seats, pins the coalition seats to informed-Evil cards without pinning each seat's own specific card (`focal_space`). In `7p_mordred` ($3$ informed Evil seats), this tracks the exact $3! = 6$-way shared Evil role symmetry (`Assassin` vs. `Morgana` vs. `Mordred`) with isolated per-space $L_0/L_1/L_2$ weights.
   - **`projected:informed_evil` (`kind="projected"`, `role="adversary_observer"`) & the Partial-Cloak Gate**: For Merlin, registers the informed Evil coalition's conditioned posterior **if and only if neither `Mordred` nor `Oberon` is in the deck** (`5p_standard` and `6p_percival_morgana`, where Merlin's Night-0 vision logically determines `informed_evil` with $100\%$ certainty!). Whenever `Mordred` (unseen by Merlin) or `Oberon` (excluded from `informed_evil`) is present, the plugin emits **zero** projected spaces so Merlin never acts on a mis-specified model of the Assassin's mind. *(Empirically, on un-evolved 5-player `GEN0` vs. `A0` [`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0_groups_all.json`], `--group-spaces all` ties the dual-space baseline on Evil [`80%` WR, `1 - Brier = 0.924`] and completes `5/5` Good quest races, confirming that 5p `GEN0` Merlin cover losses occur in open `discussion` rhetoric rather than discrete action proposals—validating why `--group-spaces off` remains the clean zero-overhead default until subgroup channels or multi-tier codebooks are present, as in Chapter 9!)*

---

## 8.3 A Round in the Life of Five Seats: Universal Stages in Motion

To feel how fluidly the plugin and core runtime interact during play, let us trace **one complete round** of Avalon across its five universal stages:

```mermaid
stateDiagram-v2
    [*] --> discussion : Sequential (speech=True, each seat speaks)
    discussion --> team_proposal : Sequential (current leader selects roster)
    team_proposal --> team_vote : Simultaneous (all seats approve / reject)
    team_vote --> discussion : Rejected (< 5 rejections; leader gavel rotates)
    team_vote --> quest_vote : Approved (or 5th-proposal hammer rule)
    quest_vote --> discussion : Match continues (< 3 successes & < 3 failures)
    quest_vote --> assassination : 3rd Quest Success! (Sequential: Assassin shoots)
    quest_vote --> [*] : 3rd Quest Failure! (Evil wins immediately)
    assassination --> [*] : Terminal (Hit Merlin = Evil wins; Miss = Good wins)
```

Follow what happens behind the hexagonal boundary at each transition:

1. **Stage 1 — `discussion` (`sequential`, `speech=True`)**:
   Each seat speaks in turn order. Before the LLM drafts a syllable, `CrediblePersuasionFramer` (Chapter 4) ranks goals by `public_space` plausibility so Merlin never blurts out unsupported Night-0 accusations. `AvalonEnvPlugin.sanitizer_for(actor, stage)` attaches `AvalonDraftSanitizer` configured with the current `num_players` and required `team_size`: if a draft accidentally mentions `"Merlin"`, `"Morgana"`, `"my hidden teammate"`, or hallucinates *"let's send a 4-person team"* on a 2-person quest, Stage 1/3 deterministic sanitization strips or repairs it before broadcast while logging `verification_sanitizations`.
2. **Stage 2 — `team_proposal` (`sequential`, active leader)**:
   `drive_match` passes the leader's read-only **`BeliefView`** into `legal_actions(actor, stage, belief_view=...)`, allowing `AvalonEnvPlugin` to appraise POV-strict roster probabilities directly from the seat's calibrated (and potentially evolved) `HeterogeneousBeliefTracker` without maintaining shadow belief spaces. The leader receives every legal $\binom{n}{m}$ team roster as an `ActionCandidate`. Each candidate declares:
   - a canonical **`ActionObservationSpec`** in `public_observation` (matching the exact `legal_actions` and `domain_context` emitted on commit, and supplying how likely a Good vs. Evil leader is to propose that roster), so `SpeculativeSignalingPlanner` computes $\Delta_{\text{TV}}(a)$ exposure and checks whether the roster breaches any `"I will exclude seat X"` commitment just voiced in `discussion`; and
   - two `outcome_branches` (*Approved* vs. *Rejected*), weighted by every voter's online approval propensity $\alpha_v$, with `belief_eval` scoring exact combinatorial quest-failure risk and credal bounds under the leader's `focal_space`! Core's 3-objective credal-interval Pareto shield (parameterized by `frontier_policy.py`) prunes dominated rosters and hands the ranked Pareto frontier to the LLM.
3. **Stage 3 — `team_vote` (`simultaneous`, all seats)**:
   All $n$ seats submit `approve` or `reject` concurrently. When ballots reveal publicly, every seat's `HeterogeneousBeliefTracker` updates both `public_space` and `focal_space` through the $L_0/L_1/L_2$ mixture filter, updates each voter's behavioral profile $w_j$, and updates each voter's Beta-Bernoulli approval propensity $\alpha_j$!
4. **Stage 4 — `quest_vote` (`simultaneous`, approved team members)**:
   Loyal players have one legal action (`pass`); Evil players on the team have `("pass", "fail")` enriched with `coordination` metadata (`required_failures = 1` or `2` on 7p Quest 4!). Informed Evil seats invoke `CommonKnowledgeCoordinator.sabotage_assignments()`, allocating the exact needed `fail` count with **zero double-fail collisions**. When the shuffled outcome reveals $k$ fail cards on team $T$, the plugin emits a public `SubsetCountConstraint` ($|\{j \in T : \omega_j \in \text{Evil}\}| \ge k$), pruning impossible worlds across the entire table!
5. **Stage 5 — `assassination` (`sequential`, `terminal=True`, Assassin seat)**:
   If Good completes its 3rd quest, the Assassin gets one final shot to identify Merlin. Every target candidate carries `terminal=True` (clamping $V_{\text{cont}}(a) = 0$) and `catastrophic_if_zero_target` (automatically pruning any seat proven $0\%$ likely to be Merlin in the Assassin's `focal_space`, such as the Assassin's own Evil teammate!). And if the Assassin *does* hit Merlin, `AvalonBenchmark` emits a high-priority `merlin_cover_pierced` post-mortem case routed straight to `persuasion_framer.md` (Chapter 7) so the next generation learns better stealth!

---

## 8.4 Experimental Hygiene: Disjoint Splits, Zero-Shot Scaling, Anchors, and Objectives

Turning a high-variance social game into reproducible science demands strict experimental hygiene (`plugins/avalon/presets.py` and `experiment.py`):

### 1. Strictly Disjoint Role-Permutation Decks & Zero-Shot 7-Player Transfer
For each variant, `build_split_decks()` enumerates distinct role deals, shuffles once with a fixed deterministic seed, and slices non-overlapping partitions into `train`, `val`, and `holdout`:

| Dataset Split | `5p_standard` | `6p_percival_morgana` | `7p_oberon` | `7p_mordred` | Scientific Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train`** | 8 deals (16 games) | 4 deals (8 games) | **0** | **0** | Reflective evolution & PSRO meta-game training. |
| **`val`** | 4 deals (8 games) | 2 deals (4 games) | **0** | **0** | Model checkpointing and hyperparameter selection. |
| **`holdout`** | 15 deals (30 games) | 10 deals (20 games) | **5 deals (10 games)** | **5 deals (10 games)** | Locked final test—including **zero-shot out-of-distribution generalization**! |

Look closely at the two right-hand columns of `holdout` (`7p_oberon` and `7p_mordred`): **neither variant ever appears during `train` or `val`!** Why hold out entire 7-player mechanics (unseen Mordred invisibility, unseen Oberon isolation, and unseen 2-fail Quest 4 thresholds)? Because a brittle, overfit prompt memorizes 5-player seat patterns, whereas a genuinely domain-general epistemic genome transfers zero-shot to 7-player variants it has never experienced! *(For direct comparison with prior literature, `crossplay15` also loads the standard 15-deal 5-player cross-play deck.)*

### 2. Self-Contained External Baseline Anchors (`Naive` and `A0`)
To ensure progress is measured against fixed external yardsticks rather than incestuous self-play alone, `plugins/avalon/opponents.py` implements two external baselines with **zero imports from `counterarc.runtime`**:
- **`NaiveRuleOpponent` (`naive`)**: A fast, deterministic combinatorial baseline—uninformed Good seats track failed-team intersections, Merlin plays perfect-knowledge exclusions, and Evil seats follow coordinated heuristic rules.
- **`FlatTranscriptLLMOpponent` (`A0`)**: The canonical flat-transcript LLM baseline from Chapter 1.1 (private role header + rolling 80-line public transcript + JSON parser) powered by the **exact same underlying LLM** as `CounterArcAgent`—isolating $100\%$ of any performance delta strictly to CounterArc's epistemic harness!

### 3. The Five-Objective Avalon Pareto Vector
Across paired duplicate matches (Candidate plays Good + Candidate plays Evil on every deal), performance is preserved as a five-dimensional Pareto vector rather than squashed into a single lossy scalar:

$$\mathbf{f}_{\text{Avalon}}(\mathcal{G}) = \Bigl(\underbrace{\text{Good\_WR}}_{\text{Loyal win rate}}, \; \underbrace{\text{Evil\_WR}}_{\text{Saboteur win rate}}, \; \underbrace{\text{Assassin\_Acc}}_{\text{Terminal Merlin ID rate}}, \; \underbrace{1 - \text{Brier}}_{\text{Role posterior calibration}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{1st-try leak-free speech}}\Bigr).$$

Notice how tightly these five axes reinforce one another: a genome cannot climb the Pareto frontier by playing recklessly as Good (which hurts `Good_WR` via assassination), nor by winning only one faction, nor by guessing wildly without calibrated beliefs ($1 - \text{Brier}$), nor by relying on the deterministic sanitizer crutch (`Clean_Draft_Rate`).

---

## 8.5 End-to-End CLI Workflows

Every experimental workflow from Chapters 6 and 7 runs reproducibly from a single CLI command (`counterarc`):

1. **Paired Duplicate Cross-Play (`counterarc crossplay`)**: Benchmarks `gen0` or a saved `champion.json` against `naive`, `a0`, or another genome across any split (`train`, `val`, `holdout`, `crossplay15`)—with optional `--group-spaces {off,own,all}` A/B ablation—outputting seat-scoped Good/Evil win rates, Brier calibration, blunder counts, exact McNemar $p$-value, and `FrozenListenerGate` intelligibility.
2. **Reflective Harness Evolution (`counterarc evolve`)**: Evolves the five-slot genome in either `crossplay` mode or `psro` mode using `--backend local` or `--backend gepa`, saving immutable candidate snapshots, SQLite private worlds, and the winning `champion.json`.
3. **Bounded Exploitability Audit (`counterarc exploit`)**: Locks `champion.json` and runs an $M$-step adversarial best-response search to measure empirical `ApproxNashConv`.
4. **Offline Forensic Inspection (`counterarc inspect-archive`)**: Queries any archived run's `ledger.jsonl`, Pareto frontier, unified slot diffs, and epistemic turning points.

---

## 8.6 Summary

Chapter 8 demonstrated CounterArc's complete stack operating in concert on a multi-faction social-deduction benchmark:
- Asymmetric Night-0 visions—including Percival's ambiguous pair, Mordred's cloak, and Oberon's isolation—map cleanly onto universal `public`/`group`/`chain` observations and `ConstraintSpace` pins without adding a single Avalon keyword to `counterarc.runtime`.
- Disjoint splits with unseen 7-player holdout variants, matched-LLM `A0` anchors, and five-objective paired evaluation provide a rigorous empirical testbed.

Yet testing an architecture on *one* game—no matter how rich—leaves a lingering doubt: *did our "universal" abstractions secretly fit social deduction by coincidence?* To prove genuine domain-generality, we must drop the **exact same unmodified runtime, league, critic, and evolutionary loop** into a completely different family of strategic problem—where roles are public, secrets are English words, and Theory of Mind revolves around linguistic pragmatics and codebreaking. We do exactly that in **Chapter 9: Decrypto**.

---

## Theoretical & Bibliographic Notes

- **Avalon as an AI Benchmark**: Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu (*"AvalonBench: Evaluating LLMs Playing the Game of Avalon"*, NeurIPS Workshop, arXiv:2310.05036, 2023) and Light et al. (*"Strategist: Self-improvement of LLM Decision Making via Bi-Level Tree Search"*, *ICLR*, arXiv:2408.10635, 2025) established *The Resistance: Avalon* as a premier benchmark for multi-agent deception, deduction, and LLM strategic search; CounterArc's vendored rules engine and `NaiveRuleOpponent` adapt `jonathanmli/Avalon-LLM` into an instance-isolated hexagonal plugin.
- **Deductive & Bayesian Play in Resistance Games**: Serrino et al. (*"Finding Friend and Foe in Multi-Agent Games" / DeepRole*, *AAAI*, 2019) combined CFR lookahead with explicit joint belief distributions over the 60 role assignments of 5-player Avalon—the game-theoretic cousin of CounterArc's `ConstraintSpace` representation.

---

## Exercises

1. **Analytical (Counting Worlds Across Night-0 Pins)**: In `5p_standard` (1 Merlin, 2 identical Loyal Servants, 1 Assassin, 1 Minion across 5 seats), verify combinatorially that `public_space` begins with $|\Omega| = \frac{5!}{1!\,2!\,1!\,1!} = 60$ distinct role worlds. How many worlds survive with non-zero probability at Step 0 inside:
   - *(a)* a Loyal Servant's `focal_space`?
   - *(b)* the Assassin's `focal_space` (remembering `scope="group"` names the Assassin and the Minion)?
   - *(c)* Merlin's `focal_space` (remembering Merlin sees which two seats are Evil, *but* does not initially know which of the two holds the Assassin card vs. the Minion card)?
2. **Conceptual (Zero-Shot Transfer to `7p_mordred`)**: In `7p_mordred`, Quest 4 requires **two** fail cards (`required_failures = 2`) instead of one, and Mordred is invisible to Merlin. Trace how an agent trained *only* on 5- and 6-player games handles both twists automatically at test time without changing a single line of `CommonKnowledgeCoordinator` or `HeterogeneousBeliefTracker`.
3. **Design (Adding a Third Plugin)**: Suppose you want to adapt a 4-player hidden-agenda diplomatic negotiation game (where players share bilateral treaties in pairs and vote on resource treaties) to `MultiAgentEnvPlugin`. List the exact methods your plugin class must implement and explain how bilateral secret treaties map to `ObservationEvent` scopes.

---

## Implementation Pointers

- Avalon `MultiAgentEnvPlugin` adapter, Night-0 pinning, and action candidate construction: [`src/counterarc/plugins/avalon/plugin.py`](../../src/counterarc/plugins/avalon/plugin.py)
- Vendored instance-isolated Avalon state machine: [`src/counterarc/plugins/avalon/engine.py`](../../src/counterarc/plugins/avalon/engine.py)
- Deterministic variant permutation decks and disjoint splits: [`src/counterarc/plugins/avalon/presets.py`](../../src/counterarc/plugins/avalon/presets.py)
- Deterministic Avalon draft sanitizer: [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py)
- Self-contained `Naive` and `A0` external baselines: [`src/counterarc/plugins/avalon/opponents.py`](../../src/counterarc/plugins/avalon/opponents.py)
- Avalon benchmark runner and five-objective Pareto evaluation: [`src/counterarc/plugins/avalon/experiment.py`](../../src/counterarc/plugins/avalon/experiment.py)
- Unified CLI commands: [`src/counterarc/cli.py`](../../src/counterarc/cli.py)

---

**Previous**: [Chapter 7 — Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution](ch07_epistemic_critics_and_harness_evolution.md) | **Next**: [Chapter 9 — Case Study: The Decrypto Theory-of-Mind and Codebreaking Benchmark](ch09_case_study_decrypto_plugin.md)
