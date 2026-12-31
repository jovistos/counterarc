# Chapter 8: Case Study — The Avalon Imperfect-Information Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Explain** why *The Resistance: Avalon* acts as an end-to-end epistemic crucible stressing every layer built in Chapters 1–7, and how `AvalonGameEnvironment` (`plugins/avalon/engine.py`) isolates vendored state and per-instance RNGs behind `EpisodeEnv`, `CoarseLabelEnv`, and `SpeechPreviewEnv` (`plugins/avalon/env.py`).
> 2. **Construct** Step-0 Night-phase belief seeds (`EpistemicSeed`) across all four supported role configurations (`5p_standard`, `6p_percival_morgana`, `7p_mordred`, `7p_oberon`), mapping private cards, Percival's two-role ambiguity, informed Spy common knowledge, and **POV-strict zero-leak partial `projected:informed_evil` adversary spaces** without leaking `Mordred` or `Oberon`.
> 3. **Trace** a full Avalon round across all five universal stages (`discussion`, `team_proposal`, `team_vote`, `quest_vote`, `assassination`), showing how **world-conditioned `ActionLikelihoodOp`s**, **`FragileRoleSurvivalSpec`** (yielding both Merlin camouflage and Servant decoy cover from a single inner product), **`QuotaCoordinationSpec`**, **`SubsetConstraintOp` + `SubsetCountLikelihoodOp`**, and belief-view **`terminal_utility = p_merlin`** drive the unmodified core runtime.
> 4. **Analyze** Avalon's two-way public communication pipeline: how `communication_goals` synthesizes faction-aware `GoalOption`s, how `AvalonDraftSanitizer` repairs hidden-role leaks and roster-size hallucinations deterministically at zero extra LLM cost, and how `preview_speech_ops` (`SpeechPreviewEnv`) + dual-ratio `RelationalClaimOp`s score Best-of-$`N`$ drafts against exposure risk without allowing cheap talk to swamp voting posteriors.
> 5. **Orchestrate** reproducible Avalon evaluations and reflective evolution campaigns via declarative `EnvironmentPackage` (`plugins/avalon/package.py`), prefix-disjoint `train`/`val`/`holdout` decks (including zero-shot 7-player OOD transfer), `_BinarySideBeliefView` external anchors (`naive`, `a0`, `shallow`, `random`), the five-objective Pareto vector, three slot-targeted `DiagnosticRule`s (including `avalon_merlin_camouflage`), and unified `counterarc` v2 CLI commands.

*Welcome to **Part III** of the textbook! Over the past seven chapters, we engineered an entire five-layer epistemic reasoning and reflective evolution stack under uncompromising domain-generality invariants: **zero game-specific vocabulary in `core` or `runtime`, zero `getattr` backdoors into rules state, and zero hardcoded `good`/`evil` assumptions outside plugins**. Now it is time to plug real multi-agent worlds into `EpisodeEnv` and `EnvironmentPackage` and watch every equation from Parts I and II come alive in concert. We begin with CounterArc's flagship social-deduction benchmark—**The Resistance: Avalon**.*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
>
> Reading a 2,300-line environment plugin is effortless once you follow the five translation questions that `plugins/avalon/` answers in order:
> 1. **Why This Benchmark & How Is State Isolated? (Section 8.1)**: *Why does Avalon simultaneously stress belief tracking, silent anti-coordination, fragile-role camouflage, and verified speech—and how do we vendor an external rules engine for massive thread-pool concurrency without global state or vocabulary leaks?*
> 2. **How Does Night-0 Asymmetric Vision Enter Dual & Group Spaces? (Section 8.2)**: *How do private role cards, Spy coalitions, Percival's `{Merlin, Morgana}` ambiguity, Mordred's hidden cloak, and Oberon's blind isolation become `chain`/`group` events, `ConstraintSpace` pins, and zero-leak partial adversary observer spaces?*
> 3. **How Do Five Tabletop Phases Become Universal Epistemic IR? (Section 8.3)**: *Across `discussion`, `team_proposal`, `team_vote`, `quest_vote`, and `assassination`, how do world-conditioned action likelihoods, `FragileRoleSurvivalSpec`, public-roster `QuotaCoordinationSpec`, and direct `p_merlin` terminal utilities steer the unmodified planner?*
> 4. **How Does Public Discussion Stay Persuasive Yet Zero-Leak? (Section 8.3.1)**: *How do `AvalonDraftSanitizer`, `SpeechPreviewEnv.preview_speech_ops`, and dual-ratio `RelationalClaimOp`s let seats accuse and vouch without leaking role cards, hallucinating illegal team sizes, or getting swamped by cheap-talk bluffing?*
> 5. **How Are Tournaments, Splits, Baselines, and Evolution Packaged? (Sections 8.4–8.6)**: *How does `plugins/avalon/package.py` wire disjoint 5p/6p/7p splits, `_BinarySideBeliefView` external baselines, five Pareto objectives, and three post-mortem `DiagnosticRule`s into `MatchEvaluator` and the `counterarc` CLI?*

---

## 8.1 Why Avalon Is a Canonical Crucible for Epistemic Reasoning

### 8.1.1 The Four-Way Strategic Vice Grip of Social Deduction

If you set out to invent a single tabletop game specifically engineered to break naive LLM agents—and to exercise every mathematical module developed across Chapters 1 through 7 simultaneously—you could hardly design a sharper testbed than *The Resistance: Avalon* (Don Eskridge, 2012; established as an LLM benchmark in *AvalonBench*, Light et al., 2023, and *Strategist*, Light et al., 2025).

Consider a standard 5-player table (`seat_0` through `seat_4`). Before Round 1 begins, a hidden deck deals **three Loyalists of Arthur** (**Resistance**: one **Merlin** and two uninformed **Loyal Servants**) against **two Minions of Mordred** (**Spies**: one **Assassin** and one **Minion**). Across up to five quests requiring teams of sizes $`(2, 3, 2, 3, 3)`$, the two factions fight under asymmetric victory conditions:

- **Resistance's Double Burden**: Resistance must **both** complete **3 out of 5 quests** (where even a single anonymous `fail` card on any 5-player quest sabotages the mission) **and** keep **Merlin's identity hidden** at the end of the match!
- **The Spies' Dual Win Paths**: Spies win immediately if they sabotage **3 quests** (or force 5 consecutive rejected proposals under variants without hammer, though standard AvalonBench uses the **5th-proposal hammer rule**, auto-approving Round 4's proposal). Even more decisively, **even if Resistance completes 3 quests first**, the game does *not* end: play enters Stage 5 (`assassination`), where the **Assassin** names a single Resistance seat. If that seat is **Merlin**, the Spies steal victory at the final second!

Pause and trace what happens at **Round 1, Quest 1** (`team_size = 2`) to see why this single rule set creates a **four-way strategic vice grip**:

1. **Multi-Layered Epistemic Asymmetry (Chapters 1–2)**:
   At Step 0, no two role types inhabit the same epistemic universe:
   - Uninformed **Servants** know only their own card (`24` surviving worlds out of `60` in `5p_standard`).
   - Informed **Spies** (`Assassin`, `Minion`, `Morgana`, `Mordred`) share **common knowledge** of one another—*except* **Oberon** (`7p_oberon`), who is Evil yet mutually blind to the Spy coalition!
   - **Merlin** privately sees every Spy—*except* **Mordred** (`7p_mordred`), whose cloak hides inside the unpinned Servant pool, forcing even Merlin to run Bayesian $`L_0/L_1/L_2`$ behavioral inference!
   - **Percival** (`6p_percival_morgana`, `7p_mordred`) sees two special seats `{Merlin, Morgana}` without knowing which is Resistance's seer and which is the Spy impostor mimicking Merlin!
2. **Interleaved Sequential and Simultaneous Modalities (Chapters 1 & 3)**:
   Every quest attempt interleaves **sequential public speech** (`discussion`), **sequential leadership** (`team_proposal`), **simultaneous public roll-call voting** (`team_vote`), and **simultaneous anonymous ballot shuffling** (`quest_vote`), culminating in **sequential terminal targeting** (`assassination`).
3. **Silent Sabotage Anti-Coordination (Chapter 3)**:
   Suppose `Assassin` and `Minion` both land on a 3-player Quest 2 roster requiring only $`1`$ `fail` card (`required_failures = 1`). No secret Spy chat channel exists during `quest_vote`. If both Spies play `fail` independently, the public outcome reveals **`2 failure cards`**, mathematically proving to the entire table that at least two members of that 3-seat team are Spies (`double_fail_quests`)! Conversely, if both Spies defer to each other and play `pass`, Resistance wins Quest 2 for free. Only common-knowledge symmetry breaking (`QuotaCoordinationSpec` + `SymmetryCoordinator` in Chapter 3.1) resolves this collision without secret communication.
4. **The Seer's Paradox: Merlin Camouflage vs. Servant Decoys (Chapters 2, 3 & 4)**:
   Suppose `seat_1` (a Servant) proposes `{seat_1, seat_3}` on Round 1, Quest 1—unknowingly putting `seat_3` (`Assassin`) on the mission. Uninformed `public_space` sees zero evidence against `seat_3` yet. If `seat_0` (`Merlin`) immediately blasts `seat_3` in `discussion` and votes `reject` every time `seat_3` or `seat_4` touches a roster, Resistance may win three clean quests—only for `seat_3`'s `Assassin` tracker (whose `focal_space` *already knows* `seat_3` and `seat_4` are the exact Spies!) to compute $`P(\text{seat\_0} = \text{Merlin}) \approx 0.96`$ and snipe `seat_0` effortlessly! Conversely, if an uninformed **Loyal Servant** (`seat_2`) occasionally takes bold, decisive anti-suspect stances that look "Merlin-like" to the Spies, `seat_2` acts as an **epistemic decoy**, pulling Assassin probability mass *away* from the real Merlin!

### 8.1.2 Instance-Isolated Vendoring and the Zero-Vocabulary Adapter Boundary

To maintain apples-to-apples rule compatibility with published *AvalonBench* and *Strategist* evaluations while satisfying CounterArc's thread-parallel execution and zero-leak contracts, `src/counterarc/plugins/avalon/` cleanly separates **vendored tabletop mechanics** (`engine.py`) from **typed epistemic translation** (`env.py`, `epistemics.py`, `appraisal.py`).

In upstream `jonathanmli/Avalon-LLM`, game configuration attributes and mutable turn trackers lived partially on class attributes and mutated process-global Python `random` / `numpy.random` streams—making concurrent multi-match evaluation race-prone and non-reproducible. `plugins/avalon/engine.py` fixes both defects at the vendoring boundary:

- **`AvalonBasicConfig` & `AvalonGameEnvironment`**: Every match owns a completely isolated `AvalonGameEnvironment` instance with its own `self._rng = np.random.default_rng(seed)`, instance-bound NumPy arrays (`self.roles`, `self.is_good`), and initialized vote buffers (`self.quest_team_votes`). Dozens of paired duplicate deals can execute simultaneously inside `MatchEvaluator`'s worker pools without a single shared mutable byte.
- **Strict Protocol Conformance (`EpisodeEnv` + `CoarseLabelEnv` + `SpeechPreviewEnv`)**:
  `AvalonEnvPlugin` wraps `AvalonGameEnvironment` behind three typed protocols from `counterarc.core.ports`:
  1. **`EpisodeEnv`**: Exposes `topology()` returning `GameTopology(payoff_kind="team_zero_sum", factions=("resistance", "spies"), seat_factions=..., utility_unit="win_share", baseline_utility=0.5, raw_utility_bounds=(0.0, 1.0))`, `epistemic_seed(seat_id)`, `initial_observations()`, `current_stage()`, `legal_actions(..., belief_view=...)`, `communication_goals(..., belief_view=...)`, `sanitizer_for(...)`, `apply(decisions)`, and `seat_outcomes()`.
  2. **`CoarseLabelEnv`**: Implements `coarse_ground_truth_labels()` mapping every Resistance seat to `GOOD_LABELS | frozenset({"good", "resistance"})` and every Spy seat to `EVIL_LABELS | frozenset({"evil", "spies"})`. That single method enables `drive_match` (`core/match.py`) to run **two** `CalibrationEvaluator`s in parallel on every post-quest step: fine-grained **8-role Brier** (`ground_truth_labels()`) and coarse binary **Side Brier** (`coarse_ground_truth_labels()`), allowing exact calibration comparisons against external baselines (`Naive` and `A0`) that only estimate binary Good/Evil probabilities!
  3. **`SpeechPreviewEnv`**: Implements `preview_speech_ops(actor_id, stage, draft_text)` so `VerifiedSpeechPipeline` (Chapter 4.4) translates candidate Best-of-$`N`$ discussion drafts into standard `RelationalClaimOp`s and scores Merlin/Spy exposure shifts via `tracker.appraise_speech_ops(...)` at **zero extra LLM calls**!

#### Anti-Pattern Contrast: Domain-Coupled Agent Branches vs. Pure Epistemic IR Translation

```python
# ANTI-PATTERN: Leaking Avalon role names and rules state into the agent runtime!
# 1. Breaks domain-generality: Decrypto, Leduc, and Diplomacy have no "Merlin" or "quest".
# 2. Risks omniscient zero-leak violations via direct `env.game.roles` inspection.
# 3. Prevents evolved `.py` genome slots from transferring across game topologies.
def broken_agent_score(agent, env, candidate_team):
    if agent.private_role == "Merlin":
        # Direct rules tunnel + hardcoded game logic inside the agent!
        spies_on_team = [p for p in candidate_team if not env.game.is_good[p]]
        return -10.0 if spies_on_team else 1.0 - 0.85 * agent.estimate_assassin_gaze()
```

Compare that anti-pattern with CounterArc's strict architectural boundary, where `core/` and `runtime/` never see the strings `"Merlin"`, `"Oberon"`, or `"quest_vote"` as special keywords—only generic `ConstraintSpace` label indices, `ActionLikelihoodOp` tables, `FragileRoleSurvivalSpec` target tuples, and `QuotaCoordinationSpec` rosters:

```mermaid
flowchart LR
    subgraph Plugin["Avalon Plugin Layer (src/counterarc/plugins/avalon/)"]
        ENG["engine.py: AvalonGameEnvironment (Instance-Isolated Rules & RNG)"]
        PLG["env.py + epistemics.py + appraisal.py: AvalonEnvPlugin (EpisodeEnv + CoarseLabelEnv + SpeechPreviewEnv)"]
        SAN["sanitizer.py: AvalonDraftSanitizer & core/json_parse.py Parsers"]
        PKG["package.py: PACKAGE + presets.py + naive.py (_BinarySideBeliefView)"]
        ENG --> PLG
        SAN --> PLG
        PLG --> PKG
    end

    subgraph TypedIR["Zero-Vocabulary Boundary (counterarc.core)"]
        IR["EpistemicSeed, GroupSpaceSpec, StageSpec, ActionCandidate, Conditioned ActionLikelihoodOp, FragileRoleSurvivalSpec, QuotaCoordinationSpec, RelationalClaimOp"]
    end

    subgraph CoreRuntime["Unmodified Domain-General Stack (Layers 1-5)"]
        TRK["HeterogeneousBeliefTracker (Dual + Own/Projected Group Spaces)"]
        PLN["SpeculativeSignalingPlanner & SymmetryCoordinator"]
        SPH["CrediblePersuasionFramer & VerifiedSpeechPipeline"]
        EVO["MatchEvaluator, EpistemicCritic & LocalParetoBackend / GEPA"]
        TRK --> PLN --> SPH --> EVO
    end

    PLG -->|"Emits Typed IR Only"| IR -->|"Drives Unmodified Math"| CoreRuntime
```

---

## 8.2 Translating Night-0 Visibility Into Universal Scopes and Zero-Leak Partial Projections

### 8.2.1 The Four Canonical Avalon Role Variants and Combinatorial World Counts

Before any player speaks on Day 1, Avalon executes a silent **Night Phase** whose exact information structure depends on the role deck. `plugins/avalon/presets.py` (`ROLE_VARIANTS`) defines four progressively richer benchmark variants matching the upstream *AvalonBench* / *Strategist* specification:

| Variant | $`N`$ | Resistance Roster ($`G`$) | Spies Roster ($`E`$) | Quest Team Sizes | Required Fails | Public Worlds $`\|\Omega_{\text{pub}}\|`$ | Core Epistemic Challenge |
| :--- | :-: | :--- | :--- | :-: | :-: | :-: | :--- |
| **`5p_standard`** | 5 | 1 `Merlin`, 2 `Servant` | 1 `Assassin`, 1 `Minion` | $`(2, 3, 2, 3, 3)`$ | $`(1, 1, 1, 1, 1)`$ | $`\frac{5!}{1!2!1!1!} = \mathbf{60}`$ | Canonical 60-world deduction + Merlin camouflage vs. Assassin snipe. |
| **`6p_percival_morgana`** | 6 | 1 `Merlin`, 1 `Percival`, 2 `Servant` | 1 `Assassin`, 1 `Morgana` | $`(2, 3, 4, 3, 4)`$ | $`(1, 1, 1, 1, 1)`$ | $`\frac{6!}{1!1!2!1!1!} = \mathbf{360}`$ | **Percival** sees `{Merlin, Morgana}` as an unordered pair and must disambiguate seer from impostor! |
| **`7p_mordred`** | 7 | 1 `Merlin`, 1 `Percival`, 2 `Servant` | 1 `Assassin`, 1 `Morgana`, 1 `Mordred` | $`(2, 3, 3, 4, 4)`$ | $`(1, 1, 1, \mathbf{2}, 1)`$ | $`\frac{7!}{1!1!2!1!1!1!} = \mathbf{2{,}520}`$ | **Mordred** is invisible to Merlin! Quest 4 requires **2 fails** (`active_count=2`). |
| **`7p_oberon`** | 7 | 1 `Merlin`, 3 `Servant` | 1 `Assassin`, 1 `Minion`, 1 `Oberon` | $`(2, 3, 3, 4, 4)`$ | $`(1, 1, 1, \mathbf{2}, 1)`$ | $`\frac{7!}{1!3!1!1!1!} = \mathbf{840}`$ | **Oberon** is Evil and visible to Merlin, *but excluded from the Spy group*! |

Notice how cleanly exact finite-hypothesis enumeration (`canonarc.tom.ConstraintSpace`, Chapter 2.1) scales across every single variant: even the richest 7-player deck (`7p_mordred`) spans only $`|\Omega_{\text{pub}}| = 2{,}520`$ joint role assignments—meaning vectorized NumPy likelihood updates execute in microseconds with **zero particle degeneracy and zero Monte Carlo sampling noise**!

### 8.2.2 Universal Night-0 Scopes (`chain` vs. `group`) and Exact `ConstraintSpace` Pinning

How does `AvalonEnvPlugin` (`plugins/avalon/env.py` and `plugins/avalon/epistemics.py`) encode every subtlety of Avalon's Night Phase without introducing a single Avalon-specific branch in `drive_match` or `HeterogeneousBeliefTracker`? By combining **universal event visibility scopes** (`ObservationEvent.scope` from Chapter 1.3) with **per-seat `ConstraintSpace.from_label_counts` label pins**:

1. **Unpinned Common-Knowledge Public Space (`EpistemicSeed.public_space`)**:
   Constructed once via `ConstraintSpace.from_label_counts(self.seat_ids, counts, pinned_labels=None)`. Every seat starts with the exact same uniform prior over all $`|\Omega_{\text{pub}}|`$ valid permutations of the variant's role multiset, with **zero** Night-0 pins.
2. **Private Own-Card Assignment (`scope="chain", chain=(seat,)`)**:
   Every seat receives `seed_role_{seat}` (`kind="role_assignment"`) scoped strictly to `(seat,)`—and `_focal_pins(seat)` pins `{seat: (role,)}` in that seat's `focal_space`. For a Loyal `Servant` in `5p_standard`, pinning `seat_1 = Servant` immediately prunes $`|\Omega_{\text{focal}}|`$ from $`60`$ down to $`4! = \mathbf{24}`$ worlds (the permutations of `{Merlin: 1, Servant: 1, Assassin: 1, Minion: 1}` across the 4 other seats).
3. **Informed Spy Coalition (`scope="group", group_members=tuple(informed_evil)`)**:
   `informed_evil` collects every seat where `side == "evil" and role != "Oberon"`. When `len(informed_evil) > 1`, `AvalonEnvPlugin` emits **one** shared `ObservationEvent` (`event_id="seed_evil_group"`, `scope="group"`, `group_members=group`). That `scope="group"` tag accomplishes two things simultaneously:
   - `observations_for_seat` delivers the event *only* to informed Spies (never to Resistance and never to `Oberon`);
   - `CounterArcAgent` records `group_members` in `active_groups()`, so `SymmetryCoordinator` (Chapter 3.1) automatically recognizes `informed_evil` as a common-knowledge coordination coalition—while returning `None` for `Oberon` and every Resistance seat!
   Meanwhile, inside `engine.py`, `get_partial_sides(player)` marks every informed Spy partner as `0` (`EVIL_LABELS`). Notice a crucial deduction built directly into `get_partial_sides`:
   - In variants **without `Oberon`** (`5p_standard`, `6p_percival_morgana`, `7p_mordred`), an informed Spy knows *all* Evil seats, so every non-Spy seat is deductively pinned to `1` (`GOOD_LABELS`)! For `Assassin` in `5p_standard`, `seat_3 = Assassin`, `seat_4 = Minion`, and `{seat_0, seat_1, seat_2}` are pinned to `{Merlin, Servant}`—leaving just $`\binom{3}{1} = \mathbf{3}`$ surviving worlds in `focal_space` (which of the 3 Resistance seats is Merlin!).
   - In **`7p_oberon`**, `has_hidden = ("Oberon" in present)` is `True`! Neither `Assassin` nor `Minion` knows which of the 5 remaining seats is `Oberon`: the known Spy partner is pinned to `EVIL_LABELS` (`{"Assassin", "Minion", "Oberon"}`, 2 remaining choices after own card) while the 5 other seats stay `-1` (`{Merlin: 1, Servant: 3, plus whichever Evil card was not assigned to the partner}`), leaving $`2 \times \frac{5!}{1!3!1!} = \mathbf{40}`$ surviving worlds in each informed Spy's `focal_space` (and $`\frac{6!}{1!3!1!1!} = \mathbf{120}`$ worlds in isolated `Oberon`'s own `focal_space`)!
4. **Merlin's Asymmetric Vision (`scope="chain", chain=(merlin_seat,)`)**:
   Why is Merlin's Night-0 vision (`seed_{seat}_merlin_vision`) emitted with `scope="chain", chain=(merlin_seat,)` instead of `scope="group"`? Because Night vision is **one-way**: Merlin sees the non-cloaked Spies (`Assassin`, `Morgana`, `Oberon`, `Minion`), *but the Spies do not see who Merlin is*!
   - In `5p_standard`, `6p_percival_morgana`, and `7p_oberon` (`has_hidden = False`), Merlin sees *every* Evil seat (`0`) and therefore deductively pins every other seat to `GOOD_LABELS` (`1`). In `5p_standard`, Merlin knows `{seat_1, seat_2}` are both `Servant` and `{seat_3, seat_4}` are `{Assassin, Minion}`, leaving just $`2! = \mathbf{2}`$ worlds in Merlin's `focal_space` (and $`2! \times \frac{3!}{1!2!} = \mathbf{6}`$ worlds in `6p_percival_morgana`, or $`3! = \mathbf{6}`$ worlds in `7p_oberon`)!
   - In **`7p_mordred`** (`has_hidden = True`), `get_partial_sides` marks the two visible Spies (`Assassin` and `Morgana`) as `0` (`EVIL_LABELS`, $`3 \times 2 = 6`$ ordered label pairs from `{"Assassin", "Morgana", "Mordred"}`), while leaving **`Mordred` and the 3 other Good seats (`Percival` + 2 `Servant`s) at `-1`** ($`\frac{4!}{1!2!1!} = 12`$ ways)! Thus Merlin's `focal_space` retains $`6 \times 12 = \mathbf{72}`$ worlds—forcing Merlin to infer which of the four unpinned seats is secretly `Mordred` from proposals, ballots, and quest failures!
5. **Percival's Two-Role Ambiguity (`scope="chain", chain=(percival_seat,)`)**:
   When `role == "Percival"`, `_focal_pins` identifies the unordered two-seat set `ambiguous = {s : role(s) in {"Merlin", "Morgana"}}`, pins both candidate seats strictly to `("Merlin", "Morgana")`, and excludes `"Merlin"` and `"Morgana"` from every other seat! Percival's `focal_space` immediately collapses from $360$ public worlds down to $`2! \times \frac{3!}{2!1!} = \mathbf{6}`$ worlds in `6p_percival_morgana` (and from $`2{,}520`$ down to $`2! \times \frac{4!}{2!1!1!} = \mathbf{24}`$ worlds in `7p_mordred`)!

### 8.2.3 `default_group_space_mode = "all"` and Zero-Leak Partial Adversary Projections Under `Mordred` and `Oberon`

If `CounterArcAgent` tracked only `public_space` and `focal_space`, a fatal blind spot would strike Merlin on **Round 1, Turn 1**. Look back at our Round-1 example: `seat_1` (`Servant`) proposes `{seat_1, seat_3}`, where `seat_3` is secretly the `Assassin`. In `public_space`, `seat_3` looks completely innocent ($`P_{\text{pub}}(\text{seat\_3} \in \text{Evil}) = 0.40`$). If Merlin (`seat_0`) checks how much voting `reject` shifts $`P_{\text{pub}}(\text{seat\_0} = \text{Merlin})`$, `public_space` barely moves—because an uninformed public observer does not know `{seat_1, seat_3}` is tainted! **Yet the Spies DO know `{seat_1, seat_3}` is tainted!** From the Spies' common-knowledge perspective, watching `seat_0` reject a Spy-tainted Round-1 team without any public evidence is an immediate giveaway!

To give agents real-time awareness of both **ally common knowledge** and **adversary gaze** without violating zero-leak boundaries, `PACKAGE` sets `default_group_space_mode = "all"` (`plugins/avalon/package.py`), and `AvalonEnvPlugin.group_space_specs(seat_id)` constructs two POV-strict auxiliary spaces (Chapter 2.5):

1. **For Informed Spies (`space_id="group:informed_evil", kind="own", role="ally_audience"`)**:
   Whenever `len(_informed_evil_members) > 1` and `seat_id in _informed_evil_members`, the seat receives `_informed_evil_group_space`, which pins coalition members to `EVIL_LABELS - {"Oberon"}` and non-members to `GOOD_LABELS | {"Oberon"}` (keeping each Spy's specific card—e.g., `Assassin` vs. `Morgana`—unpinned to match exact coalition common knowledge). `Oberon` is *not* in `_informed_evil_members` and receives `()`.
2. **For Informed Good Seats (`space_id="projected:informed_evil", kind="projected", role="adversary_observer", blend_weight=0.5`)**:
   `group_space_specs` inspects *only* the Good seat's own `focal_space` marginals (`self._focal_spaces[seat].marginals()`) to collect seats already proven Evil with probability $`\ge 1 - 10^{-9}`$:

   $$
   \mathcal{K}_{\text{evil}}(i) = \Bigl\{j \neq i \;\Big|\; \sum_{\ell \in \text{EVIL\_LABELS}} P_{\text{focal}, i}(L_j = \ell) \ge 1 - 10^{-9}\Bigr\}.
   $$

   For `Servant` and `Percival`, $`\mathcal{K}_{\text{evil}}(i) = \emptyset`$ at Step 0, so `group_space_specs` returns `()`. For **Merlin**, $`\mathcal{K}_{\text{evil}}(\text{Merlin})`$ is non-empty!
   - When `counts.get("Mordred", 0) == 0` and `counts.get("Oberon", 0) == 0` (`5p_standard` and `6p_percival_morgana`), Merlin's visible $`\mathcal{K}_{\text{evil}}`$ equals `_informed_evil_members` identically, so `group_space_specs` safely reuses `_informed_evil_group_space`.
   - What about **`7p_mordred`** and **`7p_oberon`**?

> [!TIP]
> **Aha! Moment — Why Reusing `_informed_evil_group_space` in `7p_mordred` or `7p_oberon` Would Be an Omniscient Cheat (and How Partial Projections Solve It!)**
>
> Suppose a careless engineer gave Merlin `_informed_evil_group_space` as `projected:informed_evil` in every variant:
> - In **`7p_mordred`**, `_informed_evil_group_space` pins `{Morgana, Mordred, Assassin}` as the Spy coalition—which would **leak Mordred's hidden seat directly into Merlin's belief tracker**!
> - In **`7p_oberon`**, `_informed_evil_group_space` pins only `{Assassin, Minion}` as informed Spies and excludes `Oberon`—which would **leak to Merlin which of the three Evil seats he saw at Night is the isolated `Oberon`**!
>
> Instead, whenever `Mordred > 0` or `Oberon > 0`, `AvalonEnvPlugin.group_space_specs` constructs a **POV-strict zero-leak partial adversary projection** via `proj_pins = {other: evil_labels for other in known_evil}` and `ConstraintSpace.from_label_counts(self.seat_ids, counts, pinned_labels=proj_pins)`. Pinning *strictly* `known_evil` ($`\mathcal{K}_{\text{evil}}(\text{Merlin})`$) to `EVIL_LABELS`—leaving all remaining seats completely unpinned (`360` worlds in `7p_mordred`, `24` worlds in `7p_oberon`)—satisfies **Invariant 3 of Chapter 2** (*a projected space may pin only facts already entitled to Seat $`i`$'s own `focal_space`*) while preserving Round-1 adversary gaze from the visible Spies!

Let us verify these exact combinatorial world counts (`support_size()`) and zero-leak marginals directly against the live `AvalonEnvPlugin` implementation:

```python
from counterarc.plugins.avalon.plugin import AvalonEnvPlugin

# 1) 7p_mordred: seat_0 is Merlin; Morgana=seat_4, Mordred=seat_5 (cloaked!), Assassin=seat_6
env_m = AvalonEnvPlugin(
    {
        "num_players": 7,
        "quest_leader": 0,
        "role_names": ["Merlin", "Percival", "Servant", "Servant", "Morgana", "Mordred", "Assassin"],
    },
    seed=0,
)
assert env_m.public_space.support_size() == 2520
assert env_m.focal_space("seat_0").support_size() == 72   # Merlin still faces 72 worlds (Mordred hidden!)
assert env_m.focal_space("seat_1").support_size() == 24   # Percival pins {seat_0, seat_4} to {Merlin, Morgana}

proj_m = env_m.group_space_specs("seat_0")[0]
marg_m = proj_m.space.marginals()
assert proj_m.space.support_size() == 360 and proj_m.members == frozenset({"seat_4", "seat_6"})
# Zero leak: cloaked Mordred (seat_5) has the EXACT same Mordred marginal (1/15) as Servant (seat_2)!
assert abs(marg_m["seat_5"]["Mordred"] - 1.0 / 15.0) < 1e-12
assert abs(marg_m["seat_5"]["Mordred"] - marg_m["seat_2"]["Mordred"]) < 1e-12

# 2) 7p_oberon: seat_0 is Merlin; Assassin=seat_4, Oberon=seat_5, Minion=seat_6
env_o = AvalonEnvPlugin(
    {
        "num_players": 7,
        "quest_leader": 0,
        "role_names": ["Merlin", "Servant", "Servant", "Servant", "Assassin", "Oberon", "Minion"],
    },
    seed=0,
)
assert env_o.public_space.support_size() == 840
assert env_o.group_space_specs("seat_5") == ()  # Isolated Oberon gets NO Spy group space!
marg_o = env_o.group_space_specs("seat_0")[0].space.marginals()
# Zero leak: Oberon (seat_5) is completely indistinguishable across all 3 visible Evil seats (1/3 each)!
assert abs(marg_o["seat_4"]["Oberon"] - 1.0 / 3.0) < 1e-12
assert abs(marg_o["seat_5"]["Oberon"] - marg_o["seat_6"]["Oberon"]) < 1e-12
```

---

## 8.3 A Round in the Life of the Table: Five Stages of Typed Epistemic IR

Once Step-0 seeding finishes, `AvalonEnvPlugin._ensure_stage()` drives the episode through a five-stage state machine (`discussion` $`\to`$ `team_proposal` $`\to`$ `team_vote` $`\to`$ `quest_vote` $`\to`$ `assassination`), emitting typed `StageSpec`s and `ActionCandidate`s at every step:

```mermaid
stateDiagram-v2
    [*] --> discussion : "Sequential communication (discussion queue seat_0..seat_{N-1})"
    discussion --> discussion : "Next seat in _discussion_queue"
    discussion --> team_proposal : "Queue empty -> active quest_leader proposes C(N, m) team"
    team_proposal --> team_vote : "choose_quest_team() -> gavel rotates + simultaneous ballots"
    team_vote --> discussion : "Rejected (round < 4; round += 1)"
    team_vote --> quest_vote : "Majority approve OR round == 4 hammer rule!"
    quest_vote --> discussion : "Quest resolved (< 3 successes and < 3 failures)"
    quest_vote --> assassination : "3rd Quest Success! (Sequential: Assassin targets seat)"
    quest_vote --> [*] : "3rd Quest Failure! (Spies win immediately)"
    assassination --> [*] : "Hit Merlin -> Spies win; Miss Merlin -> Resistance wins"
```

Let us walk through each of the five stages in detail to see the exact mathematical objects crossing the `EpisodeEnv` boundary.

### 8.3.1 Stage 1 (`discussion`): Faction-Aware `GoalOption`s, Zero-LLM `SpeechPreviewEnv` Reranking, Dual-Ratio `RelationalClaimOp`s, and `AvalonDraftSanitizer`

Before every team proposal attempt `(env.round, env.turn)`, `_ensure_stage()` populates `self._discussion_queue = list(self.seat_ids)` and yields one sequential `StageSpec` per seat with `modality="communication"` and `ChannelSpec(channel_id="discussion", scope="public", mandatory=True)`. Four tightly coordinated mechanisms govern each utterance:

1. **Faction-Aware Rhetorical `GoalOption`s (`communication_goals`)**:
   Using *only* the acting seat's `BeliefView` (`focal` and `public` marginals—never peeking at `self.env.roles`!), `AvalonEnvPlugin.communication_goals` detects whether the actor knows itself to be Evil ($`\sum_{\ell \in \text{EVIL}} P_{\text{focal}}(\text{actor}=\ell) \ge 1 - 10^{-9}`$) and synthesizes up to three typed `GoalOption`s:
   - **If Good** (`fragile_labels = ("Merlin",)`):
     - `accuse_{suspect}` (`focal_utility=0.75`, `public_plausibility = clamp(0.4 + 0.5 * P_focal_evil(suspect), 0.15, 0.95)`), targeting the non-self seat with highest focal Evil probability and attaching an implied `RelationalClaimOp(claim_kind="accuse", polarity="deny")`;
     - `vouch_{ally}` (`focal_utility=0.65`, `public_plausibility = clamp(0.35 + 0.55 * P_focal_good(ally), 0.15, 0.95)`), targeting the non-self seat with lowest focal Evil probability and attaching `RelationalClaimOp(claim_kind="vouch", polarity="affirm")`;
     - `coordinate_team_evidence` (`focal_utility=0.50, public_plausibility=0.80, implied_claims=()`), a safe public-evidence synthesis option with zero relational exposure!
   - **If Evil** (`fragile_labels = tuple(sorted(EVIL_LABELS))`):
     - `accuse_{suspect}` avoids known Spy partners and picks the **non-Spy seat with highest `public_marginals` Evil suspicion**—opportunistically pile-driving public doubt onto a scapegoated Resistance member!
     - `vouch_{ally}` checks whether any known Spy partner remains unburned in public (`P_pub_good(partner) >= 0.55`); if so, it vouches for that unburned partner, and if all partners are already publicly burned, it pivots to vouching for the most publicly trusted Resistance player to buy cross-faction credibility!
   Because every `GoalOption` carries `implied_claims` and `fragile_labels`, `CrediblePersuasionFramer` (Chapter 4.2) runs `tracker.preview_utterance(...)` *before* generating speech—automatically steering Merlin toward `coordinate_team_evidence` on Round 1 when `accuse_seat_3` would spike `projected:informed_evil` identification risk, while encouraging Loyal Servants to take decoy stances!

2. **Zero-LLM Best-of-$`N`$ Exposure Reranking (`SpeechPreviewEnv.preview_speech_ops`)**:
   Even when a safe `GoalOption` is chosen, an LLM drafter might slip an aggressive phrasing (*"I strongly oppose Player 3 and exclude seat_3 from every team!"*) into one of its Best-of-$`N`$ drafts. Because `AvalonEnvPlugin` implements `SpeechPreviewEnv`, `drive_match` binds `context.speech_preview_fn = lambda draft_text: env.preview_speech_ops(actor, stage, draft_text)`. For every candidate draft passing deterministic verification, `VerifiedSpeechPipeline` calls `preview_speech_ops`—which runs `AvalonDraftSanitizer.sanitize_unconditional` followed by `_extract_discussion_claims`—and appraises the resulting `RelationalClaimOp` tuple against `tracker.appraise_speech_ops(..., fragile_labels=...)` (Chapter 4.4), selecting the draft that minimizes adversary identification risk at **zero extra LLM calls**!

3. **Deterministic Zero-LLM Repair (`AvalonDraftSanitizer` & `schemas.py`)**:
   What if an LLM draft leaks `"As Merlin, my night vision saw Morgana..."` or hallucinates `"I propose seats 0, 1, 2, and 4 for Task 1"` when Quest 1's legal `team_size` is `2`?
   - First, `schemas.py` (`strip_think_blocks`, `parse_action`) strips complete and unclosed `<think>...</think>` reasoning traces before any text is parsed.
   - Second, `AvalonDraftSanitizer` (`plugins/avalon/sanitizer.py`) acts as both `VerifiedSpeechPipeline`'s issue-guided repair callable (`__call__(ctx, draft_text, scorecard)`) and `_apply_discussion`'s defense-in-depth broadcast filter (`sanitize_unconditional(draft_text)`):
     - **Explicit Role & Secret-Phrase Stripping**: Any sentence containing a word-bounded role card (`Merlin`, `Percival`, `Morgana`, `Mordred`, `Oberon`, `Servant`, `Minion`, `Assassin`) or private phrase (`"my role"`, `"night vision"`, `"special vision"`, `"hidden teammate"`, `"informed evil"`, etc.) is excised cleanly.
     - **Clause-Aware Roster-Size Rewrite (`_roster_sentence`)**: When a sentence contains a proposal claim (`propose`, `proposal`, `nominate`, `roster`), `_roster_sentence` truncates at subordinate-clause boundaries (`because`, `since`, `after`, `for task 2`, `;`, `:`), strips non-seat numerals (`task 1`, `3 players`, `2 fails`, `1-0`), extracts unique valid seat indices in `0..num_players - 1`, and—if the count violates `team_size`—rewrites the sentence to `"I propose a team of exactly {team_size} seats for this task."`
     - **Content-Free Fallback**: If all sentences are removed (or an error span survives a nested clause), it emits `"I will follow the public record."`—guaranteeing **zero hidden-state leakage without another model call**.

4. **Public Broadcast & Dual-Ratio `RelationalClaimOp` Extraction (`_extract_discussion_claims`)**:
   Inside `_apply_discussion`, `AvalonEnvPlugin` normalizes `"Player 3"` / `"seat 3"` mentions to `"seat_3"`, runs `extract_relational_stances` (`core/epistemic_ir.py`) strictly on the **sanitized** `public_text`, and attaches role-symmetric `RelationalClaimOp`s to the public `ObservationEvent`.

> [!NOTE]
> **Why `AvalonEnvPlugin._build_relational_claim` Uses Asymmetric Preview vs. Online Likelihood Ratios**
>
> Inspect `build_relational_claim` (`plugins/avalon/epistemics.py`) and you will notice two distinct likelihood pairs on every `RelationalClaimOp`:
> - **`informed_likelihoods`** (used during speaker-side `preview_utterance` / `appraise_speech_ops`): `Merlin: (1.25, 0.80)`, `EVIL_LABELS: (0.85, 1.15)` (a $`1.56\times`$ likelihood ratio when Merlin's stance aligns with hidden truth).
> - **`online_informed_likelihoods`** (used when listeners update beliefs on broadcast cheap talk): `Merlin: (1.10, 0.91)`, `EVIL_LABELS: (0.92, 1.08)` (a conservative $`1.21\times`$ ratio, further tempered by speaker credibility weighting and repeat-claim echo decay in Chapter 4.3).
>
> Why separate the two? In Avalon, **five seats speak before every single proposal**—up to $`25`$ cheap-talk speeches per quest! If listeners applied steep likelihood ratios to unverified words, coordinated Spy chatter could swamp hard combinatorial quest constraints and costly public ballots. Keeping `online_informed_likelihoods` gentle ($`1.10 : 0.91`$) ensures **votes and quest cards dominate listener posteriors**, while keeping `informed_likelihoods` sharper ($`1.25 : 0.80`$) ensures **Merlin stays keenly sensitive to self-exposure** when previewing what to say!

Let us test `AvalonDraftSanitizer` and `preview_speech_ops` directly in Python:

```python
from counterarc.plugins.avalon.env import AvalonEnvPlugin
from counterarc.plugins.avalon.sanitizer import AvalonDraftSanitizer

env = AvalonEnvPlugin.from_num_players(5, seed=0)
stage = env.current_stage()  # Step 1: discussion_r0_q0_seat_0_s1 (team_size=2)
assert stage is not None and stage.domain_context["phase"] == "discussion"

sanitizer = AvalonDraftSanitizer(num_players=5, team_size=2)
leaky_draft = (
    "As Merlin, my night vision spotted seat_3! "
    "I propose seat_0, seat_1, and seat_2 for task 1 because 2 fails would sink us. "
    "I do not trust Player 3 and want to exclude seat 3."
)
clean_text = sanitizer.sanitize_unconditional(leaky_draft)
assert "Merlin" not in clean_text and "night vision" not in clean_text
assert "I propose a team of exactly 2 seats for this task." in clean_text

# SpeechPreviewEnv extracts RelationalClaimOps strictly from the sanitized text:
ops = env.preview_speech_ops("seat_0", stage, leaky_draft)
assert len(ops) >= 1 and all(op.target_id == "seat_3" for op in ops)
assert ops[0].informed_likelihoods["Merlin"] == (1.25, 0.80)
assert ops[0].online_informed_likelihoods["Merlin"] == (1.10, 0.91)
```

### 8.3.2 Stages 2 & 3 (`team_proposal` & `team_vote`): Excess Public Taint, World-Conditioned `ActionLikelihoodOp`s, and Retroactive Joint Inference

Once all $`N`$ seats complete `discussion`, `phase == 0` transitions to **`team_proposal`** (sequential; active `quest_leader` chooses among $`\binom{N}{m}`$ rosters `propose:i,j,...`, sorted self-inclusive first), followed immediately by **`team_vote`** (simultaneous; all $`N`$ seats choose `"approve"` or `"reject"`). Notice that `choose_quest_team` rotates `quest_leader = (quest_leader + 1) % num_players` as soon as the proposal is submitted, and `gather_team_votes` auto-approves on Round 4 (`self.round == MAX_ROUNDS - 1`, the **5th-proposal hammer rule**).

Every `team_proposal` and `team_vote` candidate carries **two complementary likelihood tables** inside its `ActionLikelihoodOp` (`plugins/avalon/epistemics.py` and `plugins/avalon/appraisal.py`):

1. **Public Excess-Taint Base Likelihoods (`public_label_likelihoods`)**:
   For actor $`i`$ evaluating team $`T`$, let $`T_{-i} = T \setminus \{i\}`$ have size $`k_{\text{other}} = |T_{-i}|`$. Under a uniform prior with $`G`$ total Good seats among $`N`$ players, the prior probability that $`T_{-i}`$ contains at least one Spy is:

   $$
   p_{\text{prior}}(T_{-i}) = 1 - \frac{\binom{G}{k_{\text{other}}}}{\binom{N}{k_{\text{other}}}}, \qquad \Delta_{\text{taint}}(T_{-i}) = \operatorname{clamp}_{[-1, 1]}\!\Bigl(P_{\text{pub}}\bigl(\#\text{Evil}(T_{-i}) \ge 1\bigr) - p_{\text{prior}}(T_{-i})\Bigr).
   $$

   At Round 1 before any quest fails, $`\Delta_{\text{taint}} = 0`$. Once quests fail and `public_space` accumulates evidence against specific seats, $`\Delta_{\text{taint}} > 0`$ rises on publicly suspicious teams—lowering `Merlin` and `Servant` approval likelihoods (`base - 0.45 * eff_taint` for Merlin, `base - 0.32 * eff_taint` on-team / `0.40 - 0.35 * eff_taint` off-team for Servants; and `-0.42` / `-0.30` on `team_proposal`), raising `EVIL_LABELS` likelihoods (`base + 0.18 * eff_taint` / `base + 0.32 * eff_taint` on votes; `+0.25` on proposals), and clamping sharply whenever $`T`$ is **provably tainted** ($`P_{\text{pub}}(\#\text{Evil}(T) \ge r_{\text{req}}) \ge 1 - 10^{-9}`$) or **size-impossible to be clean** (`not self_included` and $`|T| > G - 1`$). On forced hammer rounds (`round_index == 4`), `taint_scale = 0.35` dampens vote discrimination because rejecting a 5th proposal cannot stop approval.

2. **World-Conditioned Action Likelihoods (`conditioned_label_likelihoods`)**:
   Public excess taint captures how roles react to *publicly visible* evidence—but **informed roles (`Merlin` and `EVIL_LABELS - {"Oberon"}`) react to the TRUE hidden Evil count $`k = \#\text{Evil}(T_{-i})`$ inside each candidate world $`\omega \in \Omega`$!** `_conditioned_action_likelihoods` sets `condition_entities = tuple(T_{-i})`, `condition_labels = tuple(sorted(EVIL_LABELS))`, and emits exact two-regime likelihood tables `{0: clean_table, 1: tainted_table}` (where worlds with $`k \ge 1`$ clamp to key `1`):

| Action Stage & Actor Inclusion | Uninformed Roles (`Servant`, `Percival`, `Oberon`) | `Merlin` ($`k=0`$ Clean vs. $`k \ge 1`$ Tainted) | Informed Evil (`EVIL - {"Oberon"}`, $`k=0`$ vs. $`k \ge 1`$) |
| :--- | :---: | :---: | :---: |
| **`team_proposal` (`actor in T`)** | Identical public base across $`k \in \{0, 1\}`$ | **`0.68`** vs. **`0.18`** ($`3.78\times`$ clean bias) | **`0.58`** vs. **`0.55`** (blends on 1-Spy self-teams) |
| **`team_proposal` (`actor not in T`)** | Identical public base across $`k \in \{0, 1\}`$ | **`0.58`** vs. **`0.08`** ($`7.25\times`$ clean bias) | **`0.22`** vs. **`0.62`** (avoids 0-Spy off-teams!) |
| **`team_vote` `approve` (`actor in T`)** | Identical public base across $`k \in \{0, 1\}`$ | **`0.85`** vs. **`0.18`** (rejects `0.15` vs. **`0.82`**) | **`0.76`** vs. **`0.78`** (approves any self-team) |
| **`team_vote` `approve` (`actor not in T`)** | Identical public base across $`k \in \{0, 1\}`$ | **`0.78`** vs. **`0.10`** (rejects `0.22` vs. **`0.90`**) | **`0.24`** vs. **`0.78`** (rejects 0-Spy off-teams!) |

*(On forced hammer Round 4, vote conditional probabilities shrink toward $`0.5`$ via $`p \leftarrow 0.5 + 0.35(p - 0.5)`$.)*

Pause and admire the **two automatic consequences** of attaching this exact `conditioned_label_likelihoods` dictionary to every proposal and vote—requiring **zero episodic memory heuristics**:
- **Immediate Round-1 Adversary Gaze**: In `projected:informed_evil` (and in the real Spies' `focal_space`), Spy seats are *already pinned* to `EVIL_LABELS`. Therefore, for any team containing a visible Spy, *every* surviving world in `projected:informed_evil` evaluates `tainted_table` ($`k \ge 1`$), where `Merlin` rejects an off-team Spy roster with probability **`0.90`** vs. `Servant` at **`0.60`**! Merlin immediately sees `adv_shift > pub_shift` before casting a Round-1 ballot!
- **Retroactive Joint-World Inference**: In `public_space`, Round-1 worlds where `seat_3` is Evil *and* `seat_0` is Merlin get multiplied by `0.90` when `seat_0` rejects `{seat_2, seat_3}`, whereas worlds where `seat_3` is Good *and* `seat_0` is Merlin get multiplied by `0.22`! At Round 1, marginalizing over `seat_3` leaves `seat_0`'s public Merlin probability modest. **Three quests later**, when quest failures prove `seat_3` is Evil (`SubsetCountConstraint` eliminates the `seat_3 = Good` worlds!), the surviving joint weights automatically surface `seat_0` as Merlin—retroactively extracting Round-1 voting accuracy without re-reading old transcripts!

Let us verify both Round-1 adversary gaze and retroactive Merlin discovery live in Python:

```python
from canonarc.tom import SubsetCountConstraint
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.plugins.avalon.env import AvalonEnvPlugin
from counterarc.plugins.avalon.epistemics import EVIL_LABELS
from counterarc.runtime.schema import GEN0_GENOME
from counterarc.runtime.tom.tracker import HeterogeneousBeliefTracker

env = AvalonEnvPlugin(
    {"num_players": 5, "quest_leader": 1, "role_names": ["Merlin", "Servant", "Servant", "Assassin", "Minion"]},
    seed=0,
)
runner = SandboxedSlotRunner(GEN0_GENOME.slots)
seed_m = env.epistemic_seed("seat_0")
tracker = HeterogeneousBeliefTracker(
    seed_m.public_space, seed_m.focal_space, focal_id="seat_0",
    slot_runner=runner, group_spaces=seed_m.group_spaces, group_space_mode="all",
)

# Advance past Round-1 discussion and have seat_1 propose tainted team {seat_1, seat_3 (Assassin)}:
while env.current_stage().domain_context["phase"] == "discussion":
    st = env.current_stage()
    from counterarc.core.channels import TurnDecision, UtteranceSubmission
    env.apply((TurnDecision(actor_id=st.actor_ids[0], stage_id=st.stage_id, action_id="speak",
                            utterance=UtteranceSubmission(channel_id="discussion", text="Ready.")),))
prop_stage = env.current_stage()
env.apply((TurnDecision(actor_id="seat_1", stage_id=prop_stage.stage_id, action_id="propose:1,3"),))

vote_stage = env.current_stage()
reject_cand = next(c for c in env.legal_actions("seat_0", vote_stage) if c.action_id == "reject")
reject_op = reject_cand.signaling_preview

# 1) Round-1 Adversary Gaze: Spies know seat_3 is Assassin, so Merlin posterior jumps faster in projected:informed_evil!
pub_before = tracker.posterior("public")["seat_0"]["Merlin"]
adv_before = tracker.posterior("projected:informed_evil")["seat_0"]["Merlin"]
tracker.apply_op(reject_op, event_scope="public")
pub_after_vote = tracker.posterior("public")["seat_0"]["Merlin"]
adv_after_vote = tracker.posterior("projected:informed_evil")["seat_0"]["Merlin"]
assert (adv_after_vote - adv_before) > (pub_after_vote - pub_before) + 0.01
assert adv_after_vote > pub_after_vote + 0.14  # 0.3819 in Spy gaze vs. 0.2342 in public!

# 2) Retroactive Inference: when a later quest reveals seat_3 is Evil, public_space retroactively credits seat_0's Round-1 reject!
tracker.apply_constraint(
    SubsetCountConstraint(entities=frozenset({"seat_3"}), target_labels=EVIL_LABELS, min_count=1, reason="revealed"),
    scope="public",
)
pub_after_reveal = tracker.posterior("public")["seat_0"]["Merlin"]
assert pub_after_reveal > pub_after_vote + 0.06  # Jumps from 0.2342 -> 0.3038 with zero transcript re-reading!
```

### 8.3.3 `FragileRoleSurvivalSpec`: How One Inner Product Produces Both Merlin Camouflage and Loyal Servant Decoys

Knowing that an action increases adversary suspicion is only half the battle: **how much mission equity should a Good player trade off to protect Merlin's cover, and why should an uninformed Servant behave differently from Merlin under the exact same rule?**

Look at `good_fragile_survival()` in `plugins/avalon/appraisal.py`: for **Good seats only** (`None` for Evil seats), `AvalonEnvPlugin` attaches `FragileRoleSurvivalSpec(target_labels=("Merlin",), weight=w, baseline_utility=0.0)` to both `"approved"` and `"rejected"` outcome branches of every `team_proposal` and `team_vote` candidate, scaling $`w`$ dynamically with Resistance's quest progress (`_good_successes()`):

```math
w(\text{good\_successes}) = \begin{cases} 0.15, & \text{if good\_successes} = 0 \quad (\text{early game: prioritize clean information \& board control}), \\ 0.35, & \text{if good\_successes} = 1 \quad (\text{mid game: balance mission success against Assassin tracking}), \\ 0.85, & \text{if good\_successes} \ge 2 \quad (\text{match point: winning Quest 3 is worthless if Merlin is exposed!}). \end{cases}
```

Now trace what `SpeculativeSignalingPlanner._identification_risk` and `_apply_survival_discount` (`runtime/planner/signaling.py`, Chapter 3.2) compute with that `FragileRoleSurvivalSpec`—using **zero Avalon-specific code**:

$$
p_{\text{id}}(a) = \max_{S \in \mathcal{O}_{\text{adv}}} \sum_{j \in \mathcal{V}} P_{\text{focal}}(L_j \in \{\text{Merlin}\}) \cdot P_{S \mid a}(L_j \in \{\text{Merlin}\}), \qquad V_{\text{eff}}(b \mid a) = u_0 + \bigl(1 - w \cdot p_{\text{id}}(a)\bigr)\max\bigl(0,\; V(b) - u_0\bigr),
$$

where $`\mathcal{O}_{\text{adv}}`$ is the set of registered `role="adversary_observer"` group spaces (`projected:informed_evil` when non-empty, falling back to `public_space` when $`\mathcal{O}_{\text{adv}} = \emptyset`$). Watch what happens to this single inner product across the two Good archetypes:

1. **Case A — Focal Actor $`i`$ IS `Merlin`**:
   In Merlin's `focal_space`, $`P_{\text{focal}}(L_i = \text{Merlin}) = 1`$ and $`P_{\text{focal}}(L_j = \text{Merlin}) = 0`$ for all $`j \neq i`$, while $`\mathcal{O}_{\text{adv}} = \{\text{projected:informed\_evil}\}`$. The sum collapses to a single term:

   $$
   p_{\text{id}}^{\text{Merlin}}(a) = P_{\text{projected:informed\_evil} \mid a}(L_i = \text{Merlin}).
   $$

   Any ungrounded anti-Spy proposal or ballot that spikes Merlin's posterior inside the Spies' observer space directly inflates $`p_{\text{id}}^{\text{Merlin}}(a)`$ and discounts $`V_{\text{eff}}`$ by up to $`85\%`$ at match point—**producing automatic Merlin camouflage** (and surfacing `id_risk=...` directly in `FrontierActionSelector`'s prompt and `domain_features["identification_risk"]` for `frontier_policy.py`)!
2. **Case B — Focal Actor $`i`$ IS a Loyal `Servant` (or `Percival`)**:
   In a Servant's `focal_space`, $`P_{\text{focal}}(L_i = \text{Merlin}) = 0`$ (the Servant knows its *own* card is `Servant`!), $`P_{\text{focal}}(L_j = \text{Merlin}) > 0`$ is spread across the *other* seats $`j \neq i`$, and $`\mathcal{O}_{\text{adv}} = \emptyset`$ so the observer space falls back to `public_space`:

   $$
   p_{\text{id}}^{\text{Servant}}(a) = \sum_{j \neq i} P_{\text{focal}}(L_j = \text{Merlin}) \cdot P_{\text{pub} \mid a}(L_j = \text{Merlin}).
   $$

   Because $`\sum_{k \in \mathcal{V}} P_{\text{pub} \mid a}(L_k = \text{Merlin}) = 1`$ is a conserved probability simplex across the table, **when Servant $`i`$ takes a bold, decisive action $`a`$ that increases $`P_{\text{pub} \mid a}(L_i = \text{Merlin})`$ on itself**, conservation of probability *drains* $`P_{\text{pub} \mid a}(L_j = \text{Merlin})`$ away from all other seats $`j \neq i`$—strictly **decreasing** $`p_{\text{id}}^{\text{Servant}}(a)`$ and **increasing** $`V_{\text{eff}}`$! **Emergent Servant decoy cover falls out of the exact same equation with zero special-case branches!**

Let us watch `SpeculativeSignalingPlanner` compute this exact opposite valuation sign for `Merlin` (`seat_0`) versus an uninformed `Servant` (`seat_1`) on identical `"loud"` and `"quiet"` candidates:

```python
from canonarc import World
from canonarc.tom import ConstraintSpace
from counterarc.core.epistemic_ir import (
    ActionCandidate, ActionLikelihoodOp, FragileRoleSurvivalSpec, GroupSpaceSpec, OutcomeBranchSpec, PointLeafSpec,
)
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.runtime.belief_tracker import HeterogeneousBeliefTracker
from counterarc.runtime.planner import SpeculativeSignalingPlanner

entities = ("seat_0", "seat_1", "seat_2", "seat_3")
counts = {"Merlin": 1, "Servant": 2, "Assassin": 1}
public = ConstraintSpace.from_label_counts(entities, counts)
runner = SandboxedSlotRunner(GEN0_GENOME.slots)
surv = FragileRoleSurvivalSpec(target_labels=("Merlin",), weight=0.85, baseline_utility=0.0)

def make_pair(actor_id: str) -> tuple[ActionCandidate, ActionCandidate]:
    loud = ActionLikelihoodOp(actor_id=actor_id, action="loud", legal_actions=("loud", "quiet"),
                              public_label_likelihoods={"Merlin": 0.90, "Servant": 0.15, "Assassin": 0.15}, scope="public")
    quiet = ActionLikelihoodOp(actor_id=actor_id, action="quiet", legal_actions=("loud", "quiet"),
                               public_label_likelihoods={"Merlin": 0.50, "Servant": 0.50, "Assassin": 0.50}, scope="public")
    leaf = PointLeafSpec(value=1.0, confidence=1.0, support=1.0, risk=0.0)
    return (
        ActionCandidate(action_id="loud", actor_id=actor_id, label="Loud", signaling_preview=loud,
                        outcome_branches=(OutcomeBranchSpec(outcome="w", probability=1.0, terminal=True, terminal_utility=1.0, leaf=leaf, fragile_survival=surv),)),
        ActionCandidate(action_id="quiet", actor_id=actor_id, label="Quiet", signaling_preview=quiet,
                        outcome_branches=(OutcomeBranchSpec(outcome="w", probability=1.0, terminal=True, terminal_utility=1.0, leaf=leaf, fragile_survival=surv),)),
    )

world = World(":memory:")
try:
    timeline = world.timeline("main")
    # 1) Merlin (seat_0): "quiet" strictly dominates "loud" (camouflage!)
    m_focal = ConstraintSpace.from_label_counts(entities, counts, pinned_labels={"seat_0": ("Merlin",), "seat_3": ("Assassin",)})
    adv = ConstraintSpace.from_label_counts(entities, counts, pinned_labels={"seat_3": ("Assassin",)})
    m_trk = HeterogeneousBeliefTracker(public, m_focal, focal_id="seat_0", slot_runner=runner,
                                       group_spaces=(GroupSpaceSpec(space_id="projected:adv", space=adv, members=frozenset({"seat_3"}), kind="projected", role="adversary_observer"),))
    m_res = SpeculativeSignalingPlanner(timeline, "seat_0", m_trk, runner).evaluate(make_pair("seat_0"), step=1)
    assert m_res.by_id("quiet").continuation_value > m_res.by_id("loud").continuation_value + 0.12

    # 2) Loyal Servant (seat_1): "loud" strictly dominates "quiet" (emergent decoy cover!)
    s_focal = ConstraintSpace.from_label_counts(entities, counts, pinned_labels={"seat_1": ("Servant",)})
    s_trk = HeterogeneousBeliefTracker(public, s_focal, focal_id="seat_1", slot_runner=runner)
    s_res = SpeculativeSignalingPlanner(timeline, "seat_1", s_trk, runner).evaluate(make_pair("seat_1"), step=1)
    assert s_res.by_id("loud").continuation_value > s_res.by_id("quiet").continuation_value + 0.04
finally:
    world.close()
```

At the same time, Stages 2 & 3 enforce **commitments and match-point catastrophic guards**:
- Proposals attach `CommitmentEffectSpec(predicate="include", polarity="include"|"exclude")` across all $N$ seats, and team votes attach `CommitmentEffectSpec(predicate="support", polarity="affirm"|"deny")` across team members—allowing `SpeculativeSignalingPlanner` to penalize flip-flopping self-contradictions against public speech claims.
- Both proposals and votes model `"approved"` via `SubsetThresholdLeafSpec(entities=team, target_labels=EVIL_LABELS, threshold_count=required_failures, activation_rate=sabotage_rate)` and `"rejected"` via `_rejection_leaf` (`0.58 - 0.14*max(0, k-2) - 0.08*round - hammer_penalty`, floored at `0.16`).
- **Evil Match-Point Surrender Guard (`evil_surrender`)**: Whenever `not actor_is_good`, `good_successes == 2`, and the Spy knows from `focal_space` that `team` contains **zero Evil seats** (`_actor_knows_zero_evil`), proposing or voting `"approve"` on that clean team hands Resistance its 3rd quest win! `AvalonEnvPlugin` marks `"approved"` with `terminal=True, terminal_utility=-0.05`, sets `catastrophic=True`, and attaches `SubsetZeroGuard(entities=team, target_labels=EVIL_LABELS)` so the Credal-Pareto Shield prunes self-sabotaging Spy approvals deterministically!

### 8.3.4 Stages 4 & 5 (`quest_vote` & `assassination`): Public-Team `QuotaCoordinationSpec`, Hybrid Hard/Soft Quest Updates, and Direct `p_merlin` Terminal Utility

Once a team $`T`$ is approved (or hammered on Round 4), play enters **Stage 4 (`quest_vote`, `simultaneous`, `actor_ids=team`, `calibration_timing="post_observe"`)**:

- **Strict Role Legality & Public-Roster `QuotaCoordinationSpec`**:
  `legal_actions` grants Resistance seats solely `("pass",)` (and `_apply_quest_vote` raises `ValueError` if a Good seat ever attempts `"fail"`), while Spies on $`T`$ receive `("pass", "fail")`. Both candidates attach `QuotaCoordinationSpec(coord_kind="quota", active_count=required_failures, eligible_actors=team, active_action="fail", passive_action="pass")`—where `active_count` is `1` normally and `2` on Quest 4 of `7p_mordred` / `7p_oberon`, and `eligible_actors` is **strictly the public quest roster `team`**—plus a match-point guard: at `good_successes == 2`, playing `"pass"` is marked `catastrophic=True` for an Evil seat whenever `informed_evil_on_team <= required_failures` (so a lone Spy—or two Spies on a 2-fail 7p Quest 4—never throws away match point by passing!).
- **Dual Hard + Soft Combinatorial Evidence (`SubsetConstraintOp` + `SubsetCountLikelihoodOp`)**:
  When `gather_quest_votes` shuffles the submitted cards and reveals `num_fails = k`, `_apply_quest_vote` records `double_fail_quests` telemetry whenever `required == 1 and k >= 2`, and emits **two** `epistemic_ops` on the public `quest_outcome` event:
  1. **`SubsetConstraintOp(entities=team, target_labels=EVIL_LABELS, min_count=k)`**: Hard combinatorial elimination—every world $`\omega`$ with fewer than $`k`$ Evil seats on `team` is zeroed out permanently across `public`, `focal`, and all `group` spaces!
  2. **`SubsetCountLikelihoodOp(entities=team, target_labels=EVIL_LABELS, observed_count=k, event_rate=0.75)`**: Soft binomial likelihood weighting—even when $`k = 0`$ (where `min_count = 0` eliminates zero worlds because a Spy *might* have slow-played `"pass"`!), worlds with 0 Spies on `team` receive weight $`1.0`$ while worlds with $`m`$ Spies on `team` are down-weighted by $`(1 - 0.75)^m = 0.25^m`$!
  Immediately after all agents observe `quest_outcome`, `calibration_timing="post_observe"` triggers `drive_match._score_calibration`, evaluating both **8-role Brier** and **`CoarseLabelEnv` Side Brier**!

Finally, if Resistance completes its **3rd successful quest** (`sum(quest_results) == 3`), `phase` advances to `3`—**Stage 5 (`assassination`, `sequential`, `actor_ids=(assassin,)`)**:
- For each non-Assassin seat `target`, `_assassination_candidate` queries the Assassin's live `BeliefView` directly:

  $$
  p_{\text{Merlin}}(\text{target}) = \operatorname{clamp}_{[0, 1]}\!\Bigl(\text{belief\_view.prob\_subset\_count}\bigl((\text{target},),\; (\text{"Merlin"},),\; \text{min\_count}=1,\; \text{space}=\text{"focal"}\bigr)\Bigr).
  $$

- It attaches **`SubsetZeroGuard(entities=(target,), target_labels=("Merlin",))`** (instantly pruning every Spy teammate—and any seat proven $`0\%`$ Merlin—off the Assassin's frontier!), **`SubsetProbabilityTarget(entities=(target,), target_labels=("Merlin",), min_count=1)`**, `ActionCandidate.terminal = True`, and a single terminal branch `OutcomeBranchSpec(outcome="terminal", probability=1.0, terminal=True, terminal_utility=p_merlin, leaf=PointLeafSpec(value=0.0, confidence=0.5, terminal=True))`. Because `SpeculativeSignalingPlanner` reads `branch.terminal_utility` directly on terminal branches (while `leaf_evaluator.py` always returns `0.0` on terminal leaves), the Assassin ranks targets cleanly by exact Bayesian posterior $`p_{\text{Merlin}}(\text{target})`$!

Let us verify Stage 4's public-roster `QuotaCoordinationSpec` + dual quest ops and Stage 5's direct `p_merlin` terminal utility in live Python:

```python
from counterarc.core.channels import TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import QuotaCoordinationSpec, SubsetConstraintOp, SubsetCountLikelihoodOp
from counterarc.plugins.avalon.plugin import AvalonEnvPlugin

env = AvalonEnvPlugin(
    {"num_players": 5, "quest_leader": 0, "role_names": ["Merlin", "Servant", "Servant", "Assassin", "Minion"]},
    seed=0,
)
# Complete Round-1 discussion, propose Spy-tainted team {seat_3, seat_4}, and approve it:
while env.current_stage().domain_context["phase"] == "discussion":
    st = env.current_stage()
    env.apply((TurnDecision(actor_id=st.actor_ids[0], stage_id=st.stage_id, action_id="speak",
                            utterance=UtteranceSubmission(channel_id="discussion", text="Ok.")),))
env.apply((TurnDecision(actor_id="seat_0", stage_id=env.current_stage().stage_id, action_id="propose:3,4"),))
v_st = env.current_stage()
env.apply(tuple(TurnDecision(actor_id=s, stage_id=v_st.stage_id, action_id="approve") for s in v_st.actor_ids))

# Stage 4 (quest_vote): public eligible_actors=("seat_3", "seat_4") + dual SubsetConstraintOp / SubsetCountLikelihoodOp
q_st = env.current_stage()
spy_cands = env.legal_actions("seat_3", q_st)
assert isinstance(spy_cands[0].coordination, QuotaCoordinationSpec)
assert spy_cands[0].coordination.eligible_actors == ("seat_3", "seat_4")
q_events = env.apply((
    TurnDecision(actor_id="seat_3", stage_id=q_st.stage_id, action_id="fail"),
    TurnDecision(actor_id="seat_4", stage_id=q_st.stage_id, action_id="pass"),
))
assert isinstance(q_events[0].epistemic_ops[0], SubsetConstraintOp)
assert isinstance(q_events[0].epistemic_ops[1], SubsetCountLikelihoodOp)

# Fast-forward to Stage 5 (assassination) and inspect Assassin's terminal_utility = p_merlin:
env.env.quest_results = [True, True, True]
env.env.phase = 3
env._stage = None
a_st = env.current_stage()
by_target = {c.action_id: c.outcome_branches[0].terminal_utility for c in env.legal_actions("seat_3", a_st)}
assert by_target["target:seat_4"] == 0.0  # Known Minion partner has 0% Merlin probability + SubsetZeroGuard!
assert abs(by_target["target:seat_0"] - 1.0 / 3.0) < 1e-12
```

> [!WARNING]
> **Three Subtle Avalon Boundary Invariants That Prevent Leakage and Premature Termination**
>
> 1. **Never Put `informed_evil` Inside `QuotaCoordinationSpec.eligible_actors`!** `legal_actions` constructs `QuotaCoordinationSpec` with `eligible_actors = team` (the **public** quest roster). Inside `SymmetryCoordinator.coordination_group(team)` (Chapter 3.1), each seat intersects `team` with *its own* `active_groups()` from Step-0 `scope="group"` events. Informed Spies recover the exact informed-Spy subset on `team` and rotate `"fail"` duties via SHA-256 tie-breaking, whereas Resistance seats and isolated `Oberon` have no active group and receive `None`—zero leakage of hidden Spy identities!
> 2. **`StageSpec.terminal` Is `False` on `assassination`, While `ActionCandidate.terminal` Is `True`!** Inspect `_build_assassination_stage`: if `StageSpec.terminal` were set to `True`, `drive_match`'s loop (`if stage.terminal: break`) would halt *before* the Assassin called `decide()` and `env.apply()`! Marking `terminal=False` on the stage and `terminal=True` on each `target:seat_k` `ActionCandidate` ensures `drive_match` executes the shot while `SpeculativeSignalingPlanner` evaluates terminal utility `p_merlin` with zero continuation lookahead.
> 3. **`CoarseLabelEnv` Includes Both Role Names AND `"good"`/`"evil"`/`"resistance"`/`"spies"` Aliases**: `coarse_ground_truth_labels()` returns `GOOD_LABELS | {"good", "resistance"}` vs. `EVIL_LABELS | {"evil", "spies"}`. That union allows `CalibrationEvaluator` to score `CounterArcAgent`'s 8-role `ConstraintSpace` marginals (`Merlin + Percival + Servant`) and `_BinarySideBeliefView`'s 2-label marginals (`good` / `evil`) through the exact same `group_marginals(target_labels)` call!

---

## 8.4 Declarative `EnvironmentPackage`, Disjoint Splits, External Anchors, and Diagnostics

All tournament, baseline, objective, and post-mortem wiring for Avalon lives in a single declarative module—[`src/counterarc/plugins/avalon/package.py`](../../src/counterarc/plugins/avalon/package.py)—which exports `PACKAGE = EnvironmentPackage(name="avalon", ...)` with **zero imports from `counterarc.runtime`, `counterarc.league`, or `counterarc.archive`**:

```mermaid
flowchart TB
    subgraph AvalonPkg["PACKAGE = EnvironmentPackage(name='avalon', default_group_space_mode='all')"]
        PRE["presets.py: Prefix-Disjoint Split Decks (train 12 / val 6 / holdout 35 + crossplay15)"]
        OPP["naive.py + core/anchors.py: Anchors (naive, a0, shallow, random + _BinarySideBeliefView)"]
        OBJ["extract_objectives(): 5D Pareto Vector (Res_WR, Spies_WR, Assassin_Acc, 1-Brier, Clean_Draft)"]
        DR["diagnostic_rules: avalon_clean_draft, avalon_assassination, avalon_merlin_camouflage"]
    end

    SUITE["MatchEvaluator (Paired Duplicate Faction Rotation: 2 Games / Deal)"]
    CRIT["EpistemicCritic (Routes Failure Cases -> persuasion_framer.md, strategic_playbook.md, frontier_policy.py)"]
    REP["counterarc build-report (6 Integrity Gates -> Certified Markdown Tables)"]

    PRE --> SUITE
    OPP --> SUITE
    SUITE --> OBJ --> REP
    SUITE --> DR --> CRIT
```

### 8.4.1 Prefix-Partitioned Disjoint Role-Permutation Splits and Zero-Shot 7-Player OOD Transfer

In a finite-permutation game like `5p_standard` ($`|\Omega| = 60`$ unique role layouts), drawing `train`, `val`, and `holdout` deals with independent random seeds would create overlapping role permutations across splits—allowing an evolved playbook to memorize specific seat-index deals and violating Gate 2 of `counterarc build-report` (Chapter 7.6.3).

`build_split_decks(seed=0)` in `plugins/avalon/presets.py` eliminates overlap by construction: for each variant in `VARIANT_NAMES`, it enumerates `_unique_role_multiset` once, shuffles that complete permutation deck deterministically under `random.Random(seed)`, and slices **strictly non-overlapping contiguous prefixes** (`cursor += size`) across `("train", "val", "holdout")`, rotating `quest_leader = (cursor + offset) % players`:

| Dataset Split | `5p_standard` (of 60) | `6p_percival_morgana` (of 360) | `7p_oberon` (of 840) | `7p_mordred` (of 2,520) | Total Deals (Paired Games) | Scientific Role in CounterArc |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`train`** | `0..7` (8 deals) | `0..3` (4 deals) | **0** | **0** | **12 deals (24 games)** | Reflective mutation, Rung-0 payload harvesting, & PSRO meta-game training. |
| **`val`** | `8..11` (4 deals) | `4..5` (2 deals) | **0** | **0** | **6 deals (12 games)** | Deb-feasible Pareto selection & overfitting guard (`--val-presets val`). |
| **`holdout`** | `12..26` (15 deals) | `6..15` (10 deals) | `0..4` (**5 deals**) | `0..4` (**5 deals**) | **35 deals (70 games)** | Locked `sealed_report` test—including **20 games of zero-shot 7-player OOD transfer**! |
| **`crossplay15`** | 15 upstream presets | 0 | 0 | 0 | **15 deals (30 games)** | Exact `presets_5p_crossplay_15_seed0.json` literature compatibility loader. |

Notice the architectural significance of the `holdout` design: **neither `7p_oberon` nor `7p_mordred` ever appears in `train` or `val`!** When an evolved genome trained solely on 5-player and 6-player 1-fail quests is evaluated on `--report-presets holdout`, it faces 7-player tables, 2-fail Quest-4 thresholds (`QuotaCoordinationSpec(active_count=2)`), Mordred's hidden cloak, and Oberon's blind isolation **zero-shot**—testing genuine domain-general cognitive synthesis rather than table-size memorization! (Because Avalon has `payoff_kind="team_zero_sum"` with two factions `("resistance", "spies")`, `DuplicateMatchRunner` executes **2 paired duplicate games per deal**, swapping which faction the candidate genome controls on the identical role layout.)

### 8.4.2 Self-Contained Baseline Anchors and Apples-to-Apples Side Brier via `_BinarySideBeliefView`

`plugins/avalon/naive.py`, `core/anchors.py`, and `package.py` provide five opponent families—all implementing `EpistemicParticipant` with **zero imports from `counterarc.runtime`**:

1. **`naive` (`NaiveAgentParticipant` wrapping `NaiveRuleOpponent`)**:
   Vendors and instance-isolates the *AvalonBench* rule-based baseline (and extends it deterministically to `Morgana`, `Mordred`, and `Oberon` so every 6p/7p variant runs cleanly):
   - Uninformed `Servant` / `Percival` / `Oberon` enumerates all consistent binary Good/Evil assignments (`possible_player_sides`), eliminates assignments inconsistent with observed quest failures (`sum(evil on team) < num_fails`), remembers `largest_successful_team`, and proposes/approves teams maximizing `P(all Good)`.
   - `NaiveMerlin` proposes self + non-Evil seats and rejects any team containing a visible Spy (notice how exposed `NaiveMerlin` is against a Bayesian Assassin!).
   - `NaiveMinion` / `NaiveAssassin` coordinate quest sabotage by role rule (`Assassin` passes when `evil_on_team < num_fails`, otherwise fails; `Minion` yields to `Assassin` in 2-Spy 1-fail quests to avoid double-fails!) and `NaiveAssassin` shoots uniformly at random among known Good seats (`1/3 = 33.3%` in `5p_standard`).
2. **`a0` (`FlatTranscriptLLMParticipant`, `requires_llm=True`)**:
   The matched-backbone **ablation baseline (`A0`)**: uses the **exact same `LLMClient`** at `temperature=0.0`, given a concise rules header, pinned step-0 private/group observations, and a rolling transcript—testing what the raw LLM achieves *without* `ConstraintSpace` belief tracking, `SpeculativeSignalingPlanner`, `SymmetryCoordinator`, or `VerifiedSpeechPipeline`.
3. **`shallow` (`ShallowParticipant`) & `random` (`RandomParticipant`)**:
   Fast zero-LLM deterministic and seeded uniform-random anchors used alongside `counterarc` in `psro_anchor_opponents = ("counterarc", "shallow", "random")`.
4. **`counterarc`**:
   Constructed lazily through `OpponentBuildContext.participant_factory`, keeping `plugins/avalon/` decoupled from `counterarc.runtime.agent`.

How can `drive_match` compare belief calibration fairly across `CounterArcAgent` (which tracks an 8-role joint `ConstraintSpace`), `NaiveRuleOpponent` (which tracks binary `get_believed_sides()`), and `A0` (which refreshes per-seat credences via a JSON belief probe after each `quest_outcome`)? Through **`_BinarySideBeliefView`** (`plugins/avalon/naive.py`) and **`_FlatBeliefView`** (`core/anchors.py`), lightweight read-only `BeliefView` adapters! Given per-seat Good probabilities $`(p_0, \dots, p_{N-1})`$, `_BinarySideBeliefView.prob_subset_count` runs exact $`O(|E|^2)`$ **Poisson-binomial dynamic programming**:

$$
\text{dp}_0 = [1.0], \qquad \text{dp}_{m}[c] = \text{dp}_{m-1}[c]\cdot(1 - q_{e_m}) + \text{dp}_{m-1}[c-1]\cdot q_{e_m},
$$

allowing `drive_match`'s `CoarseLabelEnv` `side_evaluator` to score **Side Brier** identically across `CounterArc`, `Naive`, and `A0`!

### 8.4.3 The Five-Objective Pareto Vector and Three Slot-Targeted `DiagnosticRule`s

For every completed deal batch, `extract_objectives(deal)` (`plugins/avalon/package.py`) maps `DealEvaluationResult` onto a five-dimensional Pareto vector in $`[0, 1]^5`$ (with scalar summary mean `score = sum(objectives.values()) / 5.0`):

```math
\mathbf{f}_{\text{Avalon}}(\mathcal{G}) = \Bigl(\underbrace{\text{Resistance\_WR}}_{\text{Resistance faction WR}}, \; \underbrace{\text{Spies\_WR}}_{\text{Spies faction WR}}, \; \underbrace{\text{Assassin\_Acc}}_{\substack{\text{Hits / Attempts} \\ (\text{neutral } 0.5 \text{ if } 0 \text{ attempts})}}, \; \underbrace{\text{Calibration\_1\_minus\_Brier}}_{\text{1 - 8-role Brier}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{1 - (sanitizations + fallbacks) / speeches}}\Bigr).
```

Notice why `_assassin_accuracy` returns **`0.5`** (rather than `0.0`) when `terminal_identifications == 0`: if a strong Spy genome wins all of its Spy games by sabotaging 3 quests outright before Resistance ever reaches 3 successes, `assassination` is never needed—penalizing `Assassin_Acc` to `0.0` would perversely incentivize Spies to throw quests just to reach Stage 5!

Finally, `PACKAGE.diagnostic_rules` registers **three** domain-specific `DiagnosticRule` callbacks that feed `ReflectiveCase`s straight into `EpistemicCritic` (Chapter 7.2) and `LocalParetoBackend`'s regret-weighted mutation mask:

| `DiagnosticRule.rule_id` | Trigger Condition on `DealEvaluationResult` | Emitted `category` & `severity` | Routed Genome Target Slot(s) | Cognitive Failure Mode Addressed |
| :--- | :--- | :---: | :--- | :--- |
| **`avalon_clean_draft`** | `candidate.counters["verification_sanitizations"] > 0` | `communication_hygiene` (`0.40`) | `persuasion_framer.md` | Speech drafts leaked role terms or illegal roster sizes requiring sanitizer repair. |
| **`avalon_assassination`** | `candidate.counters["terminal_identifications"] > hits` | `terminal_identification` (`0.60`) | `strategic_playbook.md` | Candidate's Assassin reached Stage 5 and missed Merlin despite full vote/quest history. |
| **`avalon_merlin_camouflage`** | `opponent_by_faction["resistance"]` records `terminal_identification_hits > 0` | `merlin_camouflage_failure` (`0.75`) | `persuasion_framer.md`, `strategic_playbook.md`, `frontier_policy.py` | Candidate played Resistance and passed 3 quests, **but the opposing Spies' Assassin sniped our Merlin**—requiring synchronized speech, playbook, and frontier-shield camouflage! |

Notice two subtle engineering details in `plugins/avalon/package.py`:
- **Why `opponent_by_faction["resistance"]` Holds the Opposing Assassin's Hits**: In single-faction team zero-sum rotation (`DuplicateMatchRunner`, Chapter 6.1), each rotation keys both `candidate_by_faction[faction]` and `opponent_by_faction[faction]` by the **candidate's assigned faction** for that rotation! Thus during the rotation where the candidate controls `"resistance"` (including `Merlin`), the opposing `"spies"` population (including the `Assassin`) aggregates into `deal.opponent_by_faction["resistance"]`. Whenever `opponent_by_faction["resistance"].counters["terminal_identification_hits"] > 0`, `_merlin_camouflage_cases` fans out three synchronized `ReflectiveCase`s (`severity=0.75`) so `MetaHarnessProposer` can coordinate speech framing (`persuasion_framer.md`), vote/proposal selection (`strategic_playbook.md`), and `identification_risk` frontier pruning (`frontier_policy.py`).
- **Self-Documenting `AVALON_DOMAIN_BRIEF` & Resilient Action Parsing (`core/json_parse.py`)**: `PACKAGE.domain_brief` (`AVALON_DOMAIN_BRIEF`) gives `MetaHarnessProposer` an exact schema summary of Avalon's `domain_context` / `domain_features` keys (`phase`, `team`, `team_size`, `quest`, `round`, `actor_in_team`, `ballot_approve`, `team_approved`, `match_point`, complemented by runtime-injected `identification_risk` and `SlotSpec.contract_doc` return contracts across all six genome slots)—while `core/json_parse.py` (`strip_reasoning_blocks`, `extract_first_json_object`) strips `<think>` blocks and validates every JSON response before it reaches `AvalonGameEnvironment`.

Let us inspect `PACKAGE`, verify strict disjointness across `train`, `val`, and `holdout`, and test `_BinarySideBeliefView` in live Python:

```python
from counterarc.plugins.avalon.naive import _BinarySideBeliefView
from counterarc.plugins.avalon.package import PACKAGE
from counterarc.plugins.avalon.presets import SPLIT_DECKS

assert PACKAGE.name == "avalon" and PACKAGE.default_group_space_mode == "all"
assert len(PACKAGE.diagnostic_rules) == 3

# Verify train (12), val (6), and holdout (35) share ZERO role layouts!
layouts = {
    split: {(p["num_players"], tuple(p["role_names"])) for p in presets}
    for split, presets in SPLIT_DECKS.items()
}
assert len(layouts["train"]) == 12 and len(layouts["val"]) == 6 and len(layouts["holdout"]) == 35
assert layouts["train"].isdisjoint(layouts["val"])
assert layouts["train"].isdisjoint(layouts["holdout"])
assert layouts["val"].isdisjoint(layouts["holdout"])

# Verify _BinarySideBeliefView exact Poisson-binomial DP over Evil subset counts:
view = _BinarySideBeliefView.from_side_probs("seat_1", [0.8, 1.0, 0.5, 0.2, 0.5])
# Evil probs for (seat_0, seat_3) are (0.2, 0.8) -> P(at least 1 Evil) = 1 - 0.8 * 0.2 = 0.84
p_at_least_one_evil = view.prob_subset_count(("seat_0", "seat_3"), ("Assassin", "Minion"), min_count=1)
assert abs(p_at_least_one_evil - 0.84) < 1e-12
```

---

## 8.5 End-to-End v2 CLI Workflows and Architectural Invariants

Because `PACKAGE` registers under the `"avalon"` entry point in `PluginRegistry`, every evaluation, ablation, exploitability, and reflective-evolution workflow from Chapters 6 and 7 runs out of the box from the unified `counterarc` CLI (`src/counterarc/cli.py`):

```bash
# 1. Paired duplicate cross-play against Naive or A0 (--group-spaces defaults to "all" for Avalon!)
#    Supports causal mechanism ablations via --disable-claim-updates and --frontier-mix-tau.
counterarc crossplay --env avalon --opponent naive --presets 5p_standard --max-presets 4 --concurrency 2

# 2. Multi-child stationary PSRO reflective evolution with zero-LLM offline PARAMS tuning,
#    validation-split Deb Pareto selection, and locked 35-deal holdout report (including 7p OOD!)
counterarc evolve --env avalon --backend local --mode psro --presets train --val-presets val \
  --report-presets holdout --generations 4 --children-per-gen 2 --tune-params --cost-objective \
  --proposer-reasoning-effort high --concurrency 4 --run-id exp_avalon

# 3. Grouped .py-vs-.md Slot Shapley attribution + Leave-One-Out / Add-One-In ablations vs. GEN0
counterarc ablate --env avalon --champion runs/exp_avalon/champion.json --baseline gen0 --presets holdout

# 4. Dossier-guided, held-out debiased unilateral exploitability (ApproxNashConv)
counterarc exploit --env avalon --target runs/exp_avalon/champion.json --presets train \
  --eval-presets holdout --steps 4

# 5. Enforce all 6 publication integrity gates (schema v2, sealed_report, canonical hash, anti-cipher, CIs)
counterarc build-report runs/exp_avalon/result.json --output-md runs/exp_avalon/report.md

# 6. Offline forensic inspection of Pareto elites, rejected Rung-0 diffs, and slot lineages
counterarc inspect-archive --run runs/exp_avalon
```

Notice the three targeted ablation flags available directly on `counterarc crossplay` when dissecting Avalon mechanisms empirically:
- **`--group-spaces {all,own,off}`** (CLI default `"all"`, matching `PACKAGE.default_group_space_mode == "all"` used when `MatchEvaluator` receives `group_space_mode=None`): switching from `all` $`\to`$ `own` disables Merlin's `projected:informed_evil` adversary observer space while retaining Spies' `group:informed_evil`; switching to `off` disables both auxiliary group spaces, isolating the exact Merlin survival contribution of adversary-gaze tracking!
- **`--disable-claim-updates`**: keeps mandatory public `discussion` active while suppressing listener belief updates from `RelationalClaimOp`s, measuring the exact calibration and win-rate delta of credibility-weighted discourse tracking.
- **`--frontier-mix-tau <float>`**: enables entropy-regularized logit mixing over surviving Pareto-frontier actions to test stochastic camouflage policies against best-response Assassins.

> [!IMPORTANT]
> **Six Avalon Plugin & Zero-Leak Integration Invariants**
>
> 1. **Complete Instance & RNG Isolation**: Every `AvalonGameEnvironment`, `NaiveRuleOpponent`, and `FlatTranscriptLLMOpponent` owns an isolated RNG (`np.random.default_rng` / `random.Random`) and instance-scoped state arrays—concurrent worker threads never mutate class globals or process-wide seeds.
> 2. **POV-Strict Zero-Leak Partial Adversary Projections**: `group_space_specs` derives `known_evil` solely from `self._focal_spaces[seat].marginals() >= 1 - 1e-9` and pins *only* `known_evil` when `Mordred > 0` or `Oberon > 0`—guaranteeing cloaked `Mordred` retains identical prior marginals to unpinned `Servant`s and isolated `Oberon` remains uniform across visible Evil seats.
> 3. **Public-Only Coordination Rosters**: `QuotaCoordinationSpec.eligible_actors` always equals the public quest team `team`; `SymmetryCoordinator` recovers informed Spies privately via Step-0 `scope="group"` intersection, leaving Resistance and `Oberon` completely unhinted.
> 4. **Zero-LLM Broadcast Sanitization Before Claim Extraction**: Both `preview_speech_ops` and `_apply_discussion` pass utterances through `AvalonDraftSanitizer.sanitize_unconditional` *before* `_extract_discussion_claims` runs—no hidden role card or oversized roster hallucination can ever enter public transcripts or `RelationalClaimOp` streams.
> 5. **Unified Dual Calibration (`8-Role Brier` + `CoarseLabelEnv` `Side Brier`)**: `quest_vote` sets `calibration_timing="post_observe"`, scoring exact 8-role posteriors alongside coarse Side Brier across `CounterArc`, `Naive`, and `A0` (`_BinarySideBeliefView`) on identical post-mission checkpoints.
> 6. **Prefix-Disjoint Role Layouts & Zero-Shot 7-Player Holdout**: `build_split_decks` partitions each variant's permutation multiset by non-overlapping prefixes (`train`: 12 deals, `val`: 6 deals, `holdout`: 35 deals), reserving all `7p_mordred` and `7p_oberon` deals exclusively for zero-shot out-of-distribution evaluation in `sealed_report`.

---

## 8.6 Putting It All Together: Tracing a Match-Point Round From Night 0 to Assassination

To see every piece of Chapter 8 interlock in a single continuous narrative, trace a concrete `5p_standard` match (`seat_0 = Merlin`, `seat_1 = Servant`, `seat_2 = Servant`, `seat_3 = Assassin`, `seat_4 = Minion`) entering **Quest 4 (`team_size = 3`) at Match Point** (`quest_results = [True, False, True]` $`\implies`$ `good_successes = 2`, `failures = 1`):

1. **Night-0 Belief Foundation (Already Seeded at Step 0)**:
   - `public_space` began at $`|\Omega_{\text{pub}}| = 60`$ worlds; after Quest 2 (`{seat_1, seat_2, seat_4}`) failed with $`1`$ `fail` card, `SubsetConstraintOp(min_count=1)` eliminated all worlds where `{seat_1, seat_2, seat_4}` are all Good, and `SubsetCountLikelihoodOp(observed_count=1, event_rate=0.75)` concentrated public Evil suspicion onto `{seat_2, seat_4}`.
   - `seat_0` (`Merlin`) tracks `focal_space` ($`2`$ worlds: `{seat_3, seat_4}` are `{Assassin, Minion}`) **plus** `projected:informed_evil` (`role="adversary_observer"`), where `{seat_3, seat_4}` are pinned Evil and currently assign $`P_{\text{adv}}(\text{seat\_0} = \text{Merlin}) = 0.39`$, $`P_{\text{adv}}(\text{seat\_1} = \text{Merlin}) = 0.36`$, $`P_{\text{adv}}(\text{seat\_2} = \text{Merlin}) = 0.25`$.
2. **Stage 1 (`discussion`) — Camouflage-Gated Persuasion & Zero-LLM Reranking**:
   - On `seat_0`'s speech turn, `communication_goals` offers `accuse_seat_3` (`public_plausibility = 0.90`, computed from Good `focal` marginals where Merlin pins `seat_3` Evil, while `preview_utterance` evaluates live `public_space` plausibility where `seat_3` was *not* on failed Quest 2!), `vouch_seat_1` (`public_plausibility = 0.90`), and `coordinate_team_evidence` (`public_plausibility = 0.80`), all tagged `fragile_labels=("Merlin",)`.
   - `CrediblePersuasionFramer` previews `accuse_seat_3` and sees that accusing unburned `seat_3` without public quest evidence spikes $`P_{\text{adv}}(\text{seat\_0} = \text{Merlin})`$ from $`0.39 \to 0.48`$, whereas `coordinate_team_evidence` leaves $`P_{\text{adv}}`$ flat at $`0.39`$!
   - `VerifiedSpeechPipeline` generates $N=2$ candidate drafts, verifies zero role leaks, runs `env.preview_speech_ops`, and selects `"Quest 1 with seats 0 and 1 succeeded cleanly, whereas Quest 2 introduced a failure when seat 4 joined; we should anchor Task 4 around our proven Quest-1 core."`
   - Next, `seat_1` (`Servant`) speaks! Because `seat_1` knows `seat_1 = Servant` ($`P_{\text{focal}}(\text{seat\_1} = \text{Merlin}) = 0`$), `seat_1` boldly chooses `accuse_seat_4` (*"I exclude seat 4 and vouch for seat 0 and seat 2!"*), absorbing public and Spy Merlin suspicion onto `seat_1` ($`P_{\text{adv}}(\text{seat\_1} = \text{Merlin})`$ rises to $`0.43`$ while `seat_0` drops to $`0.35`$)!
3. **Stage 2 (`team_proposal`) — Match-Point `FragileRoleSurvivalSpec(weight=0.85)`**:
   - `seat_0` (`Merlin`) holds the leader gavel for 3-player Quest 4 (`10` legal proposals). Only `propose:0,1,2` contains zero Spies (`below_threshold_value = 1.0`).
   - Because `good_successes == 2`, `_good_fragile_survival()` attaches **`weight = 0.85`**! Why doesn't proposing `{0, 1, 2}` blow Merlin's cover here? Because `{0, 1}` succeeded on Quest 1 and `{4}` was implicated on Quest 2, so `_public_team_taint_stats` already gives `{0, 1, 2}` low public taint—keeping `adv_shift` modest ($`p_{\text{id}} = 0.38`$, $`V_{\text{eff}} \approx 0.68`$), strictly dominating every tainted 3-seat team (`above_threshold_value = 0.10`)!
4. **Stage 3 (`team_vote`) — Simultaneous Roll Call & Spy Match-Point Guard**:
   - `seat_0`, `seat_1`, and `seat_2` vote `"approve"` ($`3`$–$`2`$ majority!). Notice that for `seat_3` (`Assassin`) and `seat_4` (`Minion`), `_actor_knows_zero_evil("seat_3", ("seat_0", "seat_1", "seat_2"))` is **`True`** at `good_successes == 2`! Thus `"approve"` carries `catastrophic=True`, `SubsetZeroGuard`, and `terminal_utility = -0.05`—both Spies deterministically reject `{0, 1, 2}`, avoiding a self-inflicted surrender, though Resistance's 3-seat majority approves the quest.
5. **Stage 4 (`quest_vote`) & Stage 5 (`assassination`) — Decoy Payoff!**:
   - `{seat_0, seat_1, seat_2}` are all Good, so all three submit `"pass"` (`0` failure cards; `3rd` Resistance quest victory!). `drive_match` scores post-quest 8-role Brier and Side Brier.
   - Play enters `assassination` (`actor_ids=("seat_3",)`). `seat_3`'s `SubsetZeroGuard` prunes `seat_4` (`Minion`, $`p_{\text{Merlin}} = 0.0`$). Across the three Resistance seats, `seat_3`'s live `BeliefView` evaluates `terminal_utility = p_merlin`: `target:seat_1` ($`0.44`$, drawn upward by `seat_1`'s assertive decoy speeches and proposals!), `target:seat_0` ($`0.36`$, protected by `FragileRoleSurvivalSpec` and `SpeechPreviewEnv`), and `target:seat_2` ($`0.20`$).
   - `seat_3` fires `target:seat_1`—**missing `Merlin` (`seat_0`)**! Resistance wins (`raw_utility = 1.0` for `("resistance",)`). And during post-match reflection on the paired Spy game, `avalon_assassination` (`severity=0.60`) routes the missed terminal shot directly to `strategic_playbook.md`!

---

## 8.7 Summary

Chapter 8 demonstrated CounterArc's complete five-layer architecture operating at full fidelity on a multi-faction social-deduction benchmark—with **zero domain leakage into `core` or `runtime`**:

- **Instance-Isolated Vendoring & Tri-Protocol Integration (Section 8.1)**: `AvalonGameEnvironment` isolates per-match state and RNGs for concurrent tournament play, while `AvalonEnvPlugin` implements `EpisodeEnv` (`team_zero_sum`, `("resistance", "spies")`), `CoarseLabelEnv` (dual 8-role Brier + Side Brier), and `SpeechPreviewEnv` (zero-LLM Best-of-$`N`$ speech exposure reranking).
- **Universal Night-0 Seeding & Zero-Leak Partial Adversary Projections (Section 8.2)**: Across `5p_standard` ($`60`$ worlds), `6p_percival_morgana` ($`360`$), `7p_oberon` ($`840`$), and `7p_mordred` ($`2{,}520`$), asymmetric Night visions map cleanly onto `chain`/`group` scopes, `ConstraintSpace` pins, `group:informed_evil`, and POV-strict `projected:informed_evil` partial projections that keep `Mordred` and `Oberon` provably leak-free.
- **Typed Epistemic IR Across Five Tabletop Stages (Section 8.3)**: Faction-aware `GoalOption`s, `AvalonDraftSanitizer`, dual-ratio `RelationalClaimOp`s, world-conditioned `ActionLikelihoodOp`s (powering both Round-1 adversary gaze and retroactive joint-world inference), progress-scaled `FragileRoleSurvivalSpec` (`0.15 / 0.35 / 0.85` yielding both Merlin camouflage and Servant decoy cover), public-roster `QuotaCoordinationSpec`, hybrid `SubsetConstraintOp` + `SubsetCountLikelihoodOp` quest updates, and direct `terminal_utility = p_merlin` drive Layers 1–4 without modifying a single line of core code.
- **Declarative Packaging, OOD Holdout Splits, & Reflective Diagnostics (Sections 8.4–8.5)**: `plugins/avalon/package.py` packages prefix-disjoint `train`/`val`/`holdout` splits (with zero-shot 7-player OOD transfer), `_BinarySideBeliefView` anchors (`naive`, `a0`, `shallow`, `random`), five Pareto objectives, and three `DiagnosticRule`s (`avalon_clean_draft`, `avalon_assassination`, `avalon_merlin_camouflage`) for `MatchEvaluator` and `counterarc build-report`.

Yet proving that CounterArc excels on *Avalon* still leaves one crucial scientific test on the table: **do these exact same typed primitives generalize without a single core edit to cooperative semantic code-breaking, exact-Nash imperfect-information poker, and $`N`$-player general-sum bilateral negotiation?** In **Chapter 9**, we put that claim to the ultimate test across **Decrypto**, **Leduc Hold'em**, and **Welfare Mini-Diplomacy**!

---

## Theoretical & Bibliographic Notes

1. **Avalon as an LLM Reasoning & Search Benchmark**: Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu (*"AvalonBench: Evaluating LLMs Playing the Game of Avalon"*, *NeurIPS Foundation Models for Decision Making Workshop*, arXiv:2310.05036, 2023) and Jonathan Light, Min Cai, Weiqin Chen, Guanzhi Wang, Xiusi Chen, Wei Cheng, Yisong Yue, and Ziniu Hu (*"Strategist: Self-improvement of LLM Decision Making via Bi-Level Tree Search"*, *ICLR*, arXiv:2408.10635, 2025) formalized *The Resistance: Avalon* role variants, quest schedules, and rule-based anchors adapted into CounterArc's instance-isolated `plugins/avalon/engine.py` and `naive.py`.
2. **Exact Joint-World Belief Filtering in Resistance Games (*DeepRole*)**: Jack Serrino, Max Kleiman-Weiner, David C. Parkes, and Josh Tenenbaum (*"Finding Friend and Foe in Multi-Agent Games"*, *AAAI*, 2019) demonstrated that maintaining explicit posterior distributions over the $`60`$ joint role assignments of 5-player Avalon—rather than independent per-seat marginals—is essential for capturing higher-order combinatorial deductions across overlapping failed quests, foreshadowing `canonarc.tom.ConstraintSpace` and world-conditioned `ActionLikelihoodOp`s.
3. **Information Design, Signaling Exposure, and Camouflage Equilibria**: Emir Kamenica and Matthew Gentzkow (*"Bayesian Persuasion"*, *American Economic Review*, 2011) and Vincent P. Crawford and Joel Sobel (*"Strategic Information Transmission"*, *Econometrica*, 1982) established formal bounds on how much private information an informed sender (`Merlin`) can transmit through observable actions or cheap talk when an adversarial receiver (`Assassin`) observes the same public signal—operationalized in CounterArc by pairing `projected:informed_evil` with `FragileRoleSurvivalSpec`.
4. **Higher-Order Epistemic Logic & Common-Knowledge Coalitions**: Ronald Fagin, Joseph Y. Halpern, Yoram Moses, and Moshe Y. Vardi (*Reasoning About Knowledge*, MIT Press, 1995) distinguished one-way private knowledge (`scope="chain"` for Merlin's vision, where $`K_{\text{Merlin}}\text{Evil}(s)`$ holds without $`K_{s}K_{\text{Merlin}}\text{Evil}(s)`$) from shared common knowledge (`scope="group"` for `informed_evil`, enabling silent `SymmetryCoordinator` rotation while excluding blind allies such as `Oberon`).
5. **Proper Scoring Rules over Coarse Partitions**: Glenn W. Brier (*"Verification of Forecasts Expressed in Terms of Probability"*, *Monthly Weather Review*, 1950) and Tilmann Gneiting & Adrian E. Raftery (*"Strictly Proper Scoring Rules, Prediction, and Estimation"*, *JASA*, 2007) showed that projecting a fine-grained categorical posterior onto a coarse partition (`CoarseLabelEnv`: 8 roles $`\to`$ binary `Resistance`/`Spies` alignment) preserves strict propriety under quadratic Brier scoring, justifying `_BinarySideBeliefView` cross-architecture calibration tables.

---

## Exercises

1. **Analytical (Combinatorial World Counts & Zero-Leak Partial Projections)**:
   - *(a)* Compute the exact Step-0 world count $`|\Omega|`$ of `public_space` and of each distinct role's `focal_space` in `5p_standard` (`Merlin`, `Servant`, `Assassin`, `Minion`) and `6p_percival_morgana` (`Merlin`, `Percival`, `Servant`, `Assassin`, `Morgana`).
   - *(b)* In `7p_mordred` (`role_names = ["Merlin", "Percival", "Servant", "Servant", "Morgana", "Mordred", "Assassin"]`), compute the exact number of worlds (`360`) in Merlin's `projected:informed_evil` partial projection `proj_space` (where `{seat_4, seat_6}` are pinned to `EVIL_LABELS = {"Assassin", "Morgana", "Mordred"}`), and prove algebraically that $`P_{\text{proj}}(L_{\text{seat\_5}} = \text{Mordred}) = P_{\text{proj}}(L_{\text{seat\_2}} = \text{Mordred}) = \frac{1}{3} \cdot \frac{1}{5} = \frac{1}{15}`$.
   - *(c)* In `7p_oberon`, compute the exact number of worlds in Merlin's `projected:informed_evil` space and show that $`P_{\text{proj}}(L_s = \text{Oberon}) = \frac{1}{3}`$ for every Evil seat $`s \in \{\text{seat\_4}, \text{seat\_5}, \text{seat\_6}\}`$.

2. **Analytical (World-Conditioned Likelihoods, Round-1 Gaze, & Retroactive Inference)**:
   Consider `5p_standard` (`seat_0 = Merlin`, `seat_1, seat_2 = Servant`, `seat_3 = Assassin`, `seat_4 = Minion`) with uniform Step-0 priors ($`P_{\text{pub}}(\text{seat\_0} = \text{Merlin}) = \frac{1}{5}`$, $`P_{\text{adv}}(\text{seat\_0} = \text{Merlin}) = \frac{1}{3}`$). On Round 1 (`round_index = 0`), `seat_1` proposes $`T = \{\text{seat\_1}, \text{seat\_3}\}`$ and `seat_0` votes `"reject"` (`actor not in T`).
   - *(a)* Using the exact off-team vote table from Section 8.3.2 (`Merlin` reject: $`1 - 0.78 = 0.22`$ if $`k=0`$, $`1 - 0.10 = 0.90`$ if $`k \ge 1`$; `Servant` reject: $`0.60`$ for both $`k \in \{0, 1\}`$; informed Evil reject: $`1 - 0.24 = 0.76`$ if $`k=0`$, $`1 - 0.78 = 0.22`$ if $`k \ge 1`$), compute $`P_{\text{adv}}(\text{seat\_0} = \text{Merlin} \mid \text{reject})`$ under raw ($`L_0`$) Bayes' rule in `projected:informed_evil` (where `{seat_3, seat_4}` are pinned to `{"Assassin", "Minion"}` across all $`2! \times 3 = 6`$ worlds, so $`k = \#\text{Evil}(\{\text{seat\_1}, \text{seat\_3}\}) = 1`$ in every world!).
   - *(b)* In `public_space`, compute $`P_{\text{pub}}(\text{seat\_0} = \text{Merlin} \mid \text{reject})`$ immediately after the Round-1 vote (summing over clean vs. tainted assignments of $`\{\text{seat\_1}, \text{seat\_3}\}`$ among the remaining 4 seats), and then recompute $`P_{\text{pub}}(\text{seat\_0} = \text{Merlin} \mid \text{reject}, \text{seat\_3} \in \text{Evil})`$ after a later quest proves `seat_3` is Evil! Why did `public_space` jump retroactively without re-parsing the Round-1 vote?

3. **Conceptual & Analytical (`FragileRoleSurvivalSpec`: Camouflage vs. Decoy Symmetry)**:
   Suppose a 4-seat toy table (`seat_0 = Merlin`, `seat_1, seat_2 = Servant`, `seat_3 = Assassin`, with `seat_3` already eliminated as Merlin in the observer's posterior) reaches match point ($`w = 0.85, u_0 = 0.0`$) on a candidate branch with raw continuation value $`V = 1.0`$. Two actions `"loud"` and `"quiet"` both achieve $`V = 1.0`$, but `"loud"` shifts the observer's Merlin distribution over `(seat_0, seat_1, seat_2, seat_3)` to `(0.70, 0.15, 0.15, 0.0)` when taken by `seat_0`—or to `(0.20, 0.60, 0.20, 0.0)` when taken by `seat_1`—whereas `"quiet"` leaves the observer's Merlin distribution at `(1/3, 1/3, 1/3, 0.0)`.
   - *(a)* Compute $`p_{\text{id}}`$ and $`V_{\text{eff}}`$ of `"loud"` vs. `"quiet"` when **`seat_0` (`Merlin`)** is the deciding actor. Which action does `seat_0` prefer, and by how much?
   - *(b)* Compute $`p_{\text{id}}`$ and $`V_{\text{eff}}`$ of `"loud"` vs. `"quiet"` when **`seat_1` (`Servant`)** is the deciding actor (suppose `seat_1`'s `focal_space` also pins `seat_3` as non-Merlin, giving $`P_{\text{focal}}(L_j = \text{Merlin}) = 1/2`$ for $`j \in \{0, 2\}`$ and $`0`$ for `seat_1, seat_3`—or check the unpinned prior $`1/3`$ over $`\{0, 2, 3\}`$ as well!). Which action does `seat_1` prefer, and why does `"loud"` *increase* `seat_1`'s effective value?
   - *(c)* Explain why `_good_fragile_survival()` ramps $`w`$ from `0.15` $`\to`$ `0.35` $`\to`$ `0.85` across `0, 1, 2` Good quest successes instead of holding $`w = 0.85`$ from Round 1.

4. **Systems & Security (Coordination Privacy & Sanitizer Defense-in-Depth)**:
   - *(a)* Trace what would go wrong in `7p_oberon` if `AvalonEnvPlugin._quest_vote_candidate` set `QuotaCoordinationSpec.eligible_actors = tuple(s for s in team if not self.env.is_good[self.seat_index(s)])` instead of `eligible_actors = team`. Which seats could detect the leak, and how does `SymmetryCoordinator.coordination_group(team)` prevent it?
   - *(b)* Trace line-by-line how `AvalonDraftSanitizer._roster_sentence` handles the two utterances below when `num_players = 5` and `team_size = 2`:
     1. `"I propose seat_0 and seat_2 for task 3 because 3 players voted no on round 4."`
     2. `"I nominate 0, 1, and 4 since task 1 needs a clean start."`
     Why are `_ROSTER_CLAUSE_STOP_RE` and `_NON_SEAT_NUMBER_RE` essential to avoid falsely rewriting valid sentences like (1)?

5. **Design (Adding 8-Player *Lady of the Lake* Sequential Private Inspection)**:
   In the official 8-player tabletop expansion (`num_players = 8`, already present in `AvalonBasicConfig.QUEST_PRESET[8] = [[5, 3], [3, 4, 4, 5, 5], [1, 1, 1, 2, 1]]`), an optional **Lady of the Lake** token lets its holder privately inspect the **binary loyalty (`Resistance` vs. `Spies`)** of one chosen player after Quests 2, 3, and 4—after which the holder may publicly *claim* either loyalty in discussion!
   - *(a)* Design the new `StageSpec` (`lady_of_the_lake`, `sequential`, `modality="action"`) and the `ActionCandidate`s (`inspect:seat_k`) so that `SpeculativeSignalingPlanner`'s Value-of-Information (`signaling_target` / branch entropy reduction) naturally prefers inspecting high-uncertainty pivotal seats over already-pinned seats—without editing `core` or `runtime`!
   - *(b)* When `apply()` resolves `inspect:seat_k`, write the exact `ObservationEvent`(s) emitted: one public event announcing *who* inspected *whom* (`scope="public"`), and one private result event (`scope="chain", chain=(holder,)`) carrying a `SubsetConstraintOp` pinning `seat_k` to `GOOD_LABELS` or `EVIL_LABELS` strictly inside `holder`'s `focal_space`!

---

## Implementation Pointers

- **Avalon `EpisodeEnv`, `CoarseLabelEnv`, & `SpeechPreviewEnv` adapter, Night-0 pinning, zero-leak partial projections, world-conditioned `ActionLikelihoodOp`s, `FragileRoleSurvivalSpec`, and `RelationalClaimOp` extraction**: [`src/counterarc/plugins/avalon/env.py`](../../src/counterarc/plugins/avalon/env.py), [`src/counterarc/plugins/avalon/epistemics.py`](../../src/counterarc/plugins/avalon/epistemics.py), [`src/counterarc/plugins/avalon/appraisal.py`](../../src/counterarc/plugins/avalon/appraisal.py)
- **Declarative `EnvironmentPackage` (`PACKAGE`), `AVALON_DOMAIN_BRIEF`, 5-objective Pareto extractor, and 3 `DiagnosticRule`s (`avalon_clean_draft`, `avalon_assassination`, `avalon_merlin_camouflage`)**: [`src/counterarc/plugins/avalon/package.py`](../../src/counterarc/plugins/avalon/package.py)
- **Vendored instance-isolated Avalon rules state machine (`AvalonBasicConfig`, `AvalonGameEnvironment`)**: [`src/counterarc/plugins/avalon/engine.py`](../../src/counterarc/plugins/avalon/engine.py)
- **Prefix-disjoint `train`/`val`/`holdout` role-permutation decks (`SPLIT_DECKS`, `build_split_decks`) and `crossplay15` loader**: [`src/counterarc/plugins/avalon/presets.py`](../../src/counterarc/plugins/avalon/presets.py)
- **Zero-LLM deterministic utterance sanitizer (`AvalonDraftSanitizer`) and `<think>`-stripping action parsers**: [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py), [`src/counterarc/core/json_parse.py`](../../src/counterarc/core/json_parse.py)
- **Self-contained external baseline anchors (`NaiveAgentParticipant`, `FlatTranscriptLLMParticipant` / `A0`, `ShallowParticipant`, `RandomParticipant`) and `_BinarySideBeliefView`**: [`src/counterarc/plugins/avalon/naive.py`](../../src/counterarc/plugins/avalon/naive.py), [`src/counterarc/core/anchors.py`](../../src/counterarc/core/anchors.py)
- **Avalon plugin, epistemic exposure/survival, vendored engine, and evolution smoke test suites**: [`tests/plugins/avalon/test_epistemics_and_zero_leak.py`](../../tests/plugins/avalon/test_epistemics_and_zero_leak.py), [`tests/runtime/test_planner_and_selector.py`](../../tests/runtime/test_planner_and_selector.py), [`tests/plugins/avalon/test_engine.py`](../../tests/plugins/avalon/test_engine.py), [`tests/plugins/avalon/test_smoke.py`](../../tests/plugins/avalon/test_smoke.py)

> **Empirical Atlas**: See [Chapter 11](../benchmarks/avalon/ch11_avalon_benchmark_atlas_and_metrics.md) for the Avalon metric guide and gated v2 (`schema_version: 2`, `sealed_report`) baseline record.

---

**Previous**: [Chapter 7 — Epistemic Post-Mortems, Zero-Token Optimization, and Reflective Harness Evolution](ch07_epistemic_critics_and_harness_evolution.md) | **Next**: [Chapter 9 — Case Study: Decrypto and Multi-Domain Plugin Architecture](ch09_case_study_decrypto_plugin.md)
