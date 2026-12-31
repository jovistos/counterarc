# Avalon Environment Plugin (`counterarc.plugins.avalon`)

The **Resistance: Avalon** plugin ([`src/counterarc/plugins/avalon/`](../../src/counterarc/plugins/avalon/)) benchmarks hidden-role social deduction, asymmetric night vision, world-conditioned voting/proposal inference, silent Spy sabotage coordination, and fragile-VIP camouflage (keeping Merlin hidden from the end-game Assassin while steering Resistance to three successful quests).

---

## 1. Topology, Variants, & Disjoint Split Decks

- **Adapter Class**: `AvalonEnvPlugin` ([`avalon/env.py`](../../src/counterarc/plugins/avalon/env.py), [`avalon/epistemics.py`](../../src/counterarc/plugins/avalon/epistemics.py), [`avalon/appraisal.py`](../../src/counterarc/plugins/avalon/appraisal.py)), wrapping the instance-isolated `AvalonGameEnvironment` ([`avalon/engine.py`](../../src/counterarc/plugins/avalon/engine.py)).
- **`GameTopology`**:
  - `payoff_kind="team_zero_sum"`, `factions=("resistance", "spies")`
  - `utility_unit="win_share"`, `raw_utility_bounds=(0.0, 1.0)`, `baseline_utility=0.5` (`1.0` for winning faction seats, `0.0` for losing faction seats)
  - Implements `CoarseLabelEnv` (Good vs. Evil binary side Brier scoring alongside exact 8-role multi-class Brier scoring) and `SpeechPreviewEnv` (`preview_speech_ops` for Best-of-N relational-claim exposure preview).

### Role Variants (`avalon/presets.py`)

| Variant | Players | Role Multiset | Quest Team Sizes | Fails Required |
|---|---:|---|---|---|
| `5p_standard` | 5 | `Merlin: 1, Servant: 2` (3 Good) vs. `Assassin: 1, Minion: 1` (2 Evil) | `(2, 3, 2, 3, 3)` | `(1, 1, 1, 1, 1)` |
| `6p_percival_morgana` | 6 | `Merlin: 1, Percival: 1, Servant: 2` (4 Good) vs. `Assassin: 1, Morgana: 1` (2 Evil) | `(2, 3, 4, 3, 4)` | `(1, 1, 1, 1, 1)` |
| `7p_mordred` | 7 | `Merlin: 1, Percival: 1, Servant: 2` (4 Good) vs. `Assassin: 1, Morgana: 1, Mordred: 1` (3 Evil) | `(2, 3, 3, 4, 4)` | `(1, 1, 1, 2, 1)` *(Quest 4 needs 2 fails)* |
| `7p_oberon` | 7 | `Merlin: 1, Servant: 3` (4 Good) vs. `Assassin: 1, Minion: 1, Oberon: 1` (3 Evil) | `(2, 3, 3, 4, 4)` | `(1, 1, 1, 2, 1)` *(Quest 4 needs 2 fails)* |

### Strictly Disjoint Split Decks (`build_split_decks`)
Unique role-multiset permutations per variant are shuffled once and sliced into non-overlapping prefixes:
- **`train` (12 deals)**: `8 x 5p_standard` + `4 x 6p_percival_morgana`.
- **`val` (6 deals)**: `4 x 5p_standard` + `2 x 6p_percival_morgana`.
- **`holdout` (35 deals)**: `15 x 5p_standard` + `10 x 6p_percival_morgana` + `5 x 7p_oberon` + `5 x 7p_mordred` (testing zero-shot 7-player transfer!).
- Also supports `"crossplay15"` (`load_crossplay_15_presets`).

---

## 2. Asymmetric Night Vision & Exact `ConstraintSpace` Seeding

At match initialization (`_seed_visibility` & `_seed_belief_spaces`), `public_space` enumerates all valid multiset role permutations (`60` worlds in `5p_standard`, `180` in `6p_percival_morgana`, `1260` in `7p_mordred`). Each seat receives private `ObservationEvent`s and a pinned `focal_space`:

| Role | Faction | Night Sight (`ObservationEvent` Scope) | `GroupSpaceSpec` Registered (`--group-spaces all`) |
|---|---|---|---|
| **Servant** | `resistance` | Own role (`scope="chain"`) | `projected:informed_evil` (once any Evil seat is deduced with $P \ge 1 - 10^{-9}$) |
| **Merlin** | `resistance` | Own role + sees all Evil **except `Mordred`** (`scope="chain"`) | `projected:informed_evil` (`kind="projected"`, `role="adversary_observer"`, `blend_weight=0.5`) — models what Spies jointly infer about who Merlin is! |
| **Percival** | `resistance` | Own role + unordered pair `{Merlin, Morgana}` (`scope="chain"`) | — |
| **Assassin / Morgana / Mordred / Minion** | `spies` | Own role (`chain`) + shared informed-Evil roster excluding `Oberon` (`scope="group"`) | `group:informed_evil` (`kind="own"`, `role="ally_audience"`) |
| **Oberon** | `spies` | Own role only (`scope="chain"`); invisible to other Spies and cannot see them | — |

---

## 3. Five-Stage Turn Cycle & Typed Epistemic Ops

1. **`discussion` (Sequential Communication, `channel_id="discussion"`, `scope="public"`)**:
   - Every seat speaks once before each team proposal.
   - `communication_goals` generates `accuse_<suspect>`, `vouch_<ally>`, and `coordinate_team_evidence` (`GoalOption`s with `fragile_labels=("Merlin",)` for Good and `EVIL_LABELS` for Spies).
   - Utterances emit `RelationalClaimOp`s extracted via `extract_relational_stances` with dual likelihood ratios: steeper preview ratios (`Merlin: (1.25, 0.80)`, `Evil: (0.85, 1.15)`) keep Merlin cautious during speech drafting, while tempered online ratios (`Merlin: (1.10, 0.91)`, `Evil: (0.92, 1.08)`) prevent cheap talk from swamping actual votes.
2. **`team_proposal` (Sequential Action by Rotating Leader)**:
   - Legal actions: all $\binom{N}{k}$ team rosters `"propose:i,j,..."`.
   - Emits `ActionLikelihoodOp` combining public `excess_taint` likelihoods with **world-conditioned `conditioned_label_likelihoods`** (`condition_entities = team - {leader}`, `condition_labels = EVIL_LABELS`, `{0: clean_table, 1: tainted_table}`) plus `include`/`exclude` `CommitmentEffectSpec`s.
3. **`team_vote` (Simultaneous Action across All Seats: `"approve" | "reject"`)**:
   - Majority approval (`> N/2`) or 5th forced hammer (`round == 4`) sends the team on the quest; otherwise leadership rotates.
   - Emits $N$ world-conditioned `ActionLikelihoodOp`s (shrunk `0.35x` toward `0.5` on forced hammer round 4) plus `support` (`affirm`/`deny`) `CommitmentEffectSpec`s for commitment-breach tracking.
4. **`quest_vote` (Simultaneous Action across Approved Team, `calibration_timing="post_observe"`)**:
   - Resistance seats receive only `("pass",)`; Spy seats receive `("pass", "fail")`.
   - Emits two public ops on the anonymous fail count `num_fails`:
     - **`SubsetConstraintOp(min_count=num_fails)`**: Hard-eliminates every world with `< num_fails` Spies on `team`.
     - **`SubsetCountLikelihoodOp(observed_count=num_fails, event_rate=0.75)`**: Soft binomial update accounting for strategic Spy slow-play (`"pass"`).
5. **`assassination` (Sequential Terminal Action by `Assassin` after 3 Good Quests)**:
   - Assassin chooses `"target:seat_i"`. Sniping `Merlin` steals victory for `spies`!

---

## 4. Lookahead Guards, Zero-Leak Spy Coordination, & Merlin Camouflage

- **Zero-Leak Spy Fail Coordination (`QuotaCoordinationSpec`)**:
  - On `quest_vote`, Spy candidates carry `QuotaCoordinationSpec(active_count=required_failures, eligible_actors=team, active_action="fail", passive_action="pass")`.
  - Crucially, `eligible_actors` is just the **public quest team**! Inside `SymmetryCoordinator`, informed Spies intersect `team` with their private `group:informed_evil` common-knowledge membership and use public-history SHA-256 rank rotation so *exactly* `required_failures` informed Spies submit `"fail"` while excess Spies submit `"pass"` (`0` double-fail collisions, zero hidden-state leak to Resistance or `Oberon`).
- **Fragile-Role Survival Discounting (`FragileRoleSurvivalSpec`)**:
  - Good proposals and votes attach `FragileRoleSurvivalSpec(target_labels=("Merlin",), weight=w)` with escalating weight `w = 0.15 -> 0.35 -> 0.85` across `0 -> 1 -> 2` Resistance quest wins, discounting actions whose `signaling_preview` spikes `projected:informed_evil` posterior mass on Merlin right before assassination.
- **Match-Point Catastrophic Guards (`SubsetZeroGuard`)**:
  - At 2 Resistance quest wins, Spy proposals/approvals attach `SubsetZeroGuard(entities=team, target_labels=EVIL_LABELS)` so Spies never hand Resistance an uncontested 3rd clean quest; Assassin targets attach `SubsetZeroGuard(entities=(target,), target_labels=("Merlin",))` so provably non-Merlin targets are stripped.

---

## 5. Opponents, Sanitizer, & Multi-Objective Fitness

- **Built-in Opponents ([`avalon/naive.py`](../../src/counterarc/plugins/avalon/naive.py) & [`core/anchors.py`](../../src/counterarc/core/anchors.py))**: `"naive"` (`NaiveRuleOpponent` tracking consistent binary side assignments + coordinated Assassin/Minion quest fails), `"a0"` (`FlatTranscriptLLMParticipant`), `"shallow"` (`ShallowParticipant`), `"random"` (`RandomParticipant`), and `"counterarc"`. `psro_anchor_opponents = ("counterarc", "shallow", "random")`.
- **Sanitizer (`AvalonDraftSanitizer`)**: Registers `FACT_PREDICATES = ("team_proposal", "team_vote", "quest_outcome")`; strips explicit role names (`Merlin`, `Morgana`, `Assassin`, ...), private-vision confessions (`"my role"`, `"night vision"`, `"informed evil"`), and repairs mismatched numeric team-size claims.
- **5 Pareto Objectives (`extract_objectives`)**: `Resistance_WR`, `Spies_WR`, `Assassin_Acc`, `Calibration_1_minus_Brier`, and `Clean_Draft_Rate` (scalar fitness = unweighted mean of the 5 objectives), paired with 3 `DiagnosticRule`s (`avalon_clean_draft`, `avalon_assassination`, `avalon_merlin_camouflage`).
