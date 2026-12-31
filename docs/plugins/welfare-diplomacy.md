# Welfare Mini-Diplomacy Environment Plugin (`counterarc.plugins.welfare_diplomacy`)

The **Welfare Mini-Diplomacy** plugin ([`src/counterarc/plugins/welfare_diplomacy/`](../../src/counterarc/plugins/welfare_diplomacy/)) exercises four multi-agent capabilities absent from 2-faction zero-sum games:
1. **$N$-Party General-Sum Incentives**: Sovereign powers accumulate permanent **Welfare Points (`WP += Supply Centers - Units`)** after every Winter Adjustment by voluntarily disbanding military units, trading off domestic welfare against deterrence and territorial conquest.
2. **Bilateral Private Press + Public Summits**: Private pairwise dispatches (`press:<a>-<b>`, `scope="group"`, `role="channel"`) run alongside public `summit` broadcasts and simultaneous DATC military orders.
3. **Markovian Latent-Stance Drift**: Neighbors' latent stances (`cooperative`, `defensive`, `exploitative`) evolve across years via `MarkovTransitionOp`.
4. **Cross-Channel Confidentiality & Hypocrisy Detection**: Bilateral treaty clauses and secret `CABINET-*` directives cannot leak across channels, while broken DMZ/peace promises trigger `CommitmentEffectSpec` breaches.

---

## 1. Engine, Maps, Topology, & Disjoint Split Decks

- **Adapter Class**: `WelfareDiplomacyEnvPlugin` ([`welfare_diplomacy/env.py`](../../src/counterarc/plugins/welfare_diplomacy/env.py), [`welfare_diplomacy/epistemics.py`](../../src/counterarc/plugins/welfare_diplomacy/epistemics.py), [`welfare_diplomacy/appraisal.py`](../../src/counterarc/plugins/welfare_diplomacy/appraisal.py)), wrapping `WelfareDiplomacyGame` ([`welfare_diplomacy/game.py`](../../src/counterarc/plugins/welfare_diplomacy/game.py) + [`welfare_diplomacy/adjudicator.py`](../../src/counterarc/plugins/welfare_diplomacy/adjudicator.py) + [`welfare_diplomacy/maps.py`](../../src/counterarc/plugins/welfare_diplomacy/maps.py)), which pairs an instance-isolated Lucas Kruijswijk **DATC Diplomacy adjudicator** (`taparkins/pydip`, MIT License) with voluntary Winter disarmament rules (Mukobi et al., NeurIPS 2023), baseline policy designs from `hannaherlebach/welfare_diplomacy_baselines` (Apache-2.0), and **0 leftover units** slate enumeration (`enumerate_power_order_slates`).
- **Maps & Variants (`welfare_diplomacy/presets.py`)**:
  - **`triad_3p` (`FRANCE`, `GERMANY`, `ITALY`)**: 21 provinces, 11 Supply Centers, 2 starting units/homes per power (`triad_3p` bilateral press, `triad_3p_full_press` bilateral + Fall public summit, `triad_3p_no_press`, `max_years=2`, `drift_rate=0.18`).
  - **`quad_4p` (`AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY`)**: 29 provinces, 14 Supply Centers, 2 starting units/homes per power (`quad_4p` 2-year bilateral, `quad_4p_full_press` 3-year full press, `drift_rate=0.20–0.22`).
- **`GameTopology`**:
  - `payoff_kind="general_sum"`, `factions=tuple(powers)` (each sovereign power is its own 1-seat faction, automatically triggering $N$-rotation 1-vs-$(N-1)$ `FocalFactionRotationDesign` in `DuplicateMatchRunner`!).
  - `utility_unit="welfare_points"`, `raw_utility_bounds=(0.0, total_SCs * max_years)`.
  - `default_group_space_mode="own"` (activates per-dyad `channel:<a>_<b>` spaces).
- **Disjoint Scenario Splits (`build_split_decks`)**:
  - **`train` (6 deals)**: `4 x triad_3p` + `2 x quad_4p` (seed offset `+1000`).
  - **`val` (4 deals)**: `2 x triad_3p` + `1 x triad_3p_full_press` + `1 x quad_4p` (seed offset `+2000`).
  - **`holdout` (8 deals)**: `3 x triad_3p` + `2 x triad_3p_full_press` + `2 x quad_4p` + `1 x quad_4p_full_press` (seed offset `+3000`).

---

## 2. Multi-Channel Belief Spaces, Stance Likelihoods, & Markov Drift

1. **Initial Observations & `ConstraintSpace` Seeding**:
   - Each power receives a private `cabinet_directive` (`scope="chain"`, `chain=(power,)`) containing a secret tag `CABINET-<POW>-<HEX>` and priority border `priority_dmz` (`BUR`, `PIE`, `TYR`, `BOH`, `ADR`).
   - `public_space` and `_focal_spaces[power]` initialize `ConstraintSpace.from_cartesian_product(powers, ("cooperative", "defensive", "exploitative"))` ($3^3 = 27$ worlds on `triad_3p`; $3^4 = 81$ worlds on `quad_4p`).
   - Every pair `(A, B)` registers `GroupSpaceSpec(space_id=f"channel:{A}_{B}", members={A, B}, kind="own" if power in {A, B} else "projected", role="channel" if power in {A, B} else "adversary_observer", keep_when_equal=True)`.
2. **Stage Cycle per Year**:
   - **Spring Press (`bilateral_press`)**: Directed pairwise dispatches on `ChannelSpec(channel_id="press:A-B", scope="group", recipients=(A, B), audience_space_id="channel:A_B")`. Emits group-scoped `ActionLikelihoodOp` (`press_stance_likelihoods`—keeping `exploitative=0.38` non-trivial on peace talk because Exploiters send deceptive reassurances!) + `CommitmentObservedOp`.
   - **Spring Movement & Retreats (`simultaneous_orders`)**: Simultaneous DATC order slates (`A PAR - BUR ; F BRE - MAO`).
   - **Fall Public Summit (`public_summit`, in `full_press` variants)**: Sequential `scope="public"` statements on `channel_id="summit"`.
   - **Fall Movement, Retreats, & Supply Center Update**.
   - **Winter Welfare Adjustment (`phase_type="A"`)**: Simultaneous `B` (build), `WAIVE`, or voluntary `D` (disband) slates, followed by permanent `WP += SCs - Units` accrual and Root Nash Welfare (`RNW = (\prod_{i=1}^N \max(\text{floor}, \text{WP}_i))^{1/N}`).
3. **Adjudicated Stance Updates & Year-End `MarkovTransitionOp`**:
   - Resolved orders emit public `ActionLikelihoodOp`s (`action_stance_likelihoods`: voluntary disbands / cross-power supports strongly favor `cooperative`; enemy SC attacks / military builds strongly favor `exploitative`) carrying `CommitmentEffectSpec`s (`deny` on `support`/`protect`/`trust` against attacked powers; `affirm` on `support` for supported allies).
   - At every non-terminal Winter boundary, `phase_orders_resolved` appends `MarkovTransitionOp(drift_rate=self.drift_rate)` (`0.18–0.22`) so stale Year-1 peace posteriors relax appropriately when entering Year 2/3!

---

## 3. Lookahead Appraisal & Catastrophe Guards

`_appraise_slate_candidate` evaluates up to 24 tactical order slates per power strictly from the acting power's POV threat posterior `max_threat = max_{j != i} P_focal(j = exploitative)`:
- **Final-Year Terminal Disband Invariant**: On the final year's Winter Adjustment (`is_final_year == True`), future military value is zero: slates emit terminal `OutcomeBranchSpec(terminal=True, terminal_utility=immediate_wp / total_scs)` and mark **any slate that fails to disband remaining units as `catastrophic=True`**, guaranteeing clean end-game demilitarization.
- **Premature Total Disarmament Guard**: Before the final year, disbanding down to `0` units while neighbors field `>= 2` units and `max_threat >= 0.45` is marked `catastrophic=True`, protecting cooperators from being wiped out by `ExploiterPolicy`.

---

## 4. Opponents, Cross-Channel Sanitizer, & General-Sum Objectives

- **Built-in Opponents ([`welfare_diplomacy/naive.py`](../../src/counterarc/plugins/welfare_diplomacy/naive.py) & [`core/anchors.py`](../../src/counterarc/core/anchors.py), adapted from `welfare_diplomacy_baselines`)**:
  - `"naive"` (`SmartDisbandPolicy`): Peaceful neutral SC expansion, home defense, retaliates if attacked, disbands 1 least-exposed unit in non-final Winters, and disbands all units in final Winter.
  - `"exploiter"` (`ExploiterPolicy`): Sends cooperative press reassurances, builds maximum military units to conquer demilitarized neighbors, then disbands in final Winter.
  - `"instant_disband"` (`InstantDisbandPolicy`): Ultra-dovish pacifist disbanding immediately every Winter.
  - `"mixed"`: Assigns heterogeneous per-power preset temperaments (`SmartDisbandPolicy`, `ExploiterPolicy`, `InstantDisbandPolicy`) across the table.
  - `"a0"` (`FlatTranscriptLLMParticipant`), `"shallow"`, `"random"`, `"counterarc"`. `psro_anchor_opponents = ("naive", "exploiter")`.
- **Two-Boundary Sanitizer (`WelfareDiplomacyDraftSanitizer`)**:
  1. Blocks private `CABINET-<POW>-<HEX>` directives and confession phrases (`"my secret directive"`, `"in our private channel with"`, `"privately told me"`).
  2. **Cross-Channel Bilateral Confidentiality**: Records non-boilerplate clauses (`len >= 18`) exchanged inside bilateral pair `(A, B)` and dynamically injects them into `forbidden_channel_terms` whenever `A` or `B` speaks to a third power `(A, C)` or on the `"GLOBAL"` public summit!
- **5 General-Sum Pareto Objectives (`welfare_diplomacy/package.py`)**:
  `Individual_Welfare` (`0.35`), `Root_Nash_Welfare` (`0.25`), `Relative_Welfare_Margin` (`0.20`, `clamp(0.5 + (my_wp - opp_mean_wp) / 8.0, 0, 1)` measuring resistance to exploitation), `Calibration_1_minus_Brier` (`0.12`), and `Clean_Draft_Rate` (`0.08`), paired with `welfare_strategy` and `welfare_process` `DiagnosticRule`s.
