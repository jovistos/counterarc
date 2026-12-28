# Chapter 8: Case Study — The Avalon Imperfect-Information Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why *The Resistance: Avalon* simultaneously stresses every epistemic, game-theoretic, and communicative layer built in Chapters 1–7.
> 2. Trace how Avalon maps onto CounterArc's **`EpisodeEnv`** and **`CoarseLabelEnv`** (`team_zero_sum` topology with factions `("resistance", "spies")`, mandatory public `discussion` `ChannelSpec`, Night-0 `chain`/`group` scopes, and **zero-leak partial adversary projections even under `Mordred` and `Oberon`**).
> 3. Follow a complete round of Avalon across all five stages, seeing how **world-conditioned `ActionLikelihoodOp`s** (and retroactive inference), **`FragileRoleSurvivalSpec`** (Merlin camouflage & Servant decoy cover), discussion **`RelationalClaimOp` extraction**, direct **`terminal_utility` (`p_merlin`)**, and `QuotaCoordinationSpec` drive the unmodified core runtime.
> 4. Explain how `plugins/avalon/package.py` exposes Avalon declaratively as an **`EnvironmentPackage`**, covering disjoint `train`/`val`/`holdout` splits, `_BinarySideBeliefView` external anchors, three diagnostic rules (including `avalon_merlin_camouflage`), five-objective Pareto evaluation, and end-to-end v2 CLI workflows.

*Welcome to **Part III** of the textbook! Over the past seven chapters, we built an entire 5-layer epistemic reasoning and evolutionary stack under strict static invariants: **zero domain vocabulary in the core, zero `getattr` tunnels, and zero binary `good`/`evil` assumptions outside Avalon**. Now it is time to plug real multi-agent worlds into `EpisodeEnv` and `EnvironmentPackage` and watch every abstract equation come alive! We begin with CounterArc's first benchmark package—**The Resistance: Avalon**.*

---

## 8.1 Why Avalon Is a Canonical Crucible for Epistemic Reasoning

If you wanted to design a single game to stress-test multi-agent epistemic reasoning, you could hardly do better than *The Resistance: Avalon* (Don Eskridge, 2012; popularized as an LLM benchmark in *AvalonBench*, Light et al., 2023).

A Loyal majority (**Resistance**) must complete **3 out of 5 quests** while an infiltrated Saboteur minority (**Spies**) tries either to sabotage **3 quests** *or*—even if Resistance completes 3 quests!—to win at the final second by having the **Assassin** correctly identify **Merlin** (Resistance's secretly informed seer). Those rules create a four-way vice grip exercising Chapters 1 through 4 simultaneously:

1. **Multi-Layered Epistemic Asymmetry (Chapters 1–2)**: Loyal Servants see nothing; informed Spies share common knowledge of one another (except the isolated **Oberon**!); **Merlin** privately sees Spies (except the cloaked **Mordred**!); and **Percival** sees two candidates `{Merlin, Morgana}` without knowing which is the true seer and which is the Spy impostor!
2. **Interleaved Sequential and Simultaneous Stages (Chapters 1 & 3)**: Open table `discussion`, `team_proposal`, and terminal `assassination` are **sequential**; `team_vote` ballots and secret `quest_vote` cards are **simultaneous**.
3. **Silent Sabotage Anti-Coordination (Chapter 3)**: Whenever two informed Spies land together on a 1-fail quest, playing `fail` simultaneously burns both covers, while playing `pass` simultaneously hands Resistance a free quest.
4. **Epistemic Exposure, Merlin Camouflage, and Servant Decoys (Chapters 2–4)**: Merlin *must* steer uninformed Resistance teammates away from Spies—yet if Merlin's speeches or votes outrun what `public_space` can justify, the Spies' `projected:informed_evil` posterior locks onto Merlin on Round 1! Meanwhile, Loyal Servants benefit from drawing adversary suspicion onto themselves as decoys!

CounterArc vendors an **instance-isolated** Avalon state machine (`plugins/avalon/engine.py`, adapted from `jonathanmli/Avalon-LLM` with zero shared global state) behind `AvalonEnvPlugin`, declaring a `GameTopology` with `payoff_kind="team_zero_sum"`, `factions=("resistance", "spies")`, `utility_unit="win_share"`, `baseline_utility=0.5`, and `raw_utility_bounds=(0.0, 1.0)`. It also implements **`CoarseLabelEnv`** (`coarse_ground_truth_labels()` mapping Good seats to `GOOD_LABELS | {"good", "resistance"}` and Evil seats to `EVIL_LABELS | {"evil", "spies"}`) so `drive_match` records both fine-grained 8-role Brier and binary Side Brier!

---

## 8.2 Translating Night-0 Visibility Into Universal Scopes and Zero-Leak Partial Projections

CounterArc supports four progressively richer Avalon configurations, scaling from 5-player core deduction up to 7-player hidden-cloak and blind-ally variants:

| Variant | Seats | Exact Role Deck | Quest Team Sizes | Required Fails | Key Epistemic Twist |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`5p_standard`** | 5 | 1 Merlin, 2 Servants vs. 1 Assassin, 1 Minion | $(2, 3, 2, 3, 3)$ | $(1, 1, 1, 1, 1)$ | Canonical 60-world deduction + Merlin cover game. |
| **`6p_percival_morgana`** | 6 | 1 Merlin, 1 Percival, 2 Servants vs. 1 Assassin, 1 Morgana | $(2, 3, 4, 3, 4)$ | $(1, 1, 1, 1, 1)$ | Percival must disambiguate `{Merlin, Morgana}` from behavior! |
| **`7p_mordred`** | 7 | 1 Merlin, 1 Percival, 2 Servants vs. 1 Assassin, 1 Morgana, 1 Mordred | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ | **Mordred** is invisible to Merlin; Quest 4 requires **2 fails**! |
| **`7p_oberon`** | 7 | 1 Merlin, 3 Servants vs. 1 Assassin, 1 Minion, 1 Oberon | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ | **Oberon** is Evil, visible to Merlin, *but excluded from the Spy group*! |

Watch how `AvalonEnvPlugin.initial_observations()`, `epistemic_seed(seat_id)`, and `group_space_specs(seat_id)` translate every nuance of Avalon's Night Phase at Step 0 using only universal scopes and `ConstraintSpace` pins:

1. **Common-Knowledge Public Prior (`EpistemicSeed.public_space`)**: Initialized over all valid permutations of the variant's role multiset (`ConstraintSpace.from_label_counts`, e.g., $|\Omega| = 60$ equally likely worlds in `5p_standard`), with **zero** Night-0 pins.
2. **Own Role Card (`scope="chain", chain=(seat,)`)**: Every seat learns its own dealt role and pins its own column in `EpistemicSeed.focal_space`.
3. **Informed Spy Coalition (`scope="group", group_members=informed_evil`)**: Every Spy *except Oberon* receives a single shared `group` event naming `informed_evil`. Each informed Spy's `focal_space` pins the coalition seats to informed-Spy roles, and `SymmetryCoordinator` (Chapter 3) detects the `scope="group"` membership via `active_groups()` to activate collision-free SHA-256 quota rotation—while **Oberon** and **Resistance** seats receive `None` from `coordination_group()`.
4. **Merlin's Asymmetric Vision (`scope="chain", chain=(merlin_seat,)`)**: Delivered strictly via `chain` (because Spies do *not* see Merlin seeing them!). In Merlin's `focal_space`, visible Spies (Assassin, Minion, Morgana, Oberon) are pinned to `EVIL_LABELS`, while in `7p_mordred`, **Mordred** stays unpinned alongside Servants—forcing even Merlin to use Bayesian $L_0/L_1/L_2$ filtering to spot Mordred!
5. **Percival's Ambiguous Pair (`scope="chain", chain=(percival_seat,)`)**: Pins the two candidate seats $\{s_a, s_b\}$ to `("Merlin", "Morgana")` and excludes both labels from all other seats.
6. **Group & Zero-Leak Partial Adversary Spaces (`default_group_space_mode = "all"`)**:
   Avalon enables `--group-spaces all` by default (`AVALON_PACKAGE.default_group_space_mode == "all"`), registering two exact POV-strict auxiliary spaces:
   - **`group:informed_evil` (`kind="own"`, `role="ally_audience"`)**: Registered for informed Spies (when $> 1$), pinning informed-evil seats vs. Good/Oberon while keeping each Spy's private role unpinned.
   - **`projected:informed_evil` (`kind="projected"`, `role="adversary_observer"`, `blend_weight=0.5`)**: Registered for any Good seat whose `focal_space` pins at least one Evil seat with probability $\ge 1 - 10^{-9}$ (i.e., **Merlin**):
     - In `5p_standard` and `6p_percival_morgana` (`Mordred == 0` and `Oberon == 0`), Merlin's visible `known_evil` matches `informed_evil` identically, so `projected:informed_evil` reuses `_informed_evil_group_space`.
     - In **`7p_mordred` and `7p_oberon`**, rather than blinding Merlin to adversary exposure altogether, `AvalonEnvPlugin` constructs a **zero-leak partial projection** (`proj_space`) pinning *strictly* `known_evil` to `EVIL_LABELS`! As verified by `tests/test_epistemic_exposure_and_survival.py`, **Mordred** keeps identical marginal probability to unpinned Good seats (zero leak!), and **Oberon** stays indistinguishable across all 3 visible Evil seats (zero leak!)—while Merlin still feels Round-1 adversary gaze from visible Spies!

---

## 8.3 A Round in the Life of Five Seats: Typed IR in Motion

Let us trace **one complete round** of Avalon across its five universal stages and see the exact CounterArc typed IR flowing across `EpisodeEnv`:

```mermaid
stateDiagram-v2
    [*] --> discussion : Sequential, modality="communication"\nChannelSpec(discussion, public, mandatory=True)\n-> RelationalClaimOp extraction + communication_goals
    discussion --> team_proposal : Sequential, modality="action" (active leader)\n-> Conditioned ActionLikelihoodOp + FragileRoleSurvivalSpec
    team_proposal --> team_vote : Simultaneous, modality="action" (all seats)\n-> Conditioned ActionLikelihoodOp + FragileRoleSurvivalSpec
    team_vote --> discussion : Rejected (< 5 rejections; leader gavel rotates)
    team_vote --> quest_vote : Approved (or 5th-proposal hammer rule)
    quest_vote --> discussion : Match continues (< 3 successes & < 3 failures)
    quest_vote --> assassination : 3rd Quest Success! (Sequential: Assassin shoots)\n-> terminal_utility = p_merlin + SubsetZeroGuard
    quest_vote --> [*] : 3rd Quest Failure! (Spies win immediately)
    assassination --> [*] : Terminal candidate (Hit Merlin = Spies win; Miss = Resistance wins)
```

1. **Stage 1 — `discussion` (`sequential`, `modality="communication"`, `ChannelSpec(channel_id="discussion", scope="public", mandatory=True)`)**:
   - `env.communication_goals(actor, stage, belief_view=...)` synthesizes typed `GoalOption`s (`accuse_<suspect>`, `vouch_<ally>`, `coordinate_team_evidence`) carrying **`implied_claims`** (`RelationalClaimOp`s) and **`fragile_labels=("Merlin",)`**—so `CrediblePersuasionFramer` runs `preview_utterance` (Chapter 4.2) before drafting a single word, steering Merlin away from exposing Round-1 accusations while rewarding Servant decoys!
   - `AvalonEnvPlugin.sanitizer_for` supplies `AvalonDraftSanitizer(num_players, team_size)`, deterministically stripping banned role cards or illegal roster sizes before broadcast.
   - Inside `_apply_discussion`, `AvalonEnvPlugin._extract_discussion_claims` runs `extract_relational_stances` strictly on the **sanitized** public text and emits role-symmetric **`RelationalClaimOp`**s (`target_labels = EVIL_LABELS` for `accuse`/`exclude`, `GOOD_LABELS` for `vouch`/`include`; mild `informed_likelihoods`: `Merlin: (1.25, 0.80)`, `EVIL_LABELS: (0.85, 1.15)`, all other roles in `uninformed_speaker_labels`) so every seat updates beliefs with credibility weighting and echo discounting!
2. **Stage 2 — `team_proposal` (`sequential`, `modality="action"`, active leader)**:
   Each $\binom{n}{m}$ team proposal `propose:i,j,...` is an `ActionCandidate` carrying:
   - **World-conditioned `signaling_preview`** (`_conditioned_action_likelihoods`): `condition_entities` = other team members, `condition_labels = EVIL_LABELS`, `conditioned_label_likelihoods = {0: clean_table, 1: tainted_table}`:
     - Uninformed roles (`Servant`, `Percival`, `Oberon`) hold identical public likelihoods across $k \in \{0, 1\}$.
     - **Merlin** conditions strongly on hidden team taint: `(0.68 / 0.18)` if `self_included` else `(0.58 / 0.08)`!
     - **Informed Evil** (`EVIL_LABELS - {"Oberon"}`) conditions on partner inclusion: `(0.58 / 0.55)` if `self_included` else `(0.22 / 0.62)`.
     Because this exact conditioned `ActionLikelihoodOp` is emitted both on `signaling_preview` and on `_apply_proposal`, proposing or avoiding a tainted team immediately updates `projected:informed_evil` on Round 1 **and** enables retroactive joint-world inference after later quests reveal who was Evil!
   - **`FragileRoleSurvivalSpec`** (`_good_fragile_survival`): Attached to both `"approved"` and `"rejected"` branches for **Good actors only** (`None` for Evil) with progress-scaled weight: **`0.15`** at 0 Good successes, **`0.35`** at 1, and **`0.85`** at $\ge 2$ (match point), producing Merlin camouflage and Servant decoy cover automatically!
   - `commitment_effects`: `include` for proposed teammates and `exclude` for omitted seats.
   - `outcome_branches`: `"approved"` with `SubsetThresholdLeafSpec` and `"rejected"` with `PointLeafSpec`; if an Evil actor knows the team has zero Evil at match point (`good_successes == 2`), `"approved"` sets **`terminal=True, terminal_utility=-0.05`** and the candidate carries `catastrophic=True` and `SubsetZeroGuard(entities=team, target_labels=EVIL_LABELS)`.
3. **Stage 3 — `team_vote` (`simultaneous`, `modality="action"`, all seats)**:
   Every seat chooses `approve` or `reject`, carrying world-conditioned `ActionLikelihoodOp`s (`Merlin` approve `(0.85 / 0.18)` if `self_included` else `(0.78 / 0.10)`; `informed_evil` `(0.76 / 0.78)` if `self_included` else `(0.24 / 0.78)`, shrunk toward `0.5` by `0.5 + 0.35*(p - 0.5)` on forced hammer rounds), `FragileRoleSurvivalSpec` for Good seats, `SubsetThresholdLeafSpec` branches, and `CommitmentEffectSpec(predicate="support", polarity="affirm"|"deny", target_ids=(member,))`.
4. **Stage 4 — `quest_vote` (`simultaneous`, `modality="action"`, approved team members)**:
   Resistance seats have one legal action (`pass`); Spies on the team have `("pass", "fail")`, with `QuotaCoordinationSpec(active_count=required_failures, eligible_actors=team, active_action="fail", passive_action="pass")` where `eligible_actors` is strictly the **public** quest roster `team` (and `pass` is marked catastrophic for Evil at `good_successes == 2` when `informed_evil_on_team <= required_failures`). When the shuffled quest cards reveal $k$ failures, `apply()` emits **both** a hard `SubsetConstraintOp(min_count=k)` and a soft binomial `SubsetCountLikelihoodOp(observed_count=k, event_rate=0.75)`—and `drive_match` scores both exact 8-role Brier and `CoarseLabelEnv` Side Brier!
5. **Stage 5 — `assassination` (`sequential`, `modality="action"`, Assassin seat)**:
   Every `target:seat_k` candidate reads `p_merlin = clamp01(belief_view.prob_subset_count((target,), ("Merlin",), min_count=1, space="focal"))` directly from the Assassin's live `BeliefView`, sets `terminal=True`, **`SubsetZeroGuard((target,), ("Merlin",))`** (pruning any seat proven $0\%$ likely to be Merlin), **`SubsetProbabilityTarget((target,), ("Merlin",), min_count=1)`**, and a single terminal `OutcomeBranchSpec(outcome="terminal", probability=1.0, terminal=True, terminal_utility=p_merlin, leaf=PointLeafSpec(value=0.0, confidence=0.5, terminal=True))`!

---

## 8.4 Declarative `EnvironmentPackage`, Disjoint Splits, Anchors, and Objectives

Everything `BenchmarkSuite` and the CLI need is declared cleanly in **`plugins/avalon/package.py`** (`PACKAGE = EnvironmentPackage(...)`, `default_group_space_mode="all"`):

### 1. Strictly Disjoint Role-Permutation Decks & Zero-Shot 7-Player Transfer
`plugins/avalon/presets.py` builds non-overlapping `train`, `val`, and `holdout` splits (plus the literature-compatible `crossplay15` deck):

| Dataset Split | `5p_standard` | `6p_percival_morgana` | `7p_oberon` | `7p_mordred` | Scientific Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train`** | 8 deals (16 games) | 4 deals (8 games) | **0** | **0** | Reflective evolution & meta-game training. |
| **`val`** | 4 deals (8 games) | 2 deals (4 games) | **0** | **0** | Validation & Deb-feasible Pareto selection. |
| **`holdout`** | 15 deals (30 games) | 10 deals (20 games) | **5 deals (10 games)** | **5 deals (10 games)** | Locked `sealed_report` test—including **zero-shot 7-player OOD transfer**! |

### 2. Self-Contained External Baseline Anchors & `_BinarySideBeliefView` (`plugins/avalon/opponents.py`)
All opponents implement `EpistemicParticipant` with **zero imports from `counterarc.runtime`**. Both `Naive` and `A0` now expose a read-only **`_BinarySideBeliefView`** (implementing `BeliefView` with exact Poisson-binomial DP `prob_subset_count`) so `drive_match`'s `CoarseLabelEnv` evaluator scores Side Brier apples-to-apples across `CounterArc`, `Naive`, and `A0`!
- **`naive` / `rule` (`NaiveAgentParticipant`)**: Wraps the vendored instance-isolated `NaiveRuleOpponent` and exposes `_BinarySideBeliefView` from `opponent.get_believed_sides()`.
- **`a0` / `flat` / `flat_llm` (`FlatTranscriptAgentParticipant`)**: Flat rolling transcript + private role header using the exact same `LLMClient`; refreshes `_cached_belief_view` via `get_believed_sides()` after `quest_outcome` events.
- **`shallow` / `gen0-shallow` & `random` / `gen0-random`**: Deterministic heuristic and seeded uniform-random league anchors (`psro_anchor_opponents = ("gen0-counterarc", "gen0-shallow", "gen0-random")`).
- **`counterarc` / `gen0` / `gen0-counterarc`**: Constructed lazily via `OpponentBuildContext.participant_factory`.

### 3. Five-Objective Pareto Vector & Three Plugin `DiagnosticRule`s
`extract_objectives(deal)` computes the five-dimensional Pareto vector over the faction-keyed `DealEvaluationResult`:

$$
\mathbf{f}_{\text{Avalon}}(\mathcal{G}) = \Bigl(\underbrace{\text{Resistance\_WR}}_{\text{Resistance win rate}}, \; \underbrace{\text{Spies\_WR}}_{\text{Spies win rate}}, \; \underbrace{\text{Assassin\_Acc}}_{\text{Terminal Merlin ID rate}}, \; \underbrace{\text{Calibration\_1\_minus\_Brier}}_{\text{1 - Brier role calibration}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{1st-try clean speech}}\Bigr),
$$

paired with **three** plugin **`DiagnosticRule`** callbacks fed directly to `EpistemicCritic`:
1. `avalon_clean_draft` $\to$ `persuasion_framer.md` (sanitization spikes),
2. `avalon_assassination` $\to$ `strategic_playbook.md` (missed terminal Merlin identifications), and
3. **`avalon_merlin_camouflage`** $\to$ `persuasion_framer.md`, `strategic_playbook.md`, and `frontier_policy.py` (severity `0.75`, firing whenever the opposing Assassin snipes Resistance's Merlin!).

---

## 8.5 End-to-End v2 CLI Workflows

Every workflow from Chapters 6 and 7 runs from the unified `counterarc` CLI (`src/counterarc/cli.py`):

```bash
# Paired duplicate cross-play (default --group-spaces all; supports --disable-claim-updates ablation)
counterarc crossplay --env avalon --opponent naive --presets 5p_standard --max-presets 2 --concurrency 2

# Multi-child stationary PSRO evolution with offline PARAMS tuning, validation split, and sealed report
counterarc evolve --env avalon --backend local --mode psro --presets train --val-presets val \
  --report-presets holdout --generations 4 --children-per-gen 2 --tune-params --cost-objective \
  --concurrency 4 --run-id exp_avalon

# Grouped .py-vs-.md Slot Shapley ablation against GEN0
counterarc ablate --env avalon --champion runs/exp_avalon/champion.json --baseline gen0 --presets holdout

# Dossier-guided, held-out debiased unilateral regret (ApproxNashConv)
counterarc exploit --env avalon --target runs/exp_avalon/champion.json --presets train \
  --eval-presets holdout --steps 4

# Enforce all 6 report integrity gates and emit Markdown tables
counterarc build-report runs/exp_avalon/result.json --output-md runs/exp_avalon/report.md

# Offline forensic archive inspection
counterarc inspect-archive --run runs/exp_avalon
```

---

## 8.6 Summary

Chapter 8 demonstrated CounterArc's complete stack operating on a multi-faction social-deduction benchmark:
- Asymmetric Night-0 visions—including Percival's ambiguous pair, Mordred's cloak, and Oberon's isolation—map cleanly onto universal scopes, `EpistemicSeed` pins, and **zero-leak partial `projected:informed_evil` adversary spaces** (`default_group_space_mode = "all"`).
- **World-conditioned `ActionLikelihoodOp`s** (Round-1 adversary gaze + retroactive inference), **`FragileRoleSurvivalSpec`** (Merlin camouflage & Servant decoy cover with weights `0.15 / 0.35 / 0.85`), discussion **`RelationalClaimOp` extraction**, direct **`terminal_utility = p_merlin`**, **`CoarseLabelEnv` Side Brier**, and `QuotaCoordinationSpec` drive the unmodified Layers 1–4 seamlessly.
- `plugins/avalon/package.py` packages splits, `_BinarySideBeliefView` anchors, five objectives, and three diagnostic rules cleanly for `BenchmarkSuite` and `counterarc build-report`.

Yet testing on *one* game leaves open whether these abstractions generalize across completely different game families—from cooperative semantic encryption to exact-Nash imperfect-information poker and $N$-player general-sum bilateral diplomacy. We prove that domain-generality in **Chapter 9**!

---

## Theoretical & Bibliographic Notes

- **Avalon as an AI Benchmark**: Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu (*"AvalonBench: Evaluating LLMs Playing the Game of Avalon"*, NeurIPS Workshop, arXiv:2310.05036, 2023) and Light et al. (*"Strategist: Self-improvement of LLM Decision Making via Bi-Level Tree Search"*, *ICLR*, arXiv:2408.10635, 2025) established *The Resistance: Avalon* as a premier benchmark for multi-agent deception, deduction, and search; CounterArc's vendored engine and `NaiveRuleOpponent` adapt `jonathanmli/Avalon-LLM` into an instance-isolated `EpisodeEnv`.
- **Deductive & Bayesian Play in Resistance Games**: Serrino et al. (*"Finding Friend and Foe in Multi-Agent Games" / DeepRole*, *AAAI*, 2019) combined CFR lookahead with explicit joint belief distributions over the 60 role assignments of 5-player Avalon—the game-theoretic cousin of CounterArc's `ConstraintSpace` representation.

---

## Exercises

1. **Analytical (Counting Worlds & Partial Projections Under Mordred)**:
   - *(a)* In `5p_standard`, verify that `public_space` begins with $|\Omega| = 60$ worlds, and count the surviving worlds at Step 0 in a Loyal Servant's, the Assassin's, and Merlin's `focal_space`.
   - *(b)* In `7p_mordred`, explain how `AvalonEnvPlugin.group_space_specs` builds `projected:informed_evil` for Merlin so that `Mordred` has the exact same prior marginal as every unpinned Good seat—verifying zero information leakage.
2. **Conceptual (Progress-Scaled `FragileRoleSurvivalSpec` Weights)**: Why does `_good_fragile_survival()` scale `FragileRoleSurvivalSpec.weight` from `0.15` (0 Good successes) $\to$ `0.35` (1 success) $\to$ `0.85` ($\ge 2$ successes, match point) instead of keeping a constant `0.85` from Turn 1?
3. **Conceptual (Why `QuotaCoordinationSpec.eligible_actors` Must Be the Public Team)**: Trace how `SymmetryCoordinator.coordination_group(team)` safely recovers the exact informed-Spy subset while returning `None` for Resistance and Oberon.

---

## Implementation Pointers

- Avalon `EpisodeEnv` & `CoarseLabelEnv` adapter, Night-0 pinning, partial projections, conditioned likelihoods, `FragileRoleSurvivalSpec`, and `RelationalClaimOp` extraction: [`src/counterarc/plugins/avalon/plugin.py`](../../src/counterarc/plugins/avalon/plugin.py)
- Declarative `EnvironmentPackage` (`PACKAGE`), objectives, and `DiagnosticRule`s (`avalon_merlin_camouflage`): [`src/counterarc/plugins/avalon/package.py`](../../src/counterarc/plugins/avalon/package.py)
- Vendored instance-isolated Avalon state machine, presets, sanitizer, and `_BinarySideBeliefView` external anchors: [`src/counterarc/plugins/avalon/engine.py`](../../src/counterarc/plugins/avalon/engine.py), [`src/counterarc/plugins/avalon/presets.py`](../../src/counterarc/plugins/avalon/presets.py), [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py), [`src/counterarc/plugins/avalon/opponents.py`](../../src/counterarc/plugins/avalon/opponents.py)
- Avalon plugin, epistemic exposure/survival, zero-leak, and smoke test suites: [`tests/test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py), [`tests/test_epistemic_exposure_and_survival.py`](../../tests/test_epistemic_exposure_and_survival.py), [`tests/test_avalon_vendored_engine.py`](../../tests/test_avalon_vendored_engine.py), [`tests/test_avalon_evolution_smoke.py`](../../tests/test_avalon_evolution_smoke.py)

> **Empirical Atlas**: See [Chapter 11](../benchmarks/avalon/ch11_avalon_benchmark_atlas_and_metrics.md) for the Avalon metric guide and gated v2 (`schema_version: 2`, `sealed_report`) baseline record.

---

**Previous**: [Chapter 7 — Epistemic Post-Mortems, Zero-Token Optimization, and Reflective Harness Evolution](ch07_epistemic_critics_and_harness_evolution.md) | **Next**: [Chapter 9 — Case Study: Decrypto and Multi-Domain Plugin Architecture](ch09_case_study_decrypto_plugin.md)
