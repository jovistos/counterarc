# Chapter 8: Case Study — The Avalon Imperfect-Information Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why *The Resistance: Avalon* simultaneously stresses every epistemic, game-theoretic, and communicative layer built in Chapters 1–7.
> 2. Trace how Avalon maps onto CounterArc's **`EpisodeEnv`** (`team_zero_sum` topology with factions `("resistance", "spies")`, mandatory public `discussion` `ChannelSpec`, Night-0 `chain`/`group` scopes, and `EpistemicSeed` pins).
> 3. Follow a complete round of Avalon across all five stages, seeing how typed `ActionCandidate` lookahead (`ActionLikelihoodOp`, `SubsetThresholdLeafSpec`, `SubsetZeroGuard`, `SubsetProbabilityTarget`, `QuotaCoordinationSpec`, `CommitmentEffectSpec`) and typed `ObservationEvent.epistemic_ops` (`SubsetConstraintOp`, `SubsetCountLikelihoodOp`) drive the unmodified core runtime.
> 4. Explain how `plugins/avalon/package.py` exposes Avalon declaratively as an **`EnvironmentPackage`**, covering disjoint `train`/`val`/`holdout` splits (including unseen 7-player transfer), external anchors, diagnostic rules, and the five-objective Pareto vector.

*Welcome to **Part III** of the textbook! Over the past seven chapters, we built an entire 5-layer epistemic reasoning and evolutionary stack under strict static invariants: **zero domain vocabulary in the core, zero `getattr` tunnels, and zero binary `good`/`evil` assumptions outside Avalon**. Now it is time to plug real multi-agent worlds into `EpisodeEnv` and `EnvironmentPackage` and watch every abstract equation come alive! We begin with CounterArc's first benchmark package—**The Resistance: Avalon**.*

---

## 8.1 Why Avalon Is a Canonical Crucible for Epistemic Reasoning

If you wanted to design a single game to stress-test multi-agent epistemic reasoning, you could hardly do better than *The Resistance: Avalon* (Don Eskridge, 2012; popularized as an LLM benchmark in *AvalonBench*, Light et al., 2023).

A Loyal majority (**Resistance**) must complete **3 out of 5 quests** while an infiltrated Saboteur minority (**Spies**) tries either to sabotage **3 quests** *or*—even if Resistance completes 3 quests!—to win at the final second by having the **Assassin** correctly identify **Merlin** (Resistance's secretly informed seer). Those rules create a four-way vice grip exercising Chapters 1 through 4 simultaneously:

1. **Multi-Layered Epistemic Asymmetry (Chapters 1–2)**: Loyal Servants see nothing; informed Spies share common knowledge of one another (except the isolated **Oberon**!); **Merlin** privately sees Spies (except the cloaked **Mordred**!); and **Percival** sees two candidates `{Merlin, Morgana}` without knowing which is the true seer and which is the Spy impostor!
2. **Interleaved Sequential and Simultaneous Stages (Chapters 1 & 3)**: Open table `discussion`, `team_proposal`, and terminal `assassination` are **sequential**; `team_vote` ballots and secret `quest_vote` cards are **simultaneous**.
3. **Silent Sabotage Anti-Coordination (Chapter 3)**: Whenever two informed Spies land together on a 1-fail quest, playing `fail` simultaneously burns both covers, while playing `pass` simultaneously hands Resistance a free quest.
4. **The Ultimate Persuasion & Discourse Paradox (Chapter 4)**: Merlin *must* steer uninformed Resistance teammates away from Spies—yet if Merlin's assertiveness or vote patterns outrun what `public_space` can justify, the Assassin tracks that exposure straight to a terminal assassination victory!

CounterArc vendors an **instance-isolated** Avalon state machine (`plugins/avalon/engine.py`, adapted from `jonathanmli/Avalon-LLM` with zero shared global state) behind `AvalonEnvPlugin`, declaring a `GameTopology` with `payoff_kind="team_zero_sum"`, `factions=("resistance", "spies")`, `utility_unit="win_share"`, `baseline_utility=0.5`, and `raw_utility_bounds=(0.0, 1.0)`.

---

## 8.2 Translating Night-0 Visibility Into Universal Scopes and `EpistemicSeed` Pins

CounterArc supports four progressively richer Avalon configurations, scaling from 5-player core deduction up to 7-player hidden-cloak and blind-ally variants:

| Variant | Seats | Exact Role Deck | Quest Team Sizes | Required Fails | Key Epistemic Twist |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **`5p_standard`** | 5 | 1 Merlin, 2 Servants vs. 1 Assassin, 1 Minion | $(2, 3, 2, 3, 3)$ | $(1, 1, 1, 1, 1)$ | Canonical 60-world deduction + Merlin cover game. |
| **`6p_percival_morgana`** | 6 | 1 Merlin, 1 Percival, 2 Servants vs. 1 Assassin, 1 Morgana | $(2, 3, 4, 3, 4)$ | $(1, 1, 1, 1, 1)$ | Percival must disambiguate `{Merlin, Morgana}` from behavior! |
| **`7p_mordred`** | 7 | 1 Merlin, 1 Percival, 2 Servants vs. 1 Assassin, 1 Morgana, 1 Mordred | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ | **Mordred** is invisible to Merlin; Quest 4 requires **2 fails**! |
| **`7p_oberon`** | 7 | 1 Merlin, 3 Servants vs. 1 Assassin, 1 Minion, 1 Oberon | $(2, 3, 3, 4, 4)$ | $(1, 1, 1, 2, 1)$ | **Oberon** is Evil, visible to Merlin, *but excluded from the Spy group*! |

Watch how `AvalonEnvPlugin.initial_observations()` and `epistemic_seed(seat_id)` translate every nuance of Avalon's Night Phase at Step 0 using only Chapter 1's universal scopes and `ConstraintSpace` pins:

1. **Common-Knowledge Public Prior (`EpistemicSeed.public_space`)**: Initialized over all valid permutations of the variant's role multiset (`ConstraintSpace.from_label_counts`, e.g., $|\Omega| = 60$ equally likely worlds in `5p_standard`), with **zero** Night-0 pins.
2. **Own Role Card (`scope="chain", chain=(seat,)`)**: Every seat learns its own dealt role and pins its own column in `EpistemicSeed.focal_space`.
3. **Informed Spy Coalition (`scope="group", group_members=informed_evil`)**: Every Spy *except Oberon* receives a single shared `group` event naming `informed_evil`. Two things happen automatically inside the unmodified core runtime:
   - Each informed Spy's `focal_space` pins the coalition seats to informed-Spy roles.
   - `SymmetryCoordinator` (Chapter 3) detects the `scope="group"` membership via `active_groups()` and activates collision-free SHA-256 quota rotation on quests—while **Oberon** and **Resistance** seats, absent from `group_members`, automatically receive `None` from `coordination_group()`!
4. **Merlin's Asymmetric Vision (`scope="chain", chain=(merlin_seat,)`)**: Delivered strictly via `chain` (because Spies do *not* see Merlin seeing them!). In Merlin's `focal_space`, visible Spies (Assassin, Minion, Morgana, Oberon) are pinned to Spy labels, while in `7p_mordred`, **Mordred** stays unpinned alongside Servants—forcing even Merlin to use Bayesian $L_0/L_1/L_2$ filtering to spot Mordred!
5. **Percival's Ambiguous Pair (`scope="chain", chain=(percival_seat,)`)**: Pins the two candidate seats $\{s_a, s_b\}$ to `("Merlin", "Morgana")` and excludes both labels from all other seats—leaving the vital 50–50 disambiguation to behavioral inference!
6. **Opt-In Subgroup & Cloak-Gated Adversary Spaces (`group_space_specs`, `--group-spaces {off,own,all}`)**:
   - **`group:informed_evil` (`kind="own"`, `role="ally_audience"`)**: For informed Spies, tracks the coalition's shared role space without each Spy's private `chain` pin (e.g., the 6-way `Assassin`/`Morgana`/`Mordred` symmetry in `7p_mordred`).
   - **`projected:informed_evil` (`kind="projected"`, `role="adversary_observer"`, `blend_weight=0.5`)**: Emitted for Merlin **if and only if neither `Mordred` nor `Oberon` is in the deck** (`5p_standard` and `6p_percival_morgana`), where Merlin's Night-0 vision logically determines `informed_evil` with certainty. Whenever `Mordred` or `Oberon` is present, zero projected spaces are emitted so Merlin never acts on a mis-specified model of the Assassin's beliefs.

---

## 8.3 A Round in the Life of Five Seats: Typed IR in Motion

Let us trace **one complete round** of Avalon across its five universal stages and see the exact CounterArc typed IR flowing across `EpisodeEnv`:

```mermaid
stateDiagram-v2
    [*] --> discussion : Sequential, modality="communication"\nChannelSpec(channel_id="discussion", scope="public", mandatory=True)
    discussion --> team_proposal : Sequential, modality="action" (active leader)
    team_proposal --> team_vote : Simultaneous, modality="action" (all seats)
    team_vote --> discussion : Rejected (< 5 rejections; leader gavel rotates)
    team_vote --> quest_vote : Approved (or 5th-proposal hammer rule)
    quest_vote --> discussion : Match continues (< 3 successes & < 3 failures)
    quest_vote --> assassination : 3rd Quest Success! (Sequential: Assassin shoots)
    quest_vote --> [*] : 3rd Quest Failure! (Spies win immediately)
    assassination --> [*] : Terminal candidate (Hit Merlin = Spies win; Miss = Resistance wins)
```

1. **Stage 1 — `discussion` (`sequential`, `modality="communication"`, `ChannelSpec(channel_id="discussion", scope="public", mandatory=True)`)**:
   Each seat speaks in turn order. Because the channel is open and mandatory, both `discourse_policy.py` and `persuasion_framer.md` are active. `CrediblePersuasionFramer` computes Merlin's `focal_audience_divergence` and asks `discourse_policy.py` for a `DiscoursePosture` (damping assertiveness and commitment budget when private certainty outruns `public_space`). `AvalonEnvPlugin.sanitizer_for` supplies `AvalonDraftSanitizer(num_players, team_size)`, deterministically stripping banned role cards or illegal roster sizes before broadcast while logging `verification_sanitizations`.
2. **Stage 2 — `team_proposal` (`sequential`, `modality="action"`, active leader)**:
   `drive_match` injects the leader's live read-only `BeliefView` into `legal_actions(actor, stage, belief_view=...)`. Each $\binom{n}{m}$ team proposal `propose:i,j,...` is an `ActionCandidate` carrying:
   - `signaling_preview`: typed `ActionLikelihoodOp` (public taint-aware role likelihoods, `exposure_labels` = Spy roles $\cup$ `{"Merlin"}`, and `domain_context`),
   - `commitment_effects`: `include` for every proposed teammate and `exclude` for every omitted seat (powering both self-contradiction lookahead in Chapter 3 and incoming opponent breach detection in Chapter 2!),
   - `outcome_branches`: an `approved` branch with **`SubsetThresholdLeafSpec`** (evaluated live against `focal_space` using `required_failures` and match-point-aware `activation_rate`) and a `rejected` branch with `PointLeafSpec`, and
   - `catastrophic_guard`: **`SubsetZeroGuard`** for Spies at match point (`good_successes == 2`) so Spies never propose a provably zero-Spy team that hands Resistance an instant 3rd quest!
3. **Stage 3 — `team_vote` (`simultaneous`, `modality="action"`, all seats)**:
   Every seat chooses `approve` or `reject`, carrying `ActionLikelihoodOp(approval=...)`, `SubsetThresholdLeafSpec` outcome branches, and `CommitmentEffectSpec(predicate="support", polarity="affirm"|"deny", target_ids=(member,))`. When `apply()` resolves ballots, the emitted `ObservationEvent.epistemic_ops` contains one `ActionLikelihoodOp` per seat—simultaneously updating $P_{\text{pub}}$, $P_{\text{foc}}$, $w_j$, $\alpha_j$, and P1 opponent commitment-breach counters across every seat!
4. **Stage 4 — `quest_vote` (`simultaneous`, `modality="action"`, approved team members)**:
   Resistance seats have one legal action (`pass`); Spies on the team have `("pass", "fail")`, with `QuotaCoordinationSpec(active_count=required_failures, eligible_actors=team, active_action="fail", passive_action="pass")`. Notice the epistemic hygiene: **`eligible_actors` is strictly the public quest roster `team`**—the plugin never leaks which teammates are secretly Spies! Inside each seat's runtime, `SymmetryCoordinator.coordination_group(team)` intersects `team` with `active_groups()`, so informed Spies break symmetry cleanly with zero double-fails while Resistance and Oberon receive no directive! When the shuffled quest cards reveal $k$ failures, `apply()` emits **both** a hard **`SubsetConstraintOp`** (`min_count=k`) and a soft binomial **`SubsetCountLikelihoodOp`** (`observed_count=k`, `event_rate=0.75`)—and `drive_match`'s `CalibrationEvaluator` scores every seat's updated `BeliefView` against `env.ground_truth_labels()` (`seat_roles()`).
5. **Stage 5 — `assassination` (`sequential`, `modality="action"`, Assassin seat)**:
   The stage itself sets `terminal=False` (so `drive_match` calls `apply()` to adjudicate the shot), while every `target:seat_k` candidate carries `terminal=True` (clamping $V_{\text{cont}} = 0$), **`SubsetZeroGuard(entities=(target,), target_labels=("Merlin",))`** (unconditionally pruning any seat proven $0\%$ likely to be Merlin, such as the Assassin's own Spy teammate!), and **`SubsetProbabilityTarget(entities=(target,), target_labels=("Merlin",), min_count=1)`** (giving exact credal signal bounds over Merlin probability).

---

## 8.4 Declarative `EnvironmentPackage`, Disjoint Splits, Anchors, and Objectives

In CounterArc, everything `BenchmarkSuite` and the CLI need is declared cleanly in **`plugins/avalon/package.py`** (`PACKAGE = EnvironmentPackage(...)`):

### 1. Strictly Disjoint Role-Permutation Decks & Zero-Shot 7-Player Transfer
`plugins/avalon/presets.py` builds non-overlapping `train`, `val`, and `holdout` splits (plus the literature-compatible `crossplay15` deck and on-demand variant generators):

| Dataset Split | `5p_standard` | `6p_percival_morgana` | `7p_oberon` | `7p_mordred` | Scientific Purpose |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`train`** | 8 deals (16 games) | 4 deals (8 games) | **0** | **0** | Reflective evolution & meta-game training. |
| **`val`** | 4 deals (8 games) | 2 deals (4 games) | **0** | **0** | Validation & Pareto selection. |
| **`holdout`** | 15 deals (30 games) | 10 deals (20 games) | **5 deals (10 games)** | **5 deals (10 games)** | Locked test—including **zero-shot 7-player OOD transfer**! |

### 2. Self-Contained External Baseline Anchors (`plugins/avalon/opponents.py`)
All opponents implement `EpistemicParticipant` (via `BaseParticipantMixin`) with **zero imports from `counterarc.runtime`**:
- **`naive` / `rule` (`NaiveAgentParticipant`)**: Wraps the vendored instance-isolated `NaiveRuleOpponent` (combinatorial Servant/Percival/Oberon world elimination via `observe_mission` on `quest_outcome`, Merlin exclusions, coordinated Spy play).
- **`a0` / `flat` / `flat_llm` (`FlatTranscriptAgentParticipant`)**: Flat rolling 80-line public transcript + private role header using the exact same `LLMClient` as `CounterArcAgent`.
- **`shallow` / `gen0-shallow` & `random` / `gen0-random`**: Deterministic heuristic and seeded uniform-random league anchors (`psro_anchor_opponents = ("gen0-counterarc", "gen0-shallow", "gen0-random")`).
- **`counterarc` / `gen0` / `gen0-counterarc`**: Constructed lazily through `OpponentBuildContext.participant_factory` so the plugin never imports `counterarc.runtime`!

### 3. Five-Objective Pareto Vector & Plugin `DiagnosticRule`s
`extract_objectives(deal)` computes the five-dimensional Pareto vector over the faction-keyed `DealEvaluationResult`:

$$
\mathbf{f}_{\text{Avalon}}(\mathcal{G}) = \Bigl(\underbrace{\text{Resistance\_WR}}_{\text{Resistance win rate}}, \; \underbrace{\text{Spies\_WR}}_{\text{Spies win rate}}, \; \underbrace{\text{Assassin\_Acc}}_{\text{Terminal Merlin ID rate}}, \; \underbrace{\text{Calibration\_1\_minus\_Brier}}_{\text{1 - Brier role calibration}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{1st-try leak-free speech}}\Bigr),
$$

paired with two plugin **`DiagnosticRule`** callbacks fed directly to `EpistemicCritic`: `avalon_clean_draft` (routing sanitization spikes to `persuasion_framer.md`) and `avalon_assassination` (routing missed terminal Merlin identifications to `strategic_playbook.md`).

---

## 8.5 End-to-End CLI Workflows

Every workflow from Chapters 6 and 7 runs from the unified `counterarc` CLI (`src/counterarc/cli.py`):

```bash
# Paired duplicate cross-play (supports --concurrency N and --group-spaces {off,own,all})
counterarc crossplay --env avalon --opponent naive --presets 5p_standard --max-presets 2 --concurrency 2

# 6-slot reflective evolution (crossplay or psro; local or gepa backend)
counterarc evolve --env avalon --backend local --mode psro --presets train --generations 2 --run-id exp_avalon

# Bounded best-response unilateral regret (ApproxNashConv)
counterarc exploit --env avalon --target runs/exp_avalon/champion.json --presets val --steps 2

# Offline forensic archive inspection
counterarc inspect-archive --run runs/exp_avalon
```

---

## 8.6 Summary

Chapter 8 demonstrated CounterArc's complete stack operating on a multi-faction social-deduction benchmark:
- Asymmetric Night-0 visions—including Percival's ambiguous pair, Mordred's cloak, and Oberon's isolation—map cleanly onto universal `public`/`group`/`chain` scopes, `EpistemicSeed` pins, and cloak-gated `GroupSpaceSpec`s with zero Avalon vocabulary in Layers 1–4.
- Typed `ActionCandidate` lookahead (`SubsetThresholdLeafSpec`, `SubsetZeroGuard`, `QuotaCoordinationSpec` over the public quest roster, `CommitmentEffectSpec`) and typed `epistemic_ops` (`ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`) drive beliefs, P1 breach detection, silent coordination, and `discourse_policy.py` posture seamlessly.
- `plugins/avalon/package.py` replaces 750+ lines of boilerplate runner code with one declarative `EnvironmentPackage`.

Yet testing on *one* game leaves open whether these abstractions generalize beyond social deduction. We put that claim to the test in **Chapter 9: Decrypto**—and synthesize across all four built-in CounterArc environments!

---

## Theoretical & Bibliographic Notes

- **Avalon as an AI Benchmark**: Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu (*"AvalonBench: Evaluating LLMs Playing the Game of Avalon"*, NeurIPS Workshop, arXiv:2310.05036, 2023) and Light et al. (*"Strategist: Self-improvement of LLM Decision Making via Bi-Level Tree Search"*, *ICLR*, arXiv:2408.10635, 2025) established *The Resistance: Avalon* as a premier benchmark for multi-agent deception, deduction, and search; CounterArc's vendored engine and `NaiveRuleOpponent` adapt `jonathanmli/Avalon-LLM` into an instance-isolated `EpisodeEnv`.
- **Deductive & Bayesian Play in Resistance Games**: Serrino et al. (*"Finding Friend and Foe in Multi-Agent Games" / DeepRole*, *AAAI*, 2019) combined CFR lookahead with explicit joint belief distributions over the 60 role assignments of 5-player Avalon—the game-theoretic cousin of CounterArc's `ConstraintSpace` representation.

---

## Exercises

1. **Analytical (Counting Worlds Across Night-0 Pins)**: In `5p_standard` (1 Merlin, 2 identical Servants, 1 Assassin, 1 Minion across 5 seats), verify combinatorially that `public_space` begins with $|\Omega| = \frac{5!}{1!\,2!\,1!\,1!} = 60$ distinct worlds. How many worlds survive with non-zero probability at Step 0 inside:
   - *(a)* a Loyal Servant's `focal_space`?
   - *(b)* the Assassin's `focal_space` (remembering `scope="group"` pins the two Spy seats and own card pins Assassin)?
   - *(c)* Merlin's `focal_space` (remembering Merlin sees which two seats are Spies, *but* does not initially know which holds Assassin vs. Minion)?
2. **Conceptual (Why `QuotaCoordinationSpec.eligible_actors` Must Be the Public Team)**: In `AvalonEnvPlugin._quest_vote_candidate`, `eligible_actors` is set to the full public quest `team` rather than only the Spy subset of `team`. Explain why exposing the Spy subset on `ActionCandidate.coordination` would violate epistemic isolation—and trace step-by-step how `SymmetryCoordinator.coordination_group(team)` safely recovers the exact informed-Spy subset while returning `None` for Resistance and Oberon.
3. **Design (Declarative Packaging)**: Inspect `plugins/avalon/package.py`. Why does `_build_counterarc` build a `CounterArcAgent` via `context.participant_factory` instead of importing `CounterArcAgent` directly from `counterarc.runtime.agent`? Which automated test in `tests/test_architecture_isolation.py` enforces this rule?

---

## Implementation Pointers

- Avalon `EpisodeEnv` adapter, Night-0 pinning, and typed epistemic IR construction: [`src/counterarc/plugins/avalon/plugin.py`](../../src/counterarc/plugins/avalon/plugin.py)
- Declarative `EnvironmentPackage` (`PACKAGE`), objectives, and `DiagnosticRule`s: [`src/counterarc/plugins/avalon/package.py`](../../src/counterarc/plugins/avalon/package.py)
- Vendored instance-isolated Avalon state machine: [`src/counterarc/plugins/avalon/engine.py`](../../src/counterarc/plugins/avalon/engine.py)
- Deterministic variant permutation decks and disjoint splits: [`src/counterarc/plugins/avalon/presets.py`](../../src/counterarc/plugins/avalon/presets.py)
- Deterministic Avalon draft sanitizer: [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py)
- Self-contained external anchors (`Naive`, `A0`, `Shallow`, `Random`): [`src/counterarc/plugins/avalon/opponents.py`](../../src/counterarc/plugins/avalon/opponents.py)
- Avalon plugin, zero-leak, and smoke test suites: [`tests/test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py), [`tests/test_avalon_vendored_engine.py`](../../tests/test_avalon_vendored_engine.py), [`tests/test_avalon_evolution_smoke.py`](../../tests/test_avalon_evolution_smoke.py)

> **v2 Release Note (`counterarc 0.2.0` / `canonarc 0.4.0`)**: Avalon now runs on the frozen 6-slot `GEN0` schema with explicit `PARAMS`/`PARAM_BOUNDS`, `terminal_utility` leaf separation, `BeliefSpace` protocol seams, `World.ephemeral()` structural sharing, `C1` `tracker.fork()`, Tier-A/Tier-B anti-cipher checks, and `schema_version: 2` report provenance. Legacy pre-v2 run artifacts are quarantined under `runs/legacy_v1/`. See [Chapter 11](../benchmarks/ch11_avalon_benchmark_atlas_and_metrics.md) for the gated v2 baseline record.

---

**Previous**: [Chapter 7 — Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution](ch07_epistemic_critics_and_harness_evolution.md) | **Next**: [Chapter 9 — Case Study: The Decrypto Theory-of-Mind and Codebreaking Benchmark](ch09_case_study_decrypto_plugin.md)
