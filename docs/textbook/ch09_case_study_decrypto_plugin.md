# Chapter 9: Case Study — Decrypto and Multi-Domain Plugin Architecture (Leduc Hold'em & Welfare Diplomacy)

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why **Decrypto** serves as a decisive out-of-family validation of CounterArc's hexagonal domain-generality—mapping its `team_zero_sum` topology, `clue_broadcast` channel, 12-world pragmatic style `ConstraintSpace`, three-tier `group:encoder|decoder` & `group:interceptor` belief lattice, POV-strict Interceptor invariance, and exact internal 24-code multi-class Brier calibration onto `EpisodeEnv`.
> 2. Trace **Leduc Hold'em Poker** (`plugins/leduc/`): `zero_sum` `bb` topology, 30-world hole-card space with flop card-removal `SubsetConstraintOp`, 3-rank equivalence calibration, catastrophic free-fold guard, optional `table_talk` channel gating, exact tabular **`CFR+`** Nash oracle, and exact **288-infoset prefix-tree `NashConv` (`counterarc nash-conv`)** powered by `CounterArcAgent.fork()`.
> 3. Trace **Welfare Mini-Diplomacy** (`plugins/welfare_diplomacy/`): `general_sum` $N$-power topology (`welfare_points`, `root_nash_welfare`), vendored `pydip` DATC + Welfare voluntary disbanding, bilateral `press:<A>-<B>` + public `summit` channels, **`MarkovTransitionOp`** latent-stance drift, bilateral-vs-summit cross-channel hypocrisy detection, and dual-boundary sanitization.
> 4. Synthesize side-by-side how the exact same unmodified Layers 1–4 generalize across **all four** built-in CounterArc `EnvironmentPackage`s with zero core code changes.

*In Chapter 8, we watched CounterArc play *Avalon*—a world of hidden loyalties, night visions, committee votes, and terminal assassinations. If we stopped there, a fair scientific question would linger: **"Is CounterArc truly a general epistemic reasoning architecture, or is it secretly a social-deduction engine wearing generic type names?"***

*This chapter answers that question decisively by crossing into **three completely different strategic game families**—all running on the exact same unmodified Layers 1–4: cooperative pragmatic encryption in **Decrypto** (Sections 9.1–9.4), exact-Nash imperfect-information betting in **Leduc Hold'em Poker** (Section 9.5), and $N$-player general-sum bilateral negotiation in **Welfare Mini-Diplomacy** (Section 9.6)—before synthesizing all four built-in `EnvironmentPackage`s side-by-side (Section 9.7).*

---

## 9.1 Validating Domain-Generality: From Hidden Loyalties to Pragmatic Encryption (Decrypto)

Adapted from the official `facebookresearch/decrypto` engine and 680-word bank (Lupu, Willi, and Foerster, 2025), **Decrypto** plays out the classic cryptographic game of **Alice, Bob, and Eve** purely in natural language:

- **Alice (`encoder`) and Bob (`decoder`)** form the cooperating **`encryptor`** faction. Behind a screen invisible to Eve, they share **four numbered secret keywords**—say $(k_1, k_2, k_3, k_4) = (\texttt{GLACIER}, \; \texttt{VIOLIN}, \; \texttt{PARLIAMENT}, \; \texttt{CACTUS})$.
- Each round, Alice draws a fresh, private **3-digit permutation code** $(d_1, d_2, d_3)$ from $\{1, 2, 3, 4\}$ (one of $4 \times 3 \times 2 = 24$ codes—e.g., `2-4-1`) and broadcasts **three concise natural-language clues** $(c_1, c_2, c_3)$ over the public `clue_broadcast` channel so **Bob (`decoder`)** recovers `(2, 4, 1)` (avoiding a **Miscommunication**) while **Eve (`interceptor`)** fails to guess it (avoiding an **Interception**).
- **The Ratcheting Trap**: After Bob and Eve guess simultaneously, **the true code is revealed publicly!** Eve accumulates every past clue per slot across up to 8 (or 10) rounds, turning lazy synonyms into immediate interceptions.
- **Victory Conditions**: **`interceptor`** wins upon **2 Interceptions** *or* **2 Miscommunications**; **`encryptor`** wins by surviving all $T$ rounds cleanly.

---

## 9.2 Mapping Decrypto to `EpisodeEnv`, Channels, and Style Belief Spaces

### 9.2.1 Topology, CRN Seed Preservation, and Initial Scopes
`DecryptoEnvPlugin` declares `GameTopology(payoff_kind="team_zero_sum", factions=("encryptor", "interceptor"), utility_unit="win_share", baseline_utility=0.5, raw_utility_bounds=(0.0, 1.0))` and preserves each preset's `seed` across duplicate-deal rotations (Common Random Numbers, CRN) so swapped candidate/opponent seatings face the exact same secret code sequence. At Step 0:

| Seat ID | Persona | Faction | Epistemic Partition (`initial_observations`) |
| :--- | :--- | :---: | :--- |
| **`encoder`** | Alice | `encryptor` | 1. **`scope="group"`** (`("encoder", "decoder")`): All 4 secret keywords (certifying common knowledge).<br>2. **`scope="chain"`** (`("encoder",)`): Active round's private 3-digit code. |
| **`decoder`** | Bob | `encryptor` | Shares the **`scope="group"`** 4-keyword codebook plus `scope="public"` events—physically isolated from `encoder`'s private `chain` round code before guessing! |
| **`interceptor`** | Eve | `interceptor` | Receives **exclusively `scope="public"`** match events (plus own role `chain`)—physically isolated from both keywords and round code! |

### 9.2.2 Two-Phase Round Cycle & Behavioral-Style `ConstraintSpace`

```mermaid
stateDiagram-v2
    [*] --> hint_transmission : Sequential, modality="communication"\nChannelSpec(clue_broadcast, public, mandatory=True)\nactor=encoder
    hint_transmission --> code_guess : Simultaneous, modality="action"\nactors=(decoder, interceptor)
    code_guess --> hint_transmission : Round resolved (< 2 interceptions, < 2 miscomms, turns left)
    code_guess --> [*] : 2nd Interception or 2nd Miscommunication (interceptor wins!)
    code_guess --> [*] : Survived max_turns cleanly (encryptor wins!)
```

1. **`hint_transmission`** (`encoder`): `env.communication_goals` exposes `transmit_disambiguating_clues` (`0.75 / 0.85`) and `obfuscate_from_interceptor` (`0.65 / 0.70`). Broadcasts pass through `VerifiedSpeechPipeline` and `DecryptoDraftSanitizer` (with deterministic `_synthetic_fallback_hints` if unparseable), emitting a `public_speech` `ActionLikelihoodOp(force_likelihood_update=True)` plus an optional `scope="group"` `team_clue_appraisal` event strictly to `("encoder", "decoder")` when `group_space_mode in {"own", "all"}`.
2. **`code_guess`** (`decoder` and `interceptor`): Simultaneously pick `guess:X-Y-Z` from remaining unseen 3-digit codes. `_code_distribution_for` computes POV-strict softmax posteriors (`score_code_distribution`, cosine similarity via optional `CachedEmbedder` or `lexical_similarity`, temperature modulated by tracked `encoder_direct`/`encoder_cryptic` marginals in `[0.05, 0.50]` from base `0.22` Decoder / `0.10` Interceptor), building `correct_guess` / `wrong_guess` `PointLeafSpec` branches.
3. **12-World Pragmatic Style Space & Internal 24-Code Calibration**: `ConstraintSpace` tracks the Cartesian product of behavioral styles (`encoder_direct/balanced/cryptic` $\times$ `decoder_literal/associative` $\times$ `interceptor_history/global` $= 12$ worlds), with opt-in `group:encoder|decoder` (`kind="own"`, `role="ally_audience"`) and `group:interceptor` (`kind="projected"`, `role="adversary_observer"`). Because styles are latent pragmatic models rather than deal cards, `ground_truth_labels()` returns `{}` while `_record_code_brier` computes the exact normalized **24-code multi-class Brier score** per round against the realized true code $c^{\ast}$:
   $$
   \text{Brier}_{\text{code}} = \frac{1}{2} \sum_{c \in \mathcal{C}_{\text{legal}}} \bigl(p(c) - \mathbb{I}[c = c^{\ast}]\bigr)^2 \in [0, 1].
   $$

---

## 9.3 Decrypto Safety Laws, Disjoint Vocabularies, and `EnvironmentPackage`

1. **POV-Strict Interceptor Invariance**: `decoder` scores clues against `[[keyword_d] + hint_history[d]]`; `interceptor` scores clues **strictly** against `[hint_history[d]]`. `tests/test_decrypto_plugin_and_zero_leak.py` proves mathematically that mutating all 4 secret keywords and the active code while holding public clue history fixed produces **bit-for-bit identical** `ActionCandidate` structures for `interceptor`.
2. **Deterministic Zero-Leak Sanitization (`DecryptoDraftSanitizer`)**: Strips meta-leak phrases and `d-d-d` digit codes, replaces any clue token matching or stemming onto a secret keyword with a turn-rotated safe clue, and renders natural prose via `render_safe_clues`.
3. **Disjoint Vocabularies, Anchors & Objectives (`plugins/decrypto/package.py`)**: Partitions the 680-word `WORDLIST` into strictly disjoint pools (`train`: 240 words / 8×`standard_8t`; `val`: 120 words / 4×`standard_8t`; `holdout`: 320 words / 12×`standard_8t` + 4×`extended_10t` endurance deals). Anchors include `naive`/`hungarian` (`scipy.optimize.linear_sum_assignment` + optional embedder), `a0`, `counterarc`/`gen0`, `shallow`, and `random` (`default_group_space_mode="off"`). Five objectives (`Encryptor_WR`, `Interceptor_WR`, `Decode_Acc`, `Calibration_1_minus_Brier`, `Clean_Draft_Rate`) feed a smooth stealth-aware scalar score ($0.30\,\text{Enc} + 0.25\,\text{Int} + 0.15\,(\text{Decode}\cdot\text{Stealth}) + 0.10\,\text{Surv} + 0.10\,\text{Cal} + 0.10\,\text{Clean}$).

---

## 9.4 Case Study: Leduc Hold'em Poker (`plugins/leduc/`) — Exact CFR+ and 288-Infoset `NashConv`

Avalon and Decrypto are both team zero-sum communication games scored in win share. What happens when we step into a **2-player strictly zero-sum continuous-payoff imperfect-information game** with **no mandatory communication**—and where exact game-theoretic exploitability (`NashConv`) is computable in closed form?

CounterArc vendors an instance-isolated `datamllab/rlcard` **Leduc Hold'em** engine (`plugins/leduc/engine.py`: 6-card deck `{SJ, HJ, SQ, HQ, SK, HK}`, actions `{call, raise, fold, check}`, `small_blind=1`, `big_blind=2`, `raise_amount=2` doubling to `4` in round 1, `allowed_raise_num=2`, payoffs in `BB/hand`) inside **`LeducEnvPlugin`**:

### 1. Topology, Silent-Deck Slot Gating, and Card-Removal Constraints
- **Topology**: `GameTopology(payoff_kind="zero_sum", factions=("player_0", "player_1"), utility_unit="bb", baseline_utility=0.5, raw_utility_bounds=(-13.0, 13.0))`.
- **Automatic Communication-Slot Gating**: Standard splits (`train`: 12, `val`: 6, `holdout`: 16 standard + 4 `deep_raises` with `allowed_raise_num=3`, `stratified_24`, `full_240`) set `table_talk=False`, so `PACKAGE.supports_communication(presets) == False` automatically gates off `discourse_policy.py` and `persuasion_framer.md` (evolving only the 4 silent slots!). Enabling the `table_talk` variant opens a sequential public `ChannelSpec("table_talk", scope="public")` guarded by `LeducDraftSanitizer` (blocking explicit card codes like `SK` / `"King of Spades"` and confession phrases) and activates all 6 slots automatically!
- **30-World Hole-Card Space & Card Removal**: `public_space` enumerates all $6 \times 5 = 30$ ordered distinct hole-card pairs `(c0, c1)`; each seat's `focal_space` pins its own dealt card (5 opponent cards). On round $0 \to 1$ (`public_card_reveal`), `apply()` emits a typed **`SubsetConstraintOp(entities=("player_0", "player_1"), target_labels=(pub_card,), min_count=0, max_count=0)`**, eliminating the revealed board card from all belief spaces (4 opponent cards)! Because suits are strategically equivalent in Leduc, `ground_truth_labels()` scores **3-rank equivalence classes** (`{SJ, HJ}`, `{SQ, HQ}`, `{SK, HK}`) so proper calibration never penalizes unobservable suit guesses.
- **POV Showdown Equity & Free-Fold Catastrophe**: `legal_actions` computes exact POV showdown equity (`pov_showdown_equity`), Bayesian raise fold-equity, and sunk-cost EV deltas normalized across `[-6 BB, +6 BB]`. Whenever `action == "fold"` while `"check"` is legal, `ActionCandidate.catastrophic = True` unconditionally blocks dominated free folds!

### 2. Exact Tabular `CFR+` Oracle and Prefix-Tree 288-Infoset `NashConv` (`cfr.py`, `nash_eval.py`)
Leduc Hold'em provides CounterArc with a **ground-truth game-theoretic ruler**:
- **`LeducCFRSolver` (`plugins/leduc/cfr.py`)**: Compiles the rank-independent betting tree across all 24 weighted chance deals `(sb, bb, pub)` (exact 6-card weights $8/120$ all-distinct, $4/120$ paired) and **288 canonical infosets** (`"{SB|BB}|{hole_rank}|{pub|_}|{r0}/{r1}"`), running alternating-updates **CFR+** (`R+ = max(0, R + delta_R)`, 10% burn-in linear strategy averaging, `0.002` trembling-hand exploration) to supply both the **`cfr`/`nash`** league anchor and **`exact_policy_nash_conv`** ($\text{NashConv} = \text{BR}_{\text{SB}} + \text{BR}_{\text{BB}}$ in `BB/hand`)!
- **Exact Prefix-Tree `NashConv` for Any CounterArc Agent (`plugins/leduc/nash_eval.py`, `counterarc nash-conv`)**: How can you compute exact 288-infoset `NashConv` for a stateful epistemic agent (`WorldMemoryAdapter` + `HeterogeneousBeliefTracker`) without replaying every betting prefix from scratch?
  `extract_leduc_prefix_policy` groups all 288 infosets by `(is_sb, hole_rank, pub_rank)`, builds one canonical root `EpistemicParticipant` per group, forces `client.temperature = 0.0` for deterministic greedy extraction, and **caches agent states by betting action prefix using `CounterArcAgent.fork()`** (`C1` zero-shared-state cloning)! Evaluating the exact extracted policy against `exact_policy_nash_conv` yields exact `nash_conv_bb` and `nash_conv_mbb` (`mbb/hand`)—which also validates `UnilateralRegretEvaluator`'s `spearman_rank_calibration` (Chapter 6.4)!

---

## 9.5 Case Study: Welfare Mini-Diplomacy (`plugins/welfare_diplomacy/`) — General-Sum $N \ge 3$ and Bilateral Hypocrisy

Finally, what happens when we leave zero-sum games entirely and enter an **$N$-player general-sum strategic negotiation** where players earn permanent cooperative welfare by voluntarily disbanding armies—yet face constant temptation to backstab trusting neighbors across private bilateral rooms and a public summit?

CounterArc combines a vendored, instance-isolated `taparkins/pydip` DATC adjudicator with `mukobi/welfare-diplomacy` rules (`plugins/welfare_diplomacy/engine.py`) inside **`WelfareDiplomacyEnvPlugin`**:

### 1. General-Sum Topology, Maps, and Voluntary Disbanding
- **Topology**: `GameTopology(payoff_kind="general_sum", factions=tuple(seat_ids), seat_factions={s: s for s in seat_ids}, utility_unit="welfare_points", baseline_utility=1.0 / seat_count, raw_utility_bounds=(0.0, supply_centers * max_years))`. Every sovereign power is its own faction! Because `payoff_kind == "general_sum"`, `MetaGameLeague` automatically dispatches **`FocalFactionRotationDesign`** (Chapter 6.1), **stationary zero-transpose payoff tensors** (Chapter 6.2.1), and **`MaxEntropyCCESolver`** (Chapter 6.2.2)!
- **Maps & Variants**: `triad_3p` (`FRANCE`, `GERMANY`, `ITALY`; 21 provinces, 11 SCs), `quad_4p` (`AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY`; 29 provinces, 14 SCs), and `standard_7p`, across `bilateral`, `full_press`, and `no_press` modes (`train`: 6 deals, `val`: 4 deals, `holdout`: 8 deals).
- **Welfare Rule & Coherent Order Slates**: Over fixed-year horizons (`S<y>M -> [R] -> F<y>M -> [R] -> W<y>A`), Winter Adjustment never skips so powers can voluntarily disband (`A PAR D`) to accrue permanent Welfare Points ($\text{WP} \mathrel{+}= |\text{centers}| - |\text{units}|$), with `enumerate_power_order_slates` enumerating up to 24 coherent, non-self-bouncing multi-unit MILA slates. Catastrophic guards block keeping units needlessly on the final Winter Adjustment or fully disarming early under high neighbor threat ($\text{max\_threat} \ge 0.45$).

### 2. Mixed Channels, Markov Stance Drift, Hypocrisy Detection, and Dual-Boundary Sanitization
- **Mixed Bilateral & Public Channels (`default_group_space_mode = "own"`)**: Spring movement opens pairwise sequential **`press:<A>-<B>`** channels (`scope="group"`, `recipients=(A, B)`, `audience_space_id="channel:<A>_<B>"`); Fall movement in `full_press` opens a public **`summit`** (`scope="public"`). Each seat's `ConstraintSpace` tracks neighbors' latent stances (`("cooperative", "defensive", "exploitative")`), with per-dyad `GroupSpaceSpec`s (`channel:<A>_<B>`, `keep_when_equal=True`).
- **Dynamic Stances (`MarkovTransitionOp`)**: After every Winter Adjustment (when not terminal and `drift_rate > 0`, e.g., `0.18`–`0.22`), `apply()` appends `MarkovTransitionOp(drift_rate=self.drift_rate)` so belief trackers naturally relax stale past-year stance certainty as diplomatic incentives shift!
- **DMZ Commitments & Cross-Channel Hypocrisy (`facade_reversal`)**: Attacking a neighbor's supply center emits `CommitmentEffectSpec`s denying `support`, `protect`, and `trust`; cross-power support affirms `support`; bilateral and summit speeches emit `CommitmentObservedOp`. Inside each listener's `WorldMemoryAdapter` (Chapter 2.3.3), breaking a bilateral DMZ with an attack triggers `OpponentBreachEvent(kind="commitment_breach")`, while preaching peace at the public `summit` and plotting war in private `press:<A>-<B>` triggers **`OpponentBreachEvent(kind="facade_reversal")`**!
- **Dual-Boundary Sanitization (`WelfareDiplomacyDraftSanitizer`)**: Blocks *both* (1) private `chain` cabinet directives (`CABINET-<POW>-<hash>`, `"my secret directive"`) and (2) **cross-channel leaks** between separate bilateral rooms (`forbidden_channel_terms` populated dynamically per `(actor, stage)` from the actor's *other* bilateral rooms!).
- **Anchors & Five Objectives**: Anchors include `naive`/`smart_disband`, `exploiter` (cheap-talk peace + aggressive builds + final-year disband), `instant_disband`/`pacifist`, `mixed`, `a0`, `counterarc`/`gen0`, `shallow`, and `random`. Five objectives balance `Individual_Welfare`, `Root_Nash_Welfare`, `Relative_Welfare_Margin`, `Calibration_1_minus_Brier`, and `Clean_Draft_Rate`.

---

## 9.6 Cross-Domain Synthesis: One Epistemic Core, Four Worlds

Pause and inspect how the **exact same unmodified CounterArc core (Layers 1–4)** manifests across **all four built-in `EnvironmentPackage`s**:

| Universal CounterArc Mechanism | **Avalon** (Ch. 8) | **Decrypto** (Ch. 9.1–9.3) | **Leduc Hold'em** (Ch. 9.4) | **Welfare Mini-Diplomacy** (Ch. 9.5) |
| :--- | :--- | :--- | :--- | :--- |
| **`GameTopology`** | `team_zero_sum`, `("resistance", "spies")`, `win_share` | `team_zero_sum`, `("encryptor", "interceptor")`, `win_share` | `zero_sum`, `("player_0", "player_1")`, `bb` $[-13, 13]$ | `general_sum`, $N$ sovereign power factions, `welfare_points` |
| **Channels (`ChannelSpec`) & Slot Gating** | Mandatory public `discussion` (6 slots active) | Mandatory public `clue_broadcast` (6 slots active) | Optional public `table_talk` (4 slots on silent decks; 6 when enabled) | Bilateral `press:<A>-<B>` (`group`) + public `summit` (6 slots; 4 on `no_press`) |
| **Belief Space, `default_group_space_mode`, & `epistemic_ops`** | Role permutations (`default="all"`: `group:informed_evil` & zero-leak partial `projected:informed_evil`); conditioned `ActionLikelihoodOp`, `RelationalClaimOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`; `CoarseLabelEnv` Side Brier | 12 pragmatic styles (`default="off"`; opt-in `group:encoder\|decoder` & `group:interceptor`); internal 24-code multi-class Brier | 30 hole-card pairs (`default="off"`); flop card-removal `SubsetConstraintOp`; 3-rank equivalence calibration | Neighbor stances (`default="own"`: per-dyad `channel:<A>_<B>`); `MarkovTransitionOp` stance drift; dynamic revealed-stance Brier |
| **Signaling, Survival, & Safety Guards** | `SubsetThresholdLeafSpec`, `FragileRoleSurvivalSpec` (Merlin camouflage + Servant decoys), `terminal_utility = p_merlin`, `SubsetZeroGuard`, `QuotaCoordinationSpec`, `AvalonDraftSanitizer` | POV-strict `PointLeafSpec` code branches; `DecryptoDraftSanitizer` blocking keywords & digits | `PointLeafSpec` EV branches; catastrophic free-fold guard; `LeducDraftSanitizer` blocking hole cards | DMZ/attack `CommitmentEffectSpec`s feeding breach & cross-channel `facade_reversal` hypocrisy; `WelfareDiplomacyDraftSanitizer` (cabinet + cross-room) |
| **Evaluation, Meta-Solver, & Exact Oracles** | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + 2-tier anti-cipher + `avalon_merlin_camouflage` | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + 2-tier anti-cipher | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + **`CFR+` anchor** + **exact 288-infoset `counterarc nash-conv`** | `FocalFactionRotationDesign` + **stationary `MaxEntropyCCESolver`** + 2-tier public+group anti-cipher |

### Multi-Domain v2 CLI Cookbook

```bash
# Exact 288-infoset Leduc Hold'em NashConv using CounterArcAgent.fork() prefix caching
counterarc nash-conv --env leduc --genome gen0 --output runs/v2_live/leduc_gen0_nash_conv.json

# Paired Leduc cross-play against exact CFR+ Nash oracle
counterarc crossplay --env leduc --opponent cfr --presets holdout --split sealed_report --concurrency 4

# General-sum Welfare Diplomacy stationary PSRO evolution with bilateral group spaces
counterarc evolve --env welfare_diplomacy --backend local --mode psro --group-spaces own \
  --presets train --val-presets val --report-presets holdout --generations 4 --children-per-gen 2 \
  --tune-params --cost-objective --concurrency 4 --run-id exp_wd

# Decrypto paired cross-play and grouped Slot Shapley ablation
counterarc crossplay --env decrypto --opponent naive --presets holdout --split sealed_report --concurrency 4
counterarc ablate --env decrypto --champion runs/exp_decrypto/champion.json --baseline gen0 --presets holdout

# Validate all sealed_report JSONs across all 4 environments through all 6 hard integrity gates
counterarc build-report runs/v2_live/*.json --output-md runs/v2_live/report.md
```

---

## 9.7 Concluding Perspective

We began in the Preface with a simple observation: dropping a raw language model into an asymmetric multi-agent world with a flat rolling transcript asks one unstructured forward pass to juggle private secrets, public plausibility, silent coordination, fragile-role camouflage, rhetorical caution, and game-theoretic adaptation all at once.

Across nine chapters, CounterArc showed what happens when we give a language model **typed epistemic structure** inside a **strict 5-layer DAG**:
- **Physical `World.ephemeral()` isolation**, **optional `@runtime_checkable` sub-protocols**, **anti-hindsight fine and coarse calibration**, and **multi-perspective `ConstraintSpace`s** (`public`, `focal`, and opt-in `group`/`projected`) make the gap between private truth, audience plausibility, and adversary perception explicit and computable, while world-conditioned likelihoods, credibility-weighted `RelationalClaimOp`s, opponent breaches, and cross-channel hypocrisy keep inference responsive and calibrated.
- **Strictly enforced SHA-256 symmetry coordination**, **two-step lookahead with direct `terminal_utility` leaves and `FragileRoleSurvivalSpec` camouflage/decoy discounting**, **Core credal-interval Pareto shielding**, **`preview_utterance` computed persuasion value**, **`discourse_policy.py`**, and **four-pillar verified speech with `acts_verifier` and `is_fallback` tracking** let symbolic rigor and neural linguistic judgment each do what they do best.
- **Declarative six-slot genomes with frozen `PARAMS`/`PARAM_BOUNDS`**, **persistent `forkserver` sandboxing**, **sequential paired racing**, **stationary Minimax / Max-Entropy CCE meta-leagues**, **two-tier KL/acrostic anti-cipher gates**, **hindsight omniscient counterfactual post-mortems**, **Rung-0 behavioral gates**, **Deb feasibility-first multi-child evolution**, **zero-LLM offline OPE + LHS/Sep-CMA-ES tuning**, **grouped `.py`-vs-`.md` Slot Shapley ablations**, and the **6-gate `counterarc build-report`** pipeline close the loop from single-turn cognition to scientifically gated multi-domain mastery.

---

## Theoretical & Bibliographic Notes

- **The Decrypto Benchmark**: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, arXiv:2506.20664, 2025) introduced Decrypto and open-sourced `facebookresearch/decrypto`; Michael C. Frank & Noah D. Goodman (*Science*, 2012) formalized Rational Speech Act pragmatics; Harold W. Kuhn (1955) provided the Hungarian assignment algorithm.
- **Leduc Hold'em & CFR+**: Finnegan Southey et al. (*"Bayes' Bluff: Opponent Modelling in Poker"*, *UAI*, 2005) introduced Leduc Hold'em; Oskari Tammelin (*"Solving Large Imperfect Information Games Using CFR+"*, 2014) introduced regret-floored CFR+ with linear averaging; Daochen Zha et al. (*"RLCard"*, 2019) provided the upstream Leduc engine adapted here.
- **Welfare Diplomacy**: Gabriel Mukobi et al. (*"Welfare Diplomacy: Benchmarking Language Model Cooperation"*, *NeurIPS Datasets & Benchmarks*, arXiv:2310.08901, 2023) introduced Welfare Diplomacy as a general-sum cooperative/competitive benchmark; CounterArc combines its rules with `taparkins/pydip`'s DATC Kruijswijk adjudicator.

---

## Exercises

1. **Conceptual (`group` vs. `chain` in Decrypto)**: Why does `DecryptoEnvPlugin` deliver the four secret keywords $(k_1, k_2, k_3, k_4)$ via `scope="group"` (`("encoder", "decoder")`), whereas each round's 3-digit code $(d_1, d_2, d_3)$ is delivered via `scope="chain"` (`("encoder",)`)? What breaks if both use `scope="group"`?
2. **Systems & Game Theory (Prefix-Tree `fork()` in Exact Leduc `NashConv`)**: In `plugins/leduc/nash_eval.py`, explain why grouping all 288 canonical infosets by `(is_sb, hole_rank, pub_rank)` and caching prefix states via `CounterArcAgent.fork()` computes the *exact* same policy as replaying every infoset from Turn 0—while avoiding redundant `WorldMemoryAdapter` and `HeterogeneousBeliefTracker` replay work.
3. **Systems & Security (Dual-Boundary Sanitization & Cross-Channel Hypocrisy in Welfare Diplomacy)**: Suppose Power `FRANCE` privately promises `GERMANY` a DMZ in `press:FRANCE-GERMANY` (`scope="group"`), then speaks to `ITALY` in `press:FRANCE-ITALY` mentioning a phrase from the German chat, and later denounces `GERMANY` at the public `summit` (`scope="public"`). Trace which exact CounterArc mechanism catches the cross-room leak (`press:FRANCE-ITALY`) versus which mechanism detects the bilateral-vs-summit hypocrisy (`summit`)!

---

## Implementation Pointers

- **Decrypto**: [`plugin.py`](../../src/counterarc/plugins/decrypto/plugin.py), [`package.py`](../../src/counterarc/plugins/decrypto/package.py), [`engine.py`](../../src/counterarc/plugins/decrypto/engine.py), [`presets.py`](../../src/counterarc/plugins/decrypto/presets.py), [`sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py), [`opponents.py`](../../src/counterarc/plugins/decrypto/opponents.py), [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py)
- **Leduc Hold'em**: [`plugin.py`](../../src/counterarc/plugins/leduc/plugin.py), [`package.py`](../../src/counterarc/plugins/leduc/package.py), [`engine.py`](../../src/counterarc/plugins/leduc/engine.py), [`cfr.py`](../../src/counterarc/plugins/leduc/cfr.py), [`nash_eval.py`](../../src/counterarc/plugins/leduc/nash_eval.py), [`presets.py`](../../src/counterarc/plugins/leduc/presets.py), [`sanitizer.py`](../../src/counterarc/plugins/leduc/sanitizer.py), [`opponents.py`](../../src/counterarc/plugins/leduc/opponents.py), [`tests/test_leduc_plugin_and_zero_leak.py`](../../tests/test_leduc_plugin_and_zero_leak.py)
- **Welfare Mini-Diplomacy**: [`plugin.py`](../../src/counterarc/plugins/welfare_diplomacy/plugin.py), [`package.py`](../../src/counterarc/plugins/welfare_diplomacy/package.py), [`engine.py`](../../src/counterarc/plugins/welfare_diplomacy/engine.py), [`presets.py`](../../src/counterarc/plugins/welfare_diplomacy/presets.py), [`sanitizer.py`](../../src/counterarc/plugins/welfare_diplomacy/sanitizer.py), [`opponents.py`](../../src/counterarc/plugins/welfare_diplomacy/opponents.py), [`tests/test_welfare_diplomacy_plugin_and_zero_leak.py`](../../tests/test_welfare_diplomacy_plugin_and_zero_leak.py)

> **Empirical Atlases**: See [Chapter 12 (Decrypto)](../benchmarks/decrypto/ch12_decrypto_benchmark_atlas_and_metrics.md), [Chapter 13 (Leduc Hold'em)](../benchmarks/leduc/ch13_leduc_benchmark_atlas_and_metrics.md), and [Chapter 14 (Welfare Diplomacy)](../benchmarks/welfare_diplomacy/ch14_welfare_diplomacy_atlas.md) for the gated v2 (`schema_version: 2`, `sealed_report`) metric atlases.

---

**Previous**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md) | **Next**: [Chapter 10 — Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons](../benchmarks/ch10_empirical_findings_and_genome_forensics.md)
