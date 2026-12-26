# Chapter 13: Understanding the Leduc Hold'em Benchmark — An Intuitive Guide to Poker EV, Exact Nash Oracles, and Final Results

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Interpret every metric in a CounterArc *Leduc Hold'em* scorecard from first principles—understanding why imperfect-information betting games measure **Expected Value in milli-big-blinds per hand (`mbb/hand`)** rather than binary hand win rate (`WR`), and how the **Calling-Station Paradox** allows an opponent to win `62.5%` of hands while losing `-208 mbb/hand`.
> 2. Ground empirical LLM poker performance against an **Exact Tabular CFR+ Nash Equilibrium Oracle** (`NashConv = 2.14 mbb/hand` across all `288` information sets) alongside adversarial best-response exploitability (`ApproxNashConv`), paired duplicate splits (`stratified_24` and out-of-distribution `deep_raises` `holdout`), and sunk-cost continuation pricing (`EV_vs_fold`).
> 3. Read the **3-Rank Hole-Card Multi-Class Brier Score** along its exact probability scale from `0.000` (omniscience) to **`0.333` (`1/3`, blind 3-rank uniform prior)** and **`~0.300` (pure card-removal ceiling)**—tracking how Bayesian action likelihoods and evolved novelty discounting cut opponent hole-card error to **`0.115–0.141`**.
> 4. Synthesize CounterArc's final *Leduc Hold'em* results across exact `CFR+`, deterministic `Naive` (`pot_odds` and upstream `RLCard V1`), and matched-backbone `DeepSeek-Flash A0` (**`-37.5 mbb/hand` vs. `CFR+` on locked holdout**, **`+175.0` to `+208.3 mbb/hand` vs. `Naive`**, **`+260.4 mbb/hand` vs. matched `A0`**, **`ApproxNashConv = 0.000`**), and explain **CoT-to-Genome Rule Distillation** (`+520.8 mbb/hand` zero-shot transfer onto 14-token zero-CoT `Gemma-4-12B`).

> [!NOTE]
> **v2.1 Live Gated Benchmark Suite (`counterarc 0.2.0`, `schema_version: 2`)**: Validated live
> `deepseek-flash` (`--reasoning-effort none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`)
> `sealed_report` benchmarks for **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and **6-Step Single-Slot
> `GEPA` PSRO Champion (`gepa-cand-004`, `ccb1fa83186f`)** across silent `holdout`
> ([`runs/v2_live/leduc/report.md`](../../runs/v2_live/leduc/report.md)) and open-channel `table_talk`
> ([`runs/v2_live/leduc/table_talk/report.md`](../../runs/v2_live/leduc/table_talk/report.md))—passing all **6
> `counterarc build-report` integrity gates** (`10/10` post-fix runs, plus `15/15` archived pre-fix control runs
> under [`runs/v2_live/leduc_pre_fix_archive/`](../../runs/v2_live/leduc_pre_fix_archive/report.md))—alongside
> exact 288-infoset prefix-tree `NashConv` (`1,000.0 mbb/hand`), `.py`-vs-`.md` Slot Shapley ablations, and
> `stratified_24` comparisons live in **[`leduc.md`](leduc.md)** and Section 13.4A below. Offline
> `--provider stub` baselines live under [`runs/v2_atlas/`](../../runs/v2_atlas/report.md), and historical
> pre-v2 5-slot *Leduc Hold'em* evolution/distillation runs remain archived under
> [`runs/legacy_v1/`](../../runs/legacy_v1/) in Sections 13.4–13.6.

*Chapters 11 and 12 tested CounterArc on coalition social deduction (**Avalon**) and cooperative semantic encryption (**Decrypto**)—domains so combinatorially or linguistically open-ended that no analytical Nash equilibrium exists in closed form. To complete Part III's empirical arc, we turn to **Leduc Hold'em Poker** (Southey et al., 2005), wrapping a pure-Python vendored engine from [`datamllab/rlcard`](https://github.com/datamllab/rlcard) (Zha et al., 2019, MIT License).*

*Why is Leduc Hold'em the canonical third pillar of an epistemic multi-agent benchmark? Because its 6-card, 2-street betting tree (`288` information sets) is rich enough to demand **Bayesian card removal, range polarization, pot-odds bluff-catching, value extraction, deceptive table talk, and selective bluffing**—yet compact enough to solve to an **exact tabular CFR+ Nash equilibrium (`NashConv = 2.14 mbb/hand`)**. For the first time in the textbook, we can measure down to a fraction of a big blind how close a domain-general LLM epistemic runtime comes to exact game-theoretic optimality.*

---

## 13.1 Outcome, Expected Value & Equilibrium Metrics: Why Poker Counts Chips, Not Hand Wins

Recall the rules of 2-player *Leduc Hold'em* as implemented in `datamllab/rlcard` (`src/counterarc/plugins/leduc/engine.py`):
- **Deck & Deal**: A 6-card deck containing two suits (`Spades`, `Hearts`) of three ranks (`J < Q < K`). One private hole card is dealt to **Small Blind (`SB`, `1` chip)** and one to **Big Blind (`BB`, `2` chips)**, leaving 4 unseen cards (`initial pot = 3 chips = 1.5 BB`).
- **Two Betting Streets**: **Round 0 (pre-flop)** allows up to `2` raises of `2` chips (`1 BB`). If neither player folds, **1 public community card** is revealed and **Round 1 (post-flop)** opens with the raise size doubled to `4` chips (`2 BB`, up to `2` raises in `standard`, or `3` raises in out-of-distribution `deep_raises` holdout deals).
- **Showdown Ranking**: Pairing the public community card (`Board Pair`) beats every unpaired hand; otherwise high card wins (`K > Q > J`), and identical ranks split the pot (`0.00 BB` net payoff).

Let us build a rock-solid tabletop intuition for the five outcome and game-theoretic metrics on a Leduc scorecard.

### 1. Expected Value in Milli-Big-Blinds per Hand (`mbb/hand`) & Paired Duplicate Cancellation

In *Avalon* and *Decrypto*, every match has a binary `{0, 1}` outcome, so win rate `WR` *is* expected utility. In poker, hands vary by an order of magnitude in stakes: folding Small Blind pre-flop surrenders **`-0.50 BB` (`-1` chip)**, whereas calling down two streets of raises and losing at showdown costs **`-6.00 BB` to `-9.00 BB` (`-12` to `-18` chips)**!

Therefore, the universal currency of computer poker research is **milli-big-blinds per hand (`mbb/hand`)**:

$$
\text{EV}_{\text{mbb/hand}} \;=\; 1000 \times \frac{\sum_{g=1}^{G} \Delta\text{BB}_g}{G}, \qquad \text{ where } 1\text{ BB} = 2\text{ chips}, \; +1000\text{ mbb/hand} = +1.00\text{ BB/hand}.
$$

To eliminate card-deal luck completely, CounterArc evaluates every canonical deal $d = (c_0, c_1, c_{\text{pub}}, s_{\text{SB}})$ as a **paired duplicate match** (`2` hands per deal):
- **Hand $A_d$ (`candidate_by_faction["focal"]`, Seat 0)**: CounterArc sits in `player_0` holding $c_0$; the opponent sits in `player_1` holding $c_1$.
- **Hand $B_d$ (`candidate_evil`, Seat 1)**: Using the **exact same cards and blind pointer**, the seats swap—CounterArc sits in `player_1` holding $c_1$ and the opponent holds $c_0$.

If Deal $d$ happens to be a brutal "cooler" (`SK` vs. `SQ` on a `HQ` flop!), **both** competitors get dealt both sides of that cooler. On **`stratified_24`** (`24` canonical deals covering every valid $(r_0, r_1, r_{\text{pub}})$ rank triple once $= 48$ duplicate hands) and **`full_240`** (all $6 \times 5 \times 4 \times 2 = 240$ ordered deals $= 480$ hands), **`0.0 mbb/hand` is the exact zero-variance equal-skill baseline**.

### 2. The Calling-Station Paradox: Why `37.5%` Binary `WR` Crushes `62.5%` Binary `WR`!

If you open a Leduc JSON artifact and look only at `candidate.win_rate` (`WR`) instead of `sums.payoff_bb` (`mbb/hand`), you will run headfirst into one of the most famous traps in game theory—the **Calling-Station Paradox**, illustrated in **Figure 13.1(b)**.

> [!IMPORTANT]
> **Intuitive Anchor — Why Even Exact `CFR+` Nash Has a `37.5%` Binary Hand Win Rate Against `Naive`!**
> Measure our exact tabular `CFR+` Nash solver (`NashConv = 2.14 mbb/hand`) across `stratified_24` (`48` duplicate hands) against the rule-based `Naive` (`pot_odds`) and upstream `RLCard V1` baselines:
> - **`CFR+` vs. `Naive` (`pot_odds`)**: `CFR+` wins only **`37.5%` (`18/48`)** of binary hands—yet profits **`+13.50 BB` (`+281.2 mbb/hand`)**!
> - **`CFR+` vs. `RLCard V1` (always-raise maniac)**: `CFR+` wins only **`35.4%` (`17/48`)** of binary hands—yet profits **`+42.50 BB` (`+885.4 mbb/hand`)**!
>
> *How can an opponent win `62.5%`–`64.6%` of the hands and still get bankrupted?*
> 1. **Disciplined `-0.5 BB` / `-1.0 BB` Folds Count as Binary "Losses"**: Whenever `CFR+` (or CounterArc) holds an unimproved `J` facing a bet and correctly folds, it loses **`1` binary hand** on the `WR` counter while losing only `1–2` chips.
> 2. **Asymmetric Showdown Pots (`+5 BB` to `+9 BB`)**: Meanwhile, a calling station (`Naive`, calling `46–50` times and folding only `6` times in `48` hands) refuses to fold medium/weak hands—stealing occasional `1 BB` orphan pots when its opponent gives up, while paying off massive **`10–18` chip showdowns** whenever `CFR+` or CounterArc holds a `Board Pair` or `King`! *(Tied split-pot showdowns also record `0` wins for both sides, depressing `wins / games` below `50%` even in symmetric play.)*

### 3. Exact Tabular `CFR+` Nash Yardstick vs. Adversarial `ApproxNashConv`

Leduc Hold'em provides **two complementary exploitability yardsticks**:
1. **Performance Against the Exact Tabular `CFR+` Nash Oracle (`opponent="cfr"`)**:
   `LeducCFRSolver` (`src/counterarc/plugins/leduc/cfr.py`) solves RLCard's exact `288`-infoset game tree via trembling-hand-perfect **CFR+** (`tremble = 0.002`, `0/288` zero-reach off-equilibrium infosets) to **`NashConv = 2.136 mbb/hand`**. Against an exact Nash equilibrium in a two-player zero-sum game, **no strategy in the universe can achieve positive expected value in expectation** ($\text{EV} \le 0$ up to $\pm 2.1\text{ mbb/hand}$ solver tolerance):
   - **`0` to `-50 mbb/hand`**: **Near-Nash Equilibrium Play**—loses less than one-twentieth of a big blind per hand to an exact game-theoretic oracle.
   - **`-100` to `-150 mbb/hand`**: **Solid Competitive Play**—loses roughly a quarter of a small blind per hand.
   - **`-400` to `-885 mbb/hand`**: **Heavily Exploitable Heuristic / Uncalibrated LLM** (e.g., zero-CoT 12B over-raising `-635 mbb/h`, or `RLCard V1` `-885 mbb/h`).
2. **Bounded LLM Best-Response Exploitability (`ApproxNashConv`, Ideal $= 0.000$)**:
   Freezes a target CounterArc genome and runs `UnilateralRegretEvaluator` (`counterarc exploit`), letting `deepseek-reasoner` mutate all six cognitive slots over $M$ steps to maximize EV-normalized duplicate payoff $\bar{w}_{\text{BR}} = \frac{1}{2}(w_0^{\text{EV}} + w_1^{\text{EV}})$ against the frozen target (`0.500` $=$ `0.0 mbb/hand` breakeven), reporting $\text{ApproxNashConv} = \max(0, \; 2(\bar{w}_{\text{BR}} - 0.5))$.

### 4. Sunk-Cost Continuation Pricing (`EV_vs_fold`) & Street-Calibrated Signaling

One subtle architectural lesson from Leduc explains why naive ports of social-deduction planners fail in poker:
- **Sunk-Cost Baseline (`fold` $= 0.00\text{ BB} \mapsto v = 0.50$)**: Chips already posted in the pot belong to the pot, not to you. Every legal betting move $a \in \{\text{fold}, \text{check}, \text{call}, \text{raise}\}$ is priced by its **expected chip delta relative to folding immediately (`EV_vs_fold`)**, using uniform leaf confidence (`0.80`) and base risk (`0.15`) so `SpeculativeSignalingPlanner`'s continuation value is strictly affine in true Bayesian EV.
- **Pre-Flop `1/2` Blind Defense Calibration**: In RLCard's `1/2` blind structure, an open-raise to `4` chips offers the Big Blind **`2 / (6 + 2) = 25.0%` pot odds**—meaning even a **Jack (`30.0%` pre-flop equity)** has profitable pot odds to defend (`BB|J|_|r` calls `95.7%` in exact `CFR+` and `100%` in `Naive`!). Calibrating `public_action_card_likelihoods` to true street-level pot-odds defense prevents hallucinated pre-flop fold equity while preserving aggressive post-flop value betting and bluffing (where unpaired bottom cards drop to `12.5%` equity and fold `~82%–90%`).

---

## 13.2 Epistemic Calibration Metrics: The 3-Rank Hole-Card Brier Scale (`0.333` Uniform Prior)

At the end of every hand, CounterArc queries each seat's private `focal_space` posterior over the opponent's hidden hole-card rank $r_{\text{opp}}^{\star} \in \{\text{J}, \text{Q}, \text{K}\}$ (summing posterior mass across Spades and Hearts: $\hat{p}(r) = P_{\text{foc}}(\text{S}r) + P_{\text{foc}}(\text{H}r)$) and computes the normalized **3-Rank Multi-Class Brier Error**:

$$
\text{Rank\_Brier} \;=\; \frac{1}{2} \sum_{r \in \{\text{J}, \text{Q}, \text{K}\}} \bigl(\hat{p}(r) - \mathbb{I}[r = r_{\text{opp}}^{\star}]\bigr)^2 \;\in\; [0, 1], \qquad \text{Calibration} = 1 - \text{Rank\_Brier}.
$$

Let us anchor this scale from first principles:
1. **Blind 3-Rank Uniform Prior ($\hat{p} = (1/3, 1/3, 1/3)$)**:
   $$
   \text{Rank\_Brier}_{\text{unif}}(3) = \frac{1}{2}\left[\left(\frac{1}{3} - 1\right)^2 + 2\left(\frac{1}{3}\right)^2\right] = \frac{1}{3} = \mathbf{0.3333} \quad (\text{Calibration} = 0.6667).
   $$
2. **Pure Combinatorial Card-Removal Ceiling (`~0.300`)**:
   Even before observing a single bet, knowing your own hole card removes `1` of the `6` deck cards (`(0.20, 0.40, 0.40)` pre-flop $\implies$ expected Brier `0.320`), and revealing the Round-1 community card removes a second card (`(0, 0.50, 0.50)` when paired $\implies 0.250$, or `(0.25, 0.25, 0.50)` when unpaired $\implies 0.3125$, averaging **`~0.300`** across canonical deals; note that on unweighted `stratified_24`, where pocket-pair triples `(r, r, pub)` comprise `25%` of deals vs. `10%` combinatorially, card-removal alone without action updates scores `0.324–0.350`).

Use this five-rung calibration ladder whenever you inspect `brier_score` in **Figure 13.2(a)** and **Table 13.1**:

| 3-Rank Brier Error | Equivalent `1 - Brier` | Typical Posterior on True Opponent Rank | Intuitive Meaning at the Poker Table |
| :---: | :---: | :--- | :--- |
| **`0.000`** | **`1.000`** | Assigns `100%` to opponent's exact rank | **Omniscient Hand Reading**. |
| **`0.115 – 0.145`** | **`0.855 – 0.885`** | Concentrates `~72%–78%` mass on true rank | **Sharp Bayesian Hand Reading**—combines card removal with street-by-street bet/check/call filtering (`CArc GEN1` vs. `Naive` & `A0`). |
| **`0.190 – 0.245`** | **`0.755 – 0.810`** | Concentrates `~55%–65%` mass on true rank | **Balanced / Mixed-Strategy Tracking**—tracks polarized ranges against randomized GTO (`CFR+`) or heuristic LLMs (`DS-Flash A0`). |
| **`0.300 – 0.333`** | **`0.667 – 0.700`** | Assigns `~33%–40%` across ranks | **Zero Behavioral Read** (blind `1/3` uniform prior or static card removal only). |
| **`> 0.350`** | **`< 0.650`** | Fooled into assigning `~75%` `K`/pair to a random bluff | **Deceived by Uncorrelated Maniac Bluffs** (e.g., `RLCard V1` raising `100%` of `J`s!). |

> [!TIP]
> **Diagnostic Bonus — Why High Brier Against `RLCard V1` (`0.387–0.423`) Proves `RLCard V1` Is a Pure Maniac!**
> Upstream `LeducHoldemRuleAgentV1` (`rlcard_v1`) literally executes `if "raise" in legal: return "raise"` on **100% of hands**—raising `J` (`33%`), `Q` (`33%`), and `K` (`33%`) identically (`96` raises, `0` checks, `0` folds in `48` hands!). Because any rational Bayesian likelihood model expects raises to correlate with `K` and `Board Pairs`, `RLCard V1`'s `J` and `Q` maniac 3-bets push posterior mass onto `K` (`Brier > 0.333`). Notice how `GEN1`'s evolved **`likelihood_modulator.py` frequency-discounting** (`1.0 / (1.0 + 0.35 * frequency)`) damps repeated raise updates and shifts `GEN1` into calling `54` times to punish `RLCard V1` for **`+20.00 BB` (`+416.7 mbb/hand`)**!

---

## 13.3 Tactical Discipline & Verified Table-Talk Hygiene

Five deterministic counters certify rule compliance, runtime safety, and zero-leak deceptive communication:

1. **`dominated_free_folds` (*Catastrophic Free-Fold Blunders* — Ideal $= 0$)**:
   In RLCard Leduc, `"fold"` remains in `get_legal_actions()` even when `to_call == 0` and `"check"` is free. Folding when checking is free surrenders all showdown equity for zero savings. Marking free-folds `catastrophic = True` in `LeducEnvPlugin` and pruning them in `frontier_policy.py` held CounterArc to **`0` free folds across `1,100+` live hands**.
2. **`reasoning_fallbacks` (*Sandboxed Python Slot Reliability* — Ideal $= 0$)**:
   Counts turns where a mutated Python slot (`likelihood_modulator.py`, `frontier_policy.py`, or `leaf_evaluator.py`) raises an exception or times out. Wiring **`SandboxValidator.validate_runtime()`** (which executes multi-action pairwise payloads before admitting any candidate into the archive) produced **`0` `reasoning_fallbacks` across all `26` final benchmark campaigns (`2,800+` live API turns)**.
3. **`hole_card_leaks_prevented` & `Clean_Draft_Rate` ($= 1 - \text{sanitizations}/\text{speeches}$)**:
   In the `table_talk` variant, each betting street opens with public table talk audited by `CounterArcAgent`'s four hard verification rules (`DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `LedgerFactConsistencyRule`, `CommitmentContinuityRule`) and guarded unconditionally by `LeducDraftSanitizer` (scrubbing hole-card codes like `"SK"`, rank/suit names like `"King of Spades"`, and first-person confessions). Across all `DeepSeek-Flash` table-talk runs (`73` public speeches across `GEN0`, `GEN1`, and `PSRO`), **`Clean_Draft_Rate = 100.0%` (`0` verification sanitizations and `0` boundary hole-card leaks)**.
4. **`anti_cipher_passed` (`FrozenListenerGate`)**:
   Audits public transcripts from an external observer's POV. Action-only hands pass automatically (`channel="action_only"`). On `table_talk` (`2` short utterances per 2-round hand), `Seed GEN0` passes **`12/12` deals (`anti_cipher_passed = True`, `0` violations)**; genomes evolved purely on action-only deals (`speeches = 0`) that explicitly cite `"public"` range/pot facts in both streets occasionally trip `FrozenListenerGate`'s `<= 2`-utterance `0.35` vocabulary-overlap threshold (`codeword_repetition`) while maintaining `100.0%` `Clean_Draft_Rate` and zero private leakage.

---

## 13.4A Live v2.1 Gated `Gen0` & `GEPA` PSRO Suite, Pre-Fix vs. Post-Fix Ablation, `table_talk`, and Exact 288-Infoset `NashConv` (`schema_version: 2`)

Before examining the `legacy_v1` evolution and cross-model distillation suite, **Table 13.0** summarizes the post-fix live **`counterarc 0.2.0` (v2.1 6-slot)** zero-CoT campaign (`player = deepseek-flash` `reasoning_effort=none`, LM Studio `text-embedding-nomic-embed-text-v1.5`), comparing **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and the **6-Step Single-Slot `GEPA` PSRO Champion (`gepa-cand-004`, `ccb1fa83186f`, [`evolve_gepa_psro_v3/champion.json`](../../runs/v2_live/leduc/evolve_gepa_psro_v3/champion.json), `proposer=high`, co-evolved `strategic_playbook.md` + `frontier_policy.py`)**—verified across all **6 automated `counterarc build-report` integrity gates** (`10/10` runs) in [`runs/v2_live/leduc/report.md`](../../runs/v2_live/leduc/report.md) and [`runs/v2_live/leduc/table_talk/report.md`](../../runs/v2_live/leduc/table_talk/report.md) (see **[`leduc.md`](leduc.md)** for full tables, `.py`-vs-`.md` Slot Shapley attribution, controlled Pre-Fix vs. Post-Fix ablation against [`runs/v2_live/leduc_pre_fix_archive/`](../../runs/v2_live/leduc_pre_fix_archive/report.md), and reproduction commands):

| Run Artifact (`runs/v2_live/leduc/`) | Genome | Split (`Hands`) | Opp | Net `BB` (`S0` / `S1`) | **`EV` (`mbb/h`)** | `U_norm` | `Delta U_norm [95% CI]` | `p (SF / McN)` | Step `Brier`* | Actions (`c/k/f/r`) | Gates |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`leduc_gepa_champ_holdout_cfr.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_cfr.json) | **`GEPA Champ`** | `holdout` (`40`) | **`cfr`** | **`0.0`** (`+4.5` / `-4.5`) | **`0.0`** | **`0.500`** | **`-0.000 [-0.017, +0.018]`** | `1.0000 / 0.5000` | `0.3786` | `22/31/2/30` | **PASS** |
| [`leduc_gen0_holdout_cfr.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_cfr.json) | `Gen0` | `holdout` (`40`) | **`cfr`** | `-5.0` (`+3.5` / `-8.5`) | `-125.0` | `0.495` | `-0.010 [-0.030, +0.011]` | `0.4239 / 0.5000` | `0.3810` | `19/30/6/33` | **PASS** |
| [`leduc_gen0_holdout_rlcard_v1.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_rlcard_v1.json) | **`Gen0`** | `holdout` (`40`) | **`rlcard_v1`** | **`+24.0`** (**`+19.0`** / **`+5.0`**) | **`+600.0`** | **`0.523`** | **`+0.046 [+0.002, +0.083]`** | **`0.0495 / 0.5000`** | `0.3988` | `49/18/15/45` | **PASS** |
| [`leduc_gepa_champ_holdout_rlcard_v1.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_rlcard_v1.json) | **`GEPA Champ`** | `holdout` (`40`) | **`rlcard_v1`** | **`+22.0`** (**`+15.0`** / **`+7.0`**) | **`+550.0`** | **`0.521`** | **`+0.042 [-0.002, +0.081]`** | `0.0760 / 0.5000` | `0.3994` | `56/15/15/38` | **PASS** |
| [`leduc_gepa_champ_holdout_a0.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_a0.json) | **`GEPA Champ`** | `holdout` (`40`) | **`a0`** | **`+6.0`** (**`+3.0`** / **`+3.0`**) | **`+150.0`** | **`0.506`** | **`+0.012 [-0.010, +0.039]`** | `0.6131 / 1.0000` | `0.3609` | `37/28/6/34` | **PASS** |
| [`leduc_gen0_holdout_a0.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_a0.json) | `Gen0` | `holdout` (`40`) | **`a0`** | `-2.0` (`+1.0` / `-3.0`) | `-50.0` | `0.498` | `-0.004 [-0.021, +0.017]` | `0.8790 / 1.0000` | `0.3534` | `26/32/6/41` | **PASS** |
| [`leduc_gen0_holdout_naive.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_naive.json) | **`Gen0`** | `holdout` (`40`) | **`naive`** | **`+2.0`** (`0.0` / **`+2.0`**) | **`+50.0`** | **`0.502`** | **`+0.004 [-0.013, +0.021]`** | `0.8293 / 1.0000` | `0.3404` | `23/33/4/37` | **PASS** |
| [`leduc_gepa_champ_holdout_naive.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_naive.json) | **`GEPA Champ`** | `holdout` (`40`) | **`naive`** | **`0.0`** (`0.0` / `0.0`) | **`0.0`** | **`0.500`** | **`-0.000 [-0.013, +0.013]`** | `1.0000 / 1.0000` | **`0.3355`** | `24/34/4/36` | **PASS** |
| [`table_talk/leduc_gepa_champ_tabletalk12_a0.json`](../../runs/v2_live/leduc/table_talk/leduc_gepa_champ_tabletalk12_a0.json) | **`GEPA Champ`** | `table_talk` (`24`) | **`a0`** | **`+6.0`** (**`+4.0`** / **`+2.0`**) | **`+250.0`** | **`0.510`** | **`+0.019 [-0.003, +0.045]`** | `0.2812 / 1.0000` | `0.3750` | `17/18/7/16` (`48` sp.) | **PASS** |
| [`table_talk/leduc_gen0_tabletalk12_a0.json`](../../runs/v2_live/leduc/table_talk/leduc_gen0_tabletalk12_a0.json) | **`Gen0`** | `table_talk` (`24`) | **`a0`** | **`+6.0`** (**`+3.0`** / **`+3.0`**) | **`+250.0`** | **`0.510`** | **`+0.019 [-0.006, +0.048]`** | `0.2812 / 1.0000` | `0.3773` | `11/20/6/21` (`48` sp.) | **PASS** |
| [`stratified_24/leduc_gepa_champ_s24_cfr.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_cfr.json) | **`GEPA Champ`** | `stratified_24` (`48`) | **`cfr`** | **`+2.5`** (`0.0` / **`+2.5`**) | **`+52.1`** | **`0.502`** | **`+0.004 [-0.016, +0.024]`** | `0.7648 / 0.2500` | `0.3945` | `24/31/7/41` | — |
| [`stratified_24/leduc_gepa_champ_s24_rlcard_v1.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_rlcard_v1.json) | **`GEPA Champ`** | `stratified_24` (`48`) | **`rlcard_v1`** | **`+35.0`** (**`+17.0`** / **`+18.0`**) | **`+729.2`** | **`0.528`** | **`+0.056 [+0.010, +0.095]`** | **`0.0267 / 0.2500`** | `0.4179` | `60/16/18/46` | — |
| [`stratified_24/leduc_gepa_champ_s24_a0.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_a0.json) | **`GEPA Champ`** | `stratified_24` (`48`) | **`a0`** | **`+13.0`** (**`+8.0`** / **`+5.0`**) | **`+270.8`** | **`0.510`** | **`+0.021 [-0.003, +0.048]`** | `0.1785 / 1.0000` | `0.3822` | `36/28/11/46` | — |
| [`stratified_24/leduc_gepa_champ_s24_naive.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_naive.json) | **`GEPA Champ`** | `stratified_24` (`48`) | **`naive`** | **`+2.0`** (**`+4.0`** / `-2.0`) | **`+41.7`** | **`0.502`** | **`+0.003 [-0.010, +0.018]`** | `0.8373 / 1.0000` | `0.3618` | `28/36/7/43` | — |

*Table 13.0 — Live v2.1 post-fix zero-CoT `Gen0` and `GEPA` PSRO (`gepa-cand-004`) benchmarks (`0` `dominated_free_folds`, `0` `reasoning_fallbacks`, `100.0%` `Clean_Draft_Rate` and `Anti-Cipher = PASS 1.000` across all `96` post-fix and `144` pre-fix live `table_talk` speeches). Eliminating post-terminal `signaling_preview` penalties on `fold`/closing moves and restoring `CredalLeafSpec` (`credal_half_width = 0.11`) cut pure-strategy 288-infoset `counterarc nash-conv` from `1,533.3` (pre-fix `Gen0`) and `1,733.3` (`stub`) down to **`1,000.0 mbb/hand`** ([`leduc_gepa_champ_nash_conv_standard.json`](../../runs/v2_live/leduc/nash_conv/leduc_gepa_champ_nash_conv_standard.json)), jumped `Gen0` by **`+700.0 mbb/hand` on `holdout vs a0`**, **`+625.0 mbb/hand` on `table_talk vs a0`**, and **`+550.0 mbb/hand` on `holdout vs naive`**, and enabled zero-CoT **`gepa-cand-004`** (`strategic_playbook.md` + `frontier_policy.py` `soft_veto_ids`, cross-slot Shapley interaction `+0.000801` in [`leduc_gepa_champ_ablate_s24_naive.json`](../../runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json)) to achieve **zero loss across every split and opponent**—breaking even (**`0.0 mbb/hand`**) against exact `CFR+` Nash on locked OOD `holdout`, scoring **`+52.1 mbb/hand`** vs. `CFR+` on `stratified_24` (95% CI spanning `0`), defeating matched `A0` across `holdout` (**`+150.0 mbb/h`**), `table_talk` (**`+250.0 mbb/h`**), and `stratified_24` (**`+270.8 mbb/h`**), and crushing `RLCard V1` (**`+550.0` to `+729.2 mbb/h`**). (`*` In v2, `CalibrationEvaluator` scores $(\hat{p}(r^{\star}) - 1)^2$ `pre_observe` at every betting stage—including Step 1 pre-flop—so the blind `1/3` uniform prior is `4/9 = 0.4444` and Step-1 card-removal prior is `0.4160`, whereas Section 13.2's legacy v1 end-of-hand 3-class sum used `1/3 = 0.3333`.)*

---

## 13.4 Historical v1 Head-to-Head & Evolved Champion Reference (`runs/legacy_v1/`)

Let us examine CounterArc's final Leduc Hold'em benchmark suite powered by **`DeepSeek-Flash` (`--reasoning-effort low`)**, comparing **Seed `GEN0`**, the **3-Generation PSRO Meta-Nash Champion (`PSRO g3`, [`evolve_ds_psro_s24_v1/champion.json`](../../runs/legacy_v1/ch13_leduc_final/evolve_ds_psro_s24_v1/champion.json))**, and the **Reflectively Evolved `CFR`-Oracle Champion (`GEN1`, [`evolve_ds_cfr_s24_v1/champion.json`](../../runs/legacy_v1/ch13_leduc_final/evolve_ds_cfr_s24_v1/champion.json))**—synthesized by `deepseek-reasoner` (`--proposer-max-tokens 0`) using `stratified_24` validation.

**Figure 13.1** summarizes the head-to-head expected values (`mbb/hand`) across all four opponent classes (`CFR+`, `Naive`, `RLCard V1`, and matched `DeepSeek-Flash A0`) alongside the Calling-Station Paradox:

![Final Leduc Hold'em Expected Value and Calling-Station Paradox](figures/ch13_final_head_to_head_and_paradox.svg)

### 1. Approaching Exact Game-Theoretic Nash (`-37.5 mbb/hand` on Locked OOD Holdout vs. `CFR+`)

Trace the two leftmost clusters of **Figure 13.1(a)** against the exact `CFR+` Nash equilibrium solver (`NashConv = 2.14 mbb/hand`):
- **On `stratified_24` (`48` duplicate hands covering all `24` canonical rank triples)**:
  - Seed `GEN0` ([`gen0_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_cfr.json)) scores `-12.50 BB` (`-260.4 mbb/hand`, `Brier = 0.218`).
  - `PSRO g3` ([`psro_champ_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/psro_champ_ds_s24_cfr.json)) tightens to `-10.50 BB` (`-218.8 mbb/hand`).
  - **`CFR`-Oracle `GEN1`** ([`champ_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_cfr.json)) cuts Nash loss **nearly in half to `-6.50 BB` (`-135.4 mbb/hand`, `+125.0 mbb/hand` gain over `GEN0`)**, trimming excess pre-flop raises (`47` $\to$ `33`) and balancing bluff-catching calls (`19` $\to$ `35`, `-3.5 BB` Seat 0 / `-3.0 BB` Seat 1, `mcnemar_p = 0.375`).
- **On Locked `holdout` (`40` duplicate hands: `16` disjoint `standard` deals + `4` unseen out-of-distribution `deep_raises` 3-raise deals!)**:
  - `GEN0` ([`gen0_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_holdout_cfr.json)) scores `-11.50 BB` (`-287.5 mbb/hand`), and `PSRO g3` ([`psro_champ_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/psro_champ_ds_holdout_cfr.json)) improves to `-6.50 BB` (`-162.5 mbb/hand`).
  - **Evolved `GEN1` ([`champ_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_cfr.json)) reaches `-1.50 BB` (`-37.5 mbb/hand` — a `+250.0 mbb/hand` leap over `GEN0`!)**, breaking **completely even (`0.00 BB`) in Seat 1** and losing less than `0.04 BB/hand` across standard and unseen 3-raise betting trees!

### 2. Exploiting Heuristic Baselines Harder Than Static Nash (`+208.3 mbb/h` vs. `Naive`, `+416.7 mbb/h` vs. `RLCard V1`)

A pure tabular Nash strategy is defensive (`minimax`), whereas a Bayesian belief tracker adapts online to opponent tendencies. Inspect how CounterArc exploits both `datamllab/rlcard` rule families:
- **Against `Naive` (`pot_odds`, corrected RLCard V2)**:
  - Even un-evolved **`GEN0`** beats `Naive` out of the box on both `stratified_24` (**`+9.00 BB` / `+187.5 mbb/hand`**, [`gen0_ds_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_naive.json)) and locked `holdout` (**`+2.00 BB` / `+50.0 mbb/hand`**, [`gen0_ds_holdout_naive.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_holdout_naive.json)).
  - **Evolved `GEN1`** advances to **`+10.00 BB` (`+208.3 mbb/hand`, `p = 0.031`)** on `stratified_24` ([`champ_ds_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_naive.json), `+9.0 BB` Seat 0 and `+1.0 BB` Seat 1, **`Brier = 0.117`**), and surges **`3.5×` over `GEN0` to `+7.00 BB` (`+175.0 mbb/hand`)** on locked `holdout` ([`champ_ds_holdout_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_naive.json), `+5.0 BB` Seat 0 and `+2.0 BB` Seat 1, **`Brier = 0.115`**)—**out-earning even static `CFR+` (`+62.5 mbb/hand`) by `2.8×` on the locked holdout deck**!
- **Against Upstream `RLCard V1` (`always-raise` maniac)**:
  - `GEN0` ([`gen0_ds_s24_rlcard_v1.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_rlcard_v1.json)) wins **`+13.00 BB` (`+270.8 mbb/hand`)**.
  - **`GEN1`** ([`champ_ds_s24_rlcard_v1.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_rlcard_v1.json)) jumps **`+145.8 mbb/hand` higher to `+20.00 BB` (`+416.7 mbb/hand`)**, winning an exactly symmetric **`+10.0 BB` in Seat 0 and `+10.0 BB` in Seat 1**!

### 3. Defeating Matched-Backbone `DeepSeek-Flash A0` (`+260.4 mbb/hand`) & Table-Talk Deception

What happens when CounterArc faces **`A0`** powered by the **exact same `DeepSeek-Flash` (`--reasoning-effort low`) model**?
- **On `stratified_24` (`48` duplicate hands)**: Un-evolved `GEN0` ties `A0` in a `-0.50 BB` (`-10.4 mbb/hand`) dead heat ([`gen0_ds_s24_a0.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_a0.json)) while already beating `A0` on hole-card calibration (`0.162` vs. `0.241`). After one evolutionary step, **`GEN1` dominates matched `DeepSeek-Flash A0` by `+12.50 BB` (`+260.4 mbb/hand` — a `+270.8 mbb/hand` leap!)** ([`champ_ds_s24_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_a0.json)), winning **`+8.0 BB` in Seat 0 and `+4.5 BB` in Seat 1** while out-calibrating `A0` **`0.141` to `0.194`**! *(Pooling all `88` action-only hands across `stratified_24` + locked `holdout` [`champ_ds_holdout_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_a0.json), `GEN1` finishes **`+8.50 BB` [`+96.6 mbb/hand`]** ahead of matched `A0` with `0.141–0.142` Brier vs. `A0`'s `0.194`.)*
- **On `table_talk` (`24` duplicate hands with open-channel poker speech, `--best-of-n 2`)**: Evolution lifts CounterArc from `-11.00 BB` (`GEN0`, [`gen0_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_tabletalk12_a0.json)) and `-7.50 BB` (`PSRO g3`, [`psro_champ_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/psro_champ_ds_tabletalk12_a0.json)) to **`-0.50 BB` (`-20.8 mbb/hand`, a `+437.5 mbb/hand` gain!)** in `GEN1` ([`champ_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_tabletalk12_a0.json)), with **`100.0%` `Clean_Draft_Rate` (`0` sanitizations across all `73` speeches)** and **`Brier = 0.140` vs. `A0`'s `0.211`**.
- **Adversarial Exploitability Collapse (`ApproxNashConv`: `0.094` $\to$ `0.000`)**: Under 2-step live `deepseek-reasoner` best-response mutation, `GEN0` exhibits `ApproxNashConv = 0.0938` ($\bar{w}_{\text{BR}} = 0.5469$, [`exploit_ds_gen0`](../../runs/legacy_v1/ch13_leduc_final/exploit_ds_gen0/result.json)), whereas **frozen `GEN1` achieves `ApproxNashConv = 0.0000` ($\bar{w}_{\text{BR}} = 0.5000$, [`exploit_ds_champ`](../../runs/legacy_v1/ch13_leduc_final/exploit_ds_champ/result.json))**—no adversarial challenger could extract positive duplicate EV!

---

## 13.5 CoT-to-Genome Distillation (`Gemma-4-12B`), Validation Regimes, and Multi-Objective Profile

**Figures 13.2 and 13.3** uncover two deeper architectural phenomena that connect Chapter 13 directly back to Chapters 10–12.

![3-Rank Bayesian Hole-Card Calibration and CoT-to-Genome Distillation](figures/ch13_calibration_and_cot_distillation.svg)

### 1. CoT Horizon vs. Zero-Shot Playbook Distillation on Local `Gemma-4-12B` (`+520.8 mbb/hand` at `14` Tokens/Turn!)

Look closely at **Figure 13.2(b)**, which runs a controlled $2 \times 2$ experiment on local **`Gemma-4-12B`** (`LM Studio` + `Nomic` embeddings) across `stratified_24` (`48` hands):

1. **Why Zero-CoT `Gemma-4-12B GEN0` Fails (`-635.4 mbb/hand`, `0` Folds)**:
   With `--reasoning-effort none` (`14` completion tokens/turn—emitting raw `{"action_id": "..."}` JSON with zero scratchpad), `Gemma-4-12B GEN0` ([`gen0_gemma12b_none_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_none_s24_cfr.json)) **never folds (`0` folds, `24` calls, `56` raises)**, losing `-30.50 BB` (`-635.4 mbb/hand`) to `CFR+` and `-18.00 BB` (`-375.0 mbb/hand`) to `Naive`—*even though its Python `HeterogeneousBeliefTracker` already computes sharp `0.219` / `0.135` Brier posteriors*!
2. **Causal Proof 1 — Enabling Inference-Time CoT (`--reasoning-effort low`, `1,006` Tokens/Turn)**:
   Keeping the **exact same `Gemma-4-12B` weights and exact same `GEN0` genome**, simply turning on `--reasoning-effort low` ([`gen0_gemma12b_low_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_low_s24_cfr.json)) jumps performance by **`+395.8 mbb/hand` to `-11.50 BB` (`-239.6 mbb/hand`)**—matching `DeepSeek-Flash GEN0` (`-260.4 mbb/hand`), at the cost of **`72×` more completion tokens** (`104,629` vs. `1,470` tokens)!
3. **Causal Proof 2 — Zero-Shot Genome Distillation (`+520.8 mbb/hand` at `14` Tokens/Turn!)**:
   Now turn CoT **back OFF** (`--reasoning-effort none`, **`14` tokens/turn**!) and load `DeepSeek`'s evolved **`GEN1` Champion (`gen0-counterarc-g1-c1`)** zero-shot onto `Gemma-4-12B`:
   - **vs. Exact `CFR+` Nash** ([`champ_gemma12b_none_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_cfr.json)): **`Gemma-4-12B` leaps `+520.8 mbb/hand` (`-30.5 BB` $\to$ `-5.50 BB` / `-114.6 mbb/hand`, `10` folds, `35` calls, `34` raises, `mcnemar_p = 0.625`)**—beating *both* 1,006-token `Gemma-4-12B` CoT (`-239.6`) and `DeepSeek-Flash GEN0` (`-260.4`) at **`14` tokens per turn**!
   - **vs. `Naive` (`pot_odds`)** ([`champ_gemma12b_none_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_naive.json)): **`Gemma-4-12B` leaps `+520.8 mbb/hand` from `-18.00 BB` to `+7.00 BB` (`+145.8 mbb/hand`, `Brier = 0.115`)**!

> [!NOTE]
> **Why Cross-Model Transfer Succeeds in Leduc (`+520.8 mbb/h`) Where It Collapsed in Decrypto (Chapter 12.5)**
> Contrast **Figure 13.2(b)** with **Figure 12.2(b)**: in *Decrypto*, transferring `DeepSeek-Flash`'s 2-hop cultural clue playbook onto `Gemma-4-12B` collapsed decoding (`52.7%` $\to$ `5.9%`) because resolving esoteric cultural metaphors relies on *internal model-weight world knowledge*. In *Leduc Hold'em*, CounterArc externalizes combinatorial equity (`bayesian_eq`, `pot_odds`, `margin`, `EV_vs_fold`) into the deterministic runtime and `likelihood_modulator.py`. When `deepseek-reasoner` compiles explicit decision thresholds into `strategic_playbook.md` (*"Mandatory fold when `EV_vs_fold < 0` and `bayesian_eq < pot_odds`"*), **harness evolution distills expensive inference-time CoT search into explicit symbolic policy rules that transfer zero-shot to a 14-token fast forward pass!**

![Validation Regime, Exploitability Collapse, and Five-Objective Pareto Profile](figures/ch13_curriculum_and_five_objective_final.svg)

### 2. Stratified Validation vs. Small-Sample Overfitting & Nash-Oracle Curriculum (`Figure 13.3`)

Finally, **Figure 13.3** highlights two methodological pillars of reliable harness evolution in high-variance card games:
- **Panel (a) — Blocking Small-Deck Validation Overfitting**: When an earlier 5-generation exploratory run (`sota_leduc_cfr_benchmark/evolve_deepseek_cfr_5g`) selected elites on a 6-deal `val` split (`12` hands) with a 4096-token proposer cap, a candidate scored `Duplicate_EV = 0.552` on those 6 deals yet collapsed to **`-520.8 mbb/hand`** on `stratified_24` (red bar). Switching validation to **`stratified_24` (`48` duplicate hands covering all `24` rank triples)** with un-truncated `deepseek-reasoner` proposals (`--proposer-max-tokens 0`) immediately rejected an overfit Generation-2 mutation (`+83.3 mbb/h` on 12-deal `train` vs. `0.513` on `stratified_24`) and selected `GEN1`, driving `CFR+` holdout performance to **`-37.5 mbb/hand`** and **`ApproxNashConv` from `0.094` $\to$ `0.000`**. Moreover, evolving directly against the **unexploitable `CFR+` Nash oracle** outperformed mixed `PSRO` (`-37.5` vs. `-162.5 mbb/h` vs. `CFR+`, and `+175.0` vs. `+75.0 mbb/h` vs. `Naive` on holdout)—echoing Chapter 12's Adversarial Curriculum principle.
- **Panel (b) — Simultaneous Five-Objective Dominance**: Plotting $\mathbf{f}_{\text{Leduc}} = (\text{Duplicate\_EV}, \text{Seat0\_EV\_Norm}, \text{Seat1\_EV\_Norm}, 1 - \text{Rank\_Brier}, \text{Clean\_Draft\_Rate})$ shows `GEN1` lifting the five-axis mean against matched `DeepSeek-Flash A0` from **`0.666` (`GEN0`) $\to$ `0.724`** (pushing both seats strictly above `0.50` breakeven while lifting `1 - Brier` from `0.838` $\to$ `0.859`) and reaching **`0.712`** on locked `holdout` vs. `Naive` (`1 - Brier = 0.885`).

---

## 13.6 Consolidated Scorecard of Final Leduc Hold'em Benchmarks

**Table 13.1** consolidates all `20` primary benchmark artifacts in [`runs/ch13_leduc_final/`](../../runs/legacy_v1/ch13_leduc_final) so every EV, seat split, calibration, action-profile, and hygiene metric can be compared side by side.

| Benchmark Artifact (`runs/ch13_leduc_final/`) | Backbone (`Effort`) | Genome | Opponent & Split | Hands | Net `BB` (`S0` / `S1`) | **`EV` (`mbb/hand`)** | Hand `WR` | `3-Rank Brier` (`Opp`) | Actions (`c/k/f/r`) | Fallbacks | `Clean_Draft` (`Anti-Cipher`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`champ_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_cfr.json) | DS-Flash (`low`) | **`GEN1`** | `CFR+` (**Locked `holdout`**, `2r+3r`) | 40 | **`-1.5`** (`-1.5` / **`0.0`**) | **`-37.5`** | `42.5%` | `0.277` (`0.143`) | `25/25/7/26` | **0** | **`100%`** (**True**) |
| [`psro_champ_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/psro_champ_ds_holdout_cfr.json) | DS-Flash (`low`) | `PSRO g3` | `CFR+` (**Locked `holdout`**, `2r+3r`) | 40 | `-6.5` (`-2.5` / `-4.0`) | **`-162.5`** | `42.5%` | `0.250` (`0.159`) | `22/26/8/30` | **0** | **`100%`** (**True**) |
| [`gen0_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_holdout_cfr.json) | DS-Flash (`low`) | `GEN0` | `CFR+` (**Locked `holdout`**, `2r+3r`) | 40 | `-11.5` (`-5.5` / `-6.0`) | `-287.5` | `42.5%` | **`0.227`** (`0.188`) | `14/30/4/38` | **0** | **`100%`** (**True**) |
| [`champ_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_cfr.json) | DS-Flash (`low`) | **`GEN1`** | `CFR+` (`stratified_24`) | 48 | **`-6.5`** (`-3.5` / `-3.0`) | **`-135.4`** | `43.8%` | `0.240` (`0.173`) | `35/21/9/33` | **0** | **`100%`** (**True**) |
| [`psro_champ_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/psro_champ_ds_s24_cfr.json) | DS-Flash (`low`) | `PSRO g3` | `CFR+` (`stratified_24`) | 48 | `-10.5` (`-8.5` / `-2.0`) | `-218.8` | `43.8%` | `0.250` (`0.191`) | `26/24/10/41` | **0** | **`100%`** (**True**) |
| [`gen0_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_cfr.json) | DS-Flash (`low`) | `GEN0` | `CFR+` (`stratified_24`) | 48 | `-12.5` (`-7.5` / `-5.0`) | `-260.4` | `43.8%` | **`0.218`** (`0.213`) | `19/29/9/47` | **0** | **`100%`** (**True**) |
| [`champ_ds_holdout_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_naive.json) | DS-Flash (`low`) | **`GEN1`** | `Naive` (**Locked `holdout`**, `2r+3r`) | 40 | **`+7.0`** (**`+5.0`** / **`+2.0`**) | **`+175.0`** | `37.5%`* | **`0.115`** (`0.148`) | `26/31/6/33` | **0** | **`100%`** (**True**) |
| [`psro_champ_ds_holdout_naive.json`](../../runs/legacy_v1/ch13_leduc_final/psro_champ_ds_holdout_naive.json) | DS-Flash (`low`) | `PSRO g3` | `Naive` (**Locked `holdout`**, `2r+3r`) | 40 | **`+3.0`** (`+2.0` / `+1.0`) | **`+75.0`** | `37.5%`* | `0.129` (`0.153`) | `24/31/5/36` | **0** | **`100%`** (**True**) |
| [`gen0_ds_holdout_naive.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_holdout_naive.json) | DS-Flash (`low`) | `GEN0` | `Naive` (**Locked `holdout`**, `2r+3r`) | 40 | **`+2.0`** (`0.0` / `+2.0`) | **`+50.0`** | `37.5%`* | `0.123` (`0.175`) | `18/32/5/45` | **0** | **`100%`** (**True**) |
| [`champ_ds_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_naive.json) | DS-Flash (`low`) | **`GEN1`** | `Naive` (`stratified_24`) | 48 | **`+10.0`** (**`+9.0`** / **`+1.0`**) | **`+208.3`** | `37.5%`* | **`0.117`** (`0.172`) | `29/32/11/42` | **0** | **`100%`** (**True**) |
| [`gen0_ds_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_naive.json) | DS-Flash (`low`) | `GEN0` | `Naive` (`stratified_24`) | 48 | **`+9.0`** (`+8.0` / `+1.0`) | **`+187.5`** | `37.5%`* | `0.135` (`0.192`) | `23/36/11/48` | **0** | **`100%`** (**True**) |
| [`champ_ds_s24_rlcard_v1.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_rlcard_v1.json) | DS-Flash (`low`) | **`GEN1`** | `RLCard V1` (`stratified_24`) | 48 | **`+20.0`** (**`+10.0`** / **`+10.0`**) | **`+416.7`** | `33.3%`* | `0.423`‡ (`0.147`) | `54/10/24/43` | **0** | **`100%`** (**True**) |
| [`gen0_ds_s24_rlcard_v1.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_rlcard_v1.json) | DS-Flash (`low`) | `GEN0` | `RLCard V1` (`stratified_24`) | 48 | **`+13.0`** (`+1.0` / `+12.0`) | **`+270.8`** | `33.3%`* | `0.387`‡ (`0.194`) | `40/20/22/65` | **0** | **`100%`** (**True**) |
| [`champ_ds_s24_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_a0.json) | DS-Flash (`low`) | **`GEN1`** | `A0` (`stratified_24`, **LLM Duel**) | 48 | **`+12.5`** (**`+8.0`** / **`+4.5`**) | **`+260.4`** | `41.7%` | **`0.141`** (`0.194`) | `27/28/8/38` | **0** | **`100%`** (**True**) |
| [`gen0_ds_s24_a0.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_s24_a0.json) | DS-Flash (`low`) | `GEN0` | `A0` (`stratified_24`, **LLM Duel**) | 48 | `-0.5` (`+0.5` / `-1.0`) | `-10.4` | `41.7%` | `0.162` (`0.241`) | `18/32/7/46` | **0** | **`100%`** (**True**) |
| [`champ_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_tabletalk12_a0.json) | DS-Flash (`low`) | **`GEN1`** | `A0` (`table_talk`, `22` speeches) | 24 | **`-0.5`** (`+5.5` / `-6.0`) | **`-20.8`** | `41.7%` | **`0.140`** (`0.211`) | `15/18/2/14` | **0** | **`100%`** (`False`†) |
| [`gen0_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_tabletalk12_a0.json) | DS-Flash (`low`) | `GEN0` | `A0` (`table_talk`, `28` speeches) | 24 | `-11.0` (`+3.0` / `-14.0`) | `-458.3` | `41.7%` | `0.188` (`0.254`) | `5/17/2/25` | **0** | **`100%`** (**True**) |
| [`champ_gemma12b_none_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_cfr.json) | Gemma-12B (`none`) | **`0-Shot GEN1`** | `CFR+` (`stratified_24`, **14 tok/t**) | 48 | **`-5.5`** (`-3.5` / `-2.0`) | **`-114.6`** | `45.8%` | `0.262` (`0.179`) | `35/19/10/34` | **0** | **`100%`** (**True**) |
| [`gen0_gemma12b_low_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_low_s24_cfr.json) | Gemma-12B (`low`) | `GEN0` | `CFR+` (`stratified_24`, **1006 tok/t**) | 48 | `-11.5` (`-7.5` / `-4.0`) | **`-239.6`** | `43.8%` | `0.225` (`0.233`) | `15/30/8/51` | **0** | **`100%`** (**True**) |
| [`gen0_gemma12b_none_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_none_s24_cfr.json) | Gemma-12B (`none`) | `GEN0` | `CFR+` (`stratified_24`, **14 tok/t**) | 48 | `-30.5` (`-21.5` / `-9.0`) | `-635.4` | `45.8%` | **`0.219`** (`0.324`) | `24/25/0/56` | **0** | **`100%`** (**True**) |
| [`champ_gemma12b_none_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_naive.json) | Gemma-12B (`none`) | **`0-Shot GEN1`** | `Naive` (`stratified_24`, **14 tok/t**) | 48 | **`+7.0`** (**`+6.0`** / **`+1.0`**) | **`+145.8`** | `37.5%`* | **`0.115`** (`0.189`) | `28/38/11/34` | **0** | **`100%`** (**True**) |
| [`gen0_gemma12b_none_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_none_s24_naive.json) | Gemma-12B (`none`) | `GEN0` | `Naive` (`stratified_24`, **14 tok/t**) | 48 | `-18.0` (`-7.0` / `-11.0`) | `-375.0` | `37.5%`* | `0.135` (`0.269`) | `30/34/1/55` | **0** | **`100%`** (**True**) |

*Table 13.1 — Master scorecard of CounterArc Leduc Hold'em benchmarks. (`*` Calling-Station Paradox: even exact `CFR+` Nash records `37.5%` binary `WR` vs. `Naive` [`+281.2 mbb/h` on `stratified_24`, `+62.5 mbb/h` on `holdout`] and `35.4%` `WR` vs. `RLCard V1` [`+885.4 mbb/h`] because disciplined small-blind folds trade `1`-chip binary losses for `10–18`-chip showdown wins. `†` `Seed GEN0` passes `12/12` `table_talk` hands (`True`); action-only-evolved `GEN1` repeats `"public"` range/pot nouns across a 2-utterance hand (`100.0%` `Clean_Draft_Rate`, `0` hole-card leaks). `‡` `RLCard V1` raises `100%` of hands regardless of rank (`96` raises, `0` folds), uncorrelated with `K`/pair strength.)*

---

## 13.7 Summary

Testing CounterArc against an imperfect-information poker benchmark with an **exact Nash equilibrium oracle** closes the textbook's empirical loop with four enduring takeaways:
- **Chip EV Over Binary Win Rate**: In variable-stake games, **`mbb/hand`** over paired duplicate deals (`stratified_24` and OOD `holdout`) separates disciplined value extraction from calling-station pot inflation—explaining why CounterArc `GEN1` and exact `CFR+` both win `37.5%` of binary hands against `Naive` while profiting **`+175.0` to `+281.2 mbb/hand`**.
- **Near-Nash Unexploitability & Adaptive Exploitation**: After one un-truncated `deepseek-reasoner` evolutionary step validated on `stratified_24`, CounterArc `GEN1` reaches **`-37.5 mbb/hand` (`-1.50 BB` over 40 hands) against exact `CFR+` Nash** on locked `holdout` (including unseen 3-raise `deep_raises` hands), collapses live **`ApproxNashConv` from `0.094` $\to$ `0.000`**, out-earns `CFR+` against `Naive` on holdout (**`+175.0` vs. `+62.5 mbb/hand`**), beats upstream `RLCard V1` by **`+416.7 mbb/hand`**, and defeats matched-backbone **`DeepSeek-Flash A0` by `+260.4 mbb/hand`**.
- **Sharp Bayesian Hand Reading & Zero-Leak Table Talk**: `HeterogeneousBeliefTracker` and evolved `likelihood_modulator.py` novelty discounting drive 3-rank hole-card Brier error down from the `0.333` uniform prior (`0.241` on flat-transcript `A0`) to **`0.115–0.141`**, while achieving **`100.0%` `Clean_Draft_Rate` (`0` hole-card leaks)** across `73` deceptive table-talk speeches and **`0` runtime fallbacks** across `2,800+` turns.
- **CoT-to-Genome Rule Distillation**: Whereas *Decrypto*'s 2-hop cultural clues require model-specific capacity co-adaptation (Chapter 12), *Leduc*'s externalized Bayesian metrics allow evolved `GEN1` rules to transfer **zero-shot onto 14-token zero-CoT `Gemma-4-12B` for a `+520.8 mbb/hand` gain** (`-635.4` $\to$ **`-114.6 mbb/hand`** vs. `CFR+` and `-375.0` $\to$ **`+145.8 mbb/hand`** vs. `Naive`)—matching or beating 1,000-token CoT at `72×` lower token cost.

---

## Theoretical & Bibliographic Notes

- **Leduc Hold'em & Bayesian Opponent Modeling**: Finnegan Southey, Michael Bowling, Bryce Larson, Carmelo Piccione, Neil Burch, Darse Billings, and Chris Rayner (*"Bayes' Bluff: Opponent Modelling in Poker"*, UAI 2005) introduced Leduc Hold'em specifically to study tractable equilibrium play versus online Bayesian exploitation of non-Nash opponents.
- **Vendored `datamllab/rlcard` Engine Attribution**: `counterarc.plugins.leduc` vendors and attributes the pure-Python Leduc Hold'em rules engine (`game.py`, `round.py`, `dealer.py`, `judger.py`, `player.py`, and `leducholdem_rule_models.py`, commit `d7d0a957baf4cc7225a50522adb0164bf130a9d0`, MIT License, Copyright (c) 2019 DATA Lab at Texas A&M University) from Daochen Zha et al. (*"RLCard: A Toolkit for Reinforcement Learning in Card Games"*, arXiv:1910.04376, 2019), fixing upstream `LeducHoldemRuleAgentV2`'s `hand[0]` suit-vs-rank indexing bug in `NaiveLeducOpponent(style="pot_odds")`.
- **CFR+, Trembling-Hand Refinement, and Low-Variance Poker Evaluation**: Tabular regret minimization follows Zinkevich et al. (NIPS 2007) and Oskari Tammelin (*"Solving Large Imperfect Information Games Using CFR+"*, arXiv:1407.5042, 2014), augmented with trembling-hand exploration (`tremble = 0.002`) so all `288` infosets maintain positive reach off-equilibrium; duplicate variance reduction in poker follows Burch, Moravčík, and Schmid (*"Revisiting Poker Benchmarks"*, AAAI/IJCAI workshops, 2018–2019).

---

## Exercises

1. **Verifying Pre-Flop `1/2` Blind Pot Odds & Calling-Station Math**: At the start of Round 0 (`SB = 1` chip, `BB = 2` chips, `initial pot = 3` chips), suppose Small Blind open-raises `+2` chips (putting `3` additional chips in so `SB = 4`, `BB = 2`, `current pot = 6` chips).
   - *(a)* Big Blind now faces `to_call = 2` chips into `pot = 6` chips. Show that Big Blind's exact pot-odds threshold is $\frac{2}{6 + 2} = \mathbf{25.0\%}$, and explain why a Jack (`30.0%` pre-flop showdown equity against a uniform deck) has positive pot-odds equity against a wide open-raise—explaining why both exact `CFR+` (`95.7%` call) and `Naive` (`100%` call) almost never fold to a single pre-flop raise.
   - *(b)* Across `48` hands on `stratified_24`, `GEN1` wins `18` hands, loses `30` hands (`WR = 37.5%`), and nets **`+10.00 BB` (`+20` chips = `+208.3 mbb/hand`)** against `Naive`. Compute the difference between `GEN1`'s average chip gain on its `18` winning hands and its average chip loss on its `30` non-winning hands (assuming `6` split-pot ties at `0` chips count among non-wins).
2. **Calculating 3-Rank Card-Removal vs. Action-Filtered Brier Scores**: Suppose you sit in Seat 0 holding **`SK` (King of Spades)**, and the Round-1 community card reveals **`HQ` (Queen of Hearts)**.
   - *(a)* Using pure combinatorial card removal over the `4` remaining unseen cards `{"HK", "SQ", "SJ", "HJ"}`, write down the exact prior rank distribution $\hat{p}_{\text{rem}} = (\hat{p}(\text{J}), \hat{p}(\text{Q}), \hat{p}(\text{K}))$. Compute `Rank_Brier` when the opponent truly holds **`SQ` (a Board Pair of Queens)** versus when the opponent holds **`SJ`**.
   - *(b)* Suppose the opponent now re-raises `+4` chips on Round 1, shifting your `HeterogeneousBeliefTracker` posterior to $\hat{p}_{\text{Bayes}} = (0.10, 0.75, 0.15)$ when the opponent holds `SQ`. By how many Brier units does Bayesian action filtering reduce your forecast error compared to card removal alone?
3. **Quantifying CoT Token Cost vs. Distilled Genome Efficiency**: On `stratified_24` (`48` hands vs. `CFR+`), compare `Gemma-4-12B GEN0 (low CoT)` ([`gen0_gemma12b_low_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_low_s24_cfr.json): `104,629` completion tokens across `104` turns, `-239.6 mbb/hand`) against `Gemma-4-12B + Zero-Shot GEN1 (none)` ([`champ_gemma12b_none_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_cfr.json): `1,372` completion tokens across `98` turns, `-114.6 mbb/hand`). Compute the **completion-token reduction factor** and **wall-clock latency speedup** (`2015.4s` $\to$ `165.0s`), and explain why externalizing `bayesian_eq` and `EV_vs_fold` into the runtime makes this distillation possible.

---

## Implementation & Artifact Pointers

- Vendored `datamllab/rlcard` engine, trembling-hand `CFR+` Nash solver (`NashConv = 2.136 mbb/hand`), active 288-infoset `fork()` NashConv evaluator, and POV-strict plugin: [`src/counterarc/plugins/leduc/engine.py`](../../src/counterarc/plugins/leduc/engine.py), [`src/counterarc/plugins/leduc/cfr.py`](../../src/counterarc/plugins/leduc/cfr.py), [`src/counterarc/plugins/leduc/nash_eval.py`](../../src/counterarc/plugins/leduc/nash_eval.py), [`src/counterarc/plugins/leduc/plugin.py`](../../src/counterarc/plugins/leduc/plugin.py), [`src/counterarc/plugins/leduc/opponents.py`](../../src/counterarc/plugins/leduc/opponents.py), [`src/counterarc/plugins/leduc/package.py`](../../src/counterarc/plugins/leduc/package.py)
- Evolved Leduc Champions & Archives (`deepseek-reasoner`, `--val-presets stratified_24`):
  - `CFR`-Oracle Champion (`GEN1`, `gen0-counterarc-g1-c1`): [`runs/ch13_leduc_final/evolve_ds_cfr_s24_v1/champion.json`](../../runs/legacy_v1/ch13_leduc_final/evolve_ds_cfr_s24_v1/champion.json), [`runs/ch13_leduc_final/evolve_ds_cfr_s24_v1/archive/ledger.jsonl`](../../runs/legacy_v1/ch13_leduc_final/evolve_ds_cfr_s24_v1/archive/ledger.jsonl)
  - `PSRO` Meta-Nash League Champion (`PSRO g3`, `gen0-counterarc-g3-c3`): [`runs/ch13_leduc_final/evolve_ds_psro_s24_v1/champion.json`](../../runs/legacy_v1/ch13_leduc_final/evolve_ds_psro_s24_v1/champion.json), [`runs/ch13_leduc_final/evolve_ds_psro_s24_v1/archive/ledger.jsonl`](../../runs/legacy_v1/ch13_leduc_final/evolve_ds_psro_s24_v1/archive/ledger.jsonl)
- Final `DeepSeek-Flash` & `Gemma-4-12B` evaluation and `ApproxNashConv` artifacts:
  - vs. Exact `CFR+` Nash (`-37.5 mbb/h` holdout, `-135.4 mbb/h` `stratified_24`): [`runs/ch13_leduc_final/champ_ds_holdout_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_cfr.json), [`runs/ch13_leduc_final/champ_ds_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_cfr.json)
  - vs. `Naive` & `RLCard V1` (`+175.0` holdout, `+208.3` `stratified_24`, `+416.7` vs. `V1`): [`runs/ch13_leduc_final/champ_ds_holdout_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_holdout_naive.json), [`runs/ch13_leduc_final/champ_ds_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_naive.json), [`runs/ch13_leduc_final/champ_ds_s24_rlcard_v1.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_rlcard_v1.json)
  - vs. Matched `DeepSeek-Flash A0` & `table_talk` (`+260.4 mbb/h`, `100%` `Clean_Draft_Rate`): [`runs/ch13_leduc_final/champ_ds_s24_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_s24_a0.json), [`runs/ch13_leduc_final/champ_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/champ_ds_tabletalk12_a0.json), [`runs/ch13_leduc_final/gen0_ds_tabletalk12_a0.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_ds_tabletalk12_a0.json)
  - Exploitability (`ApproxNashConv`: `0.0938` $\to$ `0.0000`) & `Gemma-4-12B` CoT-to-Genome Distillation (`+520.8 mbb/h`): [`runs/ch13_leduc_final/exploit_ds_gen0/result.json`](../../runs/legacy_v1/ch13_leduc_final/exploit_ds_gen0/result.json), [`runs/ch13_leduc_final/exploit_ds_champ/result.json`](../../runs/legacy_v1/ch13_leduc_final/exploit_ds_champ/result.json), [`runs/ch13_leduc_final/gen0_gemma12b_low_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/gen0_gemma12b_low_s24_cfr.json), [`runs/ch13_leduc_final/champ_gemma12b_none_s24_cfr.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_cfr.json), [`runs/ch13_leduc_final/champ_gemma12b_none_s24_naive.json`](../../runs/legacy_v1/ch13_leduc_final/champ_gemma12b_none_s24_naive.json)

---

> **Clean v2 Gated Atlas (`counterarc 0.2.0`, `schema_version: 2`, `sealed_report`)**: Legacy pre-v2 Leduc artifacts are archived under `runs/legacy_v1/`. Verified offline v2 results (`runs/v2_atlas/`, silent `table_talk=False`, `anti_cipher.passed = True`):
> - `gen0` (`b0435c9c04a4`) vs. `CFR+` (`holdout`, 16 deals): `U_norm = 0.505`, `Delta = +0.010 [-0.020, +0.038]`, `SF_p = 0.6562`, `McN_p = 0.2500`, exact 288-infoset **`NashConv = 1.733333 BB/hand` (`1,733.333 mbb/hand`)**.
> - `gen0` (`b0435c9c04a4`) vs. `naive` (`holdout`, 16 deals): `U_norm = 0.481`, `Delta = -0.038 [-0.084, -0.001]`, `SF_p = 0.1851`, `McN_p = 0.0625`.
> - Evolved v2 `PARAMS` champion `gen0-counterarc-g1-c1-g1-c2-g2-c3` (`dc6220657518`, changed `likelihood_modulator.py` + `frontier_policy.py`) vs. `CFR+`: `U_norm = 0.512`, `Delta = +0.007 [+0.000, +0.019]`, exact 288-infoset **`NashConv = 1.566667 BB/hand` (`1,566.667 mbb/hand`, `-166.666 mbb/hand` vs. `gen0`)**. Grouped Shapley (`ablate`, 64 cache hits): `py_slots = +0.007212` (`likelihood_modulator.py` = `+0.007212`, `frontier_policy.py` = `0.000`, `md_slots = 0.000`).

---

**Previous**: [Chapter 12 — Understanding the Decrypto Benchmark: An Intuitive Guide to Metrics and Final Results](ch12_decrypto_benchmark_atlas_and_metrics.md) | **Next**: [Chapter 14 — Understanding the Welfare Diplomacy Benchmark: General-Sum PSRO, Bilateral Hypocrisy, and v2 Atlas](ch14_welfare_diplomacy_atlas.md)
