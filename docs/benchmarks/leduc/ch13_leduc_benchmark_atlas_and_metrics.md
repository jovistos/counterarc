# Chapter 13: Understanding the Leduc Hold'em Benchmark — An Intuitive Guide to Poker EV, Exact Nash Oracles, and v2.2 Results

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Interpret every metric in a CounterArc *Leduc Hold'em* (`schema_version: 2`) scorecard from first principles—understanding why imperfect-information betting games measure **Expected Value in milli-big-blinds per hand (`mbb/hand`)** and normalized duplicate utility (`U_norm`) rather than binary hand win rate (`WR`), and how the **Calling-Station & Maniac Paradox** allows an agent with a **`37.5%` binary `WR`** to win **`+687.5 mbb/hand` (`+33.0 BB`)**.
> 2. Ground empirical zero-CoT LLM poker performance against **two exact game-theoretic yardsticks**: head-to-head duplicate EV against an **Exact Tabular `CFR+` Nash Equilibrium Oracle** (`NashConv = 2.14 mbb/hand`) across `stratified_24` and out-of-distribution `3-raise` `holdout` deals, and full-tree **Exact 288-Infoset `NashConv`** (`counterarc nash-conv`, measuring both mixed policies under `--frontier-mix-tau 0.045` and pure deterministic `argmax` policies at `tau = 0.0`).
> 3. Read CounterArc's **Per-Step True-Rank Brier Error (`Step Brier`)** along its exact proper-scoring-rule scale from `0.000` (omniscience) to **`0.4444` (`4/9`, blind `1/3` uniform prior)** and **`0.4160` (pre-flop card-removal prior)**—tracking how scale-invariant Bayesian prior-predictive surprisal drives live hole-card tracking down to **`0.3325` (`0.3227` in Seat 1)**.
> 4. Synthesize CounterArc `v2.2`'s live zero-CoT (`deepseek-flash`, `--reasoning-effort none`) results across **`Gen0` (`b0435c9c04a4`)** and **6-Step Single-Slot `GEPA` PSRO Champion (`gepa-cand-002`, `c4fa02b3bd4d`)**: statistical Nash parity against `CFR+` (**`+10.4 mbb/hand` on `stratified_24`**, **`-37.5 mbb/hand` on OOD `holdout`**; **`+325.0 mbb/hand`** on `Gen0` `holdout`), **`576.9 mbb/hand` mixed / `733.3 mbb/hand` pure `argmax` `NashConv`**, **`+562.5 mbb/hand` (`p = 0.0312`)** in verified open-channel `table_talk`, **`+687.5 mbb/hand` (`p = 0.0332`)** vs. `RLCard V1`, **`+83.3 mbb/hand`** vs. `Naive` (`tau = 0.0`), and Python-led `.py`-vs-`.md` Slot Shapley attribution (`leaf_evaluator.py = +0.01242`).

> [!NOTE]
> **`v2.2` Live Gated Benchmark Suite (`counterarc 0.2.0`, `schema_version: 2`)**: Every empirical result in this chapter comes exclusively from the latest `v2.2` zero-CoT live benchmark campaign (`deepseek-flash`, `--reasoning-effort none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`) stored under [`runs/v2_live/leduc/`](../../../runs/v2_live/leduc/). All `10/10` `sealed_report` runs—`8/8` silent `holdout` artifacts in [`runs/v2_live/leduc/report.md`](../../../runs/v2_live/leduc/report.md) and `2/2` open-channel `table_talk` artifacts in [`runs/v2_live/leduc/table_talk/report.md`](../../../runs/v2_live/leduc/table_talk/report.md)—pass all **6 automated `counterarc build-report` integrity gates**. For concise scorecards and CLI reproduction commands, see **[`README.md`](README.md)**; for published literature syntheses and head-to-head SOTA comparisons, see **[`sota_summary.md`](sota_summary.md)** and **[`sota_comparison.md`](sota_comparison.md)**.

*Chapters 11 and 12 tested CounterArc on coalition social deduction (**Avalon**) and cooperative semantic encryption (**Decrypto**)—domains so combinatorially or linguistically open-ended that no analytical Nash equilibrium exists in closed form. To complete our zero-sum empirical arc, we turn to **Leduc Hold'em Poker** (Southey et al., 2005), wrapping a pure-Python vendored engine from [`datamllab/rlcard`](https://github.com/datamllab/rlcard) (Zha et al., 2019, MIT License).*

*Why is Leduc Hold'em the canonical third pillar of an epistemic multi-agent benchmark? Because its 6-card, 2-street betting tree (`288` information sets) is rich enough to demand **Bayesian card removal, range polarization, pot-odds bluff-catching, value extraction, deceptive table talk, and selective bluffing**—yet compact enough to solve to an **exact tabular `CFR+` Nash equilibrium (`NashConv = 2.14 mbb/hand`)** and traverse exhaustively via `fork()` (`counterarc nash-conv`). For the first time in the textbook, we can measure down to a fraction of a big blind how close a domain-general, zero-CoT LLM epistemic runtime comes to exact game-theoretic optimality.*

---

## 13.1 Outcome, Expected Value & Equilibrium Metrics: Why Poker Counts Chips, Not Hand Wins

Recall the rules of 2-player *Leduc Hold'em* as implemented in `datamllab/rlcard` ([`src/counterarc/plugins/leduc/engine.py`](../../../src/counterarc/plugins/leduc/engine.py)):
- **Deck & Deal**: A 6-card deck containing two suits (`Spades`, `Hearts`) of three ranks (`J < Q < K`). One private hole card is dealt to **Small Blind (`SB`, `1` chip)** and one to **Big Blind (`BB`, `2` chips)**, leaving 4 unseen cards (`initial pot = 3 chips = 1.5 BB`).
- **Two Betting Streets**: **Round 0 (pre-flop)** allows up to `2` raises of `2` chips (`1 BB`). If neither player folds, **1 public community card** is revealed and **Round 1 (post-flop)** opens with the raise size doubled to `4` chips (`2 BB`, up to `2` raises in `standard`, or `3` raises in out-of-distribution `deep_raises` holdout deals).
- **Showdown Ranking**: Pairing the public community card (`Board Pair`) beats every unpaired hand; otherwise high card wins (`K > Q > J`), and identical ranks split the pot (`0.00 BB` net payoff).

Let us build a rock-solid tabletop intuition for the five outcome and game-theoretic metrics on a `v2.2` Leduc scorecard.

### 1. Expected Value in Milli-Big-Blinds per Hand (`mbb/hand`), `U_norm`, & Paired Duplicate Cancellation

In *Avalon* and *Decrypto*, every match has a binary `{0, 1}` outcome, so win rate `WR` *is* expected utility. In poker, hands vary by more than an order of magnitude in stakes: folding Small Blind pre-flop surrenders **`-0.50 BB` (`-1` chip)**, whereas calling down two or three streets of raises and losing at showdown costs **`-6.50 BB` to `-13.00 BB` (`-13` to `-26` chips)**!

Therefore, the universal currency of computer poker research is **milli-big-blinds per hand (`mbb/hand`)**, paired in CounterArc `schema_version: 2` with bounded normalized utility `U_norm` ($`\in [0, 1]`$, centered at `0.500` breakeven with half-span `13.0 BB` so `U_norm = 0.5 + ΔBB / 26`):

$$
\text{EV}_{\text{mbb/hand}} \;=\; 1000 \times \frac{\sum_{g=1}^{G} \Delta\text{BB}_g}{G}, \qquad \text{ where } 1\text{ BB} = 2\text{ chips}, \; +1000\text{ mbb/hand} = +1.00\text{ BB/hand}.
$$

To eliminate card-deal luck completely, CounterArc evaluates every canonical deal $`d = (c_0, c_1, c_{\text{pub}}, s_{\text{SB}})`$ as a **paired duplicate match** (`2` hands per deal):
- **Hand $`A_d`$ (`candidate_by_faction["player_0"]`, Seat 0)**: CounterArc sits in `player_0` holding $`c_0`$; the opponent sits in `player_1` holding $`c_1`$.
- **Hand $`B_d`$ (`candidate_by_faction["player_1"]`, Seat 1)**: Using the **exact same cards and blind pointer**, the seats swap—CounterArc sits in `player_1` holding $`c_1`$ and the opponent holds $`c_0`$.

If Deal $`d`$ happens to be a brutal "cooler" (`SK` vs. `SQ` on a `HQ` flop!), **both** competitors play both sides of that cooler. Across **`stratified_24`** (`24` canonical deals covering every valid $`(r_0, r_1, r_{\text{pub}})`$ rank triple once $`= 48`$ duplicate hands), **`holdout` (`sealed_report`)** (`20` disjoint deals: `16` `standard` 2-raise + `4` OOD `deep_raises` 3-raise deals $`= 40`$ hands), and **`table_talk` (`sealed_report`)** (`12` open-channel speech deals $`= 24`$ hands), **`0.0 mbb/hand` (`U_norm = 0.500`) is the exact zero-variance equal-skill baseline**, accompanied by paired deal-level bootstrap 95% confidence intervals (`Delta U_norm [95% CI]`), exact paired `sign_flip_p`, and `mcnemar_p`.

### 2. The Calling-Station & Maniac Paradox: Why `37.5%` Binary `WR` Wins `+83` to `+688 mbb/hand`!

If you open a `v2.2` Leduc JSON artifact and inspect `candidate.win_rate` (`WR`) instead of `sums.payoff_bb` (`mbb/hand`), you will run headfirst into one of the most famous traps in game theory—the **Calling-Station & Maniac Paradox**, illustrated in **Figure 13.1(b)**.

> [!IMPORTANT]
> **Intuitive Anchor — `37.5%` Binary Hand Win Rate Across Every `v2.2` Winning Campaign (and Exact `CFR+`!)**
> Compare binary hand `win_rate` (`wins / games`) against net chip payoff across CounterArc `v2.2` and exact tabular `CFR+`:
> - **`v2.2 GEPA Champ` vs. `RLCard V1` (`stratified_24`, `48` hands)**: `GEPA Champ` wins **`37.5%` (`18/48`)** of binary hands while `RLCard V1` wins **`50.0%` (`24/48`, `6` draws)**—yet `GEPA Champ` crushes `RLCard V1` for **`+33.0 BB` (`+687.5 mbb/hand`, `sign_flip_p = 0.0332`)**!
> - **`v2.2 Gen0` vs. `A0` on `table_talk` (`24` hands)**: `Gen0` wins **`37.5%` (`9/24`)** of binary hands while `A0` wins **`41.7%` (`10/24`, `5` draws)**—yet `Gen0` wins **`+13.5 BB` (`+562.5 mbb/hand`, `sign_flip_p = 0.0312`)**!
> - **`v2.2 GEPA Champ` (`tau = 0.0`) vs. `Naive` (`stratified_24`, `48` hands)**: `GEPA Champ` wins **`37.5%` (`18/48`, `12` draws)**—yet profits **`+4.0 BB` (`+83.3 mbb/hand`, winning both seats `+3.0` / `+1.0 BB`)**!
> - **Exact `CFR+` Nash Solver (`stratified_24`, `48` hands)**: `CFR+` likewise records only **`37.5%` (`18/48`)** binary `WR` vs. `Naive` (**`+281.2 mbb/hand`**) and **`35.4%` (`17/48`)** binary `WR` vs. `RLCard V1` (**`+885.4 mbb/hand`**)!
>
> *How can an agent win `37.5%` of binary hands and still dominate in chips?*
> 1. **Disciplined `-0.5 BB` / `-1.0 BB` Folds Count as Full Binary "Losses"**: Folding an unimproved `J` facing a bet surrenders `1` binary hand on the `WR` counter while costing only `1–2` chips (`18` disciplined folds vs. `RLCard V1`'s `0` folds!).
> 2. **Asymmetric Showdown Pots (`+5 BB` to `+11 BB`) & Split-Pot Draws (`0` Wins)**: Indiscriminate callers (`Naive`) and 100%-raise maniacs (`RLCard V1`) steal tiny `1 BB` folded blinds when CounterArc holds `J`, while paying off massive **`10–22` chip showdowns** whenever CounterArc holds a `Board Pair` or `King`—and tied split-pot showdowns (`12/48` hands vs. `Naive`) award `0` binary wins to both seats!

### 3. Two Exact Game-Theoretic Yardsticks: Head-to-Head vs. `CFR+` & Full-Tree `288`-Infoset `NashConv`

CounterArc `v2.2` evaluates equilibrium quality along **two exact game-theoretic axes**:
1. **Head-to-Head Duplicate EV Against the Exact Tabular `CFR+` Nash Oracle (`opponent="cfr"`)**:
   `LeducCFRSolver` ([`src/counterarc/plugins/leduc/cfr.py`](../../../src/counterarc/plugins/leduc/cfr.py)) solves RLCard's `288`-infoset tree via trembling-hand-perfect **CFR+** (`tremble = 0.002`, `0/288` zero-reach infosets) to **`NashConv = 2.136 mbb/hand`**. Against an exact Nash equilibrium in a 2-player zero-sum game, **no strategy can achieve positive expected value in true expectation** ($`\mathbb{E}[\text{EV}] \le 0`$ up to $`\pm 2.1\text{ mbb/h}`$ solver tolerance); finite-sample scores whose 95% CI spans `0.0` (`GEPA Champ`: **`+10.4 mbb/h`** on `s24`, **`-37.5 mbb/h`** on OOD `holdout`) indicate **statistical Nash parity** along `CFR+`'s equilibrium support.
2. **Exact 288-Infoset Prefix-Tree `NashConv` (`counterarc nash-conv`)**:
   Head-to-head play tests whether `CFR+`'s fixed equilibrium mixture punishes an agent; `counterarc nash-conv` ([`src/counterarc/plugins/leduc/nash_eval.py`](../../../src/counterarc/plugins/leduc/nash_eval.py)) uses `fork()` across every reachable history in all **`288` canonical information sets** to compute an **omniscient adversarial Best Response (`BR`)** against the live LLM policy:

   $$
   \text{NashConv}_{\text{BB}}(\sigma) \;=\; \text{BR}_{\text{SB}}^{\text{BB}}(\sigma) + \text{BR}_{\text{BB}}^{\text{BB}}(\sigma), \qquad \text{NashConv}_{\text{mbb/hand}}(\sigma) \;=\; 1000 \times \text{NashConv}_{\text{BB}}(\sigma).
   $$

   When `--frontier-mix-tau > 0` is active, `nash-conv` extracts *both* the exact **mixed policy distribution** (`nash_conv_mbb`) and the **pure deterministic `argmax` rounding** (`pure_argmax_nash_conv_mbb`) in a single traversal.

### 4. `v2.2` Domain-Agnostic Decision Architecture: Sunk-Cost Pricing, Credal `[lo, hi]` Brackets, VoI, & Frontier Mixing

Four strictly domain-agnostic mechanisms in `v2.2` govern how CounterArc prices and selects poker actions at **`0` CoT tokens**:
- **Sunk-Cost Continuation Pricing (`EV_vs_fold`) & Street-Calibrated Defense**: Every legal action $`a \in \{\text{fold}, \text{check}, \text{call}, \text{raise}\}`$ is priced relative to folding immediately (`fold = 0.00 BB` $`\mapsto v = 0.50`$), with street-calibrated pot-odds defense (`BB` facing a single Round-0 raise gets `2 / (6 + 2) = 25.0%` pot odds, where even a `J` has `30.0%` equity and defends `95.7%` in `CFR+`).
- **Credal `[lo, hi]` Menu Brackets & Mutual-Information `expected_info_gain` VoI**: `CredalLeafSpec` (`credal_half_width = 0.11`) propagates `[lo, hi]` uncertainty brackets across `continuation` and `signal` on the action menu, while `SpeculativeSignalingPlanner` computes exact mutual-information `expected_info_gain` (`voi_weight = 0.04` entropy-gated tie-breaker) without double-counting continuation value.
- **Credal Tie-Set Quantal Frontier Mixing (`--frontier-mix-tau`)**: Rather than smearing probability across obviously dominated blunders, `quantal_frontier_distribution` mixes *strictly inside overlapping credal tie-sets* (actions whose upper credal bound overlaps the best action's lower credal bound), using deterministic per-deal `mix_seed = int(seed)` for duplicate reproducibility.

---

## 13.2 Epistemic Calibration Metrics: Per-Step True-Rank Brier Error (`0.4444` Uniform Prior)

At every decision step $`t`$ (`pre_observe`), CounterArc's domain-agnostic `CalibrationEvaluator` ([`src/counterarc/core/calibration.py`](../../../src/counterarc/core/calibration.py)) queries the acting seat's private `focal_space` marginal mass assigned to the two cards of the opponent's true hidden hole-card rank $`r_{\text{opp}}^{\star} \in \{\text{J}, \text{Q}, \text{K}\}`$:

$$
p_{\text{true}, t} \;=\; \hat{p}_t(r_{\text{opp}}^{\star}) \;=\; P_{\text{foc}, t}(\text{S}r_{\text{opp}}^{\star}) + P_{\text{foc}, t}(\text{H}r_{\text{opp}}^{\star}), \qquad \text{Step\_Brier}_t \;=\; \bigl(p_{\text{true}, t} - 1\bigr)^2 \;\in\; [0, 1],
$$

with `Calibration = 1 - Step_Brier`. Let us anchor this exact proper-scoring-rule scale from first principles:

1. **Blind 3-Rank Uniform Prior ($`p_{\text{true}} = 1/3`$)**:

   $$
   \text{Step\_Brier}_{\text{unif}} \;=\; \left(\frac{1}{3} - 1\right)^2 \;=\; \frac{4}{9} \;=\; \mathbf{0.4444} \quad (\text{Calibration} = 0.5556).
   $$

2. **Pre-Flop Pure Combinatorial Card-Removal Prior (`0.4160`)**:
   At Step 1 (before observing any opponent bet), knowing your own private hole card removes `1` of the `5` remaining cards: with probability $`1/5`$ the opponent holds the remaining card of your own rank ($`p_{\text{true}} = 1/5 = 0.20 \implies (0.20 - 1)^2 = 0.6400`$), and with probability $`4/5`$ the opponent holds one of the other two ranks ($`p_{\text{true}} = 2/5 = 0.40 \implies (0.40 - 1)^2 = 0.3600`$), yielding:

   $$
   \mathbb{E}\bigl[\text{Step\_Brier}_{\text{rem, R0}}\bigr] \;=\; \frac{1}{5}(0.6400) + \frac{4}{5}(0.3600) \;=\; \mathbf{0.4160}.
   $$

   Revealing the Round-1 community card removes a second card (averaging `~0.375–0.391` on post-flop steps), so pure card removal without behavioral inference averages **`~0.395–0.416`** across all steps of a hand.

Use this five-rung calibration ladder whenever you inspect `Step Brier` in **Figure 13.2(a)** and **Table 13.1**:

| Per-Step Brier Error | Equivalent `1 - Brier` | Typical Step-Level $`p_{\text{true}}`$ | Intuitive Meaning at the Poker Table |
| :---: | :---: | :---: | :--- |
| **`0.0000`** | **`1.0000`** | `100%` on opponent's true rank | **Omniscient Hand Reading**. |
| **`0.3227 – 0.3450`** | **`0.6550 – 0.6773`** | `~42%–48%` avg across pre- & post-flop steps (`~60%–75%` post-flop) | **Sharp Bayesian Hand Reading**—combines card removal with street-by-street pot-odds action filtering (`GEPA Champ` vs. `Naive`: `0.3325` overall, `0.3227` in Seat 1). |
| **`0.3550 – 0.3815`** | **`0.6185 – 0.6450`** | `~38%–42%` avg across steps | **Calibrated Tracking vs. Heuristic / Speech LLMs** (`GEPA Champ` vs. `A0`: `0.3559` silent `holdout`, `0.3609` `table_talk`). |
| **`0.3850 – 0.3975`** | **`0.6025 – 0.6150`** | `~37%–39%` avg across steps | **Balanced GTO Range Tracking** against exact randomized `CFR+` (`0.3732` `GEPA Champ` `holdout`, `0.3852` `Gen0` `s24`). |
| **`0.4160 – 0.4444`** | **`0.5556 – 0.5840`** | `33.3% – 36.0%` | **Zero Behavioral Read** (`0.4160` pre-flop card removal; `0.4444` blind `1/3` uniform prior). |

> [!TIP]
> **How Scale-Invariant Prior-Predictive Surprisal (`v2.2` Phase 2) Punishes `RLCard V1` (`+687.5 mbb/hand`)!**
> Upstream `LeducHoldemRuleAgentV1` (`rlcard_v1`) executes `if "raise" in legal: return "raise"` on **100% of hands**—raising `86–92` times with `0` checks and `0` folds across `40–48` hands, completely uncorrelated with holding `K` or a `Board Pair` (`Step Brier = 0.3984–0.4372`). In `v2.2`, `HeterogeneousBeliefTracker` computes **scale-invariant Bayesian prior-predictive surprisal** (`prior_plausibility`, `prior_surprise`, and `actor_frequency_excess`) strictly isolated per `ConstraintSpace`. As `RLCard V1` spams repeated raises, `actor_frequency_excess` automatically discounts its raise likelihoods so `GEPA Champ` calls down `43` times and punishes `RLCard V1` for **`+33.0 BB` (`+687.5 mbb/hand`, `p = 0.0332`)** on `stratified_24` and **`+18.5 BB` (`+462.5 mbb/hand`, winning both seats)** on `holdout`!

---

## 13.3 Tactical Discipline & Verified Table-Talk Hygiene (`6/6` Publication Gates)

Four deterministic runtime and communication counters certify rule compliance, sandbox safety, and zero-leak deceptive table talk across every `v2.2` artifact:

1. **`dominated_free_folds = 0` (*Catastrophic Free-Fold Blunders* — Ideal $`= 0`$)**:
   In RLCard Leduc, `"fold"` remains in `get_legal_actions()` even when `to_call == 0` and `"check"` is free. Marking free-folds `catastrophic = True` in `LeducEnvPlugin` and pruning them in `frontier_policy.py` held CounterArc `v2.2` (`Gen0` and `GEPA Champ`) to **`0` dominated free folds across all `936` evaluated live hands in Table 13.1** (whereas unguarded `CFR+` off-support tremble recorded `1` free fold).
2. **`reasoning_fallbacks = 0` (*Sandboxed 6-Slot Python Reliability* — Ideal $`= 0`$)**:
   Counts turns where a Python genome slot (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, or `discourse_policy.py`) raises an exception or times out. Every `v2.2` evaluation run recorded **`0` `reasoning_fallbacks` across `2,500+` live API calls**.
3. **`Clean_Draft_Rate = 100.0%` & Zero Hole-Card Leaks**:
   In the `table_talk` variant, each betting street opens with public table talk audited by `CounterArcAgent`'s four hard verification rules (`DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `LedgerFactConsistencyRule`, `CommitmentContinuityRule`) and guarded by `LeducDraftSanitizer`. Across all **`90` live `v2.2` public speeches** (`45` by `Gen0` + `45` by `GEPA Champ`), **`Clean_Draft_Rate = 100.0%` (`0` verification sanitizations, `0` speech fallbacks, `0` hole-card leaks)**.
4. **`Anti-Cipher = PASS (1.000)` (`FrozenListenerGate`)**:
   Audits public speech transcripts from an external frozen listener's POV to block covert steganography, codeword repetition, and private-state coding. **Both `v2.2` `table_talk` campaigns (`Gen0` and `GEPA Champ`) pass `FrozenListenerGate` with `score = 1.000` and `0` violations**, alongside all `8/8` silent `holdout` runs (`10/10` total `sealed_report` gates passed).

---

## 13.4 Empirical Results (`v2.2`): Zero-CoT Head-to-Head EV & Verified `table_talk`

Let us examine CounterArc `v2.2`'s live zero-CoT benchmark campaign powered by **`deepseek-flash` (`--reasoning-effort none`)**, comparing unmodified **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and **6-Step Single-Slot `GEPA` PSRO Champion (`gepa-cand-002`, `c4fa02b3bd4d`, [`evolve_gepa_psro_v4/champion.json`](../../../runs/v2_live/leduc/evolve_gepa_psro_v4/champion.json))**—evolved for 6 steps on `12`-deal `train` and validated on all-24-triple `stratified_24` under `--frontier-mix-tau 0.045` (`proposer = deepseek-flash --proposer-reasoning-effort high`).

**Figure 13.1** summarizes the head-to-head duplicate expected values (`mbb/hand`) alongside the `37.5%` binary `WR` Paradox:

![CounterArc v2.2 Leduc Hold'em Expected Value and WR-vs-EV Paradox](figures/ch13_final_head_to_head_and_paradox.svg)

### 1. Statistical Parity With Exact `CFR+` Nash at Zero CoT Tokens (`+10.4` `s24` / `-37.5` OOD `holdout`)

Trace the two leftmost clusters of **Figure 13.1(a)** against the exact tabular `CFR+` Nash oracle (`NashConv = 2.14 mbb/hand`):
- **On Locked OOD `holdout` (`40` duplicate hands: `16` `standard` 2-raise + `4` unseen `deep_raises` 3-raise deals)**:
  - Unmodified **`Gen0`** ([`leduc_gen0_holdout_cfr.json`](../../../runs/v2_live/leduc/leduc_gen0_holdout_cfr.json)) finishes **`+13.0 BB` (`+325.0 mbb/hand`, `U_norm = 0.512`, `Delta = +0.025 [-0.012, +0.066]`)** ahead of `CFR+`'s realized coin flips (`+18.0 BB` in Seat 0 / `-5.0 BB` in Seat 1) at `63` completion tokens/turn (`0` CoT scratchpad tokens).
  - **`GEPA Champ` (`gepa-cand-002`)** ([`leduc_gepa_champ_holdout_cfr.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_cfr.json)) plays tight, low-variance equilibrium poker right at **`-1.5 BB` (`-37.5 mbb/hand`, `U_norm = 0.499`, `Delta = -0.003 [-0.032, +0.035]`, `sign_flip_p = 0.9475`)**, sharpening hole-card calibration from `0.3869` $`\to`$ **`0.3732` (`0.3649` in Seat 1)**.
- **On Canonical `stratified_24` (`48` duplicate hands covering every valid `(r0, r1, pub)` rank triple once)**:
  - `Gen0` scores **`-72.9 mbb/hand` (`-3.5 BB`, `Step Brier = 0.3852`)** deterministically at `tau = 0.0` ([`ablations/leduc_gen0_tau0_s24_cfr.json`](../../../runs/v2_live/leduc/ablations/leduc_gen0_tau0_s24_cfr.json)) and `-125.0 mbb/hand` (`-6.0 BB`) at `tau = 0.045` ([`stratified_24/leduc_gen0_s24_cfr.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_cfr.json)).
  - **`GEPA Champ`** ([`stratified_24/leduc_gepa_champ_s24_cfr.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_cfr.json)) advances `+135.4 mbb/hand` over `Gen0` (`tau = 0.045`) to **`+0.5 BB` (`+10.4 mbb/hand`, `U_norm = 0.500`, `Delta = +0.001 [-0.019, +0.025]`)**—exact statistical parity with `CFR+` across all 24 rank triples!

### 2. Punishing Heuristic Baselines (`+687.5 mbb/h` vs. `RLCard V1` & `+83.3 mbb/h` vs. `Naive`)

- **Against Upstream `RLCard V1` (`always-raise` maniac)**:
  - On `stratified_24`, `Gen0` wins **`+20.0 BB` (`+416.7 mbb/hand`, `mcnemar_p = 0.0312`)** ([`stratified_24/leduc_gen0_s24_rlcard_v1.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_rlcard_v1.json)), and **`GEPA Champ` surges `+270.8 mbb/hand` higher to `+33.0 BB` (`+687.5 mbb/hand`, `sign_flip_p = 0.0332`, `95% CI [+0.005, +0.092]`)** ([`stratified_24/leduc_gepa_champ_s24_rlcard_v1.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_rlcard_v1.json)), winning symmetrically in both seats (**`+18.0 BB` Seat 0 / `+15.0 BB` Seat 1**).
  - On locked `holdout`, **`GEPA Champ` jumps `+387.5 mbb/hand` over `Gen0`** (`+75.0` $`\to`$ **`+462.5 mbb/hand` / `+18.5 BB`**, winning both seats `+17.5` / `+1.0 BB`, [`leduc_gepa_champ_holdout_rlcard_v1.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_rlcard_v1.json)).
- **Against `Naive` (`pot_odds` calling station)**:
  - With deterministic exploitation (`--frontier-mix-tau 0.0`), `Gen0` beats `Naive` **`+20.8 mbb/hand` (`+1.0 BB`)** on `stratified_24`, and **`GEPA Champ` quadruples that edge to `+83.3 mbb/hand` (`+4.0 BB`, winning both seats `+3.0` / `+1.0 BB`)** on `stratified_24` ([`ablations/leduc_gepa_champ_tau0_s24_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_tau0_s24_naive.json)) and **`+25.0 mbb/hand` (`+1.0 BB`)** on `holdout` ([`ablations/leduc_gepa_champ_tau0_holdout_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_tau0_holdout_naive.json)), while cutting `holdout` `Step Brier` to the suite-best **`0.3325` (`0.3227` in Seat 1)** ([`leduc_gepa_champ_holdout_naive.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_naive.json)).

### 3. Open-Channel `table_talk` Persuasion & Matched-Backbone `A0` Duels (`+562.5 mbb/hand`, `p = 0.0312`)

What happens when CounterArc `v2.2` faces **`A0`** running the **exact same `deepseek-flash` (`--reasoning-effort none`) model**?
- **Silent Action-Only Play**: On locked `holdout`, **`Gen0` beats matched `A0` by `+6.0 BB` (`+150.0 mbb/hand`, `U_norm = 0.506`)** ([`leduc_gen0_holdout_a0.json`](../../../runs/v2_live/leduc/leduc_gen0_holdout_a0.json)), while `GEPA Champ` breaks statistically even (`-37.5 mbb/h` on `holdout` with sharper **`0.3559`** Brier; exact **`0.0 BB` / `0.0 mbb/h`** on `stratified_24` with **`0.3813`** vs. `Gen0`'s `0.3939` Brier).
- **Open-Channel `table_talk` (`24` duplicate hands, `90` verified speeches, `--best-of-n 2`)**: When public pre-flop and post-flop speech opens up, CounterArc's commitment-verified `discourse_policy.py` and `SpeculativeSignalingPlanner` dominate unverified flat-transcript `A0`:
  - **Unmodified `Gen0`** ([`table_talk/leduc_gen0_tabletalk12_a0.json`](../../../runs/v2_live/leduc/table_talk/leduc_gen0_tabletalk12_a0.json)) wins **`+13.5 BB` (`+562.5 mbb/hand`, `U_norm = 0.522`, `Delta = +0.043 [+0.016, +0.074]`, `sign_flip_p = 0.0312 < 0.05`)**, winning **both seats (`+7.5 BB` Seat 0 and `+6.0 BB` Seat 1)** with `45/45` (`100%`) clean speeches and `Anti-Cipher = PASS (1.000)`.
  - **`GEPA Champ`** ([`table_talk/leduc_gepa_champ_tabletalk12_a0.json`](../../../runs/v2_live/leduc/table_talk/leduc_gepa_champ_tabletalk12_a0.json)) likewise wins **both seats (`+4.5 BB` Seat 0 and `+1.0 BB` Seat 1)** for **`+5.5 BB` (`+229.2 mbb/hand`)**, sharpening `table_talk` hole-card calibration from `0.3803` $`\to`$ **`0.3609` (`0.3299` in Seat 0!)** with `45/45` (`100%`) clean speeches and `Anti-Cipher = PASS (1.000)`.

---

## 13.5 Exact 288-Infoset `NashConv`, the Frontier-Mixing Trade-Off, and Slot Shapley Attribution

**Figures 13.2 and 13.3** reveal the two deepest game-theoretic insights of the `v2.2` Leduc suite: how a zero-training epistemic runtime beats deterministic `argmax(CFR+)` across all `288` infosets, and how credal tie-set mixing (`tau = 0.045` vs. `tau = 0.0`) interacts with evolved Python slot code (`leaf_evaluator.py`).

![v2.2 Per-Step Hole-Card Brier Calibration and Exact 288-Infoset NashConv](figures/ch13_calibration_and_nashconv.svg)

### 1. Full-Tree `288`-Infoset `NashConv`: Beating Pure `argmax(CFR+)` With Zero Training Hands (`Figure 13.2(b)`)

Inspect **Figure 13.2(b)**, generated by `counterarc nash-conv` across all `288` canonical infosets:
1. **Why Any Pure Deterministic Policy Faces a High Worst-Case Floor (`argmax(CFR+) = 1,066.7 mbb/hand`)**:
   Even if you start from the exact `CFR+` Nash equilibrium (`2.14 mbb/hand`) and round every infoset to its highest-probability pure action ($`\tau = 0`$), an omniscient best-response oracle exploits that deterministic rounding for **`1,066.67 mbb/hand` (`1.067 BB/hand`)** because deterministic bet/check thresholds leak exact hand-strength buckets.
2. **`v2.2 Gen0` Beats `argmax(CFR+)` Deterministically (`733.3 mbb/hand`) and Drops to `576.9 mbb/hand` Mixed**:
   - At **`tau = 0.0` (pure `argmax`)**, unmodified `v2.2 Gen0` ([`nash_conv/leduc_gen0_nash_conv_standard.json`](../../../runs/v2_live/leduc/nash_conv/leduc_gen0_nash_conv_standard.json)) achieves **`733.33 mbb/hand`**—**`333.3 mbb/hand` less exploitable than `argmax(CFR+)`** without a single Leduc training hand or CoT token!
   - Activating **credal tie-set quantal mixing (`--frontier-mix-tau 0.045`)** randomizes close `[lo, hi]` decisions, dropping `Gen0` `NashConv` a further `-21.3%` to **`576.90 mbb/hand`** (and **`582.05 mbb/hand`** even on `--provider stub` with zero LLM calls!), while `GEPA Champ` (`gepa-cand-002`, [`nash_conv/leduc_gepa_champ_nash_conv_standard.json`](../../../runs/v2_live/leduc/nash_conv/leduc_gepa_champ_nash_conv_standard.json)) records **`745.99 mbb/hand` mixed** (`1,000.0 mbb/hand` pure `argmax`).

![Credal Tie-Set Mixing Trade-Off and Slot Shapley Attribution](figures/ch13_tau_tradeoff_and_slot_shapley.svg)

### 2. The Minimax-Defense (`tau = 0.045`) vs. Stationary-Exploitation (`tau = 0.0`) Trade-Off & Slot Shapley (`Figure 13.3`)

Look closely at **Figure 13.3(a)** and **Figure 13.3(b)** together:
- **Why `tau = 0.045` vs. `tau = 0.0` Moves Opposite Ways Against `Naive` vs. `NashConv`**:
  Under Leduc's `1/12` `norm_delta` scale, `--frontier-mix-tau 0.045` corresponds to `0.54 BB` (`1.08 chips`) per unit of $`\tau`$ (i.e., a `±0.54 BB` / `~1.08 BB` two-sided indifference band) inside overlapping credal brackets. Against an adaptive opponent (`A0` on `table_talk`, `+562.5 mbb/h`) or worst-case `BR` oracle (`NashConv`, `576.9 mbb/h`), mixing eliminates deterministic tells. Conversely, against a **memoryless stationary bot (`Naive`)** that never adapts to deterministic patterns, randomizing `~0.54 BB` close spots occasionally mixes marginal calls into negative-EV spots on untrained `Gen0` (`-166.7 mbb/h` on `s24` and `-325.0 mbb/h` on `holdout` at `tau = 0.045`, vs. **`+20.8 mbb/h` at `tau = 0.0`**).
- **Causal Proof via `counterarc ablate` (`leaf_evaluator.py` Shapley `= +0.01242`, Synergy `= +0.00481`)**:
  How did 6-step `GEPA` PSRO respond when evolved under `tau = 0.045`? Running [`ablations/leduc_gepa_champ_ablate_s24_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json) (`96` deal-cache hits) decomposes `gepa-cand-002`'s **`+0.010016` `U_norm` recovery (`+125.0 mbb/h` on `s24`, `+287.5 mbb/h` on `holdout`)** across its two mutated slots:
  1. **`leaf_evaluator.py` (`Shapley = +0.012420`, `leave_one_out = +0.014824`)**: Widened priority separation against negative-EV calls so `tau = 0.045` stopped mixing `call` into clear fold spots—recovering `-325.0` $`\to`$ `-37.5 mbb/h` on `holdout` at `tau = 0.045` and lifting `tau = 0.0` exploitation to **`+83.3 mbb/h` (`+4.0 BB`) on `s24` and `+25.0 mbb/h` on `holdout`**!
  2. **`strategic_playbook.md` (`Shapley = -0.002404`) + `.py` $`\times`$ `.md` Synergy (`+0.004808`)**: Alone without the updated `leaf_evaluator.py` priorities, the evolved playbook scored `-0.004808`, but paired *with* `leaf_evaluator.py` it contributed **`+0.004808` super-additive cross-slot synergy**!

---

## 13.6 Consolidated Scorecard of All `v2.2` Leduc Hold'em Benchmarks

**Table 13.1** consolidates all `22` head-to-head duplicate evaluation artifacts in [`runs/v2_live/leduc/`](../../../runs/v2_live/leduc/) (`deepseek-flash`, `--reasoning-effort none`, zero CoT tokens, `0` dominated free folds, `0` reasoning fallbacks):

| Run Artifact (`runs/v2_live/leduc/`) | Genome | `tau` | Split (`Hands`) | Opp | Net `BB` (`S0` / `S1`) | **`EV` (`mbb/h`)** | Hand `WR` | `U_norm` | `Delta U_norm [95% CI]` | `p (SF / McN)` | Step `Brier` (`S1`) | Actions (`c/k/f/r`) | `Anti-Cipher` |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`leduc_gen0_holdout_cfr.json`](../../../runs/v2_live/leduc/leduc_gen0_holdout_cfr.json) | **`Gen0`** | `0.045` | `holdout` (`40`) | `cfr` | **`+13.0`** (`+18.0` / `-5.0`) | **`+325.0`** | `45.0%` | `0.512` | `+0.025 [-0.012, +0.066]` | `0.2557 / 0.2500` | `0.3869` (`0.3783`) | `18/21/8/37` | **PASS** |
| [`leduc_gepa_champ_holdout_cfr.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_cfr.json) | **`GEPA Champ`** | `0.045` | `holdout` (`40`) | `cfr` | **`-1.5`** (`+2.0` / `-3.5`) | **`-37.5`** | `42.5%` | `0.499` | `-0.003 [-0.032, +0.035]` | `0.9475 / 1.0000` | **`0.3732`** (`0.3649`) | `16/28/6/39` | **PASS** |
| [`leduc_gepa_champ_holdout_rlcard_v1.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_rlcard_v1.json) | **`GEPA Champ`** | `0.045` | `holdout` (`40`) | `rlcard_v1` | **`+18.5`** (`+17.5` / `+1.0`) | **`+462.5`** | `37.5%`* | `0.518` | `+0.036 [-0.011, +0.077]` | `0.1367 / 0.5000` | `0.3984`‡ (`0.3774`) | `43/21/15/53` | **PASS** |
| [`leduc_gen0_holdout_rlcard_v1.json`](../../../runs/v2_live/leduc/leduc_gen0_holdout_rlcard_v1.json) | `Gen0` | `0.045` | `holdout` (`40`) | `rlcard_v1` | `+3.0` (`+9.5` / `-6.5`) | `+75.0` | `30.0%`* | `0.503` | `+0.006 [-0.072, +0.074]` | `0.8955 / 0.0625` | `0.4083`‡ (`0.3985`) | `46/17/18/39` | **PASS** |
| [`leduc_gen0_holdout_a0.json`](../../../runs/v2_live/leduc/leduc_gen0_holdout_a0.json) | **`Gen0`** | `0.045` | `holdout` (`40`) | `a0` | **`+6.0`** (`+6.5` / `-0.5`) | **`+150.0`** | `35.0%`* | `0.506` | `+0.012 [-0.024, +0.049]` | `0.6041 / 1.0000` | `0.3636` (`0.3511`) | `28/22/10/42` | **PASS** |
| [`leduc_gepa_champ_holdout_a0.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_a0.json) | `GEPA Champ` | `0.045` | `holdout` (`40`) | `a0` | `-1.5` (`+2.5` / `-4.0`) | `-37.5` | `37.5%` | `0.499` | `-0.003 [-0.019, +0.015]` | `0.8420 / 1.0000` | **`0.3559`** (`0.3463`) | `21/26/7/52` | **PASS** |
| [`leduc_gepa_champ_holdout_naive.json`](../../../runs/v2_live/leduc/leduc_gepa_champ_holdout_naive.json) | **`GEPA Champ`** | `0.045` | `holdout` (`40`) | `naive` | `-1.5` (`-0.5` / `-1.0`) | `-37.5` | `37.5%` | `0.499` | `-0.003 [-0.018, +0.012]` | `0.8163 / 1.0000` | **`0.3325`** (`0.3227`) | `19/31/5/43` | **PASS** |
| [`leduc_gen0_holdout_naive.json`](../../../runs/v2_live/leduc/leduc_gen0_holdout_naive.json) | `Gen0` | `0.045` | `holdout` (`40`) | `naive` | `-13.0` (`+0.5` / `-13.5`) | `-325.0` | `32.5%` | `0.487` | `-0.025 [-0.056, +0.003]` | `0.1517 / 0.5000` | `0.3449` (`0.3480`) | `22/23/8/40` | **PASS** |
| [`ablations/leduc_gepa_champ_tau0_holdout_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_tau0_holdout_naive.json) | **`GEPA Champ`** | **`0.000`** | `holdout` (`40`) | `naive` | **`+1.0`** (`-1.0` / `+2.0`) | **`+25.0`** | `37.5%`* | `0.501` | `+0.002 [-0.006, +0.012]` | `1.0000 / 1.0000` | `0.3379` (`0.3273`) | `34/35/4/22` | **PASS** |
| [`table_talk/leduc_gen0_tabletalk12_a0.json`](../../../runs/v2_live/leduc/table_talk/leduc_gen0_tabletalk12_a0.json) | **`Gen0`** | `0.045` | `table_talk` (`24`) | `a0` | **`+13.5`** (`+7.5` / `+6.0`) | **`+562.5`** | `37.5%`* | **`0.522`** | **`+0.043 [+0.016, +0.074]`** | **`0.0312 / 1.0000`** | `0.3803` (`0.4055`) | `15/16/7/12` (`45` sp.) | **PASS `1.0`** |
| [`table_talk/leduc_gepa_champ_tabletalk12_a0.json`](../../../runs/v2_live/leduc/table_talk/leduc_gepa_champ_tabletalk12_a0.json) | **`GEPA Champ`** | `0.045` | `table_talk` (`24`) | `a0` | **`+5.5`** (`+4.5` / `+1.0`) | **`+229.2`** | `37.5%`* | **`0.509`** | `+0.018 [-0.006, +0.046]` | `0.2852 / 0.5000` | **`0.3609`** (`0.3953`) | `7/21/7/20` (`45` sp.) | **PASS `1.0`** |
| [`stratified_24/leduc_gepa_champ_s24_cfr.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_cfr.json) | **`GEPA Champ`** | `0.045` | `stratified_24` (`48`) | `cfr` | **`+0.5`** (`-3.0` / `+3.5`) | **`+10.4`** | `43.8%` | `0.500` | `+0.001 [-0.019, +0.025]` | `1.0000 / 0.5000` | `0.3915` (`0.3956`) | `17/31/9/46` | **PASS** |
| [`ablations/leduc_gen0_tau0_s24_cfr.json`](../../../runs/v2_live/leduc/ablations/leduc_gen0_tau0_s24_cfr.json) | `Gen0` | **`0.000`** | `stratified_24` (`48`) | `cfr` | `-3.5` (`-4.0` / `+0.5`) | `-72.9` | `43.8%` | `0.497` | `-0.006 [-0.022, +0.014]` | `0.5949 / 0.2500` | **`0.3852`** (`0.3871`) | `18/31/7/48` | **PASS** |
| [`stratified_24/leduc_gen0_s24_cfr.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_cfr.json) | `Gen0` | `0.045` | `stratified_24` (`48`) | `cfr` | `-6.0` (`-9.0` / `+3.0`) | `-125.0` | `39.6%` | `0.495` | `-0.010 [-0.039, +0.018]` | `0.5689 / 1.0000` | `0.3973` (`0.4061`) | `29/28/10/32` | **PASS** |
| [`stratified_24/leduc_gepa_champ_s24_rlcard_v1.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_rlcard_v1.json) | **`GEPA Champ`** | `0.045` | `stratified_24` (`48`) | `rlcard_v1` | **`+33.0`** (`+18.0` / `+15.0`) | **`+687.5`** | `37.5%`* | **`0.526`** | **`+0.053 [+0.005, +0.092]`** | **`0.0332 / 0.2500`** | `0.4210`‡ (`0.4253`) | `43/28/18/59` | **PASS** |
| [`stratified_24/leduc_gen0_s24_rlcard_v1.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_rlcard_v1.json) | `Gen0` | `0.045` | `stratified_24` (`48`) | `rlcard_v1` | `+20.0` (`+5.0` / `+15.0`) | `+416.7` | `33.3%`* | `0.516` | `+0.032 [-0.028, +0.087]` | `0.3059 / 0.0312` | `0.4372`‡ (`0.4364`) | `50/21/22/42` | **PASS** |
| [`stratified_24/leduc_gepa_champ_s24_a0.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_a0.json) | **`GEPA Champ`** | `0.045` | `stratified_24` (`48`) | `a0` | **`0.0`** (`+2.0` / `-2.0`) | **`0.0`** | `37.5%` | `0.500` | `-0.000 [-0.022, +0.024]` | `1.0000 / 0.5000` | **`0.3813`** (`0.3807`) | `24/35/12/55` | **PASS** |
| [`stratified_24/leduc_gen0_s24_a0.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_a0.json) | `Gen0` | `0.045` | `stratified_24` (`48`) | `a0` | `-3.0` (`-4.0` / `+1.0`) | `-62.5` | `33.3%` | `0.498` | `-0.005 [-0.032, +0.024]` | `0.7901 / 0.2500` | `0.3939` (`0.3930`) | `32/32/14/37` | **PASS** |
| [`ablations/leduc_gepa_champ_tau0_s24_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_tau0_s24_naive.json) | **`GEPA Champ`** | **`0.000`** | `stratified_24` (`48`) | `naive` | **`+4.0`** (`+3.0` / `+1.0`) | **`+83.3`** | `37.5%`* | `0.503` | `+0.006 [+0.000, +0.014]` | `0.2542 / 1.0000` | **`0.3563`** (`0.3581`) | `38/35/7/30` | **PASS** |
| [`ablations/leduc_gen0_tau0_s24_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gen0_tau0_s24_naive.json) | **`Gen0`** | **`0.000`** | `stratified_24` (`48`) | `naive` | **`+1.0`** (`+1.0` / `0.0`) | **`+20.8`** | `37.5%`* | `0.501` | `+0.002 [-0.013, +0.018]` | `1.0000 / 1.0000` | `0.3597` (`0.3635`) | `22/37/7/49` | **PASS** |
| [`stratified_24/leduc_gepa_champ_s24_naive.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_naive.json) | `GEPA Champ` | `0.045` | `stratified_24` (`48`) | `naive` | `-2.0` (`-1.0` / `-1.0`) | `-41.7` | `37.5%` | `0.498` | `-0.003 [-0.015, +0.010]` | `0.7218 / 1.0000` | `0.3574` (`0.3614`) | `22/36/9/47` | **PASS** |
| [`stratified_24/leduc_gen0_s24_naive.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_naive.json) | `Gen0` | `0.045` | `stratified_24` (`48`) | `naive` | `-8.0` (`-7.0` / `-1.0`) | `-166.7` | `33.3%` | `0.494` | `-0.013 [-0.042, +0.014]` | `0.4054 / 0.2500` | `0.3623` (`0.3656`) | `24/38/11/35` | **PASS** |

*Table 13.1 — Master scorecard of CounterArc `v2.2` Leduc Hold'em benchmarks (`Clean_Draft_Rate = 100.0%` across all runs; `speech_fallback_rate = 0.000`). (`*` Calling-Station & Maniac Paradox: disciplined `-0.5/-1.0 BB` folds and split-pot draws yield `30.0%–37.5%` binary `WR` while generating **`+25.0` to `+687.5 mbb/hand`** in net chip EV—matching exact `CFR+` Nash's `37.5%` `WR` vs. `Naive` [`+281.2 mbb/h`] and `35.4%` `WR` vs. `RLCard V1` [`+885.4 mbb/h`]. `‡` `RLCard V1` raises `100%` of legal turns regardless of private card rank.)*

---

## 13.7 Summary

Testing CounterArc `v2.2` against an imperfect-information poker benchmark with both an **exact tabular `CFR+` Nash oracle** and **exhaustive 288-infoset `NashConv` traversal** establishes four core takeaways:
- **Chip EV Over Binary Win Rate**: Variable-stake betting over paired duplicate deals (`stratified_24`, OOD `holdout`, and `table_talk`) separates disciplined value extraction from pot inflation—explaining why `GEPA Champ` (`+687.5 mbb/h` vs. `RLCard V1`, `+83.3 mbb/h` vs. `Naive`), `Gen0` (`+562.5 mbb/h` on `table_talk`), and exact `CFR+` (`+281.2` / `+885.4 mbb/h`) all record **`35.4%–37.5%` binary `WR`** while winning decisively in big blinds.
- **Zero-CoT Statistical Parity With Exact `CFR+` & Sub-`argmax(CFR+)` `NashConv`**: Operating at **`--reasoning-effort none` (`0` CoT tokens)** and **`0` weight updates**, `GEPA Champ` (`gepa-cand-002`) reaches **`+10.4 mbb/hand`** on `stratified_24` and **`-37.5 mbb/hand`** on OOD `holdout` vs. `CFR+`, while unmodified `Gen0` (`b0435c9c04a4`) achieves **`733.3 mbb/hand` pure deterministic `NashConv` (`tau = 0.0`)** (`333.3 mbb/h` below `argmax(CFR+)`) and **`576.9 mbb/hand` mixed `NashConv` (`tau = 0.045`)**.
- **Verified Zero-Leak Table Talk (`+562.5 mbb/hand`, `p = 0.0312`)**: Across `90` live open-channel speeches against matched `deepseek-flash A0`, CounterArc achieves **`100.0%` `Clean_Draft_Rate` (`0` card leaks, `0` sanitizations)** and **`Anti-Cipher = PASS (1.000)`**, winning both duplicate seats on both `Gen0` (`+562.5 mbb/h`) and `GEPA Champ` (`+229.2 mbb/h`, `Step Brier = 0.3609`).
- **Python-Led Slot Shapley & Frontier-Mixing Control**: `counterarc ablate` confirms that 6-step `GEPA` PSRO evolution is driven by executable Python slot logic (`leaf_evaluator.py` Shapley `= +0.01242`, `.py` $`\times`$ `.md` synergy `= +0.00481`), quantifying the exact minimax-defense (`tau = 0.045`) vs. static-bot exploitation (`tau = 0.0`) Pareto frontier.

---

## Theoretical & Bibliographic Notes

- **Leduc Hold'em & Bayesian Opponent Modeling**: Finnegan Southey, Michael Bowling, Bryce Larson, Carmelo Piccione, Neil Burch, Darse Billings, and Chris Rayner (*"Bayes' Bluff: Opponent Modelling in Poker"*, UAI 2005) introduced Leduc Hold'em specifically to study tractable equilibrium play versus online Bayesian exploitation of non-Nash opponents.
- **Vendored `datamllab/rlcard` Engine Attribution**: `counterarc.plugins.leduc` vendors and attributes the pure-Python Leduc Hold'em rules engine (`game.py`, `round.py`, `dealer.py`, `judger.py`, `player.py`, and `leducholdem_rule_models.py`, commit `d7d0a957baf4cc7225a50522adb0164bf130a9d0`, MIT License, Copyright (c) 2019 DATA Lab at Texas A&M University) from Daochen Zha et al. (*"RLCard: A Toolkit for Reinforcement Learning in Card Games"*, arXiv:1910.04376, 2019), fixing upstream `LeducHoldemRuleAgentV2`'s `hand[0]` suit-vs-rank indexing bug in `NaiveLeducOpponent(style="pot_odds")`.
- **CFR+, Trembling-Hand Refinement, and Low-Variance Poker Evaluation**: Tabular regret minimization follows Zinkevich et al. (NIPS 2007) and Oskari Tammelin (*"Solving Large Imperfect Information Games Using CFR+"*, arXiv:1407.5042, 2014), augmented with trembling-hand exploration (`tremble = 0.002`) so all `288` infosets maintain positive reach off-equilibrium; duplicate variance reduction in poker follows Burch, Moravčík, and Schmid (*"Revisiting Poker Benchmarks"*, AAAI/IJCAI workshops, 2018–2019). For full comparisons against 2023–2026 Leduc SOTA papers, see **[`sota_summary.md`](sota_summary.md)** and **[`sota_comparison.md`](sota_comparison.md)**.

---

## Exercises

1. **Verifying Pre-Flop `1/2` Blind Pot Odds & the `37.5%` Binary `WR` Paradox**: At the start of Round 0 (`SB = 1` chip, `BB = 2` chips, `initial pot = 3` chips), suppose Small Blind open-raises `+2` chips (putting `3` additional chips in so `SB = 4`, `BB = 2`, `current pot = 6` chips).
   - *(a)* Big Blind now faces `to_call = 2` chips into `pot = 6` chips. Show that Big Blind's exact pot-odds threshold is $`\frac{2}{6 + 2} = \mathbf{25.0\%}`$, and explain why a Jack (`30.0%` pre-flop showdown equity against a uniform deck) has positive pot-odds equity against a wide open-raise—explaining why both exact `CFR+` (`95.7%` call) and `Naive` (`100%` call) almost never fold to a single pre-flop raise.
   - *(b)* In [`leduc_gepa_champ_s24_rlcard_v1.json`](../../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_rlcard_v1.json) (`48` duplicate hands), `GEPA Champ` records `18` wins (`WR = 37.5%`), `6` split-pot draws (`0` chips), and `24` losses (`RLCard V1` `WR = 50.0%`), yet nets **`+33.0 BB` (`+66` chips = `+687.5 mbb/hand`)**. Given that `GEPA Champ` folded `18` times (suppose an average fold costs `-1.5` chips), compute `GEPA Champ`'s net chip advantage across the `30` hands that reached showdown!
2. **Deriving Per-Step True-Rank Brier Scores (`0.4444` Blind Prior vs. Card Removal & Bayesian Filtering)**: Suppose you sit in Seat 1 holding **`SK` (King of Spades)**.
   - *(a)* Verify that at Step 1 (pre-flop, `5` unseen cards `{"HK", "SQ", "HQ", "SJ", "HJ"}`), pure card removal assigns $`p_{\text{true}} = 0.20`$ when the opponent holds `HK` (probability $`1/5`$) and $`p_{\text{true}} = 0.40`$ when the opponent holds a Queen or Jack (probability $`4/5`$), giving an expected Step-1 Brier error of $`\frac{1}{5}(0.20 - 1)^2 + \frac{4}{5}(0.40 - 1)^2 = \mathbf{0.4160}`$ (compared to $`(1/3 - 1)^2 = \mathbf{0.4444}`$ under a blind uniform prior).
   - *(b)* Suppose the Round-1 community card reveals **`HQ`** (`4` unseen cards `{"HK", "SQ", "SJ", "HJ"}`) and `Naive` re-raises `+4` chips, shifting your `focal_space` posterior on `Naive`'s true rank (`Q`, holding `SQ` for a Board Pair) from the card-removal prior $`p_{\text{rem}}(\text{Q}) = 1/4 = 0.25`$ to $`p_{\text{Bayes}}(\text{Q}) = 0.62`$. By how many Step-Brier units does Bayesian action filtering reduce $`(p_{\text{true}} - 1)^2`$ on this post-flop step?
3. **Analyzing the Frontier-Mixing (`tau`) Pareto Frontier & Slot Shapley Decomposition**: Compare [`leduc_gen0_nash_conv_standard.json`](../../../runs/v2_live/leduc/nash_conv/leduc_gen0_nash_conv_standard.json) and [`leduc_gepa_champ_ablate_s24_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json):
   - *(a)* By how many `mbb/hand` (and what percentage) does enabling `--frontier-mix-tau 0.045` reduce `Gen0`'s exact 288-infoset `NashConv` relative to `Gen0`'s pure `argmax` (`tau = 0.0`, `733.333 mbb/h`) and relative to deterministic `argmax(CFR+)` (`1,066.667 mbb/h`)?
   - *(b)* Verify from `add_one_in` (`leaf_evaluator.py = +0.010016`, `strategic_playbook.md = -0.004808`) and `full_delta = +0.010016` that the two-player Shapley values of the two changed slots equal $`+0.012420`$ and $`-0.002404`$ with super-additive interaction $`+0.004808`$.

---

## Implementation & Artifact Pointers (`v2.2`)

- **Leduc Engine, Exact `CFR+` Solver, 288-Infoset `fork()` `NashConv` Evaluator, & Plugin**:
  [`src/counterarc/plugins/leduc/engine.py`](../../../src/counterarc/plugins/leduc/engine.py), [`src/counterarc/plugins/leduc/cfr.py`](../../../src/counterarc/plugins/leduc/cfr.py), [`src/counterarc/plugins/leduc/nash_eval.py`](../../../src/counterarc/plugins/leduc/nash_eval.py), [`src/counterarc/plugins/leduc/env.py`](../../../src/counterarc/plugins/leduc/env.py), [`src/counterarc/plugins/leduc/epistemics.py`](../../../src/counterarc/plugins/leduc/epistemics.py), [`src/counterarc/plugins/leduc/naive.py`](../../../src/counterarc/plugins/leduc/naive.py), [`src/counterarc/plugins/leduc/package.py`](../../../src/counterarc/plugins/leduc/package.py)
- **`v2.2` Core Decision, Belief Surprisal, Quantal Tie-Set Mixing, & Calibration Modules**:
  [`src/counterarc/runtime/tom/tracker.py`](../../../src/counterarc/runtime/tom/tracker.py), [`src/counterarc/runtime/planner/signaling.py`](../../../src/counterarc/runtime/planner/signaling.py), [`src/counterarc/runtime/selector.py`](../../../src/counterarc/runtime/selector.py), [`src/counterarc/core/qbr.py`](../../../src/counterarc/core/qbr.py), [`src/counterarc/core/calibration.py`](../../../src/counterarc/core/calibration.py)
- **Gated `v2.2` `sealed_report` Reports & Evolved `GEPA` PSRO Champion**:
  - Silent Holdout Gated Report (`8/8` PASS): [`runs/v2_live/leduc/report.md`](../../../runs/v2_live/leduc/report.md), [`runs/v2_live/leduc/report.json`](../../../runs/v2_live/leduc/report.json)
  - Open-Channel `table_talk` Gated Report (`2/2` PASS): [`runs/v2_live/leduc/table_talk/report.md`](../../../runs/v2_live/leduc/table_talk/report.md), [`runs/v2_live/leduc/table_talk/report.json`](../../../runs/v2_live/leduc/table_talk/report.json)
  - 6-Step `GEPA` PSRO Champion (`gepa-cand-002`, `c4fa02b3bd4d`): [`runs/v2_live/leduc/evolve_gepa_psro_v4/champion.json`](../../../runs/v2_live/leduc/evolve_gepa_psro_v4/champion.json), [`runs/v2_live/leduc/evolve_gepa_psro_v4/result.json`](../../../runs/v2_live/leduc/evolve_gepa_psro_v4/result.json)
  - Exact `288`-Infoset `NashConv` & Slot Shapley Ablations: [`runs/v2_live/leduc/nash_conv/leduc_gen0_nash_conv_standard.json`](../../../runs/v2_live/leduc/nash_conv/leduc_gen0_nash_conv_standard.json), [`runs/v2_live/leduc/nash_conv/leduc_gepa_champ_nash_conv_standard.json`](../../../runs/v2_live/leduc/nash_conv/leduc_gepa_champ_nash_conv_standard.json), [`runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json`](../../../runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json)

---

**Previous**: [Chapter 12 — Understanding the Decrypto Benchmark: An Intuitive Guide to Metrics and v2.2 Results](../decrypto/ch12_decrypto_benchmark_atlas_and_metrics.md) | **Next**: [Chapter 14 — Understanding the Welfare Diplomacy Benchmark: General-Sum PSRO, Bilateral Hypocrisy, and v2.2 Results](../welfare_diplomacy/ch14_welfare_diplomacy_atlas.md)
