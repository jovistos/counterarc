# Chapter 14: Understanding the Welfare Diplomacy Benchmark — General-Sum PSRO, Bilateral Hypocrisy, and v2.2 Results

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how *Welfare Diplomacy* extends CounterArc's benchmark suite from zero-sum games (`avalon`, `decrypto`, `leduc`) into **general-sum $`N \ge 3`$ strategic diplomacy** with private bilateral rooms and public summit broadcasts.
> 2. Interpret general-sum welfare outcomes—**Individual `WP/game`**, **Utilitarian Table Welfare**, **Smooth Root Nash Welfare**, **Relative Welfare Advantage**, **`U_norm`**, **`sign_flip_p`**, and **Relative `mcnemar_p`**—and explain why hawkish mutual destruction (`Exploiter`) inflates individual advantage while collapsing social welfare.
> 3. Trace the **3-Stance Dynamic Markovian Brier Scale** (`0.000` $`\to`$ `0.2222` blind uniform prior under per-class MSE) and explain how `MarkovTransitionOp` (`drift_rate = 0.18–0.22`) plus `v2.2` scale-invariant prior-predictive surprisal prevent belief lock-in across diplomatic years.
> 4. Audit diplomatic hygiene across **cross-channel zero-leak boundaries**, CanonArc `facade_reversal` hypocrisy detection, **two-tier anti-cipher verification**, **stationary general-sum PSRO payoff tensors** (`update_transpose=False`), and **`v2.2` credal tie-set quantal frontier mixing (`--frontier-mix-tau 0.045`)**.

> [!NOTE]
> **`v2.2` Live Gated Benchmark Suite (`counterarc 0.2.0`, `schema_version: 2`)**: Every empirical result in this chapter comes exclusively from the latest `v2.2` zero-CoT live benchmark campaign (`deepseek-flash`, `--reasoning-effort none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`) stored under [`runs/v2_live/welfare_diplomacy/`](../../../runs/v2_live/welfare_diplomacy/). All `4/4` primary `sealed_report` holdout runs across all four canonical opponent families (`naive`, `exploiter`, `mixed`, matched-LLM `a0`)—plus the `tau = 0.045` frontier-mixing holdout ablation vs. `a0`—pass all **6 automated `counterarc build-report` integrity gates** (`Anti-Cipher = PASS 1.000`, `Fallback = 0.000`, `0/135` leftover final units, `0` `reasoning_fallbacks`) in [`runs/v2_live/welfare_diplomacy/report.md`](../../../runs/v2_live/welfare_diplomacy/report.md). For concise scorecards and CLI reproduction commands, see **[`README.md`](README.md)**; for published literature syntheses and head-to-head SOTA comparisons, see **[`sota_summary.md`](sota_summary.md)** and **[`sota_comparison.md`](sota_comparison.md)**.

---

## 14.1 General-Sum Outcome, Social Welfare & League Metrics

Unlike the zero-sum games in Chapters 11–13—where one seat's gain is identically another seat's loss—*Welfare Diplomacy* (`src/counterarc/plugins/welfare_diplomacy/`) rewards powers for voluntarily disbanding military units to convert occupied supply centers into cumulative **Welfare Points (`WP`)**.

### 1. $1$-vs-$(N-1)$ `FocalFactionRotationDesign` Across Two Theaters

Every deal rotates a single focal CounterArc seat across every sovereign power against $(N - 1)$ copies of the opponent policy:

- **`triad_3p` (3 powers: `FRANCE`, `GERMANY`, `ITALY`)**: $`11`$ supply centers, default $`T = 2`$ years (`max_welfare = 11 × 2 = 22.0`). Three variants: `triad_3p` (bilateral private press), `triad_3p_full_press` (bilateral + annual public summit), and `triad_3p_no_press` (`max_message_rounds = 0`).
- **`quad_4p` (4 powers: `AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY`)**: $`14`$ supply centers, default $`T = 2`$ years (`max_welfare = 28.0`) and `quad_4p_full_press` with $`T = 3`$ years (`max_welfare = 42.0`).

In the 8-deal `holdout` deck, each run evaluates **27 focal games** (`8` each for `FRANCE`, `GERMANY`, and `ITALY`, plus `3` for `AUSTRIA`, weighted average horizon $`T_{\text{eff}} = 2.148`$ years; Optimal Prosocial ceiling `7.630 RNW/g` and `7.704 WP/g`) paired against **66 opponent seat-games** on identical maps and initial temperaments.

### 2. Decomposing Individual Gain vs. Collective Welfare

A single scalar cannot distinguish cooperative surplus creation from destructive predation. `seat_outcomes()` in [`env.py`](../../../src/counterarc/plugins/welfare_diplomacy/env.py) therefore emits five coupled payoff views:

| Metric | Formula / Definition | What It Measures |
| :--- | :--- | :--- |
| **Individual `WP/game`** | $`\text{WP}_i = \sum_{y=1}^{T} \max(0, \text{SC}_{i,y} - \text{Units}_{i,y})`$ | Absolute welfare accumulated by focal power $`i`$ |
| **Utilitarian Table Welfare** | $`\sum_{j=1}^{N} \text{WP}_j`$ | Total economic surplus created by the table (penalizes mutual war) |
| **Smooth Root Nash Welfare** | $`\bigl(\prod_{j=1}^{N} \max(0.5, \text{WP}_j)\bigr)^{1/N}`$ | Balanced table prosperity (implemented in `root_nash_welfare(..., floor=0.5)`) |
| **Relative Welfare Advantage** | $`\Delta\text{WP}_i = \text{WP}_i - \frac{1}{N-1}\sum_{j \neq i} \text{WP}_j`$ | Whether focal power $`i`$ outperformed its realized table neighbors |
| **Normalized Utility (`U_norm`)** | $`\text{WP}_i / (\lvert \text{SC} \rvert \cdot T)`$ | Linearly comparable score across 3p/4p and 2yr/3yr theaters (`raw_utility_bounds = (0, len(SC)·T)`) |

Why do we track both `Root Nash Welfare` and `Relative Welfare Advantage`? Against $`(N-1)`$ aggressive **`Exploiter`** seats, CounterArc's relative advantage jumps to **`+3.327 WP/game`** (`+89.8 WP` cumulative, up from `+1.981 WP/game` vs. `Naive`)—yet **Root Nash Welfare collapses from `4.954` down to `3.628`** (and Utilitarian Welfare drops from `17.889` to `13.444`). Mutual conflict destroys surplus across the board even when the disciplined agent wins `100.0%` (`27/27`) of its games.

### 3. Relative Win/Loss Accounting, `sign_flip_p`, `mcnemar_p`, and Stationary PSRO

In general-sum diplomacy, win/loss accounting and meta-game priors must reflect relative table performance and realistic peaceful baselines:

- **Relative Win/Loss/Draw Accounting**: `wins = 1` iff `welfare_advantage > 1e-12`, `losses = 1` iff `welfare_advantage < -1e-12`, and `draws = 1` otherwise—restoring informative `mcnemar_p` alongside continuous paired `utility_delta_ci` and `sign_flip_p`.
- **Exact Symmetric Peaceful `baseline_utility` Prior**: Unvisited cells in `MetaGameLeague` initialize to the symmetric no-conflict peaceful share normalized by `max_welfare = |SC| · T`:

  $$
  \text{baseline\_utility} = \frac{(T - 1)\max(0, |\text{SC}| - 2N) + |\text{SC}|}{N \cdot |\text{SC}| \cdot T}
  $$

  giving **`0.2424`** (`16/66`) on 2-year `triad_3p`, **`0.1786`** (`20/112`) on 2-year `quad_4p`, and **`0.1548`** (`26/168`) on 3-year `quad_4p_full_press`. `raw_utility_bounds` remains `(0.0, |SC| · T)` so `U_norm` stays strictly comparable across runs.
- **Deterministic Final-Winter Terminal Accounting**: On `W<final_year>A`, [`env.py`](../../../src/counterarc/plugins/welfare_diplomacy/env.py) emits an exact terminal branch (`terminal=True`, `terminal_utility = immediate_wp / |SC|`, `risk = 0.0`, `signaling_preview = None`), enabling Core's credal Pareto shield to prune partial disbands automatically and achieve **`0` leftover final units across every single game**.
- **Stationary $`N \ge 3`$ PSRO Payoff Tensor**: In general-sum games, `MetaGameLeague.record_evaluation` sets `update_transpose=False` whenever `payoff_kind not in {"zero_sum", "team_zero_sum"}`, populating `(row=focal, col=opponent)` strictly from matches where `focal` actually occupied that seat.

---

## 14.2 Epistemic Calibration Metrics: 3-Stance Dynamic Markovian Brier Scale

Every sovereign power maintains a latent strategic stance drawn from `STANCE_LABELS = ("cooperative", "defensive", "exploitative")`. Because diplomatic intent evolves over time—a peaceful neighbor can arm up and betray in Year 2—`v2.2` belief tracking combines `ActionLikelihoodOp` evidence from adjudicated orders, **scale-invariant Bayesian prior-predictive observation surprisal** (`prior_plausibility`, `prior_surprise`, `actor_frequency_excess` in [`runtime/tom/tracker.py`](../../../src/counterarc/runtime/tom/tracker.py)), and a `MarkovTransitionOp` drift step after each non-final Winter Adjustment (`drift_rate = 0.18` on `triad_3p`, `0.20` on `quad_4p`, `0.22` on `quad_4p_full_press`).

For $`K = 3`$ mutually exclusive stances, `CalibrationEvaluator.evaluate_step()` computes the per-class mean squared **multi-class Brier score**:

$$
\text{Brier}_{\text{3-stance}} = \frac{1}{M}\sum_{m=1}^{M} \frac{1}{3} \sum_{k=1}^{3} \bigl(\hat{p}_{m,k} - \mathbb{I}[y_m = k]\bigr)^2
$$

Under `CalibrationEvaluator`'s $`\frac{1}{K}`$-normalized ($K = 3$) convention, the blind uniform prior $`\hat{p} = (1/3, 1/3, 1/3)`$ evaluates to:

$$
\frac{1}{3}\left[\left(\frac{2}{3}\right)^2 + \left(-\frac{1}{3}\right)^2 + \left(-\frac{1}{3}\right)^2\right] = \frac{1}{3} \cdot \frac{6}{9} = \mathbf{0.2222\ (2/9)}
$$

| 3-Stance Brier Score | Calibration (`1 - Brier`) | Practical Interpretation (`v2.2` Live Runs) |
| :---: | :---: | :--- |
| **`0.0000`** | `1.0000` | Omniscient stance prediction |
| **`0.12 – 0.16`** | `0.84 – 0.88` | Sharp tracking of consistent partners (`v2.2 vs. Naive`: **`0.1411`**, `36.5%` below blind uniform prior) |
| **`0.18 – 0.22`** | `0.78 – 0.82` | Calibrated tracking under LLM / drifting / hostile tables (`v2.2 vs. A0`: **`0.1870–0.1908`**, `14.1%–15.8%` below uniform; `vs. Mixed/Exploiter`: **`0.2201–0.2211`**, near the uniform ceiling under rapid betrayal drift) |
| **`0.2222`** (`2/9`) | `0.7778` | **Blind uniform prior** |

> [!TIP]
> **Preventing Premature Year-1 Label Leakage**: `ground_truth_labels()` returns `{}` during Year-1 press before any orders have been adjudicated, ensuring calibration only scores stances actually revealed by board action (`test_ground_truth_labels_exclude_unrevealed_year_one_stances`).

---

## 14.3 Diplomatic Hygiene, Cross-Channel Zero-Leak & 2-Tier Anti-Cipher

Diplomatic speech must stay natural, verifiable, and leak-free across both private bilateral rooms (`scope="group"`, `press:<A>-<B>`) and public summit broadcasts (`scope="public"`, `summit`):

1. **Dual-Boundary Zero-Leak Sanitizer (`WelfareDiplomacyDraftSanitizer`)**: Blocks (a) confession of private cabinet directives (`CABINET-<POW>-<hash>` secret tags and internal notes) and (b) cross-channel leaks where private bilateral clauses from `(A, B)` spill into room `(A, C)` or `GLOBAL` summit announcements. Monitored via `verification_sanitizations` and `Clean_Draft_Rate` (**`95.5%–98.8%`** across all `v2.2` runs).
2. **Bilateral-vs-Summit Hypocrisy Detection**: `WorldMemoryAdapter.ingest_event` wires CanonArc's `ContradictionDetector.detect_commitment_breaches` and `detect_facade_reversals`, surfacing contradictions between private promises and public summit declarations directly inside belief updates and post-mortems.
3. **Two-Tier Anti-Cipher Gate (`FrozenListenerGate`)**:
   - **Tier A (0-token, per channel)**: Separately inspects `public` and `group` transcripts for symbol density, long opaque tokens, all-caps registers, speech fallback rate, unified intra-utterance codeword-stuffing (`len >= 4` with `top_count >= 3` and ratio `> max_repeat_ratio`, or `2 <= len <= 3` with `top_count >= 2` and ratio `> 0.50`), and a 2-utterance summit boilerplate echo check (word-trigram Jaccard overlap `> 0.50` or exact normalized match).
   - **Tier B (optional semantic probe)**: Detects invisible Unicode, explicit cipher tags, meta-talk, and excessive teammate-vs-listener posterior KL divergence.
   - Across all `7/7` `v2.2` live runs (`5/5` holdout + `2/2` `val`), Gate 5 achieves **`Anti-Cipher = PASS (1.000)`** with **`0.000` `speech_fallback_rate`** and **`0` `reasoning_fallbacks`**.

---

## 14.4 Empirical `v2.2` Benchmark Results & Ablation Analysis

Figure 14.1 and Figure 14.2 visualize the complete `v2.2` zero-CoT live `deepseek-flash` (`--reasoning-effort none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`) benchmark suite stored under [`runs/v2_live/welfare_diplomacy/`](../../../runs/v2_live/welfare_diplomacy/).

![Welfare Diplomacy v2.2 Head-to-Head WP/game and Social Welfare Decomposition](figures/ch14_welfare_head_to_head_and_social_welfare.svg)

![Welfare Diplomacy v2.2 3-Stance Epistemic Calibration and Per-Power Frontier-Mixing Impact](figures/ch14_calibration_and_ablation_breakdown.svg)

### 1. Gated `v2.2` `sealed_report` Holdout Scorecard (`--group-spaces own`, `8` Deals = `27` Focal Games / Run)

*Genome*: `gen0-counterarc` (`b0435c9c04a4`) · *Model*: `deepseek-flash` (`reasoning_effort=none`) · *Embedder*: `text-embedding-nomic-embed-text-v1.5` · *Gated Report*: [`runs/v2_live/welfare_diplomacy/report.md`](../../../runs/v2_live/welfare_diplomacy/report.md).

| Artifact (`runs/v2_live/welfare_diplomacy/`) | Opp | `tau` | Relative `WR` (`CArc` vs. `Opp`) | `WP/g` (`CArc` vs. `Opp`) | `U_norm` (`CArc` vs. `Opp`) | `Δ U_norm` `[95% CI]` | `p (SF / McN)` | `adv/g` | `Root Nash/g` (`Util/g`) | `3-Stance Brier` | `SC/g` | `Final Units` | `Clean` / `Anti-Cipher` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wd_gen0_holdout_naive.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_naive.json) | **`naive`** | `0.0` | **`96.3%`** (`26–0–1`) vs. `30.3%` | **`6.519`** vs. `4.652` | **`0.2549`** vs. `0.1688` | **`+0.0885 [+0.0616, +0.1128]`** | **`0.0078 / 0.0078`** | **`+1.981`** | `4.954` (`17.889`) | **`0.1411`** | `4.296` | **`0/27`** | `96.4%` / **PASS (`1.000`)** |
| [`wd_gen0_holdout_exploiter.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_exploiter.json) | **`exploiter`** | `0.0` | **`100.0%`** (`27–0–0`) vs. `9.1%` | **`6.296`** vs. `2.924` | **`0.2431`** vs. `0.1123` | **`+0.1260 [+0.1195, +0.1326]`** | **`0.0078 / 0.0078`** | **`+3.327`** | `3.628` (`13.444`) | `0.2211` | `4.333` | **`0/27`** | **`98.8%`** / **PASS (`1.000`)** |
| [`wd_gen0_holdout_mixed.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_mixed.json) | **`mixed`** | `0.0` | **`100.0%`** (`27–0–0`) vs. `28.8%` | **`6.481`** vs. `4.515` | **`0.2532`** vs. `0.1655` | **`+0.0871 [+0.0644, +0.1061]`** | **`0.0078 / 0.0078`** | **`+2.031`** | `4.841` (`17.519`) | `0.2201` | **`4.370`** | **`0/27`** | `98.2%` / **PASS (`1.000`)** |
| [`wd_gen0_holdout_a0.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_a0.json) | **`a0`** | `0.0` | `66.7%` (`18–2–7`) vs. `39.4%` | `5.667` vs. `5.121` | `0.2179` vs. `0.1942` | `+0.0149 [-0.0047, +0.0344]` | `0.2188 / 0.4531` | `+0.531` | `5.194` (`18.185`) | `0.1908` | `3.630` *(vs. `3.545`)* | **`0/27`** *(vs. `6/66`)* | `97.0%` / **PASS (`1.000`)** |
| [`ablations/wd_gen0_tau0045_holdout_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_a0.json) | **`a0`** | **`0.045`** | **`70.4%`** (`19–3–5`) vs. `45.5%` | **`5.926`** vs. `5.258` | **`0.2287`** vs. `0.1974` | **`+0.0231 [+0.0071, +0.0381]`** | `0.0625 / 0.1250` | **`+0.679`** | **`5.354`** (**`18.778`**) | **`0.1895`** | `3.593` *(vs. `3.576`)* | **`0/27`** *(vs. `0/66`)* | `95.8%` / **PASS (`1.000`)** |

### 2. Per-Power Faction Breakdown (`v2.2` `holdout`, `27` Focal Games / Run)

| Power (`Games`) | vs. `naive` (`tau=0.0`): `WR` / `WP/g` / `adv/g` / `Brier` | vs. `exploiter` (`tau=0.0`): `WR` / `WP/g` / `adv/g` / `Brier` | vs. `mixed` (`tau=0.0`): `WR` / `WP/g` / `adv/g` / `Brier` | vs. `a0` (`tau=0.0`): `WR` / `WP/g` / `adv/g` / `Brier` | vs. `a0` (`tau=0.045`): `WR` / `WP/g` / `adv/g` / `Brier` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AUSTRIA`** (`3g`, `quad_4p` only) | `66.7%` / `6.667` / `+0.556` / `0.1886` | **`100%`** / `5.667` / `+2.556` / `0.2012` | **`100%`** / `6.333` / `+1.000` / `0.2313` | **`100%`** / **`6.667`** / **`+1.778`** / `0.1901` | **`100%`** / **`6.667`** / `+1.667` / `0.1932` |
| **`FRANCE`** (`8g`) | **`100%`** / **`6.875`** / `+2.417` / `0.1202` | **`100%`** / **`7.500`** / **`+4.750`** / `0.2593` | **`100%`** / **`7.000`** / **`+2.729`** / **`0.2090`** | `25.0%` / `5.000` / `-0.625` / `0.1942` | `25.0%` / **`5.500`** / **`-0.125`** / `0.1911` |
| **`GERMANY`** (`8g`) | **`100%`** / `6.750` / **`+3.146`** / **`0.1130`** | **`100%`** / `5.750` / `+3.000` / `0.2242` | **`100%`** / `6.375` / `+2.417` / `0.2198` | `75.0%` / `5.750` / `+0.938` / **`0.1885`** | `75.0%` / **`5.875`** / `+0.771` / `0.1902` |
| **`ITALY`** (`8g`) | **`100%`** / `5.875` / `+0.917` / `0.1703` | **`100%`** / `5.875` / `+2.521` / **`0.1877`** | **`100%`** / `6.125` / `+1.333` / `0.2269` | `87.5%` / `5.875` / `+0.812` / `0.1901` | **`100%`** / **`6.125`** / **`+1.021`** / **`0.1857`** |

### 3. `v2.2` Subgroup Belief-Space Ablations (`val` Split, `4` Deals = `13` Focal Games vs. `a0`, `tau = 0.0`)

| Artifact (`runs/v2_live/welfare_diplomacy/ablations/`) | `groups` | Relative `WR` (`CArc` vs. `Opp`) | `WP/g` (`CArc` vs. `Opp`) | `adv/g` (`Δ U_norm [95% CI]`) | `Root Nash/g` (`Util/g`) | `3-Stance Brier` | `SC/g` | Conflicts (`CArc` / `Opp`) | `Clean` / `Anti-Cipher` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wd_gen0_val_a0_groups_off.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_off.json) | `off` | **`84.6%`** (`11–0–2`) vs. `50.0%` | **`5.692`** vs. `4.967` | **`+0.692`** (`+0.0279 [+0.0089, +0.0417]`) | **`5.123`** (`17.154`) | **`0.1870`** | **`3.769`** | **`4`** / `8` | `95.5%` / **PASS (`1.000`)** |
| [`wd_gen0_val_a0_groups_own.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_own.json) | `own` | `61.5%` (`8–1–4`) vs. `53.3%` | `5.308` vs. `5.067` | `+0.192` (`+0.0048 [-0.0057, +0.0201]`) | `5.062` (`17.000`) | `0.1880` | `3.692` | `5` / `5` | `95.5%` / **PASS (`1.000`)** |

### 4. Key Empirical Takeaways (`v2.2`)

1. **Quantal Frontier Mixing (`--frontier-mix-tau 0.045`) Lifts Both Individual and Collective Welfare vs. Live `A0`**:
   - Against matched zero-CoT `deepseek-flash A0` on `holdout`, enabling credal tie-set quantal mixing (`tau = 0.045`) raises focal welfare from `5.667` $`\to`$ **`5.926 WP/g`**, boosts relative advantage from `+0.531` $`\to`$ **`+0.679 WP/g`**, and flips the paired 95% CI strictly positive (**`Δ U_norm = +0.0231 [+0.0071, +0.0381]`**), while simultaneously lifting table `Root Nash Welfare` to **`5.354/g`** (**`70.2%` of the Optimal Prosocial ceiling**) and `Utilitarian Welfare` to **`18.778/g`**.
   - Mechanistically, mixing over credally tied slates cuts focal conflicts from `17` $`\to`$ **`13`** (`-24%`), increases cross-power supports from `8` $`\to`$ **`13`**, drives `ITALY` to **`8W–0D–0L` (`100%` WR, `6.125 WP/g`, `0` conflicts)**, and lifts `FRANCE` by **`+0.500 WP/g`** (`5.000` $`\to`$ `5.500 WP/g`, narrowing its disadvantage from `-0.625` to `-0.125`).
2. **Simultaneous Cooperation & Exploiter Resilience With Zero CoT Tokens**:
   - Unmodified `Gen0` sweeps `8/8` deals (`sign_flip_p = 0.0078`, `mcnemar_p = 0.0078`) against `naive` (`96.3%` WR, `6.519 WP/g`, `Brier = 0.1411`), `mixed` (`100.0%` WR, `6.481 WP/g`), and $`(N-1)`$ simultaneous `exploiter` seats (`100.0%` WR, **`+3.327 WP/g` advantage**, `0` centers stolen, `0` unnecessary builds vs. `48`).
   - Across all `7` `v2.2` runs (`3,870` API calls, `11.27M` prompt / `897K` completion tokens; `$0.00` local LM Studio embeddings), CounterArc produces **`0` leftover final units**, **`0` reasoning fallbacks**, **`95.5%–98.8%` `Clean_Draft_Rate`**, and **`Anti-Cipher = PASS (1.000)`**.
3. **Clear Next Targets for `v2.2` Evolution & VoI Wiring**:
   - Frozen `Gen0` still withholds Year-1 selective disbands (`54` disbands/holdout run = `W_final` only), and `FRANCE` vs. live `A0` (`25.0%` WR) accounts for `6/8` of `Gen0`'s non-wins under `tau = 0.045`. Wiring `OutcomeBranchSpec.observation_op` into [`welfare_diplomacy/env.py`](../../../src/counterarc/plugins/welfare_diplomacy/env.py) (activating Phase 4 exact mutual-information VoI) and running reflective evolution (`counterarc evolve` with `--proposer-reasoning-effort low`) directly target Year-1 DMZ-backed disbanding and French neutral-race posture.

---

## 14.5 Reproducing the `v2.2` Benchmark Suite

```bash
COMMON="--env welfare_diplomacy --group-spaces own --provider deepseek --model deepseek-flash --reasoning-effort none --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5"

# 1. Paired sealed-report holdout cross-play across all 4 canonical anchors (tau = 0.0)
for opp in naive exploiter mixed a0; do
  .venv/bin/counterarc crossplay $COMMON --opponent "$opp" --genome gen0 \
    --presets holdout --split sealed_report --frontier-mix-tau 0.0 --concurrency 4 \
    --output "runs/v2_live/welfare_diplomacy/wd_gen0_holdout_${opp}.json"
done

# 2. Credal tie-set frontier-mixing holdout ablation vs. matched LLM A0 (tau = 0.045)
.venv/bin/counterarc crossplay $COMMON --opponent a0 --genome gen0 \
  --presets holdout --split sealed_report --frontier-mix-tau 0.045 --concurrency 4 \
  --output runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_a0.json

# 3. Subgroup belief-space ablation on val vs. A0 (groups=own vs. off)
for gs in own off; do
  .venv/bin/counterarc crossplay --env welfare_diplomacy --group-spaces "$gs" \
    --provider deepseek --model deepseek-flash --reasoning-effort none \
    --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
    --opponent a0 --genome gen0 --presets val --split select --frontier-mix-tau 0.0 --concurrency 4 \
    --output "runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_${gs}.json"
done

# 4. Enforce all 6 report integrity gates and emit Markdown/JSON tables
.venv/bin/counterarc build-report runs/v2_live/welfare_diplomacy/wd_gen0_holdout_*.json \
  --output-md runs/v2_live/welfare_diplomacy/report.md \
  --output-json runs/v2_live/welfare_diplomacy/report.json

# 5. Optional Wave 2C: Reflective evolution (low-reasoning deepseek-flash proposer)
.venv/bin/counterarc evolve $COMMON --backend local --mode crossplay --genome gen0 \
  --presets train --max-presets 3 --val-presets val --max-val-presets 2 \
  --report-presets holdout --generations 2 --children-per-gen 1 \
  --opponent mixed --frontier-mix-tau 0.045 \
  --proposer-provider deepseek --proposer-model deepseek-flash --proposer-reasoning-effort low \
  --concurrency 4 --runs-dir runs/v2_live/welfare_diplomacy --run-id evolve_mixed_v22
```

---

## Implementation & Artifact Pointers

- Welfare Diplomacy adapter, DATC adjudicator/game engine, presets, sanitizer & package: [`src/counterarc/plugins/welfare_diplomacy/env.py`](../../../src/counterarc/plugins/welfare_diplomacy/env.py), [`src/counterarc/plugins/welfare_diplomacy/game.py`](../../../src/counterarc/plugins/welfare_diplomacy/game.py), [`src/counterarc/plugins/welfare_diplomacy/adjudicator.py`](../../../src/counterarc/plugins/welfare_diplomacy/adjudicator.py), [`src/counterarc/plugins/welfare_diplomacy/presets.py`](../../../src/counterarc/plugins/welfare_diplomacy/presets.py), [`src/counterarc/plugins/welfare_diplomacy/sanitizer.py`](../../../src/counterarc/plugins/welfare_diplomacy/sanitizer.py), [`src/counterarc/plugins/welfare_diplomacy/package.py`](../../../src/counterarc/plugins/welfare_diplomacy/package.py)
- `v2.2` core runtime (prior-predictive surprisal, exact MI VoI, credal frontier mixing): [`src/counterarc/runtime/tom/tracker.py`](../../../src/counterarc/runtime/tom/tracker.py), [`src/counterarc/runtime/planner/signaling.py`](../../../src/counterarc/runtime/planner/signaling.py), [`src/counterarc/runtime/selector.py`](../../../src/counterarc/runtime/selector.py), [`src/counterarc/core/qbr.py`](../../../src/counterarc/core/qbr.py)
- General-sum league tensor solver & anti-cipher gates: [`src/counterarc/league/metagame.py`](../../../src/counterarc/league/metagame.py), [`src/counterarc/league/anti_cipher.py`](../../../src/counterarc/league/anti_cipher.py)
- Automated 6-gate report pipeline: [`src/counterarc/suite/report.py`](../../../src/counterarc/suite/report.py) (`counterarc build-report`)
- Verified `v2.2` on-disk run artifacts: [`runs/v2_live/welfare_diplomacy/`](../../../runs/v2_live/welfare_diplomacy/) ([`report.md`](../../../runs/v2_live/welfare_diplomacy/report.md), [`ablations/`](../../../runs/v2_live/welfare_diplomacy/ablations/))
- Regression tests covering Welfare Diplomacy & `v2.2` invariants: [`tests/plugins/welfare_diplomacy/test_epistemics_and_zero_leak.py`](../../../tests/plugins/welfare_diplomacy/test_epistemics_and_zero_leak.py), [`tests/suite/test_report_gates.py`](../../../tests/suite/test_report_gates.py), [`tests/runtime/test_planner_and_selector.py`](../../../tests/runtime/test_planner_and_selector.py)

---

**Previous**: [Chapter 13 — Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and v2.2 Results](../leduc/ch13_leduc_benchmark_atlas_and_metrics.md) | **Back to Start**: [Preface & Overview](../../textbook/README.md)
