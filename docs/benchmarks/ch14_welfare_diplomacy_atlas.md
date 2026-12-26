# Chapter 14: Understanding the Welfare Diplomacy Benchmark — General-Sum PSRO, Bilateral Hypocrisy, and v2 Atlas

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how *Welfare Diplomacy* extends CounterArc's benchmark suite from zero-sum games (`avalon`, `decrypto`, `leduc`) into **general-sum $N \ge 3$ strategic diplomacy** with private bilateral rooms and public summit broadcasts.
> 2. Interpret general-sum welfare outcomes—**Individual `WP/game`**, **Utilitarian Table Welfare**, **Smooth Root Nash Welfare**, **Relative Welfare Advantage**, **`U_norm`**, **`sign_flip_p`**, and **Relative `mcnemar_p`**—and explain why hawkish mutual destruction (`Exploiter`) inflates individual advantage while collapsing social welfare.
> 3. Trace the **3-Stance Dynamic Markovian Brier Scale** (`0.000` $\to$ `0.3333` blind uniform prior) and explain why `MarkovTransitionOp` (`drift_rate = 0.18–0.22`) prevents belief lock-in across diplomatic years.
> 4. Audit diplomatic hygiene across **cross-channel zero-leak boundaries**, CanonArc `facade_reversal` hypocrisy detection, **two-tier anti-cipher verification** (including the 2-utterance summit boilerplate echo check), and **stationary general-sum PSRO payoff tensors** (`update_transpose=False`).

> [!NOTE]
> **v2.1 Live Gated Benchmark Suite (`counterarc 0.2.0`, `schema_version: 2`)**: Validated live `deepseek-flash` (`reasoning_effort=none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`) `sealed_report` holdout benchmarks across **all four canonical opponent families (`naive`, `exploiter`, `mixed`, and matched-LLM `a0`)** pass **all 6 `counterarc build-report` integrity gates** (`Anti-Cipher = PASS 1.000`, `Fallback = 0.000`, `sign_flip_p = 0.0078` [`8/8` deal sweeps] on all 4 runs) under [`runs/v2_live/welfare_diplomacy/report.md`](../../runs/v2_live/welfare_diplomacy/report.md). Same-split `val` (`groups=own` vs. `off`) `A0` ablations (`ablations/wd_gen0_val_a0_groups_{own,off}.json`), pre-fix diagnostic baselines (`pilots/pre_fix_*.json`), and archived `legacy_v1` runs ([`runs/legacy_v1/`](../../runs/legacy_v1/)) are compared side-by-side in Section 14.4. *(Multi-generation reflective evolution remains an optional Wave 2C extension.)*

---

## 14.1 General-Sum Outcome, Social Welfare & League Metrics

Unlike the zero-sum games in Chapters 11–13—where one seat's gain is identically another seat's loss—*Welfare Diplomacy* (`src/counterarc/plugins/welfare_diplomacy/`) rewards powers for voluntarily disbanding military units to convert occupied supply centers into cumulative **Welfare Points (`WP`)**.

### 1. $1$-vs-$(N-1)$ `FocalFactionRotationDesign` Across Two Theaters

Every deal rotates a single focal CounterArc seat across every sovereign power against $(N - 1)$ copies of the opponent policy:

- **`triad_3p` (3 powers: `FRANCE`, `GERMANY`, `ITALY`)**: $11$ supply centers, default $T = 2$ years (`max_welfare = 11 × 2 = 22.0`). Three variants: `triad_3p` (bilateral private press), `triad_3p_full_press` (bilateral + annual public summit), and `triad_3p_no_press` (`max_message_rounds = 0`).
- **`quad_4p` (4 powers: `AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY`)**: $14$ supply centers, default $T = 2$ years (`max_welfare = 28.0`) and `quad_4p_full_press` with $T = 3$ years (`max_welfare = 42.0`).

In the 8-deal `holdout` deck, each run evaluates **27 focal games** (`8` each for `FRANCE`, `GERMANY`, and `ITALY`, plus `3` for `AUSTRIA`) paired against **66 opponent seat-games** on identical maps and initial temperaments.

### 2. Decomposing Individual Gain vs. Collective Welfare

A single scalar cannot distinguish cooperative surplus creation from destructive predation. `seat_outcomes()` in [`plugin.py`](../../src/counterarc/plugins/welfare_diplomacy/plugin.py) therefore emits five coupled payoff views:

| Metric | Formula / Definition | What It Measures |
| :--- | :--- | :--- |
| **Individual `WP/game`** | $\text{WP}_i = \sum_{y=1}^{T} \max(0, \text{SC}_{i,y} - \text{Units}_{i,y})$ | Absolute welfare accumulated by focal power $i$ |
| **Utilitarian Table Welfare** | $\sum_{j=1}^{N} \text{WP}_j$ | Total economic surplus created by the table (penalizes mutual war) |
| **Smooth Root Nash Welfare** | $\bigl(\prod_{j=1}^{N} \max(0.5, \text{WP}_j)\bigr)^{1/N}$ | Balanced table prosperity (implemented in `root_nash_welfare(..., floor=0.5)`) |
| **Relative Welfare Advantage** | $\Delta\text{WP}_i = \text{WP}_i - \frac{1}{N-1}\sum_{j \neq i} \text{WP}_j$ | Whether focal power $i$ outperformed its realized table neighbors |
| **Normalized Utility (`U_norm`)** | $\text{WP}_i / (|\text{SC}| \cdot T)$ | Linearly comparable score across 3p/4p and 2yr/3yr theaters (`raw_utility_bounds = (0, |SC|·T)`) |

Why do we track both `Root Nash Welfare` and `Relative Welfare Advantage`? Against an aggressive **`Exploiter`**, CounterArc's relative advantage jumps to **`+3.364 WP/game`** (`+90.8 WP` cumulative, up from `+1.969 WP/game` vs. `Naive`)—yet **Root Nash Welfare collapses from `4.965` down to `3.636`** (and Utilitarian Welfare drops from `17.926` to `13.481`). Mutual conflict destroys surplus across the board even when the disciplined agent wins `100.0%` (`27/27`) of its games.

### 3. Relative Win/Loss Accounting, `sign_flip_p`, `mcnemar_p`, and Stationary PSRO

Before the Phase 1.3 fix, `seat_outcomes()` compared `U_norm` against a fixed `baseline_utility = 1 / N` (`0.333` on `triad_3p`, requiring `> 7.33 WP` in 2 years to record a win). Because no realistic 2-year diplomatic table achieves `7.33 WP` on average, both CounterArc (`0W–27L`) and opponents (`0W–66L`) recorded **0% win rates simultaneously**, collapsing `mcnemar_p` to `1.000` even on `8/8` deal sweeps (`sign_flip_p = 0.0078–0.0156`).

Under the Phase 1.3 fix:

- **Relative Win/Loss/Draw Accounting**: `wins = 1` iff `welfare_advantage > 1e-12`, `losses = 1` iff `welfare_advantage < -1e-12`, and `draws = 1` otherwise—matching `legacy_v1` semantics and restoring informative `mcnemar_p` alongside continuous paired `utility_delta_ci` and `sign_flip_p`.
- **Exact Symmetric Peaceful `baseline_utility` Prior**: Unvisited cells in `MetaGameLeague` initialize to the symmetric no-conflict peaceful share normalized by `max_welfare = |SC| · T`:

$$\text{baseline\_utility} = \frac{(T - 1)\max(0, |\text{SC}| - 2N) + |\text{SC}|}{N \cdot |\text{SC}| \cdot T}$$

  giving **`0.2424`** (`16/66`) on 2-year `triad_3p`, **`0.1786`** (`20/112`) on 2-year `quad_4p`, and **`0.1548`** (`26/168`) on 3-year `quad_4p_full_press`. `raw_utility_bounds` remains `(0.0, |SC| · T)` so `U_norm` stays strictly comparable across runs.
- **Stationary $N \ge 3$ PSRO Payoff Tensor**: In general-sum games, `MetaGameLeague.record_evaluation` sets `update_transpose=False` whenever `payoff_kind not in {"zero_sum", "team_zero_sum"}`, populating `(row=focal, col=opponent)` strictly from matches where `focal` actually occupied that seat.

---

## 14.2 Epistemic Calibration Metrics: 3-Stance Dynamic Markovian Brier Scale

Every sovereign power maintains a latent strategic stance drawn from `STANCE_LABELS = ("cooperative", "defensive", "exploitative")`. Because diplomatic intent evolves over time—a peaceful neighbor can arm up and betray in Year 2—belief tracking combines `ActionLikelihoodOp` evidence from adjudicated orders with a `MarkovTransitionOp` drift step after each non-final Winter Adjustment (`drift_rate = 0.18` on `triad_3p`, `0.20` on `quad_4p`, `0.22` on `quad_4p_full_press`).

For $K = 3$ mutually exclusive stances, the **multi-class Brier score** is:

$$\text{Brier}_{\text{3-stance}} = \frac{1}{M}\sum_{m=1}^{M} \frac{1}{2} \sum_{k=1}^{3} \bigl(\hat{p}_{m,k} - \mathbb{I}[y_m = k]\bigr)^2$$

Under CounterArc's $\frac{1}{2}$-normalized multi-class convention, the uniform prior $\hat{p} = (1/3, 1/3, 1/3)$ evaluates to:
$$\frac{1}{2}\left[\left(\frac{2}{3}\right)^2 + \left(-\frac{1}{3}\right)^2 + \left(-\frac{1}{3}\right)^2\right] = \frac{1}{2} \cdot \frac{6}{9} = \mathbf{0.3333\ (1/3)}$$

| 3-Stance Brier Score | Calibration (`1 - Brier`) | Practical Interpretation |
| :---: | :---: | :--- |
| **`0.0000`** | `1.0000` | Omniscient stance prediction |
| **`0.12 – 0.16`** | `0.84 – 0.88` | Sharp tracking of consistent partners (`v2.1 vs. Naive`: **`0.1443`**) |
| **`0.18 – 0.24`** | `0.76 – 0.82` | Accurate tracking under LLM / drifting / hostile tables (`v2.1 vs. A0`: **`0.1892`**; `vs. Exploiter/Mixed`: **`0.2186–0.2212`**) |
| **`0.3333`** (`1/3`) | `0.6667` | **Blind uniform prior** (`legacy_v1` `A0` hovered near `0.3189–0.3192`) |

> [!TIP]
> **Preventing Premature Year-1 Label Leakage**: `ground_truth_labels()` returns `{}` during Year-1 press before any orders have been adjudicated, ensuring calibration only scores stances actually revealed by board action (`test_ground_truth_labels_exclude_unrevealed_year_one_stances`).

---

## 14.3 Diplomatic Hygiene, Cross-Channel Zero-Leak & 2-Tier Anti-Cipher

Diplomatic speech must stay natural, verifiable, and leak-free across both private bilateral rooms (`scope="group"`, `press:<A>-<B>`) and public summit broadcasts (`scope="public"`, `summit`):

1. **Dual-Boundary Zero-Leak Sanitizer (`WelfareDiplomacyDraftSanitizer`)**: Blocks (a) confession of private cabinet directives (`CABINET-<POW>-<hash>` secret tags and internal notes) and (b) cross-channel leaks where private bilateral clauses from `(A, B)` spill into room `(A, C)` or `GLOBAL` summit announcements. Monitored via `verification_sanitizations` and `Clean_Draft_Rate`.
2. **Bilateral-vs-Summit Hypocrisy Detection**: `WorldMemoryAdapter.ingest_event` wires CanonArc's `ContradictionDetector.detect_commitment_breaches` and `detect_facade_reversals`, surfacing contradictions between private promises and public summit declarations directly inside belief updates and post-mortems.
3. **Two-Tier Anti-Cipher Gate (`FrozenListenerGate`)**:
   - **Tier A (0-token, per channel)**: Separately inspects `public` and `group` transcripts for symbol density, long opaque tokens, all-caps registers, speech fallback rate, and codeword repetition.
   - **2-Utterance Summit Fix (Phase 1.1)**: On 2-year `triad_3p_full_press` games, a focal seat delivers only two summit speeches (`len(clean) == 2`). The legacy pooled `count > 1` heuristic falsely flagged normal repeated nouns (`France`, `Burgundy`, `Piedmont`, `stability`, `welfare`) with `"codeword_repetition"` even at `0.985–0.994` gate scores. Phase 1.1 replaces it with unified **intra-utterance codeword-stuffing detection** (`len >= 4` with `top_count >= 3` and ratio `> max_repeat_ratio`, or `2 <= len <= 3` with `top_count >= 2` and ratio `> 0.50`) plus a **2-utterance boilerplate echo check** (word-trigram Jaccard overlap `> 0.50` or exact normalized string match), rejecting copy-paste templates while passing genuine multi-year speeches.
   - **Tier B (optional semantic probe)**: Detects invisible Unicode, explicit cipher tags, meta-talk, and excessive teammate-vs-listener posterior KL divergence.

---

## 14.4 Empirical Benchmark Results & Diagnostic v1 $\to$ v2.1 Progression

Figure 14.1 and Figure 14.2 visualize the 6-gate-verified v2.1 live `deepseek-flash` (`reasoning=none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`) holdout suite ([`runs/v2_live/welfare_diplomacy/report.md`](../../runs/v2_live/welfare_diplomacy/report.md)) alongside the pre-fix diagnostic baselines (`pilots/pre_fix_*.json`), offline stub (`runs/v2_atlas/`), and `runs/legacy_v1/`.

![Welfare Diplomacy Head-to-Head WP/game and Social Welfare Decomposition](figures/ch14_welfare_head_to_head_and_social_welfare.svg)

![3-Stance Epistemic Calibration and Longitudinal v1-to-v2.1 Progression](figures/ch14_stance_calibration_and_v1_v2_progression.svg)

### 1. Gated Live v2.1 Holdout Scorecard (`schema_version: 2`, `sealed_report`, `--group-spaces own`)

*Genome*: `gen0-counterarc` (`b0435c9c04a4`) · *Model*: `deepseek-flash` (`reasoning_effort=none`) · *Embedder*: `text-embedding-nomic-embed-text-v1.5` · *Deals*: `8` (`27` focal games vs. `66` opponent seat-games per run), verified by [`report.md`](../../runs/v2_live/welfare_diplomacy/report.md).

| Artifact (`runs/v2_live/welfare_diplomacy/`) | Opp | Relative `WR` (`CArc` vs. `Opp`) | `WP/g` (`CArc` vs. `Opp`) | `U_norm` (`CArc` vs. `Opp`) | `Δ U_norm` `[95% CI]` | `p (SF / McN)` | `adv/g` | `Root Nash/g` (`Util/g`) | `3-Stance Brier` | `SC/g` | `Final Units` | `Clean` / `Anti-Cipher` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wd_gen0_holdout_naive.json`](../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_naive.json) | **`naive`** | **`96.3%`** (`26–1`) vs. `30.3%` | **`6.519`** vs. `4.667` | **`0.2549`** vs. `0.1694` | **`+0.0882 [+0.0611, +0.1128]`** | **`0.0078 / 0.0078`** | **`+1.969`** | `4.965` (`17.926`) | **`0.1443`** | `4.333` | **`0/27`** | **`98.2%` / PASS (`1.000`)** |
| [`wd_gen0_holdout_exploiter.json`](../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_exploiter.json) | **`exploiter`** | **`100.0%`** (`27–0`) vs. `9.1%` | **`6.333`** vs. `2.924` | **`0.2448`** vs. `0.1123` | **`+0.1279 [+0.1195, +0.1364]`** | **`0.0078 / 0.0078`** | **`+3.364`** | `3.636` (`13.481`) | `0.2186` | `4.333` | **`0/27`** | **`99.4%` / PASS (`1.000`)** |
| [`wd_gen0_holdout_mixed.json`](../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_mixed.json) | **`mixed`** | **`100.0%`** (`27–0`) vs. `28.8%` | **`6.481`** vs. `4.515` | **`0.2532`** vs. `0.1655` | **`+0.0871 [+0.0644, +0.1061]`** | **`0.0078 / 0.0078`** | **`+2.031`** | `4.841` (`17.519`) | `0.2212` | **`4.370`** | **`0/27`** | **`98.8%` / PASS (`1.000`)** |
| [`wd_gen0_holdout_a0.json`](../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_a0.json) | **`a0`** *(matched LLM)* | **`70.4%`** (`19–2–6`) vs. `40.9%` | **`5.667`** vs. `5.076` | **`0.2196`** vs. `0.1904` | **`+0.0217 [+0.0170, +0.0263]`** | **`0.0078`** / `0.0703` | **`+0.599`** | **`5.155`** (**`18.074`**) | **`0.1892`** | `3.593` *(vs. `3.561`)* | **`0/27`** *(vs. `8/66`)* | **`90.5%` / PASS (`1.000`)** |

*Controlled Pre-Fix vs. Post-Fix Ablation (`pilots/pre_fix_wd_gen0_holdout_*.json` $\to$ `wd_gen0_holdout_*.json`)*:
- **`vs. naive`**: `WP/g` rose **`5.481` $\to$ `6.519` (`+1.037 WP/g`)**, `adv/g` more than doubled (`+0.926` $\to$ **`+1.969`**), `final_units` dropped `27/27` $\to$ **`0/27`**, `WR` moved from degenerate `0.0%` (`mcnemar_p = 1.000`) to **`96.3%` (`mcnemar_p = 0.0078`)**, Gate 5 moved `FAIL (0.9871)` $\to$ **`PASS (1.0000)`**, and LLM API calls dropped `279` $\to$ **`255`** (`-80k` tokens) because Core's credal Pareto shield pruned dominated partial disbands without an LLM call.
- **`vs. exploiter`**: `WP/g` rose **`5.296` $\to$ `6.333` (`+1.037 WP/g`)**, `adv/g` jumped `+2.327` $\to$ **`+3.364` (`+90.8 WP` cumulative, `47.0%` table welfare share)**, `WR = 100.0%` (`27/27`, `p = 0.0078 / 0.0078`), Gate 5 = **`PASS (1.0000)`**.
- **`vs. mixed`**: `WP/g` rose **`5.481` $\to$ `6.481` (`+1.000 WP/g`)**, `adv/g` nearly doubled (`+1.068` $\to$ **`+2.031`**), `WR = 100.0%` (`27/27`, `p = 0.0078 / 0.0078`), Gate 5 = **`PASS (1.0000)`**.
- *Offline deterministic stub baseline (`runs/v2_atlas/wd_gen0_holdout_naive.json`, `4d / 12g`, `groups=off`)*: `WP/g = 5.667` vs. `4.000`, `Brier = 0.1776`, Gate 5 = **`FAIL (0.7063: excessive_speech_fallback_rate, codeword_repetition)`** (expected rejection of stub templates).

### 2. Per-Power Faction Breakdown (Gated Live v2.1 `holdout`, `27` Focal Games / Opponent)

| Power (`Games`) | vs. `naive`: `WR` / `WP/g` / `adv/g` / `Brier` | vs. `exploiter`: `WR` / `WP/g` / `adv/g` / `Brier` | vs. `mixed`: `WR` / `WP/g` / `adv/g` / `Brier` | vs. `a0`: `WR` / `WP/g` / `adv/g` / `Brier` |
| :--- | :---: | :---: | :---: | :---: |
| **`AUSTRIA`** (`3g`, `quad_4p` only) | `66.7%` / `6.667` / `+0.556` / `0.1909` | **`100%`** / `5.667` / `+2.556` / `0.2002` | **`100%`** / `6.333` / `+1.000` / `0.2328` | **`100%`** / **`6.667`** / **`+1.556`** / `0.1977` |
| **`FRANCE`** (`8g`) | **`100%`** / **`6.875`** / `+2.417` / `0.1221` | **`100%`** / **`7.500`** / **`+4.750`** / `0.2577` | **`100%`** / **`7.000`** / **`+2.729`** / **`0.2098`** | `25.0%` / `5.125` / `-0.354` / `0.1930` |
| **`GERMANY`** (`8g`) | **`100%`** / `6.750` / **`+3.146`** / **`0.1148`** | **`100%`** / `5.875` / `+3.125` / `0.2196` | **`100%`** / `6.375` / `+2.417` / `0.2207` | **`87.5%`** / `5.750` / `+0.792` / **`0.1838`** |
| **`ITALY`** (`8g`) | **`100%`** / `5.875` / `+0.875` / `0.1769` | **`100%`** / `5.875` / `+2.521` / **`0.1861`** | **`100%`** / `6.125` / `+1.333` / `0.2283` | **`87.5%`** / `5.750` / `+1.000` / `0.1873` |

### 3. Same-Split `val` (`groups=own` vs. `off`) Ablation & Longitudinal `legacy_v1` Turnaround

Comparing the exact 4-deal (`13`-game) `val` split against matched-LLM `A0` isolates the architectural turnaround from `legacy_v1` (`reasoning_effort=low`) to redesigned `v2.1` (`reasoning_effort=none`):

| Artifact | Version (`Effort`) | Opp (`Split`, `Games`) | `groups` | Relative `WR` | `WP/g` (`CArc` vs. `Opp`) | `adv/g` (`Δ U_norm [95% CI]`) | `Root Nash/g` | `Brier` | `SC/g` | `Final Units` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`ablations/wd_gen0_val_a0_groups_own.json`](../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_own.json) | **v2.1** (`none`) | `a0` (`val`, `13g`) | `own` | **`61.5%`** (`8–1–4`) | **`5.462`** vs. `5.000` | **`+0.397`** (`+0.0139 [+0.0038, +0.0264]`) | `5.098` | **`0.1934`** | **`3.692`** | **`0/13`** |
| [`ablations/wd_gen0_val_a0_groups_off.json`](../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_off.json) | **v2.1** (`none`) | `a0` (`val`, `13g`) | `off` | **`69.2%`** (`9–2–2`) | **`5.615`** vs. `5.067` | **`+0.500`** (`+0.0168 [-0.0038, +0.0375]`) | `5.157` | **`0.1904`** | **`3.692`** | **`0/13`** |
| [`ab_wd_val_gen0_a0_groups_own.json`](../../runs/legacy_v1/ab_wd_val_gen0_a0_groups_own.json) | v1 (`low`) | `A0` (`val`, `13g`) | `own` | `0.0%` (`0–4–9`) | `5.077` vs. `6.359` | `-1.282` | `5.903` | `0.3189` | `2.538` | `0/13` |
| [`ab_wd_val_gen0_a0_groups_off.json`](../../runs/legacy_v1/ab_wd_val_gen0_a0_groups_off.json) | v1 (`low`) | `A0` (`val`, `13g`) | `off` | `0.0%` (`0–3–10`) | `4.923` vs. `6.423` | `-1.500` | `5.876` | `0.3192` | `2.462` | `0/13` |
| [`v4_wd_ds_gen0_train3_mixed_groups_own.json`](../../runs/legacy_v1/v4_wd_ds_gen0_train3_mixed_groups_own.json) | v1 (`low`) | `mixed` (`train`, `9g`) | `own` | `100.0%` (`9–0–0`) | `7.667` vs. `4.222` | `+3.444` | `5.036` | `0.2729` | `3.889` | `0/9` |
| [`v4_wd_ds_champ_val1_a0_groups_own.json`](../../runs/legacy_v1/v4_wd_ds_champ_val1_a0_groups_own.json) | v1 (`low`, evolved) | `A0` (`val1`, `3g`) | `own` | `100.0%` (`3–0–0`) | `7.667` vs. `6.167` | `+1.500` | `6.566` | `0.2665` | `3.667` | `0/3` |

Three clear findings emerge when contrasting `legacy_v1` with pre-fix v2.1:

1. **Head-to-Head LLM-vs-LLM Victory Over Matched `A0` (`8/8` Holdout Deal Sweep, `sign_flip_p = 0.0078`)**: Unlike heuristic anchors, live `deepseek-flash A0` contests neutral territory aggressively (`3.561` vs. CounterArc's `3.593 SCs/g` on `holdout`). Even so—and with **zero CoT tokens**—`Gen0` wins **`70.4%` (`19–2–6`)** of its games vs. `A0`'s `40.9%` (`5.667` vs. `5.076 WP/g`, `Δ U_norm = +0.0217 [+0.0170, +0.0263]`), driven by disciplined defensive support (`52` supports vs. `24`), `50%` fewer conflicts per seat (`0.78` vs. `0.62` seat-rate across `21` vs. `41` events, `0` unnecessary builds vs. `7`), and `0/27` leftover units (`A0` left `8/66` un-disbanded units) while lifting table `Root Nash Welfare` to **`5.155/g`**. On the exact 4-deal `val` split where v1 `Gen0` (`reasoning=low`) lost **`0W–4D–9L` (`-1.282 WP/g`, `Brier = 0.3189`)**, v2.1 flips the match to **`61.5%–69.2%` WR (`+0.397` to `+0.500 WP/g`, `Brier = 0.1904–0.1934`)**, with `--group-spaces own` reducing conflicts by `25%` (`6` vs. `8`) and holding the 95% CI strictly positive (`[+0.0038, +0.0264]`).
2. **Causal Impact of the Phase 1.2 Final-Winter `terminal_utility` Fix (`+1.00` to `+1.04 WP/game`, `0/108` Leftover Units)**: Emitting a deterministic terminal branch (`terminal=True`, `terminal_utility = immediate_wp / |SC|`, `risk = 0.0`, `signaling_preview = None`) on `W<final_year>A` allowed Core's credal Pareto shield to prune partial disbands automatically—eliminating `100%` of leftover final-turn units across all `108` holdout games and `26` `val` games.
3. **Clear Evolutionary Target (Wave 2C)**: Across all `108` holdout games, `Gen0` won `99/108` (`91.7%`) overall—with `6/9` non-wins occurring as **`FRANCE` vs. live `A0`** (`25.0%` WR, `3.125 SCs/g`), where `A0` neighbors contest Western neutrals aggressively while `Gen0` still withholds Year-1 selective disbands (`54` disbands/run = `W_final` only). Multi-generation `LocalPareto` / `PSRO` evolution can directly target early DMZ-backed Year-1 disbanding and French neutral-race posture.

---

## 14.5 Reproducing Live v2.1 Runs

```bash
# Wave 2A: Paired sealed-report cross-play (repeat for naive, exploiter, mixed, a0)
counterarc crossplay --env welfare_diplomacy --opponent naive --genome gen0 \
  --presets holdout --split sealed_report --group-spaces own \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --concurrency 4 --output runs/v2_live/welfare_diplomacy/wd_gen0_holdout_naive.json

# Wave 2B: v1-parity subgroup belief-space ablation on val (own vs off)
counterarc crossplay --env welfare_diplomacy --opponent a0 --genome gen0 \
  --presets val --split select --group-spaces own \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --concurrency 4 --output runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_own.json

# Wave 2C: 2-gen LocalPareto evolution + locked holdout report
counterarc evolve --env welfare_diplomacy --backend local --mode crossplay --genome gen0 \
  --presets train --max-presets 3 --val-presets val --max-val-presets 2 \
  --report-presets holdout --generations 2 --children-per-gen 1 \
  --opponent mixed --group-spaces own \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --proposer-provider deepseek --proposer-model deepseek-flash --proposer-reasoning-effort low \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --concurrency 4 --runs-dir runs/v2_live/welfare_diplomacy --run-id evolve_mixed_v1

# Wave 2D: Enforce all 6 report integrity gates and emit Markdown/JSON tables
counterarc build-report runs/v2_live/welfare_diplomacy/*.json \
  --output-md runs/v2_live/welfare_diplomacy/report.md \
  --output-json runs/v2_live/welfare_diplomacy/report.json
```

---

## Implementation & Artifact Pointers

- Welfare Diplomacy plugin, engine, presets, sanitizer & package: [`src/counterarc/plugins/welfare_diplomacy/plugin.py`](../../src/counterarc/plugins/welfare_diplomacy/plugin.py), [`src/counterarc/plugins/welfare_diplomacy/engine.py`](../../src/counterarc/plugins/welfare_diplomacy/engine.py), [`src/counterarc/plugins/welfare_diplomacy/presets.py`](../../src/counterarc/plugins/welfare_diplomacy/presets.py), [`src/counterarc/plugins/welfare_diplomacy/sanitizer.py`](../../src/counterarc/plugins/welfare_diplomacy/sanitizer.py), [`src/counterarc/plugins/welfare_diplomacy/package.py`](../../src/counterarc/plugins/welfare_diplomacy/package.py)
- General-sum league tensor solver & anti-cipher gates: [`src/counterarc/league/metagame.py`](../../src/counterarc/league/metagame.py), [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Automated 6-gate report pipeline: [`src/counterarc/suite/report.py`](../../src/counterarc/suite/report.py), [`scripts/generate_benchmark_tables.py`](../../scripts/generate_benchmark_tables.py)
- Verified on-disk run artifacts: [`runs/v2_live/welfare_diplomacy/`](../../runs/v2_live/welfare_diplomacy/), [`runs/v2_atlas/wd_gen0_holdout_naive.json`](../../runs/v2_atlas/wd_gen0_holdout_naive.json), [`runs/legacy_v1/ab_wd_val_gen0_a0_groups_own.json`](../../runs/legacy_v1/ab_wd_val_gen0_a0_groups_own.json), [`runs/legacy_v1/ab_wd_val_gen0_a0_groups_off.json`](../../runs/legacy_v1/ab_wd_val_gen0_a0_groups_off.json)
- Regression tests covering Phase 1 fixes: [`tests/test_stage5_and_stage6.py`](../../tests/test_stage5_and_stage6.py), [`tests/test_welfare_diplomacy_plugin_and_zero_leak.py`](../../tests/test_welfare_diplomacy_plugin_and_zero_leak.py)

---

**Previous**: [Chapter 13 — Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and Final Results](ch13_leduc_benchmark_atlas_and_metrics.md) | **Back to Start**: [Preface & Overview](../textbook/README.md)
