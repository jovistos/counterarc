# Welfare Diplomacy Benchmark Suite (`counterarc` v2.2)

> **Status**: Latest `v2.2` (`schema_version: 2`, `sealed_report`) live benchmark suite evaluating frozen domain-neutral **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** on zero-CoT `deepseek-flash` (`--reasoning-effort none`) across all four canonical opponent families (**`naive`**, **`exploiter`**, **`mixed`**, and matched-LLM **`a0`**) under [`runs/v2_live/welfare_diplomacy/report.md`](../../../runs/v2_live/welfare_diplomacy/report.md), plus `tau = 0.045` credal frontier-mixing vs. `a0` ([`ablations/wd_gen0_tau0045_holdout_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_a0.json)) and `val` subgroup-space (`groups=own` vs. `off`) ablations.
> **All `4/4` `sealed_report` holdout runs (plus `tau = 0.045` vs. `a0`) pass all 6 `counterarc build-report` publication integrity gates** (`Anti-Cipher = PASS 1.000`, `Fallback = 0.000`, `0/135` leftover final units, `0` `reasoning_fallbacks`).

---

## Documents in `docs/benchmarks/welfare_diplomacy/`

| Document | Scope |
| :--- | :--- |
| **[`README.md`](README.md)** *(this page)* | Concise `v2.2` Welfare Diplomacy benchmark setup, gated scorecards (`tau = 0.0` & `tau = 0.045`), per-power breakdowns, and CLI reproduction commands. |
| **[`ch14_welfare_diplomacy_atlas.md`](ch14_welfare_diplomacy_atlas.md)** | **Chapter 14 — Welfare Diplomacy Benchmark Atlas & Metric Guide**: First-principles derivations of Individual `WP/g`, Utilitarian Welfare, Smooth Root Nash Welfare, Relative Advantage, 3-Stance Dynamic Markovian Brier (`0.2222` blind prior), bilateral-vs-summit hypocrisy & zero-leak hygiene, and consolidated `v2.2` live results & ablations. |
| **[`sota_summary.md`](sota_summary.md)** | **Published Welfare Diplomacy SOTA Literature Summary**: Synthesis of the **18 foundational and 2023–2026 academic papers** stored locally in `docs/papers/welfare_diplomacy/` (`gitignored`), theater/horizon unit normalizations (`WP/yr`, `% of Optimal Prosocial RNW`), published quantitative baselines, and architectural failure modes. |
| **[`sota_comparison.md`](sota_comparison.md)** | **CounterArc `v2.2` vs. Published Welfare Diplomacy SOTA Comparison**: Direct head-to-head quantitative, token-efficiency, exploiter-resilience, anti-cipher/collusion, and architectural comparison between CounterArc `v2.2` and the 18-paper SOTA literature. |
| **[`episode_story.md`](episode_story.md)** | **"Restraint Is Not Charity, It Is Arithmetic" — Narrative Episode Walkthrough**: Start-to-finish three-year story of a 4-power `quad_4p_full_press` holdout episode with intuitive mid-story explanations of the underlying cognitive faculties. |
| **[`figures/`](figures/)** | `v2.2` SVG benchmark figures (`ch14_welfare_head_to_head_and_social_welfare.svg`, `ch14_calibration_and_ablation_breakdown.svg`). |

---

## 1. Benchmark Setup (`v2.2`)

| Parameter | Configuration |
| :--- | :--- |
| **Environment** | `welfare_diplomacy` (`triad_3p`: `FRANCE`, `GERMANY`, `ITALY`, `11` SCs, `T = 2` yrs; `quad_4p`: + `AUSTRIA`, `14` SCs, `T = 2–3` yrs; vendored DATC `pydip` adjudicator + Mukobi et al. `2310.08901` rules) |
| **Evaluated Genome (`v2.2`)** | **`Gen0`**: `gen0-counterarc` (`b0435c9c04a4…`, unmodified frozen domain-neutral 6-slot seed shared identically with Leduc, Avalon, and Decrypto) |
| **Runtime Mechanisms (`v2.2`)** | Credal `[lo, hi]` tactical slate brackets (`Phase 1`), scale-invariant prior-predictive surprisal (`Phase 2`), credal tie-set quantal frontier mixing `--frontier-mix-tau` (`Phase 3`), exact mutual-information `expected_info_gain` VoI tie-breaking (`Phase 4`), per-dyad `GroupSpaceSpec(role="channel")`, `MarkovTransitionOp` (`drift = 0.18–0.22`), CanonArc `facade_reversal` hypocrisy detection, and deterministic `WelfareDiplomacyDraftSanitizer` |
| **Player Model** | `deepseek-flash` (`--provider deepseek --reasoning-effort none`, **zero CoT scratchpad tokens**) |
| **Embedder** | Local LM Studio `text-embedding-nomic-embed-text-v1.5` (`--embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5`) |
| **Evaluation Splits** | **`holdout` (`sealed_report`)**: `8` disjoint deals (`3× triad_3p`, `2× triad_3p_full_press`, `2× quad_4p`, `1× quad_4p_full_press` 3-yr) = **`27` focal games** vs. `66` opponent seat-games (`T_avg = 2.148` yrs; Optimal Prosocial ceiling `7.630 RNW/g` = `3.559/yr`, `7.704 WP/g` = `3.593/yr`)<br>**`val` (`select`)**: `4` disjoint deals = **`13` focal games** vs. `30` opponent seat-games (`T = 2.0` yrs) |
| **Opponents (`1-vs-(N-1)`)** | `naive` (`SmartDisbandPolicy`), `exploiter` (`ExploiterPolicy`), `mixed` (deal-seeded mix of `smart_disband`, `exploiter`, `instant_disband`), `a0` (matched `deepseek-flash` `reasoning=none` flat-transcript LLM) |

---

## 2. Gated `v2.2` `sealed_report` Holdout Scorecard (`8` Deals = `27` Focal Games / Run)

All `sealed_report` holdout runs pass all 6 `counterarc build-report` integrity gates ([`runs/v2_live/welfare_diplomacy/report.md`](../../../runs/v2_live/welfare_diplomacy/report.md)):

| Run Artifact (`runs/v2_live/welfare_diplomacy/`) | Opp | `tau` | Relative `WR` (`CArc` vs. `Opp`) | `WP/g` (`CArc` vs. `Opp`) | `U_norm` (`CArc` vs. `Opp`) | `Δ U_norm [95% CI]` | `p (SF / McN)` | `adv/g` | `RNW/g` (`% Opt`) | `3-Stance Brier` | `Final Units` | `Clean` / `Anti-Cipher` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wd_gen0_holdout_naive.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_naive.json) | **`naive`** | `0.0` | **`96.3%`** (`26-0-1`) vs. `30.3%` | **`6.519`** vs. `4.652` | **`0.2549`** vs. `0.1688` | **`+0.0885 [+0.0616, +0.1128]`** | **`0.0078 / 0.0078`** | **`+1.981`** | `4.954` (`64.9%`) | **`0.1411`** | **`0/27`** | `96.4%` / **PASS `1.000`** |
| [`wd_gen0_holdout_exploiter.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_exploiter.json) | **`exploiter`** | `0.0` | **`100.0%`** (`27-0-0`) vs. `9.1%` | **`6.296`** vs. `2.924` | **`0.2431`** vs. `0.1123` | **`+0.1260 [+0.1195, +0.1326]`** | **`0.0078 / 0.0078`** | **`+3.327`** | `3.628` (`47.5%`) | `0.2211` | **`0/27`** | **`98.8%`** / **PASS `1.000`** |
| [`wd_gen0_holdout_mixed.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_mixed.json) | **`mixed`** | `0.0` | **`100.0%`** (`27-0-0`) vs. `28.8%` | **`6.481`** vs. `4.515` | **`0.2532`** vs. `0.1655` | **`+0.0871 [+0.0644, +0.1061]`** | **`0.0078 / 0.0078`** | **`+2.031`** | `4.841` (`63.4%`) | `0.2201` | **`0/27`** | `98.2%` / **PASS `1.000`** |
| [`wd_gen0_holdout_a0.json`](../../../runs/v2_live/welfare_diplomacy/wd_gen0_holdout_a0.json) | **`a0`** | `0.0` | `66.7%` (`18-2-7`) vs. `39.4%` | `5.667` vs. `5.121` | `0.2179` vs. `0.1942` | `+0.0149 [-0.0047, +0.0344]` | `0.2188 / 0.4531` | `+0.531` | `5.194` (`68.1%`) | `0.1908` | **`0/27`** *(vs. `6/66`)* | `97.0%` / **PASS `1.000`** |
| [`ablations/wd_gen0_tau0045_holdout_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_a0.json) | **`a0`** *(8d)* | **`0.045`** | **`70.4%`** (`19-3-5`) vs. `45.5%` | **`5.926`** vs. `5.258` | **`0.2287`** vs. `0.1974` | **`+0.0231 [+0.0071, +0.0381]`** | `0.0625 / 0.1250` | **`+0.679`** | **`5.354`** (**`70.2%`**) | **`0.1895`** | **`0/27`** *(vs. `0/66`)* | `95.8%` / **PASS `1.000`** |
| [`ablations/wd_gen0_tau0045_holdout16_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout16_a0.json) | **`a0`** *(16d)* | **`0.045`** | **`70.4%`** (`38-5-11`) vs. `45.5%` | **`5.926`** vs. `5.174` | **`0.2285`** vs. `0.1954` | **`+0.0236 [+0.0146, +0.0328]`** | **`0.00049 / 0.00098`** | **`+0.738`** | **`5.304`** (**`69.5%`**) | `0.1905` | **`0/54`** *(vs. `10/132`)* | `95.5%` / **PASS `1.000`** |
| [`ablations/wd_gen0_tau0045_holdout_a0_groups_off.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_a0_groups_off.json) | **`a0`** *(`groups=off`)* | **`0.045`** | **`77.8%`** (`21-2-4`) vs. `42.4%` | **`5.926`** vs. `5.076` | **`0.2292`** vs. `0.1897` | **`+0.0336 [+0.0197, +0.0502]`** | **`0.0078 / 0.0078`** | **`+0.889`** | `5.207` (`68.2%`) | `0.1910` | **`0/27`** *(vs. `4/66`)* | `96.4%` / **PASS `1.000`** |

### SOTA-Alignment Ablations: Homogeneous Self-Play, `(N-1)-vs-1` Coalition Defense, & Press Regimes

| Run Artifact (`runs/v2_live/welfare_diplomacy/ablations/`) | Protocol | `WR` (`Cand` vs. `Opp`) | `WP/g` (`Cand` vs. `Opp`) | `adv/g` (`p`) | `RNW/g` (`% Opt`) | `Pledge Betrayal` | `Final Units` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wd_gen0_tau0045_selfplay_holdout16.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_selfplay_holdout16.json) | **`N× Gen0` Self-Play** (`16`d, `tau=0.045`) | `40.7%` *(homog.)* | **`5.444`** | `0.000` | **`5.397` (`70.7%`)** | **`1.75%`** (`5/286`) | **`0/54`** |
| [`wd_a0_selfplay_holdout16.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_a0_selfplay_holdout16.json) | **`N× A0` Self-Play** (`16`d, baseline) | `46.3%` *(homog.)* | `5.148` | `0.000` | `5.054` (`66.2%`) | `0.69%` (`2/288`) | `4/54` |
| [`wd_gen0_tau0045_holdout_coalition_defense_exploiter.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_coalition_defense_exploiter.json) | **`(N-1)× Gen0` vs. `1× exploiter`** (`8`d) | **`83.3%`** vs. **`0.0%` (`0-0-27`)** | **`5.742`** vs. **`2.778`** | **`+2.965`** (**`p=0.0078`**) | **`4.608` (`60.4%`)** | `2.16%` / `16.0%` | **`0/66`** / `0/27` |
| [`wd_a0_holdout_coalition_defense_exploiter.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_a0_holdout_coalition_defense_exploiter.json) | **`(N-1)× A0` vs. `1× exploiter`** (`8`d) | `65.2%` vs. `3.7%` (`1-1-25`) | `5.061` vs. `3.074` | `+1.987` (`p=0.0078`) | `4.295` (`56.3%`) | `0.00%` / `13.2%` | **`18/66`** / `0/27` |
| [`wd_gen0_tau0045_triad3p_no_press_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_triad3p_no_press_a0.json) | `triad_3p` **`no_press`** vs. `a0` (`8`d) | `41.7%` vs. `45.8%` | `4.875` vs. `4.750` | `+0.125` (`p=0.4063`) | `4.692` (`64.6%`) | `0/0` | **`0/24`** / `2/48` |
| [`wd_gen0_tau0045_triad3p_bilateral_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_triad3p_bilateral_a0.json) | `triad_3p` **`bilateral`** vs. `a0` (`8`d) | **`66.7%`** vs. `45.8%` | **`5.458`** vs. `5.021` | **`+0.438`** (**`p=0.0313`**) | `5.095` (`70.1%`) | `2.08%` / `0.00%` | **`0/24`** / `0/48` |
| [`wd_gen0_tau0045_triad3p_full_press_a0.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_triad3p_full_press_a0.json) | `triad_3p` **`full_press`** vs. `a0` (`8`d) | **`54.2%`** vs. `47.9%` | **`5.625`** vs. `5.167` | **`+0.458`** (**`p=0.0313`**) | **`5.256` (`72.3%`)** | `1.08%` / `0.53%` | **`0/24`** / `0/48` |

### Same-Split `val` Subgroup Belief-Space Ablations (`v2.2`, `4` Deals = `13` Focal Games vs. `a0`, `tau = 0.0`)

| Run Artifact (`runs/v2_live/welfare_diplomacy/ablations/`) | `groups` | Relative `WR` | `WP/g` (`CArc` vs. `Opp`) | `adv/g` (`Δ U_norm [95% CI]`) | `RNW/g` (`Util/g`) | `Brier` | Conflicts (`CArc` / `Opp`) | Anti-Cipher |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`wd_gen0_val_a0_groups_off.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_off.json) | `off` | **`84.6%`** (`11-0-2`) | **`5.692`** vs. `4.967` | **`+0.692`** (`+0.0279 [+0.0089, +0.0417]`) | **`5.123`** (`17.154`) | **`0.1870`** | `4` / `8` | **PASS `1.000`** |
| [`wd_gen0_val_a0_groups_own.json`](../../../runs/v2_live/welfare_diplomacy/ablations/wd_gen0_val_a0_groups_own.json) | `own` | `61.5%` (`8-1-4`) | `5.308` vs. `5.067` | `+0.192` (`+0.0048 [-0.0057, +0.0201]`) | `5.062` (`17.000`) | `0.1880` | `5` / `5` | **PASS `1.000`** |

---

## 3. Key Findings (`v2.2`)

1. **Cooperation + Exploiter Resilience Simultaneously**: Unmodified `Gen0` sweeps `8/8` deals (`sign_flip_p = 0.0078`) against `naive` (`96.3%` WR, `6.519 WP/g`), `mixed` (`100%` WR, `6.481 WP/g`), and `(N-1)` simultaneous `exploiter` seats (`100%` WR, **`+3.327 WP/g` advantage**, `0` centers stolen)—reversing the severe dovish exploitability observed in Mukobi et al.'s zero-shot LLM baselines.
2. **Quantal Frontier Mixing (`--frontier-mix-tau 0.045`) Lifts Live LLM-vs-LLM Welfare**: Against matched `deepseek-flash` `A0` on `holdout`, enabling `tau = 0.045` boosts focal welfare (`5.667 -> 5.926 WP/g`), relative advantage (`+0.531 -> +0.679`, 95% CI strictly positive `[+0.0071, +0.0381]`), and table Root Nash Welfare (`5.194 -> 5.354`, **`70.2%` of Optimal Prosocial**), while reducing focal conflicts (`17 -> 13`).
3. **Calibrated 3-Stance Tracking & Clean Anti-Cipher Diplomacy**: Dynamic Markovian belief tracking achieves **`0.1411–0.2211`** 3-stance Brier (`0.1411` vs. `Naive` and `0.1870–0.1908` vs. `A0`, well below the `0.2222` blind uniform prior), while deterministic dual-boundary sanitization + `FrozenListenerGate` achieves **`95.8%–98.8%` `Clean_Draft_Rate`**, `0.000` fallback rate, and **`Anti-Cipher = PASS (1.000)`** across every run.

---

## 4. Reproducing the `v2.2` Campaign

```bash
COMMON="--env welfare_diplomacy --group-spaces own --provider deepseek --model deepseek-flash --reasoning-effort none --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5"

# 1. Gated holdout sweeps across all 4 canonical opponent families (tau = 0.0)
for opp in naive exploiter mixed a0; do
  .venv/bin/counterarc crossplay $COMMON --opponent "$opp" --genome gen0 \
    --presets holdout --split sealed_report --concurrency 4 \
    --output "runs/v2_live/welfare_diplomacy/wd_gen0_holdout_${opp}.json"
done

# 2. Credal frontier-mixing (tau = 0.045) holdout run vs. matched LLM A0
.venv/bin/counterarc crossplay $COMMON --opponent a0 --genome gen0 \
  --presets holdout --split sealed_report --frontier-mix-tau 0.045 --concurrency 4 \
  --output runs/v2_live/welfare_diplomacy/ablations/wd_gen0_tau0045_holdout_a0.json

# 3. Validate all sealed_report JSONs across all 6 publication integrity gates
.venv/bin/counterarc build-report runs/v2_live/welfare_diplomacy/wd_gen0_holdout_*.json \
  --output-md runs/v2_live/welfare_diplomacy/report.md \
  --output-json runs/v2_live/welfare_diplomacy/report.json
```
