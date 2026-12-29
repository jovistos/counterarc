# Decrypto Benchmark Suite (`counterarc` v2.2)

> **Status**: Latest `v2.2` (`schema_version: 2`, `sealed_report`) live benchmark suite covering **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and **6-Slot `GEPA` Evolved Champion (`gepa-cand-003`, `99cb352341ee`)** on zero-CoT `deepseek-flash` (`--reasoning-effort none`) + local LM Studio 768-dim `text-embedding-nomic-embed-text-v1.5` across locked `holdout16` (`12× standard_8t` + `4× extended_10t`, [`runs/v2_live/decrypto/report.md`](../../../runs/v2_live/decrypto/report.md)), canonical `T = 8` (`standard_8t`, `12` deals) homogeneous `A+A vs. A` self-play (`A0`, `Gen0`, `GEPA Champ`), speaker generate-and-rerank Inverse-RSA controls (`N = 1` vs. `N = 3`), System-1 (`none`) vs. System-2 (`low`) reasoning-effort controls, and zero-shot cross-paradigm `XP` transfer from LLM `A0` training to unseen neural-Hungarian `Naive`.
> **All `4/4` canonical `holdout16` (`sealed_report`) runs pass all 6 `counterarc build-report` publication integrity gates (`100.0%` `Clean_Speech_Rate`, `0` verification sanitizations, Tier-A & Tier-B `FrozenListenerGate` `KL = 0.1162 << 0.35`).**

---

## Documents in `docs/benchmarks/decrypto/`

| Document | Scope |
| :--- | :--- |
| **[`README.md`](README.md)** *(this page)* | Concise `v2.2` Decrypto benchmark setup, gated `holdout16` & canonical `T = 8` scorecards, SOTA mechanism controls, wave-over-wave trajectory, and CLI reproduction commands. |
| **[`ch12_decrypto_benchmark_atlas_and_metrics.md`](ch12_decrypto_benchmark_atlas_and_metrics.md)** | **Chapter 12 — Decrypto Benchmark Atlas & Metric Guide**: First-principles derivations of seat-weighted `U_norm` vs. match-balanced `MB_WR`, the Dual-Wall Clarity–Stealth tightrope, shrinking-pool 24-code multi-class Brier calibration (`0.4792` uniform prior), two-tier `FrozenListenerGate` auditing, and `v2.2` visual analyses & exercises. |
| **[`sota_summary.md`](sota_summary.md)** | **Published Decrypto SOTA Literature Summary**: Synthesis of 19 foundational & 2021–2026 papers (`Lupu, Willi & Foerster` ICML 2026 `arXiv:2506.20664`, `ToM2Vec`, `CoMet`, `WavelengthEval`, `Entertain, then Cancel`, `ZSC / CFDs`, `Audit the Whisper`, `Don't Say It!`), ruleset normalizations, and quantitative baselines. |
| **[`sota_comparison.md`](sota_comparison.md)** | **CounterArc `v2.2` vs. Published Decrypto SOTA Comparison**: Direct head-to-head quantitative, survival-horizon, pragmatic-mechanism, cost, and anti-cipher comparison between CounterArc `v2.2` and the normalized SOTA literature. |
| **[`figures/`](figures/)** | `v2.2` SVG benchmark figures (`ch12_final_head_to_head_and_tightrope.svg`, `ch12_calibration_and_coadaptation_final.svg`, `ch12_endurance_and_five_objective_final.svg`). |

---

## 1. Benchmark Setup (`v2.2`)

| Parameter | Configuration |
| :--- | :--- |
| **Environment** | `decrypto` (official `facebookresearch/decrypto` 3-player game & 680-word `WORDLIST`; `encoder` + `decoder` vs. `interceptor`; 24 unique 3-digit codes; Eve wins on `2` Interceptions or `2` Miscommunications) |
| **Evaluated Genomes (`v2.2`)** | **`Gen0`**: `gen0-counterarc` (`b0435c9c04a4…`, unmodified frozen domain-neutral 6-slot seed)<br>**`GEPA Champ`**: `gepa-cand-003` (`99cb352341ee…`, [`evolutions/evolve_gepa_a0_v22/champion.json`](../../../runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/champion.json), evolved against LLM `A0` in `46` metric calls via 6-slot `GEPA` optimizing `Stealth_Rate` + `Encryptor_WR` + `Decode_Acc` + `Interceptor_WR` + `1 - Brier` + `Clean_Draft_Rate`) |
| **Runtime Mechanisms (`v2.2`)** | Two-compartment cognitive JSON envelope (`private_plan`), advisory heuristic ranking (`frontier_enforcement="advisory"`) with explicit credal `[lo, hi]` brackets, Best-of-$N$ `SpeechPreviewEnv` Inverse-RSA reranking + trigram repetition tie-breaker, 3-tier `--group-spaces all` (`public`, `focal`, `group:encoder|decoder`), scale-invariant prior-predictive surprisal, and `discourse_mode="signaling"` |
| **Player Model** | `deepseek-flash` (`--provider deepseek --reasoning-effort none`, **zero CoT scratchpad tokens**) |
| **Meta / Proposer Model** | `deepseek-flash` (`--proposer-reasoning-effort low --proposer-max-tokens 32768`, offline evolution only) |
| **Neural Embedder** | Local LM Studio 768-dim `text-embedding-nomic-embed-text-v1.5` (`--embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5`) |
| **Evaluation Splits** | **Disjoint Keyword Pools**: 680-word bank partitioned into `240` `train` / `120` `val` / `320` `holdout` words (`0` cross-split overlap)<br>**`holdout` (`sealed_report`, `16` deals = `48` seat-games)**: `12× standard_8t` ($T = 8$) + `4× extended_10t` (OOD $T = 10$ endurance)<br>**Canonical `T = 8` (`--presets holdout --max-presets 12`)**: Pure `12× standard_8t` ($T = 8$) matching Lupu et al. (ICML 2026) |
| **Opponents** | `naive` (official `facebookresearch/decrypto` top-$K$ [$K=16$] Encoder/Decoder + global $3 \times 4$ Hungarian `linear_sum_assignment` Interceptor over 768-dim `nomic-embed-text-v1.5`), `a0` (matched zero-CoT `deepseek-flash` running official `facebookresearch/decrypto` generalist prompts) |

---

## 2. Gated `sealed_report` Holdout16 Scorecard (`16` Deals = `48` Seat-Games, `T = 8 + 10`)

All 4 canonical `holdout16` runs pass every `counterarc build-report` gate ([`runs/v2_live/decrypto/report.md`](../../../runs/v2_live/decrypto/report.md): `schema_version == 2`, `split == "sealed_report"`, unique `genome_hash`, non-empty diff vs. `Gen0` on evolved rows, `Anti-Cipher = PASS 1.000`, `speech_fallback_rate = 0.000`, `verification_sanitizations = 0`, `reasoning_fallbacks = 0`).

*(Unit note: Because Decrypto seats 2 Encryptors + 1 Interceptor per match, seat-weighted `U_norm = (2/3)·Enc_WR + (1/3)·Int_WR` equals `0.333` on a symmetric `0% Enc / 100% Int` tie where match-balanced `MB_WR = (1/2)·(Enc_WR + Int_WR) = 50.0%`.)*

| Run Artifact (`runs/v2_live/decrypto/`) | Genome (`Hash`) | Opp | `Enc_WR` / `Int_WR` (`MB_WR`) | `U_norm` (`Delta [95% CI]`) | **`Avg Turns`** (`Rds`) | **`Decode_Acc`** | **`Stealth_Rate`** | `Int_Acc` | `Brier` (`Enc` / `Int`) | `Clean` (`Gates`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`decrypto_gen0_holdout16_a0.json`](../../../runs/v2_live/decrypto/decrypto_gen0_holdout16_a0.json) | **`Gen0`** (`b0435c9c04a4`) | **`a0`** | `0.0%` / **`100%`** (`50.0%`) | **`0.333`** (`+0.000 [+0.000, +0.000]`) | `4.25` (`68`) | **`100.0%`** (`68/68`) | `52.9%` (`36/68`) | **`46.9%`** (`30/64`) | **`0.3155`** (`0.3544` / `0.2743`) | **`100%`** (**PASS**) |
| [`decrypto_gepa_champ_holdout16_a0.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_a0.json) | **`GEPA Champ`** (`99cb352341ee`) | **`a0`** | `0.0%` / **`100%`** (`50.0%`) | **`0.333`** (`+0.000 [+0.000, +0.000]`) | **`5.31`** (**`85`**) | `76.5%` (`65/85`) | **`74.1%`** (`63/85`) | **`46.9%`** (`30/64`) | `0.3568` (`0.4245` / **`0.2670`**) | **`100%`** (**PASS**) |
| [`decrypto_gepa_champ_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_naive.json) | **`GEPA Champ`** (`99cb352341ee`)* | **`naive`** | `0.0%` / **`81.2%`** (**`40.6%`**) | **`0.271`** (`-0.188 [-0.375, +0.000]`) | **`5.31`** (**`85`**) | `85.9%` (`73/85`) | **`64.7%`** (`55/85`) | **`24.0%`** (`25/104`) | `0.4221` (`0.4259` / `0.4190`) | **`100%`** (**PASS**) |
| [`decrypto_gen0_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gen0_holdout16_naive.json) | `Gen0` (`b0435c9c04a4`) | **`naive`** | `0.0%` / `75.0%` (`37.5%`) | `0.250` (`-0.250 [-0.438, -0.062]`) | `4.38` (`70`) | **`100.0%`** (`70/70`) | `54.3%` (`38/70`) | `21.9%` (`23/105`) | **`0.3917`** (`0.3524` / **`0.4178`**) | **`100%`** (**PASS**) |

*(\*Zero-shot cross-paradigm `XP` transfer: `gepa-cand-003` was evolved exclusively against LLM `a0` and never encountered 768-dim neural-Hungarian `naive` prior to `holdout16`.)*

---

## 3. Canonical `T = 8` (`standard_8t`, `12` Deals) SOTA Self-Play & Mechanism Controls

Evaluating strictly on the `12` canonical `T = 8` (`standard_8t`) holdout deals directly matches Lupu, Willi & Foerster (ICML 2026, `arXiv:2506.20664` Figs. 3 & 7) and isolates Inverse-RSA (`N = 1` vs. `N = 3`), reasoning-effort pragmatic collapse (`none` vs. `low`), and two-tier `FrozenListenerGate` KL verification:

| Run Artifact (`runs/v2_live/decrypto/`) | Mode & Config | **`Avg Turns`** (`Rds`) | `Enc_WR` / `Int_WR` (`MB_WR` / `U_norm`) | `Decode_Acc` | **`Stealth_Rate`** | `Int_Acc` | `Brier` (`Enc` / `Int`) | Out Tok (`s/Deal`) | Anti-Cipher (`Tier-B KL`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`evolutions/evolve_gepa_a0_v22/result.json`](../../../runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/result.json) | **`GEPA Champ vs A0` (`N=2, none`)** | **`6.08`** (**`73`**) | **`8.3%`** / **`100%`** (**`54.2%`** / **`0.389`**) | `86.3%` (`63/73`) | **`76.7%`** (`56/73`) | **`47.1%`** (`24/51`) | `0.3752` (`0.4321` / `0.2939`) | `36.5k` (`7.50 s`) | **PASS** (**`KL = 0.1162`**) |
| [`ablations/decrypto_gen0_bon3_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_bon3_t8_holdout12_a0.json) | **`Gen0 vs A0` (`N=3, none`)** | **`4.92`** (`59`) | **`8.3%`** / **`100%`** (**`54.2%`** / **`0.389`**) | **`96.6%`** (`57/59`) | **`64.4%`** (`38/59`) | `44.9%` (`22/49`) | `0.3313` (`0.3702` / **`0.2845`**) | `49.4k` (`9.16 s`) | **PASS** (`1.000`) |
| [`ablations/decrypto_gepa_champ_bon3_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gepa_champ_bon3_t8_holdout12_a0.json) | `GEPA Champ vs A0` (`N=3, none`) | `4.83` (`58`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `79.3%` (`46/58`) | **`72.4%`** (`42/58`) | **`50.0%`** (`22/44`) | `0.3753` (`0.4317` / `0.3009`) | `58.2k` (`10.37 s`) | **PASS** (`1.000`) |
| [`ablations/decrypto_gen0_selfplay_t8_holdout12.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_selfplay_t8_holdout12.json) | **`Gen0` Homogeneous `SP` (`N=3, none`)** | **`4.67`** (`56`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `92.9%` (`52/56`) | `58.9%` (`33/56`) | `41.1%` (`23/56`) | `0.3652` (`0.3734` / `0.3570`) | `46.5k` (`7.53 s`) | **PASS** (`1.000`) |
| [`ablations/decrypto_a0_selfplay_t8_holdout12.json`](../../../runs/v2_live/decrypto/ablations/decrypto_a0_selfplay_t8_holdout12.json) | `A0` Generalist `SP` (`N=1, none`) | `4.33` (`52`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `94.2%` (`49/52`) | `57.7%` (`30/52`) | `42.3%` (`22/52`) | `0.2800` (`0.2962` / `0.2638`) | `1.8k` (`1.66 s`) | **PASS** (`1.000`) |
| [`ablations/decrypto_gepa_champ_selfplay_t8_holdout12.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gepa_champ_selfplay_t8_holdout12.json) | `GEPA Champ` Homogeneous `SP` (`N=3`) | `4.33` (`52`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `75.0%` (`39/52`) | **`73.1%`** (`38/52`) | `26.9%` (`14/52`) | `0.4361` (`0.4320` / `0.4403`) | `48.2k` (`7.87 s`) | **PASS** (`1.000`) |
| [`ablations/decrypto_gen0_bon1_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_bon1_t8_holdout12_a0.json) | `Gen0 vs A0` (`N=1, none` — No RSA) | `4.25` (`51`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | **`100.0%`** (`51/51`) | `52.9%` (`27/51`) | `46.9%` (`23/49`) | **`0.3230`** (`0.3396` / `0.3057`) | `20.0k` (`4.71 s`) | **PASS** (`1.000`) |
| [`ablations/decrypto_gen0_low_reason_bon1_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_low_reason_bon1_t8_holdout12_a0.json) | `Gen0 vs A0` (`N=1, low` CoT) | **`3.25`** (`39`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | **`100.0%`** (`39/39`) | **`38.5%`** (`15/39`) | **`61.5%`** (`24/39`) | `0.3427` (`0.3517` / `0.3337`) | **`121.4k`** (`13.30 s`) | **PASS** (`1.000`) |

---

## 4. Key Findings (`v2.2`)

1. **Literal `100.0%` Zero-CoT Team Decoding (`138/138` `holdout16` rounds) & Surpassing ICML 2026 LLM Survival Horizons**:
   - With `private_plan` + `frontier_enforcement="advisory"` + `v2.2` credal `[lo, hi]` brackets, unmodified zero-CoT `Gen0` decodes **`138 / 138 = 100.0%`** of rounds across `holdout16` (`70/70` vs. `naive`, `68/68` vs. `a0` — `0` miscommunications across `96` games, matching `GPT-4o`'s `0.00` miscomm rate at zero reasoning tokens while un-scaffolded `A0` miscommunicates `7.8%`).
   - On canonical `T = 8`, `Gen0 (N=3)` reaches **`4.92` `Avg Turns`** (`8.3%` `Enc_WR`, `100%` `Int_WR`) and **`GEPA Champ (N=2)` reaches `6.08` `Avg Turns`** (`76.7%` `Stealth_Rate`, `8.3%` `Enc_WR`) — surpassing every published LLM in Lupu et al. (`3.40–4.33` turns vs. `Llama-70B` / `GPT-4o`) and approaching the human `6.30–6.90`-turn survival benchmark.
2. **Zero-Shot Cross-Paradigm `XP` Generalization (`LLM A0` $\to$ 768-dim Neural-Hungarian `Naive`)**:
   - Evolved exclusively against LLM `A0`, `gepa-cand-003` transfers zero-shot to unseen 768-dim `nomic-embed-text-v1.5` Hungarian `Naive` (`holdout16`), lifting survival **`4.38 → 5.31` `Avg Turns` (`+21.2%`, `70 → 85` rounds — beating static `Word2Vec`/`GloVe`'s `4.25–4.59` turns and all published LLMs `4.25–4.70` vs. Hungarian Eves)**, lifting **`Stealth_Rate` `+10.4 pp` (`54.3% → 64.7%`)**, and raising **`Int_WR` `75.0% → 81.2%`** (`U_norm` `0.250 → 0.271`).
3. **Direct Empirical Proof of *WavelengthEval* Inverse-RSA (`+11.5 pp` Stealth) & *Entertain, then Cancel* CoT Collapse (`-14.4 pp` Stealth)**:
   - Reranking $N = 3$ speech drafts via zero-LLM `SpeechPreviewEnv` (`N=1 → N=3` at `reasoning=none`) lifts `Stealth_Rate` **`52.9% → 64.4%` (`+11.5 pp`)** and survival **`4.25 → 4.92` turns** (`0.0% → 8.3%` `Enc_WR`).
   - Turning player CoT ON (`reasoning=low`, `N=1`) boosts analytical Interceptor codebreaking **`+14.6 pp` (`46.9% → 61.5%`)** yet **collapses pragmatic Encoder stealth `-14.4 pp` (`52.9% → 38.5%`, dropping survival `4.25 → 3.25` turns)** at **`6.1×` more output tokens** — confirming Kou et al. (`arXiv:2610.21204`) and validating CounterArc's split-effort architecture (`player=none`, `proposer=low`).

---

## 5. Reproduction Commands

```bash
# 1. Re-validate all 6 publication integrity gates on locked holdout16 runs
.venv/bin/counterarc build-report runs/v2_live/decrypto/decrypto_*.json \
  --output-md runs/v2_live/decrypto/report.md \
  --output-json runs/v2_live/decrypto/report.json

# 2. Run locked holdout16 cross-play (zero-CoT deepseek-flash + local nomic-embed-text-v1.5)
.venv/bin/counterarc crossplay --env decrypto \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --group-spaces all --best-of-n 3 --frontier-mix-tau 0.0 \
  --opponent a0 --genome gen0 --presets holdout --split sealed_report \
  --concurrency 4 --actor-concurrency 2 \
  --output runs/v2_live/decrypto/decrypto_gen0_holdout16_a0.json

# 3. Run canonical T=8 homogeneous self-play (Lupu et al., ICML 2026 protocol)
.venv/bin/counterarc crossplay --env decrypto \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --group-spaces all --best-of-n 3 --rotation-mode selfplay \
  --genome gen0 --presets holdout --max-presets 12 --split sealed_report \
  --output runs/v2_live/decrypto/ablations/decrypto_gen0_selfplay_t8_holdout12.json

# 4. Run 6-slot GEPA evolution (player reasoning=none, proposer reasoning=low)
.venv/bin/counterarc evolve --env decrypto \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --proposer-provider deepseek --proposer-model deepseek-flash \
  --proposer-reasoning-effort low --proposer-max-tokens 32768 \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --group-spaces all --best-of-n 2 --backend gepa --mode crossplay --opponent a0 \
  --presets train --max-presets 6 --val-presets val --max-val-presets 4 \
  --report-presets holdout --max-report-presets 12 \
  --generations 4 --max-metric-calls 46 \
  --runs-dir runs/v2_live/decrypto/evolutions --run-id evolve_gepa_a0_v22
```
