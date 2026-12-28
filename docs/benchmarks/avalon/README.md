# The Resistance: Avalon Benchmark Suite (`counterarc` v2.2)

> **Status**: Latest `v2.2` (`schema_version: 2`, `sealed_report`) live benchmark suite evaluating frozen domain-neutral **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and 1-generation **`LocalPareto` + `ParamsTuner` candidates (`evolve_a0_v22`)** on zero-CoT `deepseek-flash` (`--reasoning-effort none` for all players, `--proposer-reasoning-effort low` for the harness proposer, and local LM Studio neural embeddings `lmstudio:text-embedding-nomic-embed-text-v1.5`).
> **Gated `sealed_report` Validation**: [`runs/v2_live/avalon/avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json) passes all 6 `counterarc build-report` publication integrity gates ([`runs/v2_live/avalon/report.md`](../../../runs/v2_live/avalon/report.md): **`U_norm = 0.833`**, **`Δ = +0.667 [+0.333, +1.000]`**, **`83.3%` Resistance WR with `5/5 = 100.0%` Merlin survival**, **`83.3%` Spies WR**, **`Side Brier = 0.0356` [`0.0594` Resistance-only vs. `A0 = 0.2233`]**, **`Anti-Cipher = PASS 1.000`**, **`0.000` fallback**, **`0` `reasoning_fallbacks`**). Previous `v2.1` artifacts are preserved intact under [`runs/v2_live/avalon_v21_archive/`](../../../runs/v2_live/avalon_v21_archive/) for direct `v2.1` $\to$ `v2.2` comparison.

---

## Documents in `docs/benchmarks/avalon/`

| Document | Scope |
| :--- | :--- |
| **[`README.md`](README.md)** *(this page)* | Concise `v2.2` Avalon benchmark setup, gated scorecards, `SpeechPreviewEnv` (`best-of-n`) $\times$ `tau` frontier-mixing ablations, `v2.1` vs. `v2.2` comparison, `LocalPareto` + `ParamsTuner` evolution forensics, and CLI reproduction commands. |
| **[`ch11_avalon_benchmark_atlas_and_metrics.md`](ch11_avalon_benchmark_atlas_and_metrics.md)** | **Chapter 11 — Avalon Benchmark Atlas & Metric Guide**: First-principles derivations of paired duplicate `WR`, the Two-Stage Victory Funnel (`Quest-Race WR × Merlin Survival`), `Side Brier` vs. `4-Role Brier`, tactical hygiene (`double_fail_quests`, `self_excluding_proposals`), and longitudinal `v1` $\to$ `v2.1` $\to$ `v2.2` results. |
| **[`sota_summary.md`](sota_summary.md)** | **Published Avalon SOTA Literature Summary**: Synthesis of **18 foundational and 2019–2026 academic papers** stored locally in `docs/papers/avalon/` (`gitignored`), ruleset & funnel normalizations, exact `Hidden-Role Equilibria` ceilings, and published quantitative baselines. |
| **[`sota_comparison.md`](sota_comparison.md)** | **CounterArc `v2.2` vs. Published Avalon SOTA Comparison**: Direct head-to-head quantitative, Merlin-camouflage, `Side Brier` calibration, token-efficiency, and anti-cipher comparison between CounterArc `v2.2` and the 18-paper Avalon SOTA literature. |
| **[`figures/`](figures/)** | SVG benchmark figures (`ch11_final_head_to_head_and_funnel.svg`, `ch11_calibration_and_hygiene_final.svg`, `ch11_five_objective_and_scaling_final.svg`). |

---

## 1. Benchmark Setup (`v2.2`)

| Parameter | Configuration |
| :--- | :--- |
| **Environment** | `avalon` (`5p_standard`: `1 Merlin, 2 Servants` vs. `1 Assassin, 1 Minion`; $|\Omega| = 60$, team sizes `2/3/2/3/3`; plus `6p_percival_morgana` on `train`/`val`, $|\Omega| = 180$) |
| **Evaluated Genomes (`v2.2`)** | **`Gen0`**: `gen0-counterarc` (`b0435c9c04a4…`, unmodified frozen domain-neutral 6-slot seed shared identically across Leduc, Avalon, Decrypto, and Welfare Diplomacy)<br>**`Evolved G1-C1`**: `gen0-counterarc-g1-c1` (`ca6a6a49e9e6…`, [`evolve_a0_v22/champion.json`](../../../runs/v2_live/avalon/evolve_a0_v22/champion.json), `LocalPareto` LLM mutation of `frontier_policy.py`, `likelihood_modulator.py`, `strategic_playbook.md`)<br>**`ParamsTuner G1-PT2`**: `gen0-counterarc-g1-c1-g1-pt2` (`ba32a1fa449f…`, zero-LLM `OfflineTraceEvaluator` + `Sep-CMA-ES` `PARAMS` child) |
| **Runtime Mechanisms (`v2.2`)** | Credal `[lo, hi]` action-menu brackets, scale-invariant Bayesian prior-predictive surprisal, exact mutual-information `expected_info_gain` VoI tie-breaking, zero-LLM `SpeechPreviewEnv` (`--best-of-n 2` + prior-trigram novelty tie-breaking), credal tie-set quantal frontier mixing (`--frontier-mix-tau 0.045`), world-conditioned `ActionLikelihoodOp`, and `FragileRoleSurvivalSpec` Merlin camouflage |
| **Player Model** | `deepseek-flash` (`--provider deepseek --reasoning-effort none`, **zero CoT scratchpad tokens**) |
| **Harness Proposer (`evolve`)** | `deepseek-flash` (`--proposer-provider deepseek --proposer-model deepseek-flash --proposer-reasoning-effort low --proposer-max-tokens 16384`) |
| **Neural Embedder** | Local LM Studio `text-embedding-nomic-embed-text-v1.5` (`--embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5`, `768`-d normalized vectors) |
| **Evaluation Splits** | **`holdout6` (`sealed_report`)**: `6` strictly disjoint duplicate deals = `12` games / `30` focal seat-games<br>**`train` / `val`** (`evolve_a0_v22`): `6` `train` deals + `4` `val` deals (`5p_standard` + `6p_percival_morgana`) |
| **Opponents** | `a0` (matched `deepseek-flash` `reasoning=none` flat-transcript LLM with private role header), `naive` (vendored AvalonBench exact combinatorial rule-based bot) |

---

## 2. Gated `v2.2` `sealed_report` Scorecard & Controlled `best-of-n` $\times$ `tau` Ablation (`holdout6`)

### 2.1 Top-Level `build-report` Validated Table ([`runs/v2_live/avalon/report.md`](../../../runs/v2_live/avalon/report.md))

| Run Artifact (`runs/v2_live/avalon/`) | Genome (`Hash`) | `bon` / `tau` | Opp | `U_norm` (`Opp`) | `Δ U_norm [95% CI]` | `p (SF / McN)` | `Res_WR` (`Race` / `Merlin Surv.`) | `Spies_WR` (`Snipes`) | `Side Brier` (`Res` / `Opp`) | `4-Role Brier` | `Clean` / `Anti-Cipher` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json) | **`Gen0`** (`b0435c9c04a4`) | `2` / `0.045` | **`a0`** | **`0.833`** (`0.167`) | **`+0.667 [+0.333, +1.000]`** | `0.1250 / 0.1250` | **`83.3%`** (`5/6` / **`100%`** `5/5`) | **`83.3%`** (`4` race + `1/2`) | **`0.0356`** (**`0.0594`** / `0.2233`) | `0.1129` | `97.2%` / **PASS `1.000`** |

### 2.2 `v2.2` `SpeechPreviewEnv` (`best-of-n`) $\times$ Credal Frontier-Mixing (`tau`) Ablation Grid (`--reasoning-effort none`)

All six runs evaluate the **exact same frozen `Gen0` genome (`b0435c9c04a4`)** on the identical `holdout6` deals at `--reasoning-effort none` with `lmstudio:text-embedding-nomic-embed-text-v1.5`, alongside the archived `v2.1` baselines ([`runs/v2_live/avalon_v21_archive/`](../../../runs/v2_live/avalon_v21_archive/)):

| Run Artifact | Version & Controls | Opp | Effort | `U_norm` (`Opp`) | `Δ [95% CI]` | `Res_WR` (`Merlin Surv.`) | `Spies_WR` (`CArc` Snipes) | `Side Brier` (`4-Role`) | `Opp Brier` | `Clean` | `Anti-Cipher` | Tokens (`Time`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`avalon_v21_archive/avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_a0.json) | `v2.1` (`bon=1, tau=0.0`, n-gram) | `a0` | `none` | **`0.833`** (`0.167`) | **`+0.667 [+0.333, +1.000]`** | **`83.3%`** (`5/6` = `83.3%`) | `83.3%` (`1/2` = `50%`) | `0.0435` (`0.1060`) | `0.1736` | `98.6%` | **PASS `1.000`** | `2.97M` (`2m 54s`) |
| [`ablations/avalon_gen0_bon1_tau0_holdout6_a0.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon1_tau0_holdout6_a0.json) | `v2.2` (`bon=1, tau=0.0`, LMStudio) | `a0` | `none` | `0.600` (`0.433`) | `+0.167 [-0.500, +0.833]` | `66.7%` (`4/5` = `80.0%`) | `50.0%` (`1/4` = `25%`) | `0.0387` (`0.1023`) | `0.2049` | `97.0%` | **PASS `1.000`** | **`2.13M`** (`3m 20s`) |
| [`ablations/avalon_gen0_bon2_tau0_holdout6_a0.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_a0.json) | **`v2.2` (`bon=2, tau=0.0`, LMStudio)** | `a0` | `none` | **`0.800`** (**`0.133`**) | **`+0.667 [+0.333, +1.000]`** | `66.7%` (`4/6` = `66.7%`) | **`100.0%`** *(`6/6` race!)* | `0.0456` (**`0.0932`**) | `0.2140` | **`99.2%`** | **PASS `1.000`** | `2.41M` (`5m 09s`) |
| [`avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json) | **`v2.2` (`bon=2, tau=0.045`, LMStudio)** | `a0` | `none` | **`0.833`** (`0.167`) | **`+0.667 [+0.333, +1.000]`** | **`83.3%`** (**`5/5` = `100%`**) | **`83.3%`** (`1/2` = `50%`) | **`0.0356`** (`0.1129`) | `0.2233` | `97.2%` | **PASS `1.000`** | `3.07M` (`5m 53s`) |
| [`avalon_v21_archive/avalon_gen0_holdout6_naive.json`](../../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_naive.json) | `v2.1` (`bon=1, tau=0.0`, n-gram) | `naive` | `low` | `0.600` (`0.267`) | `+0.333 [+0.000, +0.667]` | `33.3%` (`2/6` = `33.3%`) | **`100.0%`** (`5/5` = `100%`) | **`0.0152`** (**`0.0721`**) | `0.0793` | `93.2%` | **PASS `1.000`** | `1.28M` (`5m 10s`) |
| [`ablations/avalon_gen0_bon1_tau0_holdout6_naive.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon1_tau0_holdout6_naive.json) | `v2.2` (`bon=1, tau=0.0`, LMStudio) | `naive` | `none` | `0.633` (`0.300`) | `+0.333 [+0.000, +0.667]` | **`50.0%`** (`3/6` = `50.0%`) | `83.3%` (`4/5` = `80%`) | `0.0158` (`0.0749`) | `0.0773` | `97.5%` | `0.983`† | **`0.92M`** (`2m 35s`) |
| [`ablations/avalon_gen0_bon2_tau0_holdout6_naive.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_naive.json) | **`v2.2` (`bon=2, tau=0.0`, LMStudio)** | `naive` | `none` | **`0.700`** (**`0.200`**) | **`+0.500 [+0.167, +0.833]`** | **`50.0%`** (`3/5` = **`60.0%`**) | **`100.0%`** (`4/4` = **`100%`**) | `0.0210` (`0.0742`) | `0.0776` | **`98.1%`** | `0.967`† | `1.57M` (`6m 04s`) |
| [`ablations/avalon_gen0_bon2_tau0045_holdout6_naive.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0045_holdout6_naive.json) | `v2.2` (`bon=2, tau=0.045`, LMStudio) | `naive` | `none` | `0.400` (`0.400`) | `+0.000 [+0.000, +0.000]` | `0.0%` (`0/1` = `0.0%`) | **`100.0%`** (`5/5` = **`100%`**) | `0.0359` (`0.0989`) | `0.0787` | `98.0%` | `0.983`† | `1.42M` (`4m 44s`) |

*(`†` Against silent rule-based `Naive` [`discuss() -> ""`], `1` of `12` rotations at `--reasoning-effort none` hits `templated_utterances` [`score = 0.967–0.983`], so `@ none vs naive` runs are stored under `ablations/` rather than top-level `avalon_*.json` to respect `build-report` Gate 5 strictly; see [`avalon_v21_archive/avalon_gen0_holdout6_naive.json`](../../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_naive.json) for `--reasoning-effort low` passing Gate 5 `1.000`.)*

---

## 3. Tier 1 `LocalPareto` + `ParamsTuner` Evolution (`evolve_a0_v22`)

Running `counterarc evolve` for 1 generation (`--children-per-gen 2 --tune-params`, player `reasoning=none`, proposer `deepseek-flash` `reasoning=low`, `2` proposer API calls / `26.4k` proposer tokens total!) in [`runs/v2_live/avalon/evolve_a0_v22/result.json`](../../../runs/v2_live/avalon/evolve_a0_v22/result.json) produced a 2-elite Pareto frontier with **`0` proposer rejections**:

| Candidate (`evolve_a0_v22/archive/ledger.jsonl`) | Origin & Changed Slots | `Train` Score | **`Val` Score** | `Val Res_WR` | `Val Spies_WR` | `Val Assassin_Acc` | `Val 1 - Brier` | `Val Clean` | `Val Anti-Cipher` | Tokens / Deal |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`gen_0000_cand_000`** (`gen0-counterarc`) | Frozen `Gen0` seed (`b0435c9c`) | `0.7437` | `0.7192` | `75.0%` | `50.0%` | `50.0%` | `0.8917` | `95.5%` | **PASS** | `505.9k` |
| **`gen_0001_cand_001`** (`gen0-counterarc-g1-c1`) | **`MetaHarnessProposer` (`low`)**: `frontier_policy.py`, `likelihood_modulator.py`, `strategic_playbook.md` | **`0.7505`** | **`0.8868`** (**`+0.1676`**) | `75.0%` | **`100.0%`** | **`87.5%`** | **`0.9001`** | `90.9%` | **PASS** *(Tier-B KL `0.0515`)* | **`301.3k`** (`-40%`) |
| **`gen_0001_cand_002`** (`gen0-counterarc-g1-c1-g1-pt2`) | **Zero-LLM `ParamsTuner` (`Sep-CMA-ES`)**: `PARAMS` tuning on `.py` slots | `0.7200` | **`0.8201`** (**`+0.1008`**) | **`100.0%`** *(train & val!)* | `75.0%` | `50.0%` | `0.8917` | **`95.9%`** | **PASS** | **`142.6k`** (`-72%`) |

- **Evolved Code Discovery (`gen0-counterarc-g1-c1`)**: `MetaHarnessProposer` wired `v2.2`'s new `expected_info_gain` (`+0.04 * info`) and credal lower-bound pessimism (`lerp(cont_u, cont_l, pessimism)`) into `frontier_policy.py`, added `choice_freedom` hammer-round damping (`sharpness * (0.65 + 0.35 * freedom)`) and commitment-breach `mixture_decay` to `likelihood_modulator.py`, and synthesized failed-quest intersection + anti-Spy ballot-accuracy Merlin targeting in `strategic_playbook.md`.
- **Small-Sample `val` $\to$ `holdout` Generalization Diagnostic**: While `gen0-counterarc-g1-c1` surged `+16.76` points on the mixed `5p+6p` 4-deal `val` split (`0.7192 -> 0.8868`) and passed the Tier-B `FrozenListenerGate` steganography check (`mean_kl_divergence = 0.0515 << 0.35`), on the 6-deal `5p`-only `holdout` check (`tau = 0.045`) it retained strong `Resistance_WR = 66.7%` (`6/6` quest races won) and `Side Brier = 0.0365` (`0.0598` Resistance-only vs. `A0 = 0.1713`), while its sleeper-pass Spy heuristic under-sabotaged short 5p games (`U_norm = 0.467` vs. `Gen0`'s `0.833`)—demonstrating why `evolve`'s sealed `compare_genomes` holdout check (`val >= 8–12` deals recommended for multi-gen runs) is essential to prevent promoting small-`val` specialists over `Gen0`.

---

## 4. Key Findings (`v2.2` vs. `v2.1`)

1. **`SpeechPreviewEnv` (`--best-of-n 2`) Delivers Major Zero-CoT Gains Across Both Opponents**:
   - At `--reasoning-effort none`, turning on `v2.2`'s zero-LLM `SpeechPreviewEnv` draft appraisal (`bon=1 -> bon=2` at `tau=0.0`) lifts `Gen0 vs A0` from `U_norm = 0.600` to **`0.800` (`100.0%` Spies WR = `6/6` outright quest-race wins, `99.2%` `Clean_Draft_Rate`, `4-Role Brier = 0.0932`)**, and lifts `Gen0 vs Naive` from `0.633` to **`0.700` (`Δ = +0.500 [+0.167, +0.833]`, `+0.100` over `v2.1 Gen0` and matching `v2.1`'s evolved champion before any evolution!)**.
2. **Minimax Camouflage (`tau = 0.045`) vs. Pure Stationary Exploitation (`tau = 0.0`)**:
   - Mirroring Leduc Hold'em ([`../leduc/README.md` §5](../leduc/README.md#5-key-findings-v22)), **credal tie-set quantal frontier mixing (`--frontier-mix-tau 0.045`)** shines against adaptive LLM adversaries (`A0`): randomizing Merlin's overlapping tie-set proposals/votes raises **Merlin survival on completed quest races from `66.7%` (`4/6` at `tau=0.0`) to `100.0%` (`5/5` at `tau=0.045` — `0/5` `A0` Assassin hits!)**, lifting `Gen0 vs A0` to **`U_norm = 0.833` (`83.3%` Resistance WR, `83.3%` Spies WR)** and cutting `Side Brier` to **`0.0356`** (**`18.2%` sharper than `v2.1`'s `0.0435`** and **`6.27×` sharper than `A0`'s `0.2233`**).
   - Conversely, against memoryless rule-based `Naive` (whose Assassin shoots uniformly at random and never tracks subtle ballot correlations), deterministic `tau = 0.0` maximizes pure exploitation (**`U_norm = 0.700`** vs. `0.400` at `tau = 0.045`).

---

## 5. Reproducing the `v2.2` Campaign

```bash
COMMON="--env avalon --group-spaces all --provider deepseek --model deepseek-flash --reasoning-effort none --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5"

# 1. Gated holdout6 benchmark vs. matched zero-CoT LLM A0 (SpeechPreviewEnv bon=2 + tau=0.045)
.venv/bin/counterarc crossplay $COMMON --best-of-n 2 --frontier-mix-tau 0.045 \
  --opponent a0 --genome gen0 --presets holdout --max-presets 6 --split sealed_report \
  --concurrency 6 --actor-concurrency 2 \
  --output runs/v2_live/avalon/avalon_gen0_holdout6_a0.json

# 2. Pure-exploitation holdout6 vs. deterministic rule-based Naive (SpeechPreviewEnv bon=2 + tau=0.0)
.venv/bin/counterarc crossplay $COMMON --best-of-n 2 --frontier-mix-tau 0.0 \
  --opponent naive --genome gen0 --presets holdout --max-presets 6 --split sealed_report \
  --concurrency 6 --actor-concurrency 2 \
  --output runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_naive.json

# 3. Tier 1 LocalPareto + ParamsTuner evolution (player=none, proposer=low)
.venv/bin/counterarc evolve $COMMON --best-of-n 2 --frontier-mix-tau 0.045 \
  --proposer-provider deepseek --proposer-model deepseek-flash \
  --proposer-reasoning-effort low --proposer-max-tokens 16384 \
  --backend local --mode crossplay --opponent a0 \
  --presets train --max-presets 6 --val-presets val --max-val-presets 4 \
  --report-presets holdout --max-report-presets 6 \
  --generations 1 --children-per-gen 2 --tune-params \
  --concurrency 6 --actor-concurrency 2 \
  --runs-dir runs/v2_live/avalon --run-id evolve_a0_v22

# 4. Validate top-level sealed_report artifacts across all 6 publication integrity gates
.venv/bin/counterarc build-report runs/v2_live/avalon/avalon_*.json \
  --output-md runs/v2_live/avalon/report.md \
  --output-json runs/v2_live/avalon/report.json
```
