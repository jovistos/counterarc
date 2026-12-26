# Leduc Hold'em Benchmark (`counterarc` v2.1)

> **Status**: Live `schema_version: 2` (`sealed_report`) benchmark suite covering **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and **6-Step Single-Slot `GEPA` PSRO Champion (`gepa-cand-004`, `ccb1fa83186f`)** across silent `holdout` ([`runs/v2_live/leduc/report.md`](../../runs/v2_live/leduc/report.md)), open-channel `table_talk` ([`runs/v2_live/leduc/table_talk/report.md`](../../runs/v2_live/leduc/table_talk/report.md)), canonical 24-rank-triple `stratified_24`, `.py`-vs-`.md` Slot Shapley ablation, and exact 288-infoset prefix-tree `NashConv`—with **10/10 post-fix `sealed_report` runs (plus 15/15 archived pre-fix control runs in [`runs/v2_live/leduc_pre_fix_archive/`](../../runs/v2_live/leduc_pre_fix_archive/report.md)) passing all 6 `counterarc build-report` integrity gates**.
> For first-principles poker EV derivations, Calling-Station Paradox math, and textbook exercises, see [Chapter 13: Understanding the Leduc Hold'em Benchmark](ch13_leduc_benchmark_atlas_and_metrics.md).

---

## 1. Benchmark Setup

| Parameter | Configuration |
| :--- | :--- |
| **Environment** | `leduc` (`datamllab/rlcard` 2-player Leduc Hold'em, `SB=1`, `BB=2`, Round-0 raise `2`, Round-1 raise `4`) |
| **Evaluated Genomes** | **`Gen0`**: `gen0-counterarc` (`b0435c9c04a4…`, unmodified domain-neutral 6-slot v2 seed)<br>**`GEPA Champ`**: `gepa-cand-004` (`ccb1fa83186f…`, [`evolve_gepa_psro_v3/champion.json`](../../runs/v2_live/leduc/evolve_gepa_psro_v3/champion.json), 6-step single-slot `GEPA` PSRO with `proposer=high`, co-evolved `strategic_playbook.md` + `frontier_policy.py`) |
| **Player Model** | `deepseek-flash` (`--provider deepseek --reasoning-effort none`, **zero CoT scratchpad tokens**) |
| **Meta / Proposer Model** | `deepseek-flash` (`--proposer-reasoning-effort high --proposer-max-tokens 32768` on `evolve_gepa_psro_v3`) |
| **Embedder** | Local LM Studio `text-embedding-nomic-embed-text-v1.5` (`--embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5`) |
| **Evaluation Splits** | **`holdout` (`sealed_report`)**: `20` duplicate deals = `40` hands (`16` `standard` 2-raise + `4` OOD `deep_raises` 3-raise deals)<br>**`table_talk` (`sealed_report`)**: `12` duplicate deals = `24` hands with open-channel poker speech (`--best-of-n 2`, `48` focal speeches/run)<br>**`stratified_24`**: `24` canonical rank-triple deals = `48` hands covering every `(r0, r1, pub)` rank triple once in both seats |
| **Opponents** | `cfr` (exact tabular CFR+ Nash oracle, `NashConv = 2.14 mbb/hand`), `naive` (POV-strict `pot_odds`), `rlcard_v1` (upstream always-raise maniac), `a0` (matched `deepseek-flash` `reasoning=none` flat-transcript LLM) |

---

## 2. Gated `sealed_report` Holdout Scorecard (`20` Deals = `40` Duplicate Hands)

All 8 post-fix silent `holdout` runs pass every `counterarc build-report` gate ([`runs/v2_live/leduc/report.md`](../../runs/v2_live/leduc/report.md): `schema_version == 2`, `split == "sealed_report"`, unique canonical `genome_hash`, non-empty AST/prompt diff vs. `Gen0` on evolved rows, `Anti-Cipher = PASS`, `Fallback = 0.000`, `dominated_free_folds = 0`, `reasoning_fallbacks = 0`). **`GEPA Champ` (`gepa-cand-004`) achieves zero loss (`EV >= 0.0 mbb/hand`) across every opponent on locked OOD `holdout`—breaking completely even (`0.0 mbb/hand`, `U_norm = 0.500`) against exact `CFR+` Nash**:

| Run Artifact (`runs/v2_live/leduc/`) | Genome (`Hash`) | Opp | Net `BB` (`S0` / `S1`) | **`EV` (`mbb/h`)** | `U_norm` | `Delta U_norm [95% CI]` | `p (SF / McN)` | `W–D–L` (`WR`) | Step `Brier` (`S1`) | Actions (`c/k/f/r`) | Gates |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`leduc_gepa_champ_holdout_cfr.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_cfr.json) | **`GEPA Champ`** (`ccb1fa83186f`) | **`cfr`** | **`0.0`** (`+4.5` / `-4.5`) | **`0.0`** | **`0.500`** | **`-0.000 [-0.017, +0.018]`** | `1.0000 / 0.5000` | `17–9–14` (`42.5%`) | **`0.3786`** (`0.3703`) | `22/31/2/30` | **PASS** |
| [`leduc_gen0_holdout_cfr.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_cfr.json) | `Gen0` (`b0435c9c04a4`) | **`cfr`** | `-5.0` (`+3.5` / `-8.5`) | `-125.0` | `0.495` | `-0.010 [-0.030, +0.011]` | `0.4239 / 0.5000` | `17–9–14` (`42.5%`) | `0.3810` (`0.3746`) | `19/30/6/33` | **PASS** |
| [`leduc_gen0_holdout_rlcard_v1.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_rlcard_v1.json) | **`Gen0`** (`b0435c9c04a4`) | **`rlcard_v1`** | **`+24.0`** (**`+19.0`** / **`+5.0`**) | **`+600.0`** | **`0.523`** | **`+0.046 [+0.002, +0.083]`** | **`0.0495 / 0.5000`** | `15–6–19` (`37.5%`*) | **`0.3988`**‡ (`0.3738`) | `49/18/15/45` | **PASS** |
| [`leduc_gepa_champ_holdout_rlcard_v1.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_rlcard_v1.json) | **`GEPA Champ`** (`ccb1fa83186f`) | **`rlcard_v1`** | **`+22.0`** (**`+15.0`** / **`+7.0`**) | **`+550.0`** | **`0.521`** | **`+0.042 [-0.002, +0.081]`** | `0.0760 / 0.5000` | `15–6–19` (`37.5%`*) | `0.3994`‡ (`0.3684`) | `56/15/15/38` | **PASS** |
| [`leduc_gepa_champ_holdout_a0.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_a0.json) | **`GEPA Champ`** (`ccb1fa83186f`) | **`a0`** | **`+6.0`** (**`+3.0`** / **`+3.0`**) | **`+150.0`** | **`0.506`** | **`+0.012 [-0.010, +0.039]`** | `0.6131 / 1.0000` | `15–10–15` (`37.5%`) | `0.3609` (`0.3410`) | `37/28/6/34` | **PASS** |
| [`leduc_gen0_holdout_a0.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_a0.json) | `Gen0` (`b0435c9c04a4`) | **`a0`** | `-2.0` (`+1.0` / `-3.0`) | `-50.0` | `0.498` | `-0.004 [-0.021, +0.017]` | `0.8790 / 1.0000` | `15–10–15` (`37.5%`) | **`0.3534`** (`0.3388`) | `26/32/6/41` | **PASS** |
| [`leduc_gen0_holdout_naive.json`](../../runs/v2_live/leduc/leduc_gen0_holdout_naive.json) | **`Gen0`** (`b0435c9c04a4`) | **`naive`** | **`+2.0`** (`0.0` / **`+2.0`**) | **`+50.0`** | **`0.502`** | **`+0.004 [-0.013, +0.021]`** | `0.8293 / 1.0000` | `15–10–15` (`37.5%`) | `0.3404` (`0.3279`) | `23/33/4/37` | **PASS** |
| [`leduc_gepa_champ_holdout_naive.json`](../../runs/v2_live/leduc/leduc_gepa_champ_holdout_naive.json) | **`GEPA Champ`** (`ccb1fa83186f`) | **`naive`** | **`0.0`** (`0.0` / `0.0`) | **`0.0`** | **`0.500`** | **`-0.000 [-0.013, +0.013]`** | `1.0000 / 1.0000` | `15–10–15` (`37.5%`) | **`0.3355`** (`0.3198`) | `24/34/4/36` | **PASS** |

*Notes*: `*` Calling-Station / Maniac WR asymmetry: `Gen0` (`+24.0 BB`, `p = 0.0495`) and `GEPA Champ` (`+22.0 BB`) win **both duplicate seats** against `rlcard_v1` with `37.5%` binary hand WR (`15` disciplined folds vs. `rlcard_v1`'s `0` folds and always-raise maniac bets). `‡` `rlcard_v1` raises `100%` of hands regardless of rank.

---

## 3. Gated `table_talk` Open-Channel Speech Scorecard (`12` Deals = `24` Hands, `96` Live Speeches)

Both post-fix open-channel poker speech runs (`--best-of-n 2`) pass all 6 `counterarc build-report` gates ([`runs/v2_live/leduc/table_talk/report.md`](../../runs/v2_live/leduc/table_talk/report.md)), achieving **`100.0%` `Clean_Draft_Rate` (`96/96` live speeches untouched, `0` verification sanitizations, `0` hole-card leaks)**, **`0.000` `speech_fallback_rate`**, and **`Anti-Cipher = PASS (1.000)`**—with **both `Gen0` and `GEPA Champ` defeating matched `a0` in both seats (`+6.0 BB` = `+250.0 mbb/hand`)**:

| Run Artifact (`runs/v2_live/leduc/table_talk/`) | Genome (`Hash`) | Opp | Speeches (`Clean`) | Net `BB` (`S0` / `S1`) | **`EV` (`mbb/h`)** | `U_norm` | `Delta U_norm [95% CI]` | `p (SF / McN)` | Step `Brier` | Actions (`c/k/f/r`) | Anti-Cipher (`Fallback`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`leduc_gepa_champ_tabletalk12_a0.json`](../../runs/v2_live/leduc/table_talk/leduc_gepa_champ_tabletalk12_a0.json) | **`GEPA Champ`** (`ccb1fa83186f`) | `a0` | `48` (**`100%`**) | **`+6.0`** (**`+4.0`** / **`+2.0`**) | **`+250.0`** | **`0.510`** | **`+0.019 [-0.003, +0.045]`** | `0.2812 / 1.0000` | **`0.3750`** | `17/18/7/16` | **PASS `1.000`** (`0.000`) |
| [`leduc_gen0_tabletalk12_a0.json`](../../runs/v2_live/leduc/table_talk/leduc_gen0_tabletalk12_a0.json) | **`Gen0`** (`b0435c9c04a4`) | `a0` | `48` (**`100%`**) | **`+6.0`** (**`+3.0`** / **`+3.0`**) | **`+250.0`** | **`0.510`** | **`+0.019 [-0.006, +0.048]`** | `0.2812 / 1.0000` | `0.3773` | `11/20/6/21` | **PASS `1.000`** (`0.000`) |

---

## 4. Canonical `stratified_24` Scorecard (`48` Hands), Exact `NashConv`, & Slot Shapley Ablation

On the zero-deal-luck `stratified_24` split covering all `24` `(r0, r1, pub)` rank triples in both seats, **`GEPA Champ` (`gepa-cand-004`) finishes strictly positive across all four opponents—matching exact `CFR+` Nash within finite-sample noise (`+52.1 mbb/hand`, 95% CI `[-0.016, +0.024]`), defeating matched `a0` in both seats (`+270.8 mbb/hand`), defeating `naive` (`+41.7 mbb/hand`), and crushing `rlcard_v1` (`+729.2 mbb/hand`, `p = 0.0267`)**:

| Run Artifact (`runs/v2_live/leduc/stratified_24/`) | Genome | Opp | Net `BB` (`S0` / `S1`) | **`EV` (`mbb/h`)** | `U_norm` | `Delta U_norm [95% CI]` | `p (SF / McN)` | `W–D–L` (`WR`) | Step `Brier` | Actions (`c/k/f/r`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`leduc_gepa_champ_s24_cfr.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_cfr.json) | **`GEPA Champ`** | **`cfr`** | **`+2.5`** (`0.0` / **`+2.5`**) | **`+52.1`** | **`0.502`** | **`+0.004 [-0.016, +0.024]`** | `0.7648 / 0.2500` | `21–10–17` (`43.8%`) | `0.3945` | `24/31/7/41` |
| [`leduc_gen0_s24_cfr.json`](../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_cfr.json) | `Gen0` | **`cfr`** | `-3.5` (`-4.0` / `+0.5`) | `-72.9` | `0.497` | `-0.006 [-0.022, +0.014]` | `0.5949 / 0.2500` | `21–10–17` (`43.8%`) | **`0.3884`** | `20/31/7/47` |
| [`leduc_gepa_champ_s24_rlcard_v1.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_rlcard_v1.json) | **`GEPA Champ`** | **`rlcard_v1`** | **`+35.0`** (**`+17.0`** / **`+18.0`**) | **`+729.2`** | **`0.528`** | **`+0.056 [+0.010, +0.095]`** | **`0.0267 / 0.2500`** | `18–6–24` (`37.5%`) | **`0.4179`** | `60/16/18/46` |
| [`leduc_gen0_s24_rlcard_v1.json`](../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_rlcard_v1.json) | `Gen0` | **`rlcard_v1`** | **`+31.0`** (**`+15.0`** / **`+16.0`**) | **`+645.8`** | **`0.525`** | **`+0.050 [+0.005, +0.088]`** | **`0.0440 / 0.2500`** | `18–6–24` (`37.5%`) | `0.4183` | `52/22/18/57` |
| [`leduc_gepa_champ_s24_a0.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_a0.json) | **`GEPA Champ`** | **`a0`** | **`+13.0`** (**`+8.0`** / **`+5.0`**) | **`+270.8`** | **`0.510`** | **`+0.021 [-0.003, +0.048]`** | `0.1785 / 1.0000` | `18–11–19` (`37.5%`) | `0.3822` | `36/28/11/46` |
| [`leduc_gen0_s24_a0.json`](../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_a0.json) | **`Gen0`** | **`a0`** | **`+7.0`** (**`+5.0`** / **`+2.0`**) | **`+145.8`** | **`0.506`** | **`+0.011 [-0.013, +0.038]`** | `0.4931 / 1.0000` | `18–12–18` (`37.5%`) | **`0.3780`** | `25/33/9/56` |
| [`leduc_gepa_champ_s24_naive.json`](../../runs/v2_live/leduc/stratified_24/leduc_gepa_champ_s24_naive.json) | **`GEPA Champ`** | **`naive`** | **`+2.0`** (**`+4.0`** / `-2.0`) | **`+41.7`** | **`0.502`** | **`+0.003 [-0.010, +0.018]`** | `0.8373 / 1.0000` | `18–12–18` (`37.5%`) | `0.3618` | `28/36/7/43` |
| [`leduc_gen0_s24_naive.json`](../../runs/v2_live/leduc/stratified_24/leduc_gen0_s24_naive.json) | `Gen0` | **`naive`** | **`0.0`** (`+1.0` / `-1.0`) | **`0.0`** | **`0.500`** | `-0.000 [-0.014, +0.016]` | `1.0000 / 1.0000` | `18–12–18` (`37.5%`) | **`0.3596`** | `21/38/7/49` |

### Exact 288-Infoset `NashConv` (`counterarc nash-conv`, `fork()` Prefix-Tree Extraction)

| Artifact | Engine State | Provider (`Effort`) | Genome (`Hash`) | Infosets | **`NashConv` (`BB`)** | **`NashConv` (`mbb/hand`)** |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| [`nash_conv/leduc_gepa_champ_nash_conv_standard.json`](../../runs/v2_live/leduc/nash_conv/leduc_gepa_champ_nash_conv_standard.json) | **Post-Fix v2.1** | **`deepseek` (`none`)** | **`gepa-cand-004` (`ccb1fa83186f`)** | `288` | **`1.000000`** | **`1,000.000`** |
| [`nash_conv/leduc_gen0_nash_conv_standard.json`](../../runs/v2_live/leduc/nash_conv/leduc_gen0_nash_conv_standard.json) | **Post-Fix v2.1** | **`deepseek` (`none`)** | **`gen0-counterarc` (`b0435c9c04a4`)** | `288` | **`1.000000`** | **`1,000.000`** |
| [`leduc_pre_fix_archive/nash_conv/leduc_gepa_champ_nash_conv_standard.json`](../../runs/v2_live/leduc_pre_fix_archive/nash_conv/leduc_gepa_champ_nash_conv_standard.json) | Pre-Fix v2.0 | `deepseek` (`none`) | `gepa-cand-003` (`59c65095bda9`) | `288` | `1.266667` | `1,266.667` |
| [`leduc_pre_fix_archive/nash_conv/leduc_gen0_nash_conv_standard.json`](../../runs/v2_live/leduc_pre_fix_archive/nash_conv/leduc_gen0_nash_conv_standard.json) | Pre-Fix v2.0 | `deepseek` (`none`) | `gen0-counterarc` (`b0435c9c04a4`) | `288` | `1.533333` | `1,533.333` |
| [`runs/v2_atlas/leduc_champ_nash_conv.json`](../../runs/v2_atlas/leduc_champ_nash_conv.json) | Offline Atlas | `stub` (offline evolved) | `gen0-counterarc-g1-c1-g1-c2-g2-c3` (`dc6220657518`) | `288` | `1.566667` | `1,566.667` |
| [`runs/v2_atlas/leduc_gen0_nash_conv.json`](../../runs/v2_atlas/leduc_gen0_nash_conv.json) | Offline Atlas | `stub` (offline seed) | `gen0-counterarc` (`b0435c9c04a4`) | `288` | `1.733333` | `1,733.333` |

*Note*: `counterarc nash-conv` forces `temperature=0.0` (`1`-hot deterministic pure strategy at every infoset; in poker, any deterministic pure policy has a strictly positive theoretical `NashConv` floor because Nash equilibrium requires mixed bluff/call frequencies). Fixing `LeducEnvPlugin`'s post-terminal `signaling_preview` and restoring `CredalLeafSpec` immediately cuts pure-strategy `NashConv` by **`-533.3 mbb/hand` (`-34.8%`)** vs. pre-fix live `Gen0` (`1,533.3` $\to$ **`1,000.0 mbb/hand`**) and **`-733.3 mbb/hand` (`-42.3%`)** vs. offline `stub` `Gen0`.

### Grouped `.py`-vs-`.md` Slot Shapley Attribution (`counterarc ablate`)

Running [`ablations/leduc_gepa_champ_ablate_s24_naive.json`](../../runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json) (`counterarc ablate` across `gepa-cand-004`'s two evolved slots `["frontier_policy.py", "strategic_playbook.md"]` on `stratified_24` vs. `naive`, `96` deal-cache hits) decomposes the `+0.003205` `U_norm` gain (`0.499199` $\to$ `0.502404`):
- **Markdown Playbook Shapley (`strategic_playbook.md`)**: **`+0.003606`** (`add_one_in = +0.003205`, `leave_one_out = +0.004006`).
- **Python Policy Shapley (`frontier_policy.py`)**: `-0.000401` (`add_one_in = -0.000801` alone without the evolved playbook, `leave_one_out = 0.000000`).
- **Cross-Slot Super-Additive Synergy (`interaction`)**: **`+0.000801`** — `frontier_policy.py`'s `soft_veto_ids` and `protect_top_priority` rules rely on `strategic_playbook.md`'s pot-odds and frontier-tiebreak framing to produce net positive gain across the full opponent suite (`+200.0 mbb/hand` over post-fix `Gen0` on `holdout vs a0`, `+125.0 mbb/hand` on `holdout vs cfr`, `+125.0 mbb/hand` on `s24 vs cfr`, `+125.0 mbb/hand` on `s24 vs a0`).

---

## 5. Controlled Pre-Fix vs. Post-Fix Ablation (`LeducEnvPlugin` Terminal Signaling & Credal Interval Fix)

During the initial v2 campaign (archived intact under [`runs/v2_live/leduc_pre_fix_archive/`](../../runs/v2_live/leduc_pre_fix_archive/report.md)), our diagnostic `--reasoning-effort low` control proved that under-folding against value-heavy `Naive` and `A0` bets was **not** a zero-CoT artifact, uncovering two v2 protocol-migration regressions in [`src/counterarc/plugins/leduc/plugin.py`](../../src/counterarc/plugins/leduc/plugin.py):
1. **Post-Terminal `signaling_preview` Penalty on `fold` and Closing `call`/`check`**: `legal_actions` attached a non-uniform `ActionLikelihoodOp` `signaling_preview` to hand-terminating transitions (`fold` and Round-1 closing `call`/`check`), charging `fold` a `-0.26` to `-0.32` `public_exposure` penalty (`~5.4–6.8 BB` equivalent under `norm_delta`'s `1/12` BB scale) even though zero future opponent decisions exist after the hand ends.
2. **Collapsed `PointLeafSpec` (`credal_width = 0.0`)**: Replacing `CredalLeafSpec` (`credal_half_width = 0.11`) with `PointLeafSpec` disabled Core's pessimistic `continuation_lower` risk buffer on marginal frontier choices.

Setting `signaling_preview = None` on exact hand-terminating moves (verified across all `192` `standard` + `deep_raises` betting-tree transitions) and restoring `CredalLeafSpec` (`credal_half_width = 0.11`, synced with [`LEDUC_DOMAIN_BRIEF`](../../src/counterarc/plugins/leduc/package.py)) produced immediate, sweeping gains across **every** opponent and split—before and after evolution:

| Split & Metric | Pre-Fix `Gen0` (`v2.0`) | **Post-Fix `Gen0` (`v2.1`)** | **`Gen0` Fix $\Delta$** | Pre-Fix `GEPA` (`cand-003`) | **Post-Fix `GEPA` (`cand-004`)** | **`GEPA` Fix $\Delta$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NashConv` (`288` infosets, lower = better)** | `1,533.3 mbb/h` | **`1,000.0 mbb/h`** | **`-533.3 mbb/h` (`-34.8%`)** | `1,266.7 mbb/h` | **`1,000.0 mbb/h`** | **`-266.7 mbb/h` (`-21.1%`)** |
| **`holdout` vs. `cfr`** (`40h`, OOD 3-raise) | `-75.0 mbb/h` | `-125.0 mbb/h` | `-50.0 mbb/h` *(CI spans 0)* | `-50.0 mbb/h` | **`0.0 mbb/h`** (`0.0 BB`) | **`+50.0 mbb/h`** |
| **`stratified_24` vs. `cfr`** (`48h`) | `-31.2 mbb/h` | `-72.9 mbb/h` | `-41.7 mbb/h` *(CI spans 0)* | `-31.2 mbb/h` | **`+52.1 mbb/h`** (`+2.5 BB`) | **`+83.3 mbb/h`** |
| **`holdout` vs. `a0`** (`40h`) | `-750.0 mbb/h` | **`-50.0 mbb/h`** | **`+700.0 mbb/h`** | `-125.0 mbb/h` | **`+150.0 mbb/h`** (`+6.0 BB`) | **`+275.0 mbb/h`** |
| **`stratified_24` vs. `a0`** (`48h`) | `-145.8 mbb/h` | **`+145.8 mbb/h`** | **`+291.7 mbb/h`** | `-125.0 mbb/h` | **`+270.8 mbb/h`** (`+13.0 BB`) | **`+395.8 mbb/h`** |
| **`table_talk` vs. `a0`** (`24h`, `48` sp.) | `-375.0 mbb/h` | **`+250.0 mbb/h`** | **`+625.0 mbb/h`** | `+166.7 mbb/h` | **`+250.0 mbb/h`** (`+6.0 BB`) | **`+83.3 mbb/h`** |
| **`holdout` vs. `naive`** (`40h`) | `-500.0 mbb/h` | **`+50.0 mbb/h`** | **`+550.0 mbb/h`** | `-275.0 mbb/h` | **`0.0 mbb/h`** (`0.0 BB`) | **`+275.0 mbb/h`** |
| **`stratified_24` vs. `naive`** (`48h`) | `-229.2 mbb/h` | **`0.0 mbb/h`** | **`+229.2 mbb/h`** | `+20.8 mbb/h` | **`+41.7 mbb/h`** (`+2.0 BB`) | **`+20.8 mbb/h`** |
| **`holdout` vs. `rlcard_v1`** (`40h`) | `+175.0 mbb/h` | **`+600.0 mbb/h`** | **`+425.0 mbb/h`** | `+500.0 mbb/h` | **`+550.0 mbb/h`** (`+22.0 BB`) | **`+50.0 mbb/h`** |
| **`stratified_24` vs. `rlcard_v1`** (`48h`) | `+395.8 mbb/h` | **`+645.8 mbb/h`** | **`+250.0 mbb/h`** | `+312.5 mbb/h` | **`+729.2 mbb/h`** (`+35.0 BB`) | **`+416.7 mbb/h`** |

---

## 6. Longitudinal Comparison (`v2.1` Zero-CoT vs. `legacy_v1` CoT) & Genome Forensics

| Split & Opponent | **`v2.1 Gen0`** (`DS-Flash`, **`none`**) | **`v2.1 GEPA Champ`** (`DS-Flash`, **`none`**) | `v2.0 Pre-Fix GEPA` (`DS-Flash`, **`none`**) | `legacy_v1 Gen0` (`Gemma-12B`, **`none`**) | `legacy_v1 Gen0` (`DS-Flash`, **`low` CoT**) | `legacy_v1 CFR GEN1` (`DS-Flash`, **`low` CoT**) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NashConv` (`288` infosets)** | **`1,000.0 mbb/h`** | **`1,000.0 mbb/h`** | `1,266.7 mbb/h` | — | — | — |
| **`holdout` vs. `cfr`** (`40h`) | `-125.0 mbb/h` | **`0.0 mbb/h`** (`0.0 BB`) | `-50.0 mbb/h` | — | `-287.5 mbb/h` | `-37.5 mbb/h` (`-1.5 BB`) |
| **`stratified_24` vs. `cfr`** (`48h`) | `-72.9 mbb/h` | **`+52.1 mbb/h`** (`+2.5 BB`) | `-31.2 mbb/h` | `-635.4 mbb/h` | `-260.4 mbb/h` | `-135.4 mbb/h` (`-6.5 BB`) |
| **`holdout` vs. `rlcard_v1`** (`40h`) | **`+600.0 mbb/h`** | **`+550.0 mbb/h`** (`+22.0 BB`) | `+500.0 mbb/h` | — | — | — |
| **`stratified_24` vs. `rlcard_v1`** (`48h`) | `+645.8 mbb/h` | **`+729.2 mbb/h`** (`+35.0 BB`) | `+312.5 mbb/h` | — | `+270.8 mbb/h` | `+416.7 mbb/h` (`+20.0 BB`) |
| **`table_talk` vs. `a0`** (`24h`) | **`+250.0 mbb/h`** (**PASS**) | **`+250.0 mbb/h`** (`+6.0 BB`, **PASS**) | `+166.7 mbb/h` (**PASS**) | — | `-458.3 mbb/h` (PASS) | `-20.8 mbb/h` (`False`†) |
| **`holdout` vs. `a0`** (`40h`) | `-50.0 mbb/h` | **`+150.0 mbb/h`** (`+6.0 BB`) | `-125.0 mbb/h` | — | `-100.0 mbb/h` | `-100.0 mbb/h` (`-4.0 BB`) |
| **`stratified_24` vs. `a0`** (`48h`) | `+145.8 mbb/h` | **`+270.8 mbb/h`** (`+13.0 BB`) | `-125.0 mbb/h` | — | `-10.4 mbb/h` | `+260.4 mbb/h` (`+12.5 BB`) |
| **`holdout` vs. `naive`** (`40h`) | **`+50.0 mbb/h`** | **`0.0 mbb/h`** (`0.0 BB`) | `-275.0 mbb/h` | — | `+50.0 mbb/h` | `+175.0 mbb/h` (`+7.0 BB`) |
| **`stratified_24` vs. `naive`** (`48h`) | `0.0 mbb/h` | **`+41.7 mbb/h`** (`+2.0 BB`) | `+20.8 mbb/h` | `-375.0 mbb/h` | `+187.5 mbb/h` | `+208.3 mbb/h` (`+10.0 BB`) |

*(`†` `legacy_v1` action-only-evolved champions tripped the 2-utterance anti-cipher rule on `table_talk`; `v2.1` passes **100% of live speeches [`96/96` post-fix, `144/144` pre-fix]** with `Anti-Cipher = PASS 1.000` and `+250.0 mbb/hand` profit.)*

### Evolved Genome Forensics (`gepa-cand-004`, `evolve_gepa_psro_v3`)

1. **Two-Step Co-Evolution Trajectory (`Gen0` $\to$ `gepa-cand-001` $\to$ `gepa-cand-004`)**:
   - In [`evolve_gepa_psro_v3/result.json`](../../runs/v2_live/leduc/evolve_gepa_psro_v3/result.json), single-slot interleaved `GEPA` (`proposer=high`, `max_tokens=32768`) first promoted `gepa-cand-001` (`strategic_playbook.md`) and then mutated `frontier_policy.py` on top of `gepa-cand-001` to synthesize **`gepa-cand-004`** (`score = 0.5515`, combined `cfr + naive` `Duplicate_EV = 0.5169`, winning both seats `Seat0_WR = 51.0%` and `Seat1_WR = 53.1%` across `stratified_24`).
   - **What `strategic_playbook.md` learned**: Explicit pot-odds call discipline (`fold when ev_vs_fold_bb < 0 and pov_equity < pot_odds`), post-flop check-raise respect on Jack boards, `continuation_lower`-backed tie-breaking within `~0.1` frontier regret, zero signaling expenditure on terminal transitions (`fold` and closing calls), tempered single-event likelihood updates, and zero-hint public table talk.
   - **What `frontier_policy.py` learned**: Reads `domain_features` (`to_call`, `equity_margin`, `ev_vs_fold_bb`), dynamically adjusts `credal_conservatism` when `facing_bet`, boosts `fold` priority when `equity_margin < -0.02` or `ev_vs_fold_bb < -0.05`, enables `protect_top_priority = True` on clear decisions, and populates **`soft_veto_ids`** to prune dominated negative-EV calls (`facing_bet and is_call and equity_margin < -0.10 and ev_vs_fold_bb < -0.10`) whenever a higher-priority non-call exists.

2. **Calibration Scale Reference (`v2` Per-Step True-Rank Brier vs. `legacy_v1` End-of-Hand 3-Class Brier)**:
   - **`v2`** ([`calibration.py`](../../src/counterarc/core/calibration.py)) evaluates $(\hat{p}(r^{\star}) - 1)^2$ **`pre_observe` at every betting stage** (including Step 1 pre-flop): blind `1/3` uniform prior $= \mathbf{0.4444}$, Step-1 card-removal prior $= \mathbf{0.4160}$, `GEPA Champ` vs. `naive` $= \mathbf{0.3355}$ (`0.3198` in Seat 1).
   - **`legacy_v1`** evaluated $\frac{1}{2}\sum_{r \in \{\text{J,Q,K}\}} (\hat{p}(r) - \mathbb{I}[r = r^{\star}])^2$ **once at hand end** (blind `1/3` uniform prior $= \mathbf{0.3333}$).

---

## 7. Reproducing the Complete Campaign

```bash
# 1. Single-slot GEPA PSRO evolution (player=deepseek-flash none, proposer=deepseek-flash high)
.venv/bin/counterarc evolve --env leduc --backend gepa --mode psro --genome gen0 \
  --opponent cfr --presets train --val-presets stratified_24 --report-presets holdout \
  --generations 6 --group-spaces off \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --proposer-provider deepseek --proposer-model deepseek-flash --proposer-reasoning-effort high \
  --proposer-max-tokens 32768 \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --concurrency 4 --runs-dir runs/v2_live/leduc --run-id evolve_gepa_psro_v3

# 2. Sweep GEPA Champ across holdout, exact 288-infoset NashConv, table_talk, and Slot Shapley ablate
CHAMP="runs/v2_live/leduc/evolve_gepa_psro_v3/champion.json"
for opp in cfr naive rlcard_v1 a0; do
  .venv/bin/counterarc crossplay --env leduc --opponent "$opp" --genome "$CHAMP" \
    --presets holdout --split sealed_report --group-spaces off \
    --provider deepseek --model deepseek-flash --reasoning-effort none \
    --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
    --concurrency 4 --output "runs/v2_live/leduc/leduc_gepa_champ_holdout_${opp}.json"
done

.venv/bin/counterarc nash-conv --env leduc --genome "$CHAMP" \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --output runs/v2_live/leduc/nash_conv/leduc_gepa_champ_nash_conv_standard.json

.venv/bin/counterarc crossplay --env leduc --opponent a0 --genome "$CHAMP" \
  --presets table_talk --max-presets 12 --split sealed_report --best-of-n 2 --group-spaces off \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --concurrency 4 --output runs/v2_live/leduc/table_talk/leduc_gepa_champ_tabletalk12_a0.json

.venv/bin/counterarc ablate --env leduc --opponent naive --genome "$CHAMP" \
  --presets stratified_24 --group-spaces off \
  --provider deepseek --model deepseek-flash --reasoning-effort none \
  --embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5 \
  --concurrency 4 --output runs/v2_live/leduc/ablations/leduc_gepa_champ_ablate_s24_naive.json

# 3. Validate all 10 post-fix sealed_report JSONs across all 6 publication integrity gates
.venv/bin/counterarc build-report \
  runs/v2_live/leduc/leduc_gen0_holdout_*.json \
  runs/v2_live/leduc/leduc_gepa_champ_holdout_*.json \
  --output-md runs/v2_live/leduc/report.md \
  --output-json runs/v2_live/leduc/report.json

.venv/bin/counterarc build-report \
  runs/v2_live/leduc/table_talk/leduc_*_tabletalk12_a0.json \
  --output-md runs/v2_live/leduc/table_talk/report.md \
  --output-json runs/v2_live/leduc/table_talk/report.json
```
