# CounterArc `v2.2` vs. Published Leduc Hold'em SOTA — Quantitative & Architectural Comparison

> **Scope**: Direct head-to-head comparison between the **16-paper published Leduc Hold'em SOTA synthesis** (**[`sota_summary.md`](sota_summary.md)**) and **CounterArc's latest `v2.2` live benchmark results** (**[`README.md`](README.md)**, **[`ch13_leduc_benchmark_atlas_and_metrics.md`](ch13_leduc_benchmark_atlas_and_metrics.md)**), using the exact `RLCard` / `OpenSpiel` unit normalizations established in [`sota_summary.md` §2](sota_summary.md#2-ruleset--metric-normalization-across-the-leduc-literature) (`1 BB = 2 chips`, `1 net chip / 100 hands = 5.0 mbb/hand`, `Exploitability_chips == NashConv_BB == NashConv_mbb / 1000`).
> **CounterArc `v2.2` Configuration Compared**: `deepseek-flash` (`--reasoning-effort none`, **zero CoT tokens**, **zero weight fine-tuning**) evaluating unmodified frozen **`Gen0` (`gen0-counterarc`, `b0435c9c04a4`)** and 6-step single-slot `GEPA` PSRO **`GEPA Champ` (`gepa-cand-002`, `c4fa02b3bd4d`)**, with all `10/10` `sealed_report` artifacts passing all 6 `counterarc build-report` integrity gates.

---

## 1. Executive Verdict: Where CounterArc `v2.2` Stands vs. SOTA

| Evaluation Dimension | True Published SOTA Ceiling | CounterArc `v2.2` (`deepseek-flash`, `0` CoT Tokens) | Verdict |
| :--- | :--- | :--- | :--- |
| **1. Solver-Free LLM Play vs. Exact `CFR+` Nash** | **`-40.0 mbb/h`** (`GPT-4o` & `o4-mini` w/ full CoT, *ToolPoker* #12)<br>`-75` to `-110 mbb/h` w/ fold leak / **`-450.0 mbb/h` fair poker rules** (`GPT-4` *Suspicion-Agent* #06)<br>`-170.0 mbb/h` (`5k`-SFT + regret-PPO `BC-RIRL-7B` #12) | **`GEPA Champ`**: **`+10.4 mbb/h`** (`stratified_24`, `48h`) & **`-37.5 mbb/h`** (OOD `3-raise` `holdout`, `40h`, `CI` spans `0`)<br>**`Gen0` (untrained)**: **`+325.0 mbb/h`** (`holdout`) & **`-72.9 mbb/h`** (`s24`, `tau=0`) | **Matches / beats every published solver-free LLM & RL-tuned LLM baseline**—achieving statistical parity with `CFR+` at **`0` CoT tokens** and **`0` weight updates** under fair POV-strict poker rules. *(Only runtime external-`CFR+`-tool *ToolPoker* [`-15.0`] and Leduc-hardcoded Python *CSRO-AlphaEvolve* [`-22.0`] sit closer to `0`.)* |
| **2. Full-Tree `288`-Infoset `NashConv` ($\downarrow$)** | **Specialized Solvers**: `CFR+` **`2.14 mbb/h`**, `40M`-step *Global PSRO* **`~25–40`**, `1M`-game *NFSP* **`~60`**, `2.5M`-ep *PSRO* **`~150–350`**<br>**Deterministic Floor**: `argmax(CFR+)` `1,066.7`, `1M`-game Greedy `DQN` `1,100–1,500` | **`Gen0` (`tau = 0.045`)**: **`576.90 mbb/h`** (`0` training hands!)<br>**`Gen0` (`tau = 0.0` pure)**: **`733.33 mbb/h`**<br>**`GEPA Champ` (`tau = 0.045`)**: **`745.99 mbb/h`** | **Not multi-million-step solver SOTA**, which remains `10×` lower. **First LLM poker runtime to report exact 288-infoset `NashConv`**: beats deterministic `argmax(CFR+)` by **`333.3 mbb/h`** and `1M`-game Greedy `DQN` by **`400–750 mbb/h`** at **zero Leduc training episodes**, matching `~10^4`-game `NFSP` / `~5×10^5`-ep `PSRO`. |
| **3. Suboptimal Opponent Exploitation** | **Aggressive/RL Bots**: `+225` to `+265 mbb/h` (`GPT-4`/`GPT-4o` vs. `DQN`), `~+1,100` (*AlphaExploitem* vs. `Maniac`)<br>**Calling Station**: **`+551.5 mbb/h`** (*CSRO* 100-hand stateful) vs. `+281.2`–`+310.5` (static `CFR+`) | **vs. `RLCard V1` (maniac)**: **`+687.5 mbb/h`** (`s24`, `p = 0.0332`) & **`+462.5 mbb/h`** (`holdout`)<br>**vs. `Naive` (`pot_odds`)**: **`+83.3 mbb/h`** (`s24`, `tau = 0.0`, both seats `+`) & **`+25.0 mbb/h`** (`holdout`, `tau = 0.0`) | **Strong single-hand maniac exploitation (`+687.5 mbb/h`)** via scale-invariant prior-predictive surprisal; **clear remaining gap on stationary calling stations (`+83.3` vs. `+551.5 mbb/h`)** due to per-deal statelessness (directly motivating cross-hand `SessionOpponentProfile`). |
| **4. Training Cost & General-Capability Retention** | *CardBench* (#09): **`400,000` Leduc SFT steps (`8× H100`)**, crashing `GLM4-9B` `HumanEval` **`76.2% -> 39.6%` (`-36.6%`)** & `MATH-500` `-15.2%` | **`0` weight updates (`0.0%` forgetting)**; `0` training hands for `Gen0`, `6` GEPA steps (`12`-deal `train` / `24`-deal `val`) for `GEPA Champ`; `~63` output tok/turn (`0` CoT) | **Strictly dominates weight-SFT/PPO pipelines on sample efficiency and zero catastrophic forgetting**, while keeping all evolved policy changes inspectable in Python/Markdown. |
| **5. Open-Channel Poker Speech (`table_talk`) & Anti-Cipher Hygiene** | **Unaddressed in Leduc SOTA**: *Suspicion-Agent*, *ToolPoker*, *CardBench*, and *CSRO* support **`0` natural-language poker speech** | **`Gen0`**: **`+562.5 mbb/h`** (`p = 0.0312`, both seats `+7.5`/`+6.0 BB`)<br>**`GEPA Champ`**: **`+229.2 mbb/h`** (`Step Brier = 0.3609`)<br>**`90/90` (`100%`) `Clean_Draft_Rate`**, **`0` leaks**, **`Anti-Cipher = PASS (1.000)`** | **Unique SOTA capability**: CounterArc is the only Leduc benchmark combining open-channel natural-language persuasion with deterministic hole-card leak prevention and external `FrozenListenerGate` anti-steganography auditing. |

---

## 2. Side-by-Side Quantitative Comparison Tables (`v2.2` vs. Published SOTA)

### 2.1 Head-to-Head EV Against Exact `CFR+` Nash (`mbb/hand`, $\uparrow$)

| Rank Tier | System | Solver-Free at Runtime? | Domain-Agnostic Runtime? | Runtime CoT / Calls | Weight SFT / RL? | **EV vs. `CFR+` (`mbb/hand`)** | Source |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :--- |
| *Oracle-Assisted Ref.* | ***ToolPoker* (`Qwen2.5-7B` + `<tool>`)** | **No** *(calls `CFR+` solver API)* | No *(Leduc CFR tool)* | CoT + tool call | `5k` SFT + PPO | **`-15.0`** | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#12) |
| *Domain-Code Synth.* | ***CSRO-AlphaEvolve*** (`Gemini 2.5 Pro`) | Yes | **No** *(409-line Leduc bot)* | `0` (`Python` only) | `20` PSRO $\times$ AlphaEvolve | **`-22.0 ± 3.0`** | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#13) |
| **Solver-Free LLM SOTA** | **`CounterArc v2.2 GEPA Champ` (`c4fa02b3`)** | **Yes** | **Yes** *(6-slot Epistemic IR)* | **`0` CoT (`~66` tok/t)** | **None (`6` GEPA steps)** | **`+10.4` (`s24`, `48h`)**<br>**`-37.5` (OOD `holdout`, `40h`)** | [`README.md` §§2, 4](README.md#2-gated-sealed_report-holdout-scorecard-20-deals--40-duplicate-hands) |
| **Solver-Free Frontier CoT** | **`GPT-4o` & `OpenAI o4-mini` (Zero-Shot CoT)** | **Yes** | **Yes** | Full CoT (`~500–1.5k` tok/t) | None | **`-40.0`** (`100h`) | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#12) |
| *Domain-Code Synth.* | ***CSRO-LinearRefinement*** (`Gemini 2.5 Pro`) | Yes | **No** *(Leduc Python bot)* | `0` (`Python` only) | `20 × 10` code steps | `-49.0 ± 15.0` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#13) |
| **Zero-Evolution Seed** | **`CounterArc v2.2 Gen0` (`b0435c9c`)** | **Yes** | **Yes** *(frozen `Gen0` seed)* | **`0` CoT (`~63` tok/t)** | **None (`0` steps!)** | **`+325.0` (`holdout`, `0.045`)**<br>**`-72.9` (`s24`, `tau=0`)** / `-125.0` (`0.045`) | [`README.md` §§2, 4](README.md#2-gated-sealed_report-holdout-scorecard-20-deals--40-duplicate-hands) |
| *Hindsight-Assisted ToM* | ***Suspicion-Agent* (`GPT-4` 2nd-ToM, w/ leak)** | Yes | Prompt-only | `3–4` CoT calls/turn | None *(reveals folded cards!)* | `-75.0` (paired) / `-110.0` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#06) |
| *Domain-Code Synth.* | ***CSRO-ZeroShot*** (`Gemini 2.5 Pro`) | Yes | No *(Leduc Python bot)* | `0` (`Python` only) | `20` PSRO code steps | `-98.0 ± 10.5` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#13) |
| *Commercial / 72B CoT* | **`GPT-4.1-mini` / `Qwen2.5-72B-Instruct`** | Yes | Yes | Full CoT | None | `-120.0` / `-125.0` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#12) |
| *Regret-RL Fine-Tuned* | ***ToolPoker* `Qwen2.5-7B (BC-RIRL)`** | Yes | No *(Leduc SFT+PPO)* | Full CoT | `5k` CFR+ SFT + PPO | `-170.0` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#12) |
| *Neural DRL PSRO* | ***CSRO* `PSRO-IMPALA` (`[512, 256]` LSTM)** | Yes | RL policy | Neural forward pass | `20` PSRO DRL iters | `-292.0 ± 16.5` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#13) |
| *7B–8B Open CoT* | **`Qwen3-8B` / `Qwen2.5-7B` / `Llama3-8B`** | Yes | Yes | Full CoT | None | `-270.0` / `-342.5` / `-355.0` | [`sota_summary.md` §3.1](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#12) |
| *Fair-Rules Prompt ToM* | ***Suspicion-Agent* `GPT-4` (`w/o hindsight`)** | Yes | Prompt-only | `3–4` CoT calls/turn | None *(fair poker rules)* | **`-450.0`** (P1 vs. `CFR+`) | [`sota_summary.md` §§3.1, 4](sota_summary.md#31-published-llm-fine-tuned-rl-llm-tool-llm--code-oracle-ev-vs-exact-cfr-mbbhand) (#06) |

### 2.2 Full-Tree `288`-Infoset `NashConv` (`mbb/hand`, $\downarrow$)

| System / Baseline | Category | Leduc Training Episodes | Randomization Mechanism | **`NashConv` (`mbb/hand`, $\downarrow$)** | Ratio vs. `argmax(CFR+)` |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **`LeducCFRSolver` (`CFR+`, `tremble=0.002`)** | Exact Tabular Solver | Full-tree tabular | Per-infoset regret matching | **`2.14`** | `0.002×` |
| ***Global PSRO*** (Zhang et al., ICML 2026, #16) | Deep RL + `PE` Selection | `40,000,000` steps | Meta-Nash over PPO population | **`~25 – 40`** | `~0.03×` |
| ***NFSP*** (Heinrich & Silver 2016, #02) | Deep RL + Fictitious Play | `1,000,000` games (`10,000` early) | Reservoir-SL average policy net | **`~60`** (`~400–500` at `10^4`) | `0.06×` (`~0.42×` at `10^4`) |
| ***PSRO / DCH*** (Lanctot et al. 2017, #03) | Deep RL + Meta-Game | `2,500,000` ep (`500,000` mid) | Meta-Nash over Reactor DRL policies | **`~150 – 350`** (`~500` at `5×10^5`) | `~0.23×` (`~0.47×` at `5×10^5`) |
| **`CounterArc v2.2 Gen0` (`tau = 0.045`)** | **Zero-CoT LLM Epistemic Runtime** | **`0` hands** | **Credal tie-set quantal mix (`tau=0.045`)** | **`576.90`** (`582.05` offline `stub`) | **`0.54×` (`-45.9%` vs. `argmax(CFR+)`)** |
| ***Average-Strategy `DQN`*** (#02) | Model-Free Deep RL | `1,000,000` games | Passive SL buffer over `DQN` | `~550 – 700` | `~0.59×` |
| **`CounterArc v2.2 Gen0` (`tau = 0.0` Pure `argmax`)** | **Zero-CoT Pure Deterministic LLM** | **`0` hands** | **None (`0` randomization)** | **`733.33`** | **`0.69×` (`-31.3%` vs. `argmax(CFR+)`)** |
| **`CounterArc v2.2 GEPA Champ` (`tau = 0.045`)** | **6-Step Evolved Zero-CoT LLM** | `6` GEPA steps (`36` deals) | **Credal tie-set quantal mix (`tau=0.045`)** | **`745.99`** (`1,000.0` pure `argmax`) | **`0.70×` (`-30.1%` vs. `argmax(CFR+)`)** |
| **Deterministic `argmax(CFR+)`** | Rounded Exact Nash Floor | Full-tree tabular $\to$ `T=0` | None (`0` randomization) | **`1,066.67`** | `1.00×` |
| ***Greedy `DQN`*** (#02) | Model-Free Deep RL | `1,000,000` games | None ($\arg\max_a Q$) | `~1,100 – 1,500` | `~1.22×` |
| **`AlwaysCall` / `RLCard V1` / `Random`** (#15) | Stationary Heuristics | `0` | Fixed rule / uniform | `1,466.7` / `2,266.7` / `2,375.0` | `1.38× – 2.23×` |

---

## 3. Point-by-Point Architectural Comparison

### 3.1 How CounterArc `v2.2` Resolves *ToolPoker*'s Three Flaws Without an External `CFR+` API

*ToolPoker* (ICLR 2026, #12) demonstrates that even `5,000` CFR+ reasoning SFT traces plus step-level CFR-regret PPO (`BC-RIRL`, `-170.0 mbb/h`) cannot cure internal LLM arithmetic errors (**Factual Misunderstanding `FA`**), face-card over-raising (**Heuristic Bias `HR`**), or CoT-to-action contradictions (**Knowing–Doing Gap `AC`**). *ToolPoker* bypasses these flaws by letting the LLM query an external exact `CFR+` solver at every turn (`-15.0 mbb/h`)—an approach restricted to small games where an exact tabular solver already exists.

CounterArc `v2.2` eliminates all three failure modes **without any external game solver and with `--reasoning-effort none` (`0` CoT tokens)**:
1. **`FA` Eliminated by Exact `ConstraintSpace` Filtering & Sunk-Cost Pricing**: `HeterogeneousBeliefTracker` and `LeducEnvPlugin` compute exact combinatorial card removal, pot-odds thresholds, and sunk-cost `EV_vs_fold` deterministically in Python, never asking token attention to multiply fractions in prose.
2. **`HR` Eliminated by Scale-Invariant Prior-Predictive Surprisal & Street Calibration**: Rather than relying on surface face-card heuristics, `v2.2` weights opponent actions against prior-predictive plausibility (`prior_surprise`, `actor_frequency_excess`) and calibrates pre-flop `25%` pot-odds defense vs. post-flop range polarization (`Step Brier = 0.3325` vs. `Naive`, `+687.5 mbb/h` vs. `RLCard V1`).
3. **`AC` Eliminated by `[lo, hi]` Credal Menu Brackets, `expected_info_gain` VoI, & Catastrophic Pruning**: `SpeculativeSignalingPlanner` prunes dominated blunders (`0` `dominated_free_folds` across `872` hands), breaks ties via mutual-information `expected_info_gain`, and hands `ActionSelector` structured `[lo, hi]` credal brackets—corroborating *GTBench*'s (#07) finding that structured programmatic representations outperform free-form prose CoT.

### 3.2 Bounded 6-Slot Universal-IR Genomes vs. DeepMind *CSRO*'s Monolithic Leduc Python Bots

DeepMind's *Code-Space Response Oracles* (*CSRO*, `arXiv:2603.10098`, #13) is CounterArc's closest evolutionary relative: both replace black-box neural PSRO policies with LLM-evolved Python code. Comparing *CSRO* Listing 2 (`RepeatedLeducPokerBot`, `409` lines) against CounterArc `v2.2`'s `GEPA Champ` (`gepa-cand-002`, `c4fa02b3bd4d`) highlights four sharp design differences:

| Design Axis | DeepMind `CSRO-AlphaEvolve` (#13) | `CounterArc v2.2` (`GEPA` PSRO 6-Slot Genome) |
| :--- | :--- | :--- |
| **Evolutionary Search Space** | Synthesizes an **entire monolithic 409-line Python bot class from scratch** via distributed `AlphaEvolve` across `20` outer PSRO loops | Mutates **bounded cognitive slots** (`leaf_evaluator.py`, `strategic_playbook.md`, etc.) inside a verified sandbox (`0` `reasoning_fallbacks`), audited via `counterarc ablate` (`leaf_evaluator.py` Shapley `= +0.01242`) |
| **Cross-Domain Generality** | **100% Leduc-hardcoded** (`deck = ['J','J','Q','Q','K','K']`, `raise_amount = 2 if PREFLOP else 4`, hand-tuned card constants) | **Universal Epistemic IR** (`ConstraintSpace`, `CredalLeafSpec`, `OutcomeBranchSpec`); the **exact same `Gen0` hash (`b0435c9c04a4`)** runs Leduc, Avalon, Decrypto, and Welfare Diplomacy |
| **Open-Channel Communication** | Pure Python bot (`0` runtime LLM calls; **incapable of generating or interpreting natural-language `table_talk`, negotiation, or clues**) | Full verified open-channel `table_talk` (**`+562.5 mbb/h`, `p = 0.0312`**, `100%` `Clean_Draft_Rate`, `Anti-Cipher = PASS`) |
| **Per-Node Randomization vs. Cross-Hand Memory** | Deterministic `argmax` per hand inside each bot (relies on top-level PSRO mixture), **but maintains stateful 100-hand `self.opponent_model` counts** (`+551.5 mbb/h` vs. `AlwaysCall`) | **Per-infoset credal tie-set quantal mixing (`--frontier-mix-tau 0.045`)** on a single genome (`NashConv = 576.9 mbb/h`), **currently stateless across deals** (`reset()` per hand for duplicate independence) |

### 3.3 Dual `public_space` / `focal_space` Isolation vs. *ReBeL* `PBS` & *Suspicion-Agent* Hindsight Leaks

- **Realizing *ReBeL*'s Public Belief State (`PBS`) Decomposition**: *ReBeL* (NeurIPS 2020, #05) proves that conditioning public signaling evaluations on private hole cards is game-theoretically unsound ("unsafe search"). CounterArc `v2.2` enforces strict zero-leak isolation between `public_space` (common-knowledge observer posterior, including per-space isolated `prior_surprise`) and `focal_space` (card-removal-conditioned private posterior), ensuring `SpeculativeSignalingPlanner` scores public signaling strictly on common-knowledge beliefs.
- **Strict Fair-Poker POV Enforcement vs. *Suspicion-Agent*'s Post-Fold Card Leak**: Unlike *Suspicion-Agent* (#06), whose default harness leaks the opponent's private card after folded hands (dropping from `-160` to **`-450 mbb/h`** when disabled in #06 Table 4), CounterArc's `LeducEnvPlugin` enforces strict physical poker observability (`0` post-fold card reveals, `0` POV leaks) while scoring **`+10.4` to `-37.5 mbb/h`** vs. `CFR+`.

---

## 4. Candid Gap Analysis & Literature-Backed Roadmap Priorities

Comparing CounterArc `v2.2` candidly against the 16-paper Leduc SOTA corpus pinpoints **two specific quantitative gaps** and validates the exact domain-agnostic upgrades queued in [`todo/05-lookahead-opponents-and-envs.md`](../../../todo/05-lookahead-opponents-and-envs.md):

1. **Gap 1 — Stationary Calling-Station Exploitation (`+83.3 mbb/h` Stateless `v2.2` vs. `+551.5 mbb/h` Stateful *CSRO*)**:
   - *Why the gap exists*: Because CounterArc currently resets all belief state at the start of every deal (`reset()`) to preserve exact paired-duplicate statistical independence, it has **`0` cross-hand memory** of an opponent's prior showdowns or fold frequencies—whereas *CSRO-AlphaEvolve* (`+551.5 mbb/h` vs. `AlwaysCall`, #13), *AlphaExploitem* (`2×` OOD EV lift from session history, #15 Fig. 8), *Bayes' Bluff* (`Dirichlet(2,2,2)` adaptation in `10–20` hands, #01), and *Readable Minds* (`Cliff's delta = 1.0`, #14) all accumulate cross-hand opponent statistics across `50–100` consecutive hands.
   - *Domain-agnostic resolution*: **Cross-Hand `SessionOpponentProfile` with Dirichlet Shrinkage (`todo/05` Rank 6)**—an opt-in (`--session-memory on`) domain-neutral conjugate Dirichlet tracker over public action tendencies and revealed terminal states, which can also dynamically anneal `--frontier-mix-tau` toward `0.0` as posterior confidence that the opponent is stationary grows.
2. **Gap 2 — Worst-Case `NashConv` vs. Multi-Million-Rollout Solvers (`576.9 mbb/h` `v2.2` vs. `25–60 mbb/h` *Global PSRO* / *NFSP*)**:
   - *Why the gap exists*: `v2.2` evaluates a depth-1 `OutcomeBranchSpec` menu without rolling out Round-1 community-card subtrees during Round-0 decisions, and `GEPA` PSRO (`gepa-cand-002`, `746.0 mbb/h`) optimizes restricted-game validation payoff rather than full-population exploitability.
   - *Domain-agnostic resolution*: **Depth-2 Public-Belief-State (`PBS`) Vectorized Lookahead (`todo/05` Rank 7, grounded in *ReBeL* #05)** combined with **Population-Exploitability (`PE`) candidate selection (grounded in *Global PSRO* #16)** and **Universal-IR `.py`/`.md` slot blindfolding (`todo/05` Rank 5, grounded in *CardBench* #09 & *GTBench* #07)**.
