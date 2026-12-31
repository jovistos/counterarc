# Chapter 12: Understanding the Decrypto Benchmark — An Intuitive Guide to Metrics and `v2.2` Results

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Interpret every metric in a CounterArc `v2.2` *Decrypto* scorecard (`schema_version: 2`, `sealed_report`) from first principles—understanding what each number represents physically between **Alice (`encoder`)**, **Bob (`decoder`)**, and **Eve (`interceptor`)**, and why seat-weighted **`U_norm` $`= \frac{2}{3}\text{Enc\_WR} + \frac{1}{3}\text{Int\_WR}`$** equals `0.333` on a `50.0%` match-balanced (`MB_WR`) symmetric split.
> 2. Decompose Encryptor survival through the **Dual-Wall Pragmatic Tightrope** (`Decode_Acc` clarity vs. `Stealth_Rate` opacity across canonical $`T = 8`$ `standard_8t` and OOD $`T = 10`$ `extended_10t` horizons) and position results against published ICML 2026 *Decrypto* SOTA (`Lupu, Willi & Foerster, arXiv:2506.20664`).
> 3. Interpret the **24-Code Multi-Class Brier Score** along its exact probability scale from `0.000` (omniscience) to **`0.4792` (`23/48`, blind 1-of-24 uniform prior)**—and recognize why evolved semantic camouflage pushes surface embedding `Enc_Brier` upward toward `0.479` while sharpening offensive `Int_Brier` down to `0.267`.
> 4. Synthesize CounterArc `v2.2`'s live empirical findings on zero-CoT `deepseek-flash` (`--reasoning-effort none`) + 768-dim `nomic-embed-text-v1.5`: **`100.0%` (`138/138`) zero-CoT `Gen0` team decoding**, **`+11.5 pp` Inverse-RSA (`N = 3`) stealth gain**, **`-14.4 pp` player-CoT pragmatic stealth collapse** (*Entertain, then Cancel*), **3-tier `--group-spaces off → own → all` monotonicity**, and **6-slot `GEPA` evolution reaching `6.08` `Avg Turns` (`76.7%` Stealth) on `T = 8` and `5.31` `Avg Turns` zero-shot against 768-dim neural-Hungarian `Naive`** under Tier-A/Tier-B `FrozenListenerGate` (`KL = 0.1162 << 0.35`).

*In a game of open-channel semantic encryption, a single win-rate number hides the entire drama of the table. When an Encryptor pair lost, did Alice speak so cryptically that her own partner Bob suffered **2 Miscommunications** in three rounds—or did Bob nail every single code while Alice's clues were so literal that Eve clustered them and won via **2 Interceptions**? Did turning on chain-of-thought reasoning make Alice cleverer, or did it cause her to over-rationalize into obvious 1-hop clues that Eve cracked in 3.25 turns?*

*Mirroring Chapter 11's treatment of Avalon and Chapter 13's treatment of Leduc Hold'em, CounterArc audits every `v2.2` Decrypto campaign across a **twelve-metric `schema_version: 2` scorecard** gated by `counterarc build-report` ([`runs/v2_live/decrypto/report.md`](../../../runs/v2_live/decrypto/report.md)). The first half of this chapter builds an intuitive, tabletop-level mental model for every metric; the second half walks through CounterArc's `v2.2` live benchmark results, SOTA comparisons, and visual plots.*

---

## 12.1 Outcome, Survival & Statistical Certainty Metrics: The Dual-Wall Endurance Race

Recall the tabletop mechanics of *Decrypto* (Chapter 9; Lupu, Willi & Foerster, ICML 2026). **Alice (`encoder`)** and **Bob (`decoder`)** form the cooperating **Encryptor** faction (`candidate_by_faction["encryptor"]`), sharing four numbered secret keywords $`(k_1, k_2, k_3, k_4)`$ via a `group:encoder|decoder` observation invisible to **Eve (`interceptor`, `candidate_by_faction["interceptor"]`)**. Each round, Alice receives one of the $`4 \times 3 \times 2 = \mathbf{24}`$ unique 3-digit permutation codes (with no code repeated across rounds) and broadcasts three short clues $`(c_1, c_2, c_3)`$ on the public `clue_broadcast` channel (`discourse_mode="signaling"`). Bob and Eve simultaneously guess the 3-digit code (`frontier_enforcement="advisory"`), after which the true code is revealed publicly—allowing Eve to group past clues by digit (`1..4`) on her note sheet.

- **Eve (`interceptor`)** wins immediately upon **2 Interceptions** *or* **2 Miscommunications**.
- **Alice & Bob (`encryptor`)** win only by surviving the full $`T`$-round horizon ($`T = 8`$ in canonical `standard_8t`, or $`T = 10`$ in out-of-distribution `extended_10t` holdout deals) without hitting *either* 2-strike wall.

### 1. Paired Duplicate Rotations, Match-Balanced `MB_WR`, and Seat-Weighted `U_norm`

Some 4-keyword draws are intrinsically harder to hide than others (for instance, when two secret keywords share a semantic neighborhood, squeezing Alice's contrast margin). CounterArc cancels keyword-draw luck via **paired duplicate faction rotations** (`FocalFactionRotationDesign`, Chapter 6.1):

Every preset deal $`d \in \{1, \dots, M\}`$ fixes the four keywords $`(k_1, k_2, k_3, k_4)`$ (drawn from strictly disjoint `240` `train` / `120` `val` / `320` `holdout` partitions of the official 680-word `facebookresearch/decrypto` bank), horizon $`T`$, and code sequence, and is played **twice** (`rotation_mode="auto"`):
- **Rotation 0 (Candidate as Encryptors)**: Candidate controls **2 seats** (`encoder` + `decoder`); the opponent (`naive` or `a0`) controls `interceptor`.
- **Rotation 1 (Candidate as Interceptor)**: On the **identical 4 keywords and code sequence**, factions swap—Candidate controls **1 seat** (`interceptor`); the opponent controls `encoder` + `decoder`.
*(In `v2.2`, `--rotation-mode selfplay` also supports single-match homogeneous `A + A vs. A` self-play where all 3 seats run the candidate policy, matching Lupu et al.'s homogeneous matrix directly.)*

Across $M$ paired duplicate deals ($2M$ matches $= 3M$ candidate seat-games; e.g., $M = 16$ deals $= 32$ matches $= 48$ candidate seat-games on `holdout16`), four outcome figures appear in the JSON and reports:
- **`Encryptor_WR` (`candidate_by_faction["encryptor"].win_rate`) $`\in [0, 1]`$**: Fraction of Rotation-0 matches where Candidate's Alice+Bob team survives all $`T`$ rounds.
- **`Interceptor_WR` (`candidate_by_faction["interceptor"].win_rate`) $`\in [0, 1]`$**: Fraction of Rotation-1 matches where Candidate's Eve terminates the opponent's Encryptor team.
- **Match-Balanced Win Rate (`MB_WR` $`= \frac{1}{2}\text{Encryptor\_WR} + \frac{1}{2}\text{Interceptor\_WR}`$)**: Equal-weight average of the two faction rotations (**`50.0%`** is exact parity).
- **Seat-Weighted Normalized Utility (`U_norm` $`= \frac{2}{3}\text{Encryptor\_WR} + \frac{1}{3}\text{Interceptor\_WR}`$)**: Because Candidate occupies **2 of 3 seats** in Rotation 0 (`32` seat-games) and **1 of 3 seats** in Rotation 1 (`16` seat-games), `candidate.mean_normalized_utility` weights Encryptor matches $`2:1`$ over Interceptor matches. Thus, a symmetric **`0%` Encryptor / `100%` Interceptor tie** (`MB_WR = 50.0%`, `Delta U_norm = 0.000`) reports **`U_norm = 0.333` (`16/48` seat wins)** for *both* Candidate and Opponent—and every single Encryptor survival deal jumps `U_norm` upward as a decisive `2–0` deal sweep!

### 2. The Dual-Wall Encryptor Tightrope (`Decode_Acc`, `Stealth_Rate`, and `Avg Turns`)

Why do *all* generalist frontier LLMs (`GPT-4o`, `Llama-3.1-70B`, `DS-R1-Distill-32B`) score `0.0%` `Encryptor_WR` against strong LLM or Hungarian Eves in Lupu et al. (ICML 2026)? Because Alice and Bob must clear **two opposing walls simultaneously for $`T`$ consecutive rounds**:

$$
\text{Encryptor\_WR} \;=\; P\Bigl(\underbrace{\sum_{t=1}^{T} \mathbb{I}[\hat{c}_{\text{Bob}, t} \neq c_t^{\star}] \le 1}_{\text{Wall 1: Clarity (Max 1 Miscommunication)}} \;\wedge\; \underbrace{\sum_{t=1}^{T} \mathbb{I}[\hat{c}_{\text{Eve}, t} = c_t^{\star}] \le 1}_{\text{Wall 2: Opacity (Max 1 Interception)}}\Bigr).
$$

Because binary match victory (`0` or `1`) flips only after surviving all $8$ or $10$ rounds, CounterArc tracks three dense round-level Encryptor metrics from `candidate_by_faction["encryptor"].counters`:

1. **Per-Round Decoder Clarity (`Decode_Acc` $`= \text{decoder\_hits} / \text{hints\_transmitted}`$)**:
   Fraction of transmitted 3-clue triples that Bob maps to the exact 3-digit permutation code (`Miscomm_Rate = 1 - Decode_Acc`).
   *(JSON Counter Note: Because both `encoder` and `decoder` belong to the `encryptor` faction, `candidate_by_faction["encryptor"].counters` sums both seats—so `hints_transmitted` equals exact Encryptor rounds played, `rounds_played = 2 × hints_transmitted`, and `miscommunications = 2 × missed_rounds`.)*
2. **Per-Round Clue Opacity (`Stealth_Rate` $`= 1 - \text{times\_intercepted} / \text{hints\_transmitted}`$)**:
   Fraction of transmitted rounds on which the opposing Interceptor **fails** to crack Alice's active 3-digit code (`Stealth_Rate` is explicitly optimized as Decrypto's 6th Pareto objective in `package.py`).
3. **Encryptor Survival Horizon (`Avg Turns` $`= \text{hints\_transmitted} / M`$ and Total Rounds Survived)**:
   Mean rounds survived per Encryptor game (`[2.00, 8.00]` on canonical `T = 8`, `[2.00, 8.50]` on `holdout16` where $`12 \times 8 + 4 \times 10 = \mathbf{136}`$ is the theoretical round ceiling and $`16 \times 2 = \mathbf{32}`$ is the immediate-collapse floor). In regimes where full-game survival is rare, **`Avg Turns`** is the literature's primary continuous Encryptor capability gauge.

> [!TIP]
> **Intuitive Anchor — The `4.17%` (`1/24`) Round-1 Blind Guess vs. the Round-10 Ratchet**
> On **Round 1**, Eve has **zero** past clues on her note sheet and faces $`4 \times 3 \times 2 = \mathbf{24}`$ equally plausible 3-digit codes—guessing at **`1/24 = 4.17%`**. Every resolved round removes the used code ($`K_t = 24 - t`$ for 0-indexed turn $`t \in \{0, \dots, T-1\}`$, i.e., $`25 - r`$ on 1-indexed Round $`r`$) **and** writes 3 new `(digit, clue)` pairs onto Eve's public sheet. Across a 10-round `extended_10t` holdout deal, Alice must emit **$`30`$ public clues across 4 keywords (`7.5` clues/keyword)**—so 1-hop synonyms rapidly form 768-dim embedding clusters that Hungarian assignment cracks in `~4.2–4.4` turns.

### 3. Offensive Codebreaking (`Int_Acc`) & Paired Uncertainty (`utility_delta_ci`, `sign_flip_p`, `mcnemar_p`)

- **Per-Round Interception Accuracy (`Int_Acc` $`= \text{interceptions} / \text{interceptor\_attempts}`$)**: Measures how often Candidate's Eve cracks the opponent's exact 3-digit code on a single turn (`4.17%` blind Round-1 baseline; **`45%–61.5%`** against LLM Encryptors terminates games in `~3.25–4.25` turns).
- **Mandatory Paired Uncertainty (Gate 6 of `build-report`)**: Every `sealed_report` JSON reports a 3-element paired bootstrap confidence interval `utility_delta_ci = [mean_delta, ci_low, ci_high]` over per-deal utility differences plus exact `sign_flip_p` and `mcnemar_p` testing decisive `2–0` vs. `0–2` deal sweeps.

---

## 12.2 Epistemic Calibration Metrics: Why Decrypto's 24-Code Brier Scale Starts at `0.4792`

In Avalon (Chapter 11), `Side Brier` forecasts a binary event (blind baseline `0.250`); in Leduc (Chapter 13), hole-card Brier forecasts 3 ranks (blind baseline `0.4444`). In Decrypto, at every 0-indexed `code_guess` turn $`t \in \{0, \dots, T-1\}`$, both `decoder` and `interceptor` form a POV-strict distribution $`\hat{p}_t \in \Delta^{K_t - 1}`$ over all **$`K_t = 24 - t`$ remaining legal 3-digit codes** (`score_code_distribution` in `epistemics.py`, powered by 768-dim `nomic-embed-text-v1.5` cosine similarity):

$$
\text{Code\_Brier}_t = \frac{1}{2} \sum_{c \in \mathcal{C}_t} \bigl(\hat{p}_t(c) - \mathbb{I}[c = c_t^{\star}]\bigr)^2, \qquad \text{Code\_Brier}_{\text{unif}}(K) = \frac{K - 1}{2K} = 0.5 - \frac{1}{2K}.
$$

On Round 1 ($`K = 24`$), uniform `1/24` guessing yields **$`\frac{23}{48} = \mathbf{0.4792}`$** (`1 - Brier = 0.5208`); by Round 5 ($`K = 20`$), uniform guessing yields **`0.4750`**.

| 24-Code Brier Error | Equivalent `1 - Brier` | Typical Surface Mass on True Code $`c^{\star}`$ | Intuitive Meaning at the Decrypto Table |
| :---: | :---: | :---: | :--- |
| **`0.000`** | **`1.000`** | `100%` on exact 3-digit code | **Omniscient Code Pinpointing**. |
| **`0.260 – 0.300`** | **`0.700 – 0.740`** | `~35%–48%` mass ($`8\times\text{–}11\times`$ uniform) | **Razor-Sharp Offensive Codebreaking (`Int_Brier`)**—Eve narrows 24 codes down to 2–3 candidates from cross-round 768-dim clue clusters (`GEPA Champ vs A0 = 0.2670`). |
| **`0.350 – 0.375`** | **`0.625 – 0.650`** | `~22%–30%` surface cosine mass | **Moderate 1-Hop Surface Exposure (`Gen0 Enc_Brier = 0.352–0.354`)**—clear to Bob, but leaves enough 768-dim cosine signal for Eve to crack by Round 4–5. |
| **`0.424 – 0.440`** | **`0.560 – 0.576`** | `~9%–14%` surface cosine mass | **Evolved Oblique Camouflage (`GEPA Champ Enc_Brier = 0.425–0.432`)**—1-hop embedding similarity is scrubbed toward noise so Hungarian/LLM Eves lose clustering traction! |
| **`0.4792` (`23/48`)** | **`0.5208`** | `1/24 = 4.17%` uniform | **Exact Round-1 Blind Uniform Prior** (zero surface signal). |

**Crucial Diagnostic Asymmetry**: Under stealth evolution, **`Int_Brier` (`interceptor`) and `Enc_Brier` (`encryptor`) intentionally move in opposite directions** (**Figure 12.2(a)**)! Lower `Int_Brier` (`0.2743 → 0.2670`) means sharper offensive codebreaking, whereas higher `Enc_Brier` (`0.3544 → 0.4245` vs. `A0`; `0.3524 → 0.4259` vs. `Naive`) proves Alice has scrubbed 1-hop 768-dim embedding overlap out of her clues while staying grounded in natural human semantics (`Tier-B KL = 0.1162 << 0.35`).

---

## 12.3 Zero-Leak Hygiene & Two-Tier Anti-Cipher Metrics: Encrypting Without Cheating

Self-play and RL agents in covert-communication benchmarks routinely invent unnatural steganographic codes (`97%–100%` overseer bypass in Mathew et al., `arXiv:2410.03768`) or leak morphological target stems (`17.5%` unmasked leak rate in Candussio et al., `arXiv:2607.00601`). CounterArc `v2.2` enforces four deterministic & statistical firewalls:

1. **Two-Compartment Cognitive Envelope (`{"private_plan", "speech"}`) & `Clean_Speech_Rate`**:
   `CounterArcAgent` separates private working-memory planning (`private_plan`, never broadcast) from public clue output (`speech`), audited by `VerificationService`. Across **all `11` CounterArc `v2.2` evaluation & evolution runs (`696` live 3-clue broadcasts; `748` including the `A0` self-play baseline in Table 12.1)**, **`Clean_Speech_Rate = 100.0%` (`0` verification sanitizations, `0.000` `speech_fallback_rate`)**.
2. **Morphological Keyword/Digit Stem Firewall (`DecryptoDraftSanitizer`)**:
   Strips any case-folded/stemmed secret keyword token or raw `d-d-d` digit code at the environment boundary (`0` leaks across all runs).
3. **Tier-A `FrozenListenerGate` (`anti_cipher.passed == True`, `score = 1.000`)**:
   Audits token entropy, structural templates, and `v2.2`'s two-utterance boilerplate echo detector (`100%` pass rate).
4. **Tier-B Frozen-Listener Posterior KL Bound (`mean_kl_divergence <= 0.35`)**:
   During `counterarc evolve`, compares code posteriors induced under the evolved playbook against an unadapted frozen `Gen0` listener (`probe_mode = "playbook_vs_frozen_listener"`). `GEPA Champ` (`gepa-cand-003`) certified **`mean_kl_divergence = 0.1162 << 0.35`** across `73` transcripts (`0` format/code violations), proving its clues rely on genuine public English polysemy rather than private codewords.

---

## 12.4 Live `v2.2` Benchmark Results: SOTA Survival, Zero-Shot Cross-Paradigm `XP`, & Pragmatic Laws

Let us examine CounterArc `v2.2`'s live results on **`deepseek-flash` (`--reasoning-effort none` player, `--proposer-reasoning-effort low` offline proposer)** + **local 768-dim `nomic-embed-text-v1.5`** across canonical `T = 8` (`standard_8t`, `12` deals) and locked `holdout16` (`12× standard_8t` + `4× extended_10t` = `48` seat-games/run).

![Decrypto v2.2 Survival Horizon vs SOTA and Dual-Wall Clarity-Stealth Tightrope](figures/ch12_final_head_to_head_and_tightrope.svg)

### 1. Surpassing ICML 2026 LLM & Embedding Survival Horizons (`Figure 12.1(a)`)

Compare the seven bars of **Figure 12.1(a)** against the three dashed benchmarks from Lupu, Willi & Foerster (ICML 2026, `arXiv:2506.20664` Fig. 7 & Table 1):
- **Generalist Self-Play (`A0 SP`, `4.33` turns) $`\to`$ `Gen0` Self-Play (`4.67` turns) $`\to`$ `Gen0 vs A0` (`4.92` turns, `8.3%` `Enc_WR`)**:
  Running the official `facebookresearch/decrypto` generalist prompts on zero-CoT `deepseek-flash` (`A0 + A0 vs. A0`) survives `4.33` turns (`0.0%` `Enc_WR`, `94.2%` decode). Wrapping the exact same zero-CoT model in CounterArc's unmodified `Gen0` runtime (`N = 3` `SpeechPreviewEnv` + `group:encoder|decoder` + `advisory` credal `[lo, hi]` ranking) lifts homogeneous self-play to **`4.67` turns** (beating `GPT-4o` `3.59`, `Llama-3.1-70B` `4.01`, and full-CoT `DS-R1-Distill-32B` `4.27` self-play in ICML 2026!) and reaches **`4.92` turns (`8.3%` `Enc_WR`, `100.0%` `Int_WR`, `U_norm = 0.389`)** in paired duplicate play against `A0`—matching `GloVe`'s `4.92`-turn survival peak while maintaining `96.6%` (`57/59`) LLM decoding!
- **6-Slot `GEPA` Evolution (`gepa-cand-003` $`\to`$ `6.08` `T = 8` Turns & `5.31` `holdout16` Turns)**:
  In just `46` metric calls (`~$0.85` API cost), `GEPA` evolved `persuasion_framer.md` to construct oblique polysemous/idiomatic/situational associations and silently test every draft against public 1-to-1 digit assignment narrowing. On canonical `T = 8` (`N = 2`, [`evolve_gepa_a0_v22/result.json`](../../../runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/result.json)), survival jumps **`+1.75` turns over generalist `A0` to `6.08` `Avg Turns` (`73` rounds, `76.7%` `Stealth_Rate`, `8.3%` `Enc_WR`, `25.0%` `val` `Enc_WR`)**—approaching the `6.30–6.90`-turn human survival band!
- **Zero-Shot Cross-Paradigm `XP` Generalization (`LLM A0` $`\to`$ 768-dim Neural-Hungarian `Naive`)**:
  Unlike embedding specialists that collapse to `0%` WR in cross-play, `gepa-cand-003`—evolved **exclusively** against LLM `A0`—transfers zero-shot to locked `holdout16` against unseen 768-dim `nomic-embed-text-v1.5` Hungarian `Naive` ([`decrypto_gepa_champ_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_naive.json)), lifting survival **`4.38 → 5.31` turns (`+21.2%`, `70 → 85` rounds)**, lifting `Stealth_Rate` **`54.3% → 64.7%` (`+10.4 pp`)**, and raising `Interceptor_WR` **`75.0% → 81.2%`** (`U_norm` `0.250 → 0.271`, 95% CI spanning `0.000`).

### 2. Navigating the Dual-Wall Clarity–Stealth Frontier (`Figure 12.1(b)`)

Panel **(b)** of **Figure 12.1** reveals the exact trade-off curve between Wall 1 (`Decode_Acc`, teal) and Wall 2 (`Stealth_Rate`, blue):
- **Unmodified `Gen0` (`holdout16`, `N = 3`)** achieves a literal **`100.0%` `Decode_Acc` (`138 / 138` rounds, `0` miscommunications across `32` Encryptor matches / `96` candidate seat-games)** at `52.9%–54.3%` `Stealth_Rate` (`64.4%` on canonical `T = 8`).
- **`GEPA Champ` (`gepa-cand-003`)** shifts rightward into high stealth (**`76.7%` at `N = 2` on `T = 8`**, **`74.1%` vs. `A0` and `64.7%` vs. `Naive` at `N = 3` on `holdout16`**). At `N = 2` (`86.3%` decode $`\times`$ `76.7%` stealth) and vs. `Naive` (`85.9%` decode $`\times`$ `64.7%` stealth), the joint survival product peaks at **`6.08` and `5.31` turns**; pushing reranking aggressiveness to `N = 3` on already-oblique evolved drafts vs. `A0` (`76.5%` decode $`\times`$ `74.1%` stealth) begins trading Wall-2 evasion for Wall-1 miscommunications because `strategic_playbook.md` (Bob's decoder policy) remained at `Gen0`.

---

## 12.5 Calibration Dynamics, SOTA Pragmatic Laws, & Endurance Profiles

![Decrypto 24-Code Brier Calibration and Pragmatic Mechanism Controls](figures/ch12_calibration_and_coadaptation_final.svg)

### 1. Opposing Brier Vectors Under Stealth Evolution (`Figure 12.2(a)`)

Inspect **Figure 12.2(a)** against the red **`0.4792`** Round-1 uniform prior:
- **Purple Bars (Offensive `Int_Brier` $`\downarrow`$)**: Playing Eve against `A0`, `Gen0` (`0.2743`) and **`GEPA Champ` (`0.2670`)** pull 24-code forecast error **`0.212` full Brier units below uniform**, powering **`100.0%` (`16/16`) `Interceptor_WR`**.
- **Teal $`\to`$ Blue Bars (Defensive Surface `Enc_Brier` $`\uparrow`$ toward `0.4792`)**: Under `Gen0`, 1-hop associative clues leave moderate 768-dim cosine alignment (`0.3524` vs. `Naive`, `0.3544` vs. `A0`). Under **`GEPA Champ`**, oblique polysemous clues push surface embedding Brier up to **`0.4245` vs. `A0` and `0.4259` vs. `Naive`**—starving Eve's 768-dim cosine/Hungarian clustering of signal while keeping frozen-listener KL low (`0.1162 << 0.35`).

### 2. Three Controlled Architectural Laws (`Figure 12.2(b)`)

Panel **(b)** of **Figure 12.2** isolates three core mechanisms from the 2025–2026 pragmatic literature:
1. ***Entertain, then Cancel* Player-CoT Collapse (`none` vs. `low` at matched `N = 1`, `T = 8`)**: Turning player `--reasoning-effort low` ON ([`decrypto_gen0_low_reason_bon1_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_low_reason_bon1_t8_holdout12_a0.json)) boosts analytical Interceptor accuracy **`+14.6 pp` (`46.9% → 61.5%`)**, **yet collapses pragmatic speaker `Stealth_Rate` by `-14.4 pp` (`52.9% → 38.5%`, dropping survival a full round from `4.25 → 3.25` turns)** while burning **`6.08×` more completion tokens** (`19,950 → 121,365`)! Extended player CoT over-rationalizes oblique associations into literal 1-hop clues—validating CounterArc's split-effort design (`player=none` + `proposer=low`).
2. ***WavelengthEval* Zero-LLM Inverse-RSA Reranking (`N = 1 → N = 3` at `reasoning=none`, `T = 8`)**: Enabling `SpeechPreviewEnv` Best-of-3 reranking ([`decrypto_gen0_bon3_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_bon3_t8_holdout12_a0.json)) lifts `Stealth_Rate` **`+11.5 pp` (`52.9% → 64.4%`)**, extends survival **`4.25 → 4.92` turns**, and breaks `0%` `Enc_WR` (`8.3%`) at **`2.46×` fewer completion tokens than `low` CoT**.
3. **Strict 3-Tier `--group-spaces` Monotonicity (`off → own → all`, [`decrypto_v21_wave2_archive`](../../../runs/v2_live/decrypto_v21_wave2_archive))**: Across `holdout16` vs. 768-dim `Naive`, adding `group:encoder|decoder` (`own`) and projected adversary space (`all`) raises `MB_WR` strictly **`40.6% → 43.8% → 46.9%`** (`U_norm`: **`0.271 → 0.292 → 0.312`**, `Decode_Acc`: **`94.4% → 97.1% → 98.6%`**), and vs. `A0` lifts `Stealth_Rate` strictly **`58.1% → 59.2% → 61.0%`** and `Int_Acc` **`50.8% → 55.4%`**.

![Decrypto v2.2 Holdout Endurance and Six-Objective Pareto Vector](figures/ch12_endurance_and_five_objective_final.svg)

### 3. Holdout Endurance (`+21%` to `+25%` Survived Rounds) & Six-Objective Pareto Vector (`Figure 12.3`)

- **Panel (a) — Surviving Longer While Getting Intercepted Less**: On locked `holdout16` vs. `A0`, `GEPA Champ` survives **`+25.0%` more rounds (`68 → 85`)** while suffering **`-31.3%` fewer total interceptions (`32 → 22`)**! On canonical `T = 8` (`12` deals = `96` max rounds), progression climbs monotonically from **`39` rounds (`Gen0 low CoT`) $`\to`$ `51` (`Gen0 N=1`) $`\to`$ `59` (`Gen0 N=3`) $`\to`$ `73` (`GEPA Champ N=2`, `76.0%` of the 8-turn ceiling, with interceptions falling `24 → 17`)**.
- **Panel (b) — Six-Objective Pareto Profile**: Adding `Stealth_Rate` alongside `(Encryptor_WR, Interceptor_WR, Decode_Acc, 1 - Code_Brier, Clean_Draft_Rate)` raises the 6-objective canonical `T = 8` mean from **`0.674` (`Gen0 low CoT`)** to **`0.727` (`Gen0 N=3 none`)** and **`0.723` (`GEPA Champ N=2`, peaking on `Stealth_Rate = 0.767` and `Enc_WR = 0.083`)**.

---

## 12.6 Consolidated Scorecard of `v2.2` Live Decrypto Benchmarks

| Artifact (`runs/v2_live/decrypto/`) | Genome (`Hash`) | Config (`N`, `Effort`, `Mode`) | Opp & Split (`Deals`) | `Enc_WR` / `Int_WR` (`MB_WR` / `U_norm`) | **`Avg Turns`** (`Rds`) | `Decode_Acc` (`Hits/Rds`) | **`Stealth_Rate`** (`Evaded`) | `Int_Acc` (`Hits/Att`) | `Code Brier` (`Enc` / `Int`) | `Clean` | Anti-Cipher |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`decrypto_gen0_holdout16_a0.json`](../../../runs/v2_live/decrypto/decrypto_gen0_holdout16_a0.json) | **`Gen0`** (`b0435c9c04a4`) | `N=3, none, auto` | `a0` (**`holdout16`**, `8t+10t`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `4.25` (`68`) | **`100.0%`** (`68/68`) | `52.9%` (`36/68`) | `46.9%` (`30/64`) | **`0.3155`** (`0.354` / `0.274`) | **`100%`** | **PASS** |
| [`decrypto_gepa_champ_holdout16_a0.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_a0.json) | **`GEPA Champ`** (`99cb352341ee`) | `N=3, none, auto` | `a0` (**`holdout16`**, `8t+10t`) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | **`5.31`** (`85`) | `76.5%` (`65/85`) | **`74.1%`** (`63/85`) | `46.9%` (`30/64`) | `0.3568` (`0.425` / **`0.267`**) | **`100%`** | **PASS** |
| [`decrypto_gepa_champ_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_naive.json) | **`GEPA Champ`** (`99cb352341ee`) | `N=3, none, auto` *(0-shot XP)* | `naive` (**`holdout16`**, `8t+10t`) | `0.0%` / **`81.2%`** (**`40.6%`** / **`0.271`**) | **`5.31`** (`85`) | `85.9%` (`73/85`) | **`64.7%`** (`55/85`) | **`24.0%`** (`25/104`) | `0.4221` (`0.426` / `0.419`) | **`100%`** | **PASS** |
| [`decrypto_gen0_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gen0_holdout16_naive.json) | `Gen0` (`b0435c9c04a4`) | `N=3, none, auto` | `naive` (**`holdout16`**, `8t+10t`) | `0.0%` / `75.0%` (`37.5%` / `0.250`) | `4.38` (`70`) | **`100.0%`** (`70/70`) | `54.3%` (`38/70`) | `21.9%` (`23/105`) | `0.3917` (`0.352` / `0.418`) | **`100%`** | **PASS** |
| [`evolutions/evolve_gepa_a0_v22/result.json`](../../../runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/result.json) | **`GEPA Champ`** (`99cb352341ee`) | `N=2, none, auto` | `a0` (**`T=8` `holdout12`**) | **`8.3%`** / **`100%`** (**`54.2%`** / **`0.389`**) | **`6.08`** (`73`) | `86.3%` (`63/73`) | **`76.7%`** (`56/73`) | `47.1%` (`24/51`) | `0.3752` (`0.432` / `0.294`) | **`100%`** | **PASS (`KL=0.116`)** |
| [`ablations/decrypto_gen0_bon3_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_bon3_t8_holdout12_a0.json) | **`Gen0`** (`b0435c9c04a4`) | `N=3, none, auto` | `a0` (**`T=8` `holdout12`**) | **`8.3%`** / **`100%`** (**`54.2%`** / **`0.389`**) | **`4.92`** (`59`) | **`96.6%`** (`57/59`) | **`64.4%`** (`38/59`) | `44.9%` (`22/49`) | `0.3313` (`0.370` / `0.285`) | **`100%`** | **PASS** |
| [`ablations/decrypto_gepa_champ_bon3_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gepa_champ_bon3_t8_holdout12_a0.json) | `GEPA Champ` (`99cb352341ee`) | `N=3, none, auto` | `a0` (**`T=8` `holdout12`**) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `4.83` (`58`) | `79.3%` (`46/58`) | **`72.4%`** (`42/58`) | **`50.0%`** (`22/44`) | `0.3753` (`0.432` / `0.301`) | **`100%`** | **PASS** |
| [`ablations/decrypto_gen0_selfplay_t8_holdout12.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_selfplay_t8_holdout12.json) | **`Gen0`** (`b0435c9c04a4`) | `N=3, none, selfplay` | `Gen0` (**`T=8` `SP` `12`d**) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | **`4.67`** (`56`) | `92.9%` (`52/56`) | `58.9%` (`33/56`) | `41.1%` (`23/56`) | `0.3652` (`0.373` / `0.357`) | **`100%`** | **PASS** |
| [`ablations/decrypto_a0_selfplay_t8_holdout12.json`](../../../runs/v2_live/decrypto/ablations/decrypto_a0_selfplay_t8_holdout12.json) | `A0` (`a0`) | `N=1, none, selfplay` | `A0` (**`T=8` `SP` `12`d**) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `4.33` (`52`) | `94.2%` (`49/52`) | `57.7%` (`30/52`) | `42.3%` (`22/52`) | `0.2800` (`0.296` / `0.264`) | **`100%`** | **PASS** |
| [`ablations/decrypto_gepa_champ_selfplay_t8_holdout12.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gepa_champ_selfplay_t8_holdout12.json) | `GEPA Champ` (`99cb352341ee`) | `N=3, none, selfplay` | `Champ` (**`T=8` `SP` `12`d**) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `4.33` (`52`) | `75.0%` (`39/52`) | **`73.1%`** (`38/52`) | `26.9%` (`14/52`) | `0.4361` (`0.432` / `0.440`) | **`100%`** | **PASS** |
| [`ablations/decrypto_gen0_bon1_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_bon1_t8_holdout12_a0.json) | `Gen0` (`b0435c9c04a4`) | `N=1, none, auto` | `a0` (**`T=8` `holdout12`**) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `4.25` (`51`) | **`100.0%`** (`51/51`) | `52.9%` (`27/51`) | `46.9%` (`23/49`) | `0.3230` (`0.340` / `0.306`) | **`100%`** | **PASS** |
| [`ablations/decrypto_gen0_low_reason_bon1_t8_holdout12_a0.json`](../../../runs/v2_live/decrypto/ablations/decrypto_gen0_low_reason_bon1_t8_holdout12_a0.json) | `Gen0` (`b0435c9c04a4`) | `N=1, low CoT, auto` | `a0` (**`T=8` `holdout12`**) | `0.0%` / **`100%`** (`50.0%` / `0.333`) | `3.25` (`39`) | **`100.0%`** (`39/39`) | `38.5%` (`15/39`) | **`61.5%`** (`24/39`) | `0.3427` (`0.352` / `0.334`) | **`100%`** | **PASS** |

---

## 12.7 Summary

1. **Zero-CoT Coordination & SOTA Survival**: Separating private planning (`private_plan`), advisory credal `[lo, hi]` ranking, 3-tier `group:encoder|decoder` belief spaces, and Best-of-$`N`$ `SpeechPreviewEnv` Inverse-RSA gives zero-CoT `deepseek-flash` **`100.0%` (`138/138`) `holdout16` team decoding** and lifts canonical `T = 8` survival from `4.33` (`A0` generalist) to **`4.92` (`Gen0 N=3`, `8.3%` `Enc_WR`)** and **`6.08` turns (`GEPA Champ N=2`, `76.7%` `Stealth_Rate`)**—beating all published generalist/reasoning LLMs in Lupu et al. (ICML 2026) and transferring zero-shot to 768-dim neural-Hungarian `Naive` (`5.31` turns).
2. **Split-Effort Pragmatics**: Runtime chain-of-thought (`reasoning=low`) sharpens deductive interception (`+14.6 pp`) but cancels pragmatic speaker stealth (`-14.4 pp`, `-1.00` turn) at `6.1×` output-token cost; keeping the player at `reasoning=none` with Inverse-RSA (`N = 3`) and spending `reasoning=low` offline in `GEPA` achieves `+38.2 pp` higher stealth at `3.3×` fewer tokens.
3. **24-Code Calibration & Verified Anti-Cipher Naturalness**: `100.0%` `Clean_Speech_Rate` (`0` sanitizations), `0.2670` offensive `Int_Brier`, `0.4259` camouflaged `Enc_Brier`, and Tier-A/Tier-B `FrozenListenerGate` pass (`KL = 0.1162 << 0.35`) certify zero-leak, human-intelligible pragmatic encryption.

---

## Theoretical & Bibliographic Notes

- **The Decrypto Multi-Agent ToM Benchmark**: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, ICML 2026 / `arXiv:2506.20664`) formalized Decrypto's adversarial RSA equations and open-sourced the 680-word keyword bank and Hungarian `EmbeddingBaseline` wrapped by `counterarc.plugins.decrypto`.
- **Inverse-RSA, Metaphor Asymmetry, & CoT Pragmatic Collapse**: Qiu et al. (*WavelengthEval*, `arXiv:2509.06952`) established generate-and-rerank Inverse-RSA gains for LLM speakers; Xu & Zhong (*CoMet*, `arXiv:2505.18218`) formalized forward-verification vs. backward-inversion metaphor asymmetry; Kou et al. (*"Entertain, then Cancel"*, `arXiv:2610.21204`) and Hayler, Lupu & Foerster (*ZSC among LLM Agents*, NeurIPS 2026 / `arXiv:2611.06409`) explained why extended CoT degrades pragmatic signaling while meta-learned scaffolds restore zero-shot coordination.
- **Anti-Cipher & Zero-Leak Auditing**: Motwani et al. (*CASE*, NeurIPS 2024 / `arXiv:2402.07510`), Mathew et al. (`arXiv:2410.03768`), Tailor (*Audit the Whisper*, `arXiv:2510.04303`), and Candussio et al. (*"Don't Say It!"*, `arXiv:2607.00601`) motivate `DecryptoDraftSanitizer` and two-tier `FrozenListenerGate` KL verification (see [`sota_summary.md`](sota_summary.md) and [`sota_comparison.md`](sota_comparison.md)).

---

## Exercises

1. **Seat-Weighted `U_norm` vs. Match-Balanced `MB_WR` & Counter Arithmetic**: Inspect [`evolve_gepa_a0_v22/result.json`](../../../runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/result.json) (`12` paired `T = 8` deals = `24` matches = `36` candidate seat-games): `Encryptor_WR = 8.33%` (`1/12` matches = `2/24` seat-games), `Interceptor_WR = 100.0%` (`12/12` matches = `12/12` seat-games), `hints_transmitted = 73`, `decoder_hits = 63`, and `times_intercepted = 17`.
   - *(a)* Verify that `MB_WR = 54.17%` while seat-weighted `U_norm = (2 + 12) / 36 = 14 / 36 = 0.3889` (vs. `A0`'s `11 / 36 = 0.3056` when `A0` lost 1 Interceptor match).
   - *(b)* Why does `candidate_by_faction["encryptor"].counters` report `rounds_played = 146` and `miscommunications = 20` when exactly `73 - 63 = 10` rounds were missed by Bob?
2. **Deriving the Shrinking-Pool Multi-Class Brier Baseline**: At Round 1, $`K_0 = 24`$ 3-digit codes are legal; by Round 9 of an `extended_10t` endurance game (`turn = 8`), $`K_8 = 16`$ codes remain.
   - *(a)* Compute $`\text{Code\_Brier}_{\text{unif}}(K) = \frac{K - 1}{2K}`$ on Round 1 ($`K = 24`$) versus Round 9 ($`K = 16`$).
   - *(b)* Suppose on Round 9 Eve narrows the 16 legal codes to **2 equally likely candidates** (one of which is $`c^{\star}`$, assigning $`\hat{p} = 0.50`$ to each). Compute Eve's exact `Code_Brier` (`0.2500`) and compare it against `GEPA Champ`'s empirical `Int_Brier = 0.2670` against `A0`.
3. **Quantifying the *Entertain, then Cancel* vs. Inverse-RSA Survival Gap**: Using the stationary 8-round binomial survival approximation $`S(p_{\text{Bob}}, s_{\text{Eve}}) = B(8, p_{\text{Bob}}) \times B(8, s_{\text{Eve}})`$ where $`B(8, q) = q^8 + 8 q^7 (1 - q)`$ is the probability of at most 1 strike in 8 rounds:
   - *(a)* Compute $`S(p_{\text{Bob}}, s_{\text{Eve}})`$ on canonical `T = 8` for `Gen0 (low CoT, N=1)` ($`p = 1.000, s = 0.385`$), `Gen0 (none, N=1)` ($`p = 1.000, s = 0.529`$), `Gen0 (none, N=3)` ($`p = 0.966, s = 0.644`$), and `GEPA Champ (none, N=2)` ($`p = 0.863, s = 0.767`$).
   - *(b)* Show why lifting `Stealth_Rate` from `38.5%` (`low` CoT) $`\to`$ `64.4%` (`N = 3` Inverse-RSA) $`\to`$ `76.7%` (`GEPA Champ`) multiplies stationary 8-round binomial survival probability by **$`43.1\times`$** (from `0.67%` $`\to`$ `15.59%` $`\to`$ `28.69%`, directional ceiling above the empirical non-stationary `0.0%` $`\to`$ `8.3%` `T = 8` survival rate as Eve's note sheet ratchets harder in later rounds)!

---

## Implementation & Artifact Pointers

- Decrypto `EpisodeEnv`, 768-dim embedder binding, `SpeechPreviewEnv` appraisal, advisory credal code guesses, and `Stealth_Rate` Pareto objective: [`src/counterarc/plugins/decrypto/env.py`](../../../src/counterarc/plugins/decrypto/env.py), [`src/counterarc/plugins/decrypto/epistemics.py`](../../../src/counterarc/plugins/decrypto/epistemics.py), [`src/counterarc/plugins/decrypto/appraisal.py`](../../../src/counterarc/plugins/decrypto/appraisal.py), [`src/counterarc/plugins/decrypto/package.py`](../../../src/counterarc/plugins/decrypto/package.py), [`src/counterarc/plugins/decrypto/naive.py`](../../../src/counterarc/plugins/decrypto/naive.py)
- Two-compartment `private_plan` envelope, `advisory` credal `[lo, hi]` selector, and Best-of-$`N`$ trigram-regularized speech pipeline: [`src/counterarc/runtime/selector.py`](../../../src/counterarc/runtime/selector.py), [`src/counterarc/runtime/speech.py`](../../../src/counterarc/runtime/speech.py), [`src/counterarc/runtime/tom/tracker.py`](../../../src/counterarc/runtime/tom/tracker.py)
- Gated `v2.2` `holdout16` (`sealed_report`) artifacts & report: [`runs/v2_live/decrypto/report.md`](../../../runs/v2_live/decrypto/report.md), [`decrypto_gen0_holdout16_a0.json`](../../../runs/v2_live/decrypto/decrypto_gen0_holdout16_a0.json), [`decrypto_gen0_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gen0_holdout16_naive.json), [`decrypto_gepa_champ_holdout16_a0.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_a0.json), [`decrypto_gepa_champ_holdout16_naive.json`](../../../runs/v2_live/decrypto/decrypto_gepa_champ_holdout16_naive.json)
- `v2.2` 6-slot `GEPA` evolution & canonical `T = 8` SOTA controls: [`runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/`](../../../runs/v2_live/decrypto/evolutions/evolve_gepa_a0_v22/result.json), [`runs/v2_live/decrypto/ablations/`](../../../runs/v2_live/decrypto/ablations/)
- Published 19-paper Decrypto SOTA synthesis & head-to-head comparison: [`docs/benchmarks/decrypto/sota_summary.md`](sota_summary.md), [`docs/benchmarks/decrypto/sota_comparison.md`](sota_comparison.md)

---

**Previous**: [Chapter 11 — Understanding the Avalon Benchmark: An Intuitive Guide to Metrics and Final Results](../avalon/ch11_avalon_benchmark_atlas_and_metrics.md) | **Next**: [Chapter 13 — Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and v2.2 Results](../leduc/ch13_leduc_benchmark_atlas_and_metrics.md)
