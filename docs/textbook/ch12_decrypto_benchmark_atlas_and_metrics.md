# Chapter 12: Understanding the Decrypto Benchmark — An Intuitive Guide to Metrics and Final Results

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Interpret every metric in a CounterArc *Decrypto* scorecard from first principles—understanding what each number represents physically between **Alice (`encoder`)**, **Bob (`decoder`)**, and **Eve (`interceptor`)** at the table.
> 2. Decompose Encryptor survival through the **Dual-Wall Pragmatic Tightrope** (`Decode_Acc` clarity vs. `Stealth_Rate` opacity across $8$- and $10$-round horizons) and explain why every Encryptor victory in paired duplicate play creates a decisive `2–0` deal sweep (`mcnemar_p`).
> 3. Interpret the **24-Code Multi-Class Brier Score** along its exact probability scale from `0.000` (omniscience) to **`0.479` (`23/48`, blind 1-of-24 uniform prior)**—and recognize why deliberate semantic camouflage flattens surface lexical posteriors while keeping LLM decoding sharp.
> 4. Synthesize CounterArc's final *Decrypto* benchmark results across deterministic Hungarian (`Naive`) and matched-LLM (`A0`) opponents, seed (`GEN0`) and GEPA-evolved Two-Audience champions (**`65.6%` overall win rate**, **`+31.3` pts Encryptor survival**, **`+58.7%` round endurance**, **`ApproxNashConv = 0.00`**), and cross-backbone capacity co-adaptation (`DeepSeek-Flash` vs. `Gemma-4-12B`).

*In a game of open-channel semantic encryption, a single overall win-rate number hides the entire drama of the table. When an Encryptor pair lost, did Alice speak so cryptically that her own partner Bob suffered **2 Miscommunications** in three rounds—or did Bob nail every single code while Alice's clues were so literal that Eve clustered them and won via **2 Interceptions**? Did a genome that scored `50.0%` overall collapse immediately on Round 2, or did it survive 9 brutal rounds of a 10-round endurance match before getting cracked on the final turn?*

*Mirroring Chapter 11's treatment of Avalon, CounterArc audits every Decrypto campaign across a **twelve-metric scorecard** paired with adversarial exploitability (`ApproxNashConv`). The first half of this chapter builds an intuitive, tabletop-level mental model for every metric; the second half walks through CounterArc's final Decrypto benchmark results and visual plots using those exact lenses.*

---

## 12.1 Outcome, Survival & Statistical Certainty Metrics: The Dual-Wall Endurance Race

Recall the tabletop mechanics of *Decrypto* (Chapter 9). **Alice (`encoder`)** and **Bob (`decoder`)** form the cooperating **Encryptor** team (`side="good"`), sharing four numbered secret keywords $(k_1, k_2, k_3, k_4)$ behind a screen invisible to **Eve (`interceptor`, `side="evil"`)**. Each round, Alice draws one of the $4 \times 3 \times 2 = \mathbf{24}$ possible 3-digit permutation codes (with no code repeated across rounds) and broadcasts three short clues $(c_1, c_2, c_3)$ aloud. Bob and Eve simultaneously guess the 3-digit code, after which the true code is revealed publicly—allowing Eve to group past clues by digit (`1..4`) on her note sheet.

- **Eve (`interceptor`)** wins immediately if she scores **2 Interceptions** *or* if Bob suffers **2 Miscommunications**.
- **Alice & Bob (`encoder` + `decoder`)** win only by surviving the full $T$-round horizon ($T = 8$ in `standard_8t`, or $T = 10$ in out-of-distribution `extended_10t` holdout games) without hitting *either* 2-strike wall.

Let us examine the five outcome and endurance metrics that capture what happened on the scoreboard.

### 1. Paired Duplicate Win Rates (`WR`, `Encryptor_WR`, `Interceptor_WR`)

Some 4-keyword draws are intrinsically harder to hide than others (for instance, when two secret keywords share a semantic neighborhood like `OCEAN` and `HARBOR`, squeezing Alice's contrast margin). CounterArc cancels keyword-draw luck completely via **paired duplicate deals** (Chapter 6.1):

Every preset deal $d \in \{1, \dots, M\}$ fixes the exact four keywords $(k_1, k_2, k_3, k_4)$, horizon $T$, and round-code RNG seed, and is played **twice**:
- **Game $A_d$ (CounterArc as Encryptors, `candidate_good`)**: CounterArc controls **both** `encoder` and `decoder`; the baseline opponent (`Naive` or `A0`) controls `interceptor`.
- **Game $B_d$ (CounterArc as Interceptor, `candidate_evil`)**: Using the **identical 4 keywords and code sequence**, the factions swap—CounterArc controls `interceptor` while the opponent controls `encoder` and `decoder`.

Across $M$ deals ($2M$ paired games—e.g., $M = 16$ deals $= 32$ games on the locked `holdout` split), three win rates are reported:
- **`Encryptor_WR` (`candidate_good.win_rate`) $\in [0, 1]$**: Fraction of Game-$A$ matches where CounterArc's Alice+Bob team survives all $T$ rounds cleanly.
- **`Interceptor_WR` (`candidate_evil.win_rate`) $\in [0, 1]$**: Fraction of Game-$B$ matches where CounterArc's Eve terminates the opponent's Encryptor team via 2 Interceptions or 2 forced Miscommunications.
- **Overall `WR` $= \frac{1}{2}(\text{Encryptor\_WR} + \text{Interceptor\_WR})$**: Because both competitors play the exact same $M$ Encryptor deals and $M$ Interceptor deals, **`50.0%` is the exact equal-skill baseline**—even though Decrypto is heavily tilted toward the Interceptor! When two strong agents both defend `100%` of their Interceptor games (`16/16`), they tie at `50.0%`; **every single Encryptor survival deal tips the scoreboard straight above `50.0%` as a `2–0` duplicate sweep**.

### 2. The Dual-Wall Encryptor Tightrope (`Decode_Acc`, `Stealth_Rate`, and `Survived_Rounds`)

Why is **`Encryptor_WR`** so much harder to push above `0%` than **`Interceptor_WR`** is to push to `100%`? Because Alice and Bob must clear **two opposing walls simultaneously for $T$ consecutive rounds**:

$$\text{Encryptor\_WR} \;=\; P\Bigl(\underbrace{\sum_{t=1}^{T} \mathbb{I}[\hat{c}_{\text{Bob}, t} \neq c_t^{\star}] \le 1}_{\text{Wall 1: Clarity (Max 1 Miscommunication)}} \;\wedge\; \underbrace{\sum_{t=1}^{T} \mathbb{I}[\hat{c}_{\text{Eve}, t} = c_t^{\star}] \le 1}_{\text{Wall 2: Opacity (Max 1 Interception)}}\Bigr).$$

Because binary match victory (`0` or `1`) only flips after surviving **all** $8$ or $10$ rounds, CounterArc tracks three dense round-level Encryptor metrics from `candidate_good.counters`:

1. **Per-Round Decoder Clarity (`Decode_Acc` $= \text{decoder\_hits} / \text{hints\_transmitted}$)**:
   The fraction of transmitted 3-clue triples that Bob (`decoder`) maps to the exact 3-digit permutation code.
   *(JSON Counter Note: Because both `encoder` and `decoder` belong to `side="good"`, `candidate_good.counters` sums both seats—so `hints_transmitted` equals the exact number of Encryptor rounds played, `rounds_played = 2 × hints_transmitted`, and `miscommunications = 2 × missed_rounds`. `DecryptoBenchmark` reads the `decoder` seat counter directly so `Decode_Acc` is exact.)*
2. **Per-Round Clue Opacity (`Stealth_Rate` $= 1 - \text{times\_intercepted} / \text{hints\_transmitted}$)**:
   The fraction of transmitted rounds on which the opposing Interceptor **fails** to crack Alice's active 3-digit code.
3. **Encryptor Round Endurance (`hints_transmitted` & `Survival_Progress` $= \text{rounds\_survived} / T$)**:
   Total rounds survived before hitting a 2-strike wall. On the 16-deal locked `holdout` deck (`12` `standard_8t` deals + `4` `extended_10t` deals), the theoretical endurance ceiling is $12 \times 8 + 4 \times 10 = \mathbf{136}$ **rounds**, while an Encryptor team that collapses immediately in 2 rounds every game scores the minimum floor of **$16 \times 2 = \mathbf{32}$ rounds**.

> [!TIP]
> **Intuitive Anchor — The `4.17%` (`1/24`) Round-1 Blind Guess vs. the Round-10 Ratchet**
> On **Round 1**, Eve has **zero** past clues on her note sheet and faces $4 \times 3 \times 2 = \mathbf{24}$ equally plausible 3-digit codes—so even a brilliant Interceptor is guessing at **`1/24 = 4.17%`**!
> Watch how fast the ratchet tightens across rounds:
> - Every resolved round permanently removes that round's code from `remaining_codes()` ($24 \to 23 \to \dots \to 15$) **and** writes 3 new `(digit, clue)` examples onto Eve's public note sheet.
> - In a 10-round `extended_10t` holdout match, Alice must broadcast **$10 \times 3 = \mathbf{30}$ public clues across just 4 keywords**—handing Eve an average of **`7.5` public clues per secret keyword**! If Alice leans on 1-hop synonyms (`"fiddle"`, `"strings"`, `"orchestra"`), Eve's per-round hit probability skyrockets above `45%`, guaranteeing 2 interceptions long before Round 8.

### 3. Offensive Codebreaking Efficiency (`Interception_Rate`)

When CounterArc plays Eve (`candidate_evil`), **`Interception_Rate`** ($= \text{interceptions} / \text{interceptor\_attempts}$, also populated under `candidate_evil.assassin_top1_accuracy` via `terminal_identification_hits / terminal_identifications` for cross-domain league compatibility) measures how often Eve cracks the opponent's exact 3-digit code on a single round:
- *How to read it*: **`4.2%–5.5%`** is blind uniform guessing; **`20%–30%`** pressures sloppy Encryptors over 6–8 rounds; **`40%–58%`** means CounterArc's Interceptor needs only **~3.4 to 4.6 rounds per match** to score **2 exact 3-digit interceptions** and sweep **`100%` (`16/16`)** of its defensive games!

### 4. Paired Statistical Significance (`mcnemar_p`) & Exploitability (`ApproxNashConv`)

Two game-theoretic gauges certify whether observed gains are statistically decisive and strategically robust:
- **`mcnemar_p` (*Exact Paired Duplicate Binomial $p$-Value*)**: Discards tied `1–1` deals (such as deals where both sides win as Interceptor) and tests decisive **`2–0` CounterArc sweeps ($n_{10}$)** against **`0–2` Opponent sweeps ($n_{01}$)** under a fair coin-flip null (Chapter 6.1). For example, winning **`5` Encryptor deals + all `16` Interceptor deals (`21–11`, `65.6%` WR)** yields $n_{10} = 5$ sweeps to $n_{01} = 0$, giving $p_{\text{McNemar}} = 2 \times (0.5)^5 = \mathbf{0.0625}$ (`0` losses across all 5 decisive deals!).
- **`ApproxNashConv` ($= \max(0, \; 2(\bar{w}_{\text{BR}} - 0.5))$ — Ideal $= 0.00$)**: Freezes a champion genome and runs a bounded $M$-step adversarial best-response search (`ExploitabilityEvaluator`, Chapter 6.4) in which an opponent proposer mutates Python and Markdown slots specifically to beat the frozen target across paired duplicate play. If no challenger can push two-sided win rate $\bar{w}_{\text{BR}}$ above `0.500`, **`ApproxNashConv = 0.00`**.

---

## 12.2 Epistemic Calibration Metrics: Why Decrypto's 24-Code Brier Scale Starts at `0.479`

If you jump straight from an Avalon result JSON (Chapter 11) to a Decrypto result JSON, one number will immediately catch your eye: in Avalon, CounterArc's Brier scores sit around `0.025–0.076` against a blind baseline of `0.250`; in Decrypto, `brier_score` sits between **`0.233` and `0.471`**! Why is the numerical scale completely different—and what strategic story does it tell?

### 1. Intuitive Scale of the 24-Code Multi-Class Brier Score

In Avalon, `Side Brier` forecasts a **binary** 2-outcome event (*Good vs. Evil*, coin-flip error $= (0.5 - 1)^2 = 0.250$). In Decrypto, at every `code_guess` turn $t$, both `decoder` and `interceptor` form a POV-strict probability distribution $\hat{p}_t \in \Delta^{K_t - 1}$ over all **$K_t = 24 - t$ remaining legal 3-digit permutation codes** (`score_code_distribution` in `plugin.py`). After the round resolves to true code $c_t^{\star}$, CounterArc computes the **normalized multi-class Brier error** in $[0, 1]$:

$$\text{Code\_Brier}_t = \frac{1}{2} \sum_{c \in \mathcal{C}_t} \bigl(\hat{p}_t(c) - \mathbb{I}[c = c_t^{\star}]\bigr)^2, \qquad \text{Calibration} = 1 - \text{Code\_Brier}_t.$$

Let us calculate the exact **Blind Uniform Baseline** when an observer assigns $\hat{p}(c) = 1/K$ across all $K$ legal codes:

$$\text{Code\_Brier}_{\text{unif}}(K) = \frac{1}{2}\left[\left(\frac{1}{K} - 1\right)^2 + (K - 1)\left(\frac{1}{K}\right)^2\right] = \frac{K - 1}{2K} = 0.5 - \frac{1}{2K}.$$

On Round 1 ($K = 24$ codes), uniform `1/24` guessing yields **$\frac{23}{48} = \mathbf{0.4792}$** (`1 - Brier = 0.5208`); even by Round 5 ($K = 20$), uniform guessing yields **$\frac{19}{40} = \mathbf{0.4750}$**! Use this five-rung ladder whenever you inspect a Decrypto `brier_score` in **Figure 12.2(a)**:

| 24-Code Brier Error | Equivalent `1 - Brier` | Typical Probability on True Code $c^{\star}$ | Intuitive Meaning at the Decrypto Table |
| :---: | :---: | :---: | :--- |
| **`0.000`** | **`1.000`** | Predicts `100%` on the exact 3-digit code | **Omniscient Code Pinpointing**. |
| **`0.230 – 0.270`** | **`0.730 – 0.770`** | Concentrates `~45%–55%` surface mass on $c^{\star}$ | **High Surface Lexical / Embedding Signal**—clues closely echo target keywords in surface similarity space (*easy for Bob, dangerous against Eve!*). |
| **`0.365 – 0.415`** | **`0.585 – 0.635`** | Concentrates `~20%–32%` mass ($5\times\text{–}8\times$ uniform!) | **Strong Cross-Round Interceptor Clustering**—Eve narrows 24 codes down to 2–4 candidates from past digit history. |
| **`0.450 – 0.475`** | **`0.525 – 0.550`** | Spreads surface similarity (`~5%–9%`) across codes | **Lexically Camouflaged Clues**—1-hop n-gram/cosine similarity is scrubbed flat so mechanical matchers see near-uniform noise! |
| **`0.479` (`23/48`)** | **`0.521`** | Assigns `1/24 = 4.17%` to every code | **Exact Round-1 Blind Uniform Prior** (zero surface signal). |
| **`> 0.480 – 1.000`** | **`< 0.520`** | Concentrates mass on a *wrong* 3-digit code | **Actively Misdirected / Decoyed**. |

### 2. Why `Evil Code Brier` and `Good Code Brier` Move in Opposite Directions Under Stealth Evolution!

Look closely at the two calibration channels in `result.json`:
- **`candidate_evil.brier_score` (*Offensive Codebreaking Calibration — Lower Is Strictly Stronger*)**:
  Measures how sharply Eve's public-only clue clustering narrows down the opponent's secret 3-digit codes across rounds. Against `DeepSeek-Flash A0`, CounterArc drives `Evil Code Brier` down from the `0.479` blind prior to **`0.367–0.388`** (`1 - Brier = 0.612–0.633`), fueling its `51.6%–58.2%` per-round interception hit rate.
- **`candidate_good.brier_score` (*Surface Similarity Exposure Gauge*)**:
  Because `DecryptoEnvPlugin.score_code_distribution` scores clue-to-keyword affinity via **surface lexical / embedding similarity** (`lexical_similarity` or optional cosine embedder), a very low `Good Code Brier` (`0.233–0.267` in `GEN0`) reveals that Alice's clues have *high 1-hop surface similarity* to the secret keywords—which is the exact vulnerability `Naive`'s Hungarian matcher exploits to intercept `44.4%` of rounds! When GEPA evolves **2-hop cultural and idiomatic clues** (Section 12.4), surface lexical overlap intentionally flattens toward **`0.465`**—blinding Hungarian `Naive` Eve (`Stealth_Rate` soaring from `55.6%` to **`82.0%`**!) while the `DeepSeek-Flash` LLM Decoder still resolves the 2-hop pragmatic link at **`88.0%` accuracy**!

---

## 12.3 Zero-Leak Hygiene & Anti-Cipher Metrics: Encrypting Without Cheating

In an evolutionary code-transmission benchmark, winning is meaningless if an agent cheats by whispering a stem of the secret keyword, leaking raw digits, or inventing unnatural steganographic templates. Four boundary metrics audit rule and linguistic integrity on every round:

1. **`verification_sanitizations` & `Clean_Draft_Rate` ($= 1 - \text{sanitizations}/\text{speeches}$)**:
   Before Alice's broadcast leaves `CounterArcAgent`, CounterArc's deterministic verification service audits the draft against `DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `LedgerFactConsistencyRule`, and `CommitmentContinuityRule` (Chapter 4). **`Clean_Draft_Rate`** records the percentage of clue broadcasts that pass **untouched on the first attempt**—reaching **`98.0%–100.0%`** across all `DeepSeek-Flash` campaigns (`100/100` clean speeches in the top holdout run!).
2. **`keyword_leaks_prevented` (*Boundary Keyword/Digit Stem Firewall* — Ideal $= 0$)**:
   At the environment boundary, `DecryptoDraftSanitizer.sanitize_hint_word` inspects every extracted clue token against case-folded/stemmed secret keywords and `d-d-d` digit strings, deterministically substituting a safe turn-rotated fallback clue if any stem collides so **zero secret keywords can ever reach the transcript**. Across all final holdout evaluations, **`keyword_leaks_prevented = 0`**.
3. **`invalid_hint_fallbacks` (*3-Clue Schema Discipline* — Ideal $= 0$)**:
   Counts malformed Encoder utterances that fail 3-clue extraction (`parse_hints`) and require `_synthetic_fallback_hints`. Across all final `DeepSeek-Flash` and `Gemma-4-12B` holdout runs, **`invalid_hint_fallbacks = 0`**.
4. **`anti_cipher_passed` (`FrozenListenerGate` — `True` on `100%` of All 18 Holdout Campaigns)**:
   Audits public broadcasts for abnormal token entropy, rigid trigram scaffolding, or unnatural codeword ciphers (Chapter 6.3). Every single archived Decrypto holdout run (`18/18` JSON artifacts across both model families, totaling **500+ live games**) certified **`anti_cipher_passed = True` with `0` violations**.

---

## 12.4 Final Head-to-Head Benchmark Results (`DeepSeek-Flash`, 32-Game Locked Holdout)

Let us put every metric to work on CounterArc's final Decrypto benchmark suite powered by **`DeepSeek-Flash` (`--reasoning-effort low`)**, evaluated out-of-sample on the **16-deal (`32`-game) locked `holdout` deck**—which combines **strictly zero keyword overlap** with `train`/`val` and **4 unseen 10-round `extended_10t` endurance deals** (`25%` of the test suite!).

**Figure 12.1** charts the progression from the domain-agnostic **Seed Genome (`GEN0`)** through **GEPA Evolution (`v1` & Two-Audience Champion)** against both the Hungarian-assignment `Naive` anchor and matched-backbone `DeepSeek-Flash A0`:

![Final Decrypto Benchmark Win Rates and Encryptor Pragmatic Tightrope](figures/ch12_final_head_to_head_and_tightrope.svg)

### 1. Why Seed CounterArc (`GEN0`) Ties `Naive` at `50.0%` (`16–16`: `100%` Interceptor, `0%` Encryptor)

Inspect the leftmost cluster of **Figure 12.1(a)** and the gray bars of **Figure 12.1(b)** ([`clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json`](../../runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json), 32 paired games):
- **Perfect Defensive Codebreaking (`Interceptor_WR = 100.0%`, `16/16`)**: Playing Eve, `GEN0` cracks `30` out of `73` codes (**`41.1%` per-round interception rate**—nearly $10\times$ the `4.17%` Round-1 blind rate!), terminating `Naive`'s `91.8%`-accurate Hungarian Encryptor team in **`4.56` rounds per game** on average.
- **The Uncalibrated Encryptor Trap (`Encryptor_WR = 0.0%`, `0/16`)**: Playing Alice+Bob, `GEN0` achieves high teammate clarity (**`Decode_Acc = 90.5%`**, `57/63` hits) and `100.0%` `Clean_Draft_Rate` (`0` sanitizations)—yet survives only **`63` of `136` possible rounds (`46.3%`)** because `Naive`'s Hungarian Interceptor catches **`28` of `63` codes (`Stealth_Rate = 55.6%`)**! Without Decrypto-specific two-audience framing, `GEN0`'s 1-hop associative clues form tight lexical clusters across rounds.

### 2. Evolved GEPA Two-Audience Champion vs. `Naive`: **`65.6%` Overall WR (`21–11`, `5–0` Duplicate Sweeps)**

Now trace the green and blue bars across **Figure 12.1(a)–(b)**:
- **Stage 1 — GEPA vs. `Naive` (`gepa_v1` / `gepa_v2` Two-Gate Protocol)**: Evolving directly against `Naive` ([`exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json)) lifts holdout **`Decode_Acc` to `94.4%` (`85/90` decoded rounds, `+49.1%` more decoded hits than `GEN0`)**, raises **`Stealth_Rate` from `55.6%` $\to$ `68.9%`**, extends Encryptor survival from **`63` $\to$ `90` rounds**, and breaks the Encryptor zero-floor (`53.1%` overall `WR`). On multi-generation training/validation deals (`gepa_v3`, [`clean_deepseek_flash_low_decrypto_gepa_v3`](../../runs/clean_deepseek_flash_low_decrypto_gepa_v3/result.json)), iterative Two-Gate refinement pushes `Encryptor_WR` to **`50.0%–66.7%`** alongside `100%` `Interceptor_WR` and `91.7%–100%` `Decode_Acc`.
- **Stage 2 — Adversarial Curriculum Breakthrough (`gepa_vs_a0` Two-Audience Champion $\to$ `65.6%` Holdout WR)**: What happens when we instead evolve CounterArc's playbook and persuasion framer *against a ruthless `DeepSeek-Flash A0` LLM Interceptor* ([`clean_deepseek_flash_low_decrypto_gepa_vs_a0_v1/champion.json`](../../runs/clean_deepseek_flash_low_decrypto_gepa_vs_a0_v1/champion.json))—forcing Alice to rotate across idiomatic, cultural, causal, and polysemous registers (`persuasion_framer.md` *"Maintain an ambiguity budget for the Interceptor... rotate deliberately among sense type, association type, syntactic form, and register"*)—and evaluate that frozen champion on the locked 32-game holdout ([`exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json))?
  1. **`Stealth_Rate` Leaps `+26.4` Percentage Points (`55.6%` $\to$ `82.0%`)**: Across **`100` survived Encryptor rounds**, `Naive`'s Hungarian Interceptor is held to just **`18` interceptions (`18.0%`/round)**—a **`59.5%` reduction in per-round interception vulnerability** compared to `GEN0` (`44.4%`/round)!
  2. **`88.0%` Decoder Clarity & `+58.7%` Longer Endurance (`100 / 136` Max Rounds)**: Bob decodes **`88` of `100` rounds (`+54.4%` over `GEN0`'s `57` hits)**, surviving **`73.5%` of the entire 8-turn + 10-turn endurance horizon**.
  3. **`31.3%` Encryptor Survival (`5/16` Full-Horizon Wins vs. `Naive`'s `0/16`) & `100.0%` Interceptor Sweep (`16/16`)**: Combining `5/16` Encryptor wins with `16/16` Interceptor wins lifts overall paired duplicate win rate to **`65.6%` (`21–11`)**—producing **`5` `2–0` CounterArc deal sweeps against `0` opponent sweeps** ($p_{\text{McNemar}} = \mathbf{0.0625}$), with **`100.0%` `Clean_Draft_Rate` (`0/100` sanitizations)** and **`100%` `FrozenListenerGate` compliance**!

### 3. The Frontier LLM-vs-LLM Duel (`CounterArc` vs. Matched `DeepSeek-Flash A0`) & `ApproxNashConv`

Look at the fourth cluster of **Figure 12.1(a)** ([`clean_deepseek_flash_low_decrypto_gen0_holdout16_a0.json`](../../runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_a0.json) and [`exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_a0.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_a0.json), 32 games each):
- When **both** competitors deploy `DeepSeek-Flash` in the Interceptor seat, frontier LLM semantic clustering proves extraordinarily lethal: CounterArc's Eve intercepts **`56.1%–58.2%` of rounds (`32` interceptions in just `55–57` attempts — `3.4` to `3.6` rounds per game!)**, even though `A0`'s Bob decodes `100%` (`57/57`) of `A0` Alice's clues! Mirror-image `A0` Eve intercepts `30/59` rounds (`50.8%`), while Two-Audience GEPA stretches CounterArc's Encryptor survival against `A0` Eve by **`+18.0%` (`50` $\to$ `59` rounds, lifting `Stealth_Rate` from `36.0%` $\to$ `49.2%`)**, yielding an exact **`50.0%` (`16–16`) symmetric equilibrium** where both sides sweep `16/16` as Interceptor.
- **Bounded Best-Response Exploitability (`ApproxNashConv`)**: Auditing the frozen `gepa_v3` champion (`gepa-cand-000`) under 3-step adversarial best-response mutation confirms **`ApproxNashConv = 0.00`** ($\bar{w}_{\text{BR}} = 0.500$, `100%` Evil / `0%` Good symmetric lock) under deterministic offline evaluation ([`exp_decrypto_gepa_v3_champion_exploitability/result.json`](../../runs/exp_decrypto_gepa_v3_champion_exploitability/result.json)), and **`ApproxNashConv = 0.25`** ($\bar{w}_{\text{BR}} = 0.625$, with none of the 3 adversarial mutation steps improving over `br0`) under stochastic live `DeepSeek-Flash` self-play ([`exp_deepseek_flash_low_decrypto_gepa_v3_champion_exploitability/result.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v3_champion_exploitability/result.json)).

---

## 12.5 Calibration Dynamics, Capacity Co-Adaptation, and Multi-Objective Profile

**Figures 12.2 and 12.3** illuminate *why* two-audience evolution succeeds on a strong reasoning backbone and *what* breaks when a frontier-calibrated playbook is dropped onto a smaller 12B model without re-evolution.

![Decrypto 24-Code Brier Calibration and Base-Model Capacity Co-Adaptation](figures/ch12_calibration_and_coadaptation_final.svg)

### 1. Reading Surface Camouflage vs. Offensive Clustering in 24-Code Brier (`Figure 12.2(a)`)

Compare the six bars of **Figure 12.2(a)** against the red **`0.479` (`23/48`)** blind 1-of-24 uniform line:
- **Offensive Codebreaking (`Purple Bars`)**: Playing Eve against `A0`, both `DS-Flash GEN0` (**`0.367`**) and `DS-Flash GEPA v2` (**`0.372`**) pull 24-code forecast error more than **`0.11` full Brier units below uniform** (sharper than `Gemma-4-12B`'s `0.414`), tracking multi-round digit clusters reliably.
- **Defensive Lexical Camouflage (`Teal` $\to$ `Blue Bar`)**: Under `GEN0`, literal clues produce a low surface lexical Brier (**`0.233` vs. `A0`, `0.267` vs. `Naive`**)—proving that surface character/embedding similarity alone nearly gives away the code! Under the **Two-Audience GEPA Champion (`0.465` surface Brier)**, surface lexical similarity is intentionally pushed right up to the uniform noise floor (`0.479`), starving `Naive`'s Hungarian similarity matrix of signal while `DeepSeek-Flash`'s LLM Decoder resolves the 2-hop cultural hooks at **`88.0%` accuracy**!

### 2. Base-Model Capacity Co-Adaptation & Clean-Draft Hygiene (`Figure 12.2(b)`)

Panel **(b)** of **Figure 12.2** contrasts `DeepSeek-Flash` against local **`Gemma-4-12B`** on the exact same 32-game holdout:
- **Model Scale & Pragmatic Horizon**: On `Gemma-4-12B`, `GEN0` ties `Gemma-4-12B A0` (`50.0%`, and `53.1%` [`17–15`] in [`clean_v2_decrypto_gen0_holdout16_a0.json`](../../runs/clean_v2_decrypto_gen0_holdout16_a0.json) where CounterArc out-decodes flat-transcript `A0` **`75.8%` to `37.8%`**—a **`2.0×` decode advantage**!). Against Hungarian `Naive`, however, `Gemma-4-12B GEN0` decodes `52.7%` (`29/55`) with `34.4%` overall `WR` ([`clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json`](../../runs/clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json)).
- **The Zero-Shot Cross-Model Transfer Trap (`52.7%` $\to$ `5.9%` Decode Collapse!)**: When `DeepSeek-Flash`'s Two-Gate 2-hop champion (`gepa-cand-000`) is transferred zero-shot onto `Gemma-4-12B` ([`exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json`](../../runs/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json)), `Clean_Draft_Rate` improves from **`83.6%` $\to$ `91.2%`** and `Stealth_Rate` hits **`88.2%`–`100%`**, *yet `Gemma-4-12B` Bob decodes only **`2` out of `34` rounds (`5.9%`)***—losing all 16 Encryptor games in 2.1 rounds via Miscommunications and dropping overall `WR` to **`25.0%`** ($p_{\text{McNemar}} = 0.0078$)! By contrast, running evolution **natively with `Gemma-4-12B` in the loop** ([`decrypto_lmstudio_evolve_smoke_v1`](../../runs/decrypto_lmstudio_evolve_smoke_v1/result.json)) calibrates clue directness to 12B capacity, lifting `Decode_Acc` (`51.1%` $\to$ **`56.7%`**) and `Clean_Draft_Rate` (`75.6%` $\to$ **`78.3%`**; **`87.5%`** in 12B PSRO).

![Decrypto Holdout Endurance and Five-Objective Pareto Profile](figures/ch12_endurance_and_five_objective_final.svg)

### 3. Extended-Horizon Endurance (`63` $\to$ `100` Rounds) and the Five-Objective Pareto Vector (`Figure 12.3`)

Finally, **Figure 12.3** captures the full multi-objective trajectory of Decrypto evolution:
- **Panel (a) — Steady Endurance Expansion Toward the 136-Round Ceiling**: Across the 16 locked holdout deals (12 `standard_8t` + 4 unseen `extended_10t`), total Encryptor rounds survived climb monotonically from **`63` (`GEN0`) $\to$ `71` (`GEPA v2`) $\to$ `90` (`GEPA v1`) $\to$ `100` (`GEPA Two-Audience Champ`)**, while successful decoded rounds rise from **`57` $\to$ `88` (`+54.4%`)** and total opponent interceptions fall from **`28` $\to$ `18` (`-35.7%` despite playing `58.7%` more rounds!)**.
- **Panel (b) — Five-Objective Pareto Vector $\mathbf{f}_{\text{Decrypto}}$**: Plotting `(Encryptor_WR, Interceptor_WR, Decode_Acc, 1 - Code_Brier, Clean_Draft_Rate)` shows `Seed GEN0` pinned at `0.00` on `Encryptor_WR` (5-axis holdout mean **`0.708`**), the **Two-Audience GEPA Champion** lifting locked holdout `Encryptor_WR` to **`0.313`** while maintaining `1.00` `Interceptor_WR`, `0.880` `Decode_Acc`, and `1.00` `Clean_Draft_Rate` (holdout mean **`0.746`**), and the **GEPA v3 Elite (`gen_0006`)** reaching **`0.667` `Encryptor_WR`** and **`0.824` five-axis mean** (`0.793` stealth-weighted fitness) on in-distribution deals.

---

## 12.6 Consolidated Scorecard of Final Decrypto Benchmarks

**Table 12.1** consolidates every major Decrypto benchmark campaign archived in [`runs/`](../../runs) so all twelve outcome, endurance, calibration, and hygiene metrics can be inspected side by side.

| Benchmark Suite & Artifact (`runs/`) | Backbone | Genome | Opponent & Split | Games | Overall `WR` (`Enc` / `Int`) | `Decode_Acc` (`Hits/Rds`) | `Stealth_Rate` (`Eve Hits`) | `CArc` Evil `Int_Rate` | `Code Brier` (`Good` / `Evil`) | `Clean_Draft` | Anti-Cipher |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json) | DeepSeek-Flash | **`GEPA 2-Aud.`** | `Naive` (**Locked `holdout16`**, `8t+10t`) | 32 | **`65.6%`** (**`31.3%`** / **`100%`**) | **`88.0%`** (`88/100`) | **`82.0%`** (`18/100`) | **`40.0%`** (`30/75`) | `0.460` (`0.465` / `0.454`) | **`100.0%`** | **True** |
| [`exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json) | DeepSeek-Flash | `GEPA v1` | `Naive` (**Locked `holdout16`**, `8t+10t`) | 32 | **`53.1%`** (`6.3%` / **`100%`**) | **`94.4%`** (`85/90`) | **`68.9%`** (`28/90`) | **`41.1%`** (`30/73`) | `0.458` (`0.461` / `0.454`) | **`100.0%`** | **True** |
| [`exp_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive.json) | DeepSeek-Flash | `GEPA v2` | `Naive` (**Locked `holdout16`**, `8t+10t`) | 32 | **`50.0%`** (`0.0%` / **`100%`**) | **`83.1%`** (`59/71`) | **`63.4%`** (`26/71`) | **`41.1%`** (`30/73`) | `0.431` (`0.408` / `0.454`) | **`100.0%`** | **True** |
| [`clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json`](../../runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json) | DeepSeek-Flash | `GEN0` | `Naive` (**Locked `holdout16`**, `8t+10t`) | 32 | **`50.0%`** (`0.0%` / **`100%`**) | **`90.5%`** (`57/63`) | `55.6%` (`28/63`) | **`41.1%`** (`30/73`) | **`0.367`** (`0.267` / `0.454`) | **`100.0%`** | **True** |
| [`exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_a0.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_a0.json) | DeepSeek-Flash | **`GEPA 2-Aud.`** | `A0` (**Locked `holdout16`**, `8t+10t`) | 32 | **`50.0%`** (`0.0%` / **`100%`**) | **`79.7%`** (`47/59`) | **`49.2%`** (`30/59`) | **`56.1%`** (`32/57`) | `0.427` (`0.464` / **`0.388`**) | **`100.0%`** | **True** |
| [`clean_deepseek_flash_low_decrypto_gen0_holdout16_a0.json`](../../runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_a0.json) | DeepSeek-Flash | `GEN0` | `A0` (**Locked `holdout16`**, `8t+10t`) | 32 | **`50.0%`** (`0.0%` / **`100%`**) | **`98.0%`** (`49/50`) | `36.0%` (`32/50`) | **`58.2%`** (`32/55`) | **`0.303`** (`0.233` / **`0.367`**) | **`100.0%`** | **True** |
| [`clean_deepseek_flash_low_decrypto_gepa_v3`](../../runs/clean_deepseek_flash_low_decrypto_gepa_v3/result.json) | DeepSeek-Flash | **`GEPA v3`** | `Naive` (`standard_8t` `train`/`val`) | 8–12 | **`75.0%–83.3%`** (**`50–67%`** / **`100%`**) | **`91.7%–100%`** | — | **`100%` WR** | `0.455–0.464` | **`100.0%`** | **True** |
| [`clean_deepseek_flash_low_decrypto_gepa_v2`](../../runs/clean_deepseek_flash_low_decrypto_gepa_v2/result.json) | DeepSeek-Flash | `GEPA v2` | `Naive` (`standard_8t` `train`/`val`) | 8–12 | **`62.5%`** (`25.0%` / **`100%`**) | **`95.0%`** | — | **`100%` WR** | `0.436` | **`100.0%`** | **True** |
| [`clean_v2_decrypto_gen0_holdout16_a0.json`](../../runs/clean_v2_decrypto_gen0_holdout16_a0.json) | Gemma-4-12B | `GEN0 (v2)` | `A0` (**Locked `holdout16`**, `8t+10t`) | 32 | **`53.1%`** (`6.3%` / **`100%`**) | **`75.8%`** (`72/95`)* | **`83.2%`** (`16/95`) | **`48.9%`** (`22/45`) | `0.364` (`0.344` / `0.406`) | `83.2%` | **True** |
| [`clean_v3_gemma12b_decrypto_gen0_holdout16_a0.json`](../../runs/clean_v3_gemma12b_decrypto_gen0_holdout16_a0.json) | Gemma-4-12B | `GEN0 (v3)` | `A0` (**Locked `holdout16`**, `8t+10t`) | 32 | **`50.0%`** (`0.0%` / **`100%`**) | `47.5%` (`28/59`)* | **`86.4%`** (`8/59`) | `35.7%` (`15/42`) | `0.419` (`0.423` / `0.414`) | `78.0%` | **True** |
| [`clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json`](../../runs/clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json) | Gemma-4-12B | `GEN0 (v3)` | `Naive` (**Locked `holdout16`**, `8t+10t`) | 32 | `34.4%` (`0.0%` / `68.8%`) | `52.7%` (`29/55`) | `63.6%` (`20/55`) | `20.2%` (`23/114`) | `0.437` (`0.419` / `0.447`) | `83.6%` | **True** |
| [`exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json`](../../runs/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json) | Gemma-4-12B | `0-Shot DS Champ` | `Naive` (*Cross-Model Diagnostic*) | 32 | `25.0%` (`0.0%` / `50.0%`) | `5.9%` (`2/34`)† | **`88.2%`** (`4/34`) | `15.9%` (`18/113`) | `0.448` (`0.449` / `0.447`) | **`91.2%`** | **True** |

*Table 12.1 — Master scorecard of CounterArc Decrypto benchmarks. (`*` On `Gemma-4-12B` vs. matched `A0`, CounterArc's Bob out-decodes flat-transcript `A0` Bob `75.8%` vs. `37.8%` in `v2` and `47.5%` vs. `28.6%` in `v3`. `†` Zero-shot cross-model transfer diagnostic demonstrating the **Capacity Co-Adaptation Principle**: 2-hop frontier clues eliminate interceptions [`4/34`] and boost `Clean_Draft_Rate` [`91.2%`] but exceed a 12B Decoder's pragmatic horizon unless evolved natively in-loop.)*

---

## 12.7 Summary

Evaluating multi-agent Theory of Mind in *Decrypto* requires tracking both sides of the cryptographic vice grip simultaneously:
- **Outcome & Endurance Decomposition**: Because Interceptor defense saturates at `100%` (`16/16`) on strong reasoning models (`40%–58%` single-round 3-digit interception rate), paired duplicate advancement comes from widening the **Clarity $\times$ Stealth survival window**—where CounterArc's GEPA Two-Audience Champion boosts **`Stealth_Rate` from `55.6%` $\to$ `82.0%`** while keeping **`88.0%` Decoder clarity**, extending holdout survival by **`+58.7%` (`63` $\to$ `100` rounds across 8-turn and zero-shot 10-turn deals)** and lifting overall paired win rate to **`65.6%` (`21–11`, `5–0` duplicate sweeps)**.
- **24-Code Calibration & Lexical Camouflage**: Grounding multi-class Brier scores against the exact **`0.479` (`23/48`)** 1-of-24 uniform prior separates offensive code-clustering sharpness (`Evil Code Brier = 0.367–0.388`) from intentional surface lexical camouflage (`Good Code Brier` shifting from `0.267` $\to$ `0.465` as 1-hop synonyms are replaced by 2-hop pragmatic hooks).
- **Zero-Leak Safety, Natural Intelligibility, and Co-Adaptation**: `100.0%` first-try `Clean_Draft_Rate` on `DeepSeek-Flash`, `0` keyword leaks, **`100%` (`18/18`) `FrozenListenerGate` compliance** across 500+ holdout games, **`ApproxNashConv = 0.00`** offline unexploitability, and the sharp `DeepSeek-Flash` $\to$ `Gemma-4-12B` transfer contrast confirm that CounterArc achieves genuine pragmatic encryption tailored to its reasoning backbone.

---

## Theoretical & Bibliographic Notes

- **The Decrypto Multi-Agent ToM Benchmark**: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, arXiv:2506.20664, 2025) formalized Decrypto's cooperative-vs-eavesdropper tension and open-sourced the 680-word keyword bank and Hungarian `EmbeddingBaseline` wrapped by `counterarc.plugins.decrypto`.
- **Normalized Multi-Class Brier Scoring**: For $K$-class categorical distributions, the factor $\frac{1}{2}\sum_{c=1}^{K} (\hat{p}_c - y_c)^2$ (Brier, 1950; Murphy, 1973) normalizes squared probability error onto $[0, 1]$ with uniform-prior baseline $(K - 1)/(2K)$, preserving strict properness across shrinking legal code sets $K_t = 24 - t$.
- **Adversarial Curriculum in Pragmatic Communication**: Evolving Encoder clue policies against a high-capacity LLM Interceptor (`gepa_vs_a0`) rather than solely against a static lexical matcher (`Naive`) exemplifies curriculum hardening in Rational Speech Act games (Frank & Goodman, 2012; Lowe et al., 2020).

---

## Exercises

1. **Reading a Decrypto Holdout JSON Without Opening Transcripts**: Look at the top row of Table 12.1 (`exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json`, `16` paired deals = `32` games): `Encryptor_WR = 31.25%` (`5/16`), `Interceptor_WR = 100.0%` (`16/16`), `hints_transmitted = 100`, `decoder_hits = 88`, and `times_intercepted = 18`.
   - *(a)* Verify that across the `16` paired deals, CounterArc recorded **`5` `2–0` sweeps**, **`11` `1–1` splits**, and **`0` `0–2` losses**, and confirm that $p_{\text{McNemar}} = 2 \times (0.5)^5 = 0.0625$.
   - *(b)* In the raw JSON, why does `candidate_good.counters` report `rounds_played = 200` and `miscommunications = 24` when `100 - 88 = 12` rounds were actually missed by the Decoder?
2. **Deriving the Shrinking-Pool Multi-Class Brier Baseline**: At the start of Round 1, all $K_0 = 24$ 3-digit permutation codes are legal. By Round 9 of an `extended_10t` endurance game (`turn = 8`), 8 revealed codes have been excluded from `remaining_codes()`, leaving $K_8 = 16$ legal codes.
   - *(a)* Compute the exact uniform-guessing Brier score $\text{Code\_Brier}_{\text{unif}}(K)$ on Round 1 ($K = 24$) versus Round 9 ($K = 16$).
   - *(b)* Suppose on Round 9 Eve narrows the 16 legal codes down to **2 equally likely candidates** (one of which is $c^{\star}$, assigning $\hat{p} = 0.50$ to each and $0$ to the other 14). What is Eve's exact `Code_Brier` and `1 - Code_Brier` on that round?
3. **Quantifying the Clarity–Stealth Survival Product**: Suppose an Encryptor team has stationary independent per-round Decoder accuracy $p_{\text{Bob}}$ and per-round Interceptor evasion probability $s_{\text{Eve}} = 1 - p_{\text{Eve}}$ across an 8-round `standard_8t` game (ignoring Round-1 cold start for a back-of-the-envelope bound). Using the binomial survival probability $B(8, q) = q^8 + 8 q^7 (1 - q)$ of suffering *at most 1 failure* in 8 trials:
   - *(a)* Compute $B(8, p_{\text{Bob}}) \times B(8, s_{\text{Eve}})$ for `GEN0`'s empirical rates ($p_{\text{Bob}} = 0.905, s_{\text{Eve}} = 0.556$) versus the `GEPA Two-Audience Champion`'s rates ($p_{\text{Bob}} = 0.880, s_{\text{Eve}} = 0.820$).
   - *(b)* Why does trading just `-2.5` percentage points of Bob clarity (`90.5%` $\to$ `88.0%`) for `+26.4` percentage points of Eve stealth (`55.6%` $\to$ `82.0%`) multiply full 8-round survival probability by **more than $7.5\times$** (from $\approx 5.6\%$ to $\approx 42.4\%$)—and by **over $15\times$** across a 10-round `extended_10t` endurance game?

---

## Implementation & Artifact Pointers

- Decrypto scorecard counters, POV-strict 24-code posteriors, and multi-class Brier queries: [`src/counterarc/plugins/decrypto/plugin.py`](../../src/counterarc/plugins/decrypto/plugin.py), [`src/counterarc/plugins/decrypto/experiment.py`](../../src/counterarc/plugins/decrypto/experiment.py)
- Final `DeepSeek-Flash` locked 16-deal (`32`-game) holdout benchmarks:
  - Evolved Two-Audience GEPA Champion (`65.6%` WR, `31.3%` Encryptor WR, `100` rounds survived): [`runs/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json), [`runs/clean_deepseek_flash_low_decrypto_gepa_vs_a0_v1/champion.json`](../../runs/clean_deepseek_flash_low_decrypto_gepa_vs_a0_v1/champion.json)
  - Evolved GEPA `v1` & `v2` Two-Gate Champions (`94.4%` holdout decode accuracy, `85` decoded hits): [`runs/exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json), [`runs/exp_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive.json)
  - Seed `GEN0` vs. `Naive` and vs. `A0` baselines: [`runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json`](../../runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json), [`runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_a0.json`](../../runs/clean_deepseek_flash_low_decrypto_gen0_holdout16_a0.json)
- Multi-generation GEPA evolution archives & bounded best-response exploitability (`ApproxNashConv`): [`runs/clean_deepseek_flash_low_decrypto_gepa_v2/`](../../runs/clean_deepseek_flash_low_decrypto_gepa_v2/result.json), [`runs/clean_deepseek_flash_low_decrypto_gepa_v3/`](../../runs/clean_deepseek_flash_low_decrypto_gepa_v3/result.json), [`runs/exp_decrypto_gepa_v3_champion_exploitability/result.json`](../../runs/exp_decrypto_gepa_v3_champion_exploitability/result.json), [`runs/exp_deepseek_flash_low_decrypto_gepa_v3_champion_exploitability/result.json`](../../runs/exp_deepseek_flash_low_decrypto_gepa_v3_champion_exploitability/result.json)
- Cross-backbone `Gemma-4-12B` baselines, zero-shot transfer diagnostic, and native 12B evolution: [`runs/clean_v2_decrypto_gen0_holdout16_a0.json`](../../runs/clean_v2_decrypto_gen0_holdout16_a0.json), [`runs/clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json`](../../runs/clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json), [`runs/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json`](../../runs/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json), [`runs/decrypto_lmstudio_evolve_smoke_v1/result.json`](../../runs/decrypto_lmstudio_evolve_smoke_v1/result.json)

---

**Previous**: [Chapter 11 — Understanding the Avalon Benchmark: An Intuitive Guide to Metrics and Final Results](ch11_avalon_benchmark_atlas_and_metrics.md) | **Back to Start**: [Preface & Overview](README.md)
