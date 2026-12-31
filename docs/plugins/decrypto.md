# Decrypto Environment Plugin (`counterarc.plugins.decrypto`)

The **Decrypto** plugin ([`src/counterarc/plugins/decrypto/`](../../src/counterarc/plugins/decrypto/)) benchmarks **asymmetric semantic signaling under eavesdropping**: an `encoder` must broadcast 3 natural-language clues on a public channel (`clue_broadcast`) that allow their allied `decoder` (who shares 4 secret keywords) to identify the active 3-digit permutation code `X-Y-Z` without allowing the rival `interceptor` (who sees only the cumulative public history of past clues and revealed codes) to cluster the digits and intercept future codes.

---

## 1. Topology, Variants, & Disjoint 680-Word Splits

- **Adapter Class**: `DecryptoEnvPlugin` ([`decrypto/env.py`](../../src/counterarc/plugins/decrypto/env.py), [`decrypto/epistemics.py`](../../src/counterarc/plugins/decrypto/epistemics.py), [`decrypto/appraisal.py`](../../src/counterarc/plugins/decrypto/appraisal.py)), wrapping the instance-isolated `Decrypto` state machine ([`decrypto/engine.py`](../../src/counterarc/plugins/decrypto/engine.py), adapted from `facebookresearch/decrypto` under `CC-BY-NC-4.0` — non-commercial use only; see root [`NOTICE`](../../NOTICE)) and the official 680-word bank [`decrypto_words.txt`](../../src/counterarc/plugins/decrypto/decrypto_words.txt).
- **`GameTopology`**:
  - 3 seats: `SEAT_IDS = ("encoder", "decoder", "interceptor")`
  - `payoff_kind="team_zero_sum"`, `factions=("encryptor", "interceptor")` (`encoder` & `decoder` belong to `"encryptor"`; `interceptor` belongs to `"interceptor"`)
  - `utility_unit="win_share"`, `raw_utility_bounds=(0.0, 1.0)`, `baseline_utility=0.5`
  - Implements `EmbedderAwareEnv` (`bind_embedder`), `SpeechPreviewEnv` (`preview_speech_ops`), and `ActorStimulusEnv` (`actor_stimulus`).
- **Victory Rules**:
  - Each round draws an unseen 3-digit code from the $4 \times 3 \times 2 = 24$ non-repeating permutations `1-2-3 .. 4-3-2`.
  - **`interceptor` wins immediately** upon **2 Interceptions** (`interceptor` guesses `X-Y-Z`) **or 2 Miscommunications** (`decoder` misses `X-Y-Z`).
  - **`encryptor` wins** by surviving `max_turns` rounds without hitting either 2-strike limit.

### Variants & Strictly Disjoint Keyword Splits (`decrypto/presets.py`)
To prevent evolved prompts from memorizing specific keywords across splits, `build_split_decks` shuffles the 680-word bank once and partitions it into **three completely non-overlapping word pools** (**240 `train` words**, **120 `val` words**, **320 `holdout` words**):
- **`train` (8 deals)**: `8 x standard_8t` (`max_turns=8`, 32 unique keywords).
- **`val` (4 deals)**: `4 x standard_8t` (16 unique keywords).
- **`holdout` (16 deals)**: `12 x standard_8t` + `4 x extended_10t` (`max_turns=10`, 64 unique keywords).
- Additional variant: `short_4t` (`max_turns=4`).

---

## 2. Factored Style `ConstraintSpace` + Analytical $O(24)$ Code Posteriors

Enumerating $\binom{680}{4} \times 4!$ keyword tuples in an explicit table is intractable and unnecessary. Instead, Decrypto separates **player communication-style Theory of Mind** from **per-round code inference**:

1. **12-World Factored Style `ConstraintSpace` (`_seed_belief_spaces`)**:
   - Tracks the exact $3 \times 2 \times 2 = 12$-world Cartesian product over player tendencies:
     - `encoder`: `("encoder_direct", "encoder_balanced", "encoder_cryptic")`
     - `decoder`: `("decoder_literal", "decoder_associative")`
     - `interceptor`: `("interceptor_history", "interceptor_global")`
   - Auxiliary group spaces (`group_space_specs`): `group:encoder|decoder` (`kind="own"`, `role="ally_audience"`) and `group:interceptor` (`kind="projected"`, `role="adversary_observer"`).
2. **POV-Strict Semantic Similarity & Code Distribution (`score_code_distribution`)**:
   - Computes a $3 \times 4$ hint-to-slot similarity matrix `sim_matrix[clue_i, slot_j]` using bound neural cosine similarity (`CachedEmbedder`) or deterministic character 2/3-gram Jaccard + prefix/substring `lexical_similarity`.
   - **Strict POV Separation**:
     - `decoder` compares clues against `[keywords[slot], *public_hint_history[slot]]` (`base_temp=0.22`).
     - `interceptor` (and public exposure preview) compares clues **strictly against `public_hint_history[slot]`** (`base_temp=0.10`)—never accessing `keywords` or `current_code`!
   - Unrevealed digit slots (`NaN` history) are imputed with `np.nanmedian(sim_matrix)` so positive embedding baselines never penalize unseen slots.
   - Softmax temperature is modulated online by the seat's focal belief over `encoder` style (`temp = clamp(base_temp * (1.25 - 0.55 * p_direct + 0.35 * p_cryptic), 0.05, 0.50)`), yielding exact posteriors over `remaining_codes()`.

---

## 3. Two-Stage Round Loop, Signaling Previews, & Advisory Frontier

1. **Initial & Per-Round Private Observations**:
   - `secret_keywords` (`scope="group"`, `group_members=("encoder", "decoder")`) delivers the 4 keywords once at step 0.
   - `secret_code` (`scope="chain"`, `chain=("encoder",)`, `supersedes_kind="secret_code"`) delivers the active round's `X-Y-Z` exclusively to `encoder` (collapsed cleanly by `WorldMemoryAdapter` so old codes never clutter active turn context).
2. **Stage 1 — `hint_transmission` (`encoder` on `clue_broadcast`, `discourse_mode="signaling"`)**:
   - During Best-of-N speech drafting, `preview_speech_ops` parses candidate 3-clue drafts and evaluates both public interception probability (`pub_excess`) and—when `group_space_mode in {"own", "all"}`—team decode probability (`team_excess`, `margin_excess = max(0, team_excess - pub_excess)`), allowing `VerifiedSpeechPipeline` to favor clues with high ally clarity and low public clusterability!
3. **Stage 2 — `code_guess` (Simultaneous `decoder` & `interceptor` over `remaining_codes()`)**:
   - Each `"guess:X-Y-Z"` candidate uses **`CredalLeafSpec`** (`expected=1.0, lower=0.88, upper=1.0` on correct; `risk=0.60` on 1-strike match point else `0.35` on wrong) weighted by POV `prob`.
   - Sets **`frontier_enforcement="advisory"`**: all unseen legal codes remain selectable by the LLM when multi-hop semantic associations override surface n-gram/embedding similarity priors, while the planner's ranked credal guidance appears in the prompt.
   - Round resolution records multi-class Brier calibration over `remaining_codes()` for both `decoder` and `interceptor` and emits `ActionLikelihoodOp`s updating player style beliefs.

---

## 4. Opponents, Slot-Preserving Sanitizer, & Objectives

- **Built-in Opponents ([`decrypto/naive.py`](../../src/counterarc/plugins/decrypto/naive.py) & [`core/anchors.py`](../../src/counterarc/core/anchors.py))**:
  - `"naive"`: Adapted from FAIR's `EmbeddingBaseline`—Encoder samples 64 words maximizing `sim(word, target_kw) - 0.85 * max_other_sim`; Decoder and Interceptor solve global 1-to-1 clue-to-slot assignment via the Hungarian algorithm (`scipy.optimize.linear_sum_assignment(-sim_matrix)`).
  - `"a0"` (`FlatTranscriptLLMParticipant`), `"shallow"`, `"random"`, `"counterarc"`.
- **Slot-Preserving Clue Sanitizer (`DecryptoDraftSanitizer`)**:
  - Blocks all 4 `secret_keywords` (including morphological inflections `-s/-es/-ed/-ing`), explicit `X-Y-Z` / `XYZ` digit codes, and meta-phrases (`"secret keyword"`, `"my code is"`).
  - Rather than replacing an entire 3-clue broadcast when 1 clue leaks, `_try_repair_clue_trio` replaces **only the offending clue slot(s)** from `_FALLBACK_CLUE_BANK` while preserving the valid clues!
- **6 Pareto Objectives & Smooth Scalar Fitness (`decrypto/package.py`)**:
  - Objectives: `Encryptor_WR`, `Interceptor_WR`, `Decode_Acc`, `Stealth_Rate` (`1 - interceptions / hints`), `Calibration_1_minus_Brier`, `Clean_Draft_Rate`.
  - Smooth scalar fitness: `0.30 * Encryptor_WR + 0.25 * Interceptor_WR + 0.15 * (Decode_Acc * Stealth_Rate) + 0.10 * survival_progress + 0.10 * Calibration + 0.10 * Clean_Draft_Rate`.
