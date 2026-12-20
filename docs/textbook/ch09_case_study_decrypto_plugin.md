# Chapter 9: Case Study — The Decrypto Theory-of-Mind and Codebreaking Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how adding **Decrypto** validates CounterArc's hexagonal domain-generality across a structurally different game family (cooperative encryption vs. adversarial interception).
> 2. Trace how Decrypto's three seats (`encoder`, `decoder`, `interceptor`), four secret keywords, and two-phase round cycle map onto CounterArc's universal stage and visibility-scope protocols.
> 3. Articulate the **POV-strict Interceptor invariance** guarantee and explain why candidate metadata for the Interceptor must be mathematically invariant to hidden keywords and active round codes.
> 4. Describe how `DecryptoDraftSanitizer` enforces zero-leak keyword and code protection deterministically without invoking an LLM.
> 5. Contrast Decrypto's disjoint keyword splits, Hungarian-assignment (`Naive`) and flat-transcript (`A0`) anchors, and five-objective Pareto vector with Avalon's.

---

## 9.1 Validating Domain-Generality: From Social Deduction to Cooperative Encryption

A core architectural claim of CounterArc (Chapter 1) is that its runtime, belief tracker, speculative planner, verifier, PSRO league, epistemic critic, archive, and evolution backends contain **zero game-specific vocabulary**. Testing that claim requires a second environment plugin whose rules, victory conditions, and communication dynamics differ fundamentally from Avalon.

**Decrypto** (adapted from the official `facebookresearch/decrypto` Python engine and 680-word keyword bank by Lupu, Willi, and Foerster, 2025, *"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, arXiv:2506.20664) provides exactly such a test:

- **No hidden roles—hidden semantic state**: All three seats' roles are public (`encoder`, `decoder`, `interceptor`), while the hidden state consists of four numbered secret keywords $(k_1, k_2, k_3, k_4)$ shared by the encrypting team and a fresh 3-digit permutation code $(d_1, d_2, d_3) \in \{1, 2, 3, 4\}^3$ drawn each round.
- **Pragmatic Theory of Mind**: The Encoder must broadcast three 1–2 word clues that are *clear enough* for the Decoder (who knows the four keywords) to recover the 3-digit code, yet *obscure enough* that the Interceptor (who sees only the accumulated public clue history and past revealed codes) cannot cross-reference clues across rounds and intercept the code.
- **Asymmetric Win Conditions**:
  - The encrypting team (`side="good"`, comprising `encoder` and `decoder`) wins by surviving all $T$ rounds without suffering 2 Interceptions or 2 Miscommunications.
  - The opposing codebreaker (`side="evil"`, comprising `interceptor`) wins immediately upon achieving **2 Interceptions** (correctly guessing the round's 3-digit code) or forcing **2 Miscommunications** (the Decoder failing to guess its own team's code).

Because CounterArc's core layers operate strictly on `StageSpec`, `ActionCandidate`, `ObservationEvent`, `ConstraintSpace`, and `SeatMatchMetrics`, the entire Decrypto benchmark runs on the **exact same unmodified runtime, league, critic, archive, and optimizer stack** as Avalon.

---

## 9.2 Mapping Decrypto to Universal Scopes, Stages, and Belief Spaces

### 9.2.1 Participants, Factions, and Initial Epistemic Visibility

At step $0$ (`initial_observations`), `DecryptoEnvPlugin` establishes the asymmetric information partition using the same three universal visibility scopes from Chapter 1:

| Seat | Role | Faction (`side`) | Initial Visibility |
| :--- | :--- | :---: | :--- |
| **`encoder`** | Encoder (Alice) | `good` | Receives all 4 secret keywords via a **`scope="group"`** event (`group_members=("encoder", "decoder")`), plus the round's private 3-digit code via a **`scope="chain"`** event (`chain=("encoder",)`). |
| **`decoder`** | Decoder (Bob) | `good` | Shares the **`scope="group"`** secret-keyword event with `encoder`, but never observes the active round code prior to guessing. |
| **`interceptor`** | Interceptor (Eve) | `evil` | Receives **only `scope="public"`** match parameters—never observes the secret keywords or any active round code before the round resolves. |

### 9.2.2 Two-Phase Universal Stage Cycle

Each round of Decrypto alternates between two universal stages:

```mermaid
stateDiagram-v2
    [*] --> hint_transmission : Sequential (speech=True, actor=encoder)
    hint_transmission --> code_guess : Simultaneous (actors=decoder, interceptor)
    code_guess --> hint_transmission : Round resolved (< 2 interceptions, < 2 miscomms, turns left)
    code_guess --> [*] : 2 Interceptions or 2 Miscommunications (Interceptor wins)
    code_guess --> [*] : Survived max_turns (Encryptor team wins)
```

1. **`hint_transmission` (`sequential`, `speech=True`, actor `encoder`)**: The Encoder transmits three clues in code order through CounterArc's verified speech pipeline (Chapter 4). `DecryptoDraftSanitizer` is injected via `sanitizer_for(actor, stage)` so that neither the four secret keywords nor the raw 3-digit code can leak verbatim into the public channel.
2. **`code_guess` (`simultaneous`, actors `decoder` and `interceptor`)**: Both guessers simultaneously select an unseen 3-digit permutation from the remaining legal codes (out of the $4 \times 3 \times 2 = 24$ ordered 3-digit permutations). After both submit, the true code is revealed publicly (`scope="public"`), updating the shared clue-to-digit history for subsequent rounds.

### 9.2.3 Behavioral Style Belief Tracking

Because Decrypto seats have publicly known roles rather than hidden faction identities, `DecryptoEnvPlugin` instantiates `ConstraintSpace` over **behavioral style hypotheses** for each seat:
- `encoder`: `{encoder_direct, encoder_balanced, encoder_cryptic}`
- `decoder`: `{decoder_literal, decoder_associative}`
- `interceptor`: `{interceptor_history, interceptor_global}`

Every observed transmission and guess emits `ActionObservation` likelihoods over these style labels, enabling `HeterogeneousBeliefTracker` (Chapter 2) to track how cryptic or literal each counterpart is online while keeping `brier_role_calibration` well-defined across both environments.

---

## 9.3 POV-Strict Interceptor Invariance and Zero-Leak Sanitization

Two safety invariants are particularly critical in Decrypto and are enforced statically and dynamically by the plugin and test suite:

### 1. POV-Strict Interceptor Invariance
When `legal_actions("interceptor", stage)` constructs `ActionCandidate` objects—including heuristic scores, `outcome_branches`, and metadata—every field exposed to the Interceptor must depend **exclusively on the public clue history and past revealed codes**. Unit tests explicitly verify that altering the hidden keywords or the active round's secret code (while holding public history fixed) produces **bit-for-bit identical** candidate sets and observation payloads for `interceptor`.

### 2. Deterministic Zero-Leak Keyword and Code Sanitization (`DecryptoDraftSanitizer`)
An LLM playing `encoder` can inadvertently echo one of the four secret keywords (e.g., *"My clue for keyword 2 is..."*) or explicitly write out the round code (*"2-4-1"*). `DecryptoDraftSanitizer` enforces a non-neural, deterministic boundary before broadcast:
- Strips private-leak phrases (`"secret keyword"`, `"the secret code"`, `"my code is"`, etc.) and explicit `d-d-d` code patterns.
- Replaces any clue matching a forbidden secret keyword with a deterministic, turn-rotated safe word from an internal fallback clue bank.
- Renders repaired clues into varied, natural-language sentences (`render_safe_clues`) so that even fallback broadcasts remain intelligible under `FrozenListenerGate` (Chapter 6).

---

## 9.4 Experimental Hygiene: Disjoint Keyword Splits, Anchors, and Objectives

### 1. Disjoint Keyword Splits (`train`, `val`, `holdout`)
From the official 680-word `WORDLIST`, `Decrypto` partitions the vocabulary into **strictly disjoint keyword pools** before sampling 4-keyword episodes—guaranteeing zero keyword overlap across splits:

| Split | `standard_8t` (8 turns) | `extended_10t` (10 turns) | Purpose |
| :--- | :---: | :---: | :--- |
| **`train`** | 8 | 0 | Reflective evolution and PSRO training. |
| **`val`** | 4 | 0 | Model/backend selection and validation. |
| **`holdout`** | 12 | 4 | Locked final evaluation—including **unseen 10-turn extended horizon** games (`extended_10t`). |

(A `short_4t` 4-turn variant is also provided for fast smoke tests.)

### 2. External Baseline Anchors
Mirroring Avalon, Decrypto provides two self-contained external anchors:
- **`NaiveDecryptoOpponent` (`naive`)**: Adapts the Hungarian-assignment (`scipy.optimize.linear_sum_assignment`) `EmbeddingBaseline` from `facebookresearch/decrypto`. It operates deterministically offline using lightweight lexical and character-$n$-gram similarity (`lexical_similarity`), while optionally accepting any CounterArc `embedder` for dense cosine-similarity matching.
- **`FlatTranscriptDecryptoOpponent` (`A0`)**: Uses the upstream Decrypto Encoder/Decoder/Interceptor role prompts with a flat rolling transcript and `LLMClient`, isolating the exact contribution of CounterArc's epistemic runtime.

### 3. Five-Objective Pareto Vector
In paired duplicate evaluation (`DuplicateMatchRunner`), each keyword deal is played twice—once with the candidate controlling the encrypting team (`encoder` + `decoder`, `side="good"`) and once controlling `interceptor` (`side="evil"`)—yielding a five-objective Pareto vector:

$$\mathbf{f}_{\text{Decrypto}}(\mathcal{G}) = \Bigl(\underbrace{\text{Encryptor\_WR}}_{\text{Encryptor win rate}}, \; \underbrace{\text{Interceptor\_WR}}_{\text{Interceptor win rate}}, \; \underbrace{\text{Decode\_Acc}}_{\text{Decoder round accuracy}}, \; \underbrace{1 - \text{Brier}}_{\text{Style calibration}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{Zero-leak clue rate}}\Bigr).$$

### 4. CLI Workflows
Every CounterArc CLI command works identically on Decrypto by switching `--env avalon` to `--env decrypto`:
- `counterarc crossplay --env decrypto --opponent naive --presets train --genome gen0`
- `counterarc evolve --env decrypto --backend local --mode crossplay --opponent naive --presets train --generations 3 --run-id exp_decrypto`
- `counterarc exploit --env decrypto --target runs/exp_decrypto/champion.json --steps 4`
- `counterarc inspect-archive --run runs/exp_decrypto`

---

## 9.5 Summary

The Decrypto plugin proves that CounterArc's epistemic architecture is genuinely domain-general:
- Without modifying a single line of the runtime, belief tracker, planner, verifier, PSRO league, critic, archive, or optimizers, CounterArc transfers cleanly from 5–7 player social deduction (Avalon) to 3-player cooperative encryption and adversarial codebreaking (Decrypto).
- Shared `group` observations, `chain` code secrets, POV-strict Interceptor invariance, and deterministic keyword/code sanitization uphold the exact same zero-leak epistemic boundaries in a completely different strategic setting.

---

## Study Questions

1. Compare how `scope="group"` is used in Avalon (informed evil coalition) versus Decrypto (`encoder` and `decoder` sharing the four secret keywords). Why is `scope="group"` appropriate in both cases while the round's 3-digit code in Decrypto uses `scope="chain"`?
2. Explain why POV-strict Interceptor invariance must be tested by mutating the hidden keywords and active code while keeping public history fixed. What subtle bug could violate this invariant if a plugin author were careless when populating `ActionCandidate.outcome_branches`?
3. Why does Decrypto evaluate `ConstraintSpace` over behavioral style hypotheses (`encoder_direct`, `encoder_cryptic`, etc.) rather than hidden role identities? How does this preserve compatibility with CounterArc's `HeterogeneousBeliefTracker` and `Calibration_1_minus_Brier` objective?

---

## Implementation Pointers

- Decrypto `MultiAgentEnvPlugin` stage adapter and lexical similarity: [`src/counterarc/plugins/decrypto/plugin.py`](../../src/counterarc/plugins/decrypto/plugin.py)
- Vendored official `facebookresearch/decrypto` engine and 680-word bank: [`src/counterarc/plugins/decrypto/engine.py`](../../src/counterarc/plugins/decrypto/engine.py)
- Disjoint keyword splits and variants: [`src/counterarc/plugins/decrypto/presets.py`](../../src/counterarc/plugins/decrypto/presets.py)
- Deterministic keyword/code draft sanitizer: [`src/counterarc/plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py)
- External Hungarian-assignment (`Naive`) and `A0` anchors: [`src/counterarc/plugins/decrypto/opponents.py`](../../src/counterarc/plugins/decrypto/opponents.py)
- Benchmark orchestration and five-objective scoring: [`src/counterarc/plugins/decrypto/experiment.py`](../../src/counterarc/plugins/decrypto/experiment.py)
- Decrypto plugin, zero-leak, and POV-invariance tests: [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py), [`tests/test_decrypto_vendored_engine.py`](../../tests/test_decrypto_vendored_engine.py)
