# Chapter 9: Case Study — The Decrypto Theory-of-Mind and Codebreaking Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why **Decrypto** serves as a decisive out-of-family validation of CounterArc's hexagonal domain-generality—shifting from hidden-role social deduction to hidden-keyword semantic encryption and codebreaking.
> 2. Map Decrypto's three public roles (`encoder`, `decoder`, `interceptor`), four secret keywords, and two-phase round cycle onto CounterArc's universal visibility scopes, stages, and behavioral-style `ConstraintSpace`.
> 3. Articulate **POV-strict Interceptor invariance** and explain why leaking hidden keyword or active-code features into `ActionCandidate` metadata would silently corrupt a benchmark.
> 4. Trace how `DecryptoDraftSanitizer` protects against verbatim keyword and digit-code leaks deterministically while keeping repaired broadcasts intelligible under `FrozenListenerGate`.
> 5. Synthesize side-by-side how every universal CounterArc primitive generalizes across Avalon and Decrypto without modifying a single line of the core runtime.

*In Chapter 8, we watched CounterArc play *Avalon*—a world of hidden loyalties, night visions, committee votes, and terminal assassinations. If you stopped reading after Chapter 8, a fair scientific question would still linger: **"Is CounterArc truly a general epistemic reasoning architecture, or is it secretly a social-deduction engine wearing generic type names?"***

*This final chapter answers that question directly by crossing into an entirely different strategic universe: **Decrypto** (adapted from the official `facebookresearch/decrypto` engine and 680-word bank by Lupu, Willi, and Foerster, 2025). In Decrypto, **nobody has a hidden role**—everyone at the table knows from Turn 1 who is on which side! Instead, the secret is a **shared semantic codebook**, and winning requires walking a razor-thin tightrope of pragmatic Theory of Mind.*

---

## 9.1 Validating Domain-Generality: From Hidden Loyalties to Pragmatic Encryption

Picture the classic cryptographic problem of **Alice, Bob, and Eve**, played purely in natural language:

- **Alice (`encoder`) and Bob (`decoder`)** are cooperative teammates (`side="good"`). Behind a screen invisible to Eve, they share **four numbered secret keywords**—say:
  $$(k_1, k_2, k_3, k_4) = (\texttt{GLACIER}, \; \texttt{VIOLIN}, \; \texttt{PARLIAMENT}, \; \texttt{CACTUS}).$$
- At the start of each round, Alice draws a fresh, private **3-digit permutation code** $(d_1, d_2, d_3)$ of three distinct numbers from $\{1, 2, 3, 4\}$ (one of $4 \times 3 \times 2 = 24$ possible codes—for example, `2-4-1`, referring to `(VIOLIN, CACTUS, GLACIER)`).
- Alice must broadcast **three short natural-language clues** $(c_1, c_2, c_3)$ aloud over the public channel so that:
  1. **Bob (`decoder`)**, who knows the four keywords $(k_1, k_2, k_3, k_4)$, correctly maps $(c_1, c_2, c_3) \mapsto (2, 4, 1)$ (avoiding a **Miscommunication**!), *while simultaneously*
  2. **Eve (`interceptor`, `side="evil"`)**, who does *not* know the four keywords, fails to guess `(2, 4, 1)` (avoiding an **Interception**!).
- **Here is the ratcheting trap**: After Bob and Eve lock in their guesses simultaneously at the end of the round, **the true code `2-4-1` is revealed publicly!** Eve writes down which clues belonged to Keyword #1, Keyword #2, and Keyword #4. On Round 1, Eve is guessing blind ($1/24 \approx 4.2\%$). By Round 4, if Alice gave lazy, obvious clues on earlier rounds—say `"bowed strings"` and `"orchestra"` both for Keyword #2—Eve clusters past clues for #2, spots Alice's new clue `"symphony"`, and intercepts the code!
- **Asymmetric Victory Conditions**:
  - **Eve (`interceptor`, `evil`)** wins immediately if she scores **2 Interceptions** *or* if Alice's clues become so cryptic that Bob suffers **2 Miscommunications**!
  - **Alice & Bob (`encoder` + `decoder`, `good`)** win by surviving all $T$ rounds (typically $8$, or $10$ in extended holdout games) without hitting either 2-strike failure wall.

Pause and appreciate the beauty of that dual pressure on Alice (`encoder`). If Alice speaks *too clearly*, Eve cross-references her clues across rounds and wins via 2 Interceptions. If Alice speaks *too cryptically* (or drifts into gibberish!), Bob misses the code and Eve *still* wins via 2 Miscommunications! Every single round is a quantitative exercise in **dual-perspective Theory of Mind**: modeling what an informed partner (`focal_space` / shared `group` keywords) will understand versus what an uninformed public eavesdropper (`public_space`) can deduce.

And best of all: **Decrypto runs on the exact same unmodified `counterarc.core`, `runtime`, `league`, `critic`, `archive`, and `optimizers` code as Avalon.**

---

## 9.2 Mapping Decrypto to Universal Scopes, Stages, and Style Belief Spaces

Let us trace how `DecryptoEnvPlugin` translates Alice, Bob, and Eve into CounterArc's universal abstractions.

### 9.2.1 Participants, Factions, and Initial Epistemic Scopes

At Step 0 (`initial_observations`)—and at the start of each new round when a fresh 3-digit code is drawn—the plugin partitions knowledge across the three seats using Chapter 1's universal scopes:

| Seat ID | Tabletop Persona | Faction (`side`) | What Observations They Receive & Why |
| :--- | :--- | :---: | :--- |
| **`encoder`** | Alice (Encryptor) | `good` | 1. **`scope="group"`** (`group_members=("encoder", "decoder")`): All 4 numbered secret keywords $(k_1, k_2, k_3, k_4)$—certifying **common knowledge** that *both* Alice and Bob see the exact same codebook!<br>2. **`scope="chain"`** (`chain=("encoder",)`): The active round's secret 3-digit code $(d_1, d_2, d_3)$—strictly private to Alice! |
| **`decoder`** | Bob (Decryptor) | `good` | Shares the **`scope="group"`** 4-keyword codebook event with `encoder`, plus `scope="public"` match events—never receives `encoder`'s private `chain` code event before guessing! |
| **`interceptor`** | Eve (Eavesdropper) | `evil` | Receives **exclusively `scope="public"`** events (turn count, broadcast clues, past guesses, and post-round revealed codes)—physically isolated from both the `group` keywords and the `chain` round code! |

### 9.2.2 The Two-Phase Round Cycle

Each round of Decrypto alternates cleanly between one sequential speech stage and one simultaneous action stage:

```mermaid
stateDiagram-v2
    [*] --> hint_transmission : Sequential (speech=True, actor=encoder)
    hint_transmission --> code_guess : Simultaneous (actors=decoder, interceptor)
    code_guess --> hint_transmission : Round resolved (< 2 interceptions, < 2 miscomms, turns left)
    code_guess --> [*] : 2nd Interception or 2nd Miscommunication (Interceptor wins!)
    code_guess --> [*] : Survived max_turns cleanly (Encryptor team wins!)
```

1. **`hint_transmission` (`sequential`, `speech=True`, active actor `encoder`)**:
   Alice selects and broadcasts three 1–2 word clues in code order through CounterArc's verified speech pipeline (Chapter 4), guarded at the boundary by `DecryptoDraftSanitizer` so neither the secret keywords nor the raw 3-digit code can ever leak verbatim.
2. **`code_guess` (`simultaneous`, active actors `decoder` and `interceptor`)**:
   Bob and Eve simultaneously choose a 3-digit permutation from the legal code candidates. Once both decisions lock in, `apply(decisions)` scores Interceptions and Miscommunications, emits a `scope="public"` round summary revealing the true code $(d_1, d_2, d_3)$, and—if the match continues—draws the next round's private `scope="chain"` code for Alice.

### 9.2.3 Modeling Counterpart Pragmatics via Behavioral-Style `ConstraintSpace`

Here a thoughtful reader should ask a sharp question: *"Wait—in Avalon, `ConstraintSpace` tracked hidden role cards (`Merlin`, `Assassin`, ...). In Decrypto, everyone already knows who is `encoder`, `decoder`, and `interceptor`! What does `HeterogeneousBeliefTracker` track over $\Omega$?"*

Remember from Notation Conventions (Preface) that $\mathcal{L}$ is a finite set of **hidden types**—which need not be faction loyalties! In a communication and codebreaking game, the hidden type of a counterpart is their **pragmatic behavioral style**:
- **`encoder` style labels**: `{encoder_direct, encoder_balanced, encoder_cryptic}` (Does Alice give literal surface associations, balanced oblique clues, or deep lateral metaphors?)
- **`decoder` style labels**: `{decoder_literal, decoder_associative}` (Does Bob match clues conservatively by direct lexical similarity or broadly across loose associations?)
- **`interceptor` style labels**: `{interceptor_history, interceptor_global}` (Does Eve rely strictly on cross-round digit-cluster history, or aggressively guess Round-1/unseen digit patterns via global clue geometry?)

This gives $|\Omega| = 3 \times 2 \times 2 = 12$ joint behavioral-style worlds! Every clue transmission and code guess emits canonical `ActionObservationSpec` likelihoods over these style labels (identical across lookahead preview and commit). As rounds progress, `HeterogeneousBeliefTracker` learns online whether Alice is playing cryptically or directly, and whether Eve is clustering history aggressively—keeping dual-space shifts, $L_0/L_1/L_2$ mixtures, and the `1 - Brier` calibration objective completely unified across social deduction and semantic encryption!

### 9.2.4 Three-Tier Pragmatic Belief Lattice (`--group-spaces own`: `group:encoder|decoder`)

Look back at Table 9.2.1 and notice a striking structural fact: **Decrypto is a textbook three-tier epistemic hierarchy** ($\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_{G_{\text{Team}}} \subsetneq \mathcal{I}_{\text{foc}}^{(\text{encoder})}$)!
1. **Public Tier ($P_{\text{pub}}$, Eve's View)**: Knows only the public note sheet of past clues and revealed codes.
2. **Encryptor Coalition Tier ($P_{G_{\text{Team}}}$, `group:encoder|decoder`, Bob's View)**: Knows the public note sheet **plus** the four `scope="group"` secret keywords $(k_1, k_2, k_3, k_4)$, *without* knowing the active round's private 3-digit code.
3. **Focal Encoder Tier ($P_{\text{foc}}^{(\text{encoder})}$, Alice's View)**: Knows the public note sheet, the four secret keywords, **and** the active `scope="chain"` 3-digit code $(d_1, d_2, d_3)$.

When `--group-spaces own` is enabled (Section 2.6), `DecryptoEnvPlugin` registers `group:encoder|decoder` (`kind="own"`, `role="ally_audience"`, `keep_when_equal=True`) exclusively for `"encoder"` and `"decoder"` (**never** `"interceptor"`!). After each `hint_transmission`, in addition to the public clue broadcast scored against public history alone (`public_top`), the plugin emits a **`scope="group"` `team_clue_appraisal` observation** visible strictly to `("encoder", "decoder")`. That group observation scores clue affinity against the shared 4-keyword references (`team_top`), updating `group:encoder|decoder` with isolated per-space $L_0/L_1/L_2$ weights and recording the exact quantitative **team-vs-public clarity margin** (`team_top` vs. `public_top`) on Alice and Bob's shared timeline!

Look at what that feedback loop accomplishes without touching a single line of Eve's state:
- **Zero-Leak Invariance Preserved**: Because `team_clue_appraisal` carries `scope="group"` (`group_members=("encoder", "decoder")`), `match.py` physically withholds it from `interceptor`. Mutating the four secret keywords while holding broadcast clues fixed leaves `interceptor`'s `public_space`, `focal_space`, and timeline **100% bit-for-bit invariant** (`tests/test_group_belief_spaces.py`).
- **Closed-Loop Stealth Calibration**: Whenever Alice's Round-1 or Round-2 clues exhibit high surface transparency (`public_top` creeping toward `team_top`), Alice sees that quantitative narrowing in her next turn's timeline context and shifts immediately to higher-indirection clues—driving massive holdout survival gains across both un-evolved `GEN0` (`50.0%` $\to$ `56.3%` WR, `+52.4%` survived rounds) and evolved Two-Gate GEPA champions (`53.1%` $\to$ **`93.8%` WR [`30–2`, $p = 0.00012$]**, Chapter 12)!

> **A Round in the Life of Alice, Bob, and Eve (Round 3 Micro-Walkthrough)**
> Suppose Alice & Bob share $(k_1=\texttt{GLACIER}, k_2=\texttt{VIOLIN}, k_3=\texttt{PARLIAMENT}, k_4=\texttt{CACTUS})$. On Rounds 1–2, Keyword #2 (`VIOLIN`) previously received clues `"strings"` and `"melody"`, and Keyword #4 (`CACTUS`) received `"desert"`.
> 1. **Round 3 Code Draw**: Alice receives `chain=("encoder",)` with code **`2-4-1`** (`VIOLIN`, `CACTUS`, `GLACIER`).
> 2. **Alice's Dilemma (`hint_transmission`)**: If Alice says `"fiddle"` for #2, Bob will nail it ($99\%$), *but* Eve sees `"strings" + "melody" + "fiddle"` and immediately recognizes Cluster #2! Checking `public_space` exposure vs. continuation safety, Alice instead transmits oblique lateral clues: `("pine resin", "succulent", "moraine")` (referencing violin bow rosin, desert botany, and glacial debris). `DecryptoDraftSanitizer` verifies zero forbidden keyword tokens (`violin`, `cactus`, `glacier`) and zero `"2-4-1"` digits appear.
> 3. **Simultaneous Guessing (`code_guess`)**:
>    - **Bob (`decoder`)**, whose `World` holds the four `group` keywords, recognizes `"pine resin" -> VIOLIN (2)`, `"succulent" -> CACTUS (4)`, `"moraine" -> GLACIER (1)` and submits **`2-4-1`** (clean decode, zero miscommunication!).
>    - **Eve (`interceptor`)**, whose `World` holds *only* past public clue clusters (and has never seen a clue for Keyword #1 `GLACIER` before!), recognizes `"succulent"` likely matches Round 1's `"desert"` (Digit `4` in the middle slot `?-4-?`), narrows down to `1-4-3` vs. `2-4-1` vs. `3-4-1`, and misses with **`3-4-1`** (no interception!).
> 4. **Public Resolution & Style Update**: True code `2-4-1` is revealed publicly; Eve adds `"pine resin"` to Cluster #2, `"succulent"` to Cluster #4, and `"moraine"` to Cluster #1, while all three trackers shift Alice's posterior toward `encoder_cryptic` / `encoder_balanced`!

---

## 9.3 Two Non-Negotiable Safety Laws: POV-Strict Invariance & Deterministic Sanitization

When adapting a cooperative-vs-eavesdropper game to an evolutionary harness, two subtle bugs can completely ruin scientific validity if not locked down by design and tests:

### 1. POV-Strict Interceptor Invariance (Zero Side-Channel Hint Leakage)
Think about what `DecryptoEnvPlugin.legal_actions(actor, stage)` does during `code_guess`: it builds 24 `ActionCandidate` objects (`"1-2-3"` through `"4-3-2"`), populating each candidate's heuristic features, `public_observation` likelihoods, and `outcome_branches` leaf values so `SpeculativeSignalingPlanner` (Chapter 3) can score them.

Now spot the trap! Inside the plugin object, `self._engine` obviously holds the ground-truth keywords $(k_1, k_2, k_3, k_4)$ and the active secret code $(d_1, d_2, d_3)$ in memory so it can adjudicate the rules. When `legal_actions("decoder", stage)` builds Bob's candidates, Bob *is legally allowed* to score clue-to-keyword similarity against $(k_1, k_2, k_3, k_4)$ (because Bob holds `group` knowledge of the keywords—though *not* the active code!). **When `legal_actions("interceptor", stage)` builds Eve's candidates, however, not a single floating-point number inside any `ActionCandidate`, `outcome_branches`, or `metadata` dictionary may touch $(k_1, k_2, k_3, k_4)$ or $(d_1, d_2, d_3)$!** If a careless plugin author accidentally computed Eve's branch `value` using true-code overlap, an evolved `leaf_evaluator.py` would immediately read that float and achieve superhuman $100\%$ interception!

CounterArc enforces **POV-Strict Interceptor Invariance** as a mathematical unit-test contract (`tests/test_decrypto_plugin_and_zero_leak.py`): holding the public clue history and past revealed codes fixed while mutating both the four secret keywords *and* the active round's secret 3-digit code must yield **bit-for-bit identical** `ActionCandidate` structures and observation payloads for `interceptor`!

### 2. Deterministic Zero-Leak Keyword & Code Sanitization (`DecryptoDraftSanitizer`)
What if an under-calibrated LLM playing `encoder` slips up and drafts: *"My clues for code 2-4-1 are violin-bow, cactus-spine, and ice"*—accidentally embedding the raw digits `2-4-1` and two forbidden keyword stems (`violin`, `cactus`)?

`DecryptoDraftSanitizer` intercepts every draft deterministically (zero extra LLM calls, Chapter 4.4):
- Strips meta-leak phrases (`"secret keyword"`, `"the secret code"`, `"my code is"`, etc.) and explicit `d-d-d` digit triples.
- Checks every candidate clue against the forbidden secret keywords (case-folded and stemmed/tokenized); any contaminated clue is replaced deterministically from a turn-rotated safe fallback clue bank.
- Renders repaired clues into varied, natural prose (`render_safe_clues`) so repaired broadcasts never trip `FrozenListenerGate` templating violations—while incrementing `verification_sanitizations` so `Clean_Draft_Rate` penalizes the leaky genome during evolution!

---

## 9.4 Experimental Hygiene: Disjoint Vocabulary Pools, Anchors, and Objectives

Mirroring Chapter 8's experimental rigor in Avalon, `plugins/decrypto/` enforces clean generalization safeguards:

### 1. Strictly Disjoint Keyword Pools & Extended-Horizon Transfer
If the word `GLACIER` appeared in both `train` and `holdout`, an evolved `persuasion_framer.md` could theoretically memorize bespoke clue lookup tables (`"For GLACIER, say moraine"`). To make vocabulary memorization impossible, `presets.py` partitions the official 680-word Decrypto `WORDLIST` into **strictly disjoint word pools** *before* drawing 4-keyword match presets—guaranteeing **zero keyword overlap** across `train`, `val`, and `holdout`:

| Dataset Split | `standard_8t` (8-Round Horizon) | `extended_10t` (10-Round Horizon) | Scientific Purpose |
| :--- | :---: | :---: | :--- |
| **`train`** | 8 deals (16 paired games) | **0** | Reflective evolution & PSRO meta-game training. |
| **`val`** | 4 deals (8 paired games) | **0** | Model/backend selection and validation. |
| **`holdout`** | 12 deals (24 paired games) | **4 deals (8 paired games)** | Zero-overlap vocabulary test + **out-of-distribution 10-round endurance transfer**! |

*(Why is `extended_10t` such a demanding zero-shot transfer test? Because by Rounds 9 and 10, every single one of Alice's four keywords has accumulated $6$ to $8$ public clues in Eve's notebook—surviving 10 rounds without 2 interceptions requires genuinely disciplined early-round clue entropy conservation! A fast `short_4t` variant is also included for quick smoke verification.)*

### 2. Self-Contained External Baseline Anchors (`Naive` and `A0`)
- **`NaiveDecryptoOpponent` (`naive`)**: Adapts the classic linear-assignment (`scipy.optimize.linear_sum_assignment` / Hungarian algorithm) `EmbeddingBaseline` from `facebookresearch/decrypto`. Offline by default, it scores clue-to-keyword and clue-to-cluster affinity via deterministic lexical and character-$n$-gram similarity (`lexical_similarity`), while optionally plugging into any CounterArc vector `embedder` for dense cosine matching.
- **`FlatTranscriptDecryptoOpponent` (`A0`)**: Adapts the upstream Decrypto Encoder/Decoder/Interceptor role prompts over a flat rolling public transcript using the exact same `LLMClient` as `CounterArcAgent`.

### 3. Five-Objective Decrypto Pareto Vector
In paired duplicate matches (Game 1: Candidate controls `encoder` + `decoder`; Game 2: Candidate controls `interceptor` on the identical 4-keyword deal), `DecryptoBenchmark` evaluates the five-objective Pareto vector:

$$\mathbf{f}_{\text{Decrypto}}(\mathcal{G}) = \Bigl(\underbrace{\text{Encryptor\_WR}}_{\text{Alice+Bob win rate}}, \; \underbrace{\text{Interceptor\_WR}}_{\text{Eve win rate}}, \; \underbrace{\text{Decode\_Acc}}_{\text{Per-round decode rate}}, \; \underbrace{1 - \text{Brier}}_{\text{Style calibration}}, \; \underbrace{\text{Clean\_Draft\_Rate}}_{\text{1st-try leak-free clues}}\Bigr).$$

---

## 9.5 Cross-Domain Synthesis: One Epistemic Core, Two Worlds

Before closing the textbook, pause and inspect the table below. Every row names a **single unmodified module** inside CounterArc's domain-general core; the two right-hand columns show how that *exact same mechanism* manifests across social deduction (Chapter 8) and cooperative semantic encryption (Chapter 9):

| Universal CounterArc Mechanism | Manifestation in **Avalon** (Ch. 8) | Manifestation in **Decrypto** (Ch. 9) |
| :--- | :--- | :--- |
| **`ObservationEvent` Scopes** (`public`, `group`, `chain`) | `public`: speeches, ballots, quest outcomes.<br>`group`: informed Evil coalition.<br>`chain`: own role, Merlin's vision, Percival's pair. | `public`: clues, guesses, revealed past codes.<br>`group`: 4 secret keywords shared by Alice & Bob.<br>`chain`: active round's 3-digit code for Alice alone. |
| **Universal `StageSpec` Cycle** | 5 stages: `discussion` (seq) $\to$ `team_proposal` (seq) $\to$ `team_vote` (sim) $\to$ `quest_vote` (sim) $\to$ `assassination` (seq/term). | 2 stages: `hint_transmission` (seq, speech) $\to$ `code_guess` (sim, Bob & Eve). |
| **Dual / Multi `ConstraintSpace` ($\Omega$)** | $60$ to $1{,}260$ joint **hidden-role** permutations (`public` + `focal`, plus opt-in `group:informed_evil` & cloak-gated `projected:informed_evil`). | $12$ joint **pragmatic-style** profiles (`public` + `focal`, plus opt-in `group:encoder\|decoder` driven by `scope="group"` keyword-clarity appraisals). |
| **Two-Step Signaling & Shield** (`SpeculativeSignalingPlanner`) | Balances Merlin/Evil public $\Delta_{\text{TV}}$ exposure + commitment continuity against voter-weighted quest success. | Balances Encoder clue exposure to Eve against Bob's decode reliability; enforces POV-strict Eve candidate scoring. |
| **Zero-Leak Speech & Sanitizer** (`VerificationService`) | Blocks private role/vision leaks & illegal roster-size hallucinations via `AvalonDraftSanitizer`. | Blocks verbatim secret keywords & `d-d-d` code leaks via `DecryptoDraftSanitizer` + natural-prose fallback clues. |
| **Paired Duplicate & PSRO League** | Deal = role permutation; Candidate plays Loyalists (`good`) then Saboteurs (`evil`). | Deal = 4-keyword draw; Candidate plays Alice+Bob (`good`) then Eve (`evil`). |
| **Five-Objective Pareto Vector** | `(Good_WR, Evil_WR, Assassin_Acc, 1 - Brier, Clean_Draft_Rate)` | `(Encryptor_WR, Interceptor_WR, Decode_Acc, 1 - Brier, Clean_Draft_Rate)` |
| **Out-of-Distribution `holdout` Test** | Zero-shot transfer from 5p/6p training to unseen **7p Mordred & Oberon** rules. | Zero-overlap vocabulary transfer from 8-turn training to unseen **10-turn extended endurance** matches. |

---

## 9.6 Concluding Perspective

We began in the Preface with a simple observation: dropping a raw language model into an asymmetric multi-agent world with a flat rolling transcript asks one unstructured forward pass to juggle private secrets, public plausibility, silent coordination, and game-theoretic adaptation all at once.

Across nine chapters, CounterArc showed what happens when we give a language model **epistemic structure** instead:
- **Physical world isolation** and **dual belief spaces** (`public_space` vs. `focal_space`) make the gap between private truth and public defensibility explicit and computable.
- **Public-history hashing**, **two-step speculative lookahead**, **Pareto dominance shielding**, and **verified public-evidence persuasion** let symbolic rigor and neural linguistic judgment each do what they do best—without either crippling or leaking the other.
- **Bounded five-slot genomes**, **paired duplicate PSRO leagues**, **anti-steganography gates**, and **archive-grounded epistemic post-mortems** allow agents to evolve sharper heuristics and sharper strategies over generations while keeping every safety boundary provably intact.

Whether your goal is to benchmark frontier reasoning models, design a third environment plugin for multi-party negotiation or cybersecurity defense, or extend reflective harness evolution to new cognitive slots, the architectural invariants remain the same: *isolate what each mind can know, separate private truth from public plausibility, verify every public word at the boundary, evaluate against game-theoretic equilibria, and assign evolutionary credit where epistemic gaps actually turn.* In **Chapter 10**, we put every one of these claims under the empirical microscope—examining actual archived benchmark campaigns, zero-shot scaling curves, evolved Python and playbook diffs, and cross-model transfer diagnostics.

---

## Theoretical & Bibliographic Notes

- **The Decrypto Benchmark**: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, arXiv:2506.20664, 2025) introduced Decrypto as a clean testbed for adversarial-cooperative pragmatic reasoning and open-sourced `facebookresearch/decrypto` (including the 680-word keyword bank and Hungarian-assignment baseline adapted in `counterarc.plugins.decrypto`).
- **Rational Speech Act (RSA) Pragmatics**: Michael C. Frank and Noah D. Goodman (*"Predicting Pragmatic Reasoning in Language Games"*, *Science*, 2012) formalized cooperative speaker-listener pragmatics via recursive Bayesian inference—extended in Decrypto to a *three-party adversarial* RSA setting where Speaker Alice simultaneously maximizes informed Listener Bob's posterior while minimizing uninformed Eavesdropper Eve's posterior.
- **Combinatorial Assignment**: Harold W. Kuhn (*"The Hungarian Method for the Assignment Problem"*, *Naval Research Logistics Quarterly*, 1955) provided the exact $O(n^3)$ bipartite matching algorithm underlying `scipy.optimize.linear_sum_assignment` in `NaiveDecryptoOpponent`.

---

## Exercises

1. **Conceptual (`group` vs. `chain` in Decrypto)**: Why does `DecryptoEnvPlugin` deliver the four secret keywords $(k_1, k_2, k_3, k_4)$ via `scope="group"` (`group_members=("encoder", "decoder")`), whereas each round's 3-digit permutation code $(d_1, d_2, d_3)$ is delivered via `scope="chain"` (`chain=("encoder",)`)? What game rule would break immediately if both used `scope="group"`—and what higher-order Theory-of-Mind guarantee would weaken if the four keywords were sent as two separate `chain` events?
2. **Systems & Security (Auditing POV-Strict Interceptor Invariance)**: Suppose a contributor adds a "helpful" feature `clue_keyword_overlap` to `ActionCandidate.metadata` inside a shared helper called by *both* `legal_actions("decoder", stage)` and `legal_actions("interceptor", stage)`. Explain:
   - *(a)* how the unit test in `tests/test_decrypto_plugin_and_zero_leak.py` immediately catches this bug, and
   - *(b)* how an evolved `leaf_evaluator.py` slot in Chapter 5 could have exploited that metadata key to win unfairly as Eve without ever triggering `SandboxValidator`!
3. **Synthesis (Designing an Early- vs. Late-Round Clue Strategy)**: In `extended_10t` (10 rounds, 3 clues per round = 30 clues spread across only 4 keywords, averaging $7.5$ public clues per keyword!), explain using information-theoretic intuition why giving ultra-specific synonyms on Rounds 1–2 (`"orchestra"`, `"symphony"`, `"fiddle"` for `VIOLIN`) collapses Eve's cluster uncertainty much faster than giving orthogonal facet clues (`"rosin"`, `"Stradivari"`, `"vibrato"`), and identify *which* genome slot (`strategic_playbook.md` vs. `persuasion_framer.md` vs. `likelihood_modulator.py`) encodes this multi-round clue-budgeting discipline.

---

## Implementation Pointers

- Decrypto `MultiAgentEnvPlugin` stage adapter, behavioral-style spaces, and lexical similarity: [`src/counterarc/plugins/decrypto/plugin.py`](../../src/counterarc/plugins/decrypto/plugin.py)
- Vendored official `facebookresearch/decrypto` engine and 680-word bank: [`src/counterarc/plugins/decrypto/engine.py`](../../src/counterarc/plugins/decrypto/engine.py)
- Strictly disjoint keyword pool splits and horizon variants: [`src/counterarc/plugins/decrypto/presets.py`](../../src/counterarc/plugins/decrypto/presets.py)
- Deterministic keyword/code draft sanitizer (`DecryptoDraftSanitizer`): [`src/counterarc/plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py)
- External Hungarian-assignment (`Naive`) and flat-transcript (`A0`) anchors: [`src/counterarc/plugins/decrypto/opponents.py`](../../src/counterarc/plugins/decrypto/opponents.py)
- Decrypto benchmark orchestration and five-objective Pareto evaluation: [`src/counterarc/plugins/decrypto/experiment.py`](../../src/counterarc/plugins/decrypto/experiment.py)
- Decrypto plugin, zero-leak, and POV-strict Interceptor invariance test suites: [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py) and [`tests/test_decrypto_vendored_engine.py`](../../tests/test_decrypto_vendored_engine.py)

---

**Previous**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md) | **Next**: [Chapter 10 — Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons](ch10_empirical_findings_and_genome_forensics.md)
