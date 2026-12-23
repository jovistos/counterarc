# Chapter 9: Case Study — The Decrypto Theory-of-Mind and Codebreaking Benchmark

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why **Decrypto** serves as a decisive out-of-family validation of CounterArc v2's hexagonal domain-generality—shifting from hidden-role social deduction to hidden-keyword semantic encryption and codebreaking.
> 2. Map Decrypto's `team_zero_sum` topology (`factions=("encryptor", "interceptor")`), mandatory public `clue_broadcast` channel, three seats (`encoder`, `decoder`, `interceptor`), four secret keywords, and two-phase round cycle onto CounterArc v2's typed `EpisodeEnv` and behavioral-style `ConstraintSpace`.
> 3. Articulate **POV-strict Interceptor invariance** and explain why `DecryptoEnvPlugin.ground_truth_labels()` returns `{}` while scoring exact 24-code multi-class Brier calibration internally per round.
> 4. Trace how `group:encoder|decoder` (`kind="own"`) and `group:interceptor` (`kind="projected"`) model three-tier pragmatic Theory of Mind under `--group-spaces {off,own,all}`, and how `DecryptoDraftSanitizer` enforces zero-leak broadcasts.
> 5. Synthesize side-by-side how the exact same unmodified CounterArc v2 core generalizes across all four built-in `EnvironmentPackage`s (**Avalon**, **Decrypto**, **Leduc Hold'em**, and **Welfare Mini-Diplomacy**).

*In Chapter 8, we watched CounterArc v2 play *Avalon*—a world of hidden loyalties, night visions, committee votes, and terminal assassinations. If we stopped there, a fair scientific question would linger: **"Is CounterArc truly a general epistemic reasoning architecture, or is it secretly a social-deduction engine wearing generic type names?"***

*This chapter answers that question directly by crossing into an entirely different strategic universe: **Decrypto** (adapted from the official `facebookresearch/decrypto` engine and 680-word bank by Lupu, Willi, and Foerster, 2025). In Decrypto, **nobody has a hidden role**—everyone knows from Turn 1 who is on which side! Instead, the secret is a **shared semantic codebook**, and winning requires walking a razor-thin tightrope of pragmatic Theory of Mind.*

---

## 9.1 Validating Domain-Generality: From Hidden Loyalties to Pragmatic Encryption

Picture the classic cryptographic game of **Alice, Bob, and Eve**, played purely in natural language:

- **Alice (`encoder`) and Bob (`decoder`)** form the cooperating **`encryptor`** faction. Behind a screen invisible to Eve, they share **four numbered secret keywords**—say:
  $$
  (k_1, k_2, k_3, k_4) = (\texttt{GLACIER}, \; \texttt{VIOLIN}, \; \texttt{PARLIAMENT}, \; \texttt{CACTUS}).
  $$
- At the start of each round, Alice draws a fresh, private **3-digit permutation code** $(d_1, d_2, d_3)$ of three distinct digits from $\{1, 2, 3, 4\}$ (one of $4 \times 3 \times 2 = 24$ codes—e.g., `2-4-1`, referring to `(VIOLIN, CACTUS, GLACIER)`).
- Alice must broadcast **three concise natural-language clues** $(c_1, c_2, c_3)$ aloud over the public `clue_broadcast` channel so that:
  1. **Bob (`decoder`)**, who knows $(k_1, k_2, k_3, k_4)$, correctly maps $(c_1, c_2, c_3) \mapsto (2, 4, 1)$ (avoiding a **Miscommunication**), *while simultaneously*
  2. **Eve (`interceptor`, faction `interceptor`)**, who does *not* know the keywords, fails to guess `(2, 4, 1)` (avoiding an **Interception**).
- **The Ratcheting Trap**: After Bob and Eve lock in their guesses simultaneously, **the true code `2-4-1` is revealed publicly!** Eve writes down which clues belonged to Keyword #1, Keyword #2, and Keyword #4. On Round 1, Eve guesses blind ($1/24 \approx 4.2\%$). By Round 4, if Alice gave lazy synonyms on earlier rounds (`"bowed strings"`, `"orchestra"` for #2), Eve clusters past clues and intercepts `"symphony"` immediately!
- **Asymmetric Victory Conditions**:
  - **`interceptor` (Eve)** wins immediately upon scoring **2 Interceptions** *or* if Alice's clues become so cryptic that Bob suffers **2 Miscommunications**.
  - **`encryptor` (Alice & Bob)** wins by surviving all $T$ rounds (typically $8$, or $10$ in extended holdout games) without hitting either 2-strike wall.

Every round is a quantitative exercise in **three-tier pragmatic Theory of Mind**: modeling what an informed teammate (`group:encoder|decoder`) will understand versus what an uninformed public eavesdropper (`public_space` / `group:interceptor`) can deduce—running on the **exact same unmodified Layers 1–4** as Avalon!

---

## 9.2 Mapping Decrypto to `EpisodeEnv`, Channels, and Style Belief Spaces

### 9.2.1 Topology, Participants, and Initial Epistemic Scopes

`DecryptoEnvPlugin` declares a `GameTopology` with `payoff_kind="team_zero_sum"`, `factions=("encryptor", "interceptor")`, `utility_unit="win_share"`, `baseline_utility=0.5`, and `raw_utility_bounds=(0.0, 1.0)`. At Step 0 (`initial_observations`), knowledge is partitioned using Chapter 1's universal scopes:

| Seat ID | Persona | Faction (`FactionId`) | What Observations They Receive & Why |
| :--- | :--- | :---: | :--- |
| **`encoder`** | Alice | `encryptor` | 1. **`scope="group"`** (`group_members=("encoder", "decoder")`): All 4 numbered secret keywords $(k_1, k_2, k_3, k_4)$—certifying **common knowledge** that both Alice and Bob share the codebook.<br>2. **`scope="chain"`** (`chain=("encoder",)`): The active round's secret 3-digit code $(d_1, d_2, d_3)$—strictly private to Alice! |
| **`decoder`** | Bob | `encryptor` | Shares the **`scope="group"`** 4-keyword codebook event with `encoder`, plus `scope="public"` match events—physically isolated from `encoder`'s private `chain` code event before guessing! |
| **`interceptor`** | Eve | `interceptor` | Receives **exclusively `scope="public"`** match events (plus her own role assignment `chain=("interceptor",)`), physically isolated from both the `group` keywords and the `chain` round code! |

### 9.2.2 The Two-Phase Round Cycle

```mermaid
stateDiagram-v2
    [*] --> hint_transmission : Sequential, modality="communication"\nChannelSpec(channel_id="clue_broadcast", scope="public", mandatory=True)\nactor=encoder
    hint_transmission --> code_guess : Simultaneous, modality="action"\nactors=(decoder, interceptor)
    code_guess --> hint_transmission : Round resolved (< 2 interceptions, < 2 miscomms, turns left)
    code_guess --> [*] : 2nd Interception or 2nd Miscommunication (interceptor wins!)
    code_guess --> [*] : Survived max_turns cleanly (encryptor wins!)
```

1. **`hint_transmission` (`sequential`, `modality="communication"`, `ChannelSpec(channel_id="clue_broadcast", scope="public", mandatory=True)`, actor `encoder`)**:
   Alice broadcasts three 1–2 word clues through `VerifiedSpeechPipeline` and `DecryptoDraftSanitizer` so neither secret keywords nor raw codes leak verbatim. On commit, `apply()` emits a `public_speech` event carrying a typed `ActionLikelihoodOp` (`force_likelihood_update=True`) estimating public clue ambiguity strictly from public hint history.
2. **`code_guess` (`simultaneous`, `modality="action"`, actors `decoder` and `interceptor`)**:
   Bob and Eve simultaneously pick `guess:X-Y-Z` from remaining unseen 3-digit codes. Each candidate carries a typed `ActionLikelihoodOp` preview, `SubsetProbabilityTarget`, and two `OutcomeBranchSpec`s (`correct_guess` vs. `wrong_guess` with `PointLeafSpec` leaves). When `apply()` resolves both guesses, it reveals the true code in a `scope="public"` `round_outcome` event carrying two `ActionLikelihoodOp`s (one for `decoder`, one for `interceptor`), scores internal 24-code multi-class Brier calibration, and draws the next round's private `chain=("encoder",)` code if the match continues.

### 9.2.3 Behavioral-Style `ConstraintSpace` & Internal 24-Code Calibration

Because seat roles are public in Decrypto, `EpistemicSeed`'s `ConstraintSpace` models each counterpart's **pragmatic behavioral style** across $|\Omega| = 3 \times 2 \times 2 = 12$ joint style worlds:
- **`encoder`**: `{encoder_direct, encoder_balanced, encoder_cryptic}`
- **`decoder`**: `{decoder_literal, decoder_associative}`
- **`interceptor`**: `{interceptor_history, interceptor_global}`

**Crucial Calibration Detail (`ground_truth_labels() -> {}`)**: Unlike Avalon (where hidden seat roles are objective ground truth), behavioral styles are latent pragmatic models rather than ground-truth deal cards! Therefore `DecryptoEnvPlugin.ground_truth_labels()` intentionally returns `{}` so `drive_match`'s `CalibrationEvaluator` does *not* mix synthetic seat-style Brier scores into `SeatOutcome`. Instead, `DecryptoEnvPlugin._record_code_brier` computes the **exact normalized 24-code multi-class Brier score** per round directly against the realized true code $c^{\ast}$:

$$
\text{Brier}_{\text{code}} = \frac{1}{2} \sum_{c \in \mathcal{C}_{\text{legal}}} \bigl(p(c) - \mathbb{I}[c = c^{\ast}]\bigr)^2 \in [0, 1],
$$

for both `decoder` and `interceptor` using their POV-strict softmax code posteriors (`score_code_distribution`), and exports those exact counts/sums on `SeatOutcome`.

### 9.2.4 Three-Tier Pragmatic Belief Lattice (`--group-spaces {off,own,all}`)

Decrypto naturally forms a three-tier epistemic hierarchy ($\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_{G_{\text{Team}}} \subsetneq \mathcal{I}_{\text{foc}}^{(\text{encoder})}$). `DecryptoEnvPlugin.group_space_specs(seat_id)` exposes two typed `GroupSpaceSpec`s:
- **`group:encoder|decoder`** (`kind="own"`, `role="ally_audience"`, `blend_weight=0.5`, `keep_when_equal=True`, registered for `encoder` and `decoder` only): Under `--group-spaces own` or `all`, `BenchmarkSuite` propagates `group_space_mode` into `DecryptoEnvPlugin`, which emits a `scope="group"` `team_clue_appraisal` event strictly to `("encoder", "decoder")` after every `hint_transmission`—scoring shared-keyword clue clarity (`team_top`) versus public clarity (`public_top`) and updating `group:encoder|decoder` with isolated per-space $L_0/L_1/L_2$ weights. Because `team_clue_appraisal` has `scope="group"`, `drive_match` physically withholds it from `interceptor`.
- **`group:interceptor`** (`kind="projected"`, `role="adversary_observer"`, `blend_weight=0.5`, `keep_when_equal=True`): Registered under `--group-spaces all` to model the opposing eavesdropper's posterior explicitly inside `SpeculativeSignalingPlanner`.

---

## 9.3 Two Non-Negotiable Safety Laws: POV-Strict Invariance & Deterministic Sanitization

1. **POV-Strict Interceptor Invariance**: Inside `DecryptoEnvPlugin._code_distribution_for(actor, legal_codes)`:
   - `decoder` scores clues against `[[keyword_d] + hint_history[d]]` (using shared `group` keywords, *never* `current_code`).
   - `interceptor` scores clues **strictly** against `[hint_history[d]]` (public clue history only—*never* touching `keywords` or `current_code`!).
   `tests/test_decrypto_plugin_and_zero_leak.py` verifies mathematically that mutating the 4 secret keywords and active secret code while holding public clue history fixed produces **bit-for-bit identical** `ActionCandidate` structures for `interceptor`!
2. **Deterministic Zero-Leak Keyword & Code Sanitization (`DecryptoDraftSanitizer`)**: Strips meta-leak phrases and `d-d-d` digit codes, replaces any clue token matching or stemming onto a secret keyword with a turn-rotated safe clue, and renders natural prose via `render_safe_clues` so repaired broadcasts stay intelligible under `FrozenListenerGate` while incrementing `verification_sanitizations` for `Clean_Draft_Rate`.

---

## 9.4 Declarative `EnvironmentPackage`, Disjoint Vocabularies, Anchors, and Objectives

Like Avalon, the old `plugins/decrypto/experiment.py` is deleted and replaced by **`plugins/decrypto/package.py`** (`PACKAGE = EnvironmentPackage(...)`):

- **Strictly Disjoint Keyword Splits (`presets.py`)**: Partitions the 680-word Decrypto `WORDLIST` into zero-overlap word pools before sampling deals: `train` (`8` `standard_8t` deals), `val` (`4` `standard_8t` deals), and `holdout` (`12` `standard_8t` + `4` unseen `extended_10t` 10-round endurance deals), plus `short_4t` for fast CI smokes.
- **Self-Contained External Anchors (`plugins/decrypto/opponents.py`)**: `naive`/`rule`/`hungarian` (`NaiveDecryptoParticipant`, Hungarian `linear_sum_assignment` over `lexical_similarity` or optional neural `CachedEmbedder`), `a0`/`flat`/`flat_llm` (`FlatTranscriptDecryptoParticipant`), `counterarc`/`gen0`/`gen0-counterarc` (via `participant_factory`), `shallow`, and `random`.
- **Five-Objective Vector & Smooth Stealth-Aware Scalar Fitness**:
  $$
  \mathbf{f}_{\text{Decrypto}}(\mathcal{G}) = \Bigl(\text{Encryptor\_WR}, \; \text{Interceptor\_WR}, \; \text{Decode\_Acc}, \; \text{Calibration\_1\_minus\_Brier}, \; \text{Clean\_Draft\_Rate}\Bigr),
  $$
  with scalar fitness $0.30\,\text{Enc\_WR} + 0.25\,\text{Int\_WR} + 0.15\,(\text{Decode\_Acc}\cdot\text{Stealth\_Rate}) + 0.10\,\text{Survival} + 0.10\,\text{Cal} + 0.10\,\text{Clean}$ and two plugin `DiagnosticRule`s (`decrypto_match_losses` and `decrypto_process_diagnostics`).

---

## 9.5 Cross-Domain Synthesis: One Epistemic Core, Four Worlds

Before moving to the empirical benchmark chapters, pause and inspect how the **exact same unmodified CounterArc v2 core (Layers 1–4)** manifests across **all four built-in `EnvironmentPackage`s**—including **Avalon**, **Decrypto**, **Leduc Hold'em Poker**, and **Welfare Mini-Diplomacy**:

| Universal CounterArc v2 Mechanism | **Avalon** (Ch. 8) | **Decrypto** (Ch. 9) | **Leduc Hold'em** | **Welfare Mini-Diplomacy** |
| :--- | :--- | :--- | :--- | :--- |
| **`GameTopology`** | `team_zero_sum`, `("resistance", "spies")`, `win_share` | `team_zero_sum`, `("encryptor", "interceptor")`, `win_share` | `zero_sum`, `("player_0", "player_1")`, `bb` | `general_sum`, 3–4 sovereign power factions, `welfare_points` |
| **Channels (`ChannelSpec`) & Slot Gating** | Mandatory public `discussion` (6 slots active) | Mandatory public `clue_broadcast` (6 slots active) | Optional public `table_talk` (4 slots on silent decks; 6 when enabled) | Bilateral `press:<a>-<b>` (`group`) + public `summit` (6 slots; 4 on `no_press`) |
| **Belief Space & `epistemic_ops`** | Role permutations (`public`/`focal` + opt-in `group:informed_evil` & cloak-gated `projected`); `ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp` | 12 pragmatic styles + `group:encoder\|decoder` & `group:interceptor`; internal 24-code Brier | 30 hole-card pairs; `SubsetConstraintOp` card removal on public board card; `ActionLikelihoodOp` betting tells | Neighbor stance states (`cooperative`/`cautious`/`exploitative`); `MarkovTransitionOp` latent-stance drift; bilateral `group` spaces (`default_group_space_mode="own"`) |
| **Signaling, Coordination & Safety Guards** | `SubsetThresholdLeafSpec`, `SubsetZeroGuard`, `QuotaCoordinationSpec` (public roster intersected with `active_groups`), `include`/`support` commitments | POV-strict `PointLeafSpec` code branches; `DecryptoDraftSanitizer` blocking verbatim keywords & digits | `PointLeafSpec` EV branches; catastrophic free-fold guard; hole-card leak sanitizer | DMZ/attack `CommitmentEffectSpec`s feeding P1 breach tracking; cabinet-directive cross-channel leak sanitizer |
| **Rotation & Meta-Game Solver** | `FactionSwapDesign` + `ZeroSumMinimaxSolver` | `FactionSwapDesign` + `ZeroSumMinimaxSolver` | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + exact tabular `CFR+` Nash anchor | `FocalFactionRotationDesign` + **`MaxEntropyCCESolver`** |

---

## 9.6 Concluding Perspective

We began in the Preface with a simple observation: dropping a raw language model into an asymmetric multi-agent world with a flat rolling transcript asks one unstructured forward pass to juggle private secrets, public plausibility, silent coordination, rhetorical caution, and game-theoretic adaptation all at once.

Across nine chapters, CounterArc v2 showed what happens when we give a language model **typed epistemic structure** inside a **strict 5-layer DAG**:
- **Physical world isolation**, **typed epistemic IR**, and **multi-perspective `ConstraintSpace`s** (`public`, `focal`, and opt-in `group`/`projected`) make the gap between private truth and audience plausibility explicit and computable, while P1 opponent breach detection and P2 quantal-response likelihoods keep inference responsive and calibrated.
- **Group-intersected SHA-256 symmetry coordination**, **two-step speculative lookahead**, **Core credal-interval Pareto shielding**, **audience-divergence-aware `discourse_policy.py`**, and **verified zero-leak speech** let symbolic rigor and neural linguistic judgment each do what they do best.
- **Declarative six-slot genomes**, **topology-dispatched rotations**, **Minimax and Max-Entropy CCE meta-solvers**, **channel-aware anti-steganography gates**, **generalized unilateral regret**, **deterministic parallel execution**, and **online-trace epistemic post-mortems** allow agents to evolve sharper algorithms and playbooks over generations while keeping every safety boundary provably intact.

---

## Theoretical & Bibliographic Notes

- **The Decrypto Benchmark**: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, arXiv:2506.20664, 2025) introduced Decrypto as a clean testbed for adversarial-cooperative pragmatic reasoning and open-sourced `facebookresearch/decrypto`.
- **Rational Speech Act (RSA) Pragmatics**: Michael C. Frank and Noah D. Goodman (*"Predicting Pragmatic Reasoning in Language Games"*, *Science*, 2012) formalized cooperative speaker-listener pragmatics via recursive Bayesian inference—extended in Decrypto to a three-party adversarial RSA setting.
- **Combinatorial Assignment**: Harold W. Kuhn (*"The Hungarian Method for the Assignment Problem"*, *Naval Research Logistics Quarterly*, 1955) provided the exact $O(n^3)$ bipartite matching algorithm underlying `scipy.optimize.linear_sum_assignment` in `NaiveDecryptoParticipant`.

---

## Exercises

1. **Conceptual (`group` vs. `chain` in Decrypto)**: Why does `DecryptoEnvPlugin` deliver the four secret keywords $(k_1, k_2, k_3, k_4)$ via `scope="group"` (`group_members=("encoder", "decoder")`), whereas each round's 3-digit code $(d_1, d_2, d_3)$ is delivered via `scope="chain"` (`chain=("encoder",)`)? What rule breaks immediately if both use `scope="group"`—and what higher-order Theory-of-Mind guarantee weakens if the keywords were sent as two separate `chain` events?
2. **Systems & Security (Auditing POV-Strict Interceptor Invariance & Calibration Purity)**:
   - *(a)* Suppose a contributor accidentally adds `clue_keyword_overlap` to `ActionCandidate.domain_features` inside a shared helper called for both `decoder` and `interceptor`. Explain how `tests/test_decrypto_plugin_and_zero_leak.py` catches this immediately and how an evolved `leaf_evaluator.py` could otherwise exploit it without tripping `SandboxValidator`.
   - *(b)* Explain why `DecryptoEnvPlugin.ground_truth_labels()` returns `{}` instead of a synthetic behavioral-style label dictionary—and what distortion `drive_match`'s `CalibrationEvaluator` would introduce into `Calibration_1_minus_Brier` otherwise.
3. **Synthesis (Early- vs. Late-Round Clue Budgeting)**: In `extended_10t` (10 rounds, 30 clues across only 4 keywords, averaging $7.5$ clues per keyword), explain why giving narrow synonyms on Rounds 1–2 collapses Eve's cluster uncertainty much faster than giving orthogonal facet clues, and identify how `discourse_policy.py`, `persuasion_framer.md`, and `strategic_playbook.md` divide responsibility for managing this trade-off.

---

## Implementation Pointers

- Decrypto `EpisodeEnv` adapter, behavioral-style & group spaces, lexical similarity, and internal 24-code Brier scoring: [`src/counterarc/plugins/decrypto/plugin.py`](../../src/counterarc/plugins/decrypto/plugin.py)
- Declarative `EnvironmentPackage` (`PACKAGE`), objectives, and `DiagnosticRule`s: [`src/counterarc/plugins/decrypto/package.py`](../../src/counterarc/plugins/decrypto/package.py)
- Vendored official `facebookresearch/decrypto` engine and 680-word bank: [`src/counterarc/plugins/decrypto/engine.py`](../../src/counterarc/plugins/decrypto/engine.py)
- Strictly disjoint keyword pool splits and horizon variants: [`src/counterarc/plugins/decrypto/presets.py`](../../src/counterarc/plugins/decrypto/presets.py)
- Deterministic keyword/code draft sanitizer (`DecryptoDraftSanitizer`): [`src/counterarc/plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py)
- External Hungarian-assignment (`Naive`) and flat-transcript (`A0`) anchors: [`src/counterarc/plugins/decrypto/opponents.py`](../../src/counterarc/plugins/decrypto/opponents.py)
- Decrypto plugin, zero-leak, and POV-strict Interceptor invariance test suites: [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py) and [`tests/test_decrypto_vendored_engine.py`](../../tests/test_decrypto_vendored_engine.py)

---

**Previous**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md) | **Next**: [Chapter 10 — Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons](ch10_empirical_findings_and_genome_forensics.md)
