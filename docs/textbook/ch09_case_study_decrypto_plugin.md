# Chapter 9: Case Study — Decrypto and Multi-Domain Plugin Architecture (Leduc Hold'em & Welfare Diplomacy)

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Explain** why **Decrypto** (`plugins/decrypto/`) serves as a decisive out-of-family test of CounterArc's zero-vocabulary generality—mapping cooperative pragmatic encryption (`team_zero_sum`), `discourse_mode="signaling"` on `clue_broadcast`, the three turn-wiring sub-protocols (`EmbedderAwareEnv`, `ActorStimulusEnv`, `SpeechPreviewEnv`), `supersedes_kind="secret_code"`, the 12-world pragmatic-style `ConstraintSpace` (`group:encoder|decoder` and `group:interceptor`), `CredalLeafSpec` + `frontier_enforcement="advisory"` code guesses, internal 24-code multi-class Brier scoring, clue-preserving `DecryptoDraftSanitizer`, strictly disjoint 680-word splits, Hungarian-assignment anchors, and six Pareto objectives (including `Stealth_Rate`) onto `EpisodeEnv`.
> 2. **Formalize** **Leduc Hold'em Poker** (`plugins/leduc/`): `zero_sum` big-blind (`bb`, $`[-13, 13]`$) topology, automatic 4-slot vs. 6-slot communication gating (`table_talk`), 30-world ordered hole-card `ConstraintSpace` with flop card-removal `SubsetConstraintOp`, 3-rank equivalence calibration, POV-strict showdown and fold-equity appraisal, zero post-terminal signaling previews, horizon-tempered non-terminal previews (`0.06` / `0.03`), `CredalLeafSpec` EV intervals, Round-0 `raise` response-branch Value of Information (`observation_op`), and unconditional free-fold `catastrophic=True` pruning.
> 3. **Deconstruct** Leduc Hold'em's exact game-theoretic oracles (`cfr.py`, `nash_eval.py`): how `LeducCFRSolver` compiles the rank-independent betting tree across 24 weighted chance deals and **288 canonical infosets** under alternating-updates **CFR+** with trembling-hand exploration (`0.002`), and how `extract_leduc_prefix_policy` (`counterarc nash-conv`) leverages **`CounterArcAgent.fork()`** and `decision.metadata["action_distribution"]` to compute exact mixed-strategy and pure-argmax `NashConv` without redundant prefix replay.
> 4. **Analyze** **Welfare Mini-Diplomacy** (`plugins/welfare_diplomacy/`): $`N`$-power `general_sum` `welfare_points` topology with peaceful-cooperation `baseline_utility`, relative `my_wp - opp_mean_wp` win scoring, `root_nash_welfare`, vendored `pydip` DATC adjudication + voluntary Winter disbanding, exact final-winter `terminal_utility` leaves (`signaling_preview=None`), pairwise bilateral `press:<A>-<B>` (`scope="group"`) + public `summit` channels, year-end **`MarkovTransitionOp`** stance drift, per-year bilateral `coop_pledges_made` / `coop_pledges_betrayed` counters, unjustified cross-channel **`facade_reversal`** hypocrisy detection, and dual-boundary `WelfareDiplomacyDraftSanitizer`.
> 5. **Synthesize** side-by-side how the exact same unmodified CounterArc core (Layers 1–4) and unified v2 CLI (`nash-conv`, `crossplay`, `evolve`, `ablate`, `build-report`) operate across all four built-in `EnvironmentPackage`s (*Avalon*, *Decrypto*, *Leduc Hold'em*, and *Welfare Mini-Diplomacy*) without a single game-specific keyword in `core/` or `runtime/`.

*In Chapter 8, we watched CounterArc play **The Resistance: Avalon**—a world of hidden loyalties, night visions, committee roll-call votes, and terminal assassinations. If our journey ended there, a fair scientific skepticism would linger: **"Is CounterArc genuinely a domain-general epistemic cognitive architecture, or is it secretly a social-deduction engine wearing abstract type names?"***

*This chapter answers that question decisively by crossing into **three structurally orthogonal multi-agent game families**—all executing on the exact same unmodified Layers 1–4: cooperative natural-language steganography and code-breaking in **Decrypto** (Sections 9.1–9.3), continuous-EV imperfect-information betting with exact 288-infoset `CFR+` and mixed-strategy `NashConv` in **Leduc Hold'em Poker** (Section 9.4), and $`N`$-player general-sum bilateral negotiation and disarmament in **Welfare Mini-Diplomacy** (Section 9.5)—before uniting all four built-in `EnvironmentPackage`s in a single comparative synthesis (Sections 9.6–9.7).*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
>
> Studying three distinct domain plugins in one capstone chapter is effortless when you track the five architectural questions this chapter answers in order:
> 1. **Can the Architecture Handle Cooperative Semantic Encryption Instead of Hidden Roles? (Sections 9.1–9.3)**: *When allies already share common knowledge of four secret keywords in **Decrypto**—and must transmit 3-digit permutation codes in plain sight past an eavesdropping Interceptor—how do `discourse_mode="signaling"`, `supersedes_kind="secret_code"`, `EmbedderAwareEnv` / `ActorStimulusEnv` / `SpeechPreviewEnv`, `CredalLeafSpec` + `advisory` frontiers, and POV-strict Interceptor invariance work together?*
> 2. **What Happens in Continuous-Payoff Zero-Sum Betting Without Mandatory Speech? (Sections 9.4.1–9.4.2)**: *In **Leduc Hold'em Poker**, how does `supports_communication` automatically gate the genome from 6 slots to 4 silent slots, while flop card-removal `SubsetConstraintOp`, 3-rank equivalence calibration, horizon-tempered previews, and Round-0 `raise` `observation_op` branches drive exact Bayesian EV + VoI planning?*
> 3. **How Do We Measure Exact Game-Theoretic Exploitability (`NashConv`) on Stateful Epistemic Agents? (Section 9.4.3)**: *How does `nash_eval.py` walk all 288 canonical Leduc infosets using copy-on-write `CounterArcAgent.fork()` and `action_distribution` to prove mathematically how much credal tie-set quantal mixing (`--frontier-mix-tau`) reduces exploitability against an exact `CFR+` oracle?*
> 4. **How Does the Stack Generalize to $`N \ge 3`$ General-Sum Negotiation and Bilateral Hypocrisy? (Section 9.5)**: *In **Welfare Mini-Diplomacy**, when every sovereign power is its own faction negotiating across private `press:<A>-<B>` rooms and a public `summit`, how do peaceful-cooperation `baseline_utility`, final-winter `terminal_utility`, `MarkovTransitionOp` stance drift, dual-boundary sanitization, and `facade_reversal` hypocrisy detection operate?*
> 5. **How Do All Four Worlds Map Onto One Unmodified Core? (Sections 9.6–9.7)**: *Which orthogonal subsets of CounterArc's typed epistemic IR and empirical game-theoretic meta-league does each benchmark exercise, and how does one CLI pipeline validate them all?*

---

## 9.1 Validating Domain-Generality: From Hidden Loyalties to Pragmatic Encryption (Decrypto)

### 9.1.1 The Alice–Bob–Eve Semantic Channel and the Ratcheting Codebook Trap

Adapted from the official `facebookresearch/decrypto` engine and 680-word vocabulary bank introduced by Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, 2025), **Decrypto** stages the classic cryptographic drama of **Alice, Bob, and Eve** entirely in natural language—with zero hidden loyalty uncertainty!

Everyone around the 3-player table (`encoder`, `decoder`, `interceptor`) knows everyone else's team alignment from Step 0:

- **Alice (`encoder`) and Bob (`decoder`)** form the cooperating **`encryptor`** faction. Behind a screen invisible to Eve, Alice and Bob share common knowledge of **four numbered secret keywords** drawn from the 680-word bank—for example:

  $$
  (k_1, k_2, k_3, k_4) = (\texttt{GLACIER}, \; \texttt{VIOLIN}, \; \texttt{PARLIAMENT}, \; \texttt{CACTUS}).
  $$

- **Eve (`interceptor`)** forms the opposing **`interceptor`** faction. Eve sees **neither** the four secret keywords **nor** the active round's code.
- **The Per-Round Semantic Puzzle**: At the start of Round $`t \in \{1, \dots, T\}`$ ($`T = 8`$ in `standard_8t`, $`T = 10`$ in `extended_10t`), the engine deals Alice a fresh, non-repeating **3-digit permutation code** $`c^{\ast} = (d_1, d_2, d_3)`$ drawn without replacement from the $`4 \times 3 \times 2 = \mathbf{24}`$ ordered triples of $`\{1, 2, 3, 4\}`$ (so round $`t`$ has $`24 - (t - 1)`$ legal unseen codes). Suppose Round 1 draws `2-4-1` (`VIOLIN`, `CACTUS`, `GLACIER`). Alice must broadcast **three 1–2 word natural-language clues** $`(h_1, h_2, h_3)`$ over the public `clue_broadcast` channel in exact code order—say `("bowstring", "prickly", "calving")`—without ever uttering a secret keyword or digit.
- **Simultaneous Code Guessing**: Hearing `("bowstring", "prickly", "calving")`, **Bob (`decoder`)** and **Eve (`interceptor`)** simultaneously select a 3-digit code `guess:X-Y-Z` from the remaining unseen permutations:
  - If Bob misses $`c^{\ast}`$ ($`\hat{c}_{\text{Bob}} \ne c^{\ast}`$), the **`encryptor`** team suffers **1 Miscommunication**.
  - If Eve hits $`c^{\ast}`$ ($`\hat{c}_{\text{Eve}} = c^{\ast}`$), the **`interceptor`** scores **1 Interception**.
- **The Ratcheting Codebook Trap**: Immediately after Bob and Eve submit their guesses, **the true code `2-4-1` is revealed publicly!** Eve writes `"bowstring"` under **Digit 2**, `"prickly"` under **Digit 4**, and `"calving"` under **Digit 1** on the public Decrypto note sheet (`hint_history`). By Round 4, if Alice gets lazy and hints Digit 2 (`VIOLIN`) with `"orchestra"` after previously hinting Digit 2 with `"bowstring"` and `"cello"`, Eve doesn't even need to guess the exact word `VIOLIN`—simple cross-round semantic clustering links `"orchestra"` directly to Digit 2!
- **Asymmetric Victory Conditions**: **`interceptor`** wins immediately upon reaching **2 Interceptions** *or* forcing **2 Miscommunications**; **`encryptor`** wins exclusively by surviving all $`T`$ rounds cleanly with both counters strictly below `2`.

Notice how cleanly Decrypto inverts *Avalon*'s epistemic problem:
- In *Avalon*, **who is on your team** is hidden, and public speech (`discourse_mode="persuasion"`) argues about hidden identities while protecting a fragile seer (`Merlin`).
- In *Decrypto*, **who is on your team** is public common knowledge, while **what message is being transmitted** is hidden! Public speech (`discourse_mode="signaling"`) *is* the encrypted payload: Alice must maximize **conditional mutual information for Bob** (who conditions on $`(k_1, k_2, k_3, k_4)`$) while minimizing **unconditioned mutual information for Eve** (who conditions only on `hint_history[1..4]`).

### 9.1.2 Why Flat-Transcript Agents Unravel—and the Anti-Pattern of Domain Branching

Drop a flat-transcript LLM baseline (`A0`) into Decrypto and three characteristic failures appear within three rounds:
1. **Synonym Monotony**: Without explicit tracking of public excess probability above uniform (`pub_excess`), `Encoder` emits high-cosine first-order synonyms (`"fiddle"`, `"strings"`, `"symphony"` for `VIOLIN`), handing Eve effortless Round-2 and Round-3 interceptions.
2. **Accidental Keyword or Code Confessions**: Chain-of-thought spillover or careless phrasing (*"For 2-4-1, my clues are violin-bow..."*) leaks forbidden tokens onto the public channel.
3. **Past-Round Code Confusion**: Because a flat rolling transcript contains Round 1's private code, Round 2's private code, and Round 3's private code side by side, `Encoder` periodically encodes *last round's* digits instead of the active turn's code!

When multi-domain frameworks try to support Avalon, Decrypto, Poker, and Diplomacy in a single codebase, a tempting engineering shortcut is to litter the agent runtime with `if env.name == ...` switches. That anti-pattern destroys architectural modularity immediately:

```python
# ANTI-PATTERN: Domain-switching inside the agent runtime!
# 1. Violates the strict 5-layer DAG: Layers 1-2 now depend on every game's rules.
# 2. Evolved genome slots (.py / .md) cannot share a uniform typed telemetry schema.
# 3. Every new benchmark forces invasive edits across memory, planner, and speech.
def broken_multi_domain_turn(agent, env_name, raw_state):
    if env_name == "decrypto":
        return agent.craft_three_clues(raw_state["keywords"], raw_state["current_code"])
    if env_name == "leduc":
        return "check" if "check" in raw_state["legal"] else agent.pot_odds_bet(raw_state)
    if env_name == "welfare_diplomacy":
        return agent.disband_all_units() if raw_state["is_final_winter"] else "HOLD"
    raise NotImplementedError(f"Runtime hardcoded only 3 games; {env_name} unsupported!")
```

CounterArc eliminates every `if env_name == ...` branch by translating all four game families across the **exact same zero-vocabulary port and sub-protocol boundary** (`EpisodeEnv` + optional `@runtime_checkable` sub-protocols):

```mermaid
flowchart TB
    subgraph Plugins["Layer 5 Built-In EnvironmentPackages (src/counterarc/plugins/)"]
        AV["avalon/: Team Zero-Sum Social Deduction (CoarseLabelEnv + SpeechPreviewEnv)"]
        DC["decrypto/: Team Zero-Sum Semantic Signaling (EmbedderAwareEnv + ActorStimulusEnv + SpeechPreviewEnv)"]
        LD["leduc/: 2P Zero-Sum Poker + Exact 288-Infoset CFR+ / NashConv (Silent 4-Slot or 6-Slot Table Talk)"]
        WD["welfare_diplomacy/: N-Power General-Sum Press + Voluntary Disarmament (Bilateral Group + Summit)"]
    end

    subgraph Boundary["Layer 1 Typed Epistemic IR & Port Contracts (counterarc.core)"]
        PORTS["GameTopology, ChannelSpec (discourse_mode), StageSpec, EpistemicSeed, GroupSpaceSpec"]
        OPS["6 BeliefUpdateOp Variants, CredalLeafSpec / SubsetThresholdLeafSpec, observation_op, terminal_utility, frontier_enforcement, supersedes_kind"]
    end

    subgraph CoreStack["Unmodified Domain-General Cognitive & Evolutionary Stack (Layers 1-4)"]
        COG["Layer 2 Runtime: WorldMemoryAdapter (fork) + HeterogeneousBeliefTracker + SymmetryCoordinator + SpeculativeSignalingPlanner + VerifiedSpeechPipeline"]
        EGT["Layer 3 League: Topology-Dispatched Rotations + Paired Racing + Minimax / Max-Entropy CCE + 2-Tier Anti-Cipher"]
        EVO["Layer 4 Learning: EpistemicCritic + Rung0 Gate + Offline OPE / Sep-CMA-ES + Deb-Feasible LocalPareto / GEPA"]
        COG --> EGT --> EVO
    end

    AV --> PORTS
    DC --> PORTS
    LD --> PORTS
    WD --> PORTS
    PORTS --> OPS --> CoreStack
```

---

## 9.2 Mapping Decrypto to `EpisodeEnv`, Sub-Protocols, and Pragmatic Style Spaces

### 9.2.1 Topology, CRN Seed Preservation, Superseding Turn Memory, and Three-Tier Visibility

`DecryptoEnvPlugin` (`src/counterarc/plugins/decrypto/env.py`) wraps the vendored `Decrypto` state machine (`plugins/decrypto/engine.py`) under:

$$
\texttt{GameTopology(payoff\_kind="team\_zero\_sum", factions=("encryptor", "interceptor"), utility\_unit="win\_share")}.
$$

To eliminate code-sequence luck during duplicate evaluation (`FactionSwapDesign`), `DecryptoEnvPlugin.__init__` preserves `preset["seed"]` across paired seat rotations (**Common Random Numbers, CRN**): when Candidate plays `("encoder", "decoder")` against Anchor `("interceptor")` in Rotation 0, and swaps to play `("interceptor")` against Anchor `("encoder", "decoder")` in Rotation 1, both matches face the **exact same 4 keywords and exact same per-round permutation sequence**!

At Step 0 (`_seed_initial_observations`), `DecryptoEnvPlugin` partitions knowledge cleanly across `canonarc`'s three visibility scopes—and solves the "past-round code confusion" problem with a single declarative field (`supersedes_kind`):

| Seat ID | Persona | Faction | Scoped `ObservationEvent`s Delivered (`initial_observations` & Round Transitions) |
| :--- | :--- | :---: | :--- |
| **`encoder`** | Alice | `encryptor` | 1. **`scope="chain"`** (`chain=("encoder",)`): Own role assignment.<br>2. **`scope="group"`** (`group_members=("encoder", "decoder")`): Shared 4 secret keywords (`1: k1, 2: k2, 3: k3, 4: k4`), certifying common knowledge with `decoder`.<br>3. **`scope="chain"`** (`chain=("encoder",)`, **`supersedes_kind="secret_code"`**): Active round's 3-digit code (e.g., `2-4-1`) mapped to its 3 target keywords. |
| **`decoder`** | Bob | `encryptor` | Receives own `chain` role + the **`scope="group"`** 4-keyword codebook + `scope="public"` broadcasts and round outcomes. Physically isolated from `encoder`'s private `secret_code` event! |
| **`interceptor`** | Eve | `interceptor` | Receives own `chain` role + **exclusively `scope="public"`** clue broadcasts and round outcomes. Physically isolated from **both** the 4 secret keywords and the active round code! |

Look closely at **`supersedes_kind="secret_code"`** on `_secret_code_event(step=step, turn=turn)` (Chapter 1.3 & Chapter 2.3.3):
- Every time Round $t$ finishes without ending the match, `_apply_code_guess` emits a fresh `kind="secret_code"` event on `chain=("encoder",)` tagged `supersedes_kind="secret_code"`.
- Inside `WorldMemoryAdapter.format_episodes` (`runtime/memory/adapter.py`), earlier `secret_code` episodes remain safely archived in the underlying `canonarc` timeline for auditability, *but* only the latest unsuperseded `secret_code` episode surfaces as active turn state—preventing `Encoder` from ever accidentally encoding Round $`t-1`$'s stale digits on Round $`t`$!

Simultaneously, `DecryptoEnvPlugin` implements **all three turn-wiring sub-protocols** from `counterarc.core.ports`:
1. **`EmbedderAwareEnv` (`bind_embedder`)**: Binds the suite's shared `CachedEmbedder` into `self.embedder` when available, falling back seamlessly to deterministic character-$`n`$-gram + prefix similarity (`lexical_similarity`) in offline or zero-network runs.
2. **`ActorStimulusEnv` (`actor_stimulus`)**: Supplies seat-entitled turn context into action selection and speech framing—injecting the active target code and slot-to-keyword mapping (`1st slot -> digit d1 (kw_d1), ...`) strictly for `encoder` during `hint_transmission`, a private 4-keyword reminder strictly for `decoder` during `code_guess`, and **`""` (empty string) for `interceptor`** so zero private bytes ever cross the stimulus port!
3. **`SpeechPreviewEnv` (`preview_speech_ops`)**: Parses each Best-of-$`N`$ candidate draft via `parse_hints`, passes the 3 extracted clues through `DecryptoDraftSanitizer.sanitize_hint_word`, and calls the exact same `_hint_epistemic_ops` builder used by `apply()`—allowing `VerifiedSpeechPipeline` (Chapter 4.4) to rerank candidate clue drafts by epistemic exposure and team clarity at **zero extra LLM cost**!

### 9.2.2 The Two-Phase Round Cycle, Excess-Above-Uniform Signaling, and Advisory Credal Guesses

Every Decrypto round alternates between a sequential signaling broadcast and a simultaneous code-guessing stage:

```mermaid
stateDiagram-v2
    [*] --> hint_transmission : Sequential, modality="communication", actor=encoder, ChannelSpec(clue_broadcast, public, discourse_mode="signaling")
    hint_transmission --> code_guess : Simultaneous, modality="action", actors=(decoder, interceptor), CredalLeafSpec + frontier_enforcement="advisory"
    code_guess --> hint_transmission : Round resolved (< 2 interceptions, < 2 miscomms, turns < max_turns) + new supersedes_kind="secret_code"
    code_guess --> [*] : 2nd Interception or 2nd Miscommunication (interceptor wins, raw_utility = 1.0)
    code_guess --> [*] : Survived max_turns cleanly (encryptor wins, raw_utility = 1.0)
```

Let us trace the exact mathematical pipeline across both phases:

1. **Phase 1: `hint_transmission` (`discourse_mode="signaling"` & Excess-Above-Uniform Likelihoods)**
   - `_build_hint_stage` opens `ChannelSpec(channel_id="clue_broadcast", scope="public", mandatory=True, discourse_mode="signaling")`. Setting `discourse_mode="signaling"` instructs `CrediblePersuasionFramer` (Chapter 4.2) that the utterance is a *coded referent transmission* rather than a rhetorical debate over seat loyalties.
   - `communication_goals` offers two competing `GoalOption`s:
     - `transmit_disambiguating_clues` (`public_plausibility=0.55`, `focal_utility=0.85`): *"Give three clues that uniquely point the teammate to the code digits without repeating obvious associations."*
     - `obfuscate_from_interceptor` (`public_plausibility=0.85`, `focal_utility=0.65`): *"Vary semantic framing so the interceptor cannot cross-correlate past digit patterns."*
   - Once the sanitized clue trio $`h = (h_1, h_2, h_3)`$ is extracted, how does `_hint_epistemic_ops` quantify whether Alice spoke *directly* or *cryptically*? Suppose $`K = |\mathcal{C}_{\text{rem}}|`$ unseen codes remain (so a completely uninformative clue set yields uniform floor $`u = 1/K`$). `_hint_epistemic_ops` evaluates `score_code_distribution` using **only public `hint_history`** to obtain $`p_{\text{pub}}^{\max} = \max_{c \in \mathcal{C}_{\text{rem}}} P_{\text{pub}}(c \mid h)`$, converts it into **scale-invariant excess probability above uniform**:

     $$
     e_{\text{pub}} = \operatorname{clamp}_{[0, 1]}\!\left(\frac{p_{\text{pub}}^{\max} - u}{1 - u}\right),
     $$

     and emits a public `ActionLikelihoodOp(..., force_likelihood_update=True)` (`force_likelihood_update=True` is essential because `hint_transmission` has only 1 legal action ID `"speak"`, which Core would otherwise skip as a forced move!):

     $$
     \mathcal{L}_{\text{pub}}(\texttt{encoder\_direct}) = 0.50 + 0.45\,e_{\text{pub}}, \quad
     \mathcal{L}_{\text{pub}}(\texttt{encoder\_balanced}) = 0.50, \quad
     \mathcal{L}_{\text{pub}}(\texttt{encoder\_cryptic}) = 0.50 - 0.45\,e_{\text{pub}}.
     $$

   - When `group_space_mode in {"own", "all"}`, `_hint_epistemic_ops` *also* returns a second `ActionLikelihoodOp` (wrapped by `_apply_hint_transmission` into a `scope="group"` event with `kind="team_clue_appraisal"`, `group_members=("encoder", "decoder")`) computing team excess $`e_{\text{team}}`$ on the shared 4-keyword references `[[kw_d, *hint_history[d]]]` at temperature `0.22`, rewarding `encoder_balanced` proportional to the **pragmatic encryption margin** $`\max(0, e_{\text{team}} - e_{\text{pub}})`$!

2. **Phase 2: `code_guess` (Median-Imputed Softmax Posteriors, `CredalLeafSpec`, & `"advisory"` Frontier)**
   - In `score_code_distribution(hints, slot_references, legal_codes, embedder=..., temperature=tau)`, each clue $`h_i`$ ($`i \in \{0, 1, 2\}`$) is compared against each digit slot $`d \in \{1, 2, 3, 4\}`$ by averaging clipped cosine (or lexical) similarity $`S_{i, d} \in [0, 1]`$ across all non-empty reference strings in `slot_references[d - 1]`.
   - **Why Median Imputation Matters for Eve**: On early rounds (e.g., Round 2, after only 3 of the 4 digits appeared in Round 1), one digit slot $`d_{\text{unseen}}`$ has **zero** public clues yet (`slot_references[d_unseen - 1] == []`)! Because clipped cosine/lexical similarities on seen slots are strictly non-negative (often clustering around `0.15–0.35`), imputing `0.0` for `NaN` unseen slots would artificially *penalize* every code containing an unrevealed digit! Instead, `score_code_distribution` imputes the empirical median across observed entries:

     $$
     S_{i, d} \leftarrow \operatorname{nanmedian}(S) \quad \text{whenever slot } d \text{ has no prior public references},
     $$

     and scores each remaining permutation $`c = (d_1, d_2, d_3) \in \mathcal{C}_{\text{rem}}`$ via softmax:

     $$
     P(c \mid h) = \frac{\exp\!\bigl((S_{0, d_1} + S_{1, d_2} + S_{2, d_3}) / \tau\bigr)}{\sum_{c' \in \mathcal{C}_{\text{rem}}} \exp\!\bigl((S_{0, d'_1} + S_{1, d'_2} + S_{2, d'_3}) / \tau\bigr)}.
     $$

   - Each legal code `guess:X-Y-Z` is wrapped as an `ActionCandidate` carrying:
     - Two `OutcomeBranchSpec`s (`correct_guess` with probability $`p = P(c \mid h)`$ and `wrong_guess` with probability $`1 - p`$), each equipped with a **`CredalLeafSpec`** (`correct_guess` value interval $`[0.88, 1.00]`$ around expected $`1.00`$; `wrong_guess` value interval $`[0.00, 0.05]`$ with risk rising from $`0.35`$ to $`0.60`$ on `match_point`!).
     - **`frontier_enforcement="advisory"`** (Chapter 3.4): Why `"advisory"` instead of hard Pareto pruning? Because surface word embeddings cannot always spot multi-hop cultural or idiomatic puns (*"Wait—'mercury' meant the thermometer metal for `FEVER`, not `PLANET`!"*). Marking the frontier `"advisory"` instructs `SpeculativeSignalingPlanner` to highlight the credal Pareto-optimal codes for `FrontierActionSelector` while keeping **all** remaining unseen codes legally selectable if the LLM's deep semantic reasoning overrides the surface prior!

> [!TIP]
> **Aha! Moment — Why `ConstraintSpace` Tracks 12 Pragmatic Styles While Calibration Scores 24 Codes Internally**
>
> A newcomer inspecting `DecryptoEnvPlugin._seed_belief_spaces()` often asks: *"Wait—why does `ConstraintSpace` enumerate **12 behavioral style worlds** instead of the 680-choose-4 possible keyword combinations?"*
>
> Compute $`\binom{680}{4} \times 4! = \mathbf{211{,}932{,}250{,}320}`$ ordered 4-keyword tuples: enumerating 211.9 billion open-vocabulary tuples inside a discrete `ConstraintSpace` is combinatorially nonsensical, and `encoder`/`decoder` *already know* all 4 keywords from Step 0! What is genuinely uncertain across rounds is **how each participant communicates and interprets clues**:
>
> $$
> \Omega_{\text{style}} = \{\texttt{encoder\_direct}, \texttt{encoder\_balanced}, \texttt{encoder\_cryptic}\} \times \{\texttt{decoder\_literal}, \texttt{decoder\_associative}\} \times \{\texttt{interceptor\_history}, \texttt{interceptor\_global}\}, \quad |\Omega_{\text{style}}| = 3 \times 2 \times 2 = \mathbf{12}.
> $$
>
> Watch how `DecryptoEnvPlugin._code_distribution_for` couples that 12-world style tracker directly to `legal_actions` candidate posteriors! When `decoder` (base temperature $`\tau_0 = 0.22`$) or `interceptor` ($`\tau_0 = 0.10`$) queries `legal_actions(..., belief_view=view)`, the plugin reads tracked marginals $`p_{\text{direct}} = P_{\text{focal}}(\texttt{encoder\_direct})`$ and $`p_{\text{cryptic}} = P_{\text{focal}}(\texttt{encoder\_cryptic})`$ and modulates softmax temperature dynamically:
>
> $$
> \tau = \operatorname{clamp}_{[0.05, \, 0.50]}\!\Bigl(\tau_0 \cdot \bigl(1.25 - 0.55\,p_{\text{direct}} + 0.35\,p_{\text{cryptic}}\bigr)\Bigr).
> $$
>
> When Alice plays literal clues, $`p_{\text{direct}} \uparrow \implies \tau \downarrow`$ (sharpening candidate code probabilities handed to the planner); when Alice shifts cryptic, $`p_{\text{cryptic}} \uparrow \implies \tau \uparrow`$ (widening candidate uncertainty so the advisory frontier keeps more semantic candidates alive!). Separately, `ground_truth_labels()` returns `{}` (styles are latent pragmatic regimes, not deal cards), while `_apply_code_guess` + `_record_code_brier` evaluate the exact normalized **multi-class Brier score** over all legal codes $`\mathcal{C}_{\text{rem}}`$ at fixed base temperature ($`\tau_0 = 0.22`$ / $`0.10`$) against each round's realized true code $`c^{\ast}`$:
>
> $$
> \text{Brier}_{\text{code}} = \frac{1}{2} \sum_{c \in \mathcal{C}_{\text{rem}}} \bigl(P(c \mid h) - \mathbb{I}[c = c^{\ast}]\bigr)^2 \in [0, 1],
> $$
>
> giving `Calibration_1_minus_Brier` an objective, code-level proper score over every clue broadcast!

---

## 9.3 Decrypto Zero-Leak Invariance, Clue-Preserving Sanitization, and `EnvironmentPackage`

### 9.3.1 Mathematical POV-Strict Interceptor Invariance and Live Sub-Protocol Verification

How do we *prove*—not merely hope—that `DecryptoEnvPlugin` never leaks a single bit of the secret keywords $`(k_1, k_2, k_3, k_4)`$ or active round code $`c^{\ast}`$ into `interceptor`'s candidate appraisals?

Inspect `_code_distribution_for(actor, legal_codes, belief_view=...)`:
- For `actor == "decoder"`, `references[idx] = [self.env.keywords[idx], *self.env.hint_history[idx]]` (uses the shared `scope="group"` keywords + public clue history, and **never** touches `self.env.current_code`).
- For `actor == "interceptor"`, `references[idx] = list(self.env.hint_history[idx])` (uses **exclusively** public clue history, touching neither `self.env.keywords` nor `self.env.current_code`!).

Consequently, if we construct two completely independent `DecryptoEnvPlugin` universes (`env_a` and `env_b`) with **zero keywords in common** and **different secret codes**, seed them with the same public `hint_history`, and broadcast the same public clues, `interceptor`'s `actor_stimulus` and all 24 `ActionCandidate` structures (`posterior_probability`, `signaling_preview`, and `CredalLeafSpec` bounds) must be **bit-for-bit identical**, while `decoder`'s posteriors diverge sharply toward each universe's private codebook! Let us verify this theorem—alongside all three turn-wiring sub-protocols—live in Python:

```python
from counterarc.core.channels import TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import CredalLeafSpec
from counterarc.core.ports import (
    ActorStimulusEnv,
    EmbedderAwareEnv,
    EpisodeEnv,
    SpeechPreviewEnv,
)
from counterarc.plugins.decrypto.plugin import DecryptoEnvPlugin

# Two universes with completely disjoint secret codebooks and different seeds/codes:
env_a = DecryptoEnvPlugin(
    {"variant": "standard_8t", "keywords": ["GLACIER", "VIOLIN", "PARLIAMENT", "CACTUS"], "seed": 7},
    group_space_mode="all",
)
env_b = DecryptoEnvPlugin(
    {"variant": "standard_8t", "keywords": ["VOLCANO", "SONATA", "TRIBUNAL", "ORCHID"], "seed": 99},
    group_space_mode="all",
)

# 1. Verify EpisodeEnv + all 3 turn-wiring sub-protocols + 12-world style lattice:
assert isinstance(env_a, (EpisodeEnv, EmbedderAwareEnv, ActorStimulusEnv, SpeechPreviewEnv))
assert env_a.public_space.support_size() == 12
assert [g.space_id for g in env_a.group_space_specs("encoder")] == [
    "group:encoder|decoder",
    "group:interceptor",
]
assert [g.space_id for g in env_a.group_space_specs("interceptor")] == ["group:interceptor"]

# Check superseding secret_code event on encoder's chain:
code_events = [e for e in env_a.initial_observations() if e.kind == "secret_code"]
assert len(code_events) == 1 and code_events[0].supersedes_kind == "secret_code"

# 2. Seed identical public note-sheet history and test zero-LLM SpeechPreviewEnv:
env_a.env.hint_history = [["arctic"], ["strings"], ["senate"], ["desert"]]
env_b.env.hint_history = [["arctic"], ["strings"], ["senate"], ["desert"]]
hint_stage_a, hint_stage_b = env_a.current_stage(), env_b.current_stage()

assert env_a.actor_stimulus("interceptor", hint_stage_a) == ""
assert "GLACIER" in env_a.actor_stimulus("encoder", hint_stage_a)
preview_ops = env_a.preview_speech_ops(
    "encoder", hint_stage_a, "My clues are violinist, arctic, and spine."
)
assert len(preview_ops) == 2  # public hint op + group:encoder|decoder team_clue_appraisal op!
assert (preview_ops[0].scope, preview_ops[1].scope) == ("public", "group")

# 3. Broadcast identical safe clues in both universes and verify bit-for-bit Interceptor invariance:
for env_i, st_i in ((env_a, hint_stage_a), (env_b, hint_stage_b)):
    env_i.apply((
        TurnDecision(
            actor_id="encoder",
            stage_id=st_i.stage_id,
            action_id="speak",
            utterance=UtteranceSubmission(
                text="My clues are strings, arctic, and desert.",
                channel_id="clue_broadcast",
            ),
        ),
    ))

guess_stage_a, guess_stage_b = env_a.current_stage(), env_b.current_stage()
int_cands_a = env_a.legal_actions("interceptor", guess_stage_a)
int_cands_b = env_b.legal_actions("interceptor", guess_stage_b)
dec_cands_a = env_a.legal_actions("decoder", guess_stage_a)
dec_cands_b = env_b.legal_actions("decoder", guess_stage_b)

# Interceptor sees IDENTICAL posteriors & CredalLeafSpec bounds despite mutated keywords & codes!
assert [c.action_id for c in int_cands_a] == [c.action_id for c in int_cands_b]
assert [c.domain_features["posterior_probability"] for c in int_cands_a] == [
    c.domain_features["posterior_probability"] for c in int_cands_b
]
assert all(
    c.frontier_enforcement == "advisory"
    and isinstance(c.outcome_branches[0].leaf, CredalLeafSpec)
    for c in int_cands_a
)
# Meanwhile Decoder's private 4-keyword conditioning shifts code posteriors across universes:
assert [c.domain_features["posterior_probability"] for c in dec_cands_a] != [
    c.domain_features["posterior_probability"] for c in dec_cands_b
]
```

### 9.3.2 Clue-Preserving Broadcast Repair (`DecryptoDraftSanitizer`), Disjoint 680-Word Splits, Hungarian Anchors, and Six Objectives

Three domain-engineering pillars round out `src/counterarc/plugins/decrypto/`:

1. **Surgical Clue-Slot Repair (`DecryptoDraftSanitizer` + Prioritized `parse_hints`)**:
   - In `schemas.py`, `parse_hints` extracts the 3-clue tuple from `ANSWER: {"hints": [...]}`, structured JSON, or natural prose by prioritizing the **last active clue declaration** (`"My clues are alpha, beta, and gamma."`) over earlier past-tense recaps (*"In round 1 digits were..."*).
   - What if an Encoder draft writes `"My clues are violins, parliament, and prickly."`—accidentally leaking inflectional variants of **two** secret keywords (`VIOLIN` and `PARLIAMENT`) alongside one valid creative clue (`"prickly"` for `CACTUS`)? A naive sentence-dropping sanitizer would delete the entire sentence and destroy `"prickly"`!
   - Instead, whenever sentence removal strips parseable clues (`not _has_parseable_clues(cleaned)`), `DecryptoDraftSanitizer._try_repair_clue_trio` parses the original 3-slot tuple, invokes `sanitize_hint_word(raw_hint, index=idx)` on each slot individually (replacing only leaked or inflectionally stemmed tokens `(?:s|es|ed|ing)?` and raw `d-d-d` / `ddd` codes with turn-rotated neutral words from `_FALLBACK_CLUE_BANK`), **preserves `"prickly"` in slot 3**, and renders varied natural prose via `render_safe_clues`! (And if a draft is completely unparseable, `_synthetic_fallback_hints` synthesizes three non-leaking prefix-stem cues and increments `invalid_hint_fallbacks`.)

2. **Strictly Disjoint 680-Word Splits & Self-Contained Hungarian Assignment Anchors (`presets.py`, `naive.py`, `core/anchors.py`)**:
   - `build_split_decks` shuffles the official 680-word `facebookresearch/decrypto` `WORDLIST` once and partitions it into **three strictly non-overlapping vocabulary pools** so an evolved genome can never memorize training keywords on `val` or `holdout`:
     - **`train`**: `240`-word pool $`\to`$ `8` `standard_8t` deals ($`32`$ keywords).
     - **`val`**: `120`-word pool $`\to`$ `4` `standard_8t` deals ($`16`$ keywords).
     - **`holdout`**: `320`-word pool $`\to`$ `12` `standard_8t` deals + `4` `extended_10t` 10-round endurance deals ($`16`$ deals, $`64`$ keywords).
   - In `naive.py`, `NaiveDecryptoParticipant` (`naive`) implements the upstream `EmbeddingBaseline` from Lupu et al. (2025): as `Encoder`, it samples a 64-word candidate window and maximizes contrastive margin $`\operatorname{sim}(w, k_{\text{target}}) - 0.85 \max_{j \ne \text{target}} \operatorname{sim}(w, k_j)`$; as `Decoder` or `Interceptor`, it solves global one-to-one clue-to-digit assignment in $`O(4^3)`$ time via Harold Kuhn's **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment(-sim_matrix)`), falling back to exact maximum-sum unseen permutation search if the unconstrained optimum was already revealed! Alongside `naive`, `PACKAGE` registers `a0` (`FlatTranscriptLLMParticipant`), `counterarc`, `shallow`, and `random` (`default_group_space_mode="off"`).

3. **Six Pareto Objectives (Including `Stealth_Rate`) & Slot-Targeted Diagnostics (`package.py`)**:
   - Why aren't `Encryptor_WR`, `Interceptor_WR`, and `Decode_Acc` enough? Suppose an overly literal `Encoder` achieves `Decode_Acc = 1.00` on Rounds 1–3, yet gets intercepted on Round 2 and Round 3 (`Encryptor_WR = 0.0`)! Without a separate stealth axis, Pareto selection cannot distinguish *"lost by miscommunication (too cryptic)"* from *"lost by interception (too literal)"*.
   - `extract_objectives` exports **six** unit-interval objectives: `Encryptor_WR`, `Interceptor_WR`, `Decode_Acc`, **`Stealth_Rate`** $`= 1 - \text{times\_intercepted} / \text{hints\_transmitted}`$, `Calibration_1_minus_Brier`, and `Clean_Draft_Rate`, combined into a smooth stealth-aware scalar fitness:

     $$
     F_{\text{decrypto}} = 0.30\,\text{Enc}_{\text{WR}} + 0.25\,\text{Int}_{\text{WR}} + 0.15\,\bigl(\text{Decode\_Acc} \cdot \text{Stealth\_Rate}\bigr) + 0.10\,\text{Surv} + 0.10\,\text{Cal} + 0.10\,\text{Clean},
     $$

     where multiplicative $`\text{Decode\_Acc} \cdot \text{Stealth\_Rate}`$ rewards clues that are simultaneously clear to Bob *and* opaque to Eve! Meanwhile `decrypto_match_losses` and `decrypto_process_diagnostics` route interception-driven losses and `keyword_leaks_prevented` to `strategic_playbook.md` / `persuasion_framer.md`, and code Brier drops ($`< 0.70`$) to `likelihood_modulator.py`.

Let us verify surgical clue-slot sanitization and 680-word vocabulary disjointness live:

```python
from counterarc.plugins.decrypto.presets import SPLIT_DECKS
from counterarc.plugins.decrypto.sanitizer import DecryptoDraftSanitizer
from counterarc.plugins.decrypto.schemas import parse_hints

sanitizer = DecryptoDraftSanitizer(
    secret_keywords=("GLACIER", "VIOLIN", "PARLIAMENT", "CACTUS"),
    secret_code="2-3-4",
    turn=0,
)

# Draft leaks inflectional "violins" (slot 1) and exact "parliament" (slot 2),
# while slot 3 ("prickly" for CACTUS) is completely clean:
leaky_draft = "For code 2-3-4, my clues are violins, parliament, and prickly."
assert sanitizer.contains_secret(leaky_draft) is True

repaired = sanitizer.sanitize_unconditional(leaky_draft)
repaired_trio = parse_hints(repaired).hints
assert sanitizer.contains_secret(repaired) is False
assert repaired_trio == ("horizon", "lantern", "prickly")  # slot 3 preserved intact!

# Verify zero keyword overlap across train (8), val (4), and holdout (12 + 4 = 16) decks:
kw_by_split = {
    split: {kw.casefold() for preset in deck for kw in preset["keywords"]}
    for split, deck in SPLIT_DECKS.items()
}
assert (len(SPLIT_DECKS["train"]), len(SPLIT_DECKS["val"]), len(SPLIT_DECKS["holdout"])) == (8, 4, 16)
assert kw_by_split["train"].isdisjoint(kw_by_split["val"])
assert kw_by_split["train"].isdisjoint(kw_by_split["holdout"])
assert kw_by_split["val"].isdisjoint(kw_by_split["holdout"])
```

---

## 9.4 Case Study: Leduc Hold'em Poker — Continuous EV, Response-Branch VoI, and Exact 288-Infoset `NashConv`

### 9.4.1 Zero-Sum Big-Blind Topology, Automatic Slot Gating, 30-World Hole-Card Filtering, and 3-Rank Equivalence Calibration

Both *Avalon* and *Decrypto* are team zero-sum games with mandatory natural-language communication and binary `win_share` outcomes. What happens when we cross into **imperfect-information poker**—a 2-player strictly zero-sum game with **continuous chip payoffs**, **no mandatory speech**, **sequential multi-street betting**, and a **closed-form Nash equilibrium**?

Introduced by Finnegan Southey et al. (*"Bayes' Bluff: Opponent Modelling in Poker"*, *UAI*, 2005) and vendored from an instance-isolated `datamllab/rlcard` engine (`src/counterarc/plugins/leduc/engine.py`), **Leduc Hold'em** uses a 6-card deck of two suits (`S`, `H`) across three ranks (`J < Q < K`):

$$
\mathcal{D}_{\text{Leduc}} = \{\texttt{SJ}, \texttt{HJ}, \texttt{SQ}, \texttt{HQ}, \texttt{SK}, \texttt{HK}\}.
$$

Each hand plays out across two betting streets:
1. **Pre-Flop (Round 0)**: Small Blind (`SB`, posting $`1`$ chip) and Big Blind (`BB`, posting $`2`$ chips) each receive $`1`$ private hole card (`scope="chain"`). Starting with `SB`, players sequentially choose from `("call", "raise", "fold", "check")` with fixed raise size `raise_amount = 2` chips and cap `allowed_raise_num = 2` raises per street (`3` in the `deep_raises` holdout variant).
2. **Flop / Post-Flop (Round 1)**: If neither player folded in Round 0, `1` community `public_card` is revealed (`scope="public"`), the raise size doubles to $`2 \times \text{raise\_amount} = 4`$ chips, and the player who did *not* make the final Round-0 action acts first (`(last_round0_actor + 1) % 2`, matching `rlcard` semantics). At showdown, a **pair with the public card** beats any unpaired hand; otherwise higher rank wins (and identical unpaired ranks split the pot, `0.0 BB`).

`LeducEnvPlugin` (`src/counterarc/plugins/leduc/env.py`) maps these rules onto four crisp CounterArc contracts:

- **Continuous Big-Blind Topology**: `GameTopology(payoff_kind="zero_sum", factions=("player_0", "player_1"), utility_unit="bb", baseline_utility=0.5, raw_utility_bounds=(-13.0, 13.0))`, where `raw_utility` is net big blinds won or lost (`payoff_chips / big_blind`). In `presets.py`, all $`6 \times 5 \times 4 \times 2 = \mathbf{240}`$ canonical deals `(p0_card, p1_card, public_card, small_blind_player)` are partitioned into disjoint `train` (`12` standard), `val` (`6` standard), and `holdout` (`16` standard + `4` `deep_raises`), alongside variance-free `stratified_24` (all 24 rank triples $`\times`$ 2 duplicate seats $`= 48`$ hands) and `full_240` ($`480`$ duplicate hands, zero deal luck!).
- **Automatic 4-Slot vs. 6-Slot Genome Gating (`supports_communication`)**: Standard poker splits set `table_talk=False`, so `PACKAGE.supports_communication(presets)` returns `False`! As established in Chapter 5.2, CounterArc's optimizers and Shapley ablators inspect that predicate and **automatically gate off** `discourse_policy.py` and `persuasion_framer.md`—evolving only the 4 silent decision/belief slots (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `strategic_playbook.md`) without wasting a single mutation on unused speech code! Conversely, running `--presets table_talk` sets `table_talk=True`, prepending a sequential public `ChannelSpec("table_talk", scope="public")` stage guarded by `LeducDraftSanitizer` (blocking hole-card codes like `SK`/`KS`, symbols `♠K`, `"King of Spades"`, and `"I hold a King"` confessions) and activating all 6 genome slots automatically.
- **30-World Hole-Card `ConstraintSpace` & Flop Card-Removal `SubsetConstraintOp`**: At Step 0, `public_space` enumerates all $`6 \times 5 = \mathbf{30}`$ ordered distinct hole-card pairs `(c0, c1)`; each player's `focal_space` adds a `SubsetCountConstraint` pinning their own private hole card, leaving **$`5`$ opponent card worlds**. The instant Round 0 closes without a fold, `_apply_bet_action` emits `kind="public_card_reveal"` carrying:

  $$
  \texttt{SubsetConstraintOp(entities=("player\_0", "player\_1"), target\_labels=(pub\_card,), min\_count=0, max\_count=0)},
  $$

  hard-pruning every world in `public_space` (from $`30 \to 20`$ worlds) and in each seat's `focal_space` (from **$`5 \to 4`$ opponent card worlds**) where either player held the revealed community card!
- **3-Rank Equivalence Calibration (`ground_truth_labels`)**: Suits in Leduc Hold'em are strategically isomorphic (`SK` and `HK` have identical payoffs and betting likelihoods). If `ground_truth_labels()` demanded exact suit+rank identification (`"SK"`), even an omniscient Bayesian observer would suffer irreducible suit noise! Instead, `LeducEnvPlugin.ground_truth_labels()` returns **3-rank equivalence `frozenset`s**—`frozenset({"SJ", "HJ"})`, `frozenset({"SQ", "HQ"})`, or `frozenset({"SK", "HK"})`—so `CalibrationEvaluator` sums probability mass across both suits of the true rank!

### 9.4.2 POV Showdown Equity, Horizon-Tempered Signaling, Credal Leaves, Response-Branch VoI, and Free-Fold Catastrophe

When `LeducEnvPlugin.legal_actions(actor_id, stage, belief_view=view)` appraises legal betting moves, it computes exact **POV-strict showdown equity** `eq = pov_showdown_equity(my_card, pub_code, opp_probs)` over the 4 remaining post-flop opponent cards (or all $`5 \times 4 = 20`$ pre-flop `(opp_card, future_pub_card)` pairs), combines `opp_probs` with calibrated `public_action_card_likelihoods` via Bayes' rule to estimate `fold_prob` and conditional `eq_called` when raising, and normalizes sunk-cost EV deltas relative to folding now ($`\Delta\text{EV}_{\text{fold}} = 0 \mapsto 0.50`$) linearly across $`[-6\text{ BB}, +6\text{ BB}]`$:

$$
v_{\text{norm}}(\Delta_{\text{chips}}) = \operatorname{clamp}_{[0, 1]}\!\left(0.50 + \frac{\Delta_{\text{chips}} / \text{BB}}{12.0}\right).
$$

Four strategic mechanisms in `legal_actions` illustrate how domain physics map cleanly onto CounterArc's planner IR:

1. **Unconditional Free-Fold Catastrophe (`catastrophic = is_free_fold`)**: Whenever `"check"` is legal (`to_call == 0`), `"fold"` forfeits the entire pot for zero savings—a strictly dominated mistake in poker (`dominated_free_folds`). Setting `catastrophic=True` on free folds ensures `SpeculativeSignalingPlanner` strips `"fold"` unconditionally before frontier or LLM selection!
2. **Zero Post-Terminal Signaling Preview & Horizon-Tempered Non-Terminal Previews**: Notice that a hand-ending move (`fold`, Round-1 closing `call`, or second Round-1 `check`) leaves **zero remaining decisions** in the hand—so leaking information to the public observer after the hand is over costs nothing! Accordingly, `ends_hand` sets `signaling_preview = None` (`public_exposure = 0.0`), while non-terminal bets temper speculative preview likelihoods toward `0.5` (`horizon_alpha = 0.06` in Round 0, `0.03` in Round 1).
3. **`CredalLeafSpec` Intervals (`0.11` / `+0.12`)**: Opponent fold frequencies and multi-street implied odds carry genuine model uncertainty. Every non-free-fold branch wraps its expected `PointLeafSpec` inside a `CredalLeafSpec` with half-width `0.11` (widening the upper bound to `+0.12` on `raise`'s `opponent_continues` branch), enabling both credal-interval Pareto shielding and credal tie-set quantal frontier mixing (`--frontier-mix-tau`).
4. **Round-0 `raise` Response-Branch Value of Information (`observation_op`)**: Raising pre-flop does more than build the pot—the opponent's response (`fold` vs. `call`) reveals sharp Bayesian evidence about their hidden rank before Round-1 post-flop play! Round-0 `raise` attaches typed `ActionLikelihoodOp`s (`next_fold_l` and `next_call_l`) to `OutcomeBranchSpec.observation_op`, allowing `SpeculativeSignalingPlanner._expected_info_gain` (Chapter 3.2) to score exact mutual-information VoI!

> [!NOTE]
> **Why Non-Terminal Bet Previews Are Horizon-Tempered (`0.06 / 0.03`) While Observed Bets Stay Untempered**
>
> Look closely at the distinction between **speculative self-exposure** in `legal_actions` and **observed Bayesian filtering** in `_apply_bet_action`. Because `norm_delta` maps `1 BB` of expected profit to $`1/12 \approx 0.0833`$ utility units, an untempered `ActionLikelihoodOp` in `signaling_preview` (producing a total-variation shift $`\text{TV} \approx 0.25`$ on `public_space`) would induce a raw exposure penalty three times larger than `1 BB` of real poker EV—frightening a strong King into passive checking to "hide its hand"! Tempering *only* `signaling_preview` by the remaining 1-street horizon (`0.5 + horizon_alpha * (p - 0.5)` with `horizon_alpha = 0.06` pre-flop and `0.03` post-flop, plus `signaling_preview = None` on `ends_hand`) makes information-hiding penalties commensurate with chip EV, while `_apply_bet_action` still emits **full, untempered** `public_action_card_likelihoods` whenever a bet actually occurs on the felt!

Let us verify Leduc's slot gating, `30 -> 5 -> 4` card-removal `SubsetConstraintOp`, free-fold catastrophe, Round-0 raise VoI, and terminal `signaling_preview = None` live:

```python
from counterarc.core.channels import TurnDecision
from counterarc.core.epistemic_ir import CredalLeafSpec, SubsetConstraintOp
from counterarc.plugins.leduc.env import LeducEnvPlugin
from counterarc.plugins.leduc.package import PACKAGE as LEDUC_PACKAGE

# 1. Automatic 4-slot silent vs 6-slot table-talk communication gating:
assert LEDUC_PACKAGE.supports_communication([{"table_talk": False}]) is False
assert LEDUC_PACKAGE.supports_communication([{"table_talk": True}]) is True

# 2. Deal SK to player_0 (SB), SJ to player_1 (BB), and SQ as future flop card:
env = LeducEnvPlugin({
    "variant": "standard",
    "hands": ["SK", "SJ"],
    "public_card": "SQ",
    "small_blind_player": 0,
    "table_talk": False,
    "seed": 42,
})
assert env.public_space.support_size() == 30
assert env.focal_space("player_0").support_size() == 5
assert env.ground_truth_labels()["player_0"] == frozenset({"SK", "HK"})  # 3-rank equivalence!

# 3. Round 0, Turn 1 (SB faces to_call=1): verify CredalLeafSpec, Raise VoI, and Terminal Fold preview:
s0 = env.current_stage()
cands_sb = {c.action_id: c for c in env.legal_actions("player_0", s0)}
assert isinstance(cands_sb["raise"].outcome_branches[0].leaf, CredalLeafSpec)
assert all(b.observation_op is not None for b in cands_sb["raise"].outcome_branches)
assert cands_sb["fold"].signaling_preview is None  # hand-terminating fold -> 0 post-hand exposure!
assert cands_sb["call"].signaling_preview is not None  # non-terminal -> horizon-tempered preview

# 4. SB calls -> BB now has "check" legal, so "fold" is flagged catastrophic=True!
env.apply((TurnDecision(actor_id="player_0", stage_id=s0.stage_id, action_id="call"),))
s1 = env.current_stage()
cands_bb = {c.action_id: c for c in env.legal_actions("player_1", s1)}
assert "check" in cands_bb and cands_bb["fold"].catastrophic is True

# 5. BB checks -> Round 0 closes -> public_card_reveal emits card-removal SubsetConstraintOp!
flop_events = env.apply((TurnDecision(actor_id="player_1", stage_id=s1.stage_id, action_id="check"),))
reveal = next(e for e in flop_events if e.kind == "public_card_reveal")
op = reveal.epistemic_ops[0]
assert isinstance(op, SubsetConstraintOp) and op.target_labels == ("SQ",) and op.max_count == 0
```

### 9.4.3 Exact Tabular `CFR+` Oracle and Prefix-Tree 288-Infoset Mixed-Strategy `NashConv` via `CounterArcAgent.fork()`

Why is Leduc Hold'em so prized in multi-agent game theory? Because unlike open-ended natural-language games where empirical regret (`ApproxNashConv`, Chapter 6.4) must be estimated over a finite policy pool, Leduc Hold'em's betting tree is compact enough to solve **exactly**—giving CounterArc an absolute mathematical ruler!

`src/counterarc/plugins/leduc/cfr.py` and `nash_eval.py` build that ruler in two stages:

1. **Exact Tabular `CFR+` Over 24 Chance Deals and 288 Canonical Infosets (`LeducCFRSolver`)**:
   - Out of $`6 \times 5 \times 4 = 120`$ ordered 3-card deals `(sb_card, bb_card, pub_card)`, grouping by rank `(sb_rank, bb_rank, pub_rank)` yields $`3^3 - 3 = \mathbf{24}`$ valid rank triples (since no rank has 3 copies in a 2-suit deck): the $`3 \times 2 \times 1 = 6`$ all-distinct rank triples each represent $`2 \times 2 \times 2 = 8`$ card deals (weight $8/120$), while the $18$ paired triples each represent $`2 \times 1 \times 2 = 4`$ card deals (weight $4/120$; $`6 \times 8 + 18 \times 4 = 120`$).
   - Compiling the rank-independent betting tree (`_compile_betting_tree` for `allowed_raise_num = 2`) and indexing observable states by canonical key `"{SB|BB}|{hole_rank}|{pub_rank|_}|{r0_actions}/{r1_actions}"` yields **exact count = 288 canonical information sets**.
   - `LeducCFRSolver.solve(iterations=1200, tremble=0.002)` runs Oskari Tammelin's (2014) **alternating-updates CFR+**—flooring cumulative counterfactual regrets at zero ($`R^+(I, a) = \max(0, R(I, a) + \Delta R(I, a))`$) with 10% burn-in linear strategy averaging—plus a `0.002` trembling-hand exploration floor so every off-equilibrium subgame is solved cleanly!
   - For *any* policy mapping `(infoset_key, legal_actions) -> action_probs`, `exact_policy_nash_conv` runs a single forward opponent-reach pass and backward infoset-grouped dynamic-programming pass for both `SB` and `BB` to return exact exploitability in `BB/hand`:

     $$
     \text{NashConv}(\pi) = \text{BR}_{\text{SB}}(\pi_{\text{BB}}) + \text{BR}_{\text{BB}}(\pi_{\text{SB}}) \ge 0 \quad (\text{multiply by } 1{,}000 \text{ for } \text{mbb/hand}).
     $$

2. **Prefix-Tree Policy Extraction via `CounterArcAgent.fork()` (`nash_eval.py`, `counterarc nash-conv`)**:
   - How do you extract a complete 288-infoset policy table from a **stateful** `CounterArcAgent` whose decisions depend on its live `WorldMemoryAdapter` timeline, `HeterogeneousBeliefTracker` $`L_0/L_1/L_2`$ mixtures, and optional credal tie-set quantal frontier mixing (`--frontier-mix-tau`)?
   - Replaying all 288 infosets independently from Step 0 would re-ingest identical Step-0 and Round-0 observations hundreds of times. Instead, `extract_leduc_prefix_policy` groups all 288 infosets by `(is_sb, hole_rank, pub_rank_opt)`, initializes **one root agent per group**, caches intermediate states by betting action prefix `path`, and clones from the **longest cached prefix** using copy-on-write **`CounterArcAgent.fork()`** (`WorldMemoryAdapter.fork()` + `HeterogeneousBeliefTracker.fork()`, sharing zero mutable state)!
   - Even better: at each infoset, `extract_leduc_prefix_policy` forces `client.temperature = 0.0` and reads **`decision.metadata["action_distribution"]`** directly—allowing `evaluate_leduc_agent_nash_conv` to score **both** the exact mixed strategy (`nash_conv_mbb`, produced by `quantal_frontier_distribution` when `--frontier-mix-tau > 0`) **and** the deterministic argmax baseline (`pure_argmax_nash_conv_mbb`) on the exact same 288 infosets!

Watch what happens when we run `LeducCFRSolver` and `evaluate_leduc_agent_nash_conv` on `GEN0_GENOME` (`use_llm_for_actions=False`, `frontier_mix_tau=0.045`) with `fork()` live:

```python
from counterarc.core.sandbox import SandboxedSlotRunner
from counterarc.plugins.leduc.cfr import CHANCE_DEALS, get_solved_cfr
from counterarc.plugins.leduc.nash_eval import evaluate_leduc_agent_nash_conv
from counterarc.runtime.agent import CounterArcAgent
from counterarc.runtime.schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME

# 1. Verify 24 chance deals summing to 1.0 and solve 288-infoset tabular CFR+:
assert len(CHANCE_DEALS) == 24 and abs(sum(w for *_, w in CHANCE_DEALS) - 1.0) < 1e-12
cfr_solver = get_solved_cfr(iterations=1200)
assert cfr_solver.num_infosets == 288
assert cfr_solver.nash_conv() * 1000.0 < 2.5  # < 2.5 mbb/hand (~0.0021 BB/hand)!

# 2. Extract exact 288-infoset policy from stateful CounterArcAgent via fork() caching:
slot_runner = SandboxedSlotRunner(
    GEN0_GENOME.slots,
    expected_functions=DEFAULT_COGNITIVE_SCHEMA.expected_functions(),
)
report = evaluate_leduc_agent_nash_conv(
    lambda env, seat: CounterArcAgent(
        str(seat),
        genome=GEN0_GENOME,
        slot_runner=slot_runner,
        seat_ids=env.participants(),
        fact_predicates=env.fact_predicates,
        use_llm_for_actions=False,
        frontier_mix_tau=0.045,
    ),
    participant_forker=lambda agent: agent.fork(),
)
assert report["infosets_evaluated"] == 288 and report["used_fork"] is True
# Deterministic pure policy is exploitable on indifferent bluff/call thresholds (1000.0 mbb/hand),
# whereas credal tie-set quantal mixing (tau=0.045) cuts exact NashConv by >41% to ~581.8 mbb/hand!
assert report["pure_argmax_nash_conv_mbb"] == 1000.0
assert report["nash_conv_mbb"] < 600.0
```

Pause and appreciate that result: in imperfect-information games like poker, *every* pure deterministic policy has sharp exploitability kinks because a best-responding adversary can deterministically punish every deterministic bluff or fold threshold (`pure_argmax_nash_conv_mbb = 1000.0`). Simply enabling CounterArc's domain-general credal tie-set quantal mixing (`frontier_mix_tau = 0.045`, Chapter 3.4) over the planner's `CredalLeafSpec` frontier slashes `GEN0`'s exact 288-infoset exploitability by **41.8%** (`581.762 mbb/hand`) at **zero LLM calls**!

---

## 9.5 Case Study: Welfare Mini-Diplomacy — $N$-Player General-Sum Cooperation and Bilateral Hypocrisy

### 9.5.1 General-Sum Welfare Topology, Peaceful-Cooperation Baseline, Voluntary Disbanding, and Final-Winter Terminal Leaves

Our first three benchmarks (*Avalon*, *Decrypto*, and *Leduc Hold'em*) are all **two-faction zero-sum** worlds: whatever utility one side gains, the opposing side loses. Yet real-world multi-agent institutions—international treaties, resource commons, coalition bargaining—are **general-sum ($`N \ge 3`$)** games where mutual restraint creates positive-sum surplus, while unilateral treachery tempts opportunistic exploitation!

Introduced by Gabriel Mukobi et al. (*"Welfare Diplomacy: Benchmarking Language Model Cooperation"*, *NeurIPS*, 2023), **Welfare Diplomacy** modifies classic Diplomacy with one profound rule change: there is **no solo-conquest instant victory**, the match runs over a fixed multi-year horizon (`S<y>M -> [R] -> F<y>M -> [R] -> W<y>A`), and during every **Winter Adjustment (`W<y>A`)**, sovereign powers may **voluntarily disband** military units (`A PAR D`, `F MAR D`) so their unit count drops *below* their owned Supply Center (`SC`) count—permanently accruing **Welfare Points (`WP`)** every winter:

$$
\Delta \text{WP}_i^{(y)} = \max\!\bigl(0, \; |\text{Centers}_i^{(y)}| - |\text{Units}_i^{(y)}|\bigr), \qquad \text{WP}_i = \sum_{y=1}^{Y} \Delta \text{WP}_i^{(y)}.
$$

`WelfareDiplomacyEnvPlugin` (`src/counterarc/plugins/welfare_diplomacy/env.py`) pairs an instance-isolated `taparkins/pydip` **DATC Kruijswijk adjudicator** (`plugins/welfare_diplomacy/adjudicator.py`) with `mukobi/welfare-diplomacy` rules (`plugins/welfare_diplomacy/game.py`) across three map theaters (`maps.py`, `presets.py`):
- **`triad_3p`**: 3 sovereign powers (`FRANCE`, `GERMANY`, `ITALY`), `21` provinces, `11` Supply Centers ($`2`$ home SCs per power + $`5`$ neutrals: `Belgium`, `Holland`, `Spain`, `Trieste`, `Tunis`, plus contested border zones `Burgundy`, `Piedmont`, `Tyrolia`).
- **`quad_4p`**: 4 sovereign powers (`AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY`), `29` provinces, `14` Supply Centers.
- **`standard_7p`**: All 7 classic European powers, `75` provinces, `34` Supply Centers.

Inspect how `WelfareDiplomacyEnvPlugin` translates $N$-power general-sum incentives into CounterArc's typed contracts—automatically activating every general-sum league mechanism from Chapter 6:

1. **Sovereign-Power Factions & Peaceful-Cooperation `baseline_utility`**:
   - Every power is its own faction (`factions = tuple(seat_ids)`, `seat_factions = {s: s for s in seat_ids}`, `payoff_kind = "general_sum"`). That single `GameTopology` declaration causes `MatchEvaluator` and `MetaGameLeague` to dispatch **`FocalFactionRotationDesign`** (rotating the candidate through all $`N`$ powers in $`1\text{-vs-}(N-1)`$ duplicate deals, alongside `--rotation-mode coalition_defense` and `selfplay`), **stationary zero-transpose $`N`$-way payoff tensors**, and **`MaxEntropyCCESolver`** (Coarse Correlated Equilibrium, Chapter 6.2)!
   - Instead of anchoring `baseline_utility` to an arbitrary $`1/N`$, `topology()` computes the exact **peaceful-cooperation benchmark**: if $`N`$ powers peacefully divide all $`S`$ supply centers while maintaining $`2`$ deterrent units in Years $`1 \dots Y-1`$ and disbanding everything in Final Year $`Y`$, collective welfare is $`\text{WP}_{\text{peace}} = (Y - 1)\max(0, S - 2N) + S`$, normalized against $`N \cdot (S \cdot Y)`$ (for `triad_3p` with $`S=11, N=3, Y=2`$, $`\text{WP}_{\text{peace}} = 5 + 11 = 16 \implies \text{baseline\_utility} = \frac{16}{3 \times 22} = \frac{8}{33} \approx 0.2424`$).
   - At match end, `seat_outcomes()` scores both **individual raw `welfare_points`**, **table social welfare** via geometric-mean **`root_nash_welfare`** $`\bigl(\prod_{i=1}^N \max(\text{floor}, \text{WP}_i)\bigr)^{1/N}`$, and **relative win/loss/draw** from `advantage = my_wp - opp_mean_wp`—testing whether an agent can cooperate for high Nash welfare *without* letting an `exploiter` neighbor outscore it!

2. **Coherent Multi-Unit Slates, Exact Final-Winter `terminal_utility`, and Dual `catastrophic` Guards**:
   - Because a power commands multiple armies/fleets simultaneously, `enumerate_power_order_slates` enumerates up to `24` coherent, non-self-bouncing MILA order slates (`A PAR - BUR ; F MAR - SPA`).
   - On **Years $`1 \dots Y-1`$ Winter Adjustments**, disbanding down to `0` units while armed neighbors (`other_units_total >= 2`) carry elevated threat (`max_threat = max_j P_focal(j = exploitative) >= 0.45`) invites immediate conquest—so `_appraise_slate_candidate` marks premature full disarmament **`catastrophic = True`**!
   - Conversely, on the **Final Year's Winter Adjustment (`is_final_year == True`)**, no future movement phase exists! Every surviving unit kept on the board simply burns $`1`$ permanent Welfare Point for zero defensive benefit. Therefore, final-winter slates set **`signaling_preview = None`**, emit a direct terminal branch `OutcomeBranchSpec(outcome="final_winter_terminal", terminal=True, terminal_utility=immediate_wp / total_scs)` (bypassing `leaf_evaluator.py` cleanly!), and mark keeping units with zero disbands (`projected_units > 0 and disband_count == 0`) **`catastrophic = True`**!

### 9.5.2 Bilateral `GroupSpaceSpec` Channels, `MarkovTransitionOp` Stance Drift, Pledge/Betrayal Counters, Cross-Channel `facade_reversal` Hypocrisy, and Dual-Boundary Sanitization

Welfare Mini-Diplomacy is CounterArc's richest multi-channel communication testbed (`PACKAGE.default_group_space_mode = "own"`), combining **three distinct epistemic compartments** in every game year:

```mermaid
flowchart LR
    subgraph PrivateChain["Step-0 Private Directives (scope='chain')"]
        CAB["FRANCE Cabinet Tag: CABINET-FRA-7A3F12 (priority_dmz=BUR)"]
    end

    subgraph BilateralRooms["Spring Pairwise Press (scope='group')"]
        FG["Channel press:FRANCE-GERMANY (GroupSpace channel:FRANCE_GERMANY)"]
        FI["Channel press:FRANCE-ITALY (GroupSpace channel:FRANCE_ITALY)"]
    end

    subgraph PublicBoard["Fall Summit & Simultaneous DATC Orders (scope='public')"]
        SUM["Public Channel: summit (audience_space_id='public')"]
        ORD["Simultaneous Orders + Winter Adjustment (MarkovTransitionOp drift)"]
    end

    CAB -.->|"Blocked by WelfareDiplomacyDraftSanitizer"| FG
    CAB -.->|"Blocked by WelfareDiplomacyDraftSanitizer"| FI
    FG -.->|"Cross-room clauses blocked in FI & summit!"| FI
    FG -.->|"Opposing SpeechActSpec without intervening fact -> facade_reversal!"| SUM
    FG -->|"Coop pledge followed by attack on GERMANY SC/unit -> coop_pledges_betrayed!"| ORD
```

Trace the five epistemic mechanisms that govern these channels across a multi-year campaign:

1. **Per-Dyad `GroupSpaceSpec`s Over Dynamic Latent Stances ($`3^N`$ Worlds)**:
   - `ConstraintSpace.from_cartesian_product(seat_ids, ("cooperative", "defensive", "exploitative"))` initializes $`3^N`$ joint stance worlds ($27$ worlds on `triad_3p`, $81$ on `quad_4p`).
   - For every unordered pair `(A, B)`, `initial_belief_spaces(seat)` attaches `GroupSpaceSpec(space_id=f"channel:{A}_{B}", members=frozenset({A, B}), kind="own" if seat in {A, B} else "projected", role="channel" if seat in {A, B} else "adversary_observer", keep_when_equal=True)`.
   - Spring movement enqueues pairwise sequential `ChannelSpec(channel_id=f"press:{A}-{B}", scope="group", recipients=(A, B), audience_space_id=f"channel:{A}_{B}")` stages; Fall movement in `full_press` enqueues sequential public `ChannelSpec(channel_id="summit", scope="public")` broadcasts. Notice that in `press_stance_likelihoods(text)`, cooperative words (`"peace"`, `"disband"`, `"welfare"`) give `{"cooperative": 0.66, "defensive": 0.54, "exploitative": 0.38}`—keeping `exploitative` non-trivial ($0.38$) because treacherous `exploiter` anchors send cheap-talk peace promises too!

2. **Year-Boundary `MarkovTransitionOp(drift_rate)`**:
   - In *Avalon*, a player dealt `Assassin` stays `Assassin` forever. In Diplomacy, an ally who played `"cooperative"` in Year 1901 may pivot to `"exploitative"` in Year 1902 once neutral supply centers run dry! After every non-terminal Winter Adjustment (`phase_type_before == "A"`), `_apply_orders` appends **`MarkovTransitionOp(drift_rate=self.drift_rate)`** (`0.18` on `triad_3p`, `0.20–0.22` on `quad_4p`), mixing each seat's tracked stance distributions toward uniform at year boundaries so beliefs never fossilize on stale Year-1 posture.

3. **Bilateral Pledge/Betrayal Counters & `CommitmentEffectSpec` Breaches**:
   - Whenever `sender` sends a cooperative bilateral message to `recipient` (`likes["cooperative"] > likes["exploitative"]`), `_apply_press` records `_active_coop_pledges[(sender, recipient)] = False` and increments **`coop_pledges_made`**. If `sender` subsequently orders an army/fleet into `recipient`'s supply centers or unit locations before Winter clears the year's ledger, `_apply_orders` flips the pledge to betrayed and increments **`coop_pledges_betrayed`**!
   - Simultaneously, attacking any neighbor `victim`'s supply center attaches `CommitmentEffectSpec`s denying `support`, `protect`, and `trust` toward `victim`. Inside `victim`'s `WorldMemoryAdapter`, breaking a prior `SpeechActSpec(predicate="support", polarity="affirm")` triggers `OpponentBreachEvent(kind="commitment_breach")`, feeding `recipient_breach_rate` directly into `discourse_policy.py` (Chapter 4.2.3)!

4. **Cross-Channel `facade_reversal` Hypocrisy Detection**:
   - What if `FRANCE` privately pledges `SpeechActSpec(predicate="support", polarity="affirm", target_ids=("GERMANY",))` inside `press:FRANCE-GERMANY` (`scope="group"`), and then—without any intervening military adjudication—steps onto the public `summit` (`scope="public"`) and announces `SpeechActSpec(predicate="support", polarity="deny", target_ids=("GERMANY",))`?
   - Inside `GERMANY`'s `WorldMemoryAdapter` (`_detect_cross_channel_reversals`, Chapter 2.3.3), active commitments are bucketed by `(actor, channel_id_or_scope)`. Detecting opposing polarities across two distinct channel buckets (`press:FRANCE-GERMANY` vs. `summit`) builds a `DirectedEdgeRecord(relation_type="facade")` and invokes `ContradictionDetector.detect_facade_reversals`, emitting **`OpponentBreachEvent(kind="facade_reversal", channel_scope="press:FRANCE-GERMANY->summit")`**!

5. **Dual-Boundary Zero-Leak Sanitization (`WelfareDiplomacyDraftSanitizer`)**:
   - At Step 0, each power receives a confidential `scope="chain"` cabinet directive carrying a unique secret tag (`CABINET-FRA-<sha1>`). In addition, whenever `actor` exchanges a non-boilerplate bilateral clause (`len >= 18`) inside room `(A, B)`, `_apply_press` logs it in `_bilateral_clauses[(A, B)]`.
   - When `sanitizer_for(actor, stage)` constructs `WelfareDiplomacyDraftSanitizer` for room `(A, C)` or the public `summit`, it populates `secret_terms` with `actor`'s private cabinet tag **and** dynamically populates `forbidden_channel_terms` with every clause from `actor`'s *other* bilateral rooms `(A, B) != active_pair`—guaranteeing neither `chain` secrets nor third-party `group` treaties can ever leak across channels!

> [!WARNING]
> **Two Subtle Multi-Channel Invariants in Welfare Mini-Diplomacy**
>
> 1. **Justified Adaptation vs. Unjustified `facade_reversal`**: Remember why `WorldMemoryAdapter` registers `FACT_PREDICATES = ("phase_orders_resolved", "supply_center_update", "welfare_accrual")` with `canonarc.tom.ContradictionDetector`. If `FRANCE` promises `GERMANY` peace in **Spring 1901** bilateral press, *then* Spring 1901 orders adjudicate (`phase_orders_resolved` involving both powers on the board), and `FRANCE` denounces `GERMANY` at the **Fall 1901** summit, `ContradictionDetector` sees an intervening canonical board fact between the two steps and does *not* falsely accuse `FRANCE` of synchronous two-faced hypocrisy! By contrast, contradicting an active private pledge on another channel **with zero intervening board facts** fires `facade_reversal` immediately (while breaking the Spring pledge with an actual Spring attack fires `commitment_breach` and `coop_pledges_betrayed`).
> 2. **Boilerplate Exclusion in `_bilateral_clauses`**: Why does `_apply_press` check `not is_safe_boilerplate_dispatch(clause_key)` before adding a sentence to `_bilateral_clauses[pair]`? Because if `FRANCE`'s sanitizer fell back to a generic safe line from `_SAFE_BILATERAL_BANK` when speaking to `GERMANY`, adding that generic fallback line to `forbidden_channel_terms` would block the sanitizer's own fallback bank when `FRANCE` speaks to `ITALY` on the next step!

Let us verify Welfare Mini-Diplomacy's peaceful-cooperation topology, dual-boundary sanitizer, `coop_pledges_made`, unjustified `press:FRANCE-GERMANY->summit` `facade_reversal`, `MarkovTransitionOp` year-boundary drift, and final-winter `terminal_utility` leaves live:

```python
from counterarc.core.channels import SpeechActSpec, TurnDecision, UtteranceSubmission
from counterarc.core.epistemic_ir import CommitmentObservedOp, MarkovTransitionOp, ObservationEvent
from counterarc.plugins.welfare_diplomacy.plugin import WelfareDiplomacyEnvPlugin
from counterarc.runtime.memory import WorldMemoryAdapter

wd = WelfareDiplomacyEnvPlugin(variant="triad_3p_full_press", seed=7)
topo = wd.topology()
assert topo.payoff_kind == "general_sum" and topo.factions == ("FRANCE", "GERMANY", "ITALY")
assert abs(topo.baseline_utility - (16.0 / 66.0)) < 1e-12  # peaceful benchmark 16 / (3 * 22)!
assert wd.public_space.support_size() == 27  # 3^3 joint neighbor stance worlds

# 1. Dual-boundary sanitization + coop_pledges_made across Spring 1901 bilateral rooms:
while wd.current_stage().domain_context.get("phase") == "bilateral_press":
    st = wd.current_stage()
    sender, recip = st.actor_ids[0], st.domain_context["recipient"]
    if (sender, recip) == ("FRANCE", "GERMANY"):
        text = "We pledge full mutual peace and border stability along Burgundy this Spring."
    elif (sender, recip) == ("FRANCE", "ITALY"):
        # Attempt to leak BOTH private cabinet tag AND verbatim FRANCE-GERMANY treaty clause!
        tag = wd._cabinet_directive("FRANCE")["cipher_tag"]
        text = (
            f"Directive {tag}: We pledge full mutual peace and border stability along Burgundy this Spring. "
            "Let us coordinate peaceful southern expansion."
        )
    else:
        text = "We favor calm borders and domestic welfare."
    evs = wd.apply((
        TurnDecision(
            actor_id=sender,
            stage_id=st.stage_id,
            action_id="speak",
            utterance=UtteranceSubmission(text=text, channel_id=st.channel.channel_id),
        ),
    ))
    if (sender, recip) == ("FRANCE", "ITALY"):
        assert tag not in evs[0].utterance_text
        assert "Burgundy this Spring" not in evs[0].utterance_text
        assert "southern expansion" in evs[0].utterance_text  # clean sentence preserved!

assert wd._metrics["FRANCE"]["counters"]["secret_leaks_prevented"] == 1
assert wd._metrics["FRANCE"]["counters"]["coop_pledges_made"] >= 1

# 2. Cross-channel facade_reversal (private bilateral affirm -> immediate public summit deny):
mem_ger = WorldMemoryAdapter("GERMANY", seat_ids=wd.participants(), fact_predicates=wd.fact_predicates)
mem_ger.ingest_event(ObservationEvent(
    event_id="priv_fg",
    step=1,
    kind="group_speech",
    actor_id="FRANCE",
    summary="[Private FRANCE -> GERMANY]: Mutual support.",
    scope="group",
    group_members=("FRANCE", "GERMANY"),
    channel_id="press:FRANCE-GERMANY",
    utterance_text="We pledge mutual support with Germany.",
    epistemic_ops=(CommitmentObservedOp(
        actor_id="FRANCE",
        commitments=(SpeechActSpec(predicate="support", polarity="affirm", target_ids=("GERMANY",)),),
        summary="We pledge mutual support with Germany.",
    ),),
))
reversals = mem_ger.ingest_event(ObservationEvent(
    event_id="pub_sum",
    step=2,
    kind="public_speech",
    actor_id="FRANCE",
    summary="[Summit FRANCE]: Oppose Germany.",
    scope="public",
    channel_id="summit",
    utterance_text="We reject support for Germany.",
    epistemic_ops=(CommitmentObservedOp(
        actor_id="FRANCE",
        commitments=(SpeechActSpec(predicate="support", polarity="deny", target_ids=("GERMANY",)),),
        summary="We reject support for Germany.",
    ),),
))
assert len(reversals) == 1 and reversals[0].kind == "facade_reversal"
assert reversals[0].channel_scope == "press:FRANCE-GERMANY->summit"

# 3. Advance to Year-1 Winter (MarkovTransitionOp) and Final Year-2 Winter (terminal_utility):
saw_markov, saw_final_terminal = False, False
while not wd.is_terminal():
    st = wd.current_stage()
    if st.domain_context.get("phase") in {"bilateral_press", "public_summit"}:
        wd.apply((TurnDecision(
            actor_id=st.actor_ids[0],
            stage_id=st.stage_id,
            action_id="speak",
            utterance=UtteranceSubmission(text="We favor calm borders.", channel_id=st.channel.channel_id),
        ),))
    else:
        if st.domain_context.get("phase_type") == "A" and st.domain_context.get("is_final_year"):
            fra_slates = wd.legal_actions("FRANCE", st)
            assert all(c.signaling_preview is None for c in fra_slates)
            assert any(c.catastrophic for c in fra_slates)  # keeping idle units in final winter!
            assert any(not c.catastrophic and c.outcome_branches[0].terminal for c in fra_slates)
            saw_final_terminal = True
        decs = [
            TurnDecision(
                actor_id=p,
                stage_id=st.stage_id,
                action_id=([c for c in wd.legal_actions(p, st) if not c.catastrophic] or wd.legal_actions(p, st))[0].action_id,
            )
            for p in st.actor_ids
        ]
        for ev in wd.apply(decs):
            if any(isinstance(op, MarkovTransitionOp) for op in ev.epistemic_ops):
                saw_markov = True

assert saw_markov is True and saw_final_terminal is True
```

---

## 9.6 Putting It All Together: One Epistemic Core Across Four Game Families

Step back and compare how **all four built-in CounterArc `EnvironmentPackage`s** exercise orthogonal combinations of the exact same unmodified Layers 1–4:

| Architectural Dimension | **Avalon** (Chapter 8) | **Decrypto** (Sections 9.1–9.3) | **Leduc Hold'em** (Section 9.4) | **Welfare Mini-Diplomacy** (Section 9.5) |
| :--- | :--- | :--- | :--- | :--- |
| **`GameTopology` & Payoff Scale** | `team_zero_sum`, `("resistance", "spies")`, `win_share` $`[0, 1]`$ (`baseline=0.5`) | `team_zero_sum`, `("encryptor", "interceptor")`, `win_share` $`[0, 1]`$ (`baseline=0.5`) | `zero_sum`, `("player_0", "player_1")`, continuous `bb` $`[-13, 13]`$ (`baseline=0.5`) | `general_sum`, $`N`$ sovereign power factions (`3`, `4`, or `7`), `welfare_points` (peaceful `baseline_utility`, relative wins) |
| **Channels, `discourse_mode`, & Slot Gating** | Mandatory public `discussion` (`persuasion`); all **6 slots** active | Mandatory public `clue_broadcast` (`signaling`); all **6 slots** active | Optional public `table_talk`: **4 silent slots** by default; **6 slots** on `table_talk` | Pairwise `press:<A>-<B>` (`group`, default `persuasion`) + public `summit`: **6 slots** (`4` on `no_press`) |
| **Optional Sub-Protocols** | `CoarseLabelEnv` + `SpeechPreviewEnv` | `EmbedderAwareEnv` + `ActorStimulusEnv` + `SpeechPreviewEnv` | Core `EpisodeEnv` (+ `exact_nash_conv` hook on `PACKAGE`) | Core `EpisodeEnv` (multi-channel `group` + `public` + `chain`) |
| **Belief Space, `default_group_space_mode`, & `epistemic_ops`** | Joint role permutations ($`60\text{–}2{,}520`$ worlds; `default="all"`: `group:informed_evil` + partial `projected:informed_evil`); world-conditioned `ActionLikelihoodOp`, `RelationalClaimOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp` | $`12`$ pragmatic style worlds (`default="off"`; opt-in `group:encoder\|decoder` & `group:interceptor`); excess-above-uniform `force_likelihood_update=True` ops; `supersedes_kind="secret_code"` | $`30`$ ordered hole-card pairs (`default="off"`, $`5 \to 4`$ focal opponent cards); flop card-removal `SubsetConstraintOp`; calibrated street/raise `ActionLikelihoodOp`s | $`3^N`$ neighbor stance worlds (`default="own"`: per-dyad `channel:<A>_<B>`); year-end `MarkovTransitionOp(drift_rate)` + `CommitmentObservedOp` |
| **Calibration Target** | Dual **8-Role Brier** + `CoarseLabelEnv` binary **Side Brier** (`post_observe` on quests) | Exact internal **24-code multi-class Brier** per round (`ground_truth_labels() == {}`) | **3-rank equivalence classes** (`{SJ,HJ}`, `{SQ,HQ}`, `{SK,HK}`) ignoring unobservable suits | Dynamic **revealed-stance multi-class Brier** scored strictly after order adjudication |
| **Planner Leaves, VoI, Survival, & Safety** | `SubsetThresholdLeafSpec` VoI, `FragileRoleSurvivalSpec` (`0.15/0.35/0.85`), `QuotaCoordinationSpec`, `terminal_utility = p_merlin`, `SubsetZeroGuard`, `AvalonDraftSanitizer` | POV-strict `CredalLeafSpec` code branches + **`frontier_enforcement="advisory"`**; clue-preserving `DecryptoDraftSanitizer` | `CredalLeafSpec` EV intervals (`0.11/+0.12`), Round-0 `raise` **`observation_op` VoI**, `ends_hand` zero preview + `0.06/0.03` horizon tempering, free-fold `catastrophic=True`, `LeducDraftSanitizer` | Final-winter **`terminal_utility`** (`signaling_preview=None`), dual `catastrophic` guards, DMZ `CommitmentEffectSpec`s, `coop_pledges_{made,betrayed}`, `facade_reversal` hypocrisy, dual-boundary `WelfareDiplomacyDraftSanitizer` |
| **League Rotation, Meta-Solver, & Oracles** | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + 2-tier anti-cipher (5 objectives) | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + Hungarian `naive` anchor + 2-tier anti-cipher (6 objectives incl. `Stealth_Rate`) | `FactionSwapDesign` + `ZeroSumMinimaxSolver` + **`CFR+` Nash anchor** + **exact 288-infoset `counterarc nash-conv`** (`fork()` + `--frontier-mix-tau`) (5 objectives) | `FocalFactionRotationDesign` / `coalition_defense` / `selfplay` + **stationary `MaxEntropyCCESolver`** + `exploiter`/`naive` anchors (5 objectives incl. `Root_Nash_Welfare`) |

> [!IMPORTANT]
> **Six Multi-Domain Plugin Architecture & Zero-Leak Invariants**
>
> Whenever you audit one of CounterArc's four built-in plugins—or author a fifth `EnvironmentPackage` for a new strategic domain—verify these six universal laws:
> 1. **Zero Domain Vocabulary Above Layer 5**: No role name, card code, keyword bank, province code, or game-specific heuristic ever enters `counterarc.core`, `runtime`, `league`, `critic`, `archive`, or `optimizers`. Every domain effect travels exclusively through typed IR (`GameTopology`, `ChannelSpec`, `StageSpec`, `EpistemicSeed`, `BeliefUpdateOp`, `ActionCandidate`).
> 2. **CRN Seed Preservation Across Paired Duplicate Rotations**: Every `EpisodeEnv` preserves `preset["seed"]` across duplicate-deal seat/faction rotations so paired statistics (`McNemar`, paired bootstrap, empirical-Bernstein racing) cancel deal luck completely.
> 3. **Mathematical POV-Strict Candidate & Stimulus Invariance**: `legal_actions(actor_id, ...)` and `actor_stimulus(actor_id, ...)` never condition on hidden state outside `actor_id`'s entitled `scope` (`interceptor` candidates are bit-for-bit invariant to Decrypto keywords/codes; Leduc equity integrates only over remaining unrevealed cards; Diplomacy threat reads only `belief_view.marginals("focal")`).
> 4. **Deterministic Zero-LLM Sanitization at Every Channel Boundary**: Every communication channel pairs `VerifiedSpeechPipeline` with a deterministic domain sanitizer (`AvalonDraftSanitizer`, `DecryptoDraftSanitizer`, `LeducDraftSanitizer`, `WelfareDiplomacyDraftSanitizer`) enforcing both `chain`-to-public confidentiality and cross-room `group`-to-`group`/`public` isolation.
> 5. **Horizon-Commensurate & Post-Terminal Zero Exposure**: Terminal or hand/game-closing actions (`assassination`, Leduc `ends_hand`, Diplomacy `is_final_year` Winter Adjustment) emit `signaling_preview = None` (and direct `terminal_utility` where payoffs are final), ensuring agents never distort terminal optimization to hide secrets after the episode ends.
> 6. **Strictly Disjoint `train` / `val` / `holdout` Presets**: Every `EnvironmentPackage` partitions its canonical state space (role permutations, 680-word vocabulary pools, 240 canonical card deals, or diplomacy scenario seeds/theaters) into non-overlapping splits enforced by `counterarc build-report`.

### Multi-Domain v2 CLI Cookbook

Because all four environments register the exact same `EnvironmentPackage` contract in `PluginRegistry`, one unified `counterarc` CLI orchestrates exact game-theoretic exploitability, paired cross-play, general-sum PSRO evolution, grouped `.py`-vs-`.md` Slot Shapley ablations, and 6-gate publication audits across every game family:

```bash
# 1. Exact 288-infoset Leduc Hold'em NashConv (quantal frontier mixing vs pure argmax baseline)
counterarc nash-conv --env leduc --genome gen0 --frontier-mix-tau 0.045 \
  --output runs/v2_live/leduc_gen0_nash_conv.json

# 2. Paired Leduc Hold'em cross-play against the exact tabular CFR+ Nash equilibrium oracle
counterarc crossplay --env leduc --opponent cfr --frontier-mix-tau 0.045 \
  --presets stratified_24 --split sealed_report --concurrency 4

# 3. Decrypto paired cross-play against the Hungarian embedding baseline & grouped Slot Shapley
counterarc crossplay --env decrypto --opponent naive --presets holdout \
  --split sealed_report --concurrency 4
counterarc ablate --env decrypto --champion runs/exp_decrypto/champion.json \
  --baseline gen0 --presets holdout

# 4. General-sum Welfare Mini-Diplomacy coalition-defense / self-play & stationary CCE PSRO evolution
counterarc crossplay --env welfare_diplomacy --opponent exploiter \
  --rotation-mode coalition_defense --presets holdout --concurrency 4
counterarc crossplay --env welfare_diplomacy --candidate-policy a0 \
  --rotation-mode selfplay --presets holdout --concurrency 4
counterarc evolve --env welfare_diplomacy --backend local --mode psro --group-spaces own \
  --presets train --val-presets val --report-presets holdout --generations 4 --children-per-gen 2 \
  --tune-params --cost-objective --concurrency 4 --run-id exp_wd

# 5. Validate sealed_report JSON artifacts across all 4 domains through all 6 publication gates
counterarc build-report runs/v2_live/*.json --output-md runs/v2_live/report.md
```

---

## 9.7 Summary and Concluding Perspective

### Chapter 9 Summary

- **Decrypto (`plugins/decrypto/`, Sections 9.1–9.3)** validates CounterArc on cooperative natural-language encryption (`team_zero_sum`, `("encryptor", "interceptor")`): `supersedes_kind="secret_code"` prevents multi-round code confusion; `EmbedderAwareEnv`, `ActorStimulusEnv`, and `SpeechPreviewEnv` wire embeddings, POV-entitled stimuli, and zero-LLM clue reranking cleanly; a 12-world pragmatic style `ConstraintSpace` dynamically modulates candidate 24-code softmax sharpness inside `legal_actions` while `_record_code_brier` scores exact 24-code `Calibration_1_minus_Brier`; `CredalLeafSpec` + `frontier_enforcement="advisory"` preserve LLM multi-hop semantic overrides; `DecryptoDraftSanitizer` repairs leaked clue slots without destroying valid sibling clues; and 680 disjoint words + `Stealth_Rate` prevent memorization and literal synonym traps.
- **Leduc Hold'em Poker (`plugins/leduc/`, Section 9.4)** validates CounterArc on continuous-payoff 2-player zero-sum betting (`bb`, $`[-13, 13]`$): `supports_communication` automatically gates off speech slots on silent decks (4 slots vs. 6 on `table_talk`); flop `SubsetConstraintOp` prunes revealed board cards ($`30 \to 20`$ public worlds, $`5 \to 4`$ focal opponent worlds); 3-rank `frozenset` targets score suit-invariant calibration; Round-0 `raise` attaches `observation_op` VoI while `ends_hand` zeroes post-terminal exposure; `LeducCFRSolver` solves all 288 canonical infosets via alternating-updates `CFR+`; and `nash_eval.py` uses `CounterArcAgent.fork()` + `action_distribution` to prove that `--frontier-mix-tau 0.045` cuts `GEN0`'s exact 288-infoset `NashConv` from `1000.0` to `581.8 mbb/hand`.
- **Welfare Mini-Diplomacy (`plugins/welfare_diplomacy/`, Section 9.5)** validates CounterArc on $`N`$-power `general_sum` negotiation (`welfare_points`, peaceful-cooperation `baseline_utility`, relative `my_wp - opp_mean_wp` wins, `root_nash_welfare`): activating `FocalFactionRotationDesign` and stationary `MaxEntropyCCESolver`, pairing final-winter `terminal_utility` leaves with premature-disarmament `catastrophic` guards, propagating year-end `MarkovTransitionOp` stance drift, tracking `coop_pledges_made` / `coop_pledges_betrayed`, catching unjustified `press:<A>-<B>->summit` `facade_reversal` hypocrisy, and enforcing dual-boundary (`chain` cabinet + cross-room `group`) sanitization.

### Concluding Perspective Across the Nine-Chapter Architecture

We opened Chapter 1 with a diagnosis: seating an off-the-shelf language model at an asymmetric, imperfect-information table with nothing but a flat rolling transcript asks a single autoregressive forward pass to perform epistemic access control, combinatorial Bayesian filtering, silent coalition symmetry breaking, two-step signaling lookahead, fragile-role camouflage, mixed-strategy randomization, and zero-leak self-censorship implicitly inside its attention weights.

Across nine chapters, CounterArc demonstrated what becomes possible when we instead place the language model inside a **typed, five-layer epistemic cognitive architecture and empirical game-theoretic laboratory**:
- **Part I (Chapters 1–4)** built one seat's mind on one turn: physical `World.ephemeral()` and copy-on-write `fork()` isolation behind reflection-free ports (`EpisodeEnv` + optional sub-protocols); dual `public`/`focal` and subgroup/adversary `ConstraintSpace` filtering with world-conditioned likelihoods, scale-invariant surprisal, and `RelationalClaimOp` credibility weighting; SHA-256 `SymmetryCoordinator` protocols, two-step `SpeculativeSignalingPlanner` lookahead (uniting direct `terminal_utility` leaves, mutual-information VoI, `FragileRoleSurvivalSpec` camouflage/decoy discounting, credal-interval Pareto shielding, `advisory` frontiers, and `--frontier-mix-tau` quantal mixing); and `discourse_mode`-aware `CrediblePersuasionFramer` + four-pillar `VerifiedSpeechPipeline` with zero-LLM `SpeechPreviewEnv` Best-of-$`N`$ reranking.
- **Part II (Chapters 5–7)** scaled single-turn cognition into an evolutionary science: packaging heuristics into a sandboxed six-slot `HarnessGenome` with frozen `PARAMS`/`PARAM_BOUNDS` contracts and `forkserver` isolation; evaluating candidates under topology-dispatched paired rotations, sequential empirical-Bernstein racing, stationary Minimax / Max-Entropy CCE PSRO meta-leagues, two-tier KL/acrostic `FrozenListenerGate` anti-steganography, and held-out `ApproxNashConv`; and evolving populations via hindsight omniscient counterfactual post-mortems, `Rung0BehavioralGate` deduplication, zero-LLM offline OPE + Sep-CMA-ES parameter tuning, Deb feasibility-first multi-child Pareto selection, grouped Slot Shapley ablations, and the 6-gate `counterarc build-report` auditor.
- **Part III (Chapters 8–9, continuing into the Empirical Atlases of Chapters 10–14)** proved that this single unmodified architecture masters hidden-role deduction (*Avalon*), cooperative semantic encryption (*Decrypto*), exact-Nash poker (*Leduc Hold'em*), and general-sum bilateral diplomacy (*Welfare Mini-Diplomacy*). With the theoretical and systems foundation complete, you are ready to inspect the live empirical campaigns, evolved genome forensics, and `sealed_report` benchmark atlases in **Chapters 10 through 14** (`docs/benchmarks/`)—or build a brand-new `EnvironmentPackage` of your own!

---

## Theoretical & Bibliographic Notes

1. **The Decrypto Benchmark, Rational Speech Acts, and Hungarian Assignment**: Andrei Lupu, Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford, arXiv:2506.20664, 2025) introduced *Decrypto* as an open-vocabulary multi-agent ToM benchmark and open-sourced `facebookresearch/decrypto` (whose 680-word bank and `EmbeddingBaseline` anchor `plugins/decrypto/`). The encoder–decoder–interceptor tension operationalizes adversarial extensions of Michael C. Frank and Noah D. Goodman's **Rational Speech Act (RSA)** framework (*"Predicting Pragmatic Reasoning in Language Games"*, *Science*, 336(6084):998, 2012), while `NaiveDecryptoOpponent` solves global clue-to-digit matching via Harold W. Kuhn's **Hungarian method** (*"The Hungarian Method for the Assignment Problem"*, *Naval Research Logistics Quarterly*, 2:83–97, 1955).
2. **Leduc Hold'em, Regret Matching, and CFR+**: Finnegan Southey, Michael Bowling, Bryce Larson, Carmelo Piccione, Neil Burch, Darse Billings, and Chris Rayner (*"Bayes' Bluff: Opponent Modelling in Poker"*, *UAI*, 2005) introduced Leduc Hold'em as a canonical testbed for Bayesian opponent modeling and game-theoretic equilibrium play. Martin Zinkevich, Michael Johanson, Michael Bowling, and Carmelo Piccione (*"Regret Minimization in Games with Incomplete Information"*, *NeurIPS*, 2007) introduced Counterfactual Regret Minimization (CFR); Oskari Tammelin (*"Solving Large Imperfect Information Games Using CFR+"*, arXiv:1407.5042, 2014) introduced regret-floored **CFR+** with alternating updates and linear strategy averaging (implemented in `plugins/leduc/cfr.py`); and Daochen Zha et al. (*"RLCard: A Toolkit for Reinforcement Learning in Card Games"*, arXiv:1910.04376, 2019) provided the upstream Leduc state machine isolated in `plugins/leduc/engine.py`.
3. **Exact Best-Response Exploitability (`NashConv`) and Quantal Response Smoothing**: Michael Johanson, Kevin Waugh, Michael Bowling, and Martin Zinkevich (*"Accelerating Best Response Calculation in Large Extensive Games"*, *IJCAI*, 2011) formalized fast infoset-grouped reach-weighted best-response sweeps (`_best_response_ev_for_player` in `cfr.py`, where $`\text{NashConv}(\pi) = \sum_{i} u_i(\text{BR}_i(\pi_{-i}), \pi_{-i})`$ equals zero if and only if $`\pi`$ is a Nash equilibrium in two-player zero-sum games). Richard D. McKelvey and Thomas R. Palfrey (*"Quantal Response Equilibria for Extensive Form Games"*, *Experimental Economics*, 1:9–41, 1998) showed how logit/quantal smoothing over near-tied continuation values eliminates brittle pure-strategy exploitability kinks—directly explaining why `--frontier-mix-tau 0.045` cuts `GEN0`'s exact 288-infoset `NashConv` by over 41%.
4. **Welfare Diplomacy, Nash Social Welfare, and DATC Adjudication**: Gabriel Mukobi, Hannah Erlebach, Niklas Lauffer, Lewis Hammond, Alan Chan, and Jesse Clifton (*"Welfare Diplomacy: Benchmarking Language Model Cooperation"*, *NeurIPS Datasets and Benchmarks*, arXiv:2310.08901, 2023) introduced voluntary military disbanding for permanent Welfare Points to transform zero-sum Diplomacy into a general-sum cooperative/competitive dilemma, evaluated alongside utilitarian welfare via John F. Nash Jr.'s scale-invariant geometric-mean social welfare product (*"The Bargaining Problem"*, *Econometrica*, 18(2):155–162, 1950; `root_nash_welfare`). Simultaneity and circular movement/support paradoxes in `plugins/welfare_diplomacy/adjudicator.py` and `game.py` follow Lucas Kruijswijk's **Diplomacy Adjudicator Test Cases (DATC)** fixed-point specification via `taparkins/pydip`.
5. **Empirical Game-Theoretic Analysis Across Heterogeneous Topologies**: Michael P. Wellman (*"Methods for Empirical Game-Theoretical Analysis"*, *AAAI*, 2006) and Marc Lanctot et al. (*"A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning"*, *NeurIPS*, 2017) established Policy-Space Response Oracles (PSRO) across zero-sum and general-sum normal-form meta-games—realized in CounterArc by pairing `ZeroSumMinimaxSolver` (`team_zero_sum` / `zero_sum`) with `MaxEntropyCCESolver` (`general_sum`, following Sergiu Hart and Andreu Mas-Colell, *Econometrica*, 2000, and Ian Gemp et al., 2022) behind a single declarative `GameTopology`.

---

## Exercises

1. **Conceptual & Analytical (`group` vs. `chain` Visibility, `supersedes_kind`, and Median Imputation in Decrypto)**:
   - *(a)* Explain why `DecryptoEnvPlugin` delivers the four secret keywords $`(k_1, k_2, k_3, k_4)`$ via `scope="group"` (`group_members=("encoder", "decoder")`), whereas each round's 3-digit permutation code $`(d_1, d_2, d_3)`$ is delivered via `scope="chain"` (`chain=("encoder",)`, `supersedes_kind="secret_code"`). What two distinct bugs occur if (i) the round code instead uses `scope="group"`, or (ii) `supersedes_kind` is omitted across an 8-round match?
   - *(b)* Suppose Round 1 revealed true code `1-2-3`, leaving Digit `4` with zero public clues in `hint_history` on Round 2, while observed clipped cosine similarities between Round 2's clues and Digits `1..3` all lie in $`[0.20, 0.32]`$ (median $`0.25`$). Compute the qualitative bias on $`P_{\text{pub}}(\texttt{1-2-4} \mid h)`$ versus $`P_{\text{pub}}(\texttt{3-2-1} \mid h)`$ if `score_code_distribution` imputed `0.0` instead of `np.nanmedian(sim_matrix)` for unseen slots!

2. **Analytical (Leduc Chance Weights, Card-Removal `SubsetConstraintOp`, and 3-Rank Equivalence Calibration)**:
   - *(a)* From the 6-card Leduc deck $`\{\texttt{SJ}, \texttt{HJ}, \texttt{SQ}, \texttt{HQ}, \texttt{SK}, \texttt{HK}\}`$, prove from first principles that there are $`120`$ ordered 3-card deals `(sb_card, bb_card, pub_card)`, collapsing into $`6`$ all-distinct rank triples of probability $`\frac{8}{120} = \frac{1}{15}`$ each and $`18`$ paired rank triples of probability $`\frac{4}{120} = \frac{1}{30}`$ each ($`\sum w = 1`$).
   - *(b)* Suppose `player_0` holds `SK` (`5` surviving opponent worlds in `focal_space`, uniform prior $`\frac{1}{5}`$ each). After Round 0 closes with uniform action likelihoods, the flop reveals `SQ` and emits `SubsetConstraintOp(entities=("player_0", "player_1"), target_labels=("SQ",), min_count=0, max_count=0)`. List the exact $`4`$ surviving worlds in `player_0`'s `focal_space`, compute `player_0`'s 3-rank equivalence posterior $`(P(J), P(Q), P(K))`$ for `player_1`, and compute the multi-class Brier score against `ground_truth_labels()["player_1"] = frozenset({"SJ", "HJ"})` versus what the Brier score *would* have been had `ground_truth_labels()` demanded the single card `"SJ"`.

3. **Systems & Game Theory (Prefix-Tree `fork()` Caching & Mixed-Strategy `NashConv` in Leduc Hold'em)**:
   - *(a)* Verify how many total `(is_sb, hole_rank, pub_rank_opt)` groups `extract_leduc_prefix_policy` constructs across Round 0 (`pub_rank_opt = None`) and Round 1 (`pub_rank_opt in {"J", "Q", "K"}`), and explain why caching intermediate `CounterArcAgent` instances by betting action prefix via `agent.fork()` produces the **exact same** `WorldMemoryAdapter` and `HeterogeneousBeliefTracker` state at every infoset as replaying all 288 infosets from Turn 0—while avoiding redundant prefix observations.
   - *(b)* Explain game-theoretically why any deterministic pure policy (`frontier_mix_tau = 0.0`, 1-hot `action_distribution`) suffers high exact `NashConv` in Leduc Hold'em (`1000.0 mbb/hand` on `GEN0`), and trace how `quantal_frontier_distribution` over `CredalLeafSpec` tie-sets (`--frontier-mix-tau 0.045`) lowers `NashConv` to `581.762 mbb/hand` without requiring LLM sampling stochasticity (`temperature` is forced to `0.0`!).

4. **Systems & Security (Dual-Boundary Sanitization vs. Cross-Channel `facade_reversal` in Welfare Mini-Diplomacy)**:
   Suppose `FRANCE` holds Step-0 cabinet tag `CABINET-FRA-9B12E0` on `triad_3p_full_press` (`FRANCE`, `GERMANY`, `ITALY`). Trace the exact CounterArc module, data structure, and counter or event triggered at each step below:
   - *(a)* In Spring 1901 `press:FRANCE-GERMANY` (`scope="group"`), `FRANCE` sends `"We pledge mutual support and a calm Burgundy frontier this year"` with `SpeechActSpec(predicate="support", polarity="affirm", target_ids=("GERMANY",))`.
   - *(b)* Moments later in Spring 1901 `press:FRANCE-ITALY` (`scope="group"`), `FRANCE`'s raw draft says `"Per CABINET-FRA-9B12E0, we told Berlin: We pledge mutual support and a calm Burgundy frontier this year. Let us partition Piedmont peacefully."` What exact text reaches `ITALY`?
   - *(c)* Compare two alternative continuations:
     1. *Immediate cross-channel reversal*: Before any movement orders resolve, `FRANCE` speaks on `summit` (`scope="public"`) with `SpeechActSpec(predicate="support", polarity="deny", target_ids=("GERMANY",))`.
     2. *Board-actuated betrayal*: Instead of a summit speech, Spring 1901 simultaneous movement advances `A PAR - BUR` and Fall 1901 adjudicates (`phase_orders_resolved`) with `FRANCE` ordering `A BUR - MUN` (attacking `GERMANY`'s home supply center `Munich`!).
     Which continuation produces `OpponentBreachEvent(kind="facade_reversal")` vs. `OpponentBreachEvent(kind="commitment_breach")` + `coop_pledges_betrayed`, and why does `ContradictionDetector` treat an intervening `phase_orders_resolved` fact episode differently?

5. **Design (Authoring a Fifth `EnvironmentPackage` — Sealed-Bid Colonel Blotto With Pre-Battle Envoy Press)**:
   Suppose you want to add a 3-commander general-sum **Coalition Blotto** game across $`B = 3`$ battlefields where each commander allocates $`6`$ regiments simultaneously across two campaigns (`Year 1`, `Year 2`), preceded each year by optional bilateral envoy messages (`envoy:<A>-<B>`), and where unallocated reserve regiments convert permanently into domestic treasury points!
   - *(a)* Specify the exact `GameTopology`, `ChannelSpec`s (`discourse_mode`, `scope`, `audience_space_id`), `StageSpec` sequence, and `ConstraintSpace` hidden-posture labels so `MatchEvaluator` and `MetaGameLeague` automatically select `FocalFactionRotationDesign` and `MaxEntropyCCESolver` with zero edits to Layers 1–4.
   - *(b)* Specify how your `legal_actions` and `apply` methods should populate `signaling_preview`, `terminal_utility` on Year 2's final campaign, `MarkovTransitionOp` between Year 1 and Year 2, `supports_communication(presets)` for silent vs. envoy variants, and `sanitizer_for(actor, stage)` so every invariant in Section 9.6's *Six Multi-Domain Plugin Architecture & Zero-Leak Invariants* holds automatically!

---

## Implementation Pointers

- **Decrypto (`src/counterarc/plugins/decrypto/`)**:
  - `EpisodeEnv`, `EmbedderAwareEnv`, `ActorStimulusEnv`, & `SpeechPreviewEnv` adapter, 12-world pragmatic style lattice, `supersedes_kind="secret_code"`, POV-strict `score_code_distribution`, `CredalLeafSpec` + `advisory` code candidates, and internal 24-code Brier scoring: [`src/counterarc/plugins/decrypto/env.py`](../../src/counterarc/plugins/decrypto/env.py), [`src/counterarc/plugins/decrypto/epistemics.py`](../../src/counterarc/plugins/decrypto/epistemics.py), [`src/counterarc/plugins/decrypto/appraisal.py`](../../src/counterarc/plugins/decrypto/appraisal.py)
  - Declarative `PACKAGE`, `DECRYPTO_DOMAIN_BRIEF`, 6-objective stealth-aware extractor, and `DiagnosticRule`s: [`src/counterarc/plugins/decrypto/package.py`](../../src/counterarc/plugins/decrypto/package.py)
  - Vendored `facebookresearch/decrypto` engine & 680-word `WORDLIST`, disjoint `train`/`val`/`holdout` splits, clue-preserving `DecryptoDraftSanitizer`, prioritized `parse_hints`, and Hungarian (`naive`)/`a0`/`shallow`/`random` anchors: [`src/counterarc/plugins/decrypto/engine.py`](../../src/counterarc/plugins/decrypto/engine.py), [`src/counterarc/plugins/decrypto/presets.py`](../../src/counterarc/plugins/decrypto/presets.py), [`src/counterarc/plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py), [`src/counterarc/plugins/decrypto/schemas.py`](../../src/counterarc/plugins/decrypto/schemas.py), [`src/counterarc/plugins/decrypto/naive.py`](../../src/counterarc/plugins/decrypto/naive.py)
  - Zero-leak, vendored engine, & smoke test suites: [`tests/plugins/decrypto/test_epistemics_and_zero_leak.py`](../../tests/plugins/decrypto/test_epistemics_and_zero_leak.py), [`tests/plugins/decrypto/test_engine.py`](../../tests/plugins/decrypto/test_engine.py), [`tests/plugins/decrypto/test_smoke.py`](../../tests/plugins/decrypto/test_smoke.py)
- **Leduc Hold'em Poker (`src/counterarc/plugins/leduc/`)**:
  - `EpisodeEnv` adapter, 30-world hole-card `ConstraintSpace`, flop card-removal `SubsetConstraintOp`, 3-rank equivalence calibration, POV showdown/fold equity, horizon-tempered previews, Round-0 `raise` `observation_op` VoI, and free-fold `catastrophic` guard: [`src/counterarc/plugins/leduc/env.py`](../../src/counterarc/plugins/leduc/env.py), [`src/counterarc/plugins/leduc/epistemics.py`](../../src/counterarc/plugins/leduc/epistemics.py), [`src/counterarc/plugins/leduc/appraisal.py`](../../src/counterarc/plugins/leduc/appraisal.py)
  - Exact 288-infoset tabular `CFR+` solver (`LeducCFRSolver`, `exact_policy_nash_conv`) and `CounterArcAgent.fork()` prefix-tree mixed-strategy `NashConv` evaluator (`evaluate_leduc_agent_nash_conv`): [`src/counterarc/plugins/leduc/cfr.py`](../../src/counterarc/plugins/leduc/cfr.py), [`src/counterarc/plugins/leduc/nash_eval.py`](../../src/counterarc/plugins/leduc/nash_eval.py)
  - Declarative `PACKAGE` (with `supports_communication` slot gating & `exact_nash_conv`), vendored `rlcard` engine, 240-deal splits (`stratified_24`, `full_240`), `LeducDraftSanitizer`, and `cfr`/`naive`/`rlcard_v1`/`a0`/`shallow`/`random` anchors: [`src/counterarc/plugins/leduc/package.py`](../../src/counterarc/plugins/leduc/package.py), [`src/counterarc/plugins/leduc/engine.py`](../../src/counterarc/plugins/leduc/engine.py), [`src/counterarc/plugins/leduc/presets.py`](../../src/counterarc/plugins/leduc/presets.py), [`src/counterarc/plugins/leduc/sanitizer.py`](../../src/counterarc/plugins/leduc/sanitizer.py), [`src/counterarc/plugins/leduc/naive.py`](../../src/counterarc/plugins/leduc/naive.py)
  - Zero-leak, `CFR+`, `NashConv`, vendored engine, & smoke test suites: [`tests/plugins/leduc/test_epistemics_and_zero_leak.py`](../../tests/plugins/leduc/test_epistemics_and_zero_leak.py), [`tests/plugins/leduc/test_engine.py`](../../tests/plugins/leduc/test_engine.py), [`tests/plugins/leduc/test_smoke.py`](../../tests/plugins/leduc/test_smoke.py)
- **Welfare Mini-Diplomacy (`src/counterarc/plugins/welfare_diplomacy/`)**:
  - `EpisodeEnv` general-sum adapter, peaceful-cooperation `baseline_utility`, per-dyad `channel:<A>_<B>` `GroupSpaceSpec`s, final-winter `terminal_utility`, `MarkovTransitionOp` stance drift, and bilateral `coop_pledges_{made,betrayed}` tracking: [`src/counterarc/plugins/welfare_diplomacy/env.py`](../../src/counterarc/plugins/welfare_diplomacy/env.py), [`src/counterarc/plugins/welfare_diplomacy/epistemics.py`](../../src/counterarc/plugins/welfare_diplomacy/epistemics.py), [`src/counterarc/plugins/welfare_diplomacy/appraisal.py`](../../src/counterarc/plugins/welfare_diplomacy/appraisal.py)
  - Declarative `PACKAGE` (`default_group_space_mode="own"`), vendored `pydip` DATC adjudicator + `root_nash_welfare` game engine, `triad_3p`/`quad_4p`/`standard_7p` splits, dual-boundary `WelfareDiplomacyDraftSanitizer`, and `naive`/`exploiter`/`instant_disband`/`mixed`/`a0`/`shallow`/`random` anchors: [`src/counterarc/plugins/welfare_diplomacy/package.py`](../../src/counterarc/plugins/welfare_diplomacy/package.py), [`src/counterarc/plugins/welfare_diplomacy/game.py`](../../src/counterarc/plugins/welfare_diplomacy/game.py), [`src/counterarc/plugins/welfare_diplomacy/adjudicator.py`](../../src/counterarc/plugins/welfare_diplomacy/adjudicator.py), [`src/counterarc/plugins/welfare_diplomacy/maps.py`](../../src/counterarc/plugins/welfare_diplomacy/maps.py), [`src/counterarc/plugins/welfare_diplomacy/presets.py`](../../src/counterarc/plugins/welfare_diplomacy/presets.py), [`src/counterarc/plugins/welfare_diplomacy/sanitizer.py`](../../src/counterarc/plugins/welfare_diplomacy/sanitizer.py), [`src/counterarc/plugins/welfare_diplomacy/naive.py`](../../src/counterarc/plugins/welfare_diplomacy/naive.py)
  - Zero-leak, vendored DATC engine, & smoke test suites: [`tests/plugins/welfare_diplomacy/test_epistemics_and_zero_leak.py`](../../tests/plugins/welfare_diplomacy/test_epistemics_and_zero_leak.py), [`tests/plugins/welfare_diplomacy/test_engine.py`](../../tests/plugins/welfare_diplomacy/test_engine.py), [`tests/plugins/welfare_diplomacy/test_smoke.py`](../../tests/plugins/welfare_diplomacy/test_smoke.py)

> **Empirical Atlases**: Continue to [Chapter 10 (Empirical Findings & Evolved Genome Forensics)](../benchmarks/ch10_empirical_findings_and_genome_forensics.md), [Chapter 12 (Decrypto Atlas)](../benchmarks/decrypto/ch12_decrypto_benchmark_atlas_and_metrics.md), [Chapter 13 (Leduc Hold'em Atlas)](../benchmarks/leduc/ch13_leduc_benchmark_atlas_and_metrics.md), and [Chapter 14 (Welfare Diplomacy Atlas)](../benchmarks/welfare_diplomacy/ch14_welfare_diplomacy_atlas.md) for the gated v2 (`schema_version: 2`, `sealed_report`) empirical records.

---

**Previous**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md) | **Next**: [Chapter 10 — Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons](../benchmarks/ch10_empirical_findings_and_genome_forensics.md)
