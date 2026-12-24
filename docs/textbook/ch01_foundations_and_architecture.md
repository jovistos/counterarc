# Chapter 1: Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate why naive transcript-driven language-model agents fail structurally in imperfect-information multi-agent games.
> 2. Explain CounterArc's **strict 5-layer import DAG**, reflection-free hexagonal ports (`EpisodeEnv`, `EpistemicParticipant`, `EvolutionBackend`), and five optional `@runtime_checkable` sub-protocols (`CoarseLabelEnv`, `ProjectedFrontierEnv`, `CheckpointableEnv`, `InfoSetSimulatorEnv`, `CompositionalActionEnv`).
> 3. Formalize any turn-based multi-agent match using `GameTopology`, `ChannelSpec`, `StageSpec` (including `calibration_timing`), typed `ActionCandidate` lookahead IR (`terminal_utility`, `FragileRoleSurvivalSpec`), and six discriminated-union `ObservationEvent.epistemic_ops` (including world-conditioned `ActionLikelihoodOp` and `RelationalClaimOp`).
> 4. Distinguish first-order private knowledge (`chain`) from higher-order coalition common knowledge (`group`) and table-wide common knowledge (`public`).
> 5. Justify why every seat owns a physically isolated epistemic world (`WorldMemoryAdapter` backed by `World.ephemeral()`), explain how `drive_match` pairs anti-hindsight fine and coarse calibration (`CalibrationEvaluator`) with concurrent simultaneous-stage dispatch, and identify the twelve static invariants enforced in CI.

*Before an agent can calculate probabilities, coordinate with allies, or craft persuasive speeches, we must settle a deeper foundational question: **what does an agent actually perceive, where do those perceptions live, and how do we prevent the rules of one specific game from contaminating the reasoning machinery itself?** This opening chapter establishes the physical and architectural bedrock on which every later probabilistic and game-theoretic mechanism rests.*

---

## 1.1 The Problem of Strategic Reasoning Under Imperfect Information

In a **perfect-information** game such as chess or Go, every participant looks at the exact same board. Nothing is hidden behind a screen; nobody wonders what cards an opponent drew at the start of the match. Strategic competence in that regime reduces to search and value estimation over a single, shared state tree.

Now imagine stepping into an **imperfect-information** multi-agent world—a cabinet negotiation, a sealed-bid procurement auction, an encrypted team communication channel, an imperfect-information poker hand, or a social-deduction table. Here, the true state of the world is **fragmented and asymmetrically distributed**. Seat 0 knows a secret that Seat 1 does not; Seats 2 and 3 share a covert partnership or bilateral press channel that Seat 4 can only guess at; meanwhile, everyone watches the same public speeches and moves, trying to reverse-engineer the hidden state from outward behavior.

In game theory, John Harsanyi (1967) showed that such situations require modeling not merely *states of the board*, but **epistemic types**: what each player knows, what each player believes other players know, and so on up an epistemic hierarchy. Concretely, any autonomous agent $i \in \mathcal{N}$ operating in an asymmetric domain must solve four tightly coupled problems on every single turn:

1. **Epistemic Partitioning**: Keep strict accounting of *who knows what*—separating private perceptions from secrets shared within a covert coalition or bilateral channel, and separating both from facts established publicly on the table.
2. **Inverse Behavioral Inference**: Work backward from observed actions, relational claims, commitments, and breaches to hidden types, recognizing that other players are neither omniscient calculators nor uniform random number generators—they may be confused, may echo the crowd to blend in, may repeat cheap-talk accusations, or may deliberately deceive and break earlier promises.
3. **Signaling, Survival, and Coordination**: Account for the two-way mirror of public action. Every move an agent makes *signals* something about its private state to watchful opponents (potentially exposing a fragile hidden role); simultaneously, when two allies act at the same instant without a private chat channel, they must coordinate silently without colliding.
4. **Credible, Leak-Free Communication**: Preview the persuasive impact and exposure risk of an utterance before speaking, calibrate assertiveness, evidence density, and commitment load to the audience being addressed, and persuade skeptical peers using arguments anchored exclusively in facts *they* can verify without letting private knowledge bleed through word choice, tone, or unspoken presuppositions.

### Why Flat-Transcript LLM Agents Fail

To appreciate why an explicit architecture is necessary, consider how language models are typically deployed in multi-agent games today—a baseline CounterArc formalizes and benchmarks directly as the **`A0` anchor**. In the flat-transcript paradigm, we construct a single prompt containing:
- a system header stating the agent's secret role and private observations (*"You are Merlin; Seats 2 and 4 are Evil"*), followed by
- a chronological transcript of every public speech, proposal, vote, and outcome so far, ending with *"What do you say or do next?"*

At small scale, this feels seductively simple. Yet notice what happens inside the transformer's context window: **private ground truth and public history sit side by side in a single undifferentiated token buffer.** Every attention head generating public speech attends simultaneously to secret facts and public events. The resulting failures are not occasional "hallucinations" to be fixed by clever prompt wording—they are structural consequences of collapsing the epistemic state:

- **Explicit and Presuppositional Leakage**: Even when sternly instructed *"Never reveal your role,"* a flat-transcript agent routinely leaks via presupposition—asking *"Seat 2, why are you pretending to support a clean team?"* on Round 1 before Seat 2 has done anything publicly suspicious. To an attentive adversary, the question itself gives away the speaker's secret vision.
- **Belief-Action Incoherence**: Because the model re-improvises its beliefs from raw text on every turn rather than maintaining an explicit posterior distribution, it frequently praises Seat 3 in discussion, votes against Seat 3 thirty seconds later, and forgets both two rounds onward.
- **Naivety Toward Consensus Imitation and Broken Promises**: When an undercover adversary calmly votes along with the majority—or makes cheap-talk bilateral peace pledges before invading—a flat prompt often treats surface agreeableness as proof of trustworthiness, failing to ask whether an adversary *trying to blend in* would have acted identically.
- **Simultaneous Tactical Collisions**: Give two identically prompted undercover allies the option to secretly sabotage a mission that needs only *one* sabotage card. Facing symmetric contexts, both models follow the same incentive and *both* sabotage—producing a glaring double-sabotage that burns both covers at once.

CounterArc replaces this flat-transcript paradigm with a **layered epistemic architecture** in which each of the four problems above is handled by a dedicated, mathematically grounded subsystem.

---

## 1.2 Strict 5-Layer DAG and Reflection-Free Hexagonal Isolation

Before building those subsystems, we face an engineering trap that quietly derails multi-agent AI codebases: **domain entanglement** and **reflection tunnels**.

When researchers build an agent for one benchmark—say, *Avalon*—it is tempting to sprinkle domain concepts throughout the codebase (`if role == "Merlin":`, `good`/`evil` faction literals, or `getattr(plugin, "optional_hook", None)` probes). The moment domain vocabulary or untyped reflection crosses into the core reasoning engine, two bad things happen:
1. **Scientific invalidity**: You can no longer tell whether your agent wins because its epistemic principles are sound or because you smuggled game-specific shortcuts into the harness.
2. **Brittle transferability**: Moving to a second, third, or fourth domain—such as cooperative codebreaking in *Decrypto*, imperfect-information betting in *Leduc Hold'em*, or general-sum bilateral negotiation in *Welfare Diplomacy*—forces ad-hoc conditionals across every layer.

CounterArc prevents both failure modes by combining **Hexagonal Architecture** (Ports and Adapters) with a **strict 5-layer directed acyclic import graph (DAG)**:

| Layer | Packages | Allowed Internal CounterArc Imports | Role |
| :---: | :--- | :--- | :--- |
| **1** | `core` | `core` | `GameTopology`, `ChannelSpec`/`StageSpec`, typed epistemic IR (`BeliefUpdateOp`, `LeafSpec`, `FragileRoleSurvivalSpec`, `extract_relational_stances`), declarative 6-slot `GenomeSchema` (frozen `PARAMS`/`PARAM_BOUNDS`), AST + persistent `forkserver` sandbox, reflection-free ports & sub-protocols, `CalibrationEvaluator`, QBR likelihood synthesis, thread-safe `LLMClient`/`InferenceSession`, anti-hindsight parallel `drive_match`. |
| **2** | `runtime` | `core`, `runtime` | 6-slot cognitive agent (`CounterArcAgent` with `fork()`): `WorldMemoryAdapter` (`World.ephemeral()`), `HeterogeneousBeliefTracker` (conditioned likelihoods, `RelationalClaimOp`, `preview_utterance`), `SymmetryCoordinator`, `SpeculativeSignalingPlanner` (`terminal_utility`, `FragileRoleSurvivalSpec`), `CrediblePersuasionFramer`, `VerifiedSpeechPipeline`, `FrontierActionSelector`, `EpisodeCognitiveTrace`. |
| **3** | `league` | `core`, `league` | Topology-dispatched `RotationDesign`, `DuplicateMatchRunner`, `PopulationAggregate`, paired statistics & sequential paired racing (`empirical_bernstein_radius`, `studentized_bootstrap_ci`), 2-tier `FrozenListenerGate`, stationary `MetaGameLeague` (Minimax / Max-Entropy CCE), dossier-guided `UnilateralRegretEvaluator`. |
| **4** | `critic`, `archive`, `optimizers` | `critic` $\to$ `core`; `archive` $\to$ `core`, `critic`; `optimizers` $\to$ `core`, `archive` (`protocol`/`local_pareto` $\to$ `optimizers.protocol` only; `gepa` in `gepa_backend.py` only) | Hindsight counterfactual 6-slot `EpistemicCritic`, `RLVRExporter`, `Rung0BehavioralGate`, immutable `TraceArchive` (`payload_bank.json`), `MetaHarnessProposer`, Deb feasibility-first `EvolutionBackend` port, multi-child `LocalParetoBackend`, zero-LLM `OfflineTraceEvaluator`, LHS + Sep-CMA-ES `ParamsTuner`, single-file isolated `GepaEvolutionBackend`. |
| **5** | `suite`, `plugins`, `cli` | `suite` $\to$ Layers 1–4; `plugins/<env>` $\to$ `core` (+ `suite` in `package.py` only); `cli` $\to$ `core`, `archive`, `optimizers`, `suite` | Declarative `EnvironmentPackage`, lazy `PluginRegistry` (+ external entry points), deterministic `ParallelMatchExecutor`, unified `BenchmarkSuite` (deal cache, racing, grouped Slot Shapley `ablate`, exact `nash-conv`), 6-gate `report.py` (`build-report`), four built-in environment plugins, 7-subcommand CLI. |

```mermaid
flowchart TB
    subgraph L5["Layer 5: Suite, Plugins & CLI"]
        CLI["cli.py (crossplay, evolve, ablate, exploit,\nnash-conv, build-report, inspect-archive)"]
        Suite["suite/ (package, registry, executor,\nharness, report)"]
        Plugins["plugins/ (avalon, decrypto,\nleduc [cfr, nash_eval], welfare_diplomacy)"]
    end

    subgraph L4["Layer 4: Evolution & Critique"]
        Critic["critic/ (postmortem, rlvr_export)"]
        Archive["archive/ (store, rung0_gate, proposer)"]
        Opt["optimizers/ (protocol, local_pareto,\noffline_ope, params_tuner, gepa_backend)"]
    end

    subgraph L3["Layer 3: Empirical Game Theory"]
        League["league/ (rotation, runner, stats,\nanti_cipher, metagame, regret)"]
    end

    subgraph L2["Layer 2: Private Epistemic Runtime"]
        Runtime["runtime/ (agent, memory, belief_tracker,\ncoordinator, planner, persuasion, speech, selector, trace)"]
    end

    subgraph L1["Layer 1: Core Ports & Typed Epistemic IR"]
        Core["core/ (topology, channels, epistemic_ir, genome_schema,\nsandbox, ports, calibration, qbr, llm, match)"]
    end

    CLI --> Suite
    CLI --> Archive
    CLI --> Opt
    Suite --> L4
    Suite --> L3
    Suite --> L2
    Plugins --> Core
    L4 --> Core
    L3 --> Core
    L2 --> Core
```

> [!IMPORTANT]
> **Static Architectural Invariants (Enforced by Automated Tests)**
> Architectural diagrams rot quickly unless backed by executable invariants. CounterArc enforces **twelve** hard boundary and sanity checks statically in continuous integration (`tests/test_architecture_isolation.py`):
> 1. **Strict 5-Layer Import DAG**: Every `import` and `from ... import` statement across `src/counterarc/` is parsed with `ast` and verified against the layer table above—for instance, `runtime`, `league`, `critic`, `archive`, and `optimizers` can never import one another laterally or import `plugins.*`, and `optimizers/protocol.py` / `local_pareto.py` stay isolated from `gepa_backend.py`.
> 2. **Single-File Optimizer Isolation**: External `gepa` / `gepa.*` is imported in *exactly one* adapter module (`optimizers/gepa_backend.py`); every other module speaks only the zero-dependency `EvolutionBackend` protocol.
> 3. **Zero Avalon Vocabulary Outside `plugins/avalon/`**: Regex scanners forbid Avalon role terms (`Merlin`, `Morgana`, `Mordred`, `Oberon`, `Percival`, `Assassin`, `quest_leader`) everywhere outside `plugins/avalon/`.
> 4. **Zero Welfare Diplomacy Vocabulary Outside `plugins/welfare_diplomacy/`**: Regex scanners forbid diplomacy literals (`welfare_points`, `root_nash_welfare`, `szykman`, `cabinet_directive`, `supply_centers`) everywhere outside `plugins/welfare_diplomacy/`.
> 5. **Zero Binary Manichean String Constants Outside `plugins/avalon/`**: AST constant scanners forbid `"good"` and `"evil"` string literals everywhere outside `plugins/avalon/`.
> 6. **Zero `getattr(...)` Port Tunnels**: Every module outside the vendored plugin `sanitizer.py` files is statically banned from calling `getattr(...)`—eliminating hidden optional-method backdoors.
> 7. **Zero `inspect.signature` Port Tunnels**: Signature introspection across ports is banned statically; implementing explicit `@runtime_checkable` protocols is the entire contract.
> 8. **Zero Private `canonarc` Internal Access**: AST and regex scanners ban `._runtime` attribute access and `timeline.store` everywhere.
> 9. **Public `canonarc` Subpackage Allow-List**: Only documented public `canonarc` subpackages (`bible`, `embedders`, `engine`, `epistemics`, `extractors`, `hooks`, `keys`, `models`, `observability`, `policy`, `presets`, `store`, `tom`, `verify`, `voice`, `workflows`) may be imported.
> 10. **Runtime Never Imports Plugins**: Explicitly double-checked so Layer 2 remains 100% environment-agnostic.
> 11. **Domain-Clean Public Core Exports**: `counterarc.__all__` and `counterarc.core.__all__` are verified free of domain terms.
> 12. **Sandbox Validator Smoke**: Verifies pure functions pass while `import os` and `open(...)` are rejected statically.

---

## 1.3 The Universal Match Abstraction, Optional Sub-Protocols, and Typed Epistemic IR

If Layer 1 (`core`) and Layer 2 (`runtime`) are forbidden from knowing what a "quest," a "clue," a "pot," or a "supply center" is—and forbidden from probing untyped metadata with `getattr`—how can they plan ahead, update Bayesian beliefs, coordinate teammates, score coarse side calibration, or track commitments across four completely different game families?

The answer is **inversion of domain semantics into a strongly typed Epistemic Intermediate Representation (IR)** built on Pydantic `BaseModel`s with `frozen=True, extra="forbid"`, paired with explicit `@runtime_checkable` structural protocols (`core/ports.py`). Every environment plugin implements **`EpisodeEnv`**—which exposes `reset`, `topology`, `participants`, `epistemic_seed`, `initial_observations`, `current_stage`, `legal_actions`, `sanitizer_for`, `communication_goals`, `advance_chance`, `apply`, `is_terminal`, `ground_truth_labels`, and `seat_outcomes`—and may opt into five **additive `@runtime_checkable` sub-protocols** without breaking any existing plugin:

| Optional Sub-Protocol (`core/ports.py`) | Method Contract | Purpose |
| :--- | :--- | :--- |
| **`CoarseLabelEnv`** | `coarse_ground_truth_labels() -> Mapping[str, Collection[str]]` | Exposes faction/side equivalence classes (e.g., Good vs. Evil sets in Avalon) so `drive_match` records Side Brier alongside fine-grained role Brier. |
| **`ProjectedFrontierEnv`** | `projected_frontier(actor_id, stage, *, belief_view, max_candidates) -> tuple[ActionCandidate, ...]` | Exposes an upcoming action frontier during a prior communication stage for cross-stage speech-to-action coupling. |
| **`CheckpointableEnv`** | `clone_state() -> Any`, `restore_state(snapshot)` | Enables deterministic environment snapshotting and branched match replay. |
| **`InfoSetSimulatorEnv`** | `determinize(actor_id, world_assignment, *, seed) -> EpisodeEnv` | Materializes a determinized child environment consistent with an actor's information set for multi-ply lookahead. |
| **`CompositionalActionEnv`** | `action_components(actor_id, stage, *, belief_view) -> Mapping[str, tuple[str, ...]]` | Exposes factorized action components for domains whose flat action menu grows combinatorially. |

### 1.3.1 Structural Game Topology (`GameTopology`)

Many multi-agent systems implicitly hard-code a binary `good` vs. `evil` side split. That assumption breaks the moment you step into heads-up poker (`player_0` vs. `player_1` scored in big blinds) or 4-power general-sum diplomacy (`AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY` scored in permanent welfare points).

CounterArc replaces binary sides with an immutable **`GameTopology`** value object (`core/topology.py`):
- **`payoff_kind`**: One of `"zero_sum"`, `"team_zero_sum"`, `"general_sum"`, or `"cooperative"`.
- **`factions`**: Ordered tuple of unique `FactionId`s (e.g., `("resistance", "spies")`, `("encryptor", "interceptor")`, `("player_0", "player_1")`, or sovereign power names).
- **`seat_factions`**: Exact mapping from every `SeatId` to its `FactionId`.
- **`utility_unit`**, **`baseline_utility`**, and **`raw_utility_bounds`**: Maps domain-native payoffs (e.g., win shares in $[0, 1]$, poker big blinds in $[-13, +13]$, or welfare points) linearly and deterministically into a normalized $[0, 1]$ meta-game utility via `topology.normalize_utility(raw)`.

As we will see in Chapter 6, `GameTopology` automatically drives both **seat rotation design** (`FactionSwapDesign` vs. `FocalFactionRotationDesign`) and **meta-game equilibrium solver selection** (`ZeroSumMinimaxSolver` vs. `MaxEntropyCCESolver`) with zero game-specific conditionals!

### 1.3.2 First-Class Channels, Stages, and Calibration Timing (`ChannelSpec`, `StageSpec`)

Communication is a first-class structural property of a stage rather than an ad-hoc string convention (`action_id == "speak"` or `metadata["speech"]`).

- **`ChannelSpec`** (`core/channels.py`) declares a named communication channel: its `channel_id` (e.g., `"discussion"`, `"clue_broadcast"`, `"table_talk"`, `"press:ENGLAND-FRANCE"`, or `"summit"`), visibility `scope` (`"public"`, `"group"`, or `"chain"`), explicit `recipients`, `audience_space_id` (the belief space representing the addressed listeners, defaulting to `"public"`), and whether speech is `mandatory`.
- **`StageSpec`** specifies one turn in an episode:
  - **`kind`**: `"sequential"` (single active actor), `"simultaneous"` (multiple concurrent actors), `"chance"` (Nature resolves via `env.advance_chance(stage)`), or `"terminal"`.
  - **`modality`**: `"action"`, `"communication"`, `"joint"`, `"chance"`, or `"terminal"`.
  - **`actor_ids`**, **`action_ids`**, optional **`channel: ChannelSpec`**, **`stimulus`**, **`terminal`**, **`domain_context`**, and **`calibration_timing: Literal["pre_observe", "post_observe", "none"] = "pre_observe"`**—explicitly telling `drive_match` whether beliefs should be scored *before* applying the stage's observations (preventing hindsight leakage when a stage reveals ground truth!) or *after*.

When an actor responds, it returns a typed **`TurnDecision`** containing `actor_id`, `stage_id`, `action_id`, optional `utterance: UtteranceSubmission` (carrying `text`, `channel_id`, and structured **`speech_acts: tuple[SpeechActSpec, ...]`** with `predicate`, `polarity` $\in \{\texttt{affirm}, \texttt{deny}, \texttt{include}, \texttt{exclude}, \texttt{promise}\}$, and `target_ids`), plus optional `reasoning` and `metadata`.

### 1.3.3 Typed Action Candidates (`ActionCandidate`)

Rather than returning bare action strings or untyped metadata dictionaries, `env.legal_actions(actor_id, stage, belief_view=...)` returns a tuple of typed **`ActionCandidate`** objects (`core/epistemic_ir.py`). Each candidate exposes its strategic semantics through explicit, statically typed fields:

- **`signaling_preview: ActionLikelihoodOp | None`**: The exact public or group behavioral likelihood update this move would emit—using the *same* `ActionLikelihoodOp` schema (including optional world-conditioned likelihoods!) used after commit so preview and commit can never drift.
- **`signaling_target: SubsetProbabilityTarget | None`**: A declarative subset-count probability target (`entities`, `target_labels`, `min_count`, `max_count`, `scale`) for credal signal bounds.
- **`outcome_branches: tuple[OutcomeBranchSpec, ...]`**: Probabilistic next-step contingencies (with optional voter `approvals`, `terminal` flag, **`terminal_utility: float | None`**, and optional **`fragile_survival: FragileRoleSurvivalSpec | None`** for fragile-role exposure discounting, Chapter 3), each carrying a discriminated-union **`LeafSpec`**:
  - `PointLeafSpec` (`value`, `confidence`, `support`, `risk`, `terminal`, `terminal_utility`, `domain_features`),
  - `CredalLeafSpec` (explicit `expected`, `lower`, and `upper` `PointLeafSpec` bounds), or
  - `SubsetThresholdLeafSpec` (domain-neutral binomial threshold expectation evaluated against the agent's live `focal_space`, Chapter 3).
- **`catastrophic: bool` & `catastrophic_guard: SubsetZeroGuard | None`**: Hard safety markers flagging an action as catastrophic either statically or whenever `focal_space` proves a target subset is empty ($P_{\text{foc}}(\text{count} = 0) \ge 1 - 10^{-9}$).
- **`coordination: QuotaCoordinationSpec | PartitionCoordinationSpec | None`**: Typed common-knowledge symmetry-breaking directives (Chapter 3).
- **`commitment_effects: tuple[CommitmentEffectSpec, ...]`**: Typed commitments (`predicate`, `polarity`, `target_ids`) that taking this action entails, enabling both self-contradiction lookahead (Chapter 3) and incoming opponent breach detection (Chapter 2).

### 1.3.4 Scoped Observations (`ObservationEvent`), Six `epistemic_ops`, and Shared Stance Extraction

After active seats submit decisions (`env.apply(decisions)`), the environment emits a batch of **`ObservationEvent`** records. Each event declares two orthogonal dimensions:

1. **Epistemic Visibility Scope (`scope`)**: Grounded directly in epistemic logic:

| Scope | Recipient Set | Epistemic Logic Meaning | Concrete Intuition |
| :--- | :--- | :--- | :--- |
| **`public`** | All seats $\mathcal{N}$ | **Table-wide common knowledge**: everyone knows $X$, everyone knows that everyone knows $X$, ad infinitum. | A public speech, revealed vote tally, broadcast clue, or public summit. |
| **`group`** | Specified `group_members` $G \subseteq \mathcal{N}$ | **Coalition common knowledge**: every $i \in G$ knows $X$, knows every $j \in G$ knows $X$, etc., while seats outside $G$ observe nothing. | Covert allies opening their eyes at night, teammates sharing a secret codebook, or bilateral private press between two powers. |
| **`chain`** | Specified `chain` $(i_1, \dots, i_k)$ | **Private or nested perspective**: typically a singleton `(seat_id,)` representing private first-order perception with *no* shared common knowledge. | Your own dealt role or hole card, an asymmetric private vision of suspects, or a secret round code drawn by the encoder alone. |

2. **Typed Belief-Update Operations (`epistemic_ops: tuple[BeliefUpdateOp, ...]`)**: Instead of scraping untyped payloads, `HeterogeneousBeliefTracker.apply_op` dispatches over **six** discriminated-union `BeliefUpdateOp` variants:
   - `ActionLikelihoodOp` (soft behavioral update—flat or **world-conditioned** on `condition_entities`/`condition_labels`/`conditioned_label_likelihoods`—plus optional `approval` and `commitment_effects`),
   - `SubsetConstraintOp` (hard cardinality constraint pruning impossible worlds),
   - `SubsetCountLikelihoodOp` (stochastic binomial subset-count observation),
   - `MarkovTransitionOp` (latent-state drift transition kernel),
   - `CommitmentObservedOp` (structured commitments declared by an actor in an utterance), and
   - **`RelationalClaimOp`** (natural-language accusation, vouch, inclusion, or exclusion directed from `speaker_id` toward `target_id`, scored jointly over speaker role $\times$ target label with credibility weighting and echo discounting, Chapter 2).

To guarantee that plugins (emitting `RelationalClaimOp` from sanitized public discussion) and `runtime/memory.py` (`CommitmentParser`) parse negation and stances identically, Layer 1 provides a single domain-general helper **`extract_relational_stances(text, *, actor_id, entities)`** (`core/epistemic_ir.py`), splitting clauses on punctuation and contrastives (`but`, `however`, `while`, `whereas`), handling 24-character negation windows (`won't`, `never`, `not`, etc.), and returning deduplicated `(claim_kind, polarity, target_id)` tuples excluding self-references.

> [!TIP]
> **Common Pitfall: Confusing Two `chain` Events with One `group` Event**
> Suppose Seats 1 and 3 are covert partners. Why not send a private `chain=("seat_1",)` message to Seat 1 saying *"Seats 1 and 3 are partners"* and a separate private `chain=("seat_3",)` message to Seat 3 saying the same thing?
> Because **mutual knowledge is not common knowledge**! With two separate `chain` events, Seat 1 knows Seat 3 is a partner, *but Seat 1 has no structural proof on its timeline that Seat 3 knows that Seat 1 knows it* (think of an asymmetric spy who sees their boss while the boss stays blindfolded). A single `scope="group"` event with `group_members=("seat_1", "seat_3")` certifies higher-order common knowledge within $\{1, 3\}$—the exact mathematical precondition required in Chapter 3 for `SymmetryCoordinator` to break symmetry without talking.

---

## 1.4 Per-Seat Epistemic Isolation, Anti-Hindsight Calibration, and the Match Driver

Having defined visibility scopes on paper, how do we enforce them in software so that hidden information can *never* leak accidentally across seats?

In many multi-agent frameworks, a single master `GameState` object is passed into every agent's `act(state)` method, trusting each agent to read only `state.public_view` and ignore `state.secret_roles`. From both a security and an evolutionary standpoint, shared-memory state is fatal: a formatting bug or an evolved scoring heuristic (Chapter 5) can inadvertently correlate with privileged truth, yielding superhuman benchmark scores that collapse in deployment.

CounterArc enforces **physical epistemic isolation** at the driver boundary (`core/match.py`):

1. **One Private Ephemeral `World` per Seat (`WorldMemoryAdapter`)**: Every `CounterArcAgent` owns its own completely separate in-memory `canonarc.World.ephemeral()` and timeline inside `WorldMemoryAdapter` (`runtime/memory.py`). Seat 0 and Seat 1 share zero mutable state, zero database tables, and zero memory references. When an agent is forked (e.g., for exact prefix-tree `NashConv` evaluation in Chapter 9), `WorldMemoryAdapter.fork()` creates a structurally shared copy-on-write branch via `timeline.branch(...)` without copying the entire world history.
2. **Epistemic Seeding (`initialize_epistemics`)**: Before step 0, `drive_match` calls `env.epistemic_seed(seat)` for each participant and passes the resulting `EpistemicSeed` (`public_space`, `focal_space`, `group_spaces`, `fact_predicates` — all typed against the `canonarc.tom.BeliefSpace` protocol seam) to `agents[seat].initialize_epistemics(seed)`.
3. **Scope-Filtered Delivery (`observations_for_seat`)**: Whenever `env.initial_observations()`, `env.advance_chance(stage)`, or `env.apply(decisions)` emits a batch of `ObservationEvent`s, `drive_match` filters the batch independently for every seat $i \in \mathcal{N}$ via the pure visibility predicate `event_visible_to(event, seat_id)`:

$$
\text{visible}(e, i) \iff \begin{cases} \text{true} & \text{if } \text{scope}(e) = \texttt{public}, \\ i \in \text{group\_members}(e) & \text{if } \text{scope}(e) = \texttt{group}, \\ i \in \text{chain}(e) & \text{if } \text{scope}(e) = \texttt{chain}. \end{cases}
$$

> **Worked Micro-Trace: Physical World Isolation Across Three Seats**
> Suppose a 3-seat game (`seat_0`, `seat_1`, `seat_2`) initializes with four `ObservationEvent`s at Step 0:
> - $e_1$: `scope="public"` — *"Match started: 3 seats, 2 operatives and 1 saboteur."*
> - $e_2$: `scope="chain", chain=("seat_0",)` — *"You are the Informed Operative; `seat_2` is the Saboteur."*
> - $e_3$: `scope="chain", chain=("seat_1",)` — *"You are an Uninformed Operative."*
> - $e_4$: `scope="chain", chain=("seat_2",)` — *"You are the Saboteur."*
>
> After `drive_match` runs `observations_for_seat`, the three agents' timelines contain physically distinct histories:
> - **`seat_0`'s World**: $[e_1, e_2]$ — knows the rules *and* knows `seat_2` is the Saboteur, while recording that $e_2$ arrived via private `chain` (not `public`!).
> - **`seat_1`'s World**: $[e_1, e_3]$ — knows only its own role; `seat_0` and `seat_2` are completely symmetric suspects.
> - **`seat_2`'s World**: $[e_1, e_4]$ — knows it is the Saboteur, *but has zero record of $e_2$* and therefore cannot tell whether `seat_0` or `seat_1` is the Informed Operative!
>
> Even if `seat_1`'s reasoning code inspected every byte of its own `canonarc.World`, $e_2$ and $e_4$ simply are not there to be leaked or reward-hacked.

4. **Read-Only Seat `BeliefView`, Communication Goals, and Parallel Simultaneous Dispatch**: On every decision stage, `drive_match` extracts each active seat's read-only **`BeliefView`** (`focal_id`, `marginals(space)`, `group_marginals(target_labels, space)`, `prob_subset_count(...)`, `entropies()`) on the match thread and passes it into `env.legal_actions(actor, stage, belief_view=...)` and (on communication/joint stages) `env.communication_goals(actor, stage, belief_view=...)`, bundling them into `TurnContext`. On `stage.kind == "simultaneous"` stages, when `max_parallel_actors > 1`, `drive_match` dispatches each seat's `agents[actor].decide(...)` concurrently inside a `ThreadPoolExecutor` using `contextvars.copy_context()`—parallelizing simultaneous ballots, guesses, or order slates safely with zero races on `env`!
5. **Anti-Hindsight Fine & Coarse Online Proper-Scoring Calibration (`CalibrationEvaluator`)**: Scoring beliefs *after* a stage that reveals ground truth would award artificially perfect hindsight Brier scores! `drive_match` therefore respects `stage.calibration_timing` (default `"pre_observe"`):
   - When `calibration_timing == "pre_observe"`, `drive_match` scores every participant's live `BeliefView` **before** calling `agents[seat].observe(visible)` (falling back to a single end-of-match score only if a `"none"` stage terminated the game before any `"post_observe"` stage).
   - For fine-grained `env.ground_truth_labels()`, `CalibrationEvaluator` (`core/calibration.py`) computes proper multi-class Brier error ($\frac{1}{K}\sum_k (p_k - y_k)^2$ for singleton true labels with $K \ge 2$, or $(p_{\text{true}} - 1)^2$ for multi-label equivalence classes), logarithmic loss ($-\log \max(10^{-6}, p_{\text{true}})$), and 10-bin Expected Calibration Error (ECE):
     $$
     \text{ECE} = \sum_{m=1}^{B} \frac{|I_m|}{N} \left| \text{conf}(I_m) - \text{acc}(I_m) \right|, \qquad B = 10.
     $$
   - Whenever `isinstance(env, CoarseLabelEnv)` holds (such as Avalon's Good vs. Evil side equivalence classes), `drive_match` runs a parallel second `CalibrationEvaluator` over `env.coarse_ground_truth_labels()` and merges `side_brier_count` and `side_brier_sum` into each seat's immutable **`SeatOutcome`** alongside `brier_count`, `brier_sum`, `log_loss_sum`, and `ece`! This allows apples-to-apples calibration comparison even against baselines (like `Naive` or `A0`) that output only binary side probabilities.

When the episode ends, `drive_match` notifies `agents[seat].finish_match(outcome)`, attaches per-step `CalibrationPoint`s onto each seat's `EpisodeCognitiveTrace`, and returns a complete **`MatchRecord`**—preserving `utterances_by_seat`, `public_utterances_by_seat`, **`group_utterances_by_seat`**, `mandatory_comm_stages_by_seat`, `ground_truth_labels`, `worlds`, and `cognitive_traces` for Chapters 6 and 7.

6. **Thread-Safe Inference Sessions (`LLMClient`, `InferenceSession`, `ComputeBudget`)**: Beneath the match driver, `core/llm.py` delegates live providers (`deepseek`, `gemini`, `lmstudio`, `openai`) to `canonarc.extractors.OpenAICompatibleExtractor` (while keeping a deterministic `stub` provider for CI). Stage tags (`client.stage("speech")`, `"action"`, `"proposal"`) and per-deal **`InferenceSession`** / **`ComputeBudget`** bindings live in Python `contextvars` with lock-protected aggregate accounting and pre-call `BudgetExhaustedError` enforcement, so a single `LLMClient` can be shared safely across both deal-level and simultaneous-actor worker threads (Chapter 6).

```mermaid
sequenceDiagram
    participant Env as EpisodeEnv
    participant Drv as drive_match (Core)
    participant Cal as CalibrationEvaluator (+Coarse)
    participant A as Seat 0 (CounterArcAgent)
    participant B as Seat 1 (CounterArcAgent)

    Drv->>A: initialize_epistemics(env.epistemic_seed(seat_0))
    Drv->>B: initialize_epistemics(env.epistemic_seed(seat_1))
    Env->>Drv: initial_observations() [scoped batch]
    Drv->>A: observe(observations_for_seat(..., seat_0))
    Drv->>B: observe(observations_for_seat(..., seat_1))

    loop Until stage is None or terminal
        Drv->>Env: current_stage()
        Env-->>Drv: StageSpec(kind, modality, actors, channel, calibration_timing)
        alt stage.kind == "chance"
            Drv->>Env: advance_chance(stage)
        else sequential / simultaneous (parallel if max_parallel_actors > 1)
            Drv->>Env: legal_actions + communication_goals (with live BeliefView)
            Drv->>A: decide(stage, legal_actions, TurnContext)
            A-->>Drv: TurnDecision(action_id, utterance)
            Drv->>Env: apply(decisions)
        end
        Env-->>Drv: ObservationEvent batch (with 6 typed epistemic_ops)
        opt calibration_timing == "pre_observe"
            Drv->>Cal: evaluate_step(step, belief_view, ground_truth + coarse)
        end
        Drv->>A: observe(observations_for_seat(..., seat_0))
        Drv->>B: observe(observations_for_seat(..., seat_1))
        opt calibration_timing == "post_observe"
            Drv->>Cal: evaluate_step(step, belief_view, ground_truth + coarse)
        end
    end

    Drv->>Env: seat_outcomes()
    Drv->>A: finish_match(SeatOutcome + Fine/Coarse Calibration)
    Drv->>B: finish_match(SeatOutcome + Fine/Coarse Calibration)
```

---

## 1.5 Summary

Chapter 1 established the **structural, typed, and physical isolation bedrock** of CounterArc:
- Naive flat-transcript agents fail because mixing private secrets and public events in one undifferentiated token stream triggers presuppositional leaks, erratic beliefs, consensus gullibility, and allied collisions.
- CounterArc's **strict 5-layer import DAG**, **reflection-free hexagonal ports** (`EpisodeEnv`, `EpistemicParticipant`, `EvolutionBackend`), and **five additive `@runtime_checkable` sub-protocols** keep every layer clean of domain vocabulary, `getattr` tunnels, and private engine internals, enforced by twelve static CI tests.
- **`GameTopology`**, **`ChannelSpec`/`StageSpec` (`calibration_timing`)**, **typed `ActionCandidate` lookahead IR** (`terminal_utility`, `FragileRoleSurvivalSpec`), and **scoped `ObservationEvent`s with six discriminated-union `epistemic_ops`** express zero-sum, team zero-sum, general-sum, and cooperative imperfect-information games in one universal language.
- **Per-seat `WorldMemoryAdapter` (`World.ephemeral()`) isolation** paired with scope-filtered delivery, concurrent simultaneous-stage dispatch, and anti-hindsight fine + coarse `CalibrationEvaluator` scoring makes cross-seat eavesdropping physically impossible while measuring belief calibration rigorously.

Yet physical isolation alone only guarantees that each agent *stores* the right memories. It does not yet tell an agent *what to believe* about the secrets it cannot see—nor how to model what the table, a covert coalition, or an informed adversary currently believes about *it*. Turning typed epistemic operations into exact, multi-perspective probabilistic beliefs is the task of **Chapter 2**.

---

## Theoretical & Bibliographic Notes

- **Incomplete-Information Games & Epistemic Types**: John C. Harsanyi's three-part landmark (*"Games with Incomplete Information Played by 'Bayesian' Players"*, *Management Science*, 1967–1968) formalized asymmetric private secrets via type spaces and common priors—the conceptual ancestor of CounterArc's `EpistemicSeed` and initial `ObservationEvent` partitioning.
- **Common Knowledge vs. Mutual Knowledge**: Robert J. Aumann (*"Agreeing to Disagree"*, *Annals of Statistics*, 1976) and Ronald Fagin, Joseph Y. Halpern, Yoram Moses, and Moshe Y. Vardi (*Reasoning About Knowledge*, MIT Press, 1995) formalized the distinction between individual knowledge ($K_i \varphi$) and group common knowledge ($C_G \varphi$) captured by CounterArc's `chain` versus `group` scopes.
- **Proper Scoring Rules & Calibration**: Glenn W. Brier (1950) and Tilmann Gneiting & Adrian E. Raftery (*"Strictly Proper Scoring Rules, Prediction, and Estimation"*, *JASA*, 2007) established Brier score and logarithmic loss as strictly proper scoring rules incentivizing honest probability reporting, complemented by binned Expected Calibration Error (Guo et al., *ICML*, 2017).
- **Hexagonal Architecture**: Alistair Cockburn's *Ports and Adapters* pattern (2005) introduced protocol-driven isolation so core logic remains invariant across environments and optimizers.

---

## Exercises

1. **Conceptual (Isolation vs. Prompt Censorship)**: Suppose a developer proposes saving memory by storing one shared `World` for all five seats and filtering observations only inside the prompt-builder function right before calling the LLM. Identify *two* distinct failure modes (one during software maintenance and one during Chapter 5 evolutionary search) that per-seat `WorldMemoryAdapter` isolation prevents but prompt-time filtering leaves vulnerable.
2. **Analytical (Anti-Hindsight Calibration Timing)**: Suppose a stage reveals the true hidden labels of all seats inside `env.apply(decisions)` (e.g., an end-of-hand showdown in poker). Trace what happens to an agent's Brier score if `StageSpec.calibration_timing` were mistakenly set to `"post_observe"` instead of `"pre_observe"`, and explain why `drive_match` defaults to `"pre_observe"`.
3. **Analytical (Common Knowledge vs. Private Chains)**: Consider a 4-seat game where Seats 1 and 2 are allies. Compare World State $\mathcal{W}_{\text{group}}$ (where Seats 1 and 2 receive `ObservationEvent(scope="group", group_members=("seat_1", "seat_2"), summary="1 and 2 are allies")`) against World State $\mathcal{W}_{\text{chain}}$ (where Seat 1 receives `chain=("seat_1",)` and Seat 2 receives `chain=("seat_2",)` with the same text). Write out the second-order knowledge statement *"Seat 1 knows that Seat 2 knows that 1 and 2 are allies."* In which world state does this statement hold without extra assumptions about the rules, and why?
4. **Design (Typed IR for a Sealed-Bid Auction)**: Imagine adapting a 3-bidder sealed-bid second-price (Vickrey) auction with an optional pre-bid chat channel to `EpisodeEnv`. Specify:
   - *(a)* the `GameTopology` (`payoff_kind`, `factions`, `utility_unit`),
   - *(b)* the `StageSpec.kind`, `modality`, `calibration_timing`, and `ChannelSpec` for chat vs. bidding,
   - *(c)* the `ObservationEvent.scope` for each bidder's private valuation vs. the winner announcement, and
   - *(d)* which typed fields on `ActionCandidate` allow `SpeculativeSignalingPlanner` to evaluate bid shading without importing auction formulas into `counterarc.runtime`.

---

## Implementation Pointers

- Structural game topology (`GameTopology`): [`src/counterarc/core/topology.py`](../../src/counterarc/core/topology.py)
- Channels, stages, utterances, decisions, and seat outcomes (`ChannelSpec`, `StageSpec`, `CalibrationTiming`, `SpeechActSpec`, `TurnDecision`, `SeatOutcome`): [`src/counterarc/core/channels.py`](../../src/counterarc/core/channels.py)
- Typed epistemic IR (`ActionCandidate`, `ObservationEvent`, `BeliefUpdateOp`, `RelationalClaimOp`, `FragileRoleSurvivalSpec`, `LeafSpec`, `CoordinationSpec`, `BeliefView`, `EpistemicSeed`, `GoalOption`, `extract_relational_stances`): [`src/counterarc/core/epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py)
- Reflection-free structural ports & optional sub-protocols (`EpisodeEnv`, `EpistemicParticipant`, `DraftSanitizer`, `TurnContext`, `CoarseLabelEnv`, `ProjectedFrontierEnv`, `CheckpointableEnv`, `InfoSetSimulatorEnv`, `CompositionalActionEnv`): [`src/counterarc/core/ports.py`](../../src/counterarc/core/ports.py)
- Anti-hindsight scope-filtered match driver (`drive_match`, `MatchRecord`): [`src/counterarc/core/match.py`](../../src/counterarc/core/match.py)
- Core proper-scoring calibration engine (`CalibrationEvaluator`, `GroundTruthTarget`, `CalibrationSummary`): [`src/counterarc/core/calibration.py`](../../src/counterarc/core/calibration.py)
- Thread-safe multi-provider LLM client & inference sessions (`LLMClient`, `InferenceSession`, `ComputeBudget`, `CachedEmbedder`): [`src/counterarc/core/llm.py`](../../src/counterarc/core/llm.py)
- Static 5-layer DAG & architectural boundary tests: [`tests/test_architecture_isolation.py`](../../tests/test_architecture_isolation.py)

---

**Previous**: [Preface & Overview](README.md) | **Next**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md)
