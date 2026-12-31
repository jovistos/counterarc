# Zero-Leak Epistemic Isolation & CanonArc Integration

Asymmetric-information games collapse if an agent's private knowledge leaks—either **inward** (an environment accidentally exposing unrevealed cards or hidden roles to an actor) or **outward** (an LLM accidentally blurting out its secret identity, private keywords, or confidential bilateral treaty in public speech, or taking an action whose behavioral signature gives away its role).

CounterArc prevents both classes of leakage through physical memory isolation, three-scope observation provenance, parallel belief spaces, and a five-stage speech verification cascade built strictly on the **public `canonarc` API**.

---

## 1. Physical Per-Seat World Isolation

Every `CounterArcAgent` owns a dedicated [`WorldMemoryAdapter`](../../src/counterarc/runtime/memory/adapter.py) wrapping an isolated in-memory [`canonarc.World.ephemeral()`](../../src/counterarc/runtime/memory/adapter.py) instance and `"main"` timeline:

- **Zero shared world state**: Seat A and Seat B never share a `canonarc.World`, SQLite store, or `Timeline`. Seat A physically cannot query events that [`drive_match()`](../../src/counterarc/core/match.py) never delivered to Seat A.
- **Copy-on-write branching (`fork()` & `snapshot()`)**:
  - When an algorithm needs counterfactual or prefix-tree rollouts (such as Leduc's exact 288-infoset [`extract_leduc_prefix_policy`](../../src/counterarc/plugins/leduc/nash_eval.py#L139-L319)), calling [`CounterArcAgent.fork()`](../../src/counterarc/runtime/agent.py#L272-L345) invokes `WorldMemoryAdapter.fork()` -> `timeline.branch(head_step, f"{focal_id}_fork_{uuid}")` alongside `belief_tracker.fork()`.
  - Speculative lookahead inside [`SpeculativeSignalingPlanner._simulate_public_action`](../../src/counterarc/runtime/planner/signaling.py) uses `with self.timeline.speculate() as speculative:`, automatically rolling back speculative episodes when exiting the context manager.

---

## 2. Three-Tier Observation Provenance (`public`, `group`, `chain`)

Every [`ObservationEvent`](../../src/counterarc/core/epistemic_ir.py#L397-L415) emitted by an `EpisodeEnv` carries an explicit `scope: ObservationScope` (`"public" | "group" | "chain"`). Visibility is enforced at **two independent layers**:

1. **Match-Driver Gate (`core/match.py`)**: [`event_visible_to(event, seat_id)`](../../src/counterarc/core/match.py#L75-L83) and [`observations_for_seat(events, seat_id)`](../../src/counterarc/core/match.py#L86-L90) strip out every event the seat is not authorized to witness before `agent.observe(...)` is ever called.
2. **Seat Timeline Provenance (`runtime/memory/adapter.py`)**: Inside the recipient's `WorldMemoryAdapter.ingest_event(event)`, the observation is committed with an explicit `canonarc.models.EpistemicUpdate` recording *who else* knows this fact—so the seat can distinguish public common knowledge from coalition secrets and private perceptions!

| `ObservationEvent.scope` | Driver Delivery Rule (`event_visible_to`) | `canonarc` `EpistemicUpdate` Committed | Visible to `POVSpec.public()`? | Primary Domain Examples |
|---|---|---|---|---|
| **`"public"`** | Delivered to **all** seats | `scope="public"`, `source="testimony"` | **Yes** | Public discussion, team proposals/votes, quest fail counts, Decrypto clue broadcasts, Leduc bets & flop reveal, Diplomacy order resolutions & summits |
| **`"group"`** | Delivered iff `seat_id in event.group_members` | `scope="group"`, `group_members=sorted(members)`, `source="testimony"` (+ `entity` update `"group:m1|m2|..."` when `len >= 2`) | **No** (only `POVSpec.single(m)` for $m \in \text{group}$) | Avalon informed-Spy night sight; Decrypto shared 4 keywords (`encoder`, `decoder`); Welfare Diplomacy bilateral dispatches (`press:FRANCE-GERMANY`) |
| **`"chain"`** | Delivered iff `seat_id in event.chain` | `scope="chain"`, `observer_chain=list(chain)`, `source="perception"` | **No** (only `POVSpec.single(focal_id)`) | Private role deal, Merlin/Percival special night vision, Decrypto active 3-digit `secret_code`, Leduc hole card, Welfare Diplomacy confidential `CABINET-*` directive |

---

## 3. Parallel Theory-of-Mind Belief Spaces

Because an action or utterance looks different to an observer who lacks the actor's private secrets, [`HeterogeneousBeliefTracker`](../../src/counterarc/runtime/tom/tracker.py) maintains parallel exact [`canonarc.tom.ConstraintSpace`](../../src/counterarc/runtime/tom/space_backend.py) distributions with strictly isolated per-space action ledgers (`_ActionHistoryLedger`), claim ledgers (`_ClaimHistoryLedger`), and L0/L1/L2 actor mixture states (`ActorBeliefState`):

```mermaid
flowchart LR
    Event["ObservationEvent + BeliefUpdateOp"] --> ScopeCheck{"event.scope & op.scope"}

    ScopeCheck -->|"public"| Pub["public_space (Neutral Spectator POV)"]
    ScopeCheck -->|"public"| GrpAll["All Registered Group Spaces"]
    ScopeCheck -->|"public"| Focal["focal_space (Seat's Full Private POV)"]

    ScopeCheck -->|"group (members G)"| GrpSub["Group Spaces with spec.members subseteq G"]
    ScopeCheck -->|"group (members G)"| Focal

    ScopeCheck -->|"chain (private)"| Focal
```

### 3.1 `public_space` vs. `focal_space`
- **`public_space`**: Initialized from public structural constraints (e.g., all 60 role permutations in 5-player Avalon, all 30 ordered hole-card pairs in Leduc, or $3^N$ stance combinations in Welfare Diplomacy). Updated **exclusively** by `scope == "public"` operations, using only `public_space` priors and public action counts when calling Slot 1 `likelihood_modulator.py`. Zero focal secrets ever touch `public_space`.
- **`focal_space`**: Initialized with the seat's private pins (own role/card, night vision) and updated by all `public`, `group`, and `chain` operations delivered to the seat.

### 3.2 Auxiliary Subgroup Spaces (`GroupSpaceSpec` & `--group-spaces`)
Plugins may supply `GroupSpaceSpec` definitions in `EpistemicSeed.group_spaces` classified along two orthogonal axes:

1. **Membership Kind (`GroupSpaceKind`)**:
   - `kind="own"`: A coalition or private channel containing `focal_id` (e.g., `group:informed_evil` for Spies, `group:encoder|decoder` for Encryptors, `channel:FRANCE_GERMANY` for France or Germany).
   - `kind="projected"`: A counterfactual observer coalition `focal_id` does **not** belong to (e.g., `projected:informed_evil` maintained by Merlin to track what the Spy team jointly believes given that Spies know each other's identities!).
2. **Strategic Role (`GroupSpaceRole`)**:
   - `role="ally_audience"`: Used by `SpeculativeSignalingPlanner` and `VerifiedSpeechPipeline` to reward signals that shift allied teammates more than the public spectator (`max(0, ally_shift - public_exposure)`).
   - `role="adversary_observer"`: Blended with `public_space` via `blend_weight` $\beta \in [0, 1]$ (`(1 - beta) * raw_public_exposure + beta * worst_adv_exposure`) when scoring self-exposure and `FragileRoleSurvivalSpec` identification risk ($p_{\text{id}}$).
   - `role="channel"`: Passed as `ChannelSpec.audience_space_id` on bilateral private channels so `CrediblePersuasionFramer` computes `focal_audience_divergence` against that specific dyad's shared history rather than the global public table.

The CLI flag `--group-spaces {off,own,all}` (normalized by `normalize_group_space_mode`) controls registration in `HeterogeneousBeliefTracker.register_group_space`:
- `"off"`: Disables all auxiliary group spaces (only `public_space` and `focal_space` run).
- `"own"`: Registers only `kind="own"` spaces.
- `"all"`: Registers both `kind="own"` and `kind="projected"` spaces.

---

## 4. Two-Compartment Reasoning & 5-Tier Anti-Leak Speech Defense

When an LLM speaks on a public or bilateral channel, CounterArc enforces **defense-in-depth** across five sequential barriers so private state and steganographic ciphers cannot escape:

```mermaid
flowchart TD
    Prompt["1. Two-Compartment JSON Prompt ('private_plan' vs 'speech' + 'speech_acts')"]
    Uncond1["2. Pre-Verify Sanitizer (sanitizer.sanitize_unconditional)"]
    Verify["3. CanonArc VerificationService (4 Epistemic & Ledger Rules)"]
    Repair["4. Score-Guided Sanitizer Repair (sanitizer(ctx, text, scorecard) -> Safe Fallback)"]
    EnvGate["5. Plugin Broadcast Scrub + League FrozenListenerGate (Tier-A & Tier-B)"]

    Prompt --> Uncond1 --> Verify
    Verify -->|"scorecard.passed"| Rank["Epistemic & Posture Candidate Ranking (Best-of-N)"]
    Verify -->|"Failed"| Repair -->|"Re-verified"| Rank
    Rank --> EnvGate
```

1. **Two-Compartment JSON Output (`private_plan` vs. `speech`)**:
   - Both `FrontierActionSelector` and `VerifiedSpeechPipeline` instruct the LLM to perform its private constraint and target checks inside `"private_plan"` (which is recorded solely in the seat's private `EpisodeCognitiveTrace` and **never** transmitted to the environment or other players), keeping `"speech"` purely in-character and public-facing.
2. **Pre-Verification Unconditional Scrub (`sanitizer.sanitize_unconditional`)**:
   - Deterministic regex/token boundary filter provided by the plugin (`DraftSanitizer`) strips explicit role names, secret keywords/inflections, hole-card spellings, or `CABINET-*` tags before verification.
3. **Four `canonarc.verify` Preflight Rules (`VerifiedSpeechPipeline._preflight`)**:
   - **`DeterministicPOVLeakRule`**: Diffs the speaker's `POVSpec.single(focal_id)` against `observer_povs` (`POVSpec.public()` on public channels; `POVSpec.single(recipient)` on `scope="group"` channels) and flags any claim referencing facts invisible to the audience!
   - **`ObserverInferenceProbeRule`** *(optional when `enable_observer_probe=True` and live `probe_client` is active)*: Checks whether an observer's posterior shift exceeds `max_posterior_shift=0.65` (`severity="warning"`).
   - **`LedgerFactConsistencyRule`**: Audits statements against registered `fact_predicates` on the timeline so speakers cannot hallucinate impossible public history (e.g., wrong quest team sizes or fabricated board states).
   - **`CommitmentContinuityRule`**: Audits whether the draft contradicts the speaker's own active public/channel commitments without an intervening justifying episode.
   - *(Note: Structured `speech_acts` are separately concatenated and verified through the deterministic rule set; if a draft fails verification and requires repair, raw pre-verification `speech_acts` are **unconditionally discarded** so unverified structured metadata can never smuggle leaks past a sanitized text string.)*
4. **Deterministic Score-Guided Repair & Safe Fallback**:
   - Failed drafts are passed to `sanitizer(prepared.context, text, scorecard)` to excise offending error spans (`issue.span`) or repair leaking clue slots, then **re-verified** through `VerificationService`. If the repaired text still fails, `_SAFE_FALLBACK_SPEECH` (`"I will follow the public record."` or plugin-specific safe template) is verified and substituted, incrementing `verification_sanitizations` and `speech_fallbacks`.
5. **Environment Broadcast Guard & `FrozenListenerGate`**:
   - Plugins run `sanitize_unconditional` once more inside `env.apply()` before emitting `ObservationEvent`s.
   - At the league and report level, [`FrozenListenerGate`](../reference/layer3-league.md#4-channel-aware-anti-cipher-gate-anti_cipherpy) blocks degenerate repetition, symbol/base64 tags, suppressed mandatory speech, excessive fallback rates (`> 10%`), acrostics, and private codebook KL divergence (`> 0.35` nats).

---

## 5. Public `canonarc` API Boundary Map

CounterArc treats `canonarc` (`>= 0.4.0`) strictly as an external library with a sealed public contract. [`tests/architecture/test_import_dag_and_isolation.py`](../../tests/architecture/test_import_dag_and_isolation.py) whitelists the 16 allowed `canonarc` subpackages (`bible`, `embedders`, `engine`, `epistemics`, `extractors`, `hooks`, `keys`, `models`, `observability`, `policy`, `presets`, `store`, `tom`, `verify`, `workflows`) and forbids `. _runtime` and `timeline.store`.

| `canonarc` Subpackage | Symbols Consumed by CounterArc | Where Used in CounterArc |
|---|---|---|
| `canonarc` (root) | `World`, `WorldPlugins`, `POVSpec` | `runtime/memory/adapter.py`, `runtime/speech.py` |
| `canonarc.embedders` | `OllamaEmbedder`, `OpenAICompatibleEmbedder` | `core/llm.py` (`build_embedder`) |
| `canonarc.engine.config` | `RetrievalQuery` | `runtime/memory/adapter.py`, `coordinator.py`, `planner/signaling.py`, `persuasion.py`, `speech.py` |
| `canonarc.epistemics` | `POVSpec`, `trace_gap_trajectory`, `epistemic_diff`, `query_awareness` | `critic/postmortem.py`, `league/anti_cipher.py`, `runtime/*` |
| `canonarc.extractors` | `OpenAICompatibleExtractor`, `TokenUsage`, `load_dotenv` | `core/llm.py`, `cli.py` |
| `canonarc.keys` | `edge_subject_key` | `runtime/tom/tracker.py` (`write_role_credences`) |
| `canonarc.models` | `CommitmentPolarity`, `CommitmentRecord`, `DirectedEdgeRecord`, `EntityRecord`, `EpisodeInput`, `EpistemicUpdate`, `ObservedBehavior`, `SituatedIntent`, `StepDelta`, `VerificationScorecard` | `runtime/memory/adapter.py`, `planner/signaling.py`, `persuasion.py`, `speech.py` |
| `canonarc.policy` | `VerificationPolicy`, `WorldPolicy` | `runtime/memory/adapter.py` |
| `canonarc.store.protocols` | `TimelineBranchConflictError` | `runtime/memory/adapter.py` (`restore`) |
| `canonarc.tom` | `BeliefSpace`, `ConstraintSpace`, `SubsetCountConstraint`, `ContradictionDetector`, `find_intervening_episode_ids`, `revise_edge_credence`, `infer_actor_goals`, `GoalInferenceResult` | `core/epistemic_ir.py`, `runtime/tom/tracker.py`, `runtime/memory/adapter.py`, `runtime/planner/signaling.py`, all 4 `plugins/*/epistemics.py` |
| `canonarc.verify` | `VerificationService`, `DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `LedgerFactConsistencyRule`, `CommitmentContinuityRule` | `runtime/speech.py` |
| `canonarc.workflows` | `StepRunner`, `PreparedTurn` | `runtime/speech.py` |
