# Layer 1 Reference — `counterarc.core`

`src/counterarc/core/` is the domain-neutral foundation of CounterArc v2. It has **zero internal `counterarc` dependencies** outside `counterarc.core` itself and defines the structural game ontology, typed epistemic intermediate representation (IR), 6-slot genome schema and sandbox, environment/participant structural protocols, proper calibration scoring, quantal best-response math, thread-safe multi-provider LLM sessions, and the episode match driver.

---

## Module Map

| File | Responsibility |
|---|---|
| [`topology.py`](../../src/counterarc/core/topology.py) | `GameTopology`, `PayoffKind`, `SeatId`, `FactionId`, affine utility normalization. |
| [`channels.py`](../../src/counterarc/core/channels.py) | `ChannelSpec`, `StageSpec`, `SpeechActSpec`, `UtteranceSubmission`, `TurnDecision`, `SeatOutcome`. |
| [`epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py) | `BeliefView`, `GroupSpaceSpec`, `EpistemicSeed`, 6 `BeliefUpdateOp` variants, `ActionCandidate` lookahead algebra, `ObservationEvent`, `GoalOption`, `extract_relational_stances`. |
| [`genome.py`](../../src/counterarc/core/genome.py) | `SlotSpec`, `GenomeSchema`, `HarnessGenome`, `ReflectiveCase`, `ProposalBatch` (concrete `DEFAULT_COGNITIVE_SCHEMA` & `GEN0_GENOME` live in `runtime/schema.py`). |
| [`sandbox.py`](../../src/counterarc/core/sandbox.py) | `SandboxValidator`, `SandboxedSlotRunner`, `_MATH_PRELUDE`, `extract_slot_params`, `replace_slot_params`. |
| [`ports.py`](../../src/counterarc/core/ports.py) | `EpisodeEnv`, `EpistemicParticipant`, `BaseParticipantMixin`, `DraftSanitizer`, `TurnContext`, and 8 optional environment capability sub-protocols. |
| [`calibration.py`](../../src/counterarc/core/calibration.py) | `CalibrationEvaluator`, `GroundTruthTarget`, `CalibrationPoint`, `CalibrationSummary` (Brier, log-loss, 10-bin ECE). |
| [`qbr.py`](../../src/counterarc/core/qbr.py) | `QuantalLikelihoodSynthesizer` and `quantal_frontier_distribution` (credal tie-set Boltzmann mixing). |
| [`llm.py`](../../src/counterarc/core/llm.py) | `LLMClient`, `InferenceSession`, `ComputeBudget`, `BudgetExhaustedError`, `CachedEmbedder`, `build_embedder`. |
| [`match.py`](../../src/counterarc/core/match.py) | `drive_match`, `MatchRecord`, `event_visible_to`, `observations_for_seat`, `stage_summary`. |

---

## 1. Game Topology & Payoff Normalization (`topology.py`)

`GameTopology` (`ConfigDict(frozen=True, extra="forbid")`) replaces hardcoded binary side enums with a general multi-faction payoff ontology:

- **`PayoffKind`**: `Literal["zero_sum", "team_zero_sum", "general_sum", "cooperative"]`.
- **Fields**:
  - `payoff_kind: PayoffKind`
  - `factions: tuple[FactionId, ...]` — Non-empty tuple of unique faction IDs (`_unique_factions`).
  - `seat_factions: Mapping[SeatId, FactionId]` — Maps every participating seat to its faction.
  - `utility_unit: str = "win_share"` — Diagnostic unit label (`"win_share"`, `"bb"`, `"welfare_points"`).
  - `baseline_utility: float = 0.5` — Neutral normalized utility fallback (also used as unplayed prior cell value in `MetaGameLeague`).
  - `raw_utility_bounds: tuple[float, float] = (0.0, 1.0)` — Strictly ordered `(low, high)` raw payoff bounds (`low < high`).
- **Methods**:
  - `faction_of(seat_id: SeatId) -> FactionId`
  - `seats_for_faction(faction_id: FactionId) -> tuple[SeatId, ...]`
  - `normalize_utility(raw_value: float) -> float`: Affine-maps `raw_value` into `[0.0, 1.0]` via $\text{clamp}\big(\frac{v - \text{low}}{\text{high} - \text{low}}, 0, 1\big)$, returning `baseline_utility` on `NaN` or conversion errors.

---

## 2. Stages, Channels, Decisions, & Outcomes (`channels.py`)

All models in `channels.py` are frozen Pydantic v2 models (`extra="forbid"`):

- **`ChannelSpec`**:
  - `channel_id: str`
  - `scope: ObservationScope = "public"` (`"public" | "group" | "chain"`)
  - `recipients: tuple[SeatId, ...] = ()` — Addressed seats when `scope != "public"`
  - `audience_space_id: str = "public"` — Target belief space ID in `HeterogeneousBeliefTracker` (e.g., `"public"` or `"channel:FRANCE_GERMANY"`)
  - `mandatory: bool = True` — Tracks mandatory speech expectations for `FrozenListenerGate` (`suppressed_mandatory_speech`)
  - `discourse_mode: DiscourseMode = "persuasion"` (`"persuasion" | "signaling" | "negotiation"`)
- **`StageSpec`**:
  - `stage_id: str`, `step: int`
  - `kind: StageKind` (`"sequential" | "simultaneous" | "chance" | "terminal"`)
  - `modality: StageModality = "action"` (`"action" | "communication" | "joint" | "chance" | "terminal"`)
  - `actor_ids: tuple[SeatId, ...] = ()`, `action_ids: tuple[str, ...] = ()`
  - `channel: ChannelSpec | None = None`, `stimulus: str = ""`, `terminal: bool = False`
  - `calibration_timing: CalibrationTiming = "pre_observe"` (`"pre_observe" | "post_observe" | "none"`): Controls whether `drive_match` evaluates predictive seat beliefs *before* or *after* delivering `env.apply(decisions)` events (preventing hindsight leakage when an event reveals hidden labels!).
  - `domain_context: dict[str, Any]`
- **`SpeechActSpec`**: `predicate: str`, `polarity: Literal["affirm", "deny", "include", "exclude", "promise"]`, `target_ids: tuple[str, ...] = ()`, `summary: str = ""`.
- **`UtteranceSubmission`**: `text: str`, `channel_id: str`, `speech_acts: tuple[SpeechActSpec, ...] = ()`.
- **`TurnDecision`**: `actor_id: SeatId`, `stage_id: str`, `action_id: str | None = None`, `utterance: UtteranceSubmission | None = None`, `reasoning: str = ""` (holds private `private_plan`), `metadata: dict[str, Any]` (holds `action_distribution` when quantal frontier mixing is active).
- **`SeatOutcome`**: Strictly seat-scoped terminal record containing `seat_id`, `faction_id`, `role_label`, `raw_utility`, `normalized_utility`, `games`, `wins`, `losses`, `draws`, `counters: dict[str, int]`, `sums: dict[str, float]`, `brier_count`, `brier_sum`, `side_brier_count`, `side_brier_sum`, `log_loss_sum`, and `ece`.

---

## 3. Typed Epistemic IR (`epistemic_ir.py`)

### 3.1 `BeliefView`, `GroupSpaceSpec`, & `EpistemicSeed`
- **`BeliefView` (Protocol)**: Read-only projection passed back to `env.legal_actions(..., belief_view=view)` and `CalibrationEvaluator`:
  - `focal_id: str`
  - `marginals(space: str = "focal") -> dict[str, dict[str, float]]`
  - `group_marginals(target_labels: Collection[str], *, space: str = "focal") -> dict[str, float]`
  - `prob_subset_count(entities, target_labels, *, min_count=0, max_count=None, space="focal") -> float`
  - `entropies() -> dict[str, float]`
- **`GroupSpaceSpec`**: Frozen dataclass wrapping `space_id: str`, `space: BeliefSpace` (defensively copied on init), `members: frozenset[str]`, `kind: Literal["own", "projected"]`, `role: Literal["ally_audience", "adversary_observer", "channel"]`, `blend_weight: float = 0.5`, `keep_when_equal: bool = False`.
- **`EpistemicSeed`**: `public_space: BeliefSpace | None`, `focal_space: BeliefSpace | None`, `group_spaces: tuple[GroupSpaceSpec, ...]`, `fact_predicates: tuple[str, ...]`.

### 3.2 `BeliefUpdateOp` Discriminated Union (`Field(discriminator="op_kind")`)

| Variant Class | `op_kind` | Key Fields & Semantics |
|---|---|---|
| **`ActionLikelihoodOp`** | `"action_likelihood"` | `actor_id`, `action`, `legal_actions`, `public_label_likelihoods`, `strategic_label_likelihoods`, world-conditioned `condition_entities` / `condition_labels` / `conditioned_label_likelihoods: dict[int, dict[str, float]]`, `approval: bool \| None`, `exposure_labels`, `domain_context`, `scope` (`"public" \| "group"`), `group_members`, `force_likelihood_update: bool`, `commitment_effects: tuple[CommitmentEffectSpec, ...]`. |
| **`SubsetConstraintOp`** | `"subset_constraint"` | `entities`, `target_labels`, `min_count: int = 0`, `max_count: int \| None = None`, `reason`. Hard world elimination (e.g., Leduc flop card removal or Avalon minimum quest-fail count). |
| **`SubsetCountLikelihoodOp`** | `"subset_count_likelihood"` | `entities`, `target_labels`, `observed_count: int`, `event_rate: float = 0.75`. Exact binomial likelihood $\binom{c_w}{k} r^k (1-r)^{c_w - k}$ for $c_w \ge k$. |
| **`MarkovTransitionOp`** | `"markov_transition"` | `drift_rate: float = 0.0`, `transition_matrix`, `entity_transitions`, `stationary_entities`, `focal_stationary_entities`, `preserve_eliminated: bool = True`. Propagates dynamic latent-stance drift across episodes/years. |
| **`CommitmentObservedOp`** | `"commitment_observed"` | `actor_id`, `commitments: tuple[SpeechActSpec, ...]`, `summary`. Records structured verbal promises for downstream breach detection. |
| **`RelationalClaimOp`** | `"relational_claim"` | `speaker_id`, `target_id`, `claim_kind` (`"accuse" \| "vouch" \| "include" \| "exclude"`), `polarity`, `target_labels`, `informed_likelihoods: dict[str, tuple[float, float]]` (preview ratios), `online_informed_likelihoods` (tempered online ratios), `uninformed_speaker_labels`, `scope`, `group_members`. Updates joint `speaker x target` world weights! |

### 3.3 `ActionCandidate` Lookahead Algebra
Each legal move returned by `env.legal_actions(...)` is an [`ActionCandidate`](../../src/counterarc/core/epistemic_ir.py#L374-L394):
- **Identification & Hard Guards**: `action_id: str`, `actor_id: SeatId | None`, `label: str`, `terminal: bool = False`, `catastrophic: bool = False`, `catastrophic_guard: SubsetZeroGuard | None = None` (marks candidate catastrophic if `P_focal(count(entities, target_labels) == 0) >= 1 - 1e-9`).
- **Signaling & Belief Targets**: `signaling_preview: ActionLikelihoodOp | None` (immediate observer belief shift if taken), `signaling_target: SubsetProbabilityTarget | None` (`entities`, `target_labels`, `min_count`, `max_count`, `scale`).
- **Continuation Branches (`outcome_branches: tuple[OutcomeBranchSpec, ...]`)**:
  - `OutcomeBranchSpec`: `outcome: str`, `probability: float = 1.0`, `approvals: dict[SeatId, bool]` (multiplied by tracked voter Beta-Binomial approval propensities $\alpha_v$), `terminal: bool`, `terminal_utility: float | None`, `leaf: LeafSpec`, `fragile_survival: FragileRoleSurvivalSpec | None` (`target_labels`, `weight`, `baseline_utility`), `observation_op: ActionLikelihoodOp | None` (enables Shannon mutual information VoI lookahead over opponent responses).
  - **`LeafSpec` Union (`discriminator="leaf_kind"`)**:
    1. `PointLeafSpec` (`"point"`): `value`, `confidence`, `support`, `risk`, `terminal`, `terminal_utility`, `domain_features`.
    2. `CredalLeafSpec` (`"credal"`): Explicit `expected: PointLeafSpec`, `lower: PointLeafSpec`, `upper: PointLeafSpec`.
    3. `SubsetThresholdLeafSpec` (`"subset_threshold"`): Evaluated dynamically against live `focal_space` binomial threshold probabilities (`entities`, `target_labels`, `threshold_count`, `activation_rate`, `below_threshold_value`, `above_threshold_value`, `risk_scale`, `support`, `domain_features`).
- **Coordination, Commitments, & Enforcement**:
  - `coordination: QuotaCoordinationSpec | PartitionCoordinationSpec | None`
  - `commitment_effects: tuple[CommitmentEffectSpec, ...]`
  - `frontier_enforcement: Literal["hard", "advisory"] = "hard"` (`"hard"` restricts LLM action choice to Pareto-undominated survivors; `"advisory"` keeps all non-catastrophic legal actions selectable while showing ranked heuristic guidance, e.g., Decrypto code guessing).
  - `domain_features: dict[str, Any]`

### 3.4 `ObservationEvent`, `GoalOption`, & Stance Extraction
- **`ObservationEvent`**: `event_id`, `step`, `kind`, `actor_id`, `summary`, `scope` (`"public" | "group" | "chain"`), `group_members`, `chain`, `channel_id`, `utterance_text`, `epistemic_ops: tuple[BeliefUpdateOp, ...]`, `supersedes_kind: str | None`, `metadata`.
- **`GoalOption`**: Candidate focal speech goal (`goal_id`, `description`, `public_plausibility`, `focal_utility`, `undominated`, `evidence_entities`, `target_labels`, `implied_claims: tuple[RelationalClaimOp, ...]`, `fragile_labels`).
- **`extract_relational_stances(text, *, actor_id, entities)`**: Deterministic regex clause splitter and negation-aware verb classifier shared by plugins and `CommitmentParser`, returning deduplicated `(claim_kind, polarity, target_id)` triples.

---

## 4. Structural Protocols (`ports.py`)

All protocols are `@runtime_checkable` with zero `getattr` tunnels:

### 4.1 Primary Ports
- **`EpisodeEnv`**:
  `name`, `reset(*, seed=None)`, `topology() -> GameTopology`, `participants() -> tuple[SeatId, ...]`, `epistemic_seed(seat_id) -> EpistemicSeed`, `initial_observations() -> tuple[ObservationEvent, ...]`, `current_stage() -> StageSpec | None`, `legal_actions(actor_id, stage, *, belief_view=None) -> tuple[ActionCandidate, ...]`, `sanitizer_for(actor_id, stage) -> DraftSanitizer | None`, `communication_goals(actor_id, stage, *, belief_view=None) -> tuple[GoalOption, ...]`, `advance_chance(stage) -> tuple[ObservationEvent, ...]`, `apply(decisions) -> tuple[ObservationEvent, ...]`, `is_terminal() -> bool`, `ground_truth_labels() -> Mapping[str, str | Collection[str]]`, `seat_outcomes() -> Mapping[SeatId, SeatOutcome]`.
- **`EpistemicParticipant`** (& **`BaseParticipantMixin`**):
  `participant_id`, `initialize_epistemics(seed)`, `observe(events)`, `belief_view() -> BeliefView | None`, `decide(stage, legal_actions, *, context: TurnContext) -> TurnDecision`, `finish_match(outcome)`, `exported_world() -> Any | None`, `cognitive_trace() -> Any | None`.
- **`DraftSanitizer`**: `__call__(context, draft_text, scorecard, /) -> str` and `sanitize_unconditional(draft_text) -> str`.
- **`TurnContext`**: `step`, `participants`, `sanitizer`, `preferred_action_id`, `speech_draft_override`, `communication_goals`, `speech_preview_fn`, `actor_stimulus`.

### 4.2 Eight Optional Capability Sub-Protocols

| Protocol | Method(s) | Purpose |
|---|---|---|
| `ProjectedFrontierEnv` | `projected_frontier(actor_id, stage, *, belief_view=None, max_candidates=None)` | Pre-pruned candidate frontier for large action spaces. |
| `CheckpointableEnv` | `clone_state()`, `restore_state(snapshot)` | Fast state snapshotting for tree search. |
| `InfoSetSimulatorEnv` | `determinize(actor_id, world_assignment, *, seed=None) -> EpisodeEnv` | Zero-leak determinized world clone compatible with `actor_id`'s infoset. |
| `CoarseLabelEnv` | `coarse_ground_truth_labels() -> Mapping[str, Collection[str]]` | Enables faction/side-level `side_brier_sum`/`side_brier_count` in `drive_match` (e.g., Good vs. Evil side Brier alongside 8-role Brier in Avalon). |
| `CompositionalActionEnv` | `action_components(actor_id, stage, *, belief_view=None)` | Factorized sub-action vocabularies (e.g., per-unit Diplomacy orders). |
| `EmbedderAwareEnv` | `bind_embedder(embedder)` | Injects `CachedEmbedder` into semantic plugins (e.g., Decrypto). |
| `SpeechPreviewEnv` | `preview_speech_ops(actor_id, stage, draft_text) -> tuple[BeliefUpdateOp, ...]` | Enables zero-LLM preflight epistemic scoring of Best-of-N speech candidates. |
| `ActorStimulusEnv` | `actor_stimulus(actor_id, stage) -> str` | Injects strictly actor-private turn instructions into `TurnContext.actor_stimulus`. |

---

## 5. Proper Scoring Rules & Quantal Best Response (`calibration.py`, `qbr.py`)

### 5.1 `CalibrationEvaluator` (`calibration.py`)
Scores `belief_view.marginals("focal")` against `GroundTruthTarget(entity_id, true_labels, exclude_observer_if_self=True, weight=1.0)` at every non-skipped step:
- **Single True Label ($|Y^*| = 1$, $K \ge 2$ classes)**: Multi-class mean squared error $\text{Brier} = \frac{1}{K}\sum_{k=1}^K (p_k - \mathbb{I}[k \in Y^*])^2$ (reduces to $(p - y)^2$ when $K = 2$).
- **Composite Set Target ($|Y^*| > 1$, e.g., `CoarseLabelEnv` faction sets)**: $\text{Brier} = (p_{\text{true}} - 1)^2$ where $p_{\text{true}} = \sum_{k \in Y^*} p_k$.
- **Logarithmic Loss**: $-\ln(\max(10^{-6}, p_{\text{true}}))$.
- **Expected Calibration Error (`ece`)**: 10-bin confidence-accuracy gap across all recorded probability predictions.

### 5.2 `QuantalLikelihoodSynthesizer` & `quantal_frontier_distribution` (`qbr.py`)
- **`QuantalLikelihoodSynthesizer.synthesize_likelihoods(utilities_by_action, *, precision=3.0, floor=1e-3)`**: Given $u(a, y)$, computes numerically shifted logit action probabilities $P(a \mid y) \propto \max\big(\text{floor}, \frac{\exp(\lambda(u(a,y) - u_{\max}(y)))}{\sum_{a'} \exp(\lambda(u(a',y) - u_{\max}(y)))}\big)$, returning `dict[action_id, dict[label, float]]` ready for `ActionLikelihoodOp`.
- **`quantal_frontier_distribution(priorities, bounds, *, tau, anchor_id=None, anchor_tilt=0.35, floor=1e-3)`**:
  - Restricts Boltzmann randomization **strictly to genuine credal tie-sets** $T$: action $i$ enters $T$ iff its upper bound clears the best lower bound ($\text{hi}_i \ge L^* - 10^{-6}$) **and** its priority gap $p^* - p_i \le \tau_{\text{eff}, i} = \min\big(2\tau, \max(\tau, \frac{1}{4}(\text{hi}_i - \text{lo}_i))\big)$.
  - When $\tau \le 0$ or $|T| = 1$, returns a **1-hot deterministic distribution** `{best: 1.0}` with zero randomization noise on clear decisions!
  - When $|T| \ge 2$, mixes over $T$ with inverse temperature $\beta = 1 / \max(\tau, 10^{-3})$ plus an optional `+anchor_tilt` (`0.35`) toward the LLM's proposed `anchor_id`.

---

## 6. Thread-Safe Multi-Provider LLM Client & Embedders (`llm.py`)

- **`LLMClient(provider="stub", *, model=None, api_key=None, base_url=None, temperature=0.0, max_tokens=None, reasoning_effort=None, timeout=120.0, stub_responder=None, dotenv_path=".env")`**:
  - Supported providers: `"stub"` (aliases `"offline"`, `"deterministic"`), `"openai"`, `"deepseek"`, `"gemini"` (alias `"google"`), `"lmstudio"` (alias `"lm-studio"`).
  - Live providers delegate HTTP, retries, and `.env` loading to `canonarc.extractors.OpenAICompatibleExtractor`.
- **`contextvars` Stage & Session Isolation**:
  - `with client.stage("action" | "speech" | "proposal" | "anti_cipher_tier_b"):` tags calls in `_stage_var`.
  - `with client.session(ComputeBudget(max_tokens=..., max_calls=...)) as session:` binds a thread-local `InferenceSession` in `_session_var`. Worker threads sharing a single `LLMClient` maintain exact per-deal token/call/latency ledgers while global `client.total_usage` and `client.usage_by_stage` update under `self._usage_lock`. Exhausting `ComputeBudget` raises `BudgetExhaustedError`.
- **`CachedEmbedder` & `build_embedder(spec, *, default_provider="lmstudio", base_url=None)`**:
  - Thread-safe in-memory `float32` vector cache (`max_cache_size=8192`) wrapping `canonarc.embedders.OpenAICompatibleEmbedder` (`lmstudio:...`, `local:...`, `openai:...`) or `OllamaEmbedder` (`ollama:...`).

---

## 7. Episode Match Driver (`match.py`)

`drive_match(env, agents, *, max_stages=2_000, record_calibration=True, max_parallel_actors=1) -> MatchRecord`:

1. **Initialization**: Calls `agent.initialize_epistemics(env.epistemic_seed(seat))` for all participants, then filters `env.initial_observations()` through `observations_for_seat(initial_events, seat)` -> `agent.observe(visible)`.
2. **Stage Loop**:
   - Terminates when `stage is None`, `stage.kind == "terminal"`, `stage.terminal == True`, or `stage_count >= max_stages` (`termination_reason="stage_limit"`).
   - **`stage.kind == "chance"`**: Calls `events = env.advance_chance(stage)`.
   - **`"sequential"` / `"simultaneous"`**: Pre-computes `legal_actions`, `communication_goals`, `sanitizer_for`, `speech_preview_fn`, and `actor_stimulus` on the match thread so `env` state is never raced. When `stage.kind == "simultaneous"` and `max_parallel_actors > 1`, dispatches `agents[actor].decide(...)` across a `ThreadPoolExecutor` copying `contextvars.copy_context()` so per-deal `InferenceSession` budgets propagate cleanly into actor threads!
   - Validates every returned `TurnDecision` (`actor_id`, `stage_id`, legal `action_id`) before calling `events = env.apply(decisions)`.
3. **Authoritative Utterance & Mandatory Speech Accounting**:
   - Tracks `mandatory_comm_stages_by_seat` whenever `scope == "public"` and `channel.mandatory == True`.
   - Prefers post-sanitization `event.utterance_text` emitted by `env.apply()` over raw `decision.utterance.text`, bucketing into `public_utterances_by_seat` and `group_utterances_by_seat`.
4. **Calibration Timing & Finalization**:
   - Scores `CalibrationEvaluator` (and `side_evaluator` for `CoarseLabelEnv`) before `observe()` when `calibration_timing == "pre_observe"` (default), or after `observe()` when `"post_observe"` (with an automatic end-of-match fallback if all stages deferred calibration via `"none"`).
   - Merges Brier, side-Brier, log-loss, and ECE into each seat's `SeatOutcome`, calls `agent.finish_match(outcome)`, collects `exported_world()` and `cognitive_trace()`, and returns `MatchRecord`.
