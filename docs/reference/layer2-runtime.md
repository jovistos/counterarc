# Layer 2 Reference — `counterarc.runtime`

`src/counterarc/runtime/` implements **One Agent's Mind**: the domain-general 6-slot epistemic cognitive runtime. It depends exclusively on `counterarc.core` and the public `canonarc` API, with **zero imports** of environment plugins, tournaments, critics, or optimizers.

---

## Module Map

| File | Cognitive Faculty / Component | Genome Slots Consumed |
|---|---|---|
| [`agent.py`](../../src/counterarc/runtime/agent.py) | `CounterArcAgent`: orchestrates all 5 faculties, implements `EpistemicParticipant`, supports `fork()`. | All 6 slots |
| [`schema.py`](../../src/counterarc/runtime/schema.py) | Concrete 6-slot `DEFAULT_COGNITIVE_SCHEMA`, `GEN0_GENOME`, and slot contract specs. | — |
| [`memory/`](../../src/counterarc/runtime/memory/adapter.py) | **Faculty 1 — Episodic & Social Memory**: `WorldMemoryAdapter` (`adapter.py`) & `CommitmentParser` (`commitments.py`). | — |
| [`tom/`](../../src/counterarc/runtime/tom/tracker.py) | **Faculty 2 — Theory of Mind**: `HeterogeneousBeliefTracker` (`tracker.py`), `space_backend.py`, & `speech_appraiser.py`. | Slot 1: `likelihood_modulator.py` |
| [`coordinator.py`](../../src/counterarc/runtime/coordinator.py) | **Faculty 3 — Silent Team Coordination**: `SymmetryCoordinator`, `CoordinationPlan` (SHA-256 rank rotation). | — |
| [`planner/`](../../src/counterarc/runtime/planner/signaling.py) | **Faculty 4a — Speculative Signaling Lookahead**: `SpeculativeSignalingPlanner` (`signaling.py`) & `leaves.py`. | Slot 2: `leaf_evaluator.py`, Slot 3: `frontier_policy.py` |
| [`selector.py`](../../src/counterarc/runtime/selector.py) | **Faculty 4b — Executive Action Selection**: `FrontierActionSelector`, `SelectionResult`, quantal tie-set mixing. | Slot 5: `strategic_playbook.md` |
| [`persuasion.py`](../../src/counterarc/runtime/persuasion.py) | **Faculty 5a — Pragmatic Persuasion Framing**: `CrediblePersuasionFramer`, `DiscoursePosture`, `PersuasionBrief`. | Slot 4: `discourse_policy.py` |
| [`speech.py`](../../src/counterarc/runtime/speech.py) | **Faculty 5b — Verified Speech Generation**: `VerifiedSpeechPipeline`, `SpeechOutcome` (Best-of-N + 4 `canonarc.verify` rules). | Slot 5: `strategic_playbook.md`, Slot 6: `persuasion_framer.md` |
| [`core/trace.py`](../../src/counterarc/core/trace.py) | **Cognitive Telemetry**: `EpisodeCognitiveTrace`, `PlannerTurnTrace`, `SpeechTurnTrace`, `PreflightAttemptTrace`. | — |

---

## 1. `CounterArcAgent` Lifecycle & Ablation Modes (`agent.py`)

### 1.1 Agent Modes vs. `A0`
- **Full 6-Slot Epistemic Agent (`CounterArcAgent(..., enable_reasoning=True)`)**: Runs all five faculties (`WorldMemoryAdapter`, `HeterogeneousBeliefTracker`, `SymmetryCoordinator`, `SpeculativeSignalingPlanner`, `FrontierActionSelector`, `CrediblePersuasionFramer`, `VerifiedSpeechPipeline`).
- **Memory-Only Ablation (`CounterArcAgent(..., enable_reasoning=False)`)**: Retains `canonarc` episodic memory and `VerifiedSpeechPipeline`, while disabling `ConstraintSpace` belief tracking, coordination, speculative planning, and persuasion framing.
- **Deterministic Non-LLM Policy (`use_llm_for_actions=False` or `--provider stub`)**: Runs full Bayesian belief tracking, Slot 2 leaf evaluation, Slot 3 credal Pareto shielding, and `SymmetryCoordinator`, selecting deterministically by top `effective_priority` (or `frontier_mix_tau` tie-set Boltzmann mixing) without action LLM calls.
- **`A0` Flat-Transcript Baseline ([`core/anchors.py`](../../src/counterarc/core/anchors.py))**: Lives outside `runtime/` as a universal POV-strict `FlatTranscriptLLMParticipant` anchor with a concise game rules header, pinned step-0 setup seeds, and a rolling transcript string.

### 1.2 Four-Phase Episode Lifecycle
1. **`initialize_epistemics(seed: EpistemicSeed)`**: Registers entities in `WorldMemoryAdapter`, verifies `seed.public_space` and `seed.focal_space` are `canonarc.tom.ConstraintSpace`s, constructs `HeterogeneousBeliefTracker` (registering `seed.group_spaces` according to `group_space_mode`), and wires `SymmetryCoordinator`, `SpeculativeSignalingPlanner`, `CrediblePersuasionFramer`, and `FrontierActionSelector`.
2. **`observe(events: Sequence[ObservationEvent])`**:
   - Commits each event to `memory.ingest_event(event)` and collects detected `OpponentBreachEvent`s (`commitment_breach` and cross-channel `facade_reversal`).
   - Records breaches on `belief_tracker.record_breach(actor_id)` across all belief ledgers, applies every `op` in `event.epistemic_ops` via `belief_tracker.apply_op(...)` (isolating `SandboxExecutionError` into `counters["reasoning_fallbacks"]` and `slot_errors`), and resets `_recent_breach_actors` in `finally`.
3. **`decide(stage, legal_actions, *, context: TurnContext) -> TurnDecision`**:
   - Runs `selection = self.selector.select(stage, legal_actions, context)` and records a `PlannerTurnTrace` (capturing `candidate_summaries`, `leaf_payloads`, `private_plan`, and `action_distribution`).
   - On pure action turns, returns `TurnDecision(action_id=selection.action_id, reasoning=selection.private_plan, metadata=...)`.
   - On communication/joint turns (`stage.channel is not None` or `stage.modality in {"communication", "joint"}`), invokes `_speak(...)` (`speech.prepare_turn` -> `persuasion.frame` -> `speech.generate`), records a `SpeechTurnTrace`, updates `speeches` / `verification_sanitizations` / `speech_fallbacks` counters, and attaches `UtteranceSubmission`.
4. **`finish_match(outcome: SeatOutcome)`**: Writes final inferred role credences (`relation_type="inferred_role"`) back into the `canonarc` timeline, runs `memory.detect_self_contradictions()`, and exposes `exported_world()` and `cognitive_trace()`.

---

## 2. Faculty 1 — Episodic & Social Memory (`runtime/memory/`)

`WorldMemoryAdapter` manages the seat's private `canonarc.World.ephemeral()` timeline and social commitment ledger:

- **Superseding Turn State (`format_episodes`)**: Pins `step == 0` initial setup observations at the top of retrieved POV context, collapses recurring `supersedes_kind` predicates (e.g., Decrypto's active round `secret_code`) to only their latest step under `"Active turn state"`, and deduplicates echoed self-speech.
- **`CommitmentParser`**:
  - Extracts structured `CommitmentRecord`s from both explicit `SpeechActSpec` arrays and natural-language clauses (handling contrastives `but/however/while/whereas` and negation patterns across `support`, `trust`, `protect`, `include`, `accuse`, `promise`).
  - Stores active commitments in `_active_commitments[(actor_id, channel_scope)]` keyed by `(predicate, sorted(target_ids))` **without polarity**, so same-channel updates supersede older stances cleanly.
- **Two-Mode Opponent Dishonesty Detection**:
  1. **Cross-Channel Hypocrisy (`_detect_cross_channel_reversals`)**: Before storing a new utterance commitment on channel $C_2$, inspects active commitments by the same opponent on all other channels $C_1 \neq C_2$. Opposite polarities (`affirm <-> deny`, `include <-> exclude`) are audited via `canonarc.tom.ContradictionDetector.detect_facade_reversals(...)` (which checks whether any intervening episode in the speaker's POV justified changing their mind); unjustified flips emit `OpponentBreachEvent(kind="facade_reversal")`.
  2. **Action-vs-Promise Breach (`_check_action_effects`)**: Converts `ActionLikelihoodOp.commitment_effects` into `ObservedBehavior`s and audits them against all active commitments by that opponent via `ContradictionDetector.detect_commitment_breaches(...)`, retiring breached commitments so a single broken promise fires once (`OpponentBreachEvent(kind="commitment_breach")`).

---

## 3. Faculty 2 — Theory of Mind & Heterogeneous Belief Tracking (`runtime/tom/`)

`HeterogeneousBeliefTracker` maintains exact log-weight distributions (`canonarc.tom.ConstraintSpace`) across `public_space`, `focal_space`, and registered `_ManagedGroupSpace`s (`group_space_mode` $\in$ `{"off", "own", "all"}`).

### 3.1 L0/L1/L2 Behavioral Mixture & Slot 1 Tempering
For each `ActionLikelihoodOp` (skipped when `len(legal_actions) == 1` unless `force_likelihood_update=True`), the tracker computes three world-level likelihood vectors floored at $\epsilon = 10^{-3}$:
- **$L_0(w)$**: Uniform random choice $1 / K$.
- **$L_2(w)$**: Private-information strategic likelihood (evaluating `conditioned_label_likelihoods[count_w][actor_label_w]` if world-conditioned, else `strategic_label_likelihoods` / `public_label_likelihoods`).
- **$L_1(w)$**: Zero-leak public-consensus imitation (marginalizing world-conditioned tables **strictly over `public_space`**, or blending $0.5\,\bar{L}_{\text{pub}} + 0.5\,L_2(w)$ so focal secrets never leak into $L_1$).

Calling Slot 1 `likelihood_modulator.py :: modulate_observation(payload)` with that space's isolated 36-feature payload yields $(\gamma, b_2, \eta, \delta, m)$. The tracker applies mean-preserving label multipliers $m$ to $L_2 \to L_2^{\text{tilt}}$, decays actor mixture weights $(w_0, w_1, w_2)$ toward prior $(1/3, 1/3, 1/3)$ by $\delta$, tilts $w'_2$ by $b_2$, blends with uniform noise $\eta$, and raises to sharpness $\gamma$:

$$L_{\text{eff}}(w) = \Big(\max\big(\epsilon,\; (1 - \eta)(n_0 L_0(w) + n_1 L_1(w) + n_2 L_2^{\text{tilt}}(w)) + \eta L_0(w)\big)\Big)^{\gamma}$$

It then updates `space.apply_world_likelihoods(L_eff)`, updates the actor's `(w_0, w_1, w_2)` posterior mixture weights against pre-update world probabilities, and updates the actor's Beta-Binomial approval propensity $\alpha = \frac{1 + S}{2 + S + F}$.

### 3.2 All Six `BeliefUpdateOp` Handlers
1. **`ActionLikelihoodOp` (`observe`)**: Routes to `focal_space`, `public_space` (iff `public`), and matching group spaces; records up to 64 modulation replay dicts in `_modulation_records` for Rung-0 and Offline OPE.
2. **`SubsetConstraintOp` (`apply_constraint`)**: Applies `SubsetCountConstraint`, prunes $-\infty$ dead world rows (`conditioned_on_mask`), and decays cheap-talk echo counts by `0.5`.
3. **`SubsetCountLikelihoodOp` (`apply_subset_likelihood`)**: Multiplies world weights by exact binomial count likelihoods (`0` if $c_w < k_{\text{obs}}$, else $\binom{c_w}{k_{\text{obs}}} r^{k_{\text{obs}}}(1-r)^{c_w - k_{\text{obs}}}$) and decays cheap-talk echo counts by `0.5`.
4. **`MarkovTransitionOp` (`apply_markov_transition`)**: Calls `space.apply_markov_transition(...)` while exempting `stationary_entities` globally and `focal_stationary_entities` in `focal_space`.
5. **`CommitmentObservedOp`**: Handled at memory ingestion (`CommitmentParser.from_speech_acts`), no-op on `ConstraintSpace` weights unless paired with a `RelationalClaimOp` or `ActionLikelihoodOp`.
6. **`RelationalClaimOp` (`apply_relational_claim`)**: Joint `speaker x target` Bayesian update! For every world $w$, looks up the speaker's label $s_w$ and whether target's label $t_w \in \text{target\_labels}$, applying `online_informed_likelihoods[s_w]` (or `informed_likelihoods[s_w]`) tempered by per-pair echo discounting in `_ClaimHistoryLedger` so repeating the same accusation 5 times cannot overwhelm vote/action evidence (can be ablated via `--disable-claim-updates`).

---

## 4. Faculty 3 — Silent Common-Knowledge Coordination (`coordinator.py`)

When symmetric teammates act simultaneously (e.g., two informed Spies on a 1-fail Avalon quest), chatting publicly would expose them, while randomized independent action risks both failing (`double_fail_quests`) or both passing. [`SymmetryCoordinator`](../../src/counterarc/runtime/coordinator.py#L61-L243) breaks symmetry silently:

1. **Common-Knowledge Group Discovery (`active_groups`)**: Resolves `timeline.epistemics.resolve_pov([self_id], at_step=head_step)` and collects all `scope == "group"` memberships containing `self_id` with `|group| >= 2`.
2. **Zero-Leak Intersection (`coordination_group`)**: Intersects the public `eligible_actors` on `QuotaCoordinationSpec` / `PartitionCoordinationSpec` with the seat's known `active_groups()`. If overlap has `< 2` members (e.g., Resistance Servants or blind Oberon), `coordination_group` returns `None`—so public candidate metadata **never** leaks hidden coalition membership!
3. **Public-History SHA-256 Rank Rotation (`plan` & `resolve_action`)**:
   - Hashes sorted non-speech public `episode_id`s (`public_history_token()`) concatenated with sorted `group_members`, computing `rotation = int(sha256[:16], 16) % len(ranked)`.
   - Rotates the canonical seat-order list `ranked_members` by `rotation`.
   - For **`QuotaCoordinationSpec`**: assigns `active_action` to the first `active_count` rotated members and `passive_action` to the rest.
   - For **`PartitionCoordinationSpec`**: assigns `ordered_actions[index % len(ordered_actions)]`.

---

## 5. Faculty 4 — Executive Signaling Lookahead & Action Selection (`planner/` & `selector.py`)

### 5.1 `SpeculativeSignalingPlanner` (`planner/signaling.py`)
Evaluates every legal `ActionCandidate` across four dimensions before invoking Slot 3 `frontier_policy.py`:

1. **Self-Exposure & Adversary-Observer Blending**:
   - Previews how `candidate.signaling_preview` shifts `public_space` marginals on `exposure_labels` (`raw_public_exposure = tracker.self_exposure_shift(obs)`).
   - If `role="adversary_observer"` group spaces are active (e.g., `projected:informed_evil`), previews worst-case adversary shift and blends: $\text{exposure} = (1 - \beta)\,\text{raw\_public} + \beta\,\text{worst\_adv} + \lambda_{\text{breach}} \cdot |\text{commitment\_breaches}|$.
   - If `role="ally_audience"` spaces are active, computes `ally_bonus = scale * max(0, max_ally_shift - raw_public_exposure)`.
2. **Continuation Scoring & Fragile-Role Survival Discounting (`_continuation_stats`)**:
   - Weights `OutcomeBranchSpec`s by `branch.probability * prod_v alpha_v` (using tracked voter approval propensities).
   - Resolves `PointLeafSpec`, `CredalLeafSpec`, or exact binomial `SubsetThresholdLeafSpec` into `(expected_leaf, worst_leaf, best_leaf)`.
   - **Terminal bypass invariant**: Terminal candidates/branches use `terminal_utility` directly (`0.0` if `None`); non-terminal leaves invoke Slot 2 `leaf_evaluator.py :: score_nonterminal_leaf(payload)`.
   - **Fragile-Role Survival (`FragileRoleSurvivalSpec`)**: Computes expected adversary identification probability $p_{\text{id}} = \sum_e P_{\text{focal}}(e \in L_{\text{fragile}}) \cdot P_{\text{post-obs}}(e \in L_{\text{fragile}})$ and discounts positive continuation surplus above $u_0$: $u_{\text{disc}} = u_0 + (1 - w \cdot p_{\text{id}})(u - u_0)$.
3. **Exact Value of Information (`_expected_info_gain`)**:
   - Computes normalized Shannon mutual information $I(W; O) / \ln W_{\text{initial}} \in [0, 1]$ across both `SubsetThresholdLeafSpec` outcome distributions and `OutcomeBranchSpec.observation_op` opponent response likelihood matrices.
4. **Credal-Interval Pareto Shield (`_apply_shield`)**:
   - Unconditionally strips `catastrophic` and `SubsetZeroGuard`-triggered actions (unless all legal actions are catastrophic).
   - Calls Slot 3 `frontier_policy.py :: appraise_frontier(payload)` to obtain `credal_conservatism` $c \in [0, 1]$, `dominance_epsilon` $\epsilon$, `pareto_axes` (always containing `"continuation"`), `terminal_safety_penalty`, `protect_top_priority`, `priority_scores`, and `soft_veto_ids`.
   - Forms credal intervals $[\text{point} - c(\text{point} - \text{lo}),\; \text{point} + c(\text{hi} - \text{point})]$ on each active axis; prunes action $A$ iff some action $B$ satisfies $B_{\text{lo}, k} \ge A_{\text{hi}, k} - \epsilon$ on all axes $k$ and $B_{\text{lo}, k} > A_{\text{hi}, k} + \epsilon$ on at least one axis $k$. Applies `soft_veto_ids` (respecting `protect_top_priority`) without ever emptying the surviving frontier.

### 5.2 `FrontierActionSelector` (`selector.py`)
1. **Coordination Override**: If `SymmetryCoordinator` resolves a non-catastrophic `coordination_action`, restricts `allowed_ids = [coordination_action]` (preventing the LLM from breaking silent allied coordination).
2. **Hard vs. Advisory Frontier**: When `frontier_enforcement == "hard"` (default), restricts `allowed_ids` to `planning.candidates` (undominated survivors); when `"advisory"`, allows all non-catastrophic legal actions while rendering ranked heuristic intervals in the prompt. If `len(allowed_actions) == 1`, returns immediately with **zero LLM tokens** (`used_llm=False`).
3. **LLM Choice & Structural Fallback**: Renders POV timeline episodes, public/focal `ConstraintSpace` posteriors, coordination rank, ranked planner intervals, and Slot 5 `strategic_playbook.md`, prompting for `{"private_plan": "...", "action_id": "..."}`. If `use_llm_for_actions=False`, stub client, or invalid response, falls back deterministically: `coordination_action` -> `context.preferred_action_id` -> `argmax(effective_priority, action_id)`.
4. **Credal Tie-Set Mixing (`frontier_mix_tau > 0`)**: Computes `quantal_frontier_distribution(...)` over genuine credal ties and samples deterministically via `SHA-256(f"{mix_seed}:{focal_id}:{step}:{history_token}")`, recording the exact probability vector in `TurnDecision.metadata["action_distribution"]` (used directly by Leduc's exact `NashConv` evaluator!).

---

## 6. Faculty 5 — Pragmatic Persuasion & Verified Speech (`persuasion.py` & `speech.py`)

1. **`CrediblePersuasionFramer.frame(...)` (`persuasion.py`)**:
   - Resolves each `GoalOption`'s `public_plausibility` in `audience_space` (`"public"` or bilateral `"channel:..."`) and previews its `implied_claims` on a forked tracker to measure `audience_alignment_delta`, `identification_delta` (fragile-role exposure), and `lock_in_cost`.
   - Measures `focal_audience_divergence = belief_shift(focal_space, audience_space)` and channel-recipient-scoped `listener_breach_rate`, then invokes Slot 4 `discourse_policy.py :: appraise_discourse(payload)` -> `DiscoursePosture`.
   - Selects the top-scoring undominated `focal_goal`, retrieves `top_k = clamp(1 + round(7 * information_density), 1, 8)` public evidence episodes, and renders a mode-adapted (`persuasion` / `signaling` / `negotiation`) `PersuasionBrief`.
2. **`VerifiedSpeechPipeline.generate(...)` (`speech.py`)**:
   - Drafts `best_of_n` JSON utterances (`temperature=0.0` for draft 0, `0.7` for drafts `1..N-1`) combining POV timeline context, `PreparedTurn`, Slot 5 `strategic_playbook.md`, Slot 6 `persuasion_framer.md`, and `brief.prompt_fragment`.
   - Runs every draft through `sanitizer.sanitize_unconditional` -> `canonarc.verify.VerificationService` (4 rules) -> `sanitizer(context, text, scorecard)` repair -> `_SAFE_FALLBACK_SPEECH`, logging every raw/repaired attempt into `PreflightAttemptTrace`.
   - Merges verified `SpeechActSpec`s with `CommitmentParser.extract(text)` and trims to `posture.commitment_budget`.
   - Scores accepted candidates by:
     $$\text{score} = S_{\text{verify}} + w_{\text{plaus}} \cdot \Delta_{\text{ally}} - \lambda_{\text{obs}} \cdot (\Delta_{\text{obs}} + \Delta_{\text{adv\_exp}}) - 0.15 \cdot \text{overflow} - 0.25 \cdot \mathbb{I}[\text{sanitized}] - 0.15 \cdot \text{trigram\_overlap}$$
   - Commits only the winning utterance to `memory.commit_speech(...)` and emits `SpeechOutcome` + `SpeechTurnTrace`.

---

## 7. Cognitive Telemetry (`core/trace.py`)

`EpisodeCognitiveTrace` captures structured, zero-scraping records for every seat across an episode:
- `planner_turns: tuple[PlannerTurnTrace, ...]` (includes `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `selected_action_id`, `coordinated_action_id`, `used_llm`, `frontier_size`, `candidate_summaries` with `belief_eval_specs`, `leaf_payloads`, `private_plan`, `action_distribution`).
- `speech_turns: tuple[SpeechTurnTrace, ...]` (includes `discourse_posture`, all `preflight_attempts` with `VerificationScorecard`s and failed spans, `committed_text`, `sanitized`, `is_fallback`, `emitted_commitments`, `private_plan`).
- `self_contradictions`, `observed_opponent_breaches`, `calibration_points`, `slot_errors`, `modulation_records`, plus computed properties `llm_selector_invocation_rate` and `mean_frontier_size`.
