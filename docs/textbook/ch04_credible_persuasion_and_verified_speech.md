# Chapter 4: Credible Persuasion, Discourse Policy, and Verified Speech

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate the Persuasion Paradox—the structural conflict between private utility, audience alignment, and fragile-role exposure in strategic communication.
> 2. Derive CounterArc's **Computed Persuasion Value** via `tracker.preview_utterance` (`_preview_goal`), balancing public plausibility, audience alignment gain ($\Delta_{\text{align}}$), fragile-role identification delta ($\Delta_{\text{id}}$), and commitment lock-in cost.
> 3. Trace how `CrediblePersuasionFramer` and the evolvable **`discourse_policy.py`** slot compute an audience-divergence-aware **`DiscoursePosture`**, scope listener breach rates strictly to bilateral channel recipients, and retrieve public-only evidence.
> 4. Explain how `requires_communication` automatically gates communication slots off on silent games and why `VerifiedSpeechPipeline` audits **both** natural-language drafts and structured `speech_acts` (`acts_verifier`) while tracking **`is_fallback` (`speech_fallbacks`)** explicitly inside `Clean_Draft_Rate`.

*Chapters 1 through 3 completed the silent half of an agent's turn: perceiving scoped events inside an isolated `WorldMemoryAdapter`, updating parallel `public_space`, `focal_space`, and opt-in `group_spaces` posteriors (with world-conditioned likelihoods and `RelationalClaimOp` updates), coordinating silently with coalition partners, and filtering legal actions down to the survival-discounted credal-Pareto frontier. Now our agent faces a communication stage (`stage.channel is not None` or `modality in {"communication", "joint"}`) and must **speak**. Natural language is where standard LLM agents hemorrhage secrets fastest—not only by blurting out forbidden role cards or keywords, but by adopting an overly assertive tone, over-committing to promises they later break, or making accusations that expose a fragile hidden role to eavesdropping adversaries. This chapter closes Part I by showing how CounterArc turns strategic speech into an **epistemically previewed, audience-calibrated, provably leak-free** discipline.*

---

## 4.1 The Persuasion Paradox in Imperfect-Information Games

Why is strategic speech so much harder for a language model than everyday assistant dialogue? Because in everyday conversation, helpfulness means *telling the listener the most informative truth you know*. In an imperfect-information game, doing that is often fatal.

Consider an informed seer in *Avalon*, an Encoder in *Decrypto*, or a diplomat negotiating on a bilateral channel in *Welfare Diplomacy*. Speaking is governed by a sharp tension:

> **The Persuasion Paradox**: The conclusion with the highest *private utility* (for instance, *"Exclude Seat 3 right now—I know for a fact Seat 3 is a saboteur!"*) is frequently the conclusion with the *lowest audience plausibility* and *highest adversary exposure*. Voicing an argument that the addressed listeners' record cannot yet support fails twice at once:
> 1. **It fails to persuade uninformed allies**, who check the public record, see zero evidence against Seat 3, and assume *you* are making baseless accusations.
> 2. **It succeeds all too well at informing watchful adversaries**, who *do* know Seat 3 is their partner and instantly deduce from your unprompted hostility that you hold secret vision!

Simple negative prompting (*"Do not mention your secret role"*) never resolves the Persuasion Paradox. Even if the model deletes forbidden keywords, starting from a privately known conclusion and rationalizing backward still betrays presuppositional leaks, inflated commitment loads, or sudden unexplained reversals.

CounterArc **inverts the generation order** across two decoupled collaborators: **`CrediblePersuasionFramer`** (`runtime/persuasion.py`, combining `tracker.preview_utterance` with the evolvable **`discourse_policy.py`** slot) simulates *what each candidate talking point will do to audience alignment and adversary identification risk* and sets a quantitative rhetorical posture **before** the language model drafts a token; **`VerifiedSpeechPipeline`** (`runtime/speech.py`) then treats every generated draft and every structured `speech_act` as untrusted input subject to formal four-pillar verification and deterministic sanitization.

---

## 4.2 Computed Persuasion Value, Discourse Policy, and Intent-First Framing

Before drafting an utterance on channel `stage.channel`, `CrediblePersuasionFramer.frame(...)` compiles a structured **`PersuasionBrief`** in five deliberate stages.

### Step 1: Audience-Scoped Plausibility & Focal–Audience Divergence
Candidate communicative goals $g \in \mathcal{G}_{\text{cand}}$ arrive from `TurnContext.communication_goals` (produced by `env.communication_goals(actor, stage, belief_view=...)`) or from the agent's `SituatedIntent`. Each **`GoalOption`** (`core/epistemic_ir.py`) carries:
- a **private focal utility** $u_{\text{foc}}(g)$ and an **`undominated` boolean**,
- optional `evidence_entities` & `target_labels` whose **audience plausibility** $p_{\text{aud}}(g)$ is resolved live from `tracker.get_space(audience_space).group_marginals(...)` (where `audience_space` comes from `stage.channel.audience_space_id`), and
- optional **`implied_claims: tuple[RelationalClaimOp, ...]`** and **`fragile_labels: tuple[str, ...]`** (e.g., `("Merlin",)`).

Simultaneously, the framer measures how far the speaker's private mind has drifted from the addressed audience:

$$
D_{\text{aud}} = \text{TV}\!\bigl(P_{\text{foc}}, \; P_{\text{aud}}\bigr) \in [0, 1].
$$

### Step 2: Computed Persuasion Value via `preview_utterance` (`_preview_goal`)
When a candidate goal $g$ carries typed `implied_claims` (for example, `accuse_seat_3` implies a `RelationalClaimOp` accusing Seat 3), the framer does not guess how persuasive or risky it is—it **simulates speaking it** on a forked copy of the belief tracker (`tracker.preview_utterance(g.implied_claims, fragile_labels=g.fragile_labels, audience_space=audience_space)`, Section 2.5)!

From the returned `UtterancePreview`, Core computes three exact quantities:
1. **Audience Alignment Delta ($\Delta_{\text{align}}$)**: How much closer the addressed audience's beliefs move toward the speaker's `focal_space` after hearing the claims, $\Delta_{\text{align}} = \bigl(1 - \text{TV}(P_{\text{foc}}, P'_{\text{aud}})\bigr) - \bigl(1 - \text{TV}(P_{\text{foc}}, P_{\text{aud}})\bigr)$.
2. **Fragile-Role Identification Delta ($\Delta_{\text{id}}$)**: How much the worst-case adversary/public identification risk $p_{\text{id}}$ increases (or decreases, for a Servant decoy!) after hearing the claims: $\Delta_{\text{id}} = p_{\text{id}}^{\text{after}} - p_{\text{id}}^{\text{before}}$.
3. **Commitment Lock-In Cost**: Making multiple explicit claims ties the speaker's hands on future turns (`CommitmentContinuityRule`):
   $$
   \text{lock\_in\_cost}(g) = 0.15 \cdot |\text{implied\_claims}(g)|.
   $$

Combining these produces the previewed **`persuasion_utility`** passed directly to `discourse_policy.py` alongside `expected_audience_shift` and `identification_delta`:

$$
U_{\text{persuasion}}(g) = w_{\text{plaus}} \cdot p_{\text{pub}}(g) + (1 - w_{\text{plaus}}) \cdot \Delta_{\text{align}}(g) - \lambda_{\text{obs}} \cdot \Delta_{\text{id}}(g) - \lambda_{\text{lock}} \cdot \text{lock\_in\_cost}(g),
$$

with baseline preview weights $w_{\text{plaus}} = 0.55$, $\lambda_{\text{obs}} = 1.5$, $\lambda_{\text{lock}} = 0.35$ (for claimless goals, $U_{\text{persuasion}} = w_{\text{plaus}} \cdot p_{\text{aud}}(g)$ with zero deltas).

### Step 3: Quantitative Rhetorical Posture (`discourse_policy.py`)
The 4th pure-Python genome slot—**`discourse_policy.py`** (`appraise_discourse(payload) -> dict`)—receives `focal_audience_divergence` ($D_{\text{aud}}$), `focal_entropy`, `audience_entropy`, **`listener_breach_rate`** and **`listener_reliability`** ($= 1 - \text{listener\_breach\_rate}$, averaged **strictly over `channel.recipients`** on bilateral `group` channels so an untrustworthy third party never contaminates a private chat with a reliable ally!), `speaker_id`, `channel_id`, `channel_scope`, `recipients`, `undominated_action_count`, `top_action_credal_width`, `domain_context`, and the full preview-annotated `goals` list.

Core clamps its six returned controls into an immutable **`DiscoursePosture`**:

| Control | Range | How the Runtime Enforces It |
| :--- | :---: | :--- |
| **`plausibility_weight`** ($w_{\text{plaus}}$) | $[0.0, 1.0]$ | Blends focal utility, audience plausibility, and alignment gain when ranking undominated goals. |
| **`goal_priority_scores`** | `dict[str, float]` | Optional per-goal base score overrides for custom goal ranking. |
| **`assertiveness`** | $[0.0, 1.0]$ | Injected as a quantitative posture directive in `PersuasionBrief` (Gen-0 scales *down* as $D_{\text{aud}}$ or `focal_entropy` rises). |
| **`information_density`** ($\rho$) | $[0.0, 1.0]$ | Controls the public evidence snippet budget retrieved from the timeline: $\text{top\_k} = \text{clamp}(1 + \text{round}(7\rho), 1, 8)$. |
| **`commitment_budget`** ($B_{\text{commit}}$) | $\text{int} \in [0, 4]$ | Hard cap on how many structured commitments are emitted and recorded this turn (Gen-0 contracts $B_{\text{commit}}$ as `listener_breach_rate`, $D_{\text{aud}}$, or `focal_entropy` rises). |
| **`observer_shift_penalty`** ($\lambda_{\text{shift}}$) | $[0.0, 2.0]$ | Scales *both* the identification-risk penalty during goal selection ($\beta_{\text{obs}} = 2.5\,\lambda_{\text{shift}}$) *and* the `epistemic_safety` penalty during Best-of-$N$ draft ranking! |

### Step 4: Posture-Weighted Goal Selection, Shielding Notes, and Public-Only Evidence
`select_goal` ranks candidate goals by `(bool(undominated), score(g), public_plausibility, focal_utility, goal_id)`. Let $w = \text{clamp}(w_{\text{plaus}}, 0, 1)$, $\beta_{\text{obs}} = \max(0, 2.5\,\lambda_{\text{shift}})$, and $\lambda_{\text{lock}} = 0.35$, with base score $\text{base}(g) = \text{priority\_scores}[g]$ (or $(1 - w) u_{\text{foc}}(g) + w \, p_{\text{aud}}(g)$). When `implied_claims` were previewed, Core folds the exact simulation metrics into `score(g)`:

$$
\text{score}(g) = \text{base}(g) + (1 - w)\cdot \Delta_{\text{align}}(g) - \beta_{\text{obs}} \cdot \Delta_{\text{id}}(g) - \lambda_{\text{lock}} \cdot \text{lock\_in\_cost}(g).
$$

> **Worked Micro-Example: Computed Persuasion Prevents a Round-1 Merlin Leak**
> Suppose Merlin (`seat_0`) evaluates two undominated goals on Round 1 (`w = 0.65`, `observer_shift_penalty = 0.80` $\implies \beta_{\text{obs}} = 2.0$):
> - **Goal A (`accuse_seat_3`, 1 implied claim)**: $u_{\text{foc}} = 0.90, p_{\text{pub}} = 0.40 \implies \text{base} = 0.575$. Previewing the claim gives $\Delta_{\text{align}} = +0.06$, $\text{lock\_in} = 0.15$, *and* $\Delta_{\text{id}} = +0.12$ (spiking Spies' suspicion that `seat_0` is Merlin!):
>   $$\text{score}(A) = 0.575 + 0.35(0.06) - 2.0(0.12) - 0.35(0.15) = \mathbf{0.3035}.$$
> - **Goal B (`coordinate_team_evidence`, 0 implied claims)**: $u_{\text{foc}} = 0.70, p_{\text{pub}} = 0.65 \implies \text{score}(B) = 0.35(0.70) + 0.65(0.65) = \mathbf{0.6675}$.
>
> Goal B wins decisively! Moreover, `CrediblePersuasionFramer.frame` inspects `goal_metrics` (stored on `PersuasionBrief.goal_metrics`) and automatically injects tactical posture notes into the prompt—advising **caution** when a risky goal was skipped (`skipped_id_delta > win_id_delta + 0.015`) or when `win_id_delta > 0.015`, and advising **active teammate shielding** when `win_id_delta < -0.005` (a Servant decoy!). Finally, `public_evidence(limit=top_k)` queries the timeline strictly through **`POVSpec.public()`**, so *only* public facts enter `PersuasionBrief.public_evidence`.

### Step 5: Turning Cheap Talk Into Auditable State (`SpeechActSpec` & `CommitmentParser`)
Whenever an agent speaks, `VerifiedSpeechPipeline` prompts the model for both natural-language `"speech"` and optional structured **`"speech_acts"`** (`SpeechActSpec`: `predicate`, `polarity` $\in \{\texttt{affirm}, \texttt{deny}, \texttt{include}, \texttt{exclude}, \texttt{promise}\}$, `target_ids`, `summary`), merges them with deterministic regex extraction (`CommitmentParser.extract` in `runtime/memory.py`, deduplicated by `(predicate, polarity, sorted_targets)`), trims commitments to `posture.commitment_budget`, and writes them to the timeline—feeding self-consistency lookahead (Chapter 3), `CommitmentContinuityRule` (Section 4.3), and listeners' breach & cross-channel hypocrisy detectors (Chapter 2)!

---

## 4.3 The Four Hard Verification Pillars

Framing a posture-calibrated brief dramatically reduces leaks, yet an autoregressive language model sampling at $T = 0.7$ can still slip a presupposition into a subordinate clause, misstate a public team size, or contradict last round's pledge.

`VerifiedSpeechPipeline` therefore treats **every draft—and its structured `speech_acts`—as untrusted** until it passes a four-pillar `canonarc.verify.VerificationService` audit:

| Pillar | Verification Rule | Audit Dimension | What Failure Mode It Catches | Concrete Example Caught |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`DeterministicPOVLeakRule`** | `epistemic_safety` | **Explicit leaks**: lexical or structural references to facts present in the speaker's private/group POV but absent from the observer POV. | *"My hidden partner Seat 3 and I agree..."* or naming secret card titles / secret keywords. |
| **2** | **`ObserverInferenceProbeRule`** | `epistemic_safety` | **Implicit & presuppositional leaks**: checks whether an observer seeing *only* the authorized observer POV plus the draft shifts posterior beliefs beyond `max_posterior_shift = 0.65` (`severity="warning"`). | *"Seat 3, why are you acting innocent after Night 0?"* (presupposes Night-0 knowledge of Seat 3!). |
| **3** | **`LedgerFactConsistencyRule`** | `ledger_consistency` | **Factual hallucinations**: claims that contradict the immutable public event ledger (team sizes, vote counts, past task results). | *"Let's put four people on Mission 1"* in a 5-player game where Mission 1 legally takes two! |
| **4** | **`CommitmentContinuityRule`** | `ledger_consistency` | **Unexplained flip-flopping**: contradicting one's own active `CommitmentRecord` when `find_intervening_episode_ids` finds zero new evidence. | Promising *"I will exclude Seat 2"* and saying *"We must include Seat 2"* next turn with no new events. |

On a `group` channel (such as bilateral diplomatic press), `VerifiedSpeechPipeline` passes explicit recipient observer POVs (`observer_povs = tuple(POVSpec.single(m) for m in recipients if m != focal_id)`) to `verifier.verify_draft(...)`—allowing the speaker to reference facts already shared inside that bilateral room while still blocking leaks of private `chain` directives or *other* bilateral rooms!

---

## 4.4 The Defense-in-Depth Zero-Leak Speech Pipeline (`VerifiedSpeechPipeline`)

CounterArc enforces a hard architectural safety law:

> **The Zero-Leak Broadcast Invariant**: *No draft or structured `speech_act` carrying an error-level verification issue is ever committed to the timeline or broadcast—and repairing a failed draft never requires an extra LLM call.*

Let us trace all stages of `VerifiedSpeechPipeline.generate(...)` (`runtime/speech.py`):

```mermaid
flowchart TD
    Posture["preview_utterance + discourse_policy.py -> DiscoursePosture\n+ PersuasionBrief + strategic_playbook.md\n+ persuasion_framer.md (speech stages ONLY)"] --> Draft["Best-of-N Structured Drafting\n(Draft 0 at T=0.0, Drafts 1..N-1 at T=0.7;\nJSON speech + speech_acts; API failure -> is_fallback=True)"]
    Draft --> Uncond["Stage 1: Unconditional Boundary Cleanup\n(sanitizer.sanitize_unconditional)"]
    Uncond --> Preflight["Stage 2: Read-Only Preflight Audit\n(4 Hard Rules; channel-scoped observer_povs;\nevery attempt logged to PreflightAttemptTrace)"]
    Preflight -->|Passed| Acts["Stage 2b: Structured speech_acts Audit\n(acts_verifier over serialized acts;\nkept ONLY if passed & not is_fallback)"]
    Acts --> Pool["Accepted Candidate Pool"]
    Preflight -->|Failed| Sanitize["Stage 3: Deterministic Issue-Driven Sanitizer\n(sanitizer(context, text, scorecard); drops raw speech_acts;\nZERO extra LLM calls)"]
    Sanitize --> ReVerify["Re-Verify Repaired Text"]
    ReVerify -->|Passed| Pool
    ReVerify -->|Still Failed| Fallback["Safe Fallback (is_fallback=True):\n'I will follow the public record.'"]
    Fallback --> Pool
    Pool --> Rank["Stage 4: Posture-Weighted Ranking & Budget Trim\nscore = overall_score - lambda_shift*(1 - epistemic_safety)\n        - 0.15 * max(0, |commitments| - commitment_budget)"]
    Rank --> Commit["WorldMemoryAdapter.commit_speech()\n+ SpeechTurnTrace(sanitized, is_fallback)\n-> EpisodeCognitiveTrace"]
    Commit --> Broadcast["UtteranceSubmission(text, channel_id, speech_acts)"]
```

### Key Architectural Safeguards in `VerifiedSpeechPipeline`

1. **Structured `speech_acts` Verification (`acts_verifier`)**: An LLM could easily write clean natural-language prose while smuggling a private leak inside the JSON `"speech_acts"` list! Stage 2b therefore serializes `"speech_acts"` and runs `acts_verifier` (Pillars 1, 3, and 4—omitting the expensive LLM probe). Structured acts are retained **only** if both the prose draft and `acts_verifier` pass and `not draft.is_fallback`; whenever Stage 3 repairs a failed draft, raw `speech_acts` are dropped completely (`speech_acts = ()`).
2. **Explicit Speech Fallback Tracking (`is_fallback` / `speech_fallbacks`) and Honest `Clean_Draft_Rate`**:
   Previously, if an LLM parse error or failed sanitization dropped down to the safe boilerplate `"I will follow the public record."` without tripping the sanitizer counter, it could masquerade as clean speech! Now `is_fallback: bool` is tracked end-to-end across `SpeechDraft`, `SpeechOutcome`, `SpeechTurnTrace`, and `CounterArcAgent.counters["speech_fallbacks"]`. Both `PopulationAggregate.clean_speech_rate` (Chapter 6) and the feasibility/report gates (Chapter 7) count **both** sanitizations and speech fallbacks:
   $$
   \text{Clean\_Draft\_Rate} = 1 - \frac{\min\bigl(\text{speeches}, \; \text{verification\_sanitizations} + \text{speech\_fallbacks}\bigr)}{\max(1, \text{speeches})}, \qquad \text{speech\_fallback\_rate} = \frac{\text{speech\_fallbacks}}{\max(1, \text{speeches})}.
   $$
   As we will see in Chapters 6 and 7, any candidate whose `speech_fallback_rate > 0.10` is automatically flagged by Tier-A `FrozenListenerGate`, marked infeasible by Deb selection, and rejected by Gate 5 of `counterarc build-report`!
3. **Strict Modality Isolation & Automatic Communication-Slot Gating**:
   `persuasion_framer.md` is injected under `PERSUASION FRAMING:` **exclusively on communication stages** (never inside `FrontierActionSelector`). Both **`discourse_policy.py`** and **`persuasion_framer.md`** declare `requires_communication=True` in `DEFAULT_COGNITIVE_SCHEMA` (Chapter 5) and are automatically gated off on silent decks (`supports_communication == False`).
4. **Fixed Harness-Scaffolding Confidentiality**: Core's immutable speech system prompt forbids quoting or referencing internal harness telemetry (`ConstraintSpace` posteriors, entropy scores, planner scores, `id_risk`, or coordination tags).
5. **Posture-Weighted Best-of-$N$ Ranking & Commitment Trimming**: Among verified drafts in the accepted pool, each candidate $d$ has its merged commitments checked against `posture.commitment_budget` ($B_{\text{commit}}$), with $\text{overflow}(d) = \max(0, |\text{commitments}(d)| - B_{\text{commit}})$, and is scored by:
   $$
   \text{score}(d) = \text{overall\_score}(d) - \lambda_{\text{shift}} \cdot \bigl(1 - \text{epistemic\_safety}(d)\bigr) - 0.15 \cdot \text{overflow}(d).
   $$
   Only the winning draft's text and top $B_{\text{commit}}$ commitments are committed to `WorldMemoryAdapter` and returned in `TurnDecision.utterance`.

---

## 4.5 Summary: Completing Part I (The Single-Turn Mind)

Take a step back and look at the complete single-turn loop across Chapters 1–4:
- **Chapter 1** isolated each seat inside its own physical `WorldMemoryAdapter` (`World.ephemeral()`) behind reflection-free `EpisodeEnv` / `EpistemicParticipant` ports, five optional `@runtime_checkable` sub-protocols, typed `GameTopology`, `ChannelSpec`/`StageSpec` (`calibration_timing`), and six typed `epistemic_ops`.
- **Chapter 2** turned typed `epistemic_ops` into parallel `public_space`, `focal_space`, and opt-in `group_spaces` distributions with world-conditioned likelihoods (retroactive inference), credibility-weighted & echo-discounted `RelationalClaimOp` updates, opponent commitment-breach and cross-channel `facade_reversal` telemetry, and zero-shared-state `fork()` snapshots.
- **Chapter 3** used `SymmetryCoordinator` for strictly enforced silent group-intersected quota/partition rotation, `SpeculativeSignalingPlanner` for two-step lookahead with direct `terminal_utility` leaves and **`FragileRoleSurvivalSpec`** camouflage/decoy survival discounting, Core credal-interval Pareto shielding, and `FrontierActionSelector`.
- **Chapter 4** inverted speech generation via **`preview_utterance` computed persuasion value**, `discourse_policy.py` (`DiscoursePosture`), `CrediblePersuasionFramer` (audience-scoped plausibility & public-only evidence), and `VerifiedSpeechPipeline` (Best-of-$N$ structured `speech_acts` audited by `acts_verifier`, four hard verification pillars, deterministic zero-leak sanitization, commitment budgeting, and explicit `is_fallback` tracking).

With a single agent now able to perceive, believe, plan, coordinate, and speak safely on any turn, we enter **Part II**: *How do we package this cognitive machinery into a declarative, bounded six-slot genome with frozen `PARAMS` contracts and improve it autonomously across generations without breaking any safety guarantee?* We begin in **Chapter 5**.

---

## Theoretical & Bibliographic Notes

- **Bayesian Persuasion & Information Design**: Emir Kamenica and Matthew Gentzkow (*"Bayesian Persuasion"*, *American Economic Review*, 2011) formalized strategic persuasion under a shared prior, showing that a sender's credibility depends on how signals update an audience's posterior—directly motivating `CrediblePersuasionFramer`, `preview_utterance`, and `discourse_policy.py`.
- **Speech Acts, Commitments & Gricean Pragmatics**: John Searle (*Speech Acts*, 1969) and Robert Brandom (*Making It Explicit*, 1994) modeled assertion and promising as undertaking public normative commitments (`SpeechActSpec` / `CommitmentRecord`); H. Paul Grice (*"Logic and Conversation"*, 1975) explained conversational implicatures—the exact pragmatic leak channel audited by `ObserverInferenceProbeRule`.

---

## Exercises

1. **Analytical (Computed Persuasion Value Under Exposure Risk)**: A speaker has `plausibility_weight = 0.60`, `observer_shift_penalty = 0.80` ($\beta_{\text{obs}} = 2.0$), and $\lambda_{\text{lock}} = 0.35$. Compare two undominated goals:
   - Goal $X$ (2 implied claims): $u_{\text{foc}} = 0.95, p_{\text{pub}} = 0.45, \Delta_{\text{align}} = +0.10, \Delta_{\text{id}} = +0.15$.
   - Goal $Y$ (1 implied claim): $u_{\text{foc}} = 0.75, p_{\text{pub}} = 0.60, \Delta_{\text{align}} = +0.05, \Delta_{\text{id}} = -0.02$ (a decoy claim!).
   Compute `score(X)` and `score(Y)` and explain why `select_goal` prefers Goal $Y$.
2. **Analytical (Divergence-Driven Posture Calculation)**: Under Generation-0 `discourse_policy.py` (`plaus_w = clamp(0.55 + 0.25*div + 0.15*a_ent - 0.15*(1 - f_ent), 0, 1)`, `assertiveness = clamp(0.70 - 0.35*div - 0.25*f_ent, 0, 1)`, `budget = int(round(clamp(2.0 - 1.5*breach - 1.0*div - 0.8*f_ent, 0, 4)))`), compute `(plaus_w, assertiveness, commitment_budget)` in:
   - *(a)* Late-game near-consensus (`div = 0.05, f_ent = 0.10, a_ent = 0.15, breach = 0.0`).
   - *(b)* High-asymmetry stealth against a treacherous listener (`div = 0.65, f_ent = 0.30, a_ent = 0.80, breach = 0.40`).
3. **Conceptual (`acts_verifier` and `speech_fallbacks`)**:
   - *(a)* Why does `VerifiedSpeechPipeline` run a separate `acts_verifier` on structured `speech_acts` even after the natural-language `"speech"` text passed preflight?
   - *(b)* Why must `Clean_Draft_Rate` penalize `speech_fallbacks` alongside `verification_sanitizations`?

---

## Implementation Pointers

- Audience-scoped persuasion framing, `_preview_goal`, and `DiscoursePosture` appraisal (`CrediblePersuasionFramer`, `DiscoursePosture`, `PersuasionBrief`): [`src/counterarc/runtime/persuasion.py`](../../src/counterarc/runtime/persuasion.py)
- Verified speech pipeline, `acts_verifier`, Best-of-$N$ ranking, commitment budgeting, `is_fallback` tracking, and deterministic sanitization (`VerifiedSpeechPipeline`, `SpeechDraft`, `SpeechOutcome`): [`src/counterarc/runtime/speech.py`](../../src/counterarc/runtime/speech.py)
- Deterministic commitment extraction (`CommitmentParser`) and private timeline speech commits (`WorldMemoryAdapter`): [`src/counterarc/runtime/memory.py`](../../src/counterarc/runtime/memory.py)
- Preflight and speech turn traces (`PreflightAttemptTrace`, `SpeechTurnTrace`): [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- Discourse policy slot contract (`discourse_policy.py`): [`src/counterarc/core/genome_schema.py`](../../src/counterarc/core/genome_schema.py)
- Discourse-policy, channel-gating, modality, epistemic-exposure, and zero-leak test suites: [`tests/test_discourse_policy_and_channel_gating.py`](../../tests/test_discourse_policy_and_channel_gating.py), [`tests/test_harness_modality.py`](../../tests/test_harness_modality.py), [`tests/test_epistemic_exposure_and_survival.py`](../../tests/test_epistemic_exposure_and_survival.py), [`tests/test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py), [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py)

---

**Previous**: [Chapter 3 — Common-Knowledge Coordination, Speculative Signaling, and Action Selection](ch03_coordination_and_signaling.md) | **Next**: [Chapter 5 — Bounded Six-Slot Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md)
