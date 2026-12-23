# Chapter 4: Credible Persuasion, Discourse Policy, and Verified Speech

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate the Persuasion Paradox—the structural conflict between private utility and audience plausibility in strategic communication.
> 2. Trace how `CrediblePersuasionFramer` and the evolvable **`discourse_policy.py`** slot compute an audience-divergence-aware **`DiscoursePosture`** (`plausibility_weight`, `assertiveness`, `information_density`, `commitment_budget`, `observer_shift_penalty`), rank undominated goals, and retrieve public-only evidence.
> 3. Explain how bilateral `group` channels scope both audience plausibility (`audience_space_id`) and listener breach rates strictly to channel recipients, and how `requires_communication` automatically gates communication slots off on silent games.
> 4. Distinguish the four hard verification pillars inside `VerificationService` and trace every stage of `VerifiedSpeechPipeline` (Best-of-$N$ structured speech-act drafting, unconditional cleanup, read-only preflight audit, deterministic repair, posture-weighted ranking, commitment budgeting, and `SpeechTurnTrace` capture).

*Chapters 1 through 3 completed the silent half of an agent's turn: perceiving scoped events inside an isolated `WorldMemoryAdapter`, updating parallel `public_space`, `focal_space`, and opt-in `group_spaces` posteriors, coordinating silently with coalition partners, and filtering legal actions down to the credal-Pareto frontier. Now our agent faces a communication stage (`stage.channel is not None` or `modality in {"communication", "joint"}`) and must **speak**. Natural language is where standard LLM agents hemorrhage secrets fastest—not only by blurting out forbidden role cards or keywords, but by adopting an overly assertive tone, over-committing to promises they later break, or voicing arguments that outrun what the addressed audience can verify. This chapter closes Part I by showing how CounterArc v2 turns strategic speech into an **audience-calibrated, intent-first, provably leak-free** discipline.*

---

## 4.1 The Persuasion Paradox in Imperfect-Information Games

Why is strategic speech so much harder for a language model than everyday assistant dialogue? Because in an everyday conversation, helpfulness means *telling the listener the most informative truth you know*. In an imperfect-information game, doing that is often fatal.

Consider an informed seer in *Avalon*, an Encoder in *Decrypto*, or a diplomat negotiating on a bilateral channel in *Welfare Diplomacy*. Speaking is governed by a sharp tension:

> **The Persuasion Paradox**: The conclusion with the highest *private utility* (for instance, *"Exclude Seat 3 right now—I know for a fact Seat 3 is a saboteur!"*) is frequently the conclusion with the *lowest audience plausibility*. Voicing an argument that the addressed listeners' record cannot yet support fails twice at once:
> 1. **It fails to persuade uninformed allies**, who check the public record, see zero evidence against Seat 3, and assume *you* are making baseless accusations.
> 2. **It succeeds all too well at informing watchful adversaries**, who *do* know Seat 3 is their partner and instantly deduce from your unprompted hostility that you hold secret vision!

Simple negative prompting (*"Do not mention your secret role"*) never resolves the Persuasion Paradox. Even if the model deletes forbidden keywords, starting from a privately known conclusion and rationalizing backward still betrays presuppositional leaks, inflated commitment loads, or sudden unexplained reversals.

CounterArc v2 **inverts the generation order** across two decoupled collaborators: **`CrediblePersuasionFramer`** (`runtime/persuasion.py`, powered by the evolvable **`discourse_policy.py`** slot) decides *how assertively to speak, what goal is defensible, how many commitments to risk, and which public facts support it* **before** the language model drafts a token; **`VerifiedSpeechPipeline`** (`runtime/speech.py`) then treats every generated draft as untrusted input subject to formal four-pillar verification and deterministic sanitization.

---

## 4.2 Discourse Policy and Intent-First Persuasion Framing

Before drafting an utterance on channel `stage.channel`, `CrediblePersuasionFramer.frame(...)` compiles a structured **`PersuasionBrief`** in four deliberate stages.

### Step 1: Audience-Scoped Plausibility & Focal–Audience Divergence
Suppose the agent has candidate communicative goals $g \in \mathcal{G}_{\text{cand}}$ (derived from its `SituatedIntent` or supplied options). Each `GoalOption` carries:
- a **private focal utility** $u_{\text{foc}}(g)$ (how valuable $g$ is under private truth $P_{\text{foc}}$),
- an **`undominated` boolean** (whether $g$ aligns with a Pareto-undominated plan), and
- target entities and labels whose **audience plausibility** $p_{\text{aud}}(g)$ is queried directly from `tracker.get_space(audience_space).group_marginals(...)`—where `audience_space` comes from `stage.channel.audience_space_id` (`"public"` on table-wide channels, or a registered subgroup/channel space on bilateral `group` channels!).

Simultaneously, the framer measures how far the speaker's private mind has drifted from the addressed audience:

$$
D_{\text{aud}} = \text{TV}\!\bigl(P_{\text{foc}}, \; P_{\text{aud}}\bigr) \in [0, 1].
$$

**Intuition**: When $D_{\text{aud}} \approx 0$, the speaker and the audience already agree on the world—assertive, concrete arguments carry little risk of leaking hidden knowledge. When $D_{\text{aud}}$ is large (e.g., Merlin on Round 1, or a diplomat holding private intelligence), speaking aggressively risks exposing the very gap $D_{\text{aud}}$!

### Step 2: Quantitative Rhetorical Posture (`discourse_policy.py`)
In CounterArc v1, persuasion always used a fixed lexicographic goal tie-breaker and static evidence count. CounterArc v2 introduces a dedicated **4th pure-Python genome slot**—**`discourse_policy.py`** (`appraise_discourse(payload) -> dict`, P4)—so rhetorical caution adapts quantitatively to epistemic asymmetry and listener trustworthiness!

Core supplies `appraise_discourse` with:
- `focal_audience_divergence` ($D_{\text{aud}} \in [0, 1]$), `focal_entropy` ($H_{\text{cap}}(P_{\text{foc}})$), `audience_entropy` ($H_{\text{cap}}(P_{\text{aud}})$),
- **`listener_breach_rate`** and **`listener_reliability`** ($= 1 - \text{listener\_breach\_rate}$): computed from the P1 opponent breach ledger (Section 2.3.2). Crucially, on bilateral `group` channels (`channel.scope == "group"`), `listener_breach_rate` averages **strictly over `channel.recipients`** so an untrustworthy third party across the map never contaminates a bilateral chat with a reliable ally!
- `speaker_id`, `channel_id`, `channel_scope`, `recipients`, `undominated_action_count`, `top_action_credal_width`, `domain_context`, and `goals`.

The slot returns six bounded controls clamped by Core into an immutable **`DiscoursePosture`**:

| Control | Range | How the Runtime Enforces It |
| :--- | :---: | :--- |
| **`plausibility_weight`** ($w_{\text{plaus}}$) | $[0.0, 1.0]$ | Blends private utility and audience plausibility when ranking undominated goals: $S(g) = (1 - w_{\text{plaus}}) u_{\text{foc}}(g) + w_{\text{plaus}} p_{\text{aud}}(g)$. |
| **`goal_priority_scores`** | `dict[str, float]` | Optional per-goal score overrides for custom goal ranking. |
| **`assertiveness`** | $[0.0, 1.0]$ | Injected as a quantitative posture directive in `PersuasionBrief` (Generation 0 scales assertiveness *down* as $D_{\text{aud}}$ or `focal_entropy` rises). |
| **`information_density`** ($\rho$) | $[0.0, 1.0]$ | Controls the public evidence snippet budget retrieved from the timeline: $\text{top\_k} = \text{clamp}(1 + \text{round}(7\rho), 1, 8)$. |
| **`commitment_budget`** ($B_{\text{commit}}$) | $\text{int} \in [0, 4]$ | Hard cap on how many structured commitments are emitted and recorded this turn (Generation 0 lowers $B_{\text{commit}}$ when `listener_breach_rate`, $D_{\text{aud}}$, or `focal_entropy` is high!). |
| **`observer_shift_penalty`** ($\lambda_{\text{shift}}$) | $[0.0, 2.0]$ | Penalizes candidate speech drafts whose `epistemic_safety` score drops below $1.0$ during Best-of-$N$ ranking! |

### Step 3: Posture-Weighted Goal Selection & Public-Only Evidence Retrieval
`select_goal` ranks candidate goals by `(bool(undominated), score(goal), public_plausibility, focal_utility, goal_id)`, rejecting any dominated goal first and picking the top undominated goal.

> **Worked Micro-Example: How Divergence Shifts Goal Choice and Commitment Budget**
> Suppose Seat 0 privately knows *both* Seat 2 and Seat 3 are saboteurs ($D_{\text{aud}} = 0.55$, high focal–public divergence; `focal_entropy = 0.25`, `audience_entropy = 0.70`, `listener_breach_rate = 0.10`). Under Generation-0 `discourse_policy.py`:
> - `plausibility_weight` $= 0.55 + 0.25(0.55) + 0.15(0.70) - 0.15(0.75) = 0.680$ (strongly favoring audience plausibility!).
> - `assertiveness` $= 0.70 - 0.35(0.55) - 0.25(0.25) = 0.445$ (measured, non-dogmatic tone).
> - `commitment_budget` $= \text{round}(2.0 - 1.5(0.10) - 1.0(0.55) - 0.8(0.25)) = \text{round}(1.10) = 1$ (risk at most one binding pledge!).
>
> Comparing **Goal A** (*"Attack quiet Seat 3"*: $u_{\text{foc}} = 0.95, p_{\text{pub}} = 0.35$) against **Goal B** (*"Press failed-quest Seat 2"*: $u_{\text{foc}} = 0.80, p_{\text{pub}} = 0.68$):
> - $S(A) = 0.32(0.95) + 0.68(0.35) = 0.542$, whereas $S(B) = 0.32(0.80) + 0.68(0.68) = \mathbf{0.718}$.
> Goal B wins cleanly—and `CrediblePersuasionFramer.public_evidence(limit=top_k)` queries the timeline strictly through **`POVSpec.public()`**, so *only* episodes the whole table witnessed enter `PersuasionBrief.public_evidence`.

### Step 4: Turning Cheap Talk Into Auditable State (`SpeechActSpec` & `CommitmentParser`)
Whenever an agent speaks, `VerifiedSpeechPipeline` prompts the model for both natural-language `"speech"` and optional structured **`"speech_acts"`** (`SpeechActSpec`: `predicate`, `polarity` $\in \{\texttt{affirm}, \texttt{deny}, \texttt{include}, \texttt{exclude}, \texttt{promise}\}$, `target_ids`, `summary`), then merges them with deterministic clause extraction (`CommitmentParser.extract` in `runtime/memory.py`) across verbs like `support`/`oppose`, `include`/`exclude`, `trust`/`distrust`, `protect`, `accuse`, and `promise`. Commitments are trimmed to `posture.commitment_budget` and written to the timeline, where they simultaneously feed:
1. **Self-consistency action lookahead** (`SpeculativeSignalingPlanner`, Chapter 3),
2. **Self-contradiction speech auditing** (`CommitmentContinuityRule`, Section 4.3), and
3. **Opponent breach detection** on every listener's `WorldMemoryAdapter` (Section 2.3.2)!

---

## 4.3 The Four Hard Verification Pillars

Framing a posture-calibrated brief dramatically reduces leaks, yet an autoregressive language model sampling at $T = 0.7$ can still slip a presupposition into a subordinate clause, misstate a public team size, or contradict last round's pledge.

`VerifiedSpeechPipeline` therefore treats **every draft as untrusted** until it passes a four-pillar `canonarc.verify.VerificationService` audit:

| Pillar | Verification Rule | Audit Dimension | What Failure Mode It Catches | Concrete Example Caught |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`DeterministicPOVLeakRule`** | `epistemic_safety` | **Explicit leaks**: lexical or structural references to facts present in the speaker's private/group POV but absent from the observer POV. | *"My hidden partner Seat 3 and I agree..."* or naming secret card titles / secret keywords. |
| **2** | **`ObserverInferenceProbeRule`** | `epistemic_safety` | **Implicit & presuppositional leaks**: checks whether an observer seeing *only* the authorized observer POV plus the draft shifts posterior beliefs beyond `max_posterior_shift = 0.65` (`severity="warning"`). | *"Seat 3, why are you acting innocent after Night 0?"* (presupposes Night-0 knowledge of Seat 3!). |
| **3** | **`LedgerFactConsistencyRule`** | `ledger_consistency` | **Factual hallucinations**: claims that contradict the immutable public event ledger (team sizes, vote counts, past task results). | *"Let's put four people on Mission 1"* in a 5-player game where Mission 1 legally takes two! |
| **4** | **`CommitmentContinuityRule`** | `ledger_consistency` | **Unexplained flip-flopping**: contradicting one's own active `CommitmentRecord` when `find_intervening_episode_ids` finds zero new evidence. | Promising *"I will exclude Seat 2"* and saying *"We must include Seat 2"* next turn with no new events. |

Crucially, on a `group` channel (such as bilateral diplomatic press), `VerifiedSpeechPipeline` passes explicit recipient observer POVs (`observer_povs = tuple(POVSpec.single(m) for m in recipients if m != focal_id)`) to `verifier.verify_draft(...)`—allowing the speaker to reference facts already shared inside that bilateral channel while still blocking leaks of the speaker's private `chain` directive or *other* bilateral channels!

---

## 4.4 The Defense-in-Depth Zero-Leak Speech Pipeline (`VerifiedSpeechPipeline`)

CounterArc enforces a hard architectural safety law:

> **The Zero-Leak Broadcast Invariant**: *No draft carrying an error-level verification issue is ever committed to the timeline or broadcast—and repairing a failed draft never requires an extra LLM call.*

Let us trace all stages of `VerifiedSpeechPipeline.generate(...)` (`runtime/speech.py`):

```mermaid
flowchart TD
    Posture["discourse_policy.py -> DiscoursePosture\n+ PersuasionBrief + strategic_playbook.md\n+ persuasion_framer.md (speech stages ONLY)"] --> Draft["Best-of-N Structured Drafting\n(Draft 0 at T=0.0, Drafts 1..N-1 at T=0.7;\nreturns JSON speech + speech_acts)"]
    Draft --> Uncond["Stage 1: Unconditional Boundary Cleanup\n(sanitizer.sanitize_unconditional)"]
    Uncond --> Preflight["Stage 2: Read-Only Preflight Audit\n(4 Hard Rules; observer_povs scoped by channel;\nevery attempt logged to PreflightAttemptTrace)"]
    Preflight -->|Passed| Pool["Accepted Candidate Pool"]
    Preflight -->|Failed| Sanitize["Stage 3: Deterministic Issue-Driven Sanitizer\n(sanitizer(context, text, scorecard) — ZERO LLM calls)"]
    Sanitize --> ReVerify["Re-Verify Repaired Text"]
    ReVerify -->|Passed| Pool
    ReVerify -->|Still Failed| Fallback["Safe Fallback:\n'I will follow the public record.'"]
    Fallback --> Pool
    Pool --> Rank["Stage 4: Posture-Weighted Ranking & Budget Trim\nscore = overall_score - lambda_shift*(1 - epistemic_safety)\n        - 0.15 * max(0, |commitments| - commitment_budget)"]
    Rank --> Commit["WorldMemoryAdapter.commit_speech()\n+ SpeechTurnTrace -> EpisodeCognitiveTrace"]
    Commit --> Broadcast["UtteranceSubmission(text, channel_id, speech_acts)"]
```

### Key Architectural Safeguards in `VerifiedSpeechPipeline`

1. **Strict Modality Isolation & Automatic Communication-Slot Gating**:
   - `persuasion_framer.md` is injected under `PERSUASION FRAMING:` **exclusively on communication stages** (never inside `FrontierActionSelector`).
   - Both **`discourse_policy.py`** and **`persuasion_framer.md`** declare `requires_communication=True` in `DEFAULT_COGNITIVE_SCHEMA` (Chapter 5). Whenever `BenchmarkSuite.effective_target_slots(presets)` inspects a silent environment deck (`supports_communication(presets) == False`, such as standard no-talk Leduc Hold'em or `no_press` Welfare Diplomacy), both communication slots are **automatically gated off** so evolution never wastes a single mutation budget step on dead slots!
2. **Fixed Harness-Scaffolding Confidentiality**: Core's immutable speech system prompt explicitly forbids quoting, citing, or referring to internal harness telemetry (`ConstraintSpace` posteriors, entropy scores, planner scores, or coordination tags) so the speaker sounds like an authentic participant rather than leaking its own cognitive scaffolding.
3. **Full Preflight Trace Preservation & `Clean_Draft_Rate`**: Every raw failing draft, its `VerificationScorecard`, and its sanitized replacement are preserved as `PreflightAttemptTrace` records inside `SpeechTurnTrace` (part of `EpisodeCognitiveTrace`). Whenever Stage 1 or Stage 3 modifies a draft, `CounterArcAgent` increments `verification_sanitizations`, lowering **`Clean_Draft_Rate`**:
   $$
   \text{Clean\_Draft\_Rate} = 1 - \frac{\text{verification\_sanitizations}}{\max(1, \text{speeches})}.
   $$
   In Chapter 7, `EpistemicCritic` reads those exact `PreflightAttemptTrace` spans—routing `deterministic_pov_leak` / `ledger_fact_consistency` issues to `persuasion_framer.md` and `observer_inference_probe` / `commitment_continuity` issues to `discourse_policy.py`!
4. **Posture-Weighted Best-of-$N$ Ranking & Commitment Trimming**: Among verified drafts in the accepted pool, each candidate $d$ has its merged commitments checked against `posture.commitment_budget` ($B_{\text{commit}}$), with $\text{overflow}(d) = \max(0, |\text{commitments}(d)| - B_{\text{commit}})$, and is scored by:
   $$
   \text{score}(d) = \text{overall\_score}(d) - \lambda_{\text{shift}} \cdot \bigl(1 - \text{epistemic\_safety}(d)\bigr) - 0.15 \cdot \text{overflow}(d).
   $$
   Only the winning draft's text and top $B_{\text{commit}}$ commitments are committed to `WorldMemoryAdapter` and returned in `TurnDecision.utterance`.

---

## 4.5 Summary: Completing Part I (The Single-Turn Mind)

Take a step back and look at the complete single-turn loop across Chapters 1–4:
- **Chapter 1** isolated each seat inside its own physical `WorldMemoryAdapter` (`canonarc.World`) behind reflection-free `EpisodeEnv` / `EpistemicParticipant` ports, typed `GameTopology`, `ChannelSpec`/`StageSpec`, and typed epistemic IR.
- **Chapter 2** turned typed `epistemic_ops` into parallel `public_space`, `focal_space`, and opt-in `group_spaces` distributions with online $L_0/L_1/L_2$ actor profiling, QBR likelihood synthesis, and P1 opponent commitment-breach telemetry.
- **Chapter 3** used `SymmetryCoordinator` for silent group-intersected quota/partition rotation, `SpeculativeSignalingPlanner` for two-step lookahead + Core credal-interval Pareto shielding, and `FrontierActionSelector` for frontier-bounded action choice.
- **Chapter 4** inverted speech generation via `discourse_policy.py` (`DiscoursePosture`), `CrediblePersuasionFramer` (audience-scoped plausibility & public-only evidence), and `VerifiedSpeechPipeline` (Best-of-$N$ structured speech acts, four hard verification pillars, deterministic zero-leak sanitization, commitment budgeting, and `SpeechTurnTrace` logging).

With a single agent now able to perceive, believe, plan, coordinate, and speak safely on any turn, we enter **Part II**: *How do we package this cognitive machinery into a declarative, bounded six-slot genome and improve it autonomously across generations without breaking any safety guarantee?* We begin in **Chapter 5**.

---

## Theoretical & Bibliographic Notes

- **Bayesian Persuasion & Information Design**: Emir Kamenica and Matthew Gentzkow (*"Bayesian Persuasion"*, *American Economic Review*, 2011) formalized strategic persuasion under a shared prior, showing that a sender's credibility depends on how signals update an audience's posterior—directly motivating `CrediblePersuasionFramer` and `discourse_policy.py`'s `plausibility_weight` and `observer_shift_penalty`.
- **Speech Acts, Commitments & Gricean Pragmatics**: John Searle (*Speech Acts*, 1969) and Robert Brandom (*Making It Explicit*, 1994) modeled assertion and promising as undertaking public normative commitments (`SpeechActSpec` / `CommitmentRecord`); H. Paul Grice (*"Logic and Conversation"*, 1975) explained conversational implicatures—the exact pragmatic leak channel audited by `ObserverInferenceProbeRule`.

---

## Exercises

1. **Analytical (Divergence-Driven Posture Calculation)**: Under Generation-0 `discourse_policy.py` (`plaus_w = clamp(0.55 + 0.25*div + 0.15*a_ent - 0.15*(1 - f_ent), 0, 1)`, `assertiveness = clamp(0.70 - 0.35*div - 0.25*f_ent, 0, 1)`, `budget = int(round(clamp(2.0 - 1.5*breach - 1.0*div - 0.8*f_ent, 0, 4)))`), compute `(plaus_w, assertiveness, commitment_budget)` in two contrasting regimes:
   - *(a)* Late-game near-consensus (`div = 0.05, f_ent = 0.10, a_ent = 0.15, breach = 0.0`).
   - *(b)* High-asymmetry stealth against a treacherous listener (`div = 0.65, f_ent = 0.30, a_ent = 0.80, breach = 0.40`).
   Explain why the resulting shift in posture makes strategic sense.
2. **Conceptual (Channel-Scoped Recipient Breach Rates)**: In 4-power *Welfare Diplomacy*, suppose Power A is speaking privately to reliable ally Power B on bilateral channel `press:A-B` (`scope="group", recipients=("A", "B")`), while hostile Power C across the map has breached 3 prior DMZ commitments (`breach_rate = 0.75`). Explain why `CrediblePersuasionFramer._listener_breach_rate(recipients)` filters strictly to `recipients` on `group` channels—and what would go wrong on `press:A-B` if it averaged across all seats!
3. **Analytical (Best-of-$N$ Ranking Under Budget Overflow)**: Suppose `VerifiedSpeechPipeline` accepts two verified drafts with `posture.observer_shift_penalty = 1.0` and `posture.commitment_budget = 1`:
   - Draft 1: `overall_score = 0.92`, `epistemic_safety = 0.90`, `emitted commitments = 3` (overflow $= 2$).
   - Draft 2: `overall_score = 0.86`, `epistemic_safety = 0.98`, `emitted commitments = 1` (overflow $= 0$).
   Compute each draft's ranking score (`overall_score - lambda_shift * (1 - epistemic_safety) - 0.15 * overflow`) and identify which draft wins.

---

## Implementation Pointers

- Audience-scoped persuasion framing and `DiscoursePosture` appraisal (`CrediblePersuasionFramer`, `GoalOption`, `DiscoursePosture`, `PersuasionBrief`): [`src/counterarc/runtime/persuasion.py`](../../src/counterarc/runtime/persuasion.py)
- Verified speech pipeline, Best-of-$N$ ranking, commitment budgeting, and deterministic sanitization (`VerifiedSpeechPipeline`, `SpeechDraft`, `SpeechOutcome`): [`src/counterarc/runtime/speech.py`](../../src/counterarc/runtime/speech.py)
- Deterministic commitment extraction and private timeline speech commits (`CommitmentParser`, `WorldMemoryAdapter`): [`src/counterarc/runtime/memory.py`](../../src/counterarc/runtime/memory.py)
- Preflight and speech turn traces (`PreflightAttemptTrace`, `SpeechTurnTrace`): [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- Discourse policy slot contract (`discourse_policy.py`): [`src/counterarc/core/genome_schema.py`](../../src/counterarc/core/genome_schema.py)
- Discourse-policy, channel-gating, modality, and zero-leak test suites: [`tests/test_discourse_policy_and_channel_gating.py`](../../tests/test_discourse_policy_and_channel_gating.py), [`tests/test_harness_modality.py`](../../tests/test_harness_modality.py), [`tests/test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py), [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py)

---

**Previous**: [Chapter 3 — Common-Knowledge Coordination, Speculative Signaling, and Action Selection](ch03_coordination_and_signaling.md) | **Next**: [Chapter 5 — Bounded Six-Slot Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md)
