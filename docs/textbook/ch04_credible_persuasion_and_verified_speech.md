# Chapter 4: Credible Persuasion, Epistemic Verification, and Zero-Leak Speech

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain the tension between private utility and public plausibility in strategic communication.
> 2. Describe how `CrediblePersuasionFramer` selects focal goals, retrieves public-only evidence, and tracks structured commitments.
> 3. Articulate the four hard verification rules that audit every candidate public utterance in CounterArc.
> 4. Trace the defense-in-depth speech pipeline (best-of-$N$ drafting, read-only preflight sanitization, unconditional boundary sanitization, and deterministic fallback) and explain why no error-flagged draft can ever be broadcast raw.

---

## 4.1 The Persuasion Paradox in Imperfect-Information Games

In a cooperative or adversarial hidden-role game, speaking is never merely descriptive—it is a strategic instrument. Yet persuasive speech is governed by a fundamental paradox:

> **The Persuasion Paradox**: The argument with the highest *private utility* (e.g., *"Exclude Seat 3 because I know they are Evil"*) is often the least *publicly defensible*—and voicing it either fails to persuade skeptical listeners or fatally exposes the speaker's hidden role (for instance, revealing Merlin to the Assassin).

To persuade credibly while preserving epistemic cover, an agent must invert the naive prompting order. Instead of generating free-form speech from its private state and hoping it avoids leaks, CounterArc enforces an **intent-first, public-evidence-first** speech architecture.

---

## 4.2 Intent-First Credible Persuasion Framing

Before the language model drafts a single word of public speech, `CrediblePersuasionFramer` constructs a structured **`PersuasionBrief`** through four steps:

### Step 1: Resolve Public Plausibility of Candidate Goals
Given a set of candidate `GoalOption`s (derived from a `SituatedIntent` or stage context), each goal carries:
- a **private focal utility** $u_{\text{foc}}(g)$,
- an **`undominated` flag**, and
- optional target entities and labels whose **public plausibility** $p_{\text{pub}}(g)$ is computed directly from `tracker.public_space.group_marginals(...)`—the table's *public* posterior probability that the goal's premises hold.

### Step 2: Lexicographic Goal Selection
Goals are ranked lexicographically by:
$$(\text{undominated}, \; p_{\text{pub}}(g), \; u_{\text{foc}}(g)).$$
Notice the ordering: **public plausibility takes strict precedence over private utility** among undominated goals. The agent prefers to argue for a goal that the public record can actually support, rather than pushing a privately optimal conclusion that looks suspiciously unsupported.

### Step 3: Public-Only Evidence Retrieval
The framer queries the agent's timeline strictly through `POVSpec.public()`—guaranteeing that only public episodes can ever enter the persuasion brief's evidence list. Private observations, group secrets, and hidden teammate identities are structurally excluded from the evidence block.

### Step 4: Structured Commitment Extraction and Recording
Natural-language speech creates social accountability. When an agent declares *"I will exclude seat 2"* or *"I trust seat 4,"* CounterArc deterministically parses clauses into typed **`CommitmentRecord`** objects with `(actor_id, predicate, polarity, target_ids, step)`—covering predicates such as `include`/`exclude`, `support`/`deny`, `trust`/`deny`, `protect`/`deny`, `accuse`, and `promise`.

These commitments are stored in the public episode metadata on the agent's timeline so that:
1. Future speech is audited for **commitment continuity** (Section 4.3), and
2. Future actions are penalized if they breach an active commitment without intervening evidence (Chapter 3).

---

## 4.3 The Four Hard Verification Pillars

Even with a carefully framed persuasion brief, a generative language model can still hallucinate facts, contradict its own prior statements, or subtly leak a private secret through phrasing or presupposition. CounterArc therefore treats every LLM-generated draft as **untrusted** until it passes a four-rule `VerificationService` suite from `canonarc.verify`:

| # | Verification Rule | Dimension | What It Catches |
| :-: | :--- | :--- | :--- |
| 1 | **`DeterministicPOVLeakRule`** | `epistemic_safety` | Direct lexical or structural leakage of facts that exist in the speaker's private/group POV but *not* in `POVSpec.public()`. |
| 2 | **`ObserverInferenceProbeRule`** | `epistemic_safety` | **Implicit and presuppositional leaks**: tests whether an external observer reading *only* the public record plus the draft could infer a hidden secret (e.g., a loaded question or unnatural certainty that presupposes private knowledge). |
| 3 | **`LedgerFactConsistencyRule`** | `ledger_consistency` | Factual hallucinations contradicting the immutable public ledger—such as misstating the required team size, claiming a quest failed when it succeeded, or misquoting past ballots. |
| 4 | **`CommitmentContinuityRule`** | `ledger_consistency` | Unexplained reversals of the speaker's own previously recorded public commitments when no intervening evidence justifies the flip. |

Each verification run produces a **`VerificationScorecard`** containing per-dimension scores, an `overall_score`, a boolean `passed` verdict, and structured `issues` (each carrying severity `error` or `warning`, rule code, offending text span, and repair hints).

> [!WARNING]
> **Why Deterministic + Inference Probing Are Both Needed**
> A purely lexical rule (`DeterministicPOVLeakRule`) catches explicit mentions of secret facts, but misses pragmatic leaks such as *"Are you sure Seat 2 isn't hiding something from Night 0?"* Conversely, an LLM probe alone can be stochastic. Pairing deterministic POV checks with an observer inference probe—and backing both with a deterministic sanitizer—provides defense in depth.

---

## 4.4 The Defense-in-Depth Zero-Leak Speech Pipeline

CounterArc guarantees a strict safety invariant: **no draft with an error-level verification issue is ever committed to the timeline or broadcast to the table.**

This guarantee is enforced by a multi-stage pipeline inside `CounterArcAgent.generate_public_speech`:

```mermaid
flowchart TD
    Brief["PersuasionBrief +\nstrategic_playbook.md +\npersuasion_framer.md"] --> Draft["Best-of-N Drafting\n(index 0 at T=0.0,\nothers at T=0.7)"]
    Draft --> Uncond["1. Unconditional Boundary Cleanup\n(strip explicit role terms & private phrases,\nfix illegal roster-size claims)"]
    Uncond --> Preflight["2. Read-Only Preflight Verification\n(4 Hard Rules on prepared context)"]
    Preflight -->|Passed| Accepted["Accepted Candidate Pool"]
    Preflight -->|Failed| Sanitize["3. Issue-Driven Deterministic Sanitizer\n(remove offending spans/sentences,\nrewrite roster hallucinations, NO LLM call)"]
    Sanitize --> ReVerify["Re-Verify Sanitized Draft"]
    ReVerify -->|Passed| Accepted
    ReVerify -->|Still Failed| Fallback["Content-Free Safe Fallback:\n'I will follow the public record.'"]
    Fallback --> Accepted
    Accepted --> Commit["4. StepRunner Commit\n(best-of-N promotion or single-step\nwith on_verify_failure='sanitize')"]
    Commit --> Broadcast["Public Broadcast & Commitment Extraction"]
```

### Why Read-Only Preflight Sanitization Matters

A subtle architectural detail in `CounterArcAgent` deserves attention:
- In `canonarc`'s single-step sanitize mode, the runner verifies a repaired string while extracting episode deltas from the originally supplied text.
- CounterArc therefore executes a **read-only preflight verification and sanitization pass *before* calling `StepRunner`**, ensuring that only drafts that have *already* passed all four hard rules enter the commit phase.
- Furthermore, every time sanitization is triggered, the agent increments its seat-scoped `verification_sanitizations` counter. Even though the table stays completely leak-free, the **Clean Draft Rate** metric ($1 - \frac{\text{sanitizations}}{\text{speeches}}$) drops—creating a clean evolutionary gradient for the critic and proposer (Chapter 7) to improve `persuasion_framer.md` so the model learns to speak safely on the first try.

### Properties of the Deterministic Sanitizer

The environment-supplied sanitizer (e.g., `AvalonDraftSanitizer` in Chapter 8) is deliberately **non-neural and deterministic**:
1. It never makes another LLM call (preventing infinite retry loops and latency spikes).
2. It removes any sentence matching an error issue's span, snippet, or private/role-term list.
3. For ledger-consistency errors involving illegal team sizes, it rewrites the roster claim to a legal-size statement.
4. If removing unsafe sentences leaves the draft empty—or if an offending span survives in a nested clause—it falls back unconditionally to the content-free public statement: *"I will follow the public record."*

---

## 4.5 Summary

Chapter 4 completes the single-agent reasoning stack:
- **Credible persuasion** prioritizes public plausibility over private utility and grounds every argument in `POVSpec.public()` facts.
- **Structured commitments** turn natural-language claims into auditable state checked by both the speech verifier and the action planner.
- **Four hard verification rules** and a **deterministic multi-stage sanitizer** enforce a zero-leak broadcast boundary while exposing sanitization counts as a clean optimization signal.

In Chapter 5, we examine how the five evolvable cognitive artifacts that parameterize this entire runtime are structured and safely executed inside a strict sandbox.

---

## Study Questions

1. Why does `CrediblePersuasionFramer` rank undominated goals by `(public_plausibility, focal_utility)` instead of `(focal_utility, public_plausibility)`? Construct a scenario where the opposite ordering causes a strategic catastrophe.
2. Explain why the sanitizer must be deterministic and must *not* invoke another LLM call.
3. If the sanitizer prevents every leaked draft from ever reaching the public table, how does the evolutionary optimizer still learn that a genome's persuasion prompt is prone to leaking?

---

## Implementation Pointers

- Credible persuasion framing and commitment recording: [`src/counterarc/runtime/persuasion.py`](../../src/counterarc/runtime/persuasion.py)
- Verified speech pipeline, preflight sanitization, and commitment extraction: [`src/counterarc/runtime/agent.py`](../../src/counterarc/runtime/agent.py)
- Deterministic Avalon draft sanitizer: [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py)
- Zero-leak verification tests: [`tests/test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py)
