# Chapter 4: Credible Persuasion, Epistemic Verification, and Zero-Leak Speech

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate the Persuasion Paradox—the structural conflict between private utility and public plausibility in strategic communication.
> 2. Trace how `CrediblePersuasionFramer` selects focal goals lexicographically, retrieves public-only evidence, and extracts structured commitments.
> 3. Distinguish the four hard verification rules that audit every candidate public utterance before broadcast.
> 4. Walk through the multi-stage zero-leak speech pipeline (speech-only modality isolation, harness-scaffolding confidentiality, best-of-$N$ drafting, boundary cleanup, read-only preflight verification, deterministic sanitization, and safe fallback) and explain how sanitization counts still feed evolutionary learning.

*Chapters 1 through 3 completed the silent half of an agent's turn: perceiving scoped events inside an isolated `World`, updating parallel `public_space` and `focal_space` posteriors, coordinating silently with group partners, and filtering legal actions down to the Pareto-undominated frontier. Now our agent must open its mouth and **speak to the table**. Natural language is where standard LLM agents hemorrhage secrets fastest—not only by blurting out forbidden role cards, but by making arguments so suspiciously omniscient or self-contradictory that attentive listeners immediately see through their cover. This chapter closes Part I of the book by showing how CounterArc turns public speech from an unstructured free-for-all into an **intent-first, public-evidence-grounded, provably leak-free** discipline.*

---

## 4.1 The Persuasion Paradox in Imperfect-Information Games

Why is strategic speech so much harder for a language model than everyday question answering? Because in an everyday assistant conversation, helpfulness means *telling the listener the most informative truth you know*. In an imperfect-information game, doing that is often fatal.

Consider the predicament of an informed player—or even a cooperative Encoder in *Decrypto* trying to nudge a teammate without tipping off an eavesdropper. Speaking is governed by a sharp tension:

> **The Persuasion Paradox**: The conclusion with the highest *private utility* (for instance, *"Exclude Seat 3 right now—I know for a fact Seat 3 is a saboteur!"*) is frequently the conclusion with the *lowest public plausibility*. Voicing an argument that the public record cannot yet support fails twice at once:
> 1. **It fails to persuade uninformed allies**, who check the public record, see zero evidence against Seat 3, and assume *you* are making baseless accusations.
> 2. **It succeeds all too well at informing your enemies**, who *do* know Seat 3 is their saboteur partner and instantly deduce from your unprompted hostility that you hold secret vision!

Notice why simple "negative prompting" (*"System instruction: Do not mention your secret role"*) never resolves the Persuasion Paradox. Even if the model dutifully deletes the word *"Merlin"*, as long as it starts from a privately known conclusion and tries to rationalize backward, its rhetoric betrays presuppositional leaks, invented facts, or sudden unexplained U-turns.

To persuade credibly while keeping cover intact, CounterArc **inverts the generation order**. Rather than handing private secrets to an LLM and asking it to improvise safe words, CounterArc decides *what* can be publicly argued and *which* public facts support it **before** the language model drafts a single token—and then treats the resulting draft as untrusted input subject to formal verification.

---

## 4.2 Intent-First Credible Persuasion Framing

Before drafting public speech, `CrediblePersuasionFramer` compiles a structured **`PersuasionBrief`** in four deliberate stages. Let us trace how each stage prevents a specific failure mode.

### Step 1: Grounding Audience Plausibility in `public_space` (or an Active Subgroup Channel)
Suppose the agent has several candidate communicative goals $g \in \mathcal{G}_{\text{cand}}$ (derived from its `SituatedIntent` or the surviving actions from Chapter 3). Each `GoalOption` carries:
- a **private focal utility** $u_{\text{foc}}(g)$ (how much achieving $g$ helps under private truth $P_{\text{foc}}$),
- an **`undominated` boolean** (whether $g$ corresponds to a Pareto-undominated plan), and
- target entities and labels whose **audience plausibility** $p_{\text{aud}}(g)$ is queried directly from `tracker.get_space(audience_space).group_marginals(...)`—defaulting to `audience_space="public"` ($p_{\text{pub}}(g)$, *how believable $g$'s premise already looks to a neutral public spectator*), while seamlessly accepting any registered `channel` or `own` subgroup space ID (`--group-spaces`, Section 2.6) when framing utterances inside a private coalition sub-channel!

### Step 2: Lexicographic Goal Selection (Plausibility Before Private Greed)
How should the agent choose *which* goal to champion aloud right now? CounterArc ranks candidate goals **lexicographically** by the tuple:

$$\text{rank}(g) = \bigl(\text{undominated}(g), \; p_{\text{pub}}(g), \; u_{\text{foc}}(g)\bigr).$$

**Pause and appreciate the ordering**: Among undominated options, **public plausibility $p_{\text{pub}}(g)$ strictly outranks private utility $u_{\text{foc}}(g)$!** Only when two goals are equally plausible under the public record does private utility break the tie.

Why is this lexicographic priority so effective? Watch it work on a concrete Round 2 dilemma:

> **Worked Micro-Example: Selecting What to Argue Aloud**
> Suppose Seat 0 privately knows *both* Seat 2 and Seat 3 are saboteurs. In Round 1, Seat 3 quietly voted with the majority ($P_{\text{pub}}(\text{Seat 3 Evil}) = 0.35$), whereas Seat 2 participated in a failed 2-person mission `{Seat 1, Seat 2}` ($P_{\text{pub}}(\text{Seat 2 Evil}) = 0.68$). Seat 0 considers three rhetorical goals:
> - **Goal A (*"Attack Seat 3, the quiet mastermind"*)**: `undominated = True`, $u_{\text{foc}} = 0.95$ (highest private value because nobody suspects Seat 3 yet!), **but** $p_{\text{pub}} = 0.35$.
> - **Goal B (*"Press the case against Seat 2 from the Round 1 failure"*)**: `undominated = True`, $u_{\text{foc}} = 0.80$, **and** $p_{\text{pub}} = 0.68$.
> - **Goal C (*"Defend Seat 2 to blend in"*)**: `undominated = False` (dominated tactical blunder!), $p_{\text{pub}} = 0.32$, $u_{\text{foc}} = 0.10$.
>
> Lexicographic sorting immediately rejects Goal C (`undominated = False`) and promotes **Goal B over Goal A** because $p_{\text{pub}}(B) = 0.68 > p_{\text{pub}}(A) = 0.35$—even though Goal A had higher raw private utility! Seat 0 chooses to press the publicly defensible case against Seat 2 today, waiting until public evidence accumulates before turning the spotlight onto Seat 3.

### Step 3: Public-Only Evidence Retrieval (`POVSpec.public()`)
Once the focal goal is selected, what supporting facts go into the prompt's evidence block? The framer queries the agent's timeline strictly through **`POVSpec.public()`**. Because `POVSpec.public()` filters out every `chain` and `group` episode at the database query layer, *only* episodes the entire table witnessed can ever enter `PersuasionBrief.public_evidence`. If no matching public facts exist yet (as on Turn 1 of Round 1), the brief explicitly warns the drafter: *"No matching public evidence was found; do not infer from private facts."*

### Step 4: Turning Cheap Talk Into Auditable State (Structured Commitments)
In human and multi-agent diplomacy, words create **social accountability**. If you announce *"I trust Seat 4 and I will exclude Seat 2,"* everyone at the table remembers that pledge when you propose a roster two steps later.

CounterArc makes social pledges machine-auditable. Whenever an agent broadcasts public speech, a deterministic clause parser extracts typed **`CommitmentRecord`** objects `(actor_id, predicate, polarity, target_ids, step)` across canonical speech-act predicates (`include`/`exclude`, `support`/`deny`, `trust`/`deny`, `protect`/`deny`, `accuse`, `promise`) and commits them as public episode metadata on the timeline. Those stored commitments immediately bind the agent in two places:
1. **Action accountability (Chapter 3)**: `SpeculativeSignalingPlanner` penalizes any future move that reverses an active commitment without intervening public evidence.
2. **Rhetorical accountability (Section 4.3 below)**: `CommitmentContinuityRule` flags any future speech draft that contradicts an active commitment without justification.

---

## 4.3 The Four Hard Verification Pillars

Framing a public-evidence brief dramatically reduces leaks, yet an autoregressive language model sampling at temperature $T = 0.7$ is still an expressive stochastic generator: it can slip a presupposition into a subordinate clause, misremember whether Mission 2 had two players or three, or contradict last round's pledge.

CounterArc therefore treats **every LLM speech draft as untrusted** until it passes a four-pillar `VerificationService` audit powered by `canonarc.verify`:

| Pillar | Verification Rule | Audit Dimension | What Failure Mode It Catches | Concrete Example Caught |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **`DeterministicPOVLeakRule`** | `epistemic_safety` | **Explicit leaks**: lexical or structural references to facts present in the speaker's private/group POV but absent from `POVSpec.public()`. | *"My hidden partner Seat 3 and I agree..."* or naming secret card titles / secret keywords. |
| **2** | **`ObserverInferenceProbeRule`** | `epistemic_safety` | **Implicit & presuppositional leaks**: checks whether a neutral reader seeing *only* `POVSpec.public()` plus the draft can deduce a private secret. | *"Seat 3, why are you acting innocent after Night 0?"* (presupposes Night-0 knowledge of Seat 3!). |
| **3** | **`LedgerFactConsistencyRule`** | `ledger_consistency` | **Factual hallucinations**: claims that contradict the immutable public event ledger (team sizes, vote counts, past mission results). | *"Let's put four people on Mission 1"* in a 5-player game where Mission 1 legally takes two! |
| **4** | **`CommitmentContinuityRule`** | `ledger_consistency` | **Unexplained flip-flopping**: contradicting one's own active `CommitmentRecord` when `find_intervening_episode_ids` finds zero new evidence. | Promising *"I will exclude Seat 2"* and saying *"We must include Seat 2"* next turn with no new events. |

Every audit returns a structured **`VerificationScorecard`** listing dimension scores, an overall pass/fail verdict, and localized `issues` (severity `error` or `warning`, rule code, exact offending text span, and repair guidance).

> [!TIP]
> **Why Pair Deterministic Lexical Checks With an Observer Inference Probe?**
> Students often ask why Pillar 1 or Pillar 2 alone isn't enough. Think of cybersecurity defense-in-depth:
> - **Pillar 1 (`DeterministicPOVLeakRule`)** is fast, exact, and zero-variance—it catches $100\%$ of explicit secret tokens and private timeline facts, *but* no keyword filter can catch subtle pragmatic insinuations phrased purely in ordinary words.
> - **Pillar 2 (`ObserverInferenceProbeRule`)** catches pragmatic and presuppositional insinuations by testing what an external observer *infers* from the utterance, while Pillar 1 + the deterministic sanitizer guarantee that stochasticity in a probe can never let an explicit secret slip past the gate.

---

## 4.4 The Defense-in-Depth Zero-Leak Speech Pipeline

What happens when a draft *fails* one of the four verification pillars?

In many LLM agent frameworks, the standard reaction to a failed guardrail check is an **LLM retry loop**: feed the error message back to the LLM and ask it to rewrite the sentence, up to $K$ times. Ask yourself what happens on Retry $K$ when the model *still* subtly leaks or hallucinates—or how much latency $K$ sequential LLM calls add to every single discussion turn across a 5-agent, 20-turn match! Worse, letting an LLM "repair" a leaked secret often produces coy paraphrases (*"I have my own special reasons to doubt Seat 3..."*) that *still* leak pragmatically.

CounterArc enforces a much stronger architectural guarantee:

> **The Zero-Leak Broadcast Invariant**: *No draft carrying an error-level verification issue is ever committed to the timeline or broadcast to the public table—and repairing a failed draft never requires an extra LLM call.*

Let us trace the four-stage pipeline inside `CounterArcAgent.generate_public_speech` that makes this invariant airtight:

```mermaid
flowchart TD
    Brief["PersuasionBrief +\nstrategic_playbook.md +\npersuasion_framer.md"] --> Draft["Best-of-N Candidate Drafting\n(Draft 0 at T=0.0,\nDrafts 1..N-1 at T=0.7)"]
    Draft --> Uncond["Stage 1: Unconditional Boundary Cleanup\n(strip explicit role/keyword terms & private\nphrases; normalize illegal roster sizes)"]
    Uncond --> Preflight["Stage 2: Read-Only Preflight Verification\n(Run all 4 Hard Rules against prepared context)"]
    Preflight -->|All 4 Rules Passed| Accepted["Accepted Clean Candidate Pool"]
    Preflight -->|Any Error Issue| Sanitize["Stage 3: Deterministic Issue-Driven Sanitizer\n(excise offending sentences/spans, fix ledger\nclaims — ZERO LLM calls)"]
    Sanitize --> ReVerify["Re-Verify Repaired Text"]
    ReVerify -->|Passed| Accepted
    ReVerify -->|Still Failed or Empty| Fallback["Content-Free Safe Fallback:\n'I will follow the public record.'"]
    Fallback --> Accepted
    Accepted --> Commit["Stage 4: StepRunner Timeline Commit\n(Promote best clean draft & extract\npublic CommitmentRecords)"]
    Commit --> Broadcast["Public Broadcast to Match Driver"]
```

### Walking Through a Caught Leak End-to-End

To see why each stage exists—especially the **read-only preflight pass** before `StepRunner` commit—let us follow an imperfect draft through the gauntlet:

1. **Modality-Isolated Drafting, Harness Confidentiality & Stage 1 (Boundary Cleanup)**: Two architectural safeguards govern the speech prompt itself before a single token is sampled:
   - **Strict Speech-Stage Modality Separation**: `persuasion_framer.md` is injected under `PERSUASION FRAMING:` **exclusively on speech stages** (alongside `strategic_playbook.md` and `CrediblePersuasionFramer`'s public-evidence brief). Discrete action-selection prompts receive `PLAYBOOK:` (`strategic_playbook.md`) only—preventing rhetorical persuasion directives from distorting voting, betting, or team-selection decisions!
   - **Fixed Harness-Scaffolding Confidentiality**: Core's immutable speech system prompt explicitly forbids quoting, citing, or referring to internal harness telemetry—such as `ConstraintSpace` posteriors, entropy scores, speculative planner scores, or group coordination role tags—so the speaker sounds like an authentic participant rather than leaking its own cognitive scaffolding.

   Under these guards, the LLM generates $N$ candidate drafts (Candidate 0 deterministically at $T = 0.0$, additional candidates at $T = 0.7$ for expressive variety). Suppose a draft says:
   > *"Based on Mission 1 failing with Seat 2 on the roster, we should exclude Seat 2. Also, since Night 0 showed me Seat 4 is untrustworthy, keep Seat 4 off too."*
   Stage 1 strips any explicit banned role cards or secret codewords immediately at the plugin boundary.
2. **Stage 2 (Read-Only Preflight Audit)**: Before touching the real timeline, CounterArc runs all four hard verification rules in read-only mode. Sentence 1 passes cleanly (Mission 1's failure is in `POVSpec.public()`!). Sentence 2 triggers an `error` on `DeterministicPOVLeakRule` / `ObserverInferenceProbeRule`, pinpointing the offending span referencing `"Night 0"` and unsupported secret knowledge of Seat 4.
   *(Why run preflight **before** `canonarc`'s `StepRunner`? Because in `canonarc`'s single-step sanitize mode, episode deltas are extracted from the input text during commit; pre-verifying and pre-sanitizing guarantees that `StepRunner` only ever commits and extracts commitments from already-verified text!)*
3. **Stage 3 (Deterministic Non-Neural Sanitization)**: Instead of re-prompting an LLM, the plugin's deterministic sanitizer (`AvalonDraftSanitizer` or `DecryptoDraftSanitizer`) surgically excises Sentence 2 (the offending sentence), leaving:
   > *"Based on Mission 1 failing with Seat 2 on the roster, we should exclude Seat 2."*
   The repaired string is **re-verified** against all four rules. It now passes with zero errors! (Had removing unsafe sentences emptied the entire draft—or left a residual violation—the pipeline would substitute the guaranteed content-free fallback *"I will follow the public record."*)
4. **The Evolutionary Learning Signal (`Clean_Draft_Rate`)**: Notice a clever design subtlety here! Because the sanitizer blocked the leak, the *public table* heard a completely clean, reasonable speech. Does that mean the evolutionary optimizer never notices that the agent's prompt almost leaked?
   **No!** Every time Stage 3 sanitization fires on a candidate seat, the agent increments its seat-scoped `verification_sanitizations` counter, lowering its **`Clean_Draft_Rate`** objective:

   $$\text{Clean\_Draft\_Rate} = 1 - \frac{\text{verification\_sanitizations}}{\max(1, \text{public\_speeches})}.$$

   Meanwhile, the preflight `VerificationScorecard`—complete with the exact offending span and rule code—is saved for `EpistemicCritic` (Chapter 7). Thus CounterArc enjoys **zero leaks at runtime** *and* a **dense, noise-free gradient during evolution** teaching `persuasion_framer.md` to generate clean drafts on the very first try!

---

## 4.5 Summary: Completing Part I (The Single-Turn Mind)

Take a step back and look at the complete single-turn loop we have built across Chapters 1–4:
- **Chapter 1** isolated each seat inside its own physical `canonarc.World` via `public`, `group`, and `chain` event filtering.
- **Chapter 2** turned incoming observations into parallel `public_space` and `focal_space` distributions with online $L_0/L_1/L_2$ opponent profiling.
- **Chapter 3** used shared group hashes to break simultaneous symmetry silently and two-step speculative lookahead + Pareto shielding to score moves by both public exposure and future value.
- **Chapter 4** inverted speech generation so the agent selects publicly plausible goals first, retrieves `POVSpec.public()` facts, records binding commitments, and filters every utterance through four hard verification pillars and a deterministic zero-leak sanitizer.

With a single agent now able to perceive, believe, plan, coordinate, and speak safely on any turn, we enter **Part II** of the textbook: *How do we package this cognitive machinery into a bounded, evolvable genome and improve it autonomously across generations without breaking any of the safety guarantees we just built?* We begin in **Chapter 5** with the `HarnessGenome` and its execution sandbox.

---

## Theoretical & Bibliographic Notes

- **Bayesian Persuasion & Information Design**: Emir Kamenica and Matthew Gentzkow (*"Bayesian Persuasion"*, *American Economic Review*, 2011) formalized strategic persuasion under a shared prior, showing that a sender's credibility depends on how persuasive signals update a receiver's public posterior—directly motivating `CrediblePersuasionFramer`'s prioritization of $p_{\text{pub}}(g)$.
- **Speech Acts, Commitments & Gricean Pragmatics**: John Searle (*Speech Acts*, 1969) and Robert Brandom (*Making It Explicit*, 1994) modeled assertion and promising as undertaking public normative commitments tracked across dialogue; H. Paul Grice (*"Logic and Conversation"*, 1975) explained how listeners infer unspoken presuppositions (conversational implicatures)—precisely the pragmatic leak channel guarded by `ObserverInferenceProbeRule`.

---

## Exercises

1. **Conceptual (Reversed Lexicographic Priority)**: Suppose you swapped the tuple order in `CrediblePersuasionFramer.select_goal` from `(undominated, public_plausibility, focal_utility)` to `(undominated, focal_utility, public_plausibility)`. Trace what happens to Merlin on Round 1 of a 5-player Avalon game (before any quest has failed) when Merlin speaks first. Which goal wins under the swapped ordering, and how does that interact with `ObserverInferenceProbeRule` and the Assassin's beliefs?
2. **Design (Why Deterministic Sanitization Over Neural Rewrite Loops)**: List *three* distinct engineering or game-theoretic problems that arise if Stage 3 replaced `AvalonDraftSanitizer` with an unbounded *"Ask the LLM to fix the verification error"* loop during a 50-match PSRO evolutionary run.
3. **Analytical (Clean Draft Rate vs. Runtime Safety)**: Candidate Genome $\mathcal{G}_A$ produces clean speeches on the first try $95\%$ of the time (`Clean_Draft_Rate = 0.95`). Candidate Genome $\mathcal{G}_B$ constantly blurts out private Night-0 secrets, triggering Stage 3 fallback (`"I will follow the public record."`) on $80\%$ of its speeches (`Clean_Draft_Rate = 0.20`). Both genomes commit **zero** public leaks to the match transcript! Explain *both* why $\mathcal{G}_B$ loses persuasiveness inside matches *and* how the five-objective Pareto vector + `EpistemicCritic` separate $\mathcal{G}_A$ from $\mathcal{G}_B$ during evolution.

---

## Implementation Pointers

- Intent-first credible persuasion framing, lexicographic goal selection, and commitment recording: [`src/counterarc/runtime/persuasion.py`](../../src/counterarc/runtime/persuasion.py)
- Verified speech pipeline, read-only preflight audit, and deterministic sanitization loop: [`src/counterarc/runtime/agent.py`](../../src/counterarc/runtime/agent.py)
- Domain-specific deterministic sanitizers: [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py) and [`src/counterarc/plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py)
- Zero-leak verification and modality-isolation test suites: [`tests/test_harness_modality.py`](../../tests/test_harness_modality.py), [`tests/test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py), and [`tests/test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py)

---

**Previous**: [Chapter 3 — Common-Knowledge Coordination and Speculative Two-Step Signaling](ch03_coordination_and_signaling.md) | **Next**: [Chapter 5 — Bounded Evolvable Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md)
