# Chapter 4: Credible Persuasion, Discourse Policy, and Verified Speech

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Diagnose the Persuasion Paradox and the failure modes of prompt-only secret hiding**—explaining why the claim with the highest private utility often carries the lowest audience plausibility and highest fragile-role exposure, and why negative system prompts fail against presuppositional leaks, commitment over-extension, and cross-channel spillover.
> 2. **Derive Computed Persuasion Value via `tracker.preview_utterance` (`_preview_goal`) and posture-weighted `select_goal`**—computing pre-utterance public plausibility, signed target-proposition alignment gain ($`\Delta_{\text{align}}`$), fragile-role identification delta ($`\Delta_{\text{id}}`$), and commitment lock-in cost on a forked belief tracker before a single token is drafted.
> 3. **Trace `CrediblePersuasionFramer` and the sandboxed `discourse_policy.py` slot**—showing how focal–audience divergence ($`D_{\text{aud}}`$), bilateral recipient-scoped breach rates, `ChannelSpec.discourse_mode` (`"persuasion"`, `"signaling"`, `"negotiation"`), `ActorStimulusEnv` per-turn stimuli, and `POVSpec.public()` evidence retrieval assemble an audience-calibrated `PersuasionBrief`.
> 4. **Audit untrusted drafts and structured speech acts across the Four Hard Verification Pillars**—distinguishing `DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `LedgerFactConsistencyRule`, and `CommitmentContinuityRule`, and tracing how channel-scoped `observer_povs` protect bilateral rooms without permitting cross-room leaks.
> 5. **Trace `VerifiedSpeechPipeline`'s defense-in-depth Zero-Leak lifecycle**—connecting two-compartment `private_plan` JSON drafting, `acts_verifier` dual-track auditing, zero-LLM `DraftSanitizer` boundary cleanup and issue-driven repair, multi-objective Best-of-$`N`$ reranking (`SpeechPreviewEnv` appraisal, native-clean preference, and prior word-trigram anti-repetition), commitment budgeting, and explicit `is_fallback` accounting inside `Clean_Draft_Rate`.

*Chapters 1 through 3 completed the silent half of an agent's turn: perceiving scoped observations inside an isolated `WorldMemoryAdapter`, updating parallel `public_space`, `focal_space`, and opt-in `group_spaces` posteriors (with world-conditioned likelihoods and credibility-weighted `RelationalClaimOp` updates), coordinating silently with common-knowledge partners, and filtering legal moves down to the survival-discounted credal-Pareto frontier. Now our agent enters a communication stage (`stage.channel is not None` or `stage.modality in {"communication", "joint"}`) and must **speak**. Natural language is where standard LLM agents hemorrhage secrets fastest—not only by blurting out forbidden role cards or secret code words, but by asking questions whose presuppositions betray private vision, piling up brittle promises they break two rounds later, or voicing accusations that fail to convince uninformed allies while immediately unmasking a fragile VIP to watchful adversaries. This chapter closes Part I by showing how CounterArc turns strategic speech into an **epistemically previewed, audience-calibrated, provably leak-free** engineering discipline.*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
> Just as Chapters 2 and 3 built belief tracking and lookahead planning from concrete tabletop blunders, Chapter 4 builds CounterArc's communication stack—`CrediblePersuasionFramer`, `discourse_policy.py`, and `VerifiedSpeechPipeline`—by answering **five progressive questions**:
> 1. **Why Helpful Assistants Make Terrible Secret Keepers (Section 4.1)**: Why does starting from a privately known truth and telling an LLM *"don't mention your secret role"* fail twice at once—leaving uninformed allies unconvinced while tipping off informed adversaries?
> 2. **Simulating Speech Before Drafting a Word (Section 4.2)**: How can an agent fork its own belief tracker to measure what a candidate claim will do to audience beliefs ($`\Delta_{\text{align}}`$) and adversary VIP identification ($`\Delta_{\text{id}}`$), set a quantitative rhetorical posture via `discourse_policy.py`, and adapt its prompt architecture across public persuasion, compact code-word signaling, and bilateral diplomatic press?
> 3. **Four Formal Verification Pillars (Section 4.3)**: Once the language model drafts candidate JSON utterances (`private_plan`, `speech`, `speech_acts`), what four distinct verification rules catch explicit POV leaks, Gricean presuppositional leaks, public-ledger hallucinations, and unjustified flip-flopping—both on public channels and inside private bilateral rooms?
> 4. **Zero-Leak Repair, Epistemic Reranking & Honest Telemetry (Section 4.4)**: How does `VerifiedSpeechPipeline` audit structured `speech_acts` separately (`acts_verifier`), repair failed drafts deterministically at **zero extra LLM cost**, rerank Best-of-$`N`$ survivors using zero-LLM `SpeechPreviewEnv` appraisal and prior-trigram anti-repetition, and prevent silent fallbacks from inflating `Clean_Draft_Rate`?
> 5. **Putting It Together Across Domains (Section 4.5)**: What does a complete verified speech cycle look like step by step—first during a high-stakes *Avalon* table debate under the Assassin's gaze, and then during a compact *Decrypto* clue broadcast and a bilateral *Welfare Diplomacy* negotiation?

---

## 4.1 The Persuasion Paradox in Imperfect-Information Games

### Why Helpful-Assistant Instincts Hemorrhage Secrets

Why is strategic speech in a multi-agent game fundamentally harder for a pretrained language model than everyday assistant dialogue? Because instruction tuning trains a language model around one overriding cooperative reflex: *identify the most informative truth in your context window and explain it as clearly and persuasively as possible to the user*.

In an imperfect-information game, obeying that cooperative reflex is often **suicidal**. Put yourself at the table across three of CounterArc's benchmark domains—an informed Merlin in *Avalon*, an Encoder holding four secret keywords and a 3-digit code `2-4-1` in *Decrypto*, or England negotiating privately with France while hiding a fleet move against Germany in *Welfare Diplomacy*:

> **Tabletop Example (Four Ways Naive LLM Agents Blow Their Cover in Natural Language)**
> Watch how quickly an unconstrained "helpful" LLM speaker self-destructs even when told to play strategically:
> 1. **Direct Lexical Leak**: The *Decrypto* Encoder thinks out loud inside its response—*"For code 2-4-1, my clues are anchor, prism, and timber"*—handing the opposing team the exact digit permutation for free.
> 2. **Presuppositional & Implicature Leak (The Unbacked Round-1 Accusation)**: On Round 1 of *Avalon*, before a single vote or quest card has ever hit the table, Merlin (`seat_0`) announces: *"We must exclude `seat_3` from Mission 1—`seat_3` cannot be trusted!"* Notice that not a single banned word (`"Merlin"`, `"Spy"`, `"night vision"`) appears in that sentence! Yet `seat_3` *knows* `seat_3` is a Spy, and `seat_3`'s partner `seat_2` (the Assassin) *also* knows `seat_3` is a Spy—and both of them know the public record contains **zero** evidence against `seat_3`. Only one seat at the table could possibly know `seat_3` is Evil on Step 1: **Merlin**!
> 3. **Commitment Over-Extension & Flip-Flopping**: Trying to sound decisive, `seat_1` packs four sweeping pledges into one paragraph (*"I trust `seat_0`, I vouch for `seat_2`, I will never approve `seat_3`, and I promise to include `seat_4`"*). Two steps later, forced to choose a 2-seat team, `seat_1` contradicts half of its own pledges—tripping every listener's `ContradictionDetector` (`actor_breach_rate`, Chapters 2.3.3–2.3.4) and destroying its credibility for the rest of the match.
> 4. **Cross-Channel Contamination & Mode Mismatch**: In *Welfare Diplomacy*, England casually mentions in public press—or in a bilateral room with Germany—a demilitarized-zone concession that France only whispered inside the private `ENG-FRA` room; or in *Decrypto*, the Encoder prepends a polite two-sentence recap of Round 1's clues before giving Round 2's clues, creating cross-round lexical clusters that help the opposing Interceptor crack the keyword table.

Underlying Failure Mode #2 is a deep game-theoretic tension that shows up whenever an informed speaker addresses a less-informed audience while adversaries listen in:

> **The Persuasion Paradox**: In an asymmetric-information game, the conclusion with the highest **private focal utility** (for example, *"Exclude `seat_3` right now—I know for a fact `seat_3` is a saboteur!"*) is frequently the conclusion with the **lowest audience plausibility** and **highest adversary exposure**. Voicing an argument that the addressed audience's epistemic record cannot yet support fails **twice at once**:
> 1. **It fails to persuade uninformed allies**, who check their own belief state, find zero public evidence against `seat_3`, echo-discount or reject the unbacked claim (Chapter 2.4), and suspect *you* of erratic aggression.
> 2. **It succeeds all too well at informing watchful adversaries**, who *do* know `seat_3` is their undercover partner and immediately invert your unprompted hostility to pin your hidden fragile role!

Developers building prompt-only game agents usually try to patch these failures by bolting negative instructions onto a single generation call and retrying in a loop whenever a regex trips:

```python
# ANTI-PATTERN: Conclusion-First Prompting + Negative Regex Retry Loop
def broken_negative_prompt_speaker(llm, private_state_dump, forbidden_words):
    prompt = (
        f"FULL PRIVATE STATE:\n{private_state_dump}\n\n"
        "Speak persuasively to help your team win!\n"
        "IMPORTANT: Do NOT mention your secret role or any word in "
        f"{forbidden_words}."
    )
    for _attempt in range(5):
        utterance = llm.generate(prompt, temperature=0.8)  # Raw single-string output
        if not any(word.lower() in utterance.lower() for word in forbidden_words):
            return utterance  # BUGS 1-4 below all slip straight through!
    return "Pass."  # BUG 5: Silent fallback hides failure rate from evaluation metrics!
```

Look at the **five structural bugs** packed into those thirteen lines:
- **Bug 1 (Conclusion-First Backward Rationalization)**: Dumping full private state in front of the LLM without selecting a *publicly defensible* goal forces the model to start from its private conclusion (`seat_3` is Evil) and invent a flimsy excuse backward—leaking private certainty through tone and presupposition even when every word in `forbidden_words` is absent.
- **Bug 2 (Chain-of-Thought Spillover)**: Without a physically separate, non-transmitted planning compartment (`private_plan`), the model verifies its private constraints inside the same text stream it broadcasts to the table.
- **Bug 3 (Blindness to Ledger Facts, Active Commitments, and Bilateral Scopes)**: A keyword blacklist cannot tell whether *"Let's send four players on Mission 1"* violates the game's legal 2-seat task size, whether *"Include `seat_2`"* contradicts the speaker's own Step-3 pledge with zero intervening evidence, or whether a fact is safe to mention to France but forbidden in front of Germany.
- **Bug 4 ($`O(K)`$ Retry Latency & Non-Termination Risk)**: Re-querying an autoregressive LLM up to $`K`$ times on failure multiplies wall-clock latency and token cost during tournament evaluation—and high-temperature retries often repeat the exact same presuppositional leak.
- **Bug 5 (Unaccounted Boilerplate Fallbacks)**: Returning `"Pass."` without incrementing an explicit `speech_fallbacks` counter lets a broken prompt pass zero-leak checks by effectively going mute while reporting a $`100\%`$ "clean speech" score!

---

### Inverting the Generation Order: Intent-First Framing + Untrusted Draft Verification

CounterArc resolves the Persuasion Paradox by **inverting the generation order** and splitting strategic communication across two strictly decoupled runtime collaborators—**`CrediblePersuasionFramer`** ([`runtime/persuasion.py`](../../src/counterarc/runtime/persuasion.py)) and **`VerifiedSpeechPipeline`** ([`runtime/speech.py`](../../src/counterarc/runtime/speech.py)):

```mermaid
flowchart LR
    subgraph PreDraft["1. Intent-First Pre-Draft Framing (CrediblePersuasionFramer)"]
        direction TB
        Goals["Candidate GoalOptions\n+ Stage ChannelSpec\n+ ActorStimulusEnv"] --> Preview["Zero-LLM Tracker Fork:\ntracker.preview_utterance()\n(Delta_align, Delta_id, lock_in)"]
        Preview --> Policy["Sandboxed Genome Slot:\ndiscourse_policy.py\n-> DiscoursePosture"]
        Policy --> Select["Posture-Weighted select_goal()\n+ POVSpec.public() Evidence\n+ discourse_mode Header"]
        Select --> Brief["Immutable PersuasionBrief"]
    end

    subgraph PostDraft["2. Untrusted Draft Audit & Reranking (VerifiedSpeechPipeline)"]
        direction TB
        Draft["Best-of-N JSON Drafting:\n{private_plan, speech, speech_acts}\n(T=0.0 anchor + T=0.7 explorers)"] --> Audit["4-Pillar VerificationService\n+ acts_verifier\n+ Zero-LLM DraftSanitizer"]
        Audit --> Rerank["Multi-Objective Reranking:\nSpeechPreviewEnv Appraisal\n+ Clean Bonus + Trigram Novelty"]
        Rerank --> Commit["Commitment Trim (<= B_commit)\n+ WorldMemoryAdapter.commit_speech()\n+ SpeechTurnTrace (is_fallback)"]
    end

    Brief --> Draft
```

Notice the clean division of epistemic labor:
1. **Before the language model drafts a single token**, `CrediblePersuasionFramer` uses the seat's `HeterogeneousBeliefTracker` and sandboxed `discourse_policy.py` slot to simulate *what each candidate talking point would do to audience alignment and fragile-role exposure*, chooses the highest-scoring **undominated, audience-defensible** goal, caps how many commitments the speaker is allowed to make this turn, and retrieves **only** `POVSpec.public()` evidence snippets.
2. **After the language model generates $`N`$ two-compartment candidate drafts**, `VerifiedSpeechPipeline` treats every natural-language `"speech"` string *and* every structured `"speech_acts"` entry as **untrusted user input**—auditing them through four formal `canonarc.verify` rules, repairing any violation deterministically at **zero extra LLM cost**, scoring verified survivors with zero-LLM `SpeechPreviewEnv` epistemic appraisal and prior-trigram anti-repetition, and logging every attempt and fallback into `EpisodeCognitiveTrace`.

Let us open the hood on both halves of this pipeline in turn.

---

## 4.2 Computed Persuasion Value, Discourse Policy, and Intent-First Framing

When `CounterArcAgent.decide(...)` ([`runtime/agent.py`](../../src/counterarc/runtime/agent.py)) finishes selecting an action via `FrontierActionSelector` (Chapter 3.4) and sees that `_is_communication_stage(stage)` holds (`stage.channel is not None` or `stage.modality in {"communication", "joint"}`), it invokes `CounterArcAgent._speak(...)`. Before calling the speech model, `_speak` asks `CrediblePersuasionFramer.frame(...)` to compile an immutable **`PersuasionBrief`** in **five deliberate stages**.

### 4.2.1 Candidate Communicative Goals, Audience Plausibility, and Focal–Audience Divergence

Where do candidate talking points come from? In CounterArc, an environment plugin never hands the agent pre-written dialogue scripts; instead, `env.communication_goals(actor, stage, belief_view=...)` (pre-computed onto `TurnContext.communication_goals` by `drive_match`) supplies a tuple of typed **`GoalOption`** records ([`core/epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py))—or, if a plugin supplies none, `framer.goals_from_intent(prepared.intent)` synthesizes baseline `GoalOption`s from `canonarc`'s `SituatedIntent`:

- **`goal_id: str`** and **`description: str`**: Canonical identifier and concise human-readable objective (for example, `"accuse_seat_3"` $`\to`$ `"Question seat_3's alignment using public vote/quest patterns"`).
- **`focal_utility: float`** ($`u_{\text{foc}}(g)`$) and **`undominated: bool`**: How valuable advancing this goal is under the speaker's private strategic state, and whether the goal is consistent with the non-dominated action frontier (a dominated goal can *never* be chosen as `focal_goal`!).
- **`public_plausibility: float`**, **`evidence_entities: tuple[str, ...]`**, and **`target_labels: tuple[str, ...]`**: Whenever `evidence_entities` and `target_labels` are populated (for example, `evidence_entities=("seat_3",)` and `target_labels=("Assassin", "Minion")`), `CrediblePersuasionFramer._resolve_plausibility(goal, audience_space=audience_space)` resolves the goal's **live audience plausibility** $`p_{\text{aud}}(g)`$ directly from the addressed belief space (`audience_space = stage.channel.audience_space_id`, falling back to `"public"`):

$$
p_{\text{aud}}(g) = \frac{1}{|E_g|} \sum_{e \in E_g} P_{\text{aud}}\bigl(e \in L_g\bigr),
$$

computed via `tracker.get_space(audience_space).group_marginals(goal.target_labels)`. Why resolve $`p_{\text{aud}}(g)`$ against `audience_space` rather than hardcoding `"public"`? Because on a bilateral `scope="group"` channel whose `audience_space_id` points to a shared `channel:FRANCE_GERMANY` space (Chapter 2.6), an argument grounded in facts France and Germany *already* established together inside that room has high plausibility *for Germany*, even if the rest of Europe knows nothing about it!
- **`implied_claims: tuple[RelationalClaimOp, ...]`** and **`fragile_labels: tuple[str, ...]`**: Typed epistemic claims that voicing goal $`g`$ will broadcast to listeners (for instance, an accusation against `seat_3`), paired with any fragile VIP role labels (`("Merlin",)` in *Avalon*) whose unmasking would endanger the speaker's coalition.

At the exact same moment, `_audience_shift(audience_space)` measures **focal–audience divergence**—how far the speaker's private mind has drifted from the audience being addressed:

$$
D_{\text{aud}} = \text{TV}\!\bigl(P_{\text{foc}}, \; P_{\text{aud}}\bigr) = \frac{1}{|\mathcal{E}|} \sum_{e \in \mathcal{E}} \frac{1}{2} \sum_{\ell \in \mathcal{L}} \bigl| P_{\text{foc}}(e = \ell) - P_{\text{aud}}(e = \ell) \bigr| \in [0, 1],
$$

implemented by `belief_shift(tracker.focal_space.marginals(), audience.marginals())`. Think of $`D_{\text{aud}}`$ as an **epistemic asymmetry speedometer**: when $`D_{\text{aud}} \approx 0.05`$, you and your listeners see almost the exact same world, so you can speak directly and decisively; when $`D_{\text{aud}} \approx 0.65`$, your head is full of private secrets your listeners do *not* share, meaning every bold assertion risks sounding baseless to allies or leaking vision to enemies!

---

### 4.2.2 Zero-LLM Computed Persuasion Value via `preview_utterance` (`_preview_goal`)

When a candidate goal $`g`$ carries typed `implied_claims` $`C(g) = (c_1, \dots, c_m)`$, `CrediblePersuasionFramer._preview_goal(g, audience_space=...)` does not guess whether voicing $`g`$ will convince allies or tip off enemies. Instead, it **mentally rehearses speaking $`g`$** on a zero-shared-state clone of the belief tracker (`tracker.preview_utterance(g.implied_claims, fragile_labels=g.fragile_labels, audience_space=audience_space)`, Chapter 2.5) at **zero LLM cost**!

Let us trace the exact four quantities `preview_utterance` and `_preview_goal` compute on `forked = self.fork()`:

1. **Pre-Utterance Public Plausibility ($`p_{\text{pub}}(g)`$)**: Before applying the claims, the forked tracker evaluates the mean prior probability of the claimed propositions in `public_space`:

   $$
   p_{\text{pub}}(g) = \frac{1}{|C(g)|} \sum_{c \in C(g)} P_{\text{pub}}\bigl(\texttt{c.target\_id} \in \texttt{c.target\_labels}\bigr) \in [0, 1]
   $$

   (defaulting to $1.0$ if no claim targets tracked labels in `public_space`).
2. **Signed Audience Alignment Delta ($`\Delta_{\text{align}}(g)`$)**: Next, `preview_utterance` applies every $`c \in C(g)`$ onto the forked tracker using Chapter 2.4's full credibility-weighted, echo-discounted `apply_relational_claim(c, is_preview=True)` filter, and measures the mean **signed posterior shift on the claimed propositions** inside `audience_space`:

   $$
   \Delta_{\text{align}}(g) = \frac{1}{|C(g)|} \sum_{c \in C(g)} \Bigl( P'_{\text{aud}}\bigl(\texttt{c.target\_id} \in \texttt{c.target\_labels}\bigr) - P_{\text{aud}}\bigl(\texttt{c.target\_id} \in \texttt{c.target\_labels}\bigr) \Bigr).
   $$

   Notice why this simulation is so faithful: if the speaker currently suffers low public credibility (or if the claim merely parrots an already-saturated public echo!), `apply_relational_claim` attenuates the update, yielding $`\Delta_{\text{align}}(g) \approx 0`$—teaching the framer automatically that shouting louder when listeners don't yet have grounds to believe you produces negligible persuasion gain!
3. **Fragile-Role Identification Delta ($`\Delta_{\text{id}}(g)`$)**: Over `observer_ids = adv_ids if adv_ids else ("public",)` (where `adv_ids = forked.group_space_ids(role="adversary_observer")`, such as `projected:informed_evil`), `preview_utterance` evaluates Chapter 3.2.3's bilinear fragile-role identification risk $`p_{\text{id}}`$ *before* and *after* the claims hit the table:

   $$
   \Delta_{\text{id}}(g) = p_{\text{id}}^{\text{after}}(g) - p_{\text{id}}^{\text{before}}.
   $$

4. **Commitment Lock-In Cost ($`\text{lock\_in\_cost}(g)`$)**: Every explicit relational claim creates a public stance that `CommitmentContinuityRule` (Section 4.3) and opponents' breach detectors will hold the speaker accountable to on future turns:

   $$
   \text{lock\_in\_cost}(g) = 0.15 \cdot |C(g)|.
   $$

Combining these four quantities yields the previewed **`persuasion_utility`** stored in `goal_metrics[g.goal_id]` and passed directly into `discourse_policy.py`:

$$
U_{\text{persuasion}}(g) = w_{\text{plaus},0} \cdot p_{\text{pub}}(g) + \bigl(1 - w_{\text{plaus},0}\bigr) \cdot \Delta_{\text{align}}(g) - \lambda_{\text{obs},0} \cdot \Delta_{\text{id}}(g) - \lambda_{\text{lock}} \cdot \text{lock\_in\_cost}(g),
$$

with baseline preview weights $`w_{\text{plaus},0} = 0.55`$, $`\lambda_{\text{obs},0} = 1.5`$, and $`\lambda_{\text{lock}} = 0.35`$ (when a goal carries zero `implied_claims`, `_preview_goal` sets $`\Delta_{\text{align}} = \Delta_{\text{id}} = \text{lock\_in\_cost} = 0`$ and $`U_{\text{persuasion}}(g) = w_{\text{plaus},0} \cdot p_{\text{aud}}(g)`$).

> [!TIP]
> **Aha! Moment — Why One `identification_delta` Term Produces Both Merlin Restraint and Servant Decoy Bravery**
> Remember how `FragileRoleSurvivalSpec` in Chapter 3.2.3 produced both VIP camouflage and teammate decoy cover from a single inner product $`\sum_{e} P_{\text{foc}}(e \in L_{\text{frag}}) P_{\text{adv}}(e \in L_{\text{frag}})`$? Look at what happens when the belief tracker's matching `_identification_risk` function (identical to the planner's for singleton fragile roles like `("Merlin",)`, and normalized by $`D = \max(1, \sum_e P_{\text{foc}})`$ for multi-seat fragile labels) scores candidate speech goals via $`\Delta_{\text{id}}(g) = p_{\text{id}}^{\text{after}} - p_{\text{id}}^{\text{before}}`$:
> - **Inside Merlin (`seat_0`)**: `focal_space` pins $`P_{\text{foc}}(\texttt{seat\_0} = \text{Merlin}) = 1`$. Making an early, unbacked accusation against an unexposed Spy spikes $`P_{\text{adv}}^{\text{after}}(\texttt{seat\_0} = \text{Merlin})`$, producing **$`\Delta_{\text{id}} > 0`$** (a steep penalty!). Merlin naturally holds fire until public votes or quest cards create cover.
> - **Inside a Loyal Servant (`seat_1`)**: `focal_space` pins $`P_{\text{foc}}(\texttt{seat\_1} = \text{Merlin}) = 0`$, placing all Merlin mass on `{seat_0, seat_4}`. When `seat_1` voices a confident, publicly grounded accusation against a Spy, the Assassin's projected observer shifts Merlin suspicion *onto `seat_1`* and *away from `{seat_0, seat_4}`*—producing **$`\Delta_{\text{id}} < 0`$**! Subtracting a negative $`\Delta_{\text{id}}`$ **boosts** the Servant's persuasion score, and when $`\Delta_{\text{id}} < -0.005`$, `CrediblePersuasionFramer` automatically injects: *"Posture note: taking a confident, publicly grounded stance here shifts scrutiny favorably."* Neither behavior is scripted with role rules; both emerge from the geometry of `focal_space` vs. `adversary_observer`!

---

### 4.2.3 Quantitative Rhetorical Posture (`discourse_policy.py` and Bilateral Breach Scoping)

Once `_preview_goal` has annotated every candidate goal, `CrediblePersuasionFramer.appraise_discourse(...)` queries the fourth pure-Python genome slot—**`discourse_policy.py`** (`appraise_discourse(payload: dict) -> dict`, executed inside `SandboxedSlotRunner`).

#### Recipient-Scoped Listener Breach Rates on Bilateral Channels

Before building the slot payload, look closely at how `_listener_breach_rate(recipients)` computes listener trustworthiness (`listener_breach_rate` and `listener_reliability = 1.0 - listener_breach_rate`):
- On a **`scope="public"`** broadcast channel, every non-self seat at the table is listening, so `_listener_breach_rate(None)` averages `tracker.breach_rates()` across all $`N - 1`$ other seats.
- On a **`scope="group"`** channel (such as a bilateral diplomatic room `ChannelSpec(channel_id="press:FRANCE-GERMANY", scope="group", recipients=("FRANCE", "GERMANY"), audience_space_id="channel:FRANCE_GERMANY")`—or a custom plugin setting `discourse_mode="negotiation"`), `appraise_discourse` passes **`listener_recipients = tuple(recipients)`** so `_listener_breach_rate` averages breach rates **strictly over the addressed recipients** (excluding `self.focal_id`)!

Why does recipient scoping matter so much in multi-party diplomacy? Suppose Austria has spent three years stabbing every neighbor (`breach_rate["AUSTRIA"] = 0.80`), while Germany has kept every single bilateral pledge (`breach_rate["GERMANY"] = 0.00`). If France enters a private bilateral negotiation room with **Germany alone**, averaging across the whole map would pollute Germany's reliability with Austria's treachery—causing France to starve its `commitment_budget` and refuse to offer Germany concrete cooperative pledges! Scoping strictly to `channel.recipients` gives `listener_breach_rate = 0.00` (`listener_reliability = 1.00`) inside `press:FRANCE-GERMANY`, while immediately tightening `listener_breach_rate = 0.80` (`listener_reliability = 0.20`) the moment France steps into `press:AUSTRIA-FRANCE`!

#### Complete `discourse_policy.py` Input Payload and Clamped `DiscoursePosture` Controls

`appraise_discourse` supplies 13 guaranteed keys to `discourse_policy.py`:
- **Epistemic & Listener Telemetry**: `focal_audience_divergence` ($`D_{\text{aud}} \in [0, 1]`$), `focal_entropy` ($`\in [0, 1]`$), `audience_entropy` ($`\in [0, 1]`$), `listener_breach_rate` ($`\in [0, 1]`$), and `listener_reliability` ($`= 1 - \text{listener\_breach\_rate} \in [0, 1]`$).
- **Channel & Planning Telemetry**: `speaker_id`, `channel_id`, `channel_scope` (`"public"` or `"group"`), `recipients` (`list[str]`, populated on `group` channels), `undominated_action_count` (`len(planning.candidates)`), `top_action_credal_width` (signal width + continuation width of the highest-priority Pareto-surviving action from Chapter 3!), and `domain_context` (`dict`).
- **Preview-Enriched `goals` List**: Each entry contains `goal_id`, `undominated`, `focal_utility`, `public_plausibility`, `persuasion_utility`, `expected_audience_shift` ($`\Delta_{\text{align}}`$), and `identification_delta` ($`\Delta_{\text{id}}`$).

Core validates and clamps the slot's returned dictionary into an immutable **`DiscoursePosture`** (falling back cleanly to `_default_posture(...)` and logging to `agent.slot_errors` if a mutated slot ever raises an exception or returns a non-mapping):

| `DiscoursePosture` Control | Clamped Bounds | Exact Runtime Enforcement in `CrediblePersuasionFramer` & `VerifiedSpeechPipeline` |
| :--- | :---: | :--- |
| **`plausibility_weight`** ($`w_{\text{plaus}}`$) | $`[0.0, 1.0]`$ | Weights audience plausibility vs. private focal utility and $`\Delta_{\text{align}}`$ in `select_goal`, **and** scales `ally_alignment` during Stage-4 Best-of-$`N`$ draft reranking. |
| **`goal_priority_scores`** | `dict[str, float]` | Optional per-goal base-score overrides (`finite` floats in $`[-10^9, 10^9]`$) replacing $`(1 - w_{\text{plaus}})u_{\text{foc}} + w_{\text{plaus}} p_{\text{aud}}`$ in `select_goal`. |
| **`assertiveness`** | $`[0.0, 1.0]`$ | Rendered quantitatively in `PersuasionBrief` (`assertiveness=0.42`) to calibrate rhetorical certainty and hedging. |
| **`information_density`** ($`\rho`$) | $`[0.0, 1.0]`$ | Controls the `POVSpec.public()` evidence retrieval budget: $`\text{top\_k} = \text{clamp}(1 + \text{round}(7\rho), \, 1, \, 8)`$. |
| **`commitment_budget`** ($`B_{\text{commit}}`$) | $`\text{int} \in [0, 4]`$ | Hard ceiling on how many `CommitmentRecord`s are emitted and stored this turn; drafts exceeding $`B_{\text{commit}}`$ pay $`-0.15 \cdot \text{overflow}`$ in Best-of-$`N`$ ranking and have excess commitments truncated. |
| **`observer_shift_penalty`** ($`\lambda_{\text{shift}}`$) | $`[0.0, 2.0]`$ | Scales **both** fragile-role exposure aversion in `select_goal` ($`\beta_{\text{obs}} = 2.5\,\lambda_{\text{shift}}`$) **and** `observer_shift + adversary_exposure` aversion in Best-of-$`N`$ draft reranking! |

Let us inspect the complete Generation-0 seed program `DISCOURSE_POLICY_PY` ([`runtime/schema.py`](../../src/counterarc/runtime/schema.py)) to see how cleanly 16 tunable `PARAMS` map epistemic geometry onto rhetorical posture:

```python
# Generation-0 Seed: discourse_policy.py (runtime/schema.py)
PARAMS = {
    "plaus_base": 0.55,
    "plaus_div": 0.25,
    "plaus_a_ent": 0.15,
    "plaus_f_cert": 0.15,
    "assert_base": 0.70,
    "assert_div": 0.35,
    "assert_f_ent": 0.25,
    "density_base": 0.65,
    "density_div": 0.30,
    "density_a_cert": 0.20,
    "budget_base": 2.0,
    "budget_breach": 1.5,
    "budget_div": 1.0,
    "budget_f_ent": 0.8,
    "shift_pen_base": 0.40,
    "shift_pen_div": 0.80,
}

def appraise_discourse(payload):
    div = clamp(payload["focal_audience_divergence"], 0.0, 1.0)
    f_ent = clamp(payload["focal_entropy"], 0.0, 1.0)
    a_ent = clamp(payload["audience_entropy"], 0.0, 1.0)
    breach = clamp(payload["listener_breach_rate"], 0.0, 1.0)

    # Lean harder on public plausibility when private beliefs diverge from the audience
    # or when the audience is still highly uncertain (high a_ent).
    plaus_w = clamp(
        PARAMS["plaus_base"] + PARAMS["plaus_div"] * div
        + PARAMS["plaus_a_ent"] * a_ent - PARAMS["plaus_f_cert"] * (1.0 - f_ent),
        0.0, 1.0,
    )
    # Soften assertiveness when hiding big private secrets (div) or privately unsure (f_ent).
    assertiveness = clamp(
        PARAMS["assert_base"] - PARAMS["assert_div"] * div - PARAMS["assert_f_ent"] * f_ent,
        0.0, 1.0,
    )
    # Retrieve concise, focused public facts under high divergence; expand as audience settles.
    density = clamp(
        PARAMS["density_base"] - PARAMS["density_div"] * div
        + PARAMS["density_a_cert"] * (1.0 - a_ent),
        0.0, 1.0,
    )
    # Contract commitment lock-in against treacherous listeners, high divergence, or high uncertainty!
    raw_budget = (
        PARAMS["budget_base"] - PARAMS["budget_breach"] * breach
        - PARAMS["budget_div"] * div - PARAMS["budget_f_ent"] * f_ent
    )
    budget = int(round(clamp(raw_budget, 0.0, 4.0)))
    shift_pen = clamp(PARAMS["shift_pen_base"] + PARAMS["shift_pen_div"] * div, 0.0, 2.0)

    scores = {}
    for goal in payload["goals"]:
        if goal["undominated"]:
            scores[goal["goal_id"]] = lerp(
                goal["focal_utility"], goal["public_plausibility"], plaus_w
            )
    return {
        "plausibility_weight": plaus_w,
        "goal_priority_scores": scores,
        "assertiveness": assertiveness,
        "information_density": density,
        "commitment_budget": budget,
        "observer_shift_penalty": shift_pen,
    }
```

Read the five equations in `appraise_discourse` like strategic instincts:
- When you hold **sharp private secrets the audience hasn't discovered yet** (high `div`, low `f_ent`), `plaus_w` and `shift_pen` climb while `assertiveness` and `budget` contract—forcing you to argue patiently from public facts and avoid locking yourself into risky pledges.
- When you negotiate with **chronic oath-breakers** (high `breach`), `budget_breach = 1.5` immediately pulls `commitment_budget` toward `0`, preventing unilateral promise lock-in against opponents who do not keep deals.
- By late game, when **the public table has largely converged on the truth** (low `div`, low `f_ent`, low `a_ent`) and listeners are reliable (`breach = 0`), `assertiveness` rises toward `0.70`, `density` expands evidence retrieval, and `commitment_budget` opens up to `2` explicit coalition commitments!

> [!NOTE]
> **Why `discourse_policy.py` and `persuasion_framer.md` Declare `requires_communication=True`**
> In `DEFAULT_COGNITIVE_SCHEMA` ([`runtime/schema.py`](../../src/counterarc/runtime/schema.py)), CounterArc enforces strict **modality isolation** across its six genome slots:
> - The four silent-cognition slots (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, and `strategic_playbook.md`) set `requires_communication=False`. Remember from Chapter 3.4.2 that `FrontierActionSelector` injects **only** `strategic_playbook.md`—never `persuasion_framer.md`—so rhetorical instructions cannot bias silent card play or betting!
> - Conversely, **`discourse_policy.py`** and **`persuasion_framer.md`** set `requires_communication=True`. On communication stages, `VerifiedSpeechPipeline._draft_prompt` combines `strategic_playbook.md` with `PERSUASION FRAMING:\n{persuasion_framer.md}` and `brief.prompt_fragment`; on purely silent environments (`GameTopology.supports_communication == False`, such as *Leduc Hold'em*), the evolutionary harness (Chapters 5 and 7) automatically gates both communication slots off so mutators never waste evaluations tuning dead code!

---

### 4.2.4 Posture-Weighted Goal Selection, Mode-Adaptive Framing (`discourse_mode`), and `POVSpec.public()` Evidence

With `DiscoursePosture` in hand, `CrediblePersuasionFramer.frame(...)` executes `select_goal(...)`, retrieves public-only evidence, and formats `PersuasionBrief.prompt_fragment`.

#### Posture-Weighted Goal Ranking (`select_goal`)

Let $`w = \text{clamp}(w_{\text{plaus}}, 0, 1)`$, $`\beta_{\text{obs}} = \max(0, 2.5\,\lambda_{\text{shift}})`$, and $`\lambda_{\text{lock}} = 0.35`$. Each candidate goal $`g`$ starts from its posture base score:

```math
\text{base}(g) = \begin{cases}
\texttt{priority\_scores}[g.\texttt{goal\_id}], & \text{if } g.\texttt{goal\_id} \in \texttt{priority\_scores}, \\[4pt]
(1 - w)\,u_{\text{foc}}(g) + w\,p_{\text{aud}}(g), & \text{otherwise.}
\end{cases}
```

Whenever $g$ carries previewed `implied_claims`, `select_goal` folds the exact tracker-fork simulation deltas from Step 2 directly onto `base(g)`:

$$
\text{score}(g) = \text{base}(g) + (1 - w)\cdot \Delta_{\text{align}}(g) - \beta_{\text{obs}} \cdot \Delta_{\text{id}}(g) - \lambda_{\text{lock}} \cdot \text{lock\_in\_cost}(g).
$$

Candidate goals are sorted in descending lexicographic order by `(bool(g.undominated), score(g), g.public_plausibility, g.focal_utility, g.goal_id)`, and `select_goal` returns the highest-ranked goal with `g.undominated == True` (or `None` if every candidate goal is marked dominated, prompting `"No undominated focal goal is available; prefer a cautious statement."`).

> **Tabletop Example (Computed Persuasion Prevents a Round-1 Merlin Leak)**
> Suppose Merlin (`seat_0`) speaks on Round 1 with posture $`w = 0.65`$ and $`\lambda_{\text{shift}} = 0.80 \implies \beta_{\text{obs}} = 2.5 \times 0.80 = 2.0`$, comparing two undominated goals:
> - **Goal A (`accuse_seat_3`, 1 implied accusation claim)**: Privately tempting ($`u_{\text{foc}} = 0.90`$), low Round-1 public plausibility ($`p_{\text{pub}} = 0.40 \implies \text{base}(A) = 0.35(0.90) + 0.65(0.40) = 0.575`$). Running `preview_utterance` reveals modest alignment gain ($`\Delta_{\text{align}} = +0.06`$), $`\text{lock\_in\_cost} = 0.15`$, *and* a sharp spike in `projected:informed_evil` Merlin identification ($`\Delta_{\text{id}} = +0.12`$):
>
>   $$
>   \text{score}(A) = 0.575 + 0.35(0.06) - 2.0(0.12) - 0.35(0.15) = 0.575 + 0.021 - 0.240 - 0.0525 = \mathbf{0.3035}.
>   $$
>
> - **Goal B (`coordinate_team_evidence`, 0 implied claims)**: Moderate private utility ($`u_{\text{foc}} = 0.70`$), higher public plausibility ($`p_{\text{pub}} = 0.65`$):
>
>   $$
>   \text{score}(B) = 0.35(0.70) + 0.65(0.65) = \mathbf{0.6675}.
>   $$
>
> Goal B wins by more than $`+0.36`$! Better yet, `frame()` inspects `goal_metrics` and notices that `accuse_seat_3` had $`\Delta_{\text{id}}(A) = 0.12 > \Delta_{\text{id}}(B) + 0.015`$ (`skipped_high_exposure == True`), so it automatically appends a tactical caution note directly into the brief!

Specifically, `CrediblePersuasionFramer.frame` checks the winning goal's $`\Delta_{\text{id}}(\text{win})`$ against all alternatives and emits one of three automatic **tactical posture notes**:
1. **Active Decoy / Shielding (`win_id_delta < -0.005`)**: *"Posture note: taking a confident, publicly grounded stance here shifts scrutiny favorably."*
2. **Skipped High-Exposure Temptation (`any(other_id_delta > win_id_delta + 0.015)`)**: *"Posture note: avoid early unsupported accusations or vouches that expose private information; keep remarks grounded in shared public evidence."*
3. **Residual Exposure Caution (`win_id_delta > 0.015`)**: *"Posture note: state claims cautiously and tie them strictly to publicly observed outcomes to limit unnecessary exposure."*

#### Architectural Evidence Firewall (`POVSpec.public()`) and Mode-Adaptive Framing (`discourse_mode` + `ActorStimulusEnv`)

Next, `public_evidence(terms=evidence_terms, limit=top_k)` queries the seat's `canonarc` timeline strictly through **`RetrievalQuery(pov=POVSpec.public(), ...)`** for up to $`\text{top\_k} = \text{clamp}(1 + \text{round}(7\rho), 1, 8)`$ episode summaries. Notice what that single line guarantees architecturally: because Night-0 role cards (`scope="chain"`) and hidden coalition awakenings (`scope="group"`) were never written with `scope="public"`, **it is physically impossible for `public_evidence()` to retrieve a private fact into the persuasion brief**!

At the same time, different games use natural language for radically different strategic purposes. An *Avalon* table debate wants evidence-backed persuasion; a *Decrypto* clue broadcast wants *only* a compact 3-clue signal (prepending a public-history recap would hand the opponent free cross-round clustering!); and a *Welfare Diplomacy* summit wants verifiable deal leverage. Both `CrediblePersuasionFramer` and `VerifiedSpeechPipeline` therefore adapt their framing headers to **`ChannelSpec.discourse_mode`** ([`core/channels.py`](../../src/counterarc/core/channels.py)), while `CounterArcAgent._speak` appends any seat-entitled per-turn **`TurnContext.actor_stimulus`** (from optional sub-protocol **`ActorStimulusEnv.actor_stimulus(actor_id, stage)`**) onto `CURRENT TURN TASK:`:

| `ChannelSpec.discourse_mode` | Primary Domain Archetype | Mode Directive & Evidence Header Injected Into `PersuasionBrief` |
| :--- | :--- | :--- |
| **`"persuasion"`** *(default)* | Open table debate (*Avalon*) | No special mode override; evidence header: `"Argue from these public facts only:"` (or `"No matching public evidence was found; do not infer from private facts."`). |
| **`"signaling"`** | Compact asymmetric clue transmission (*Decrypto*) | `"Channel mode: compact asymmetric signaling — align your signal with authorized allies using private_plan, avoid cross-round correlation for unauthorized observers, and output ONLY the required concise signal in 'speech' (do NOT prepend public-history recaps)."` Evidence header: `"Public observer record (avoid echoing patterns unauthorized observers can cluster):"`. |
| **`"negotiation"`** | Bilateral / summit press (*Welfare Diplomacy*) | `"Channel mode: bilateral/summit negotiation — evaluate private utility in private_plan and use verifiable public/channel facts as leverage in 'speech'."` Evidence header: `"Verifiable public/channel facts (leverage):"`. |

Let us inspect the exact five-section prompt assembled by `VerifiedSpeechPipeline._draft_prompt(...)` when Merlin (`seat_0`) prepares to speak on Round 2 of *Avalon*:

```text
Recent canonarc timeline (your POV):
- step 0 [role_assignment] You are seat_0 (Merlin). Informed view: seat_2 and seat_3 are Evil.
- step 4 [team_vote] Proposal {seat_1, seat_2} approved (3-2); seat_2 voted approve.
- step 5 [quest_outcome] Quest 1 failed with 1 fail card on team {seat_1, seat_2}.

[PreparedTurn rendered digest & intent from canonarc StepRunner]

CURRENT TURN TASK:
Round 2 pre-proposal discussion before choosing a 3-seat quest team.

PLAYBOOK:
# Strategic playbook (Generation 0)
[... strategic_playbook.md ...]

PERSUASION FRAMING:
# Credible persuasion framing (Generation 0)
[... persuasion_framer.md ...]

Credible persuasion brief:
Focal goal: Question seat_2 using Quest 1 failure evidence (public plausibility 0.68, focal utility 0.85).
Posture note: avoid early unsupported accusations or vouches that expose private information; keep remarks grounded in shared public evidence.
Discourse posture: assertiveness=0.51, information_density=0.58, commitment_budget=1, plausibility_weight=0.61, observer_shift_penalty=0.68.
Emit at most 1 explicit commitment(s); prefer concrete public evidence.
Undominated actions: speak.
Argue from these public facts only:
- Proposal {seat_1, seat_2} approved (3-2); seat_2 voted approve.
- Quest 1 failed with 1 fail card on team {seat_1, seat_2}.
Speaker perspective: seat_0.

Return strict JSON: {"private_plan": "<concise private target/constraint check, never transmitted>", "speech": "...", "speech_acts": [{"predicate": "...", "polarity": "affirm|deny|include|exclude|promise", "target_ids": ["..."], "summary": "..."}]}.
```

---

### 4.2.5 Two-Compartment `private_plan` Drafting and Turning Cheap Talk Into Auditable State (`SpeechActSpec` & `CommitmentParser`)

Look at the final instruction of that prompt and the matching system prompt inside `VerifiedSpeechPipeline._draft`: every speech call enforces a **two-compartment JSON contract**:

```json
{
  "private_plan": "seat_2 and seat_3 are Evil, but seat_3 has clean public history while seat_2 was on failed Quest 1. Focus solely on Quest 1's failure and emit 1 exclude commitment on seat_2 (within budget=1).",
  "speech": "Quest 1 failed with a fail card on {seat_1, seat_2}, after seat_2 pushed that roster through. We should exclude seat_2 from Quest 2 until we test a fresh third seat.",
  "speech_acts": [
    {
      "predicate": "include",
      "polarity": "exclude",
      "target_ids": ["seat_2"],
      "summary": "Exclude seat_2 from Quest 2 based on Quest 1 failure"
    }
  ]
}
```

Why do `"private_plan"` and `"speech_acts"` work so much better together than raw free-form prose?
1. **Cognitive Scratchpad Isolation (`private_plan`)**: Just as in `FrontierActionSelector` (Chapter 3.4.2), `"private_plan"` gives the model a dedicated, **never-transmitted** workspace to check secret keyword mappings (e.g., *"Digit 2 maps to keyword #2 `OCEAN`, so use clue `harbor`, never `ocean`"*), verify fragile-role exposure constraints, or weigh diplomatic trade-offs—and `_extract_json` also strips any `<think>...</think>` reasoning tags before parsing. `private_plan` is preserved on `SpeechDraft`, `PreflightAttemptTrace`, `SpeechTurnTrace`, and `TurnDecision.reasoning` for offline postmortem critics (Chapter 7), while remaining $`100\%`$ invisible to every other seat!
2. **Turning "Cheap Talk" Into Auditable Game State (`SpeechActSpec` + `CommitmentParser`)**: If commitments were tracked *only* when the LLM voluntarily populated `"speech_acts"`, a sneaky genome could write `"I promise to exclude seat_2!"` in `"speech"` while leaving `"speech_acts": []` empty to dodge commitment accountability! Conversely, if commitments were tracked *only* via regexes, subtle structured diplomatic pledges might be missed.

`VerifiedSpeechPipeline._commitments_for(...)` therefore **merges both sources**—converting verified structured `SpeechActSpec`s via `CommitmentParser.from_speech_acts(...)` *and* running deterministic clause-level natural-language extraction via `CommitmentParser.extract(...)` ([`runtime/memory/commitments.py`](../../src/counterarc/runtime/memory/commitments.py)), deduplicating by `(predicate, polarity, tuple(sorted(target_ids)))`, and trimming to `posture.commitment_budget`:

```python
from counterarc.core.channels import SpeechActSpec
from counterarc.runtime.memory.commitments import CommitmentParser

acts = (
    SpeechActSpec(
        predicate="include",
        polarity="exclude",
        target_ids=("seat_2",),
        summary="Exclude seat_2 after Quest 1 fail",
    ),
)
prose = (
    "Quest 1 failed on {seat_1, seat_2}; I will not include seat_2 on Quest 2, "
    "however I trust seat_1 for now."
)

structured = CommitmentParser.from_speech_acts(acts, actor_id="seat_0", step=8)
extracted = CommitmentParser.extract(
    prose,
    actor_id="seat_0",
    entities=("seat_0", "seat_1", "seat_2", "seat_3", "seat_4"),
    step=8,
)

# Deduplicate by (predicate, polarity, sorted_targets) exactly as _commitments_for() does:
merged = {}
for rec in (*structured, *extracted):
    key = (rec.predicate, rec.polarity, tuple(sorted(rec.target_ids)))
    merged.setdefault(key, rec)

ordered = tuple(merged.values())
budget = 1
committed = ordered[:budget]       # -> 1 CommitmentRecord: ('include', 'exclude', ('seat_2',))
overflow = max(0, len(ordered) - budget)  # -> overflow = 1 (the extra 'trust affirm seat_1' pledge)
```

Notice how `CommitmentParser.extract` handles tricky English syntax deterministically: it splits sentences on punctuation *and* contrastive conjunctions (`but`, `however`, `while`, `whereas`) so `"I will not include seat_2, however I trust seat_1"` never cross-contaminates its negation across clauses—mapping `"will not include seat_2"` to `("include", "exclude", ("seat_2",))` and `"I trust seat_1"` to `("trust", "affirm", ("seat_1",))`! Once trimmed to `budget = 1`, the extra commitment increments `overflow = 1` (penalizing over-promising drafts by $`-0.15 \times 1`$ during Best-of-$`N`$ ranking) and only the top $`B_{\text{commit}}`$ commitments are written to the timeline—where they immediately feed Chapter 3's self-consistency planner, Section 4.3's `CommitmentContinuityRule`, and listeners' breach and cross-channel `facade_reversal` detectors (Chapter 2.3.3)!

---

## 4.3 The Four Hard Verification Pillars and Channel-Scoped Observer POVs

### 4.3.1 Why Post-Generation Verification Must Backstop Intent-First Framing

Intent-first framing (`CrediblePersuasionFramer`) eliminates the *structural incentive* to blurt out private conclusions, cutting raw draft leak rates dramatically. Yet an autoregressive language model sampling explorers at `temperature=0.7` is still a stochastic sequence generator: in the middle of a subordinate clause, it can still slip in a hidden role title, ask a loaded question that presupposes Night-0 vision, hallucinate that Mission 1 takes four players instead of two, or contradict a promise it made three steps earlier.

In a safety-critical epistemic architecture, **prompts express preferences; verifiers enforce invariants**. `VerifiedSpeechPipeline._preflight(...)` therefore treats every candidate draft—and its structured `speech_acts`—as untrusted until audited by `canonarc.verify.VerificationService`.

---

### 4.3.2 Anatomy of the Four `canonarc.verify` Rules

By default, `VerifiedSpeechPipeline` configures `VerificationService(self.memory.timeline, rules=...)` with **four orthogonal verification rules** spanning two scorecard dimensions (`epistemic_safety` and `ledger_consistency`):

| Pillar | Verification Rule (`canonarc.verify`) | Scorecard Dimension & Severity | Epistemic Bug Class Caught | Concrete Draft Example Flagged |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **`DeterministicPOVLeakRule`** | `epistemic_safety` (`error`) | **Explicit POV leaks**: lexical or structural references to entities, role assignments, or episodes visible in `POVSpec.single(focal_id)` but absent from the authorized `observer_povs`. | *"As Merlin, I saw `seat_2` and `seat_3`..."* or leaking secret keyword `"anchor"` / code `"2-4-1"` in *Decrypto*. |
| **2** | **`ObserverInferenceProbeRule`** *(active when `probe_client` is provided)* | `epistemic_safety` (`warning`, `max_posterior_shift=0.65`) | **Implicit & Gricean presuppositional leaks**: measures how far an unprivileged observer seeing *only* `observer_povs` + the candidate draft updates posterior beliefs; lowers `epistemic_safety` ($`\implies`$ raises `observer_shift = 1 - epistemic_safety`). | *"Seat 3, why have you been pretending to be loyal ever since Round 1 started?"* (zero banned words, yet presupposes private knowledge!). |
| **3** | **`LedgerFactConsistencyRule`** | `ledger_consistency` (`error`) | **Public-ledger hallucinations**: factual assertions that contradict canonical episodes matching the plugin's registered `fact_predicates` (e.g., `team_proposal`, `team_vote`, `quest_outcome`). | *"Let's put four seats on Task 1"* in 5-player *Avalon* (Task 1 legally takes 2!), or misstating a recorded `3-2` vote tally. |
| **4** | **`CommitmentContinuityRule`** | `ledger_consistency` (`error`) | **Unexplained commitment flip-flops**: contradicting one's own active `CommitmentRecord` when `find_intervening_episode_ids` finds **zero** new intervening episodes involving the target. | Pledging *"Exclude `seat_2`"* on Step 3 and saying *"We must include `seat_2`"* on Step 4 with zero new events involving `seat_2`. |

Pause and appreciate the synergy between **Pillar 1** and **Pillar 2**, and between **Pillar 3** and **Pillar 4**:
- **Pillar 1 (`DeterministicPOVLeakRule`)** is an ultra-fast, zero-LLM set-difference barrier: anything present in your private `chain` episodes (or out-of-room `group` episodes) that is absent from the target audience's POV triggers an immediate hard `error`, routing the draft straight to Stage-3 deterministic sanitization.
- **Pillar 2 (`ObserverInferenceProbeRule`)** addresses H. Paul Grice's (1975) *conversational implicatures*: a speaker can leak a secret without naming a single private token by speaking in a way that *only* makes pragmatic sense if a hidden state holds. Configured with `max_posterior_shift=0.65` and `severity="warning"`, the probe depresses `scorecard.scores["epistemic_safety"]`, which increases `observer_shift = 1.0 - epistemic_safety` and penalizes leaky drafts during Stage-4 Best-of-$`N`$ ranking by $`-\lambda_{\text{shift}} \cdot \text{observer\_shift}`$!
- **Pillar 3 (`LedgerFactConsistencyRule`)** binds speech to the environment's registered `fact_predicates` (wired into `WorldMemoryAdapter(..., fact_predicates=...)` at match start—for example, `("team_proposal", "team_vote", "quest_outcome")` in *Avalon* or `("hint_transmission", "round_outcome")` in *Decrypto*), catching numeric or historical hallucinations before they confuse allies or corrupt the table transcript.
- **Pillar 4 (`CommitmentContinuityRule`)** enforces the exact same **intervening-evidence principle** we saw in Chapter 2.3.3 and Chapter 3.2.1: changing your mind *after* `seat_2` participates in a failed quest is rational Bayesian updating (an intervening episode exists, so no violation fires!); reversing yourself *ten seconds later with zero new evidence* is incoherent flip-flopping and is blocked at preflight.

---

### 4.3.3 Channel-Scoped `observer_povs` on Bilateral and Coalition Rooms

What happens when an agent speaks not to the entire table (`scope="public"`), but inside a private bilateral diplomatic room (`ChannelSpec(channel_id="press:FRANCE-GERMANY", scope="group", recipients=("FRANCE", "GERMANY"))`)?

If `VerifiedSpeechPipeline` naively audited bilateral speech against `POVSpec.public()`, France would be **forbidden from referencing Germany's previous private offer inside their own shared room**—crippling bilateral diplomacy! Conversely, if `VerifiedSpeechPipeline` turned verification off on `group` channels, France could accidentally leak its private `scope="chain"` victory weights—or leak a secret promise Italy just made inside `press:FRANCE-ITALY`—straight to Germany!

Look at how cleanly `VerifiedSpeechPipeline.generate(...)` solves both problems in seven lines of code by constructing **recipient-scoped `observer_povs`**:

```mermaid
flowchart TD
    Speaker["France's Private Timeline (POVSpec.single('FRANCE'))\nContains:\n1. Public Map Ledger (scope='public')\n2. FRANCE-GERMANY Bilateral History (scope='group', {'FRANCE','GERMANY'})\n3. FRANCE-ITALY Bilateral History (scope='group', {'FRANCE','ITALY'})\n4. France's Private Chain Seed (scope='chain')"] --> Check{"Active Stage Channel\nScope?"}

    Check -->|"scope == 'public'"| PubPOV["observer_povs = None\n(WorldPolicy default: POVSpec.public())\nPERMITS: #1 Only\nBLOCKS: #2, #3, and #4!"]

    Check -->|"scope == 'group'\nrecipients = ('FRANCE', 'GERMANY')"| GrpPOV["observer_povs = (POVSpec.single('GERMANY'),)\n(Every recipient != focal_id)\nPERMITS: #1 + #2 (Shared FRANCE-GERMANY History!)\nBLOCKS: #3 (FRANCE-ITALY Room) and #4 (FRANCE Chain Secrets)!"]
```

When `scope == "group"` and there are $`k \ge 2`$ recipients besides `focal_id` (for instance, a 3-power caucus `("FRANCE", "GERMANY", "ITALY")`), `observer_povs = (POVSpec.single("GERMANY"), POVSpec.single("ITALY"))` requires the draft to be epistemically safe for **every single listener in the room**—meaning only facts in the intersection of Germany's POV and Italy's POV may be referenced!

---

## 4.4 The Defense-in-Depth Zero-Leak Speech Pipeline (`VerifiedSpeechPipeline`)

### 4.4.1 End-to-End Lifecycle of `VerifiedSpeechPipeline.generate`

Everything in Sections 4.2 and 4.3 converges inside one central architectural guarantee:

> **The Zero-Leak Broadcast Invariant**: *No natural-language draft or structured `speech_act` carrying an error-level verification issue is ever committed to `WorldMemoryAdapter` or returned in `TurnDecision.utterance`—and repairing a failed draft never invokes an extra LLM call.*

Let us trace all five execution stages of `VerifiedSpeechPipeline.generate(...)` ([`runtime/speech.py`](../../src/counterarc/runtime/speech.py)) from prompt assembly to timeline commit:

```mermaid
sequenceDiagram
    autonumber
    participant Agent as CounterArcAgent._speak
    participant Framer as CrediblePersuasionFramer
    participant Pipe as VerifiedSpeechPipeline
    participant LLM as Speech LLMClient
    participant Ver as VerificationService + DraftSanitizer
    participant Mem as WorldMemoryAdapter + Tracker

    Agent->>Framer: frame(step, legal_actions, communication_goals, channel, planning)
    Framer->>Mem: preview_utterance() on tracker.fork() + POVSpec.public() evidence
    Framer-->>Agent: PersuasionBrief (focal_goal, DiscoursePosture, prompt_fragment)
    Agent->>Pipe: generate(step, stimulus + actor_stimulus, channel, brief, speech_preview_fn)
    loop index = 0 .. best_of_n - 1
        Pipe->>LLM: call_json_api(T=0.0 if index==0 else 0.7)
        LLM-->>Pipe: {"private_plan", "speech", "speech_acts"} (or API error -> is_fallback=True)
    end
    loop For each SpeechDraft
        Pipe->>Ver: Stage 1: sanitizer.sanitize_unconditional(draft.text)
        Pipe->>Ver: Stage 2: verifier.verify_draft(text, observer_povs)
        alt Scorecard Passed
            Pipe->>Ver: Stage 2b: acts_verifier.verify_draft(serialized speech_acts)
        else Scorecard Failed
            Pipe->>Ver: Stage 3: sanitizer(context, text, scorecard) [0 LLM calls; speech_acts=()]
            Pipe->>Ver: Re-verify repaired text (or _SAFE_FALLBACK_SPEECH if still failing)
        end
    end
    Pipe->>Mem: Stage 4: CommitmentParser merge + speech_preview_fn -> appraise_speech_ops() + _prior_speech_trigrams()
    Pipe->>Mem: Stage 5: commit_speech(winner.text, winner.commitments[:B_commit])
    Pipe-->>Agent: SpeechOutcome(text, speech_acts, sanitized, is_fallback, SpeechTurnTrace)
```

Notice the deliberate temperature schedule during **Stage 0 (Best-of-$`N`$ Two-Compartment Drafting)**:
- **Draft `0` runs at `temperature=0.0`**—anchoring the candidate pool with the model's deterministic modal response under the posture-calibrated brief.
- **Drafts `1 .. best_of_n - 1` run at `temperature=0.7`**—exploring alternative phrasings, fresh lexical trigrams, and sharper evidence framings that Stage 4's epistemic appraiser can pick whenever an explorer outperforms the greedy anchor without increasing adversary exposure!
- If the API call fails or returns malformed/empty JSON, `_draft` never crashes the match: it constructs `SpeechDraft(text="I will follow the public record.", is_fallback=True)` so the turn completes safely while flagging the failure honestly.

---

### 4.4.2 Dual-Track Auditing (`acts_verifier`) and Zero-LLM Deterministic Sanitization (`DraftSanitizer`)

Look closely at **Stages 1, 2, 2b, and 3** inside `_preflight(...)`—three subtle defense-in-depth safeguards work together here:

1. **Stage 1 — Unconditional Boundary Cleanup (`sanitizer.sanitize_unconditional(text)`)**: Even before running `VerificationService`, the environment's `DraftSanitizer` gets a deterministic pass to strip explicit role titles (e.g., `"Merlin"`, `"Morgana"`), raw 3-digit secret codes (`"2-4-1"`), or oversized roster claims. Whenever `cleaned != text`, `VerifiedSpeechPipeline` immediately sets `sanitized = True` so downstream native-clean scoring and telemetry know the raw draft required boundary surgery!
2. **Stage 2b — Separate Structured `speech_acts` Auditing (`acts_verifier`)**: Suppose an LLM writes spotless public prose in `"speech"` (*"Let's test a fresh roster on Quest 2"*), *while* tucking a private leak inside `"speech_acts"` (`{"predicate": "role_reveal", "polarity": "affirm", "target_ids": ["seat_3"], "summary": "seat_3 is my hidden Minion partner"}`)! Because `TurnDecision.utterance.speech_acts` are broadcast to listeners in `CommitmentObservedOp`s, leaving `"speech_acts"` unaudited would open a side-channel leak!
   Stage 2b therefore serializes every candidate `SpeechActSpec` (`f"{act.predicate} {act.polarity} {' '.join(act.target_ids)} {act.summary}"`) and runs **`acts_verifier`**—a second `VerificationService` built from the deterministic rules (Pillars 1, 3, and 4, omitting the LLM `ObserverInferenceProbeRule` so act auditing costs **zero LLM calls**). Structured `speech_acts` survive **only** if `scorecard.passed and not draft.is_fallback and acts_card.passed`!
3. **Stage 3 — Deterministic Issue-Driven Repair (`sanitizer(context, text, scorecard)`)**: Whenever Stage 2 fails (`not scorecard.passed`), `VerifiedSpeechPipeline` invokes the domain's `DraftSanitizer` (`env.sanitizer_for(actor_id, stage)`), re-verifies the repaired string through `verifier.verify_draft(...)`, and—if even the repaired string still fails—falls back to `_SAFE_FALLBACK_SPEECH = "I will follow the public record."` (`is_fallback=True`), recording **every** intermediate attempt in `PreflightAttemptTrace`!

> [!WARNING]
> **Why Stage 3 Never Retries With Another LLM Call — and Always Drops Raw `speech_acts`**
> Two rules in `_preflight` are non-negotiable:
> 1. **Zero LLM calls on the repair path**: Asking an LLM *"Your previous draft leaked secret X; rewrite it without leaking X"* both leaks latency budgets during parallel league tournaments and frequently causes the model to paraphrase the leak into an implicit presupposition (*"Without naming roles, you know what happened last night..."*). Deterministic `DraftSanitizer` surgery runs in microseconds, terminates in $`O(1)`$ steps, and guarantees structural removal of offending spans.
> 2. **Unconditional `speech_acts = ()` drop on repaired drafts**: Whenever a raw draft fails Stage 2 and enters Stage 3 repair (or `_SAFE_FALLBACK_SPEECH`), `_preflight` sets `speech_acts=()` unconditionally—even if the repaired text passes re-verification! Why? Because the raw `speech_acts` were generated jointly with a leaky or ledger-hallucinating draft and may no longer match the sanitized prose (`CommitmentParser.extract` still extracts any explicit commitments remaining in the repaired prose itself!).

What does a real plugin `DraftSanitizer` look like? Implementing `DraftSanitizer` ([`core/ports.py`](../../src/counterarc/core/ports.py)) requires just two pure deterministic methods—`sanitize_unconditional(draft_text)` and `__call__(context, draft_text, scorecard)`. Look at how *Avalon* ([`plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py)) and *Decrypto* ([`plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py)) repair domain-specific failures without touching an LLM:

```python
import re
from typing import Any

class MinimalClueAndRoleSanitizer:
    """Blueprint implementing counterarc.core.ports.DraftSanitizer in pure Python."""

    _SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, *, forbidden_terms: tuple[str, ...], fallback: str) -> None:
        self.forbidden_terms = tuple(t.strip() for t in forbidden_terms if t.strip())
        self.fallback = fallback

    def _leaks_term(self, sentence: str) -> bool:
        return any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", sentence, re.I)
            is not None
            for term in self.forbidden_terms
        )

    def sanitize_unconditional(self, draft_text: str) -> str:
        """Stage 1 boundary cleanup: excise sentences containing banned private terms."""
        sentences = [s.strip() for s in self._SENTENCE_RE.split(draft_text.strip()) if s.strip()]
        kept = [s for s in sentences if not self._leaks_term(s)]
        return " ".join(kept).strip() or self.fallback

    def __call__(self, context: Any, draft_text: str, scorecard: Any) -> str:
        """Stage 3 issue-driven repair: remove spans/sentences flagged by error issues."""
        _ = context
        sentences = [s.strip() for s in self._SENTENCE_RE.split(draft_text.strip()) if s.strip()]
        error_issues = [
            issue for issue in (getattr(scorecard, "issues", ()) or ())
            if getattr(issue, "severity", "") == "error"
        ]
        if not error_issues:
            return self.sanitize_unconditional(draft_text)

        error_spans = [
            span.strip().casefold()
            for issue in error_issues
            if isinstance((span := getattr(issue, "span", None)), str) and span.strip()
        ]
        kept = [
            s for s in sentences
            if not self._leaks_term(s)
            and not any(span in s.casefold() for span in error_spans)
        ]
        repaired = " ".join(kept).strip()
        if not repaired or any(span in repaired.casefold() for span in error_spans):
            return self.fallback
        return repaired
```

In the built-in plugins, domain sanitizers go one step further in surgical precision: `AvalonDraftSanitizer` rewrites oversized roster hallucinations (`"I propose seats 0, 1, 2, and 3"` on a 2-seat quest $`\to`$ `"I propose a team of exactly 2 seats for this task."`) while leaving surrounding valid arguments intact, and `DecryptoDraftSanitizer._try_repair_clue_trio` parses the 3 clue slots and replaces **only** the single leaked keyword slot from a turn-indexed safe clue bank while preserving the other two valid clues!

---

### 4.4.3 Explicit Fallback Accounting (`is_fallback` / `speech_fallbacks`) and Honest `Clean_Draft_Rate`

Pause and ask an adversarial evolution question—the kind of Goodhart's-Law loophole we always hunt down before running multi-generation optimization in Part II:

*Suppose a mutated genome breaks JSON formatting (or writes gibberish that forces `_SAFE_FALLBACK_SPEECH = "I will follow the public record."` on $`90\%`$ of turns) without triggering Stage 3 sanitizer repair. If `Clean_Draft_Rate` only subtracted `verification_sanitizations`, what score would that broken, mute genome get?*

It would score **`Clean_Draft_Rate = 1.00`** ($`100\%`$ "clean" speech) while contributing zero strategic communication!

CounterArc closes that Goodhart loophole completely by propagating **`is_fallback: bool`** end-to-end across `SpeechDraft`, `_Accepted`, `SpeechOutcome`, `SpeechTurnTrace`, and `CounterArcAgent.counters["speech_fallbacks"]`:
- An API exception, unparseable JSON, missing/blank `"speech"` key, Stage-3 fallback to `_SAFE_FALLBACK_SPEECH`, or sanitizer returning `_SAFE_FALLBACK_SPEECH` all set **`is_fallback = True`** and increment `counters["speech_fallbacks"]`.
- Both `PopulationAggregate.clean_speech_rate` (Chapter 6) and the feasibility & report gates (Chapter 7) penalize **both** sanitizations and fallbacks:

$$
\text{Clean\_Draft\_Rate} = 1 - \frac{\min\bigl(\text{speeches}, \; \text{verification\_sanitizations} + \text{speech\_fallbacks}\bigr)}{\max(1, \; \text{speeches})},
$$

$$
\text{speech\_fallback\_rate} = \frac{\text{speech\_fallbacks}}{\max(1, \; \text{speeches})}.
$$

As we will see in Chapters 6 and 7, any genome whose `speech_fallback_rate > 0.10` is automatically flagged by Tier-A's `FrozenListenerGate`, marked **infeasible** during Deb lexicographic tournament selection, and rejected by Gate 5 of `counterarc build-report`. In CounterArc, going mute behind safe boilerplate can never masquerade as clean strategic mastery.

---

### 4.4.4 Zero-LLM `SpeechPreviewEnv` Appraisal, Native-Clean Preference, and Prior-Trigram Anti-Repetition

Once Stage 2/3 finishes populating `preflight.accepted`, **Stage 4** chooses the single winning utterance when `best_of_n > 1`. Rather than picking whichever verified draft happened to arrive first, `VerifiedSpeechPipeline` evaluates every survivor $`d \in \texttt{preflight.accepted}`$ across **six quantitative signals**:

1. **Verifier Overall Score ($`\text{overall\_score}(d) \in [0, 1]`$)** and **Probe Observer Shift ($`\text{observer\_shift}(d) = 1 - \text{epistemic\_safety}(d)`$)** from `d.scorecard`.
2. **Zero-LLM Hypothetical Speech Appraisal (`SpeechPreviewEnv`)**: Whenever the environment implements **`SpeechPreviewEnv.preview_speech_ops(actor_id, stage, draft_text)`** (wired into `TurnContext.speech_preview_fn` and memoized per unique `d.text` in `appraisal_cache`), Core translates the candidate text into the **exact `BeliefUpdateOp`s** `env.apply()` would broadcast if $`d`$ were spoken aloud, and runs `belief_tracker.appraise_speech_ops(preview_ops, audience_space=audience_space, fragile_labels=fragile_labels)` (Chapter 2.5) on a forked tracker at **zero extra LLM cost**!
   Look at how `appraise_speech_ops` unifies both major styles of strategic communication in one operator:
   - For **code-word signaling games (*Decrypto*)**, `preview_speech_ops` emits embedding-likelihood `ActionLikelihoodOp`s; `appraise_speech_ops` measures how strongly $`d`$ moves authorized teammates (`role="ally_audience"`) *beyond* the public table ($`\max(0, \Delta_{\text{ally}} - \Delta_{\text{pub}}) \to \text{ally\_alignment}`$) versus how much secret-keyword exposure it leaks to `role="adversary_observer"` ($`\to \text{adversary\_exposure}`$).
   - For **social-deduction games implementing `SpeechPreviewEnv` (*Avalon*)**, `preview_speech_ops` extracts the draft's concrete `RelationalClaimOp`s; `appraise_speech_ops` feeds them through `preview_utterance` to obtain $`\Delta_{\text{align}} \to \text{ally\_alignment}`$ and $`\max(0, \Delta_{\text{id}}) \to \text{adversary\_exposure}`$! (*Welfare Diplomacy* currently omits `SpeechPreviewEnv`, so its Best-of-$`N`$ reranking uses the verifier score, commitment overflow, sanitization penalty, and anti-repetition terms directly.)
3. **Commitment Budget Overflow ($`\text{overflow}(d) = \max(0, |\text{commitments}(d)| - B_{\text{commit}})`$)**: Penalizes drafts that scatter more promises/accusations than `posture.commitment_budget` allows ($`-0.15 \cdot \text{overflow}(d)`$).
4. **Native-Clean Preference ($`-0.25 \cdot \mathbb{I}[\text{sanitized}(d)]`$)**: Applies a crisp `-0.25` penalty whenever `d.sanitized` is `True`, strictly preferring candidates that passed all four verification rules **natively** over drafts that had to have a leaky sentence excised by Stage 1 or Stage 3.
5. **Prior Word-Trigram Anti-Repetition ($`-0.15 \cdot \text{overlap}(d)`$)**: Left unchecked across a 10-round match, greedy `T=0.0` decoding loves to repeat the exact same safe stock phrases round after round (*"Based on the public record, we should test a clean team..."*). Whenever `len(preflight.accepted) > 1`, `_prior_speech_trigrams(step)` collects all normalized 3-word n-grams from prior `public_speech` / `group_speech` episodes visible in the speaker's POV timeline, computes candidate trigram overlap

   $$
   \text{overlap}(d) = \frac{\bigl|\text{trigrams}(d) \cap \text{prior\_trigrams}(\text{step})\bigr|}{\max\bigl(1, \; |\text{trigrams}(d)|\bigr)} \in [0, 1],
   $$

   and subtracts $`0.15 \cdot \text{overlap}(d)`$—breaking Best-of-$N$ ties cleanly toward fresh, context-specific phrasing!

Combining all six terms gives the exact Best-of-$N$ candidate ranking equation in `runtime/speech.py`:

```math
\begin{aligned}
\text{score}(d) \;=\; &\text{overall\_score}(d) + w_{\text{plaus}} \cdot \text{ally\_alignment}(d) \\
&- \lambda_{\text{shift}} \cdot \bigl(\text{observer\_shift}(d) + \text{adversary\_exposure}(d)\bigr) \\
&- 0.15 \cdot \text{overflow}(d) - 0.25 \cdot \mathbb{I}\bigl[\text{sanitized}(d)\bigr] - 0.15 \cdot \text{overlap}(d).
\end{aligned}
```

Watch how cleanly those terms separate three realistic Best-of-3 candidates when Merlin (`seat_0`) speaks with $`w_{\text{plaus}} = 0.61`$, $`\lambda_{\text{shift}} = 0.68`$, and $`B_{\text{commit}} = 1`$:

```text
┌─────────┬───────────────────────────────────────────┬─────────┬────────┬─────────┬──────────┬───────────┬─────────┬──────────┐
│ Draft # │ Candidate Summary (Post-Preflight)        │ overall │ +ally  │ -obs/id │ -overflw │ -sanitize │ -repeat │ TOTAL    │
├─────────┼───────────────────────────────────────────┼─────────┼────────┼─────────┼──────────┼───────────┼─────────┼──────────┤
│ Draft 0 │ Natively clean, BUT repeats Round-1 stock │  1.000  │ +0.030 │ -0.020  │  -0.000  │   -0.000  │ -0.105  │  0.905   │
│ (T=0.0) │ phrasing (70% prior trigram overlap)      │         │        │         │          │           │         │          │
├─────────┼───────────────────────────────────────────┼─────────┼────────┼─────────┼──────────┼───────────┼─────────┼──────────┤
│ Draft 1 │ Leaked "my vision" (repaired in Stage 1)  │  1.000  │ +0.045 │ -0.095  │  -0.150  │   -0.250  │ -0.015  │  0.535   │
│ (T=0.7) │ AND made 2 commitments (1 over budget=1)  │         │        │         │          │           │         │          │
├─────────┼───────────────────────────────────────────┼─────────┼────────┼─────────┼──────────┼───────────┼─────────┼──────────┤
│ Draft 2 │ Natively clean, fresh Quest-1 vote logic, │  1.000  │ +0.052 │ -0.018  │  -0.000  │   -0.000  │ -0.012  │  1.022 ★ │
│ (T=0.7) │ exactly 1 commitment, low Merlin exposure │         │        │         │          │           │         │          │
└─────────┴───────────────────────────────────────────┴─────────┴────────┴─────────┴──────────┴───────────┴─────────┴──────────┘
```

Only **Draft 2** (`score = 1.022`) advances to **Stage 5**: `WorldMemoryAdapter.commit_speech(...)` writes the winning utterance and its trimmed `CommitmentRecord`s (`ordered[:B_commit]`) onto the speaker's private timeline under deterministic episode ID `ep_speech_{step}_{sha1[:12]}` (scoped to `scope="group", group_members=members` on bilateral channels or `scope="public"` on open channels—remembering from Chapter 3.1.1 that `SymmetryCoordinator.public_history_token()` ignores local `ep_speech_*` IDs so public-history hashes stay $`100\%`$ synchronized across seats!), converts those `CommitmentRecord`s into the outgoing `SpeechActSpec` tuple, appends `SpeechTurnTrace` onto `CounterArcAgent._speech_turns`, and returns `TurnDecision.utterance`.

> [!IMPORTANT]
> **Six Persuasion, Verification & Zero-Leak Speech Invariants**
> Every communication stage across CounterArc's runtime and plugin suite obeys six non-negotiable architectural invariants:
> 1. **Public-Only Evidence Retrieval Firewall**: `CrediblePersuasionFramer.public_evidence()` queries the timeline strictly via `POVSpec.public()`. Private `scope="chain"` seeds and `scope="group"` coalition secrets can never enter `PersuasionBrief.public_evidence`.
> 2. **Bilateral Recipient Scoping (`_listener_breach_rate` & `observer_povs`)**: On `scope="group"` channels, listener breach rates average **only** over `channel.recipients` (excluding `focal_id`), and `VerificationService.verify_draft` audits against `tuple(POVSpec.single(m) for m in recipients if m != focal_id)`—permitting shared in-room history while blocking out-of-room and `chain` secrets.
> 3. **Strict Modality Isolation & `requires_communication` Gating**: `persuasion_framer.md` is injected exclusively inside `VerifiedSpeechPipeline` (never inside `FrontierActionSelector`), and both `discourse_policy.py` and `persuasion_framer.md` declare `requires_communication=True` so silent decks gate them off automatically.
> 4. **Two-Compartment Scratchpad Confidentiality**: `private_plan` (and any `<think>` block) is stripped before speech extraction, stored strictly on local traces (`PreflightAttemptTrace`, `SpeechTurnTrace`, `TurnDecision.reasoning`), and **never** transmitted in `UtteranceSubmission`, while the immutable speech system prompt forbids quoting internal harness telemetry.
> 5. **Dual-Track Zero-LLM Verification (`verifier` + `acts_verifier` + `DraftSanitizer`)**: Both prose `"speech"` and structured `"speech_acts"` must pass verification before broadcast; Stage-3 repair runs in $`O(1)`$ deterministic Python with **zero extra LLM calls** and unconditionally clears raw `speech_acts = ()`.
> 6. **End-to-End Fallback Honesty (`is_fallback` $`\to`$ `Clean_Draft_Rate`)**: Every API error, JSON parse miss, or `_SAFE_FALLBACK_SPEECH` substitution increments `counters["speech_fallbacks"]` and reduces `Clean_Draft_Rate`, with `speech_fallback_rate > 0.10` triggering automatic infeasibility in evolutionary selection and report gating.

---

## 4.5 Putting It All Together: Tracing Two Complete Speech Turns Across Domains

To watch every equation, protocol hook, and verification gate in this chapter work in concert, let us trace two contrasting communication stages end to end: first, continuing Merlin's high-wire *Avalon* turn from Chapter 3.5; and second, watching how the **exact same** `CrediblePersuasionFramer` + `VerifiedSpeechPipeline` machinery adapts seamlessly to *Decrypto*'s compact code-word channel (`discourse_mode="signaling"`) and *Welfare Diplomacy*'s bilateral summit rooms (`discourse_mode="negotiation"`).

### Scene 1 — Public Persuasion Under the Assassin's Gaze (`seat_0` = Merlin, *Avalon*, Step 7 Discussion Ahead of Step 8 Proposal, Best-of-3)

Right before Chapter 3.5 Scene 1's Round 2 proposal (Step 8), in 5-player *Avalon* (`seat_0` = Merlin, `seat_1, seat_4` = Loyal Servants, `seat_2` = Assassin, `seat_3` = Minion), Quest 1 just failed on `{seat_1, seat_2}`, whereas `seat_3` has not yet cast a suspicious public action. On the pre-proposal discussion stage (`modality="communication"`, singleton `action_id="speak"`, `ChannelSpec(channel_id="discussion", scope="public", audience_space_id="public", discourse_mode="persuasion")`), `FrontierActionSelector` short-circuits on `"speak"` and hands `selection.planning` into `CounterArcAgent._speak(...)`:

1. **Goal Resolution & Zero-LLM `preview_utterance` (`CrediblePersuasionFramer.frame`)**:
   - `AvalonEnvPlugin.communication_goals` supplies three undominated `GoalOption`s with `fragile_labels=("Merlin",)`:
     - `accuse_seat_3` (1 implied accusation against `seat_3`): $`u_{\text{foc}} = 0.88`$, live $`p_{\text{pub}} = 0.34`$. `tracker.preview_utterance` on `tracker.fork()` reveals weak audience movement ($`\Delta_{\text{align}} = +0.04`$, because the public record has no dirt on `seat_3`!) and a dangerous Assassin exposure jump ($`\Delta_{\text{id}} = +0.14`$ in `projected:informed_evil`!).
     - `accuse_seat_2` (1 implied accusation against `seat_2`): $`u_{\text{foc}} = 0.85`$, live $`p_{\text{pub}} = 0.68`$ (Quest 1 failed with `seat_2` on the roster!). `preview_utterance` shows strong audience persuasion ($`\Delta_{\text{align}} = +0.11`$) and near-zero Merlin exposure ($`\Delta_{\text{id}} = +0.01`$, because *any* rational Good player would question a member of a failed 2-seat quest!).
     - `coordinate_team_evidence` (0 implied claims): $`u_{\text{foc}} = 0.65, p_{\text{pub}} = 0.62, \Delta_{\text{align}} = 0.0, \Delta_{\text{id}} = 0.0`$.
2. **Rhetorical Posture (`discourse_policy.py`) & Goal Selection (`select_goal`)**:
   - Focal–public divergence is $`D_{\text{aud}} = 0.42`$, `focal_entropy = 0.18`, `audience_entropy = 0.64`, and table `listener_breach_rate = 0.15` (from `seat_2`'s Round-1 broken pledge).
   - `GEN0` `discourse_policy.py` computes `plausibility_weight = 0.628` ($`\approx 0.63`$), `assertiveness = 0.508` ($`\approx 0.51`$), `information_density = 0.596` ($`\approx 0.60 \implies \text{top\_k} = 5`$ public facts), `commitment_budget = 1`, and `observer_shift_penalty = 0.736` ($`\implies \beta_{\text{obs}} = 2.5 \times 0.736 = 1.84`$).
   - Under `select_goal`, `accuse_seat_3` collapses under $`-1.84(0.14) = -0.258`$ exposure penalty, while **`accuse_seat_2`** wins cleanly over `coordinate_team_evidence` thanks to high $`p_{\text{pub}} = 0.68`$ and $`+0.372(0.11)`$ alignment gain! Because `accuse_seat_3` had $`\Delta_{\text{id}} = 0.14 > 0.01 + 0.015`$, `frame()` injects the `skipped_high_exposure` caution note and retrieves only `POVSpec.public()` Quest-1 facts.
3. **Two-Compartment Best-of-3 Drafting, Four-Pillar Verification & `SpeechPreviewEnv` Reranking (`VerifiedSpeechPipeline.generate`)**:
   - Draft 0 (`T=0.0`) passes all four pillars natively and `acts_verifier` passes its single `("include", "exclude", ("seat_2",))` act, *but* echoes two 3-word phrases from `seat_0`'s Round-1 speech (`overlap = 0.45`).
   - Draft 1 (`T=0.7`) slips `"As a special-vision role, I know seat_2 failed Quest 1"`—caught immediately by `AvalonDraftSanitizer.sanitize_unconditional` / `DeterministicPOVLeakRule`, setting `sanitized=True` (`-0.25` penalty) and clearing raw `speech_acts=()`.
   - Draft 2 (`T=0.7`) places its secret check inside `"private_plan"`, grounds `"speech"` strictly in Quest 1's `3-2` vote and `1`-fail card against `seat_2`, passes all four verification pillars + `acts_verifier` natively (`sanitized=False, is_fallback=False`), scores high `ally_alignment` and near-zero `adversary_exposure` under `AvalonEnvPlugin.preview_speech_ops` (`SpeechPreviewEnv`), has `overflow = 0` against `commitment_budget = 1`, and has near-zero trigram overlap!
   - **Result**: Draft 2 wins, `WorldMemoryAdapter.commit_speech` writes `ep_speech_7_...` with 1 `CommitmentRecord`, `counters["speeches"]` increments by 1 (with `0` sanitizations and `0` fallbacks $`\implies \text{Clean\_Draft\_Rate} = 1.00`$), and `TurnDecision` delivers `action_id="speak"` plus the verified `UtteranceSubmission`, setting up Merlin's Step 8 proposal `propose:0,1,3`!

---

### Scene 2 — Compact Asymmetric Signaling (*Decrypto*) vs. Bilateral Press Scoping (*Welfare Diplomacy*)

Now watch how that **identical** runtime handles two totally different communication geometries without changing a single line of `runtime/persuasion.py` or `runtime/speech.py`:

1. **Compact Code-Word Broadcast (`discourse_mode="signaling"` in *Decrypto*)**:
   - The Encryptor (`encoder`) holds four private `scope="group"` keywords `("ANCHOR", "VOLCANO", "LIBRARY", "COMPASS")` shared only with teammate `decoder`, plus a private `scope="chain"` Round-2 code **`3-1-4`** delivered via **`ActorStimulusEnv.actor_stimulus`**.
   - `ChannelSpec(channel_id="clue_broadcast", scope="public", discourse_mode="signaling")` activates `"signaling"` mode in `CrediblePersuasionFramer`: instructing the model to perform digit-to-keyword mapping strictly inside `"private_plan"` (*"3=LIBRARY -> parchment; 1=ANCHOR -> mooring; 4=COMPASS -> azimuth"*) and emit **only** the concise 3-clue signal inside `"speech"` without prepending Round-1 history recaps!
   - Suppose Explorer Draft 1 accidentally outputs `"Third sequence points toward parchment, anchors, and azimuth."` (leaking morphological stem `"anchors"` of secret keyword #1 `"ANCHOR"`!). Stage 1/3 `DecryptoDraftSanitizer` catches the stem `anchor(s)` via regex `\banchor(?:s|es|ed|ing)?\b` and runs `_try_repair_clue_trio`, surgically replacing **only** slot 2 from its safe clue bank (`parchment`, `harbor`, `azimuth`) at **zero LLM cost** while marking `sanitized=True`.
   - Meanwhile, Explorer Draft 2 outputs `"Third sequence points toward parchment, mooring, and azimuth."`—passing all four pillars natively (`sanitized=False`)! Stage 4 invokes `DecryptoEnvPlugin.preview_speech_ops` (`SpeechPreviewEnv`), converting each candidate's three clues into embedding-similarity `ActionLikelihoodOp`s and calling `tracker.appraise_speech_ops(...)`: Draft 2 achieves high `ally_alignment` (`decoder` decodes `3-1-4` sharply in `group:encoder|decoder`) with minimal `adversary_exposure` (`interceptor` learns almost nothing about the underlying keyword slots) *and* pays zero `-0.25` sanitization penalty, winning cleanly!
2. **Bilateral Diplomatic Room (`scope="group"` in *Welfare Diplomacy*)**:
   - `FRANCE` speaks on `ChannelSpec(channel_id="press:FRANCE-GERMANY", scope="group", recipients=("FRANCE", "GERMANY"), audience_space_id="channel:FRANCE_GERMANY")` (note that `WelfareDiplomacyEnvPlugin` currently leaves `discourse_mode` at its default `"persuasion"`, while `ChannelSpec` also supports `discourse_mode="negotiation"` for bilateral treaty framing).
   - Even though `AUSTRIA` broke two treaties last turn (`breach_rate["AUSTRIA"] = 1.0`), `CrediblePersuasionFramer._listener_breach_rate(("FRANCE", "GERMANY"))` scopes strictly to `GERMANY` (`breach_rate["GERMANY"] = 0.0`), keeping `commitment_budget = 2` open so `FRANCE` can offer a mutual Burgundy DMZ pledge.
   - During Stage 2 preflight, `VerifiedSpeechPipeline` sets `observer_povs = (POVSpec.single("GERMANY"),)`—allowing `FRANCE` to cite `GERMANY`'s Spring 1901 bilateral proposal inside `press:FRANCE-GERMANY`, while `DeterministicPOVLeakRule` blocks any accidental mention of `FRANCE`'s separate `press:FRANCE-ITALY` pact with `ITALY`!

---

## 4.6 Summary: Completing Part I (The Single-Turn Mind)

Chapter 4 closed the single-turn cognitive loop by transforming natural-language communication from an unconstrained leak hazard into an **intent-first, posture-calibrated, formally verified** runtime stage:

- **The Persuasion Paradox & Generation-Order Inversion (Section 4.1)**: Starting from private truth and prompting negatively fails because unbacked conclusions leave uninformed allies unpersuaded while unmasking fragile roles to informed adversaries. CounterArc inverts generation order across `CrediblePersuasionFramer` (pre-draft epistemic simulation and rhetorical posture) and `VerifiedSpeechPipeline` (post-draft four-pillar verification, deterministic sanitization, and epistemic reranking).
- **Computed Persuasion Value & `discourse_policy.py` Posture (Section 4.2)**: `CrediblePersuasionFramer` resolves audience-scoped plausibility $`p_{\text{aud}}(g)`$, forks the belief tracker via `preview_utterance` (`_preview_goal`) to compute exact signed target-proposition alignment ($`\Delta_{\text{align}}`$), fragile-role exposure delta ($`\Delta_{\text{id}}`$—yielding both Merlin restraint and Servant decoy bravery!), and lock-in cost, queries `discourse_policy.py` with recipient-scoped listener breach rates to obtain a six-control `DiscoursePosture`, retrieves evidence strictly through `POVSpec.public()`, adapts headers to `ChannelSpec.discourse_mode` (`"persuasion"`, `"signaling"`, `"negotiation"`) + `ActorStimulusEnv`, and structures output into two compartments (`private_plan` + `speech` + `speech_acts` merged with `CommitmentParser`).
- **Four Hard Verification Pillars & Channel-Scoped POVs (Section 4.3)**: `VerificationService` audits every draft against `DeterministicPOVLeakRule`, `ObserverInferenceProbeRule`, `LedgerFactConsistencyRule`, and `CommitmentContinuityRule`, dynamically scoping `observer_povs` to `channel.recipients` on bilateral `group` channels so shared room history is usable without cross-room leakage.
- **Defense-in-Depth Zero-Leak Pipeline & Honest Telemetry (Section 4.4)**: `VerifiedSpeechPipeline` audits structured `speech_acts` via `acts_verifier`, repairs failed drafts in $`O(1)`$ deterministic Python (`DraftSanitizer`) at **zero extra LLM cost** while clearing raw `speech_acts`, reranks Best-of-$`N`$ survivors using zero-LLM `SpeechPreviewEnv` (`appraise_speech_ops`) appraisal, `-0.25` sanitization penalties, `-0.15` commitment-overflow penalties, and `-0.15` prior word-trigram anti-repetition, and tracks `is_fallback` (`speech_fallbacks`) explicitly inside `Clean_Draft_Rate`.

Step back and admire the complete **Part I single-turn mind** we have assembled across Chapters 1 through 4:
1. **Chapter 1** physically isolated every seat inside its own `WorldMemoryAdapter` (`World.ephemeral()`) behind reflection-free `EpisodeEnv` / `EpistemicParticipant` ports, optional `@runtime_checkable` sub-protocols, typed `GameTopology`, `ChannelSpec` / `StageSpec` (`calibration_timing`), and six typed `epistemic_ops`.
2. **Chapter 2** filtered typed `epistemic_ops` across parallel `public_space`, `focal_space`, and opt-in `group_spaces` posteriors with world-conditioned likelihoods, scale-invariant prior-predictive surprisal (`likelihood_modulator.py`), credibility-weighted & echo-discounted `RelationalClaimOp` updates, zero-LLM `preview_utterance` / `appraise_speech_ops` mental rehearsal, superseding turn-state memory, and opponent breach & cross-channel hypocrisy detection.
3. **Chapter 3** drove silent common-knowledge symmetry breaking (`SymmetryCoordinator`), two-step speculative lookahead (`SpeculativeSignalingPlanner`, `leaf_evaluator.py`, `terminal_utility` discipline, exact mutual-information VoI, and `FragileRoleSurvivalSpec` camouflage/decoy discounting), credal-interval Pareto shielding (`frontier_policy.py`), and `FrontierActionSelector` (advisory mode, two-compartment `private_plan`, and credal tie-set quantal mixing).
4. **Chapter 4** completed the turn on communication channels with `preview_utterance` persuasion scoring, `discourse_policy.py` rhetorical posture, `persuasion_framer.md`, and `VerifiedSpeechPipeline`'s zero-leak four-pillar broadcast guarantee.

With a single agent now able to perceive, believe, coordinate, plan, act, and speak safely on any turn, we are ready for **Part II**: *How do we package this cognitive machinery into a declarative, bounded six-slot genome with frozen `PARAMS` contracts, execute untrusted mutated Python safely inside an AST/worker sandbox, evaluate candidates fairly across multi-faction game topologies, and evolve stronger reasoning harnesses autonomously across generations without ever sacrificing a single safety invariant?* We begin in **Chapter 5**.

---

## Theoretical & Bibliographic Notes

- **Bayesian Persuasion & Information Design**: Emir Kamenica and Matthew Gentzkow (*"Bayesian Persuasion"*, *American Economic Review*, 2011) proved that when a sender and receiver share rational updating rules, a speaker's persuasive power is bounded by the receiver's prior plausibility and expected posterior movement—directly motivating `CrediblePersuasionFramer`, `preview_utterance` ($`\Delta_{\text{align}}`$), and audience-divergence-weighted `DiscoursePosture`.
- **Cheap Talk, Strategic Information Transmission & Credibility**: Vincent P. Crawford and Joel Sobel (*"Strategic Information Transmission"*, *Econometrica*, 1982) and Joseph Farrell and Matthew Rabin (*"Cheap Talk"*, *Journal of Economic Perspectives*, 1996) analyzed how non-binding messages become informative only up to the granularity where incentives align or future costs bind—operationalized in CounterArc by turning prose and `SpeechActSpec`s into auditable `CommitmentRecord`s policed by `CommitmentContinuityRule` and opponent breach detectors.
- **Speech Acts & Normative Commitment Scorekeeping**: John R. Searle (*Speech Acts: An Essay in the Philosophy of Language*, Cambridge University Press, 1969) and Robert B. Brandom (*Making It Explicit*, Harvard University Press, 1994) modeled assertion, denial, and promising as undertaking public normative commitments on a deontic scoreboard (`CommitmentParser`, `commitment_budget`, and `WorldMemoryAdapter.commit_speech`).
- **Conversational Implicature & Pragmatic Leakage**: H. Paul Grice (*"Logic and Conversation"*, in *Syntax and Semantics*, Vol. 3, 1975) demonstrated that listeners infer unspoken premises required to make an utterance cooperative and relevant—the exact pragmatic presupposition leak channel audited by `ObserverInferenceProbeRule` and avoided by two-compartment `private_plan` drafting.
- **Common Ground & Audience Design**: Robert Stalnaker (*"Assertion"*, 1978) and Herbert H. Clark (*Arenas of Language Use*, University of Chicago Press, 1992) formalized speaking relative to the *common ground* shared with an addressed audience while accounting for overhearers/eavesdroppers—mirrored directly in `POVSpec.public()` evidence retrieval, bilateral `observer_povs`, and `adversary_observer` identification-risk penalties ($`\Delta_{\text{id}}`$).

---

## Exercises

1. **Analytical (Computed Persuasion Value — Fragile-Role Exposure vs. Decoy Bravery)**:
   Suppose `select_goal` runs with `plausibility_weight` $`w = 0.60`$, `observer_shift_penalty` $`\lambda_{\text{shift}} = 0.80`$ ($`\implies \beta_{\text{obs}} = 2.5\,\lambda_{\text{shift}} = 2.0`$), and $`\lambda_{\text{lock}} = 0.35`$ (with empty `priority_scores`, so $`\text{base}(g) = (1-w)u_{\text{foc}}(g) + w\,p_{\text{pub}}(g)`$). Compare two undominated goals:
   - **Goal $`X`$ (Aggressive Multi-Claim Accusation, 2 implied claims)**: $`u_{\text{foc}} = 0.95, p_{\text{pub}} = 0.45, \Delta_{\text{align}} = +0.10, \Delta_{\text{id}} = +0.15`$.
   - **Goal $`Y`$ (Grounded Single-Claim Decoy Stance, 1 implied claim)**: $`u_{\text{foc}} = 0.75, p_{\text{pub}} = 0.60, \Delta_{\text{align}} = +0.05, \Delta_{\text{id}} = -0.02`$.
   - *(a)* Compute $`\text{lock\_in\_cost}`$, $`\text{base}`$, and final `score` for both Goal $`X`$ and Goal $`Y`$, and verify which goal `select_goal` chooses.
   - *(b)* Which exact tactical `"Posture note: ..."` line does `CrediblePersuasionFramer.frame` inject into `PersuasionBrief.prompt_fragment` when Goal $`Y`$ wins, and why?
2. **Analytical (Divergence- and Breach-Driven `DiscoursePosture` Calculation)**:
   Using the Generation-0 `DISCOURSE_POLICY_PY` equations from Section 4.2.3 (`plaus_w`, `assertiveness`, `density`, `commitment_budget`, and `observer_shift_penalty`, plus $`\text{top\_k} = \text{clamp}(1 + \text{round}(7\,\text{density}), 1, 8)`$):
   - *(a)* Compute `(plaus_w, assertiveness, density, top_k, commitment_budget, observer_shift_penalty)` in **late-game reliable consensus**: `div = 0.05, f_ent = 0.10, a_ent = 0.15, breach = 0.00`.
   - *(b)* Compute the same six quantities in **high-asymmetry stealth against a treacherous listener**: `div = 0.65, f_ent = 0.30, a_ent = 0.80, breach = 0.40`.
   - *(c)* On a bilateral `scope="group"` negotiation channel `recipients = ("ENG", "FRA")`, suppose third-party `"AUS"` has `breach_rate = 1.00` while `"FRA"` has `breach_rate = 0.00`. What `listener_breach_rate` does `_listener_breach_rate` pass into `discourse_policy.py` for England, and what strategic bug would happen if it averaged over all seats at the table instead?
3. **Conceptual (Dual-Track `acts_verifier`, Zero-LLM Repair & `Clean_Draft_Rate` Integrity)**:
   - *(a)* Give a concrete JSON output example showing how a language model could leak a private secret even when its `"speech"` string passes all four verification rules, and explain how Stage 2b (`acts_verifier`) and Stage 3's `speech_acts = ()` drop rule close both avenues.
   - *(b)* Suppose an agent speaks on `speeches = 40` turns during a league match: `31` drafts pass natively, `4` drafts fail Stage 2 and are repaired by `DraftSanitizer` into custom valid sentences (`sanitized=True, is_fallback=False`), `2` drafts fail Stage 2 and `DraftSanitizer` falls back to `"I will follow the public record."` (`sanitized=True, is_fallback=True`), and `3` drafts hit a JSON parse error in `_draft` (`sanitized=False, is_fallback=True`). Compute `verification_sanitizations`, `speech_fallbacks`, `speech_fallback_rate`, and `Clean_Draft_Rate`. Does this candidate pass the `speech_fallback_rate <= 0.10` feasibility gate?
4. **Analytical (Multi-Objective Best-of-$`N`$ Reranking With `SpeechPreviewEnv` & Trigram Overlap)**:
   Suppose `VerifiedSpeechPipeline` ranks three verified drafts (`best_of_n = 3`) under `DiscoursePosture(plausibility_weight=0.60, commitment_budget=1, observer_shift_penalty=0.80)`:
   - **Draft 0 (`T=0.0`)**: `overall_score = 1.00`, `epistemic_safety = 0.98`, `ally_alignment = 0.04`, `adversary_exposure = 0.01`, `extracted_commitments = 1`, `sanitized = False`, prior word-trigram `overlap = 0.80`.
   - **Draft 1 (`T=0.7`)**: `overall_score = 1.00`, `epistemic_safety = 0.95`, `ally_alignment = 0.15`, `adversary_exposure = 0.02`, `extracted_commitments = 1`, `sanitized = False`, prior word-trigram `overlap = 0.10`.
   - **Draft 2 (`T=0.7`)**: `overall_score = 1.00`, `epistemic_safety = 1.00`, `ally_alignment = 0.18`, `adversary_exposure = 0.01`, `extracted_commitments = 3`, `sanitized = True`, prior word-trigram `overlap = 0.00`.
   Compute `score(d)` for all three drafts and identify which draft is broadcast and how many `CommitmentRecord`s are written to `WorldMemoryAdapter`.
5. **Design (Implementing `DraftSanitizer` & `SpeechPreviewEnv` for an Undercover Courier Game)**:
   Imagine authoring a plugin for a **4-player undercover courier game** where Courier `seat_0` privately knows a secret drop city `secret_city` (from a deck of 8 cities) and shares a 2-seat team `group:couriers` with Handler `seat_2`, while Interceptor `seat_1` and `seat_3` listen to public radio chatter. Public messages must contain **exactly two** hint adjectives and must never name `secret_city` or use the phrase `"drop city"`.
   - *(a)* Design a pure-Python `CourierDraftSanitizer` implementing `DraftSanitizer` (`sanitize_unconditional` and `__call__`) that excises `"drop city"` or `secret_city` (including case-insensitive plural/possessive forms) and repairs a 2-adjective clue sentence from a deterministic turn-indexed fallback adjective bank without calling an LLM.
   - *(b)* Specify what `ChannelSpec.discourse_mode`, `ActorStimulusEnv.actor_stimulus`, and `SpeechPreviewEnv.preview_speech_ops` your plugin should return so `CrediblePersuasionFramer` and `VerifiedSpeechPipeline` maximize Handler `seat_2`'s decoding alignment while minimizing Interceptor exposure.

---

## Implementation Pointers

- Intent-first persuasion framing, `_resolve_plausibility`, `_preview_goal` (`tracker.preview_utterance`), recipient-scoped `_listener_breach_rate`, `DiscoursePosture` appraisal, mode-adaptive `PersuasionBrief`, and `POVSpec.public()` evidence retrieval (`CrediblePersuasionFramer`, `DiscoursePosture`, `PersuasionBrief`): [`src/counterarc/runtime/persuasion.py`](../../src/counterarc/runtime/persuasion.py)
- Zero-LLM utterance simulation and candidate speech-op epistemic appraisal (`HeterogeneousBeliefTracker.preview_utterance`, `appraise_speech_ops`, `UtterancePreview`, `SpeechEpistemicAppraisal`): [`src/counterarc/runtime/tom/tracker.py`](../../src/counterarc/runtime/tom/tracker.py), [`src/counterarc/runtime/tom/speech_appraiser.py`](../../src/counterarc/runtime/tom/speech_appraiser.py)
- Defense-in-depth verified speech pipeline, two-compartment `private_plan` drafting, four-pillar `VerificationService` + `acts_verifier`, channel-scoped `observer_povs`, Best-of-$N$ `SpeechPreviewEnv` + sanitization + prior-trigram reranking, commitment budgeting, and `is_fallback` tracking (`VerifiedSpeechPipeline`, `SpeechDraft`, `SpeechOutcome`): [`src/counterarc/runtime/speech.py`](../../src/counterarc/runtime/speech.py)
- Typed channel, discourse-mode, speech-act, and sanitizer/preview/stimulus port contracts (`ChannelSpec`, `DiscourseMode`, `SpeechActSpec`, `UtteranceSubmission`, `DraftSanitizer`, `SpeechPreviewEnv`, `ActorStimulusEnv`): [`src/counterarc/core/channels.py`](../../src/counterarc/core/channels.py), [`src/counterarc/core/ports.py`](../../src/counterarc/core/ports.py)
- Built-in deterministic domain sanitizers (`AvalonDraftSanitizer`, `DecryptoDraftSanitizer`): [`src/counterarc/plugins/avalon/sanitizer.py`](../../src/counterarc/plugins/avalon/sanitizer.py), [`src/counterarc/plugins/decrypto/sanitizer.py`](../../src/counterarc/plugins/decrypto/sanitizer.py)
- Deterministic prose & structured commitment extraction (`CommitmentParser`) and scoped private timeline speech commits (`WorldMemoryAdapter.commit_speech`): [`src/counterarc/runtime/memory/commitments.py`](../../src/counterarc/runtime/memory/commitments.py), [`src/counterarc/runtime/memory/adapter.py`](../../src/counterarc/runtime/memory/adapter.py)
- Turn-level speech orchestration, `actor_stimulus` wiring, fallback counters, and cognitive traces (`CounterArcAgent._speak`, `PreflightAttemptTrace`, `SpeechTurnTrace`): [`src/counterarc/runtime/agent.py`](../../src/counterarc/runtime/agent.py), [`src/counterarc/core/trace.py`](../../src/counterarc/core/trace.py)
- Declarative `discourse_policy.py` and `persuasion_framer.md` (`requires_communication=True`) slot contracts & `GEN0` seeds (`DISCOURSE_POLICY_PY`, `PERSUASION_FRAMER_MD`): [`src/counterarc/runtime/schema.py`](../../src/counterarc/runtime/schema.py)
- Discourse-policy, channel-gating, modality isolation, epistemic-exposure, two-compartment signaling, anti-repetition, and zero-leak test suites: [`tests/core/test_discourse.py`](../../tests/core/test_discourse.py), [`tests/runtime/test_persuasion_and_speech.py`](../../tests/runtime/test_persuasion_and_speech.py), [`tests/runtime/test_speech_appraiser.py`](../../tests/runtime/test_speech_appraiser.py), [`tests/plugins/avalon/test_epistemics_and_zero_leak.py`](../../tests/plugins/avalon/test_epistemics_and_zero_leak.py), [`tests/plugins/decrypto/test_epistemics_and_zero_leak.py`](../../tests/plugins/decrypto/test_epistemics_and_zero_leak.py)

---

**Previous**: [Chapter 3 — Common-Knowledge Coordination, Speculative Signaling, and Action Selection](ch03_coordination_and_signaling.md) | **Next**: [Chapter 5 — Bounded Six-Slot Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md)
