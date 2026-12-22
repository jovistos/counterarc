# Chapter 1: Foundations of Epistemic Multi-Agent Systems and Hexagonal Isolation

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate why naive transcript-driven language-model agents fail structurally in imperfect-information multi-agent games.
> 2. Explain the hexagonal (ports-and-adapters) separation between CounterArc's domain-general core and environment plugins.
> 3. Formalize any turn-based multi-agent match using universal stage types, declarative action candidates, and scoped observation events.
> 4. Distinguish first-order private knowledge (`chain`) from higher-order coalition common knowledge (`group`) and table-wide common knowledge (`public`).
> 5. Justify why every seat owns a physically isolated epistemic world and identify the static invariants that keep the core free of domain entanglement.

*Before an agent can calculate probabilities, coordinate with allies, or craft persuasive speeches, we must settle a deeper foundational question: **what does an agent actually perceive, where do those perceptions live, and how do we prevent the rules of one specific game from contaminating the reasoning machinery itself?** This opening chapter establishes the physical and architectural bedrock on which every later probabilistic and game-theoretic mechanism rests.*

---

## 1.1 The Problem of Strategic Reasoning Under Imperfect Information

In a **perfect-information** game such as chess or Go, every participant looks at the exact same board. Nothing is hidden behind a screen; nobody wonders what cards an opponent drew at the start of the match. Strategic competence in that regime reduces to search and value estimation over a single, shared state tree.

Now imagine stepping into an **imperfect-information** multi-agent world—a cabinet negotiation, a sealed-bid procurement auction, an encrypted team communication channel, or a social-deduction table. Here, the true state of the world is **fragmented and asymmetrically distributed**. Seat 0 knows a secret that Seat 1 does not; Seats 2 and 3 share a covert partnership that Seat 4 can only guess at; meanwhile, everyone watches the same public speeches and votes, trying to reverse-engineer the hidden state from outward behavior.

In game theory, John Harsanyi (1967) showed that such situations require modeling not merely *states of the board*, but **epistemic types**: what each player knows, what each player believes other players know, and so on up an epistemic hierarchy. Concretely, any autonomous agent $i \in \mathcal{N}$ operating in an asymmetric domain must solve four tightly coupled problems on every single turn:

1. **Epistemic Partitioning**: Keep strict accounting of *who knows what*—separating private perceptions from secrets shared within a covert coalition, and separating both from facts established publicly on the table.
2. **Inverse Behavioral Inference**: Work backward from observed actions and utterances to hidden types, recognizing that other players are neither omniscient calculators nor uniform random number generators—they may be confused, may echo the crowd to blend in, or may deliberately deceive.
3. **Signaling and Coordination**: Account for the two-way mirror of public action. Every move an agent makes *signals* something about its private state to watchful opponents; simultaneously, when two allies act at the same instant without a private chat channel, they must coordinate silently without colliding.
4. **Credible, Leak-Free Communication**: Persuade skeptical peers using arguments anchored exclusively in facts *they* can verify, without letting private knowledge bleed through word choice, tone, or unspoken presuppositions.

### Why Flat-Transcript LLM Agents Fail

To appreciate why an explicit architecture is necessary, consider how language models are typically deployed in multi-agent games today—a baseline CounterArc formalizes and benchmarks directly as the **`A0` anchor**. In the flat-transcript paradigm, we construct a single prompt containing:
- a system header stating the agent's secret role and private observations (*"You are Merlin; Seats 2 and 4 are Evil"*), followed by
- a chronological transcript of every public speech, proposal, vote, and outcome so far, ending with *"What do you say or do next?"*

At small scale, this feels seductively simple. Yet notice what happens inside the transformer's context window: **private ground truth and public history sit side by side in a single undifferentiated token buffer.** Every attention head generating public speech attends simultaneously to secret facts and public events. The resulting failures are not occasional "hallucinations" to be fixed by clever prompt wording—they are structural consequences of collapsing the epistemic state:

- **Explicit and Presuppositional Leakage**: Even when sternly instructed *"Never reveal your role,"* a flat-transcript agent routinely leaks via presupposition—asking *"Seat 2, why are you pretending to support a clean team?"* on Round 1 before Seat 2 has done anything publicly suspicious. To an attentive adversary, the question itself gives away the speaker's secret vision.
- **Belief-Action Incoherence**: Because the model re-improvises its beliefs from raw text on every turn rather than maintaining an explicit posterior distribution, it frequently praises Seat 3 in discussion, votes against Seat 3 thirty seconds later, and forgets both two rounds onward.
- **Naivety Toward Consensus Imitation**: When an undercover adversary calmly votes along with the majority, a flat prompt often treats that agreeable vote as strong proof of trustworthiness, failing to ask whether an adversary *trying to blend in* would have cast the exact same vote.
- **Simultaneous Tactical Collisions**: Give two identically prompted undercover allies the option to secretly sabotage a mission that needs only *one* sabotage card. Facing symmetric contexts, both models follow the same incentive and *both* sabotage—producing a glaring double-sabotage that burns both covers at once.

CounterArc replaces this flat-transcript paradigm with a **layered epistemic architecture** in which each of the four problems above is handled by a dedicated, mathematically grounded subsystem.

---

## 1.2 Hexagonal Architecture: Domain-General Core vs. Environment Plugins

Before building those subsystems, however, we face an engineering trap that has quietly derailed generations of game-playing AI codebases: **domain entanglement**.

When researchers build an agent for a specific benchmark—say, *Avalon*—it is tempting to sprinkle domain concepts throughout the codebase: an `if role == "Merlin":` branch inside the belief updater, a `quest_team_size` field inside the rollout planner, or an `assassination_loss` rule inside the evolutionary optimizer. The moment those strings cross into the core reasoning engine, two bad things happen:
1. **Scientific invalidity**: You can no longer tell whether your agent wins because its epistemic principles are sound or because you hand-coded game-specific shortcuts into the harness.
2. **Zero transferability**: Moving to a second domain—such as cooperative codebreaking in *Decrypto* or multi-party negotiation—requires rewriting the entire stack from scratch.

CounterArc prevents domain entanglement by enforcing a strict **Hexagonal Architecture** (also known as **Ports and Adapters**, due to Alistair Cockburn). Every core subsystem—the match driver, sandbox, belief tracker, coordinator, speculative planner, persuasion verifier, PSRO league, epistemic critic, archive, and evolutionary backends—speaks **exclusively** a domain-general language of participants, stages, scoped events, and probability distributions. Specific games live entirely outside the hexagon behind thin adapter boundaries.

```mermaid
flowchart LR
    subgraph Core["Domain-General Core (Zero Game Vocabulary)"]
        Types["Universal Value Types\n(StageSpec, ActionCandidate,\nActionObservationSpec, BeliefView,\nObservationEvent, TurnDecision,\nSeatMatchMetrics)"]
        Driver["Match Driver\n(Scope Filtering & Step Loop)"]
        Runtime["CounterArcAgent\n(Belief, Coord, Planner, Speech)"]
        League["PSRO League & Runner"]
        Evo["Critic, Archive & Optimizers"]
    end

    subgraph Ports["Structural Protocols (Ports)"]
        EnvPort["MultiAgentEnvPlugin"]
        AgentPort["AgentParticipant"]
        OptPort["EvolutionBackend"]
    end

    subgraph Adapters["Isolated Adapters"]
        Avalon["plugins/avalon\n(Social Deduction)"]
        Decrypto["plugins/decrypto\n(Encryption & Codebreaking)"]
        Leduc["plugins/leduc\n(Imperfect-Info Poker)"]
        WD["plugins/welfare_diplomacy\n(Negotiation & Movement)"]
        GEPA["optimizers/gepa_backend\n(Single-File GEPA Bridge)"]
    end

    Core --- Ports
    EnvPort --- Avalon
    EnvPort --- Decrypto
    EnvPort --- Leduc
    EnvPort --- WD
    OptPort --- GEPA
```

> [!IMPORTANT]
> **Static Architectural Invariants (Enforced by Automated Tests)**
> Architectural diagrams rot quickly unless backed by executable invariants. CounterArc enforces four hard boundary laws in continuous integration (`tests/test_architecture_isolation.py`):
> 1. **Zero Domain Vocabulary in Core**: An AST and regex scanner verifies that no file outside an environment plugin directory (`plugins/avalon/`, `plugins/decrypto/`, `plugins/leduc/`, `plugins/welfare_diplomacy/`) contains domain role or phase terms.
> 2. **Zero Runtime-to-Plugin Imports**: No module under `runtime/` may ever import from `plugins.*`. Dependency arrows point strictly inward toward `core` protocols.
> 3. **Single-File Optimizer Isolation**: External `gepa` is imported in *exactly one* adapter module (`optimizers/gepa_backend.py`); every other module depends only on the zero-dependency `EvolutionBackend` protocol, insulating the codebase from upstream optimizer churn.
> 4. **Public Engine API Discipline**: CounterArc interacts with `canonarc` strictly through its documented public interface—statically banning access to private internals such as `._runtime` or `timeline.store`.

---

## 1.3 The Universal Match Abstraction

If the core runtime is forbidden from knowing what a "quest," a "clue," or an "assassination" is, how can it possibly plan ahead, update Bayesian beliefs, or coordinate teammates?

The answer is **inversion of domain semantics into declarative data**. Instead of putting game rules inside the agent, we require the environment plugin (`MultiAgentEnvPlugin`) to translate its current situation into three universal data structures at each step of an episode: **Stages**, **Declarative Action Candidates**, and **Scoped Observations**. Let us see how these three pieces fit together.

### 1.3.1 Stages (`StageSpec`)

From the standpoint of extensive-form game theory, every moment in any turn-based multi-agent interaction belongs to one of four canonical stage kinds:

- **`sequential`**: A single designated actor moves while the rest of the table waits and watches (for example, delivering a speech in a round-robin discussion, proposing a committee, or transmitting an encrypted clue).
- **`simultaneous`**: Multiple actors submit decisions *concurrently*, without seeing one another's current-stage choices until all choices are locked in (for example, casting secret ballots or simultaneously attempting to decode and intercept a message).
- **`chance`**: Nature resolves a stochastic event (such as dealing cards or drawing a random code).
- **`terminal`**: The episode has ended; payoffs and diagnostics are ready to be collected.

A `StageSpec` tells the driver *which* seats are active (`actor_ids`), *which* symbolic choices exist (`action_ids`), whether public natural-language speech is expected, and whether the stage is `terminal`, alongside a free-form `metadata` dictionary for opaque context.

### 1.3.2 Data-Driven Action Candidates (`ActionCandidate`)

Knowing *whose turn it is* still leaves open *what each legal move means*. In traditional game engines, legal moves are returned as bare strings like `"propose_0_2"` or `"guess_314"`. A bare string tells a domain-agnostic planner nothing!

CounterArc solves this by enriching every legal choice into a self-describing **`ActionCandidate`**. Alongside its `action_id` and human-readable description, each candidate carries **declarative epistemic and lookahead payloads** supplied by the plugin:

- **`public_observation` & Canonical `ActionObservationSpec`**: A preview of what the public table would witness if the actor chose this move—serialized from the same frozen `ActionObservationSpec` schema (`actor_id`, `action`, `legal_actions`, `public_label_likelihoods`, `strategic_label_likelihoods`, `approval`, `exposure_labels`, `domain_context`, `public`, `group_members`, `force_likelihood_update`) that `ObservationEvent.payload["action_observations"]` carries after commit. Sharing one typed schema between lookahead preview and committed belief updates guarantees that `legal_actions` and `domain_context` match identically across planning and learning—eliminating preview-commit drift without importing any game rule into the runtime.
- **`outcome_branches`**: A tuple of possible next-step contingencies—for instance, *"if a majority approves this proposal, we transition to state $B_1$; if they reject it, we transition to state $B_2$"*—annotated with voter approval dependencies and leaf-state features. This powers two-step speculative planning (Chapter 3) across arbitrary games.
- **`terminal` and `catastrophic` flags**: Domain-agnostic safety markers indicating whether choosing this move immediately ends the episode (so no future continuation value exists) or represents a provably self-destructive blunder.

### 1.3.3 Scoped Observations (`ObservationEvent`) and Higher-Order Knowledge

Once the active seats submit their decisions (`TurnDecision`), the plugin advances its internal state machine (`apply(decisions)`) and emits a batch of **`ObservationEvent`** records describing what just happened.

In an imperfect-information world, *what happened* is inseparable from *who saw it happen—and who knows that others saw it*. CounterArc captures epistemic visibility with three universal scopes grounded directly in epistemic logic:

| Scope | Recipient Set | Epistemic Logic Meaning | Concrete Intuition |
| :--- | :--- | :--- | :--- |
| **`public`** | All seats $\mathcal{N}$ | **Table-wide common knowledge**: everyone knows $X$, everyone knows that everyone knows $X$, ad infinitum. | A speech delivered aloud, a revealed ballot tally, a public clue. |
| **`group`** | Specified `group_members` $G \subseteq \mathcal{N}$ | **Coalition common knowledge**: every $i \in G$ knows $X$, knows every $j \in G$ knows $X$, etc., while seats outside $G$ observe nothing. | Covert allies opening their eyes together at night, or teammates sharing a secret codebook. |
| **`chain`** | Specified `chain` $(i_1, \dots, i_k)$ | **Private or nested perspective**: typically a singleton `(seat_id,)` representing private first-order perception with *no* shared common knowledge. | Your own dealt role card, an asymmetric private vision of suspects, or a secret code drawn by the encoder alone. |

> [!TIP]
> **Common Pitfall: Confusing Two `chain` Events with One `group` Event**
> Suppose Seats 1 and 3 are covert partners. Why not just send a private `chain=(1,)` message to Seat 1 saying *"Seats 1 and 3 are partners"* and a separate private `chain=(3,)` message to Seat 3 saying the same thing?
> Because **mutual knowledge is not common knowledge**! With two separate `chain` events, Seat 1 knows Seat 3 is a partner, *but Seat 1 does not have structural proof in its timeline that Seat 3 knows that Seat 1 knows it* (think of an asymmetric spy who sees their boss while the boss stays blindfolded). A single `scope="group"` event with `group_members=(1, 3)` certifies higher-order common knowledge within $\{1, 3\}$—the exact mathematical precondition required in Chapter 3 for two allies to break symmetry without talking.

---

## 1.4 Per-Seat Epistemic Isolation and the Scope-Filtered Match Driver

Having defined visibility scopes on paper, how do we enforce them in software so that hidden information can *never* leak accidentally across seats?

In many multi-agent simulation frameworks, a single master `GameState` object is passed into every agent's `act(state)` method, trusting each agent implementation (or prompt template) to read only `state.public_view` and politely ignore `state.secret_roles`. From both a security and an evolutionary standpoint, shared-memory state is fatal: a subtle formatting bug, a stray debug field, or an evolved scoring heuristic (Chapter 5) can inadvertently correlate with privileged truth, yielding superhuman benchmark scores that collapse in real deployment.

CounterArc enforces **physical epistemic isolation** at the driver boundary:

1. **One Private `World` per Seat**: Every `CounterArcAgent` owns its own completely separate in-memory `canonarc.World` and timeline. Seat 0 and Seat 1 share zero mutable state, zero database tables, and zero memory references. If an event was not visible to Seat 1, that event *physically does not exist* inside Seat 1's `World`.
2. **Scope-Filtered Delivery (`drive_match`)**: The universal match driver mediates every interaction between the plugin and the participants. Whenever the plugin emits a batch of `ObservationEvent`s—both during pre-game setup (`initial_observations`) and after each step (`apply`)—the driver filters the batch independently for each seat $i \in \mathcal{N}$ via a pure visibility predicate:

$$\text{visible}(e, i) \iff \begin{cases} \text{true} & \text{if } \text{scope}(e) = \texttt{public}, \\ i \in \text{group\_members}(e) & \text{if } \text{scope}(e) = \texttt{group}, \\ i \in \text{chain}(e) & \text{if } \text{scope}(e) = \texttt{chain}. \end{cases}$$

Let us trace what this looks like in practice across a tiny 3-seat setup.

> **Worked Micro-Trace: Physical World Isolation Across Three Seats**
> Suppose a 3-seat game (`seat_0`, `seat_1`, `seat_2`) initializes with four `ObservationEvent`s emitted by the plugin at Step 0:
> - $e_1$: `scope="public"` — *"Match started: 3 seats, 2 operatives and 1 saboteur."*
> - $e_2$: `scope="chain", chain=("seat_0",)` — *"You are the Informed Operative; `seat_2` is the Saboteur."*
> - $e_3$: `scope="chain", chain=("seat_1",)` — *"You are an Uninformed Operative."*
> - $e_4$: `scope="chain", chain=("seat_2",)` — *"You are the Saboteur."*
>
> After `drive_match` runs `visible(e, i)`, the three agents' timelines contain physically distinct histories:
> - **`seat_0`'s World**: $[e_1, e_2]$ — knows the rules *and* knows `seat_2` is the Saboteur, while also recording that $e_2$ arrived via private `chain` (not `public`!).
> - **`seat_1`'s World**: $[e_1, e_3]$ — knows only its own role; `seat_0` and `seat_2` are completely symmetric suspects.
> - **`seat_2`'s World**: $[e_1, e_4]$ — knows it is the Saboteur, *but has zero record of $e_2$* and therefore does not know whether `seat_0` or `seat_1` holds the Informed Operative card!
>
> Even if `seat_1`'s reasoning code inspected every single byte of its own `canonarc.World`, $e_2$ and $e_4$ simply are not there to be leaked or reward-hacked.

3. **Read-Only Seat `BeliefView` Injection (`legal_actions(..., belief_view=...)`)**: Before step-0 observations arrive, `drive_match` seeds each agent's initial belief spaces from the plugin. Then, on every decision turn, `drive_match` extracts a read-only, strictly seat-scoped **`BeliefView`** (`focal_id`, `marginals(space)`, `group_marginals(target_labels, space)`, `prob_subset_count(...)`, `entropies()`) from the acting agent's live `HeterogeneousBeliefTracker` and passes it into `plugin.legal_actions(actor, stage, belief_view=belief_view)`. Why? Because plugins frequently need POV-strict probability appraisals when constructing `ActionCandidate` lookahead branches (such as estimating whether a proposed team contains a saboteur); passing the seat's live `BeliefView` lets the plugin query the agent's own calibrated—and potentially evolved—belief tracker directly instead of maintaining stale shadow belief spaces inside the plugin!
4. **Seat-Scoped Diagnostics and Structured Public Traces**: As the match unfolds, the driver logs public utterances by speaker (`speech_by_seat`), non-speech public events (`public_events`), and the chronological public `transcript` into an immutable `MatchRecord`. When the episode terminates, the plugin emits an independent `SeatMatchMetrics` bundle for each seat—recording wins, losses, posterior Brier sums, and tactical blunder counts per seat. As we will see in Chapters 6 and 7, this per-seat accounting prevents a classic multi-agent evaluation error: blaming a candidate agent for blunders committed by its opponent across the table.

```mermaid
sequenceDiagram
    participant Env as MultiAgentEnvPlugin
    participant Drv as Match Driver
    participant A as Seat 0 (Private World)
    participant B as Seat 1 (Private World)

    Drv->>A: seed initial belief spaces
    Drv->>B: seed initial belief spaces
    Env->>Drv: initial_observations() [all setup events]
    Drv->>A: observe(filtered: visible(e, seat_0))
    Drv->>B: observe(filtered: visible(e, seat_1))

    loop Until plugin.is_terminal()
        Drv->>Env: current_stage()
        Env-->>Drv: StageSpec(kind, actors)
        loop For each actor in stage
            Drv->>Env: legal_actions(actor, stage, belief_view=A.belief_view())
            Drv->>A: decide(stage, legal_actions, context)
            A-->>Drv: TurnDecision(action_id, public_text)
        end
        Drv->>Env: apply(decisions)
        Env-->>Drv: ObservationEvent batch
        Drv->>A: observe(filtered: visible(e, seat_0))
        Drv->>B: observe(filtered: visible(e, seat_1))
    end

    Drv->>Env: seat_metrics()
    Drv->>A: finish_match(metrics[seat_0])
    Drv->>B: finish_match(metrics[seat_1])
```

---

## 1.5 Summary

Chapter 1 solved the **structural and physical isolation problem**:
- Naive flat-transcript agents fail because mixing private secrets and public events in a single unstructured prompt triggers presuppositional leaks, erratic beliefs, consensus gullibility, and allied collisions.
- CounterArc's **Hexagonal Architecture** isolates every domain rule behind `MultiAgentEnvPlugin`, verified statically so zero game vocabulary enters the core.
- **Stages**, **declarative `ActionCandidate`s**, and **`public`/`group`/`chain` `ObservationEvent`s** express arbitrary imperfect-information games in a universal vocabulary.
- **Per-seat `canonarc.World` isolation** paired with scope-filtered delivery makes cross-seat eavesdropping physically impossible.

Yet physical isolation alone only guarantees that each agent *stores* the right memories. It does not yet tell an agent *what to believe* about the secrets it cannot see—nor how to model what the rest of the table currently believes about *it*. Turning isolated timeline events into exact, dual-perspective probabilistic beliefs is the task of **Chapter 2**.

---

## Theoretical & Bibliographic Notes

- **Incomplete-Information Games & Epistemic Types**: John C. Harsanyi's three-part landmark (*"Games with Incomplete Information Played by 'Bayesian' Players"*, *Management Science*, 1967–1968) formalized asymmetric private secrets via type spaces and common priors—the conceptual ancestor of CounterArc's initial `ObservationEvent` partitioning.
- **Common Knowledge vs. Mutual Knowledge**: Robert J. Aumann (*"Agreeing to Disagree"*, *Annals of Statistics*, 1976) and Ronald Fagin, Joseph Y. Halpern, Yoram Moses, and Moshe Y. Vardi (*Reasoning About Knowledge*, MIT Press, 1995) formalized the distinction between individual knowledge ($K_i \varphi$) and group common knowledge ($C_G \varphi$) captured by CounterArc's `chain` versus `group` scopes.
- **Hexagonal Architecture**: Alistair Cockburn's *Ports and Adapters* pattern (2005) introduced protocol-driven isolation so core application logic remains invariant across external drivers and environments.

---

## Exercises

1. **Conceptual (Isolation vs. Prompt Censorship)**: Suppose a developer proposes saving memory by storing one shared `World` for all five seats and filtering observations only inside the prompt-builder function right before calling the LLM. Identify *two* distinct failure modes (one during software maintenance and one during Chapter 5 evolutionary search) that per-seat `World` isolation prevents but prompt-time filtering leaves vulnerable.
2. **Analytical (Common Knowledge vs. Private Chains)**: Consider a 4-seat game where Seats 1 and 2 are allies. Compare World State $\mathcal{W}_{\text{group}}$ (where Seats 1 and 2 receive `ObservationEvent(scope="group", group_members=(1, 2), payload="1 and 2 are allies")`) against World State $\mathcal{W}_{\text{chain}}$ (where Seat 1 receives `chain=(1,)` with the same payload string, and Seat 2 receives `chain=(2,)` with the same payload string). Write out the second-order knowledge statement *"Seat 1 knows that Seat 2 knows that 1 and 2 are allies."* In which of the two world states does this statement hold without extra assumptions about the game rules, and why?
3. **Design (Declarative Candidates)**: Imagine adapting a sealed-bid second-price (Vickrey) auction to `MultiAgentEnvPlugin`. What universal `StageSpec.kind` represents the bidding phase, what visibility scope represents each bidder's private valuation vs. the auctioneer's winner announcement, and what fields of `ActionCandidate` allow the core planner to reason about bid shading without importing auction formulas into `counterarc.runtime`?

---

## Implementation Pointers

- Universal value types (`StageSpec`, `ActionCandidate`, `ActionObservationSpec`, `BeliefView`, `ObservationEvent`, `TurnDecision`, `SeatMatchMetrics`): [`src/counterarc/core/types.py`](../../src/counterarc/core/types.py)
- Environment and participant structural protocols: [`src/counterarc/core/env_protocol.py`](../../src/counterarc/core/env_protocol.py)
- Scope-filtered match driver (`drive_match`): [`src/counterarc/core/match.py`](../../src/counterarc/core/match.py)
- Static architectural boundary tests: [`tests/test_architecture_isolation.py`](../../tests/test_architecture_isolation.py)

---

**Previous**: [Preface & Overview](README.md) | **Next**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md)
