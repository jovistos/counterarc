# Chapter 1: Foundations of Epistemic Multi-Agent Systems and Hexagonal Isolation

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate why naive transcript-driven language-model agents fail in imperfect-information multi-agent games.
> 2. Explain the hexagonal (ports-and-adapters) separation between CounterArc's domain-general core and environment plugins.
> 3. Formalize a multi-agent match using universal stage types and scoped observation events.
> 4. Justify why every seat owns an isolated epistemic world and how scope-filtered observation delivery prevents accidental information leakage.
> 5. Identify the static architectural invariants that preserve domain-generality and upgrade isolation.

---

## 1.1 The Problem of Strategic Reasoning Under Imperfect Information

In a **perfect-information** game such as chess or Go, the complete state of the world is common knowledge at every decision point. Strategic competence reduces to search and value estimation over a shared state tree. By contrast, in an **imperfect-information** multi-agent game—such as social deduction, negotiation, auction design, or multi-party diplomacy—the true state of the world is hidden and **asymmetrically distributed** across participants.

An agent $i \in \mathcal{N}$ operating in such a domain must simultaneously solve four coupled problems:

1. **Epistemic Partitioning**: Distinguish what $i$ privately knows from what is common knowledge to a subset (coalition) of seats, and from what is publicly established to the entire table.
2. **Inverse Behavioral Inference**: Update beliefs about hidden roles from the actions and utterances of other agents, even though those agents may be noisy, may imitate public consensus, or may actively deceive.
3. **Signaling and Coordination**: Recognize that every public action reveals information to observers (signaling), while simultaneous actions by allies risk destructive collisions unless coordinated.
4. **Credible, Leak-Free Communication**: Persuade other agents using only arguments grounded in the public record, without revealing private observations directly or implicitly.

### Why Flat-Transcript LLM Agents Fail

The standard baseline in LLM game-playing literature—represented in CounterArc as the **`A0` anchor**—feeds an agent a private role header followed by a flat rolling transcript of public messages and events. Conceptually, this architecture collapses distinct epistemic layers into a single unstructured context window. As a result, flat-transcript agents suffer from predictable, structural pathologies:

- **Information Leakage**: Because private secrets and public facts share the same attention context, the model routinely leaks hidden information—either explicitly ("As Merlin, I know seat 2 is evil") or via presuppositions ("Why didn't you fail the quest?").
- **Belief-Action Incoherence**: Without an explicit probability distribution over hidden assignments, the model's stated beliefs, votes, and team proposals contradict one another across turns.
- **Unmodeled Adversaries**: A flat prompt treats every utterance and vote at face value or relies on ad-hoc heuristics, failing to account for *why* an opponent might echo public consensus rather than act on private knowledge.
- **Tactical Collisions**: Two evil allies prompted identically on a simultaneous quest stage will both choose to sabotage a mission that only requires one failure, needlessly exposing both identities.

CounterArc is designed from the ground up to replace this unstructured transcript paradigm with a **principled epistemic architecture** whose components correspond directly to these four problems.

---

## 1.2 Hexagonal Architecture: Domain-General Core vs. Environment Plugins

A recurring pitfall in multi-agent research codebases is **domain entanglement**: game-specific concepts (e.g., "Merlin," "quest leader," "assassination") permeate the belief tracker, planner, critic, and evolutionary optimizer. Once entangled, improvements cannot transfer to new environments, and evaluation harnesses become brittle.

CounterArc enforces a strict **Hexagonal Architecture (Ports and Adapters)**. All core layers—runtime, match driver, sandbox, league, critic, archive, and optimizers—are written exclusively in terms of universal multi-agent abstractions. Any specific game lives behind an environment plugin boundary.

```mermaid
flowchart LR
    subgraph Core["Domain-General Core (Zero Game Vocabulary)"]
        Types["Universal Value Types\n(StageSpec, ActionCandidate,\nObservationEvent, TurnDecision,\nSeatMatchMetrics)"]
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
        GEPA["optimizers/gepa_backend\n(Single-File GEPA Bridge)"]
    end

    Core --- Ports
    EnvPort --- Avalon
    EnvPort --- Decrypto
    OptPort --- GEPA
```

> [!IMPORTANT]
> **Static Architectural Invariants**
> CounterArc does not treat architectural isolation as an informal style guideline—it enforces it statically via automated AST and regex boundary tests:
> 1. **Zero Domain Vocabulary in Core**: No file outside its own environment plugin directory (e.g., `plugins/avalon/` or `plugins/decrypto/`) may leak game-specific role or phase terms into the core layers.
> 2. **Zero Runtime-to-Plugin Imports**: The `runtime/` layer may never import any `plugins.*` module.
> 3. **Single-File Optimizer Isolation**: External `gepa` is imported in *exactly one* adapter module (`optimizers/gepa_backend.py`); all other layers depend only on the zero-dependency `EvolutionBackend` protocol.
> 4. **Public Engine API Only**: CounterArc interacts with `canonarc` strictly through its public API—never reaching into private attributes such as `._runtime` or `timeline.store`.

---

## 1.3 The Universal Match Abstraction

To decouple reasoning from game rules, CounterArc models any multi-agent episode as a sequence of **stages** driven by a universal loop.

### 1.3.1 Stages (`StageSpec`)

Every decision point in an extensive-form game falls into one of four canonical stage kinds:

- **`sequential`**: A single designated actor moves while others wait (e.g., a team proposal or a turn in discussion).
- **`simultaneous`**: Multiple actors choose actions concurrently without observing each other's current-stage choices (e.g., ballots or secret quest cards).
- **`chance`**: Nature resolves a stochastic transition.
- **`terminal`**: The match has concluded; no further decisions occur.

Each stage specifies the active `actor_ids`, the available `action_ids`, a `terminal` flag, and free-form `metadata` that plugins can use to carry rules context without introducing domain types into the core.

### 1.3.2 Data-Driven Action Candidates (`ActionCandidate`)

Rather than asking the runtime to understand what a "team proposal" or "quest card" means in a particular game, the environment plugin supplies each actor with a sequence of **`ActionCandidate`** objects. Crucially, each candidate carries **declarative epistemic and strategic data**:

- **`public_observation`**: What the public table would observe if this action were taken—including per-label behavioral likelihoods—enabling the runtime to simulate public belief updates without knowing the game's rules.
- **`outcome_branches`**: A tuple of possible next-step branches (with base probabilities, voter approval dependencies, terminal flags, and leaf-state feature dictionaries) enabling two-step speculative lookahead.
- **`terminal` and `catastrophic` flags**: Domain-agnostic markers indicating whether an action ends the game or causes an irrecoverable blunder.

### 1.3.3 Scoped Observations (`ObservationEvent`)

Information flow in imperfect-information games is governed by **epistemic visibility**. Every event emitted by an environment plugin is tagged with one of three universal visibility scopes:

| Scope | Recipient Set | Epistemic Interpretation | Example |
| :--- | :--- | :--- | :--- |
| **`public`** | All seats $\mathcal{N}$ | Common knowledge among the entire table. | A public speech, a ballot tally, a quest outcome. |
| **`group`** | Specified `group_members` $G \subseteq \mathcal{N}$ | Common knowledge *within* coalition $G$: every $i \in G$ knows the fact, knows that every $j \in G$ knows it, and so on. | Informed evil teammates recognizing one another at night. |
| **`chain`** | Specified `chain` $(i_1, \dots, i_k)$ | Private or nested perspective observation (typically a singleton `(seat_id,)` for private perception). | A seat's own hidden role assignment, or Merlin's private vision of evil seats. |

---

## 1.4 Per-Seat Epistemic Isolation and the Scope-Filtered Match Driver

In many multi-agent simulations, a single global state object is passed to every agent, relying on prompts to instruct agents to "ignore" information they should not know. This is fundamentally unsound: a bug in prompt formatting or a clever evolved heuristic can read privileged state.

CounterArc enforces **physical epistemic isolation**:

1. **One Private `World` per Seat**: Every `CounterArcAgent` owns its own isolated in-memory `canonarc.World` and timeline. Seat $A$'s world literally does not contain Seat $B$'s private `chain` observations or another coalition's `group` observations.
2. **Scope-Filtered Delivery**: The universal match driver (`drive_match`) sits between the environment plugin and the agents. Whenever the plugin emits a batch of `ObservationEvent`s—both at match initialization (`initial_observations`) and after each `apply(decisions)` call—the driver filters the batch per seat using a pure predicate:
   $$\text{visible}(e, i) \iff \begin{cases} \text{true} & \text{if } \text{scope}(e) = \text{public}, \\ i \in \text{group\_members}(e) & \text{if } \text{scope}(e) = \text{group}, \\ i \in \text{chain}(e) & \text{if } \text{scope}(e) = \text{chain}. \end{cases}$$
3. **Seat-Scoped Diagnostics and Structured Public Traces**: During execution, the driver records public speech per seat (`speech_by_seat`), non-speech public action summaries (`public_events`), and the combined public `transcript` inside `MatchRecord`. At termination, the environment emits a `SeatMatchMetrics` record for each seat independently, carrying wins, losses, Brier calibration sums, and arbitrary domain counters. This ensures that evaluation, anti-cipher gating, and post-mortem layers can attribute both speech and tactical outcomes strictly to candidate-controlled seats without ever conflating them with opponent mistakes.

```mermaid
sequenceDiagram
    participant Env as MultiAgentEnvPlugin
    participant Drv as Match Driver
    participant A as Seat 0 (Private World)
    participant B as Seat 1 (Private World)

    Env->>Drv: initial_observations() [all night events]
    Drv->>A: observe(filtered for seat_0)
    Drv->>B: observe(filtered for seat_1)

    loop Until plugin.is_terminal()
        Drv->>Env: current_stage()
        Env-->>Drv: StageSpec(kind, actors)
        loop For each actor in stage
            Drv->>Env: legal_actions(actor, stage)
            Drv->>A: decide(stage, legal_actions, context)
            A-->>Drv: TurnDecision(action_id, public_text)
        end
        Drv->>Env: apply(decisions)
        Env-->>Drv: ObservationEvent batch
        Drv->>A: observe(filtered for seat_0)
        Drv->>B: observe(filtered for seat_1)
    end

    Drv->>Env: seat_metrics()
    Drv->>A: finish_match(metrics[seat_0])
    Drv->>B: finish_match(metrics[seat_1])
```

---

## 1.5 Summary

CounterArc achieves domain-generality and epistemic rigor by separating *rules execution* from *epistemic reasoning*:
- Environment plugins define rules, legal actions, and scoped observations using universal value types.
- The match driver guarantees that no seat ever receives an observation outside its visibility scope.
- Each seat maintains an isolated epistemic world, laying the foundation for the dual-space belief tracking, coordination, speculative planning, and verified speech layers examined in Chapters 2–4.

---

## Study Questions

1. Why is prompt-level instruction ("pretend you do not know Seat 2's role") insufficient for epistemic safety compared to per-seat world isolation and scope-filtered delivery?
2. How does embedding `public_observation` likelihoods and `outcome_branches` inside `ActionCandidate` allow the core planner to perform lookahead without importing environment rules?
3. What is the epistemic difference between a `group` observation with members $\{1, 3\}$ and two separate `chain` observations sent individually to seat $1$ and seat $3$? (Hint: consider higher-order common knowledge needed for simultaneous coordination.)

---

## Implementation Pointers

- Universal value types: [`src/counterarc/core/types.py`](../../src/counterarc/core/types.py)
- Environment and participant protocols: [`src/counterarc/core/env_protocol.py`](../../src/counterarc/core/env_protocol.py)
- Scope-filtered match driver: [`src/counterarc/core/match.py`](../../src/counterarc/core/match.py)
- Static architectural boundary tests: [`tests/test_architecture_isolation.py`](../../tests/test_architecture_isolation.py)
