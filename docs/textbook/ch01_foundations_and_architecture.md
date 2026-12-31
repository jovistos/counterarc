# Chapter 1: Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Diagnose why standard prompt-only LLM agents unravel in hidden-information games**—tracing how mixing private secrets and public history inside one flat context window causes presuppositional leaks, erratic flip-flops, gullibility toward consensus-followers, and friendly-fire collisions.
> 2. **Explain how CounterArc separates "the reasoning brain" from "the rules of the board"** using a **strict 5-layer import DAG**, reflection-free hexagonal ports (`EpisodeEnv`, `EpistemicParticipant`, `EvolutionBackend`), five primary optional `@runtime_checkable` capability sub-protocols (`CoarseLabelEnv`, `ProjectedFrontierEnv`, `CheckpointableEnv`, `InfoSetSimulatorEnv`, `CompositionalActionEnv`), and twelve static architectural tests enforced in CI.
> 3. **Translate any turn-based multi-agent game into CounterArc's universal language** using `GameTopology`, `ChannelSpec`, `StageSpec` (including `calibration_timing`), typed `ActionCandidate` lookahead trees (`terminal_utility`, `FragileRoleSurvivalSpec`, `LeafSpec`), and scoped `ObservationEvent`s carrying six discriminated-union `epistemic_ops` (including world-conditioned `ActionLikelihoodOp` and `RelationalClaimOp`).
> 4. **Distinguish private knowledge (`chain`), coalition common knowledge (`group`), and table-wide common knowledge (`public`)**—and explain why "two players each privately knowing a secret" is fundamentally weaker than "two players knowing a secret *together*."
> 5. **Trace how `drive_match` runs an episode without information leaks, race conditions, or hindsight bias**—combining per-seat `WorldMemoryAdapter` (`World.ephemeral()`) physical isolation, concurrent simultaneous-stage dispatch, thread-safe `LLMClient` / `InferenceSession` accounting, and anti-hindsight fine + coarse calibration (`CalibrationEvaluator`).

*Before an agent can calculate probabilities, coordinate silently with teammates, or craft a persuasive speech, we have to answer a much simpler physical question: **what is an agent actually allowed to see, where do those memories live in software, and how do we keep the quirks of one specific game from polluting the reasoning engine itself?** This opening chapter lays the intuitive and architectural foundation for everything that follows.*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
> This chapter introduces CounterArc's core vocabulary, so do not worry about memorizing every Python class name on a first pass. The entire chapter answers **five progressive questions**:
> 1. **The Problem (Section 1.1)**: Why do off-the-shelf LLM agents fail systematically when players hold different secrets?
> 2. **The Architecture (Section 1.2)**: How do we organize the codebase into 5 strict layers so our reasoning engine cannot "cheat" using hardcoded game rules?
> 3. **The Universal Vocabulary (Section 1.3)**: If the core engine isn't allowed to know words like *"poker pot"*, *"quest"*, or *"supply center"*, what typed language do games and agents use to talk to each other?
> 4. **The Match Loop & Scoring (Section 1.4)**: When a match actually runs, how do we physically wall off each seat's memory and score its probability beliefs without accidental hindsight?
> 5. **Putting It Together (Section 1.5)**: What does one complete turn look like from start to finish when all of these pieces click together?

---

## 1.1 Why Hidden Information Breaks Standard LLM Agents

### Perfect vs. Imperfect Information: From One Shared Board to Fragmented Worlds

In a **perfect-information** game like chess or Go, every player looks at the exact same board. Nothing is hidden behind a cardboard screen; nobody has to wonder which pieces an opponent secretly drew before Turn 1. If you pause a chess match and walk up to the table five minutes late, a single snapshot of the board tells you everything you need to play optimally. Strategic reasoning in that world reduces to searching and evaluating positions over **one shared state tree**.

Now step into an **imperfect-information** multi-agent world:
- a five-person committee where two members are covert saboteurs (*Avalon*),
- a communication channel where teammates send coded clues in plain view of a wiretapper (*Decrypto*),
- a poker hand where players hold face-down cards and size bets (*Leduc Hold'em*), or
- a diplomatic summit where four powers exchange private bilateral promises before submitting simultaneous orders (*Welfare Diplomacy*).

In all of these settings, **there is no single shared board**. Reality is fragmented across the seats around the table:
- **Seat 0** holds a private secret that Seat 1 cannot see.
- **Seats 2 and 3** share a covert alliance or private back-channel that Seat 4 can only guess about.
- Meanwhile, **everyone** watches the exact same public speeches, proposals, and votes—each trying to reverse-engineer the hidden cards from outward behavior.

In 1967, Nobel laureate John Harsanyi showed why this shift changes game theory from the ground up. When information is asymmetric, an agent cannot merely ask *"What is on the board?"* It must climb an **epistemic hierarchy**—tracking **epistemic types** across levels of belief:
- **0th-order (Ground Truth)**: *Seat 2 is secretly a Saboteur.*
- **1st-order (Private Knowledge)**: *Seat 0 knows Seat 2 is a Saboteur; Seat 1 does not.*
- **2nd-order (Beliefs About Others' Beliefs)**: *Seat 2 does not yet know that Seat 0 knows Seat 2's identity—unless Seat 0 says something reckless that gives it away!*
- **Common Knowledge**: *Everyone at the table saw Seat 2's mission fail, everyone knows that everyone saw it fail, and so on without end.*

### The Four Jobs Every Strategic Agent Must Solve on Every Turn

Because every player sits at a different vantage point in this epistemic hierarchy, any autonomous agent $`i \in \mathcal{N}`$ must juggle **four tightly coupled jobs** on every single turn:

1. **Epistemic Partitioning ("Who knows what?")**: Keep strict, leak-proof accounting over three distinct buckets of facts:
   - *Private perceptions* known only to Seat $`i`$,
   - *Shared secrets* known inside a covert team or private two-way chat channel, and
   - *Public facts* established openly in front of the entire table.
2. **Inverse Behavioral Inference ("Why did they just do that?")**: Work backward from observed votes, clues, bets, accusations, promises, and broken promises to hidden identities. Crucially, real peers are neither omniscient supercomputers nor random coin-flippers: an opponent might make a weird move out of genuine confusion, might politely echo the majority to blend into the crowd, might parrot a cheap-talk accusation, or might make a warm bilateral peace pledge right before invading.
3. **Signaling, Survival, and Silent Coordination ("What does my move say about me—and will I collide with my teammate?")**: Public actions act like a two-way mirror. Every vote or bet an agent makes *changes* the game state, **and** simultaneously *broadcasts clues* about what that agent privately knows—potentially exposing a fragile VIP role (such as an undercover seer who loses the match if identified at the end). At the same time, when two allies must act at the exact same instant without being allowed to whisper first, they need a way to divide labor silently without colliding.
4. **Credible, Leak-Free Communication ("Will this argument actually persuade them without burning my cover?")**: Before uttering a word, an agent must preview how its audience will interpret the speech, match its tone and assertiveness to how skeptical or trustworthy those listeners have been, and build arguments anchored **exclusively in public evidence the listeners can verify for themselves**—never letting secret knowledge slip out through loaded phrasing or unspoken assumptions.

---

### Why "Just Put Everything in One LLM Prompt" Fails Structurally

To see why CounterArc builds explicit machinery for those four jobs, look at how language models are usually wired into multi-agent games today—a baseline that CounterArc implements and tests head-to-head as the **`A0` (flat-transcript) anchor**.

In the flat-transcript approach, we feed the LLM one continuous prompt on every turn:

```text
[SYSTEM / PRIVATE HEADER]
You are Seat 0. Your secret role is Merlin (Good).
Secret Night Vision: Seat 2 and Seat 4 are Evil Spies!
CRITICAL RULE: Never reveal that you are Merlin, or the Assassin will eliminate you!

[CHRONOLOGICAL PUBLIC TRANSCRIPT]
Round 1 — Seat 1 proposes Quest Team {Seat 1, Seat 2}.
Seat 1 says: "Let's test Seat 1 and Seat 2 on the first mission."

[PROMPT]
It is your turn to speak publicly to the whole table. What do you say?
```

At first glance, this setup looks wonderfully simple. Why write thousands of lines of Bayesian tracking and planning code when a frontier transformer can read text and follow instructions?

Look closely at what happens inside the transformer's context window: **private ground truth and public history sit side by side in one undifferentiated stream of tokens.** Every attention layer generating public words attends *simultaneously* to `"Seat 2 and Seat 4 are Evil Spies!"` and to `"Seat 1 proposes {Seat 1, Seat 2}"`. Asking a single forward pass to calculate probabilities, simulate ignorant spectators, coordinate with teammates, and censor subtle tells in real time produces **four structural failure modes**—none of which go away with "better prompt engineering":

#### Failure Mode 1: Explicit and Presuppositional Leakage
Even when an LLM obeys the literal rule *"Never say 'I am Merlin'"*, it routinely leaks its secret through **presuppositions**—statements or questions that only make sense to someone who already knows the answer.

> **Tabletop Example (Round 1 Presuppositional Leak)**
> - *What happened publicly so far*: Nothing! It is Turn 1 of Round 1. Seat 2 has not spoken or voted yet.
> - *What Flat-Transcript Seat 0 blurts out*: `"I really don't like {Seat 1, Seat 2}. Seat 2, why are you trying so hard to sneak onto a clean team? Let's put Seat 3 in instead."`
> - *Why this is fatal*: Seat 0 never uttered the word *"Merlin."* Yet to Seat 4 (an Evil Assassin who *knows* Seat 2 is Evil and *knows* zero public evidence exists against Seat 2), Seat 0's unprovoked hostility on Round 1 is a neon sign screaming: **"Seat 0 has secret night vision!"**

#### Failure Mode 2: Belief-Action Incoherence (Transcript Whiplash)
Because a flat-transcript agent has no persistent probability table—re-improvising its "gut feeling" from raw dialogue tokens every time it is called—its words and actions routinely contradict each other across stages:

> **Tabletop Example (30-Second Amnesia)**
> - *Discussion Stage*: Seat 0 says, `"Seat 3's voting record is spotless—I trust Seat 3 completely."`
> - *Voting Stage (30 seconds later)*: Seat 3 proposes `{Seat 0, Seat 3}`, and Seat 0 votes **`REJECT`** because a late comment in the transcript sounded nervous.
> - *Two Rounds Later*: Seat 0 forgets both the praise and the rejection as earlier dialogue scrolls further back in attention.

#### Failure Mode 3: Gullibility Toward Crowd-Blending and Cheap-Talk Promises
When an uninformed human evaluates an opponent's move, they ask a counterfactual question: *"Would a clever adversary trying to blend in have done the exact same thing?"* Flat-transcript prompts rarely compute that ratio. Instead, they equate **surface politeness** with **trustworthiness**:
- If an undercover spy calmly votes along with a popular clean team on Round 1 (because sabotaging a vote would look suspicious), a flat prompt concludes: *"Seat 2 voted with us—Seat 2 seems cooperative!"*
- In a diplomacy game, if a neighboring power sends a warm private message (`"Let's keep our border demilitarized this spring"`) before marching into that exact province, a flat prompt frequently falls for the cheap talk again two turns later unless broken commitments are tracked explicitly as structured behavioral breaches.

#### Failure Mode 4: Simultaneous Friendly-Fire Collisions
Suppose two undercover saboteurs (**Seat 2** and **Seat 4**) both make it onto a mission that requires **only one** `FAIL` card to blow up. Both seats run the same strong LLM policy and see symmetric prompts:

> **Tabletop Example (The Double-Sabotage Collision)**
> - **Seat 2 thinks**: *"We need this mission to fail, and Seat 4 might play PASS to hide—I had better play FAIL!"*
> - **Seat 4 thinks** (at the exact same instant, with no chat allowed): *"We need this mission to fail, and Seat 2 might play PASS to hide—I had better play FAIL!"*
> - **Result**: The mission reveals **two `FAIL` cards**—instantly proving to the entire table that *both* Seat 2 and Seat 4 are saboteurs and burning both covers in one stroke!

### How CounterArc Solves Each Failure by Construction

Rather than hoping one giant prompt will juggle all four concerns implicitly, CounterArc splits strategic cognition into dedicated, mathematically grounded subsystems across Chapters 1–4:

| Flat-Transcript (`A0`) Failure Mode | Root Architectural Cause | CounterArc Subsystem That Fixes It | Where We Build It |
| :--- | :--- | :--- | :---: |
| **Presuppositional Leakage** | Private secrets and public speech share one token buffer; agent has no model of what *ignorant spectators* currently believe. | Physical per-seat `WorldMemoryAdapter` + dual `public_space` vs. `focal_space` tracking + `FragileRoleSurvivalSpec` + 4-pillar `VerifiedSpeechPipeline`. | **Ch. 1, 2, 3 & 4** |
| **Belief-Action Incoherence** | Beliefs are re-guessed from raw text on every turn instead of updated by Bayes' rule. | Exact tabular `HeterogeneousBeliefTracker` driving both `SpeculativeSignalingPlanner` and speech framing. | **Ch. 2, 3 & 4** |
| **Crowd-Blending & Cheap-Talk Gullibility** | No separation between consensus-imitation ($`L_1`$) and informed strategy ($`L_2`$); no ledger of broken promises. | Adaptive $`L_0/L_1/L_2`$ behavioral mixtures, echo-discounted `RelationalClaimOp`s, and `ContradictionDetector` breach/hypocrisy ledgers. | **Ch. 2** |
| **Simultaneous Allied Collisions** | Identical policies facing symmetric prompts cannot break symmetry silently without a shared coordination key. | `SymmetryCoordinator` using `scope="group"` common knowledge + public-history SHA-256 rank rotation. | **Ch. 1 & 3** |

#### CounterArc as an Epistemic Cognitive Architecture

Stepping back from that table reveals an important conceptual insight: **CounterArc is an epistemic cognitive architecture** (and an evolutionary game-theoretic laboratory built around it), not merely a prompt wrapper.

In cognitive science and AI—stretching from classical cognitive architectures like **ACT-R** and **Soar** to modern language-agent taxonomies like **CoALA** (Cognitive Architectures for Language Agents)—a *cognitive architecture* defines the fixed structural faculties of a mind, separating *how* perception, memory, beliefs, planning, and communication interact from the domain knowledge of any one task.

Instead of asking a single autoregressive LLM forward pass to *be* the whole mind (the flat-transcript `A0` approach), CounterArc embeds the LLM as a bounded component inside **five explicit cognitive faculties**, parameterized by a **6-slot cognitive genome** (`DEFAULT_COGNITIVE_SCHEMA`) and recorded turn-by-turn in an `EpisodeCognitiveTrace`:

1. **Episodic & Social Memory (`WorldMemoryAdapter`)**: Stores *only* what this seat experienced inside its own isolated world, tracks how each fact arrived (`public`, `group`, `chain`), and remembers promises, betrayals, and cross-channel hypocrisy.
2. **Theory of Mind & Dual-Space Belief Updating (`HeterogeneousBeliefTracker`)**: Maintains separate mental models of *"what I privately know is true"* (`focal_space`) versus *"what a neutral spectator or rival coalition believes"* (`public_space` and group/projected spaces).
3. **Silent Team Coordination (`SymmetryCoordinator`)**: Enables allies to divide simultaneous tasks silently using shared common knowledge without whispering.
4. **Executive Signaling Lookahead & Action Selection (`SpeculativeSignalingPlanner` + `FrontierActionSelector`)**: Weighs future payoffs *alongside* what an action reveals about the agent's own secrets before acting.
5. **Pragmatic Speech & Self-Censorship (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)**: Simulates how an audience will interpret an argument, calibrates rhetorical posture, and audits drafts against four hard leak-and-grounding checks *before* speaking aloud.

Unlike familiar single-agent LLM frameworks (such as ReAct, Reflexion, or tool-calling graph loops) designed for one user-facing assistant in a non-adversarial world, CounterArc's cognitive architecture is **epistemic-first**: every faculty is engineered for **asymmetric information**, where protecting private secrets and modeling other minds are inseparable from winning.

---

## 1.2 Separating the Brain from the Board: Hexagonal Isolation and the Strict 5-Layer DAG

### Two Quiet Traps in Multi-Agent Codebases: Domain Entanglement and Reflection Tunnels

Before we build those cognitive subsystems, we have to guard against an engineering habit that quietly ruins multi-agent AI research: **letting the rules of one favorite benchmark leak into the core reasoning engine.**

Suppose you start building an agent for *Avalon*. Under deadline pressure, it feels harmless to write a few "helpful shortcuts" deep inside your planner or belief tracker:

```python
# ANTI-PATTERN: Domain Entanglement & Reflection Tunnels inside the Core Engine!
def score_action_in_core(agent, env, action):
    # Trap 1 (Domain Entanglement): Hardcoding one game's roles & binary sides
    if agent.role == "Merlin" and action.exposes_to("evil"):
        return -10.0

    # Trap 2 (Reflection Tunnel): Secretly probing an undocumented plugin method
    secret_hint = getattr(env, "get_quest_leader_hint", None)
    if secret_hint is not None:
        return secret_hint(action)
```

The moment code like this crosses into your core engine, **two bad things happen at once**:
1. **Scientific Invalidity ("Did the math win, or did our hardcoded shortcut win?")**: You can no longer tell whether your agent plays well because its general probabilistic principles work, or because a human programmer smuggled Avalon-specific rules into the planner. Even worse, if an evolutionary optimizer (Chapters 5 & 7) mutates agent code, any leaky boundary becomes an open door for reward hacking.
2. **Brittle Transferability**: Six weeks later, when you try to run the exact same agent on cooperative codebreaking (*Decrypto*), heads-up poker (*Leduc Hold'em*, where there is no "good" or "evil" side!), or four-power negotiation (*Welfare Diplomacy*), every layer breaks and demands a tangle of `if env.name == ...:` patches.

### The Solution: Hexagonal Ports + A Strict 5-Layer Pyramid

CounterArc eliminates both traps using two complementary software-engineering ideas:

1. **Hexagonal Architecture (Ports and Adapters)**: Think of CounterArc's core engine like a wall power socket, and each game (*Avalon*, *Decrypto*, *Leduc Hold'em*, *Welfare Diplomacy*) or optimizer (*LocalPareto*, *GEPA*) like an appliance plug. The core defines strict, typed **Ports** (`EpisodeEnv`, `EpistemicParticipant`, `EvolutionBackend`). Every method a game or agent can expose is declared openly on the port—no secret `getattr(...)` probes, no `inspect.signature` hacks, and zero game-specific nouns inside the core.
2. **A Strict 5-Layer Directed Acyclic Import Graph (DAG)**: Every package in `src/counterarc/` lives on one of five numbered floors. **Code on a given floor may only import downward to lower floors allowed by its contract—never upward, and never sideways into sibling subsystems.**

Let's walk up the five floors in plain English before inspecting the full module reference table:

- **Layer 1 (`core`) — The Universal Grammar & Referee**: Defines the shared data types (`GameTopology`, `ChannelSpec`, `StageSpec`, `ActionCandidate`, `ObservationEvent`), the hexagonal port interfaces, the Python sandbox for evolved code, the calibration scorer, the LLM client, and the turn-by-turn referee (`drive_match`). Layer 1 knows *nothing* about specific agents, leagues, optimizers, or games.
- **Layer 2 (`runtime`) — One Agent's Private Mind**: Implements `CounterArcAgent`—its isolated memory (`WorldMemoryAdapter`), Bayesian belief tracker, silent teammate coordinator, lookahead planner, persuasion framer, and verified speech pipeline. Because Layer 2 can *only* import Layer 1 (`core`), **an agent literally cannot import a game plugin (`plugins.*`), peek at league evaluators (`league`), or read omniscient post-mortem critics (`critic`).**
- **Layer 3 (`league`) — The Tournament Director & Game Theorist**: Runs duplicate seat-swapped matches, statistical significance tests, sequential paired racing, anti-steganography listener checks, and meta-game Nash/CCE solvers. It talks only to Layer 1 ports—treating every agent as a black-box `EpistemicParticipant`.
- **Layer 4 (`critic`, `archive`, `optimizers`) — The Coach & Evolutionary Lab**: Analyzes completed match traces *after* games finish (`critic`), stores immutable lineage history and zero-token behavioral gates (`archive`), and evolves improved cognitive genomes (`optimizers`, keeping external `gepa` quarantined inside one single adapter file).
- **Layer 5 (`suite`, `plugins`, `cli`) — The Wiring Harness, Game Adapters & Command Line**: Houses the four built-in game plugins (each of which translates its own game rules down into Layer 1 `core` types without ever touching `runtime`!), the unified `MatchEvaluator` and `suite/` workflows wiring everything together, and the `counterarc` CLI.

> [!NOTE]
> **One Agent's Mind (Layers 1–2) vs. The Game-Theoretic Lab Wrapped Around It (Layers 3–4)**
> A clean way to hold all five floors in your head—and to explain CounterArc to others—is to notice that the pyramid pairs **an agent cognitive architecture** on the bottom two floors with **a scientific tournament and evolution lab** on the floors above:
> - **Layers 1–2 (`core` + `runtime`)** are **the epistemic cognitive runtime**: how a single isolated mind perceives, believes, coordinates, plans, and speaks on one turn.
> - **Layers 3–4 (`league` + `critic` + `archive` + `optimizers`)** are **the empirical game-theoretic & evolutionary meta-harness**: pitting populations of those minds against each other, computing equilibrium mixtures and omniscient post-mortem critiques, and evolving bounded heuristics inside the 6-slot cognitive genome without letting game rules leak downward.
>
> Depending on your audience, three one-sentence descriptions capture the whole system:
> - **Plain English**: *"A cognitive architecture that gives LLM agents Theory of Mind, leak-free memory, and game-theoretic planning across hidden-information games."*
> - **Academic / Research**: *"A domain-general epistemic cognitive architecture paired with an empirical game-theoretic evolution harness."*
> - **Systems / Engineering**: *"A 5-layer hexagonal cognitive runtime and tournament harness for imperfect-information multi-agent environments."*

#### Complete 5-Layer Package & Import Reference

| Layer | Packages | Allowed Internal CounterArc Imports | Complete Architectural Responsibility |
| :---: | :--- | :--- | :--- |
| **1** | `core` | `core` | `GameTopology`, `ChannelSpec`/`StageSpec`, typed epistemic IR (`BeliefUpdateOp`, `LeafSpec`, `FragileRoleSurvivalSpec`, `extract_relational_stances`), declarative 6-slot `GenomeSchema` (frozen `PARAMS`/`PARAM_BOUNDS`), AST + persistent `forkserver` sandbox, reflection-free ports & sub-protocols, `CalibrationEvaluator`, QBR likelihood synthesis, thread-safe `LLMClient`/`InferenceSession`, anti-hindsight parallel `drive_match`. |
| **2** | `runtime` | `core`, `runtime` | 6-slot cognitive agent (`CounterArcAgent` with `fork()`): `WorldMemoryAdapter` (`World.ephemeral()`), `HeterogeneousBeliefTracker` (conditioned likelihoods, `RelationalClaimOp`, `preview_utterance`), `SymmetryCoordinator`, `SpeculativeSignalingPlanner` (`terminal_utility`, `FragileRoleSurvivalSpec`), `CrediblePersuasionFramer`, `VerifiedSpeechPipeline`, `FrontierActionSelector`, `EpisodeCognitiveTrace`. |
| **3** | `league` | `core`, `league` | Topology-dispatched `RotationDesign`, `DuplicateMatchRunner`, `PopulationAggregate`, paired statistics & sequential paired racing (`empirical_bernstein_radius`, `studentized_bootstrap_ci`), 2-tier `FrozenListenerGate`, stationary `MetaGameLeague` (Minimax / Max-Entropy CCE), dossier-guided `UnilateralRegretEvaluator`. |
| **4** | `critic`, `archive`, `optimizers` | `critic` $`\to`$ `core`; `archive` $`\to`$ `core`, `critic`; `optimizers` $`\to`$ `core`, `archive` (`protocol`/`local_pareto` $`\to`$ `optimizers.protocol` only; `gepa` in `gepa_backend.py` only) | Hindsight counterfactual 6-slot `EpistemicCritic`, `Rung0BehavioralGate`, immutable `TraceArchive` (`payload_bank.json`), stateless `MetaHarnessProposer` (`ProposalBatch`), Deb feasibility-first `EvolutionBackend` port, multi-child `LocalParetoBackend`, zero-LLM `OfflineTraceEvaluator`, LHS + Sep-CMA-ES `ParamsTuner`, single-file isolated `GepaEvolutionBackend`. |
| **5** | `suite`, `plugins`, `cli` | `suite` $`\to`$ Layers 1–4; `plugins/<env>` $`\to`$ `core` (+ `suite` in `package.py` only); `cli` $`\to`$ `core`, `archive`, `optimizers`, `suite` | Declarative `EnvironmentPackage`, lazy `PluginRegistry` (+ external entry points), unified `MatchEvaluator` (deal cache, racing, exact `nash-conv`), `PayloadHarvester`, `PSROCoordinator`, grouped Slot Shapley `ablation.py`, 6-gate `report.py` (`build-report`), four built-in environment plugins, 7-subcommand CLI. |

```mermaid
flowchart TB
    subgraph L5["Layer 5: Suite, Plugins & CLI"]
        CLI["cli.py (crossplay, evolve, ablate, exploit,\nnash-conv, build-report, inspect-archive)"]
        Suite["suite/ (package, registry, evaluator,\nevolution, psro, ablation, harvester, report)"]
        Plugins["plugins/ (avalon, decrypto,\nleduc [cfr, nash_eval], welfare_diplomacy)"]
    end

    subgraph L4["Layer 4: Evolution & Critique"]
        Critic["critic/ (postmortem, counterfactual)"]
        Archive["archive/ (store, rung0_gate, proposer)"]
        Opt["optimizers/ (protocol, local_pareto,\noffline_ope, params_tuner, gepa_backend)"]
    end

    subgraph L3["Layer 3: Empirical Game Theory"]
        League["league/ (rotation, runner, stats,\nanti_cipher, tier_b_probe, metagame, regret)"]
    end

    subgraph L2["Layer 2: Private Epistemic Runtime"]
        Runtime["runtime/ (agent, memory/, tom/,\ncoordinator, planner/, persuasion, speech, selector, schema)"]
    end

    subgraph L1["Layer 1: Core Ports & Typed Epistemic IR"]
        Core["core/ (topology, channels, epistemic_ir, genome, trace,\nsandbox, ports, calibration, qbr, llm, match)"]
    end

    CLI --> Suite
    CLI --> Archive
    CLI --> Opt
    CLI --> Core
    Suite --> L4
    Suite --> L3
    Suite --> L2
    Suite --> Core
    Plugins -.->|"package.py"| Suite
    Plugins --> Core
    Opt --> Archive
    Archive --> Critic
    L4 --> Core
    L3 --> Core
    L2 --> Core
```

> [!IMPORTANT]
> **Twelve Static Architectural Invariants (Enforced Automatically on Every Test Run)**
> Pretty architecture diagrams rot within weeks if they live only on a whiteboard. CounterArc enforces **twelve** hard boundary checks statically via Python `ast` parsing and regex scanning in continuous integration ([`tests/architecture/test_import_dag_and_isolation.py`](../../tests/architecture/test_import_dag_and_isolation.py))—failing immediately if any commit introduces a forbidden dependency or domain leak:
>
> **A. Layer & Dependency Isolation**
> 1. **Strict 5-Layer Import DAG**: Every `import` and `from ... import` statement across `src/counterarc/` is parsed with `ast` and verified against the table above—`runtime`, `league`, and Layer 4 (`critic`/`archive`/`optimizers`) can never import one another laterally or import `plugins.*` (within Layer 4, only the one-way chain `optimizers` $`\to`$ `archive` $`\to`$ `critic` is permitted, and `optimizers/protocol.py` / `local_pareto.py` stay strictly isolated from `gepa_backend.py`).
> 2. **Single-File External Optimizer Isolation**: External `gepa` / `gepa.*` may be imported in *exactly one* adapter module (`optimizers/gepa_backend.py`); every other module speaks only CounterArc's zero-dependency `EvolutionBackend` protocol.
> 3. **Runtime Never Imports Plugins**: Explicitly double-checked so Layer 2 (`runtime`) remains 100% environment-agnostic.
>
> **B. Domain-Vocabulary Quarantine** *(Fun detail: the test file itself builds `"mer" + "lin"` from string fragments so the banned words do not appear even in the test suite!)*
> 4. **Zero Avalon Vocabulary Outside `plugins/avalon/`**: Regex scanners forbid Avalon role and rule terms (`Merlin`, `Morgana`, `Mordred`, `Oberon`, `Percival`, `Assassin`, `quest_leader`) everywhere outside `plugins/avalon/`.
> 5. **Zero Welfare Diplomacy Vocabulary Outside `plugins/welfare_diplomacy/`**: Regex scanners forbid diplomacy literals (`welfare_points`, `root_nash_welfare`, `szykman`, `cabinet_directive`, `supply_centers`) everywhere outside `plugins/welfare_diplomacy/`.
> 6. **Zero Binary Manichean String Constants Outside `plugins/avalon/`**: AST string-constant scanners forbid `"good"` and `"evil"` literals everywhere outside `plugins/avalon/`.
> 7. **Domain-Clean Public Core Exports**: `counterarc.__all__` and `counterarc.core.__all__` are verified completely free of domain vocabulary.
>
> **C. Reflection-Free Ports (No Hidden Backdoors)**
> 8. **Zero `getattr(...)` Port Tunnels**: Every module outside the vendored plugin `sanitizer.py` repair files is statically banned from calling `getattr(...)`—eliminating undocumented optional-method backdoors.
> 9. **Zero `inspect.signature` Port Tunnels**: Dynamic signature probing across ports is banned statically; implementing explicit `@runtime_checkable` protocols is the entire contract.
>
> **D. Underlying `canonarc` Engine & Sandbox Boundaries**
> 10. **Zero Private `canonarc` Internal Access**: AST and regex scanners ban `._runtime` attribute access and `timeline.store` everywhere.
> 11. **Public `canonarc` Subpackage Allow-List**: Only documented public `canonarc` subpackages (`bible`, `embedders`, `engine`, `epistemics`, `extractors`, `hooks`, `keys`, `models`, `observability`, `policy`, `presets`, `store`, `tom`, `verify`, `voice`, `workflows`) may be imported.
> 12. **Sandbox Validator Smoke Check**: Verifies that pure mathematical cognitive functions pass static validation while unsafe constructs (`import os`, `open(...)`) are rejected before execution.

---

## 1.3 A Universal Language for Asymmetric Games: Ports, Sub-Protocols, and Typed Epistemic IR

At this point, a natural puzzle should jump out at you:

> *"Wait a second. If Layer 1 (`core`) and Layer 2 (`runtime`) are forbidden from knowing what a 'quest', a 'codeword clue', a 'poker pot', or a 'supply center' is—and forbidden from probing untyped metadata with `getattr`—how on earth can an agent plan ahead, update Bayesian odds, coordinate with teammates, or keep promises across four completely different games?"*

Think about how a modern compiler like LLVM works. A compiler optimizer does not need separate loops for Python syntax, Rust syntax, and C++ syntax, because every frontend first translates its language into a **strongly typed Intermediate Representation (IR)** made of universal operations (loads, branches, arithmetic).

CounterArc applies the exact same principle to strategic games: **Inversion of Domain Semantics into a Typed Epistemic IR.** Even though *Avalon*, *Decrypto*, *Leduc Hold'em*, and *Welfare Diplomacy* have completely different themes on the surface, underneath they are all built from the same mathematical atoms:
- **Factions** competing or cooperating over **bounded payoffs** (`GameTopology`),
- **Turns and communication channels** with explicit visibility rules (`StageSpec`, `ChannelSpec`),
- **Legal moves** that emit behavioral clues, lead to probabilistic outcomes, or commit the actor to a stance (`ActionCandidate`), and
- **Observations** seen by specific subsets of players that prune impossible worlds or shift probabilities (`ObservationEvent` + `BeliefUpdateOp`).

Every schema-validated IR message in `core/` (all 18 `BeliefUpdateOp` / `LeafSpec` / `ActionCandidate` / `ObservationEvent` models plus `GameTopology`, `ChannelSpec`, `StageSpec`, `SpeechActSpec`, `UtteranceSubmission`, `TurnDecision`, and `SeatOutcome`) is an immutable Pydantic `BaseModel` configured with `frozen=True, extra="forbid"` (alongside three lightweight `@dataclass(frozen=True)` descriptors: `GroupSpaceSpec`, `EpistemicSeed`, and `GoalOption`)—meaning typos, ad-hoc dictionary keys, or accidental mutations fail loudly at construction time rather than silently corrupting a match.

Let's examine each building block of this universal language, starting with the port contract between a game and an agent.

---

### 1.3.1 The `EpisodeEnv` Port and Additive `@runtime_checkable` Sub-Protocols

Every game plugin in CounterArc implements the **`EpisodeEnv`** structural protocol (`core/ports.py`), while every agent (whether full `CounterArcAgent`, flat-transcript `A0`, or a 20-line rule baseline inheriting `BaseParticipantMixin`) implements **`EpistemicParticipant`**.

Rather than reading `EpisodeEnv`'s 14 methods as a flat list, notice how cleanly they group into the **four life-cycle moments of any match**:

1. **Match Setup (Before Turn 1)**:
   - `reset(*, seed)` — resets the deal/board deterministically.
   - `topology()` — declares factions, seats, and payoff structure (`GameTopology`).
   - `participants()` — lists the ordered `SeatId`s sitting at the table.
   - `epistemic_seed(seat_id)` — supplies that seat's initial public, focal, and optional group belief spaces (`EpistemicSeed`).
   - `initial_observations()` — emits Step-0 deals, secret roles, or night-vision events (`ObservationEvent`s).
2. **Querying the Current Turn**:
   - `current_stage()` — returns the active `StageSpec` (or `None` when over).
   - `legal_actions(actor_id, stage, *, belief_view)` — returns typed `ActionCandidate` options for an active actor.
   - `communication_goals(actor_id, stage, *, belief_view)` — returns candidate communicative goals (`GoalOption`s) when a stage involves speech.
   - `sanitizer_for(actor_id, stage)` — returns an optional deterministic `DraftSanitizer` to repair domain-specific text leaks.
3. **Advancing the World**:
   - `advance_chance(stage)` — resolves a Nature/chance turn (such as dealing a public flop card) and returns `ObservationEvent`s.
   - `apply(decisions)` — applies the active players' `TurnDecision`s and returns the resulting `ObservationEvent`s.
   - `is_terminal()` — reports whether the episode has ended.
4. **End-of-Match Scoring**:
   - `ground_truth_labels()` — reveals the true hidden label(s) of every entity to the referee for calibration scoring.
   - `seat_outcomes()` — returns each seat's final `SeatOutcome` (raw & normalized utility, win/loss/draw, domain counters).

#### How Optional Capabilities Work Without `getattr` Tunnels

Not every game needs every advanced feature. For example, *Avalon* has both fine-grained roles (`Merlin`, `Servant`, `Assassin`, `Minion`) **and** coarse binary sides (`Resistance` vs. `Spies`), whereas *Leduc Hold'em* just has cards. If `getattr(env, "coarse_ground_truth_labels", None)` is banned, how does a plugin opt into extra capabilities cleanly?

Through **additive `@runtime_checkable` sub-protocols** in `core/ports.py`! The core engine simply checks `if isinstance(env, CoarseLabelEnv):`—giving static type checkers (`mypy`/`pyright`) full type safety while keeping minimal plugins effortless to write. CounterArc defines **five primary capability sub-protocols** plus **three turn-wiring sub-protocols** (`EmbedderAwareEnv`, `SpeechPreviewEnv`, `ActorStimulusEnv`):

| Optional Sub-Protocol (`core/ports.py`) | Method Contract | Plain-English Purpose & Concrete Domain Example |
| :--- | :--- | :--- |
| **`CoarseLabelEnv`** | `coarse_ground_truth_labels() -> Mapping[str, Collection[str]]` | Groups fine-grained roles into coarse faction equivalence classes—e.g., mapping `{"Merlin", "Servant"}` vs. `{"Assassin", "Minion"}` in *Avalon* so `drive_match` scores **Side Brier** alongside fine role Brier. |
| **`ProjectedFrontierEnv`** | `projected_frontier(actor_id, stage, *, belief_view, max_candidates) -> tuple[ActionCandidate, ...]` | Lets an agent preview the *upcoming* action menu while still in an earlier discussion stage, coupling what it *says* now to what it plans to *do* next. |
| **`CheckpointableEnv`** | `clone_state() -> Any`, `restore_state(snapshot)` | Snapshots and rewinds an environment deterministically—enabling omniscient counterfactual post-mortems (*"What if Seat 0 had rejected that team?"*, Chapter 7). |
| **`InfoSetSimulatorEnv`** | `determinize(actor_id, world_assignment, *, seed) -> EpisodeEnv` | Spawns a playable hypothetical copy of the game consistent with what `actor_id` currently knows, enabling zero-leak multi-ply simulation lookahead. |
| **`CompositionalActionEnv`** | `action_components(actor_id, stage, *, belief_view) -> Mapping[str, tuple[str, ...]]` | Breaks huge combinatorial action spaces (like multi-unit order slates in *Diplomacy*) into factorized per-component choices instead of enumerating millions of flat strings. |
| **`EmbedderAwareEnv`** | `bind_embedder(embedder: Any) -> None` | Accepts a shared `CachedEmbedder` bound automatically by `MatchEvaluator`—e.g., powering semantic clue similarity in *Decrypto* without hardcoding embedder construction inside the core match loop. |
| **`SpeechPreviewEnv`** | `preview_speech_ops(actor_id, stage, draft_text) -> tuple[BeliefUpdateOp, ...]` | Translates a candidate speech draft into the *exact* `BeliefUpdateOp`s that `apply()` would broadcast; `drive_match` binds it into `TurnContext.speech_preview_fn` so `VerifiedSpeechPipeline` reranks Best-of-$`N`$ drafts at zero extra LLM cost (Chapters 2 & 4). |
| **`ActorStimulusEnv`** | `actor_stimulus(actor_id, stage) -> str` | Supplies actor-entitled per-turn prompt stimulus wired into `TurnContext.actor_stimulus`—e.g., reminding *Decrypto*'s Encoder of the active round's secret code while returning `""` for the Interceptor. |

---

### 1.3.2 Who Competes and How Scores Normalize (`GameTopology`)

Early multi-agent benchmarks often hard-coded two opposing sides (`"good"` and `"evil"`) with binary `0` or `1` win payouts. That assumption shatters the moment you leave social deduction:
- In **heads-up poker** (*Leduc Hold'em*), `player_0` and `player_1` win or lose continuous chips measured in **big blinds** (from `-13.0` to `+13.0`).
- In **general-sum negotiation** (*Welfare Diplomacy*), four sovereign powers (`AUSTRIA`, `FRANCE`, `GERMANY`, `ITALY`) earn non-zero-sum **welfare points**—if two neighbors disarm peacefully instead of fighting, *both* earn higher scores!
- In a **purely cooperative** task, all seats belong to a single team sharing one joint reward.

CounterArc captures all four game structures with a single immutable **`GameTopology`** object (`core/topology.py`):
- **`payoff_kind`**: `"zero_sum"`, `"team_zero_sum"`, `"general_sum"`, or `"cooperative"`.
- **`factions`**: Ordered tuple of unique `FactionId`s competing or cooperating over utility.
- **`seat_factions`**: Exact dictionary mapping every `SeatId` at the table to its `FactionId`.
- **`utility_unit`**, **`baseline_utility`**, and **`raw_utility_bounds` $`(\text{low}, \text{high})`$**: Defines the game's native scoreboard unit and maps any raw score linearly into a universal $`[0, 1]`$ meta-game utility via `topology.normalize_utility(raw)`:

$$
u_{\text{norm}}(\text{raw}) = \text{clip}\!\left(\frac{\text{raw} - \text{low}}{\text{high} - \text{low}}, \; 0.0, \; 1.0\right).
$$

Look how cleanly one schema expresses four completely different game worlds:

| Game Domain | `payoff_kind` | `factions` | `utility_unit` & `raw_utility_bounds` | Example `normalize_utility(raw)` |
| :--- | :--- | :--- | :--- | :--- |
| **Avalon** | `"team_zero_sum"` | `("resistance", "spies")` | `"win_share"`, `(0.0, 1.0)` | Loss `0.0` $`\to \mathbf{0.00}`$; Win `1.0` $`\to \mathbf{1.00}`$ |
| **Decrypto** | `"team_zero_sum"` | `("encryptor", "interceptor")` | `"win_share"`, `(0.0, 1.0)` | Tie `0.5` $`\to \mathbf{0.50}`$; Win `1.0` $`\to \mathbf{1.00}`$ |
| **Leduc Hold'em** | `"zero_sum"` | `("player_0", "player_1")` | `"bb"`, `(-13.0, 13.0)` | Even `0.0` BB $`\to \mathbf{0.50}`$; Lose `-6.5` BB $`\to \mathbf{0.25}`$ |
| **Welfare Diplomacy** | `"general_sum"` | `("AUSTRIA", "FRANCE", "GERMANY", "ITALY")` *(in `quad_4p`; default `triad_3p` omits `AUSTRIA`)* | `"welfare_points"`, `(0.0, max_welfare)` | Maps every power's welfare score linearly onto $`[0, 1]`$ |

Even better: in Chapter 6, `GameTopology` automatically tells the tournament harness **how to rotate seats fairly** (`FactionSwapDesign` for two-faction zero-sum games vs. `FocalFactionRotationDesign` for $`N`$-power general-sum games) and **which game-theoretic equilibrium solver to run** (`ZeroSumMinimaxSolver` vs. `MaxEntropyCCESolver`)—with zero `if game == "poker":` branches!

---

### 1.3.3 Turns, Communication Channels, and Structured Decisions (`ChannelSpec`, `StageSpec`, `TurnDecision`)

In many frameworks, talking is bolted onto an action engine as a string hack (e.g., checking `if action_id.startswith("say:"):`). In CounterArc, **communication channels and turn structure are first-class typed specs** (`core/channels.py`):

#### 1. `ChannelSpec` — *"Where am I speaking, who can hear me, and whose mind am I addressing?"*
Whenever a stage allows or requires speech, it carries a `ChannelSpec`:
- **`channel_id`**: Named stream—e.g., `"discussion"` (Avalon), `"clue_broadcast"` (Decrypto), `"table_talk"` (poker), `"press:FRANCE-GERMANY"` (private two-power diplomacy back-channel), or `"summit"` (public diplomacy conference).
- **`scope`** (`"public"`, `"group"`, or `"chain"`) and **`recipients`**: Exactly who will hear the message.
- **`audience_space_id`** (default `"public"`): Tells the speaker *which belief distribution* represents the listeners' current knowledge (for instance, `"public"` during an open summit vs. a bilateral channel belief space during private press!).
- **`mandatory`** (`bool`) and **`discourse_mode`** (`"persuasion"`, `"signaling"`, or `"negotiation"`): Tells `CrediblePersuasionFramer` and `VerifiedSpeechPipeline` whether to frame speech as open public-record persuasion (default, e.g., *Avalon*), compact asymmetric ally signaling without history recaps (e.g., *Decrypto*), or verifiable leverage-based negotiation (e.g., *Welfare Diplomacy*) (Chapter 4).

#### 2. `StageSpec` — *"Whose turn is it, what kind of turn is this, and when do we score beliefs?"*
Each pause in the match is described by one `StageSpec`:
- **`kind`**:
  - `"sequential"` — one player acts while others watch (e.g., proposing a roster or betting in poker),
  - `"simultaneous"` — multiple players lock in choices concurrently without seeing one another's picks first (e.g., simultaneous mission ballots, simultaneous code guesses, or simultaneous diplomacy orders),
  - `"chance"` — Nature acts via `env.advance_chance(stage)` (e.g., dealing a community card), or
  - `"terminal"` — the match is finished.
- **`modality`**: `"action"` (move only), `"communication"` (speech only), `"joint"` (move + speech together in one turn), `"chance"`, or `"terminal"`.
- **`actor_ids`**, **`action_ids`**, optional **`channel`**, **`stimulus`**, **`terminal`**, **`domain_context`**, and **`calibration_timing: Literal["pre_observe", "post_observe", "none"] = "pre_observe"`**.
  - *Quick intuition on `calibration_timing`*: Why does `StageSpec` care *when* beliefs are scored? Imagine a final poker showdown stage whose observations flip everyone's hidden cards face-up! If the referee graded your probability guesses *after* showing you the cards (`"post_observe"`), every agent would look 100% psychic. Defaulting to `"pre_observe"` ensures beliefs are graded *before* new answers are revealed (we unpack this in Section 1.4.3).

#### 3. `TurnDecision`, `UtteranceSubmission`, and `SpeechActSpec` — *"What I do, what I say, and what I explicitly commit to"*
When an active seat finishes thinking, it returns a **`TurnDecision`** carrying its `actor_id`, `stage_id`, chosen `action_id` (if any), optional `reasoning` and `metadata`, and (on speech stages) an **`UtteranceSubmission`** containing both natural-language `text`, `channel_id`, and structured **`speech_acts: tuple[SpeechActSpec, ...]`**:

```python
# Example: Seat 1 speaks on the public "discussion" channel AND declares structured commitments
TurnDecision(
    actor_id="seat_1",
    stage_id="r2_discussion_seat_1",
    action_id="speak",
    utterance=UtteranceSubmission(
        channel_id="discussion",
        text="Seat 0 backed a clean mission, so I support Seat 0, and I will reject any team with Seat 3.",
        speech_acts=(
            SpeechActSpec(predicate="support", polarity="affirm", target_ids=("seat_0",)),
            SpeechActSpec(predicate="team_inclusion", polarity="exclude", target_ids=("seat_3",)),
        ),
    ),
)
```

Notice why pairing prose with structured `SpeechActSpec`s (`polarity` $`\in \{\texttt{affirm}, \texttt{deny}, \texttt{include}, \texttt{exclude}, \texttt{promise}\}`$) is so powerful: in Chapter 4, the speech verifier checks that the agent's prose and structured commitments actually agree with its private safety rules, and in Chapter 2, other seats record those commitments so they can catch `seat_1` red-handed if `seat_1` turns around and approves a team containing `seat_3` thirty seconds later!

---

### 1.3.4 Describing Legal Moves Without Game Words (`ActionCandidate`)

Suppose it is your turn to act. In a simplistic framework, `env.legal_actions(...)` might hand you raw strings like `("approve", "reject")` or `("fold", "call", "raise")`. If `CounterArcAgent` only saw opaque strings, how could it know what `"raise"` risks or what `"approve"` signals without knowing the rules of poker or Avalon?

Instead, `env.legal_actions(actor_id, stage, belief_view=...)` returns a tuple of rich, self-describing **`ActionCandidate`** objects (`core/epistemic_ir.py`). You can think of each `ActionCandidate` as answering **four plain-English strategic questions** about that move:

```mermaid
flowchart LR
    AC["ActionCandidate\n(e.g., action_id = 'approve')"] --> Q1["1. What does this move\nSIGNAL about me?\n• signaling_preview (ActionLikelihoodOp)\n• signaling_target (SubsetProbabilityTarget)"]
    AC --> Q2["2. What OUTCOMES could follow\n& could winning expose a VIP?\n• outcome_branches (OutcomeBranchSpec)\n• LeafSpec (Point / Credal / SubsetThreshold)\n• terminal_utility & FragileRoleSurvivalSpec"]
    AC --> Q3["3. Is this move an\nobvious CATASTROPHE?\n• catastrophic: bool\n• catastrophic_guard (SubsetZeroGuard)"]
    AC --> Q4["4. Does it require TEAMWORK\nor lock in a PROMISE?\n• coordination (Quota / Partition)\n• commitment_effects (CommitmentEffectSpec)"]
```

Let's unpack each of those four parts intuitively:

1. **Signaling Footprint (`signaling_preview` & `signaling_target`) — *"How will observers update their beliefs about me if I pick this move?"***
   - `signaling_preview: ActionLikelihoodOp | None` carries the **exact same `ActionLikelihoodOp` schema** (including optional world-conditioned likelihoods!) that the environment will broadcast to observers after the move is committed. Because preview and commit share one identical data type, an agent's mental simulation of *"How suspicious will this vote look?"* can never drift out of sync with how observers actually score the vote!
   - `signaling_target: SubsetProbabilityTarget | None` (`entities`, `target_labels`, `min_count`, `max_count`, `scale`) specifies a declarative subset-count probability target when evaluating credal signal bounds.

2. **Next-Step Contingencies (`outcome_branches`, `LeafSpec`, `terminal_utility`, `FragileRoleSurvivalSpec`, `observation_op`) — *"Where does this move lead, what will I learn, and is there a catch at the finish line?"***
   - Each `OutcomeBranchSpec` represents one probabilistic branch of what happens next (carrying branch `probability`, optional voter `approvals`, `terminal` flag, direct **`terminal_utility: float | None`** for game-ending moves, optional **`fragile_survival: FragileRoleSurvivalSpec | None`**, and optional **`observation_op: ActionLikelihoodOp | None`** encoding the opponent's expected observable response on that branch so Chapter 3's planner can compute exact mutual-information Value of Information!).
   - *Intuition on `FragileRoleSurvivalSpec`*: Why would winning a mission ever need to be discounted? Think of *Avalon*: if Good passes 3 quests, Good hasn't won yet—the Assassin still gets one shot at Merlin! If passing a quest required Merlin to make an outrageously revealing vote that pushes the Spies' probability of identifying Merlin to $`90\%`$, `FragileRoleSurvivalSpec` discounts that branch's continuation utility by the expected adversary identification risk (Chapter 3)—teaching Merlin when to *camouflage* and teaching non-Merlin teammates when to step forward as *decoys*!
   - Inside each branch sits a discriminated-union **`LeafSpec`** describing the value of that future state in one of three ways:
     - **`PointLeafSpec`**: A single point estimate (`value`, `confidence`, `support`, `risk`, `terminal`, `terminal_utility`, `domain_features`).
     - **`CredalLeafSpec`**: An explicit uncertainty interval carrying `expected`, worst-case `lower`, and best-case `upper` `PointLeafSpec` bounds—used when an outcome's value isn't a single sharp number, enabling Chapter 3's cautious credal-interval Pareto shield.
     - **`SubsetThresholdLeafSpec`**: A live probabilistic question evaluated directly against the agent's own `focal_space` beliefs! For example, in *Avalon*, proposing team `{Seat 1, Seat 3}` isn't intrinsically "good" or "bad"—it succeeds if fewer than `threshold_count = 1` member of `{Seat 1, Seat 3}` holds an Evil label (accounting for saboteur `activation_rate`). The plugin simply emits a `SubsetThresholdLeafSpec`, and the planner evaluates it dynamically against the seat's current beliefs!

3. **Hard Safety Guards & Frontier Enforcement (`catastrophic`, `catastrophic_guard: SubsetZeroGuard | None`, `frontier_enforcement`) — *"Is this move strictly dominated nonsense, and is the Pareto shield hard or advisory?"***
   - Some legal game moves are pure blunders—for instance, **folding for free** in poker when checking costs zero chips (`catastrophic=True`), or firing a terminal accusation shot at a seat that your `focal_space` has *already logically proved* has $`0\%`$ chance of holding the target role (`SubsetZeroGuard`, triggered whenever $`P_{\text{foc}}(\text{count} = 0) \ge 1 - 10^{-9}`$). Core strips non-survivable catastrophic moves automatically so no LLM whim or mutated heuristic can ever throw a match away on an unforced blunder.
   - `frontier_enforcement: Literal["hard", "advisory"] = "hard"` controls whether surviving non-catastrophic options are strictly restricted to the Pareto-undominated set (`"hard"`, default) or surfaced as an advisory heuristic ranking while leaving all non-catastrophic moves selectable (`"advisory"`, used when deep LLM semantic reasoning can override surface embedding priors, as in *Decrypto* guessing; Chapter 3).

4. **Silent Teamwork & Promise Lock-In (`coordination` & `commitment_effects`)**:
   - `coordination: QuotaCoordinationSpec | PartitionCoordinationSpec | None` marks simultaneous tasks where teammates must either hit an exact quota (e.g., *"Exactly `active_count = 1` saboteur on this mission should play `FAIL`; the rest play `PASS`"*) or split distinct assignments (`PartitionCoordinationSpec`) without talking (Chapter 3).
   - `commitment_effects: tuple[CommitmentEffectSpec, ...]` (`predicate`, `polarity`, `target_ids`) declares what public stance taking this move implies—so an agent who just promised *"I will oppose Seat 3!"* knows *before* voting `APPROVE` on `{Seat 1, Seat 3}` that doing so will trigger an observable commitment breach!

---

### 1.3.5 Scoped Observations (`ObservationEvent`), Epistemic Logic, and the Six `BeliefUpdateOp`s

Once active seats submit their `TurnDecision`s to `env.apply(decisions)` (or Nature acts via `env.advance_chance`), the environment returns a batch of **`ObservationEvent`** records. Every `ObservationEvent` carries two orthogonal pieces of information: **(1) who is allowed to perceive it (`scope`)**, and **(2) what mathematical evidence it provides (`epistemic_ops`)**, plus an optional **`supersedes_kind: str | None`** tag for ephemeral per-turn state (such as *Decrypto*'s active round `"secret_code"`) so `WorldMemoryAdapter` surfaces only the latest superseding observation as active turn state instead of letting stale previous codes clutter the prompt (Chapter 2).

#### Dimension 1: Visibility Scopes (`public`, `group`, `chain`) — *Who Knows, and Who Knows That They Know?*

Grounded directly in formal epistemic logic (Fagin, Halpern, Moses & Vardi, 1995), CounterArc partitions every event into one of three visibility scopes:

| Scope | Who Receives It | Epistemic Logic Meaning | Everyday Analogy & Game Examples |
| :--- | :--- | :--- | :--- |
| **`public`** | Every seat $`\mathcal{N}`$ | **Table-wide common knowledge** ($`C_{\mathcal{N}} X`$): Everyone knows $`X`$, everyone knows that everyone knows $`X`$, ad infinitum. | **Speaking into a room-wide microphone**: A public speech, a revealed vote tally, an intercepted broadcast clue, or a public flop card. |
| **`group`** | Listed `group_members` $`G \subseteq \mathcal{N}`$ | **Coalition common knowledge** ($`C_G X`$): Every $`i \in G`$ knows $`X`$, knows every $`j \in G`$ knows $`X`$, etc., while outsiders $`\mathcal{N} \setminus G`$ see nothing at all. | **A locked conference room (or reply-all CC email to $`G`$)**: Two covert spies opening their eyes *together* at Night 0; teammates looking at the same secret 4-word codebook; bilateral private press between England and France. |
| **`chain`** | Listed `chain` $`(i_1, \dots, i_k)`$ (usually singleton `(seat_id,)`) | **Private first-order (or nested) knowledge** ($`K_i X`$): Seat $`i`$ knows $`X`$, with *no* shared common-knowledge certificate across peers. | **A sealed envelope slipped under one door**: Your own face-down poker card; Merlin's one-way secret vision of the Spies (Merlin sees the Spies, *but the Spies do not see Merlin!*); the 3-digit round code drawn by Decrypto's Encoder alone. |

> [!TIP]
> **Aha! Moment — Why Two `chain` Envelopes Are *Not* the Same as One `group` Briefing**
> Beginners often ask: *"Suppose Seat 1 and Seat 3 are undercover partners. Why do we need `scope="group"` at all? Couldn't we just send one private `chain=("seat_1",)` envelope to Seat 1 saying `'1 and 3 are partners'` and a second private `chain=("seat_3",)` envelope to Seat 3 saying `'1 and 3 are partners'`?"*
>
> **No—because mutual knowledge is not common knowledge!**
> Imagine two spies in separate cells:
> - **Scenario A (Two `chain` envelopes)**: HQ slips a note to Spy 1 saying *"Spy 3 is on our side."* Spy 1 now knows Spy 3 is an ally. **Wait**: does Spy 1 know whether HQ also told Spy 3? For all Spy 1 knows from that single envelope, Spy 3 might be an uninformed deep-cover asset (like Oberon in *Avalon*, or a boss wearing a blindfold!) who has *no idea* Spy 1 is an ally! If Spy 1 assumes Spy 3 will coordinate silently on a mission quota, they can easily misfire.
> - **Scenario B (One `group` event with `group_members=("seat_1", "seat_3")`)**: HQ sits Spy 1 and Spy 3 across a table with the lights on. Spy 1 sees Spy 3, Spy 3 sees Spy 1, and Spy 1 *sees Spy 3 seeing Spy 1*. That shared `group` stamp on both timelines is the exact mathematical certificate required in Chapter 3 for `SymmetryCoordinator` to divide up a simultaneous mission without exchanging a single word!

#### Dimension 2: The Six Typed Belief-Update Operations (`epistemic_ops`)

Instead of forcing the agent's belief tracker to parse English summaries or dig through raw JSON dictionaries, every `ObservationEvent` carries `epistemic_ops: tuple[BeliefUpdateOp, ...]`—a discriminated union (`discriminator="op_kind"`) of **six universal probabilistic operators** consumed by `HeterogeneousBeliefTracker` in Chapter 2:

| `BeliefUpdateOp` Variant | Kind of Evidence | Intuitive Meaning & Concrete Game Example |
| :--- | :--- | :--- |
| **`ActionLikelihoodOp`** | Soft behavioral action clue (flat or **world-conditioned**) | *"Seat 0 voted `REJECT` on `{Seat 1, Seat 3}`."* Carries per-label likelihoods—or **world-conditioned likelihoods** (`condition_entities`, `condition_labels`, `conditioned_label_likelihoods`) when how likely an actor is to reject a team depends on *how many hidden Spies are actually sitting on that team in world $`\omega`$!* Also carries optional vote `approval` and `commitment_effects`. |
| **`SubsetConstraintOp`** | Hard logical rule ($`P = 0`$ pruning) | *"Impossible worlds die immediately."* Example: Community card `King of Spades` flips face-up on the board $`\implies`$ among `{player_0, player_1}`, at most `max_count = 0` hold `King of Spades`. |
| **`SubsetCountLikelihoodOp`** | Noisy / stochastic count clue | *"Mission `{Seat 1, Seat 2}` revealed `observed_count = 1` sabotage card, where spies sabotage at `event_rate = 0.75`."* Updates surviving worlds via exact binomial likelihoods. |
| **`MarkovTransitionOp`** | Dynamic hidden-state drift over time | *"Hidden stances aren't frozen forever."* Example: Between turns in *Welfare Diplomacy*, a neighbor's latent cooperative vs. aggressive posture can drift slightly according to a Markov transition matrix. |
| **`CommitmentObservedOp`** | Explicit spoken promise or stance | *"Seat 2 publicly promised to include `Seat 0` and exclude `Seat 4`."* Logs structured `SpeechActSpec` commitments so future actions can be audited for hypocrisy or betrayal. |
| **`RelationalClaimOp`** | Natural-language accusation or vouch (`speaker` $`\to`$ `target`) | *"In discussion, `Seat 1` accused `Seat 3` (or vouched for `Seat 0`)."* Evaluated jointly over **who the speaker is $`\times`$ who the target is**, complete with speaker-credibility weighting and echo discounting so repeating an accusation five times doesn't fake five× the evidence (Chapter 2)! |

#### One Shared Clause & Negation Parser (`extract_relational_stances`)

When a player speaks freely in chat, *two* parts of the system care about who they praised or attacked: the **environment plugin** (which emits public `RelationalClaimOp`s so listeners update their beliefs from the debate) and the **agent's memory** (`CommitmentParser` in `runtime/memory/commitments.py`, which tracks promises and contradictions).

If those two places parsed English negation slightly differently, their worldviews could drift apart. Layer 1 therefore provides a single domain-general helper, **`extract_relational_stances(text, *, actor_id, entities)`** (`core/epistemic_ir.py`), which:
1. Splits multi-part sentences cleanly across punctuation, contrastive conjunctions (`but`, `however`, `while`, `whereas`), and new-clause `"and ..."` boundaries,
2. Checks a 24-character negation window (`not`, `never`, `won't`, `don't`, `cannot`, etc.) right before stance verbs (`trust`, `support`, `include`, `accuse`, `reject`, `exclude`, ...), and
3. Returns deduplicated `(claim_kind, polarity, target_id)` tuples (automatically ignoring self-references):

```python
extract_relational_stances(
    "I strongly trust seat_1 on this roster, however I will never support seat_3!",
    actor_id="seat_0",
    entities=("seat_0", "seat_1", "seat_2", "seat_3"),
)
# Returns:
# (
#   ("vouch",  "affirm", "seat_1"),   # positive endorsement in clause 1
#   ("accuse", "deny",   "seat_3"),   # "never support" flipped cleanly by negation window in clause 2!
# )
```

---

## 1.4 Running a Match Without Leaks, Races, or Hindsight (`drive_match`)

Defining clean visibility scopes on paper is only half the battle. How do we enforce them at runtime so that hidden information can **never** leak across seats—even if a future developer makes a formatting mistake, or an evolutionary loop searches thousands of mutated Python heuristics trying to maximize win rate?

Let's open [`core/match.py`](../../src/counterarc/core/match.py) and look at the four engineering guarantees built directly into CounterArc's match referee, **`drive_match`**.

---

### 1.4.1 Physical Per-Seat Memory Isolation (`WorldMemoryAdapter` & `World.ephemeral()`)

In many multi-agent research codebases, one master `GameState` object is passed into every agent's `act(game_state)` method, trusting each agent on the honor system to read `game_state.public_chat` and ignore `game_state._secret_roles`.

From both a scientific and an evolutionary standpoint, **shared-memory state is a ticking time bomb**: one subtle bug or unintended correlation lets an agent peek behind the curtain, producing miraculous benchmark win rates that collapse the instant the agent plays in a real distributed match.

CounterArc enforces **physical epistemic isolation** at the referee boundary:

1. **One Separate Ephemeral `World` per Seat**: Every `CounterArcAgent` owns its own private, in-memory `canonarc.World.ephemeral()` and timeline inside **`WorldMemoryAdapter`** (`runtime/memory/adapter.py`). Seat 0 and Seat 1 share zero mutable Python objects, zero database tables, and zero memory pointers. (And whenever an agent needs to branch hypothetically—such as evaluating an exact prefix-tree `NashConv` oracle in Chapter 9 or previewing a counterfactual—`WorldMemoryAdapter.fork()` creates a zero-leak, copy-on-write timeline branch via `timeline.branch(...)` without duplicating past history!)
2. **Per-Seat Epistemic Seeding (`initialize_epistemics`)**: Before Step 0 begins, `drive_match` calls `env.epistemic_seed(seat)` for each seat individually and passes that seat's `EpistemicSeed` (`public_space`, `focal_space`, `group_spaces`, `fact_predicates`—all typed against the `canonarc.tom.BeliefSpace` protocol seam) to `agents[seat].initialize_epistemics(seed)`.
3. **Hard Gatekeeper Filtering (`observations_for_seat`)**: Every time the environment emits a batch of `ObservationEvent`s (at `initial_observations()`, `advance_chance()`, or `apply()`), `drive_match` filters the batch separately for each seat $`i \in \mathcal{N}`$ through `event_visible_to(event, seat_id)` *before* `agents[i].observe(...)` is ever called:

```math
\text{visible}(e, i) \iff \begin{cases} \text{true} & \text{if } \text{scope}(e) = \texttt{public}, \\ i \in \text{group\_members}(e) & \text{if } \text{scope}(e) = \texttt{group}, \\ i \in \text{chain}(e) & \text{if } \text{scope}(e) = \texttt{chain}. \end{cases}
```

#### Worked Micro-Trace: Looking Inside Three Physically Isolated Minds at Step 0

Suppose a 3-seat miniature deduction match (`seat_0`, `seat_1`, `seat_2`) starts at Step 0, and the environment emits four `ObservationEvent`s:
- $`e_1`$ (`scope="public"`): *"Match started: 3 seats — 2 Operatives (1 Informed, 1 Uninformed) and 1 Saboteur."*
- $`e_2`$ (`scope="chain", chain=("seat_0",)`): *"You are the Informed Operative; `seat_2` is the Saboteur."*
- $`e_3`$ (`scope="chain", chain=("seat_1",)`): *"You are the Uninformed Operative."*
- $`e_4`$ (`scope="chain", chain=("seat_2",)`): *"You are the Saboteur."*

Look at what physically exists inside the three agents' separate `canonarc.World` instances after `drive_match` delivers the filtered batches:

```text
┌──────────────────────────────┐  ┌──────────────────────────────┐  ┌──────────────────────────────┐
│   seat_0's Isolated World    │  │   seat_1's Isolated World    │  │   seat_2's Isolated World    │
│  (canonarc.World #1 in RAM)  │  │  (canonarc.World #2 in RAM)  │  │  (canonarc.World #3 in RAM)  │
├──────────────────────────────┤  ├──────────────────────────────┤  ├──────────────────────────────┤
│ • e1 [public]: Rules         │  │ • e1 [public]: Rules         │  │ • e1 [public]: Rules         │
│ • e2 [chain=(seat_0,)]:      │  │ • e3 [chain=(seat_1,)]:      │  │ • e4 [chain=(seat_2,)]:      │
│   "Informed; seat_2=Saboteur"│  │   "Uninformed Operative"     │  │   "You are the Saboteur"     │
│                              │  │                              │  │                              │
│ (e3 & e4 DO NOT EXIST HERE)  │  │ (e2 & e4 DO NOT EXIST HERE)  │  │ (e2 & e3 DO NOT EXIST HERE!) │
└──────────────────────────────┘  └──────────────────────────────┘  └──────────────────────────────┘
```

Notice three critical properties right away:
- **`seat_1` cannot cheat even if it dumped its entire memory**: $`e_2`$ and $`e_4`$ were never inserted into `seat_1`'s `World`—to `seat_1`, `seat_0` and `seat_2` are completely symmetric suspects.
- **`seat_2` knows it is the Saboteur, *but does not know who knows!*** Because $`e_2`$ was delivered only to `seat_0`, `seat_2` has zero record telling it whether `seat_0` or `seat_1` holds the Informed Operative role.
- **`seat_0` knows *how* it learned the secret**: Because $`e_2`$ arrived tagged `scope="chain"`, `seat_0`'s world records that `seat_2`'s guilt is a *private* fact (`focal_space`), **not** a public table fact (`public_space`)—which is what stops `seat_0` from blurting out an unbacked Round-1 accusation in Chapters 2 and 4!

---

### 1.4.2 Read-Only `BeliefView` Injection and Race-Free Parallel Simultaneous Turns

When a turn arrives, the environment often needs a read-only glimpse of an active player's current probability beliefs in order to construct the typed `ActionCandidate` lookahead leaves or `GoalOption` persuasion utilities for *that specific player*—without reaching inside the agent's private tracker internals.

`drive_match` coordinates this cleanly in **two phases** so simultaneous turns can run in parallel across threads with **zero data races**:

1. **Phase A — Sequential Preparation on the Match Thread**:
   For each active actor on `stage`, `drive_match` queries `agents[actor].belief_view()`—a lightweight, read-only **`BeliefView`** protocol exposing only `focal_id`, `marginals(space)`, `group_marginals(target_labels, *, space=...)`, `prob_subset_count(...)`, and `entropies()`. Still on the single match thread, `drive_match` calls `env.legal_actions(actor, stage, belief_view=...)`, `env.communication_goals(...)`, `env.sanitizer_for(...)`, plus (when implemented) `SpeechPreviewEnv.preview_speech_ops` (bound as `speech_preview_fn`) and `ActorStimulusEnv.actor_stimulus`, packaging everything into an immutable **`TurnContext`**.
2. **Phase B — Parallel Actor Deliberation (`max_parallel_actors > 1`)**:
   On `stage.kind == "simultaneous"` stages (imagine 5 players deliberating over a secret ballot or 4 powers planning diplomacy orders at once!), `drive_match` dispatches `agents[actor].decide(stage, legal, context=context)` concurrently across a `ThreadPoolExecutor`, propagating each thread's context variables cleanly via `contextvars.copy_context()`. Because **all** reads on `env` finished in Phase A and each seat mutates only its own isolated agent state during `decide()`, worker threads never race on `env`—and once all futures return, `drive_match` validates every `TurnDecision` in seat order and calls `env.apply(decisions)` deterministically on the match thread!

---

### 1.4.3 Anti-Hindsight Proper-Scoring Calibration (`CalibrationEvaluator` & `CoarseLabelEnv`)

Winning one lucky hand does not prove an agent actually understood what was happening at the table. To measure **epistemic accuracy** directly—*"Did Seat $`i`$'s internal probability estimates genuinely track the hidden truth turn after turn?"*—`drive_match` grades every participant's live `BeliefView` against `env.ground_truth_labels()` using **`CalibrationEvaluator`** (`core/calibration.py`).

#### First: Why Timing Matters (The Hindsight Showdown Trap)

Imagine a poker hand in *Leduc Hold'em* reaching the final showdown stage:
- Going into the showdown, `player_0` estimates a **$`60\%`$ chance** ($`p = 0.60`$) that `player_1` is holding a `King`.
- When `env.apply(decisions)` runs the showdown, `player_1` flips their `King` face-up on the table—emitting a public `SubsetConstraintOp` that pins `player_1 = King` with probability **$`100\%`$** ($`p = 1.00`$).

Look at what happens depending on *when* the referee grades `player_0`'s belief on that stage:
- **Wrong (`"post_observe"` on a revealing stage)**: `player_0` first absorbs the face-up card ($`p \to 1.00`$), and *then* gets graded: error $`= (1.00 - 1.00)^2 = \mathbf{0.000}`$. Every agent gets an artificial "A+" just for reading face-up cards!
- **Right (`"pre_observe"`, CounterArc's default on `StageSpec`)**: `drive_match` grades `player_0`'s live `BeliefView` **before** calling `agents[seat].observe(visible)`—scoring the genuine $`60\%`$ forecast made under uncertainty! (If an environment uses `"none"` stages to defer calibration and the match terminates before any `"post_observe"` checkpoint occurs, `drive_match` falls back to a single final snapshot so short episodes never lack calibration data.)

#### Second: What the Three Calibration Numbers Actually Mean

At each scored step, `CalibrationEvaluator` (skipping trivial self-predictions via `exclude_observer_if_self=True`) computes **three complementary metrics** over every hidden target entity:

1. **Brier Error (*Overall Probability Accuracy — Lower Is Better*)**:
   Measures mean squared error between predicted probabilities and truth. For $`K \ge 2`$ mutually exclusive labels when a single label $`y^\ast`$ is true (say, 4 roles in Avalon where `Seat 2` is truly `Assassin`, so $y = [0, 0, 1, 0]$), it averages squared error across all $K$ classes:

   $$
   \text{Brier}_{\text{multi}} = \frac{1}{K} \sum_{k=1}^{K} (p_k - y_k)^2 \qquad \Bigl(\text{or } (p_{\text{true}} - 1)^2 \text{ when scoring a multi-label equivalence set}\Bigr).
   $$

   - *Intuitive Ruler (for binary 2-side forecasts)*:
     - **`0.000`** $`\to`$ Perfect omniscience ($`100\%`$ on the true side).
     - **`0.090`** $`\to`$ Strong, sharp read ($`70\%`$ on the true side: $`(0.7 - 1)^2 = 0.09`$).
     - **`0.250`** $`\to`$ Blind coin-flip ($`50\% / 50\%`$: $`(0.5 - 1)^2 = 0.25`$).
     - **`> 0.250`** $`\to`$ Confidently fooled (worse than guessing $`50/50`$!).

2. **Logarithmic Loss (*Penalty for Overconfident Blunders — Lower Is Better*)**:

   $$
   \text{LogLoss} = -\log \max(10^{-6}, \; p_{\text{true}}), \qquad p_{\text{true}} = \sum_{\ell \in L_{\text{true}}} p_\ell.
   $$

   - *Why track Log-Loss alongside Brier?* Brier error caps a totally wrong binary guess at $`1.0`$, whereas Log-Loss severely punishes **reckless overconfidence**: being wrong when you said *"60% Good"* costs $`-\ln(0.4) \approx 0.92`$, whereas being wrong when you recklessly declared *"99.9% Good!"* costs $`-\ln(0.001) \approx \mathbf{6.91}`$! Both Brier score and Log-Loss are **strictly proper scoring rules**, meaning the *only* way an agent can minimize them in expectation is to report its true, honest probabilities.

3. **10-Bin Expected Calibration Error (`ECE`, *Self-Awareness — Lower Is Better*)**:

   $$
   \text{ECE} = \sum_{m=1}^{B} \frac{|I_m|}{N} \left| \text{conf}(I_m) - \text{acc}(I_m) \right|, \qquad B = 10.
   $$

   - *Weather-Forecaster Intuition*: Group all of the agent's probability forecasts into 10 buckets ($`[0\%, 10\%), [10\%, 20\%), \dots, [90\%, 100\%]`$). When a well-calibrated weather forecaster says *"70% chance of rain"* across 100 days, it actually rains on ~70 of those days ($`\text{ECE} \approx 0`$). If it only rains on 35 of those days, the forecaster is chronically overconfident ($`\text{ECE}`$ is large).

#### Third: Fine Role Brier vs. Coarse Side Brier (`CoarseLabelEnv`)

Suppose you want to compare CounterArc against a simple baseline (`Naive` or flat-transcript `A0`) in *Avalon*. CounterArc tracks probabilities across all **4 specific roles** (`Merlin`, `Servant`, `Assassin`, `Minion`), whereas the baseline only outputs a binary probability of **`Resistance` vs. `Spy`**. Comparing 4-class Brier directly against 2-class Brier would be apples-to-oranges!

Whenever an environment implements **`CoarseLabelEnv`** (`isinstance(env, CoarseLabelEnv)`), `drive_match` runs a **second parallel `CalibrationEvaluator`** over `env.coarse_ground_truth_labels()`—summing `P(Merlin) + P(Servant)` vs. `P(Assassin) + P(Minion)` automatically—and merges `side_brier_count` and `side_brier_sum` right onto each seat's final **`SeatOutcome`** alongside `brier_count`, `brier_sum`, `log_loss_sum`, and `ece`!

When the match ends, `drive_match` calls `agents[seat].finish_match(outcome)`, attaches the step-by-step `CalibrationPoint` trajectory onto each seat's `EpisodeCognitiveTrace`, and returns an immutable **`MatchRecord`** preserving `utterances_by_seat`, `public_utterances_by_seat`, `group_utterances_by_seat`, `mandatory_comm_stages_by_seat`, `ground_truth_labels`, `worlds`, and `cognitive_traces` for league statistics and post-mortem critique (Chapters 6 & 7).

---

### 1.4.4 Thread-Safe LLM Clients and Per-Deal Compute Budgets (`LLMClient`, `InferenceSession`, `ComputeBudget`)

Beneath `drive_match`, [`core/llm.py`](../../src/counterarc/core/llm.py) provides **`LLMClient`**, delegating live API providers (`deepseek`, `gemini`, `lmstudio`, `openai`) to `canonarc.extractors.OpenAICompatibleExtractor` while offering a zero-network deterministic `stub` provider for fast CI tests.

Now consider a subtle systems problem when running tournament benchmarks at scale (Chapter 6):
- You launch **8 duplicate deals in parallel** across worker threads (`--concurrency 8`).
- Inside each deal, **5 seats deliberate concurrently** on simultaneous turns (`max_parallel_actors > 1`).
- Every thread shares **one `LLMClient` instance**, yet each deal has its own strict token/call cap (`ComputeBudget`), and we want separate token breakdowns for `"speech"`, `"action"`, and `"proposal"` calls!

If `LLMClient` stored `self.current_session` or `self.current_stage` on a normal Python attribute, 40 threads would overwrite one another immediately. Instead, `core/llm.py` stores both stage tags (`with client.stage("speech"):`) and per-deal **`InferenceSession`** / **`ComputeBudget`** bindings inside thread-and-task-local **Python `contextvars`**, paired with lock-protected aggregate usage ledgers and pre-call `BudgetExhaustedError` checks. Because `drive_match` copies the active `contextvars.Context` into simultaneous-actor worker threads (`contextvars.copy_context()`), every single LLM token, API call, and millisecond of latency rolls up into the exact right deal's `InferenceSession` with zero cross-talk!

```mermaid
sequenceDiagram
    participant Env as EpisodeEnv (Plugin)
    participant Drv as drive_match (Core Referee)
    participant Cal as CalibrationEvaluator (Fine + Coarse)
    participant A as Seat 0 (Isolated World #0)
    participant B as Seat 1 (Isolated World #1)

    Drv->>A: initialize_epistemics(env.epistemic_seed(seat_0))
    Drv->>B: initialize_epistemics(env.epistemic_seed(seat_1))
    Drv->>Env: initial_observations()
    Env-->>Drv: initial batch (public + group + chain)
    Drv->>A: observe(observations_for_seat(..., seat_0))
    Drv->>B: observe(observations_for_seat(..., seat_1))

    loop Until current_stage() is None or terminal
        Drv->>Env: current_stage()
        Env-->>Drv: StageSpec(kind, modality, actors, channel, calibration_timing)
        alt stage.kind == "chance"
            Drv->>Env: advance_chance(stage)
        else sequential or simultaneous (ThreadPool + copy_context if parallel)
            Drv->>A: belief_view() (read-only on match thread)
            Drv->>Env: legal_actions + communication_goals (using BeliefView)
            Drv->>A: decide(stage, ActionCandidates, TurnContext)
            A-->>Drv: TurnDecision(action_id, UtteranceSubmission)
            Drv->>Env: apply(decisions)
        end
        Env-->>Drv: ObservationEvent batch (with 6 typed epistemic_ops)
        opt calibration_timing == "pre_observe" (Anti-Hindsight Default)
            Drv->>Cal: evaluate_step(step, belief_view, fine_truth + CoarseLabelEnv)
        end
        Drv->>A: observe(observations_for_seat(..., seat_0))
        Drv->>B: observe(observations_for_seat(..., seat_1))
        opt calibration_timing == "post_observe"
            Drv->>Cal: evaluate_step(step, belief_view, fine_truth + CoarseLabelEnv)
        end
    end

    Drv->>Env: seat_outcomes()
    Drv->>A: finish_match(SeatOutcome + Brier / Side-Brier / LogLoss / ECE)
    Drv->>B: finish_match(SeatOutcome + Brier / Side-Brier / LogLoss / ECE)
```

---

## 1.5 Putting It All Together: Tracing One Complete Turn Across the Boundary

We have met a lot of building blocks in this chapter. Before moving on to Chapter 2, let's watch **all of them work together on a single concrete turn** so you can see how simple the data flow actually is.

Imagine we are midway through Round 2 of a 5-seat hidden-role match. Seat 1 has just proposed sending `{Seat 1, Seat 2}` on a task, and now **all five seats must vote `approve` or `reject` simultaneously**:

1. **The Plugin Describes the Stage (`StageSpec`)**:
   `drive_match` calls `env.current_stage()`, receiving:
   - `StageSpec(stage_id="r2_vote", step=8, kind="simultaneous", modality="action", actor_ids=("seat_0", ..., "seat_4"), action_ids=("approve", "reject"), calibration_timing="pre_observe")`.
   - Notice: `core` has no idea what a "quest" is—it simply sees a `"simultaneous"` `"action"` stage for five actors whose beliefs should be calibrated `"pre_observe"`.

2. **The Plugin Builds Self-Describing Options (`BeliefView` $`\to`$ `ActionCandidate`)**:
   On the match thread, `drive_match` pulls each seat's read-only `BeliefView` and calls `env.legal_actions(actor, stage, belief_view=...)`. For `seat_0` (who privately knows `seat_2` is a Saboteur!), the plugin returns two `ActionCandidate`s:
   - **`approve`**: carries `signaling_preview=ActionLikelihoodOp(...)` (showing how approving a team looks to observers), an `OutcomeBranchSpec` with a `SubsetThresholdLeafSpec` (which `seat_0`'s planner will evaluate against `focal_space` and see has high failure risk because `seat_2` is on the team!), and `commitment_effects` (in case `seat_0` earlier promised in chat to oppose `seat_2`).
   - **`reject`**: carries its own world-conditioned `signaling_preview` (letting `seat_0` check whether rejecting `{Seat 1, Seat 2}` will spike `seat_0`'s fragile-role exposure in front of the Saboteurs via `FragileRoleSurvivalSpec`!).

3. **Five Isolated Minds Deliberate in Parallel (`TurnDecision`)**:
   Because `stage.kind == "simultaneous"`, `drive_match` fans out all five `agents[actor].decide(...)` calls across worker threads with `contextvars.copy_context()`. Each seat thinks inside its own physically isolated `WorldMemoryAdapter`, bills any LLM tokens to the active deal's `InferenceSession`, and returns a validated `TurnDecision(actor_id=..., stage_id="r2_vote", action_id="reject" | "approve")`.

4. **The Plugin Resolves the Vote into Scoped Evidence (`ObservationEvent` + `epistemic_ops`)**:
   `drive_match` hands all five `TurnDecision`s to `env.apply(decisions)`. The plugin tallies the ballot and emits a `scope="public"` `ObservationEvent` containing five `ActionLikelihoodOp`s (one per voter, carrying world-conditioned likelihoods and `approval=True/False`).

5. **Anti-Hindsight Calibration Runs *Before* Delivery (`CalibrationEvaluator` $`\to`$ `observe`)**:
   Because `stage.calibration_timing == "pre_observe"`, `drive_match` first scores every seat's current `BeliefView` against `ground_truth_labels()` (4-role Brier, Log-Loss, ECE) **and** `coarse_ground_truth_labels()` (`Side Brier`). Only *after* grading those predictions does `drive_match` filter the new `ObservationEvent`s via `observations_for_seat` and deliver them to each seat's `observe(...)` method to update beliefs for Turn 9!

Every game in CounterArc—whether bluffing with a Queen in *Leduc Hold'em*, broadcasting three clue words in *Decrypto*, or negotiating a demilitarized border in *Welfare Diplomacy*—runs through **this exact same loop without changing a single line of Layer 1 or Layer 2 code.**

---

## 1.6 Summary

Chapter 1 built the **physical, architectural, and typed bedrock** of CounterArc:

- **Why Flat Prompts Unravel (Section 1.1)**: Putting private secrets and public dialogue into one flat LLM transcript (`A0`) causes attention heads to cross-contaminate private truth and public speech—producing presuppositional leaks, belief-action whiplash, gullibility toward crowd-blending and cheap talk, and simultaneous friendly-fire collisions.
- **5-Layer Hexagonal Isolation (Section 1.2)**: CounterArc enforces a **strict 5-layer import DAG**, **reflection-free ports** (`EpisodeEnv`, `EpistemicParticipant`, `EvolutionBackend`), and **additive `@runtime_checkable` sub-protocols**, backed by **twelve static CI tests** that ban domain vocabulary, `getattr` / `inspect.signature` backdoors, and lateral imports before code ever runs.
- **One Universal Epistemic IR (Section 1.3)**: `GameTopology`, `ChannelSpec` / `StageSpec` (`calibration_timing`), typed `ActionCandidate` lookahead trees (`LeafSpec`, `terminal_utility`, `FragileRoleSurvivalSpec`, `SubsetZeroGuard`, `CoordinationSpec`), and scoped `ObservationEvent`s (`public`, `group`, `chain`) carrying **six discriminated-union `BeliefUpdateOp`s** (plus shared `extract_relational_stances`) translate zero-sum, team zero-sum, general-sum, and cooperative games into one domain-neutral mathematical language.
- **Leak-Free, Race-Free, Anti-Hindsight Execution (Section 1.4)**: Per-seat `WorldMemoryAdapter` (`World.ephemeral()`, `fork()`) memory walls make cross-seat eavesdropping physically impossible, while `drive_match` pairs parallel simultaneous-actor dispatch and `contextvars`-isolated `InferenceSession` budgets with anti-hindsight fine and coarse (`CoarseLabelEnv`) proper-scoring calibration.

Yet locking each player inside a leak-proof room only guarantees that each agent *stores* the right observations. It does not yet tell an agent **how to turn those observations into calibrated probabilities** about secrets it cannot see—nor why keeping just *one* probability distribution is actually a fatal trap in multi-agent games. Opening the hood of an agent's belief engine is the task of **Chapter 2**.

---

## Theoretical & Bibliographic Notes

- **Incomplete-Information Games & Epistemic Types**: John C. Harsanyi's three-part landmark (*"Games with Incomplete Information Played by 'Bayesian' Players"*, *Management Science*, 1967–1968) formalized asymmetric private secrets via type spaces and common priors—the direct conceptual ancestor of CounterArc's `EpistemicSeed` and Step-0 `ObservationEvent` partitioning.
- **Common Knowledge vs. Mutual Knowledge**: Robert J. Aumann (*"Agreeing to Disagree"*, *Annals of Statistics*, 1976) and Ronald Fagin, Joseph Y. Halpern, Yoram Moses, and Moshe Y. Vardi (*Reasoning About Knowledge*, MIT Press, 1995) formalized the distinction between individual knowledge ($`K_i \varphi`$), mutual knowledge ($`\bigwedge_{i \in G} K_i \varphi`$), and group common knowledge ($`C_G \varphi`$) captured by CounterArc's `chain` versus `group` and `public` visibility scopes.
- **Proper Scoring Rules & Calibration**: Glenn W. Brier (1950) and Tilmann Gneiting & Adrian E. Raftery (*"Strictly Proper Scoring Rules, Prediction, and Estimation"*, *JASA*, 2007) proved that Brier score and logarithmic loss are strictly proper scoring rules incentivizing honest probability reporting, complemented by binned Expected Calibration Error for neural and LLM confidence diagnostics (Guo et al., *ICML*, 2017).
- **Hexagonal Architecture**: Alistair Cockburn's *Ports and Adapters* pattern (2005) introduced protocol-driven boundary inversion so core reasoning logic remains completely invariant across environments, user interfaces, and optimizers.
- **Cognitive Architectures & Language Agents**: Allen Newell (*Unified Theories of Cognition*, Harvard University Press, 1990) and John R. Anderson (*How Can the Human Mind Occur in the Physical Universe?*, Oxford University Press, 2007) established modular cognitive architectures separating working/episodic memory, procedural decision-making, and perceptual buffers, extended to modern LLM-backed cognitive modularity by Theodore R. Sumers, Shunyu Yao, Karthik Narasimhan, and Thomas L. Griffiths (*"Cognitive Architectures for Language Agents" [CoALA]*, *TMLR*, 2024)—which CounterArc generalizes to multi-agent asymmetric-information and Theory-of-Mind settings.

---

## Exercises

1. **Conceptual (Physical World Isolation vs. Prompt-Time Filtering)**: Suppose a teammate suggests saving RAM by keeping one shared `canonarc.World` for all five seats and simply filtering out secret events inside the prompt-formatting string builder right before calling the LLM. Identify *two* concrete failure modes—one during everyday software debugging/maintenance and one during Chapter 5 evolutionary search over Python scoring functions—that per-seat `WorldMemoryAdapter` isolation prevents automatically but prompt-time censorship leaves wide open.
2. **Analytical (The Showdown Hindsight Trap)**: Suppose the final stage of a poker hand reveals both players' hole cards inside `env.apply(decisions)` via public `SubsetConstraintOp`s. Walk through the exact Brier error calculation for a player who entered the showdown believing $`P(\text{Opponent holds King}) = 0.55`$ if `StageSpec.calibration_timing` were mistakenly set to `"post_observe"` instead of `"pre_observe"`, and explain why `drive_match` defaults every stage to `"pre_observe"`.
3. **Analytical (Common Knowledge vs. Two Private Envelopes)**: Consider a 4-seat game where Seats 1 and 2 are covert allies. Compare World State $`\mathcal{W}_{\text{group}}`$ (where Seats 1 and 2 receive one shared `ObservationEvent(scope="group", group_members=("seat_1", "seat_2"), summary="1 and 2 are allies")`) against World State $`\mathcal{W}_{\text{chain}}`$ (where Seat 1 receives `chain=("seat_1",)` and Seat 2 receives `chain=("seat_2",)` with the exact same summary text). Write down the second-order knowledge statement *"Seat 1 knows that Seat 2 knows that 1 and 2 are allies."* In which world state does this statement hold directly from the timeline metadata without extra assumptions about the game rules, and why does silent quota coordination depend on it?
4. **Design (Translating a New Game into Typed Epistemic IR)**: Imagine writing an `EpisodeEnv` plugin for a **3-bidder sealed-bid second-price (Vickrey) auction** that includes an optional pre-bid public chat round before all three bidders submit secret bids simultaneously. Specify:
   - *(a)* the `GameTopology` (`payoff_kind`, `factions`, `seat_factions`, `utility_unit`, `raw_utility_bounds`),
   - *(b)* the `StageSpec` (`kind`, `modality`, `calibration_timing`) and `ChannelSpec` for the pre-bid chat stage versus the sealed-bid stage,
   - *(c)* the `ObservationEvent.scope` used when dealing each bidder's private item valuation at Step 0 versus announcing the winning bidder and second-highest price at the end, and
   - *(d)* which typed fields on `ActionCandidate` allow `SpeculativeSignalingPlanner` to evaluate different bid levels without importing a single word of auction theory into `counterarc.runtime`.

---

## Implementation Pointers

- Structural game topology (`GameTopology`): [`src/counterarc/core/topology.py`](../../src/counterarc/core/topology.py)
- Channels, stages, utterances, decisions, and seat outcomes (`ChannelSpec`, `StageSpec`, `CalibrationTiming`, `SpeechActSpec`, `TurnDecision`, `SeatOutcome`): [`src/counterarc/core/channels.py`](../../src/counterarc/core/channels.py)
- Typed epistemic IR (`ActionCandidate`, `ObservationEvent`, `BeliefUpdateOp`, `RelationalClaimOp`, `FragileRoleSurvivalSpec`, `LeafSpec`, `CoordinationSpec`, `BeliefView`, `EpistemicSeed`, `GoalOption`, `extract_relational_stances`): [`src/counterarc/core/epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py)
- Reflection-free structural ports & optional sub-protocols (`EpisodeEnv`, `EpistemicParticipant`, `BaseParticipantMixin`, `DraftSanitizer`, `TurnContext`, `CoarseLabelEnv`, `ProjectedFrontierEnv`, `CheckpointableEnv`, `InfoSetSimulatorEnv`, `CompositionalActionEnv`, `SpeechPreviewEnv`, `ActorStimulusEnv`, `EmbedderAwareEnv`): [`src/counterarc/core/ports.py`](../../src/counterarc/core/ports.py)
- Anti-hindsight scope-filtered match driver (`drive_match`, `MatchRecord`, `event_visible_to`, `observations_for_seat`): [`src/counterarc/core/match.py`](../../src/counterarc/core/match.py)
- Per-seat isolated `canonarc.World` memory adapter (`WorldMemoryAdapter`, `MemorySnapshot`): [`src/counterarc/runtime/memory/adapter.py`](../../src/counterarc/runtime/memory/adapter.py)
- Core proper-scoring calibration engine (`CalibrationEvaluator`, `GroundTruthTarget`, `CalibrationPoint`, `CalibrationSummary`): [`src/counterarc/core/calibration.py`](../../src/counterarc/core/calibration.py)
- Thread-safe multi-provider LLM client & inference sessions (`LLMClient`, `InferenceSession`, `ComputeBudget`, `BudgetExhaustedError`, `CachedEmbedder`): [`src/counterarc/core/llm.py`](../../src/counterarc/core/llm.py)
- Static 5-layer DAG & architectural boundary tests: [`tests/architecture/test_import_dag_and_isolation.py`](../../tests/architecture/test_import_dag_and_isolation.py)

---

**Previous**: [Preface & Overview](README.md) | **Next**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md)
