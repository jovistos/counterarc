# CounterArc & CanonArc in the Research Landscape: Similarities, Differences, and Literature Synthesis

> **Corpus Paired With This Document**: All **40 referenced papers** are collected locally in [`docs/papers/counterarc_canonarc/`](../papers/counterarc_canonarc/manifest.json) (gitignored PDFs + tracked/local [`manifest.json`](../papers/counterarc_canonarc/manifest.json)), complementing the four game-specific paper corpora under `docs/papers/{avalon,decrypto,leduc,welfare_diplomacy}/`.
> **Scope**: Architectural, algorithmic, and empirical comparison positioning **both** **`canonarc`** (the underlying 6-tier branchable narrative memory & epistemic world-state engine) and **`counterarc`** (the domain-general 5-layer epistemic cognitive architecture & empirical game-theoretic evolution harness built above `canonarc`) against their closest published relatives across 2017–2026 AI research.

---

## 1. Executive Overview: Positioning the Two-Layer Stack

To compare cleanly against the literature, it helps to separate the two tightly coupled layers of this ecosystem:

1. **`canonarc` (World-State & Epistemic Memory Substrate)** — A zero-infrastructure (embedded `SQLiteStore`, pluggable `StorageBackend`), discrete-step (`step: int`) **6-tier narrative memory and world-state engine**:
   - *Tiers 1–4*: Immutable entity base attributes, asymmetric directed dyadic edges (`A -> B != B -> A`, including `facade` vs. `stance`), rolling materialized revisions with `LEAD()` windowed trajectories (`prior_state`), strict `step < current_step` spoiler prevention, and 1-hop alias coreference.
   - *Tier 5*: Gated **Voice Bank** (dialogue anchors filtered by speaker + dyadic register/tone, guarded by a 2-stage anti-drift ingestion gate).
   - *Tier 6*: N-ary **Episodic Ledger** (`caused_by_episode_id` causal provenance, flashback-safe `story_time`, guarded consolidation) + **Unified Epistemic Layer** (`scope: "chain" | "group" | "public"`, arbitrary-depth `observer_chain` higher-order beliefs, $O(N)$ common knowledge, zero-duplication stale watermarks `as_of_step`, disguise piercing, and **0%-leak write-time `believed_embedding` isolation** for deceived/relayed views).
   - *Causal Time Travel & Verification*: Constant-time copy-on-write lineage branching (`0.087 ms` `branch()`), atomic undo (`0.067 ms` `rollback_to()`), transactional nested `timeline.speculate()`, and a 14-rule deterministic pre-commit QA verifier (`canonarc.verify`).

2. **`counterarc` (Epistemic Cognitive Architecture + Empirical Game-Theoretic Evolution Lab)** — A strict **5-layer hexagonal architecture** built strictly over `canonarc`'s public API:
   - *Layers 1–2 (`core` + `runtime` — One Agent's Mind)*: Universal Typed Epistemic IR (`GameTopology`, `ChannelSpec`, `BeliefUpdateOp`, `ActionCandidate`) + five structured cognitive faculties parameterized by a **bounded 6-slot cognitive genome** (4 pure `.py` slots with frozen `PARAMS`/`PARAM_BOUNDS` + 2 `.md` playbooks): per-seat physically isolated `WorldMemoryAdapter`, dual/multi-space exact tabular `HeterogeneousBeliefTracker` (`public_space`, `focal_space`, opt-in `group_spaces`, $L_0/L_1/L_2$ mixtures, world-conditioned likelihoods, breach/hypocrisy detection), silent `SymmetryCoordinator` (group common knowledge + SHA-256 public-history rotation), `SpeculativeSignalingPlanner` (survival-discounted lookahead + credal-interval Pareto shielding), and `CrediblePersuasionFramer` + 4-pillar `VerifiedSpeechPipeline`.
   - *Layers 3–4 (`league` + `critic` + `archive` + `optimizers` — The Evolution & Game-Theory Lab)*: Topology-aware duplicate rotations, sequential paired racing, stationary `MetaGameLeague` (exact HiGHS Minimax LP + Max-Entropy CCE), two-tier `FrozenListenerGate` anti-steganography audit, omniscient hindsight counterfactual 4-branch `EpistemicCritic`, zero-token `Rung0BehavioralGate` AST/payload screening, zero-LLM offline OPE + Sep-CMA-ES `ParamsTuner`, Deb feasibility-first multi-child `LocalParetoBackend`, and isolated `GepaEvolutionBackend`.

```mermaid
flowchart TB
    subgraph TA["Track A: Agent & Narrative Memory (#01-#15)"]
        A1["Production / Graph Memory\nMemGPT #02 · Zep/Graphiti #03 · A-MEM #04\nHippoRAG 2 #05 · Mem0 #06 · GenAgents #01"]
        A2["Versioned & State-Revision Memory\nGCC #07 · STALE #09 · StateMem #12\nConsolidationBench #14 · BELIEFMEM #15"]
        A3["Narrative & Perspective-Bounded Memory\nComoRAG #08 · ReverieMem #10\nNWM #11 · NarraWorld #13"]
    end

    subgraph TB["Track B: Computational ToM & Social World Models (#16-#24)"]
        B1["Symbolic / Perspective ToM\nSclar #16 · FANToM #17 · SimToM #18\nTimeToM #19 · EnigmaToM #21 · RecToM #24"]
        B2["Formal / Model-Based ToM\nAutoToM #20 · DEL-ToM #22\nSocial World Models #23"]
    end

    subgraph STACK["This Ecosystem"]
        CA["CanonArc\n6-Tier CoW World-State, Higher-Order POV,\nDeceived-Embedding Isolation, Voice Bank, Verifier"]
        CTR["CounterArc\nLayers 1-2: Epistemic Cognitive Runtime\nLayers 3-4: EGTA League + Reflective 6-Slot Evolution"]
        CA --> CTR
    end

    subgraph TC["Track C: Cognitive & Strategic MAS (#25-#33)"]
        C1["Game-Theoretic Foundations\nPSRO #25 · ReBeL #26 · JPSRO #27"]
        C2["Cognitive & Epistemic LLM Agents\nCoALA #28 · Concordia #29 · MakeGraphThink #30\nStrategic Gaps #31 · SAGE #32 · EpiAgent #33"]
    end

    subgraph TD["Track D: Harness & Code Evolution (#34-#40)"]
        D1["Prompt / Agent / Code Evolution\nTextGrad #34 · ADAS #35 · DGM #36\nAlphaEvolve #37 · GEPA #38"]
        D2["Game-Theoretic & Harness Optimizers\nCSRO #39 · Meta-Harness #40"]
    end

    TA --> CA
    TB --> CA
    TB --> CTR
    TC --> CTR
    TD --> CTR
```

### At-a-Glance Verdict: Closest Relatives & Core Differentiators

| Subsystem | Closest Published Neighbors | Strongest Overlap (Similarities) | Decisive Differentiator (What Our Stack Does Differently) |
| :--- | :--- | :--- | :--- |
| **CanonArc World-State & POV** | **NarraWorld** (#13), **ReverieMem** (#10), **NWM** (#11), **Zep/Graphiti** (#03), **GCC** (#07) | Structured narrative graphs, per-character knowledge boundaries, temporal validity, versioned branching | Only system unifying **zero-copy CoW lineage branching (`<0.1 ms`)**, **arbitrary-depth nested POV + $O(N)$ common knowledge**, **0%-leak write-time `believed_embedding` isolation**, **2-stage anti-drift Voice Bank**, and **14-rule deterministic pre-commit verification** in a single embedded SQLite store |
| **CanonArc + CounterArc Epistemic Bridge** | **Social World Models** (#23), **DEL-ToM** (#22), **AutoToM** (#20), **FANToM** (#17) | Explicit separation of structured epistemic state representation from reasoning; Bayesian & logic-grounded mental inference | Moves from **passive offline ToM QA** to **live interactive multi-agent play** with persistent branchable worlds, exact vectorized tabular `ConstraintSpace` filtering, and active anti-leak self-censorship |
| **CounterArc Cognitive Runtime (L1–L2)** | **CoALA** (#28), **EpiAgent** (#33), **Make the Graph Think** (#30), **SAGE** (#32), **ReBeL** (#26) | Modular cognitive faculties; explicit epistemic state; structural graph gating over actions; Public Belief State separation | Keeps base LLM weights **100% frozen** (zero forgetting); enforces **strict 5-layer hexagonal isolation** across 4 heterogeneous topologies; pairs **dual-space (`public`/`focal`/`group`) tracking** with **silent common-knowledge symmetry breaking** and **4-pillar verified persuasion** |
| **CounterArc Evolution & League Lab (L3–L4)** | **Meta-Harness** (#40), **CSRO** (#39), **GEPA** (#38), **DGM** (#36), **PSRO/JPSRO** (#25, #27) | Full execution-trace filesystem archives; reflective Pareto prompt/code evolution; LLM code-space PSRO | Enforces the **Evolutionary Boundary Principle** (immutable verifier/sandbox core + **bounded hybrid `.py`/`.md` 6-slot genome** with `PARAMS` headers), **4-branch omniscient hindsight credit assignment**, **zero-token `Rung0BehavioralGate` + OPE/CMA-ES**, and **Deb feasibility-first stationary PSRO with anti-cipher gates** |

---

## 2. Track A: `canonarc` vs. Temporal, Graph, Versioned & Narrative Memory Systems (#01–#15)

### 2.1 Master Feature Comparison Matrix

| System | Time & Versioning Model | Copy-on-Write Branch & Rollback | Multi-Character POV & Higher-Order ToM | Deception / Vector-Leak Isolation | State Supersession & History | Voice / Style Anti-Drift | Pre-Commit Deterministic Verifier | Primary Storage / Infra |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`canonarc`** | Discrete causal `step: int` + flashback `story_time` | **Yes (`0.087 ms` branch, `0.067 ms` undo, nested `speculate()`)** | **Yes** (`chain` arbitrary depth, $O(N)$ `group`, `public`, watermarks) | **Yes** (`believed_embedding` on write, **0% leak**, disguise masking) | Materialized revisions + `LEAD()` `prior_state` + `forgotten`/`suppressed` | **Yes** (Tier-5 dyadic Voice Bank + 2-stage anti-drift gate) | **Yes** (14 rules: POV leak, exonym, register, ledger, commitment) | Zero-infra **`SQLiteStore`** + pluggable `StorageBackend` |
| **NarraWorld** (#13, 2026) | Narrative chapter/scene hierarchy | Hypothetical continuation view *(not CoW DB rollback)* | Per-character belief view (Order 1) | Partial (separate belief view; no write-time deception embedding audit) | Hierarchical aggregation + atomic source-span closure | No | No | Graph store + LLM planner |
| **ReverieMem** (#10, 2026) | Scene/chapter chronological | No | Per-character visibility set $V$ (Order 1, KBF-QA) | Visibility-tagged SPOCV facts (no deceptive cover-story embeddings) | Static book extraction + dynamic scene append | **Yes** (Personality layer: situation-dependent speech patterns) | No | Per-character 3-layer memory store |
| **Narrative World Model (NWM)** (#11, 2026) | Typed temporal validity + reveal vs. event order | No | Epistemic edges (*who knows secret & when*) | Chapter-safe filtering ($\le n$); no deceived embedding isolation | Explicit temporal intervals & setup-payoff threads | No | No | Typed temporal-state graph |
| **ComoRAG** (#08, 2025) | Narrative progression / iterative probe cycles | No | Global reader memory | No | Iterative metacognitive workspace consolidation | No | No | Vector + dynamic memory workspace |
| **Git-Context-Controller (GCC)** (#07, 2025) | Git-style `COMMIT`/`BRANCH`/`MERGE` | **Yes** (Git-like workspace branching over text logs) | No (single-agent context) | No | Milestone commits & branch merges | No | No | Filesystem / Git-like directory |
| **Zep / Graphiti** (#03, 2025) | Continuous bi-temporal (`t_valid` / `t_invalid`) | No (linear history) | No (single omniscient KG) | No | Edge invalidation timestamps | No | No | Neo4j / FalkorDB + Vector DB |
| **Mem0 / Mem0$^g$** (#06, 2025) | Wall-clock conversational sessions | No | User/agent scoped, no multi-character ToM | No | LLM-driven `ADD/UPDATE/DELETE/NOOP` | No | No | Cloud/Vector DB + optional Graph DB |
| **A-MEM** (#04, 2025) | Append-and-link Zettelkasten notes | No | No | No | Dynamic attribute/link evolution | No | No | Vector store + note links |
| **HippoRAG 2** (#05, 2025) | Static/continual corpus indexing | No | No | No | Non-parametric KG + Personalized PageRank | No | No | OpenIE KG + dense embeddings |
| **MemGPT** (#02, 2023) | Linear OS-style context paging | No | No | No | Self-edited core/archival paging | No | No | External DB + archival store |
| **Generative Agents** (#01, 2023) | Simulation ticks (memory stream) | No | Per-agent private stream (no shared CoW world/higher-order chains) | No | Periodic LLM reflection summaries | No | No | Flat memory stream + embeddings |
| **StateMem** (#12, 2026) | Multi-session conversational turns | No | Single-agent world state | No | **Explicit supersession + deterministic dependency propagation** | No | No | Structured state units + dep graph |
| **STALE / CUPMem** (#09, 2026) | Long-horizon multi-turn sessions | No | Single-agent user state | No | **Implicit-conflict detection + propagation-aware revision** | No | No | Structured consolidation store |
| **BELIEFMEM** (#15, EMNLP 2026) | Multi-session turns | No | Single-agent belief base | No | **AGM `EXP/REV/DUP/CON` + non-destructive predecessor chains** | No | No | Similarity graph + belief base |
| **ConsolidationBench** (#14, 2026) | Episodic agent traces | Reversible governed consolidation | Single-agent traces | Anti-leakage eval protocol *(for train/eval, not POV)* | **Governed, poison-resistant, auditable promotion/forgetting** | No | No | Governance wrapper + benchmark |

---

### 2.2 Closest Narrative & Perspective-Bounded Twins: NarraWorld (#13), ReverieMem (#10), NWM (#11), ComoRAG (#08)

Between mid-2025 and late 2026, a wave of papers converged on `canonarc`'s core thesis that **generic chatbot RAG breaks on long-form narratives and multi-character worlds**:

- **NarraWorld (*Shared Worlds, Private Minds*, #13, Sep 2026)** is the closest conceptual sibling to `canonarc` in creative writing. From a shared evidence-grounded graph, NarraWorld derives **four connected views**: *world facts*, *per-character beliefs*, *open developments*, and *hypothetical branches* (possible-world continuations), combined with hierarchical aggregation keeping high-level plot summaries traceable to atomic source spans.
  - *Where they align*: Both treat narrative memory as a shared ground-truth world paired with private character minds, causal traceability, and counterfactual branching.
  - *Where they differ*: NarraWorld's "hypothetical branches" are *conceptual possible-world projections* planned by an LLM for fiction drafting—not a low-level, constant-time, copy-on-write relational timeline tree supporting instant game-loop rollbacks (`0.067 ms`) or nested transactional speculation (`timeline.speculate()`). NarraWorld also lacks `canonarc`'s arbitrary-depth higher-order chains (`POVSpec.nested`), $O(N)$ group common knowledge, write-time `believed_embedding` isolation for deceptive cover stories, Tier-5 anti-drift Voice Bank, and deterministic pre-commit QA rules. Conversely, NarraWorld's **hierarchical plotline/plot aggregation with atomic closure** and **query-dependency planner** are richer for open-ended novel outlining than `canonarc`'s 1-hop cue expansion.

- **ReverieMem (#10, Jun/Nov 2026)** is the closest sibling to `canonarc`'s **anti-metagaming + character voice** pairing. ReverieMem explicitly diagnoses the exact two failures `canonarc` targets—**Factual Overreach** (characters leaking out-of-POV secrets) and **Stylistic Monotony** (static persona cards flattening voice)—and introduces a 3-layer memory (first-person episodic scenes, visibility-tagged `SPOCV` semantic triples, and situation-dependent personality/speech patterns), lifting **Knowledge Boundary Fidelity (`KBF-QA`) by +34.6 percentage points**.
  - *Where they align*: Both enforce strict visibility filtering on character recall and couple dynamic emotional/situational state to retrieved dialogue style anchors.
  - *Where they differ*: ReverieMem models *Order-1* visibility sets ($V$) extracted offline from novels for character role-play. `canonarc` handles **live evolving discrete-step state** with higher-order chains ($K_a K_b \varphi$), temporal stale watermarks (`as_of_step`), **deception & disguise piercing** (`alias` beliefs + `facade` vs. `stance` edges), **0%-leak vector isolation** (`believed_embedding`), and a **2-stage anti-drift ingestion gate** preventing recursive LLM generation collapse over hundreds of generated scenes.

- **Narrative World Model — NWM (#11, Jul 2026)** independently validates `canonarc`'s critique of `Zep/Graphiti` (#03) for fiction: NWM pairs a narratology-grounded typed temporal-state graph with chapter-safe filtering ($\le n$), distinguishing **event-order vs. reveal-order** (directly paralleling `canonarc`'s `step` vs. `story_time` and `is_flashback=True`), tracking secret knowledge acquisition and setup-payoff threads, and significantly outperforming Graphiti/Zep on multi-hop narratological QA.
  - *Where they differ*: NWM focuses on **read-side multi-hop writer QA** (answering structural questions via a held-constant reader LLM), whereas `canonarc` is a full **read-write-verify-branch runtime engine** designed for live interactive loops, translation pipelines, and multi-agent games.

- **ComoRAG (#08, Aug 2025)** targets stateful long-narrative QA using a cognitive-inspired iterative probe-and-consolidate memory workspace (like human prefrontal iterative cueing when reading complex novels). Unlike `canonarc`, ComoRAG operates over an omniscient reader view without character POV masking, branching timelines, or dyadic register/voice modeling—making it stronger for *static retrospective book QA* and weaker for *live multi-POV world simulation*.

### 2.3 Production Chatbot & Graph Memory Systems: Zep/Graphiti (#03), Mem0 (#06), A-MEM (#04), HippoRAG 2 (#05), MemGPT (#02), Generative Agents (#01)

These six foundational systems define the mainstream agent-memory paradigm and expose the sharpest design contrast with `canonarc`:

- **Similarities**: All reject flat context stuffing in favor of structured external memory; Zep/Graphiti (#03), Mem0$^g$ (#06), and HippoRAG 2 (#05) all leverage entity-relation knowledge graphs alongside vector retrieval; Generative Agents (#01) pioneered the recency–importance–relevance hybrid scoring equation that `canonarc`'s 4-signal `DefaultEpisodeRanker` generalizes with causal provenance pinning.
- **Differences**:
  1. *Wall-Clock Enterprise Time vs. Discrete Causal Steps*: Zep/Graphiti (#03) excels at bi-temporal continuous timestamps (`t_valid`/`t_invalid` vs. `t_created`/`t_expired`) for CRM logs and chatbots; `canonarc` uses strict integer causal steps (`step < current_step`) plus non-linear `story_time` so reruns, saves, and flashbacks are bit-exact and spoiler-free.
  2. *Omniscient Global Graph vs. Epistemic POV Projection*: Mem0, Zep, A-MEM, MemGPT, and HippoRAG 2 maintain a single world view (or per-user silo). None support **higher-order nested beliefs**, **$O(N)$ common knowledge**, **disguise masking**, or **deceived-POV vector isolation**.
  3. *Infrastructure Footprint vs. Scale Ceiling*: Zep and HippoRAG 2 target cloud graph databases and massive multi-hop static corpora (where HippoRAG 2's Personalized PageRank clearly outperforms `canonarc`'s 1-hop expansion and in-memory NumPy scoring). Conversely, `canonarc` runs zero-infra out of the box in a single portable `.sqlite` save file (`2.03 MB` raw / `436 KB` consolidated at 1,500 steps) while allowing server backends via `StorageBackend`.

### 2.4 Versioned Memory & State-Revision Systems: GCC (#07), StateMem (#12), STALE (#09), BELIEFMEM (#15), ConsolidationBench (#14)

- **Git-Context-Controller — GCC (#07, Jul 2025/2026)** brings explicit `COMMIT`, `BRANCH`, `MERGE`, and `CONTEXT` primitives to LLM coding/research agents—mirroring `canonarc`'s branching philosophy (`branch()`, `diff_timelines()`, `rollback_to()`). *Difference*: GCC versions unstructured text/markdown workspace files for single-agent software workflows, whereas `canonarc` implements **copy-on-write relational lineage CTEs** across 6 structured tiers (entities, edges, aliases, voices, episodes, epistemic states) with sub-millisecond forks.
- **StateMem (#12, Aug 2026)**, **STALE / CUPMem (#09, May 2026)**, and **BELIEFMEM (#15, EMNLP 2026)** attack **state drift and belief revision**:
  - *Similarities*: All three reject destructive overwrite and flat append-only RAG. `BELIEFMEM` formalizes write semantics via **AGM belief-revision operators** (`EXP`, `REV`, `DUP`, `CON`) with non-destructive predecessor chains—directly paralleling `canonarc`'s append-only materialized revisions, `LEAD()` `prior_state` trajectories, and `forgotten`/`suppressed` retraction. `StateMem`'s deterministic dependency invalidation parallels `canonarc`'s deterministic write pipeline and `caused_by_episode_id` causal provenance.
  - *Differences*: All three operate on a *single agent's* factual state without multi-character POVs, common knowledge, or disguises. However, **STALE (#09)** exposes a crucial frontier that `canonarc` does not yet automate: **implicit commonsense conflict** (where a later observation invalidates an earlier fact *without* explicit negation, causing frontier LLMs to top out at `55.2%`), and **BELIEFMEM (#15)** offers principled query-time head-vs.-chain selection that could enrich `canonarc`'s trajectory rendering.
- **The Epistemics of Agent Memory / ConsolidationBench (#14, Sep 2026)** directly mirrors `canonarc`'s guarded episode consolidation (`consolidate_auto` with provenance, deceived-POV, and child-branch safety guards), while formalizing **consolidation governance** (poison resistance, reversibility, auditability) and warning against *degenerate forgetting* and *$\lambda$-prevalence coupling*—a direct evaluation blueprint for `canonarc`'s consolidation heuristics.

---

## 3. Track B: The Epistemic Bridge — Computational ToM, Epistemic Logic & Social World Models (#16–#24)

Both `canonarc` (which is benchmarked on **FANToM #17**) and `counterarc` (which executes live multi-agent Theory of Mind) sit directly atop computational ToM research.

### 3.1 Comparison Matrix

| System / Paper | Mental-State Representation | Higher-Order Beliefs ($O \ge 2$) | Probabilistic / Bayesian Inference | Formal Epistemic Logic / Constraints | Online Interactive Play & Action Planning | Anti-Leak Speech Generation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`canonarc` + `counterarc`** | 6-tier SQL epistemic graph + dual/multi-space exact tabular `ConstraintSpace` | **Yes** (`observer_chain`, $O(N)$ `group`, `public` + projected adversary spaces) | **Yes** (exact Bayes, $L_0/L_1/L_2$ mixtures, QBR, world-conditioned ops) | **Yes** (hard `SubsetConstraintOp`, common knowledge, watermarks) | **Yes** (signaling lookahead, credal Pareto shield, silent coordination) | **Yes** (persuasion preview + 4-pillar verified speech) |
| **Social World Models — SWM** (#23, COLM 2026) | Structured `$S^3AP$` (State, Obs, Actions, Mental states) | Yes (represented in `$S^3AP$`) | No (LLM reasoning over `$S^3AP$`) | Semi-structured JSON state | Tested on social QA & interactive negotiation | No pre-commit leak verifier |
| **DEL-ToM** (#22, EMNLP 2025) | Dynamic Epistemic Logic (DEL) belief-update traces | **Yes** (formal DEL updates) | Trained Process Belief Model (PBM) verifier | **Yes** (formal DEL simulator) | No (inference-time ToM QA scaling) | No |
| **AutoToM** (#20, NeurIPS 2025) | LLM-synthesized probabilistic causal agent models | Yes | **Yes** (automated Bayesian inverse planning) | Probabilistic graphical structure | Yes (online embodied decision-making) | No |
| **RecToM** (#24, EMNLP 2026) | Recursive perspective-partitioned reasoning | **Yes** (explicit recursion) | No | Procedural recursion | No (ToM QA) | No |
| **EnigmaToM** (#21, 2025) | Neural Knowledge Base of entity states | Partial (Order 1–2) | No | Structured entity KB | No (ToM QA) | No |
| **TimeToM** (#19, ACL 2024) | Temporal Belief-Chain Space (TBCS) | Yes (Order 1–2 via temporal alignment) | No | Temporal belief intervals | No (ToM QA) | No |
| **SimToM** (#18, ACL 2024) | 2-stage perspective-filtered text context | Order 1 (prompt-level) | No | Context filtering | No (ToM QA) | No |
| **Sclar et al.** (#16, ACL 2023) | Symbolic multi-character belief graph (plug-and-play) | **Yes** (nested belief graph) | No | Symbolic belief updates | No (ToM QA) | No |
| **FANToM** (#17, EMNLP 2023) | *Benchmark*: multi-party conversational asymmetry, absence, recaps | **Tests Order 1 & 2** + info accessibility | — | — | — | — |

### 3.2 Key Similarities & Differences Across the Epistemic Bridge

1. **Representation–Reasoning Decomposition (Social World Models #23)**:
   - *Similarity*: **SWM (#23)** argues that social intelligence requires two dissociable components: (i) building an explicit structured representation of observable and unobservable social state (`S^3AP`) and (ii) reasoning over it—yielding a `+51%` lift on **FANToM (#17)** over reasoning models. This is *literally* the architectural boundary between **`canonarc`** (structured epistemic state engine) and **`counterarc`** (strategic cognitive runtime).
   - *Difference*: `S^3AP` is constructed transiently per dialogue prompt, whereas `canonarc` persists evolving worlds across thousands of discrete steps with branching, deception embeddings, and deterministic verification, and `counterarc` adds exact Bayesian probability spaces and game-theoretic decision-making.

2. **Symbolic/Temporal Perspective Tracking (Sclar #16, SimToM #18, TimeToM #19, EnigmaToM #21, RecToM #24)**:
   - *Similarity*: Sclar et al. (#16) pioneered plug-and-play symbolic multi-character belief graphs; SimToM (#18) showed that filtering text to a character's perspective before answering dramatically boosts ToM; TimeToM (#19) introduced temporal belief spaces (mirroring `canonarc`'s `as_of_step` stale watermarks); EnigmaToM (#21) built entity-state knowledge bases; RecToM (#24) generalized perspective-taking recursively.
   - *Difference*: All five target **passive retrospective QA** over short stories or transcripts (ToMi, FANToM). None handle *adversarial deception with cover-story vector isolation*, *active strategic signaling* (asking "what will my move reveal about my secret?"), *simultaneous allied coordination*, or *verified anti-leak speech generation*.

3. **Formal Logic & Bayesian Inverse Planning (DEL-ToM #22, AutoToM #20)**:
   - **DEL-ToM (#22)** grounds inference-time scaling in Dynamic Epistemic Logic via a learned Process Belief Model (PBM) that scores candidate LLM belief-update traces. Compared to `canonarc` + `counterarc`, DEL-ToM stays flexible over arbitrary free-text scenarios without needing a game plugin, *but* remains probabilistic/reranking-based rather than providing hard deterministic zero-leak guarantees or exact Bayesian likelihood updates over strategic actions.
   - **AutoToM (#20)** is the closest Bayesian cousin to `counterarc`'s `HeterogeneousBeliefTracker`: both run model-based Bayesian inference over latent mental variables rather than raw LLM prompting. *Difference*: AutoToM synthesizes a fresh domain-specific causal model per problem via LLM calls and iterative variable refinement (great for open-ended benchmarks, high token cost per step), whereas `counterarc` compiles environment events into a **universal typed Epistemic IR** (`ActionLikelihoodOp`, `SubsetConstraintOp`, `RelationalClaimOp`) enabling **microsecond vectorized exact inference** across parallel `public_space` and `focal_space` distributions with **zero CoT tokens**.

---

## 4. Track C: `counterarc` Layers 1–3 vs. Epistemic Cognitive Architectures & Game-Theoretic MAS (#25–#33)

### 4.1 Master Comparison Matrix

| System / Paper | Architectural Paradigm | Base LLM Weights | Explicit Multi-Space Beliefs (`public` vs `focal`) | Symbolic Gating of Actions | Silent Team Coordination | Verified Anti-Leak Natural Speech | Cross-Topology Generality | Multi-Agent Equilibrium / League |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`counterarc` v2** | 5-layer hexagonal epistemic cognitive architecture + EGTA evolution lab | **Frozen (`0` SFT/RL)** | **Yes** (`public_space`, `focal_space`, opt-in `group_spaces`) | **Yes** (hard `SubsetZeroGuard`, credal Pareto shield, mandatory coordinator) | **Yes** (group CK + SHA-256 rotation) | **Yes** (preview + 4-pillar verifier + anti-cipher gate) | **Yes** (4 topologies: zero-sum, team zero-sum, general-sum) | **Yes** (stationary Minimax LP + Max-Ent CCE + paired racing) |
| **CoALA** (#28, TMLR 2024) | Conceptual cognitive architecture taxonomy (working/episodic/semantic/procedural) | Frozen | No (single-agent) | Conceptual internal/external action loop | No | No | Conceptual taxonomy | No |
| **Concordia** (#29, 2023) | Generative Agent-Based Modeling + Game Master | Frozen | Separate per-agent memory streams (no formal `public_space`) | Game Master prose adjudication | No | No | **Yes** (general physical/social/digital worlds) | No (simulation harness, not PSRO/CCE) |
| **Make the Graph Think** (#30, 2026) | Belief-graph architectural integration for cooperative LLM MAS (Hanabi) | Frozen | Explicit belief graph (1st & 2nd order ToM) | **Yes** (ranked action shortlists beating Planner Defiance) | Conventions (+128% lift) | N/A (fixed Hanabi hints) | Tested on Hanabi | No |
| **Strategic Play Gaps** (#31, 2026) | Mechanistic interpretability study of LLMs in incomplete-info games | Probed open-weight LLMs | Diagnoses internal vs. verbal belief drift | Diagnoses **Belief–Action Gap** (95% games improvable!) | No | No | Multiple incomplete-info games | Diagnostic study |
| **SAGE** (#32, 2026) | Training-free inference framework (*Anchor–Adapt–Recalibrate*) | Frozen | Soft opponent-tendency belief + equilibrium anchor $\pi_{\text{eq}}$ | Structured equilibrium-anchored reasoning | No | No | Repeated imperfect-info games | Assumes precomputed $\pi_{\text{eq}}$ anchor |
| **EpiAgent** (#33, 2026) | Explicit learnable epistemic layer + bi-level **Epistemic Self-Play** | **RL Fine-Tuned** | Single epistemic state over others' private info | 2-stage policy (*Epistemic Update* $\to$ *Action Planning*) | Emergent via self-play | No anti-leak speech verifier | Mixed-motive & competitive games | Self-play bi-level RL |
| **ReBeL** (#26, NeurIPS 2020) | Deep RL + search over **Public Belief States (PBS)** | Neural (no LLM) | **Yes** (foundational PBS decomposition) | Exact value/policy search on PBS | No | No | 2p zero-sum imperfect-info | Self-play equilibrium search |
| **PSRO / JPSRO** (#25, #27) | Empirical Game-Theoretic Analysis (meta-game response oracles) | Deep RL (no LLM) | Policy-agnostic | Policy-agnostic | Policy-agnostic | No | Zero-sum (#25) & General-sum CE/CCE (#27) | **Foundational meta-solvers** |

### 4.2 Deep-Dive Similarities & Differences

1. **Cognitive & Simulation Architectures: CoALA (#28) & Concordia (#29)**:
   - **CoALA (#28)** is `counterarc`'s direct conceptual ancestor: both organize LLM cognition into fixed structural faculties (memory tiers, procedural rules, internal deliberation vs. external grounding actions) rather than monolithic prompts. *Difference*: CoALA models a **single agent in a non-adversarial environment**. `counterarc` generalizes CoALA into an **epistemic multi-agent cognitive architecture** where memory is physically isolated per seat, beliefs split into `focal_space` vs. `public_space`, procedural knowledge is a sandboxed 6-slot `.py`/`.md` genome, and speech is gated by audience persuasion previews and formal anti-leak verification.
   - **Concordia (#29)** shares `counterarc`'s ambition of domain-general multi-agent social simulation with modular agent components and a central environment mediator (Concordia's LLM Game Master vs. `counterarc`'s deterministic `EpisodeEnv` + `drive_match`). *Difference*: Concordia excels at **open-ended natural-language worlds** where rules are adjudicated narratively by an LLM Game Master, whereas `counterarc` targets **rigorous imperfect-information games** requiring exact combinatorial probability tracking, zero-leak physical guarantees, exact paired statistics, and empirical game-theoretic equilibria.

2. **Independent Empirical & Mechanistic Validation: Make the Graph Think (#30) & Why Do LLMs Struggle in Strategic Play? (#31)**:
   - **Make the Graph Think (#30, Jun 2026)** provides striking external confirmation of `counterarc`'s core runtime design: across 3,000+ Hanabi trials, merely printing a belief graph in the prompt is *decorative* for strong LLMs, whereas **structurally gating action selection via ranked shortlists** lifts 2nd-order ToM from `20%` to `100%` ($p < 0.001$). It also uncovers **"Planner Defiance"**—certain LLMs (e.g., Llama 70B) override advisory planner recommendations `90%` of the time while deferring to factual constraints. `counterarc` eliminates Planner Defiance by construction: `SpeculativeSignalingPlanner` + `frontier_policy.py` **hard-prunes** catastrophic (`SubsetZeroGuard`) and credally dominated moves *before* `FrontierActionSelector` ever sees the shortlist, and `SymmetryCoordinator` strictly enforces non-catastrophic allied coordination directives!
   - **Why Do LLMs Struggle in Strategic Play? (#31, Sep 2026)** mechanistically diagnoses two broken internal links in open-weight LLMs: (i) the **Observation–Belief Gap** (multi-hop degradation, primacy/recency biases, drift from Bayesian coherence) and (ii) the **Belief–Action Gap** (weak causal translation from internal beliefs to rational actions, with optimal acting on decoded beliefs improving payoffs in `~95%` of games). `counterarc` explicitly replaces both broken internal neural pathways with deterministic symbolic modules—`HeterogeneousBeliefTracker` closes the Observation–Belief Gap, and `SpeculativeSignalingPlanner` closes the Belief–Action Gap.

3. **Closest 2026 Strategic LLM Agent Frameworks: EpiAgent (#33) & SAGE (#32)**:
   - **EpiAgent (#33, Oct 2026)** is the closest 2026 multi-agent epistemic architecture to `counterarc`: both ground strategic LLM play in epistemic game theory by splitting each turn into **Epistemic Update** followed by **Action Planning**.
     - *Key Differences*: EpiAgent trains an *explicit learnable neural epistemic layer* via **bi-level RL self-play** with an intrinsic observation-prediction reward. That enables end-to-end latent adaptation without handcrafted belief IR, *but* requires weight updates (compute cost, opaque neural representations, potential catastrophic forgetting), maintains a single epistemic state rather than explicit `public_space` vs. `focal_space` separation (needed for fragile-role camouflage like Merlin hiding), and omits anti-leak verified speech and anti-steganography gating. `counterarc` keeps base weights **100% frozen**, operates at `0` CoT tokens, and keeps all evolved adaptations human-readable inside 6 sandboxed slots.
   - **SAGE (#32, Oct 2026)** shares `counterarc`'s **training-free** philosophy and combines an equilibrium prior (*Anchor*), soft opponent behavioral beliefs (*Adapt*), and counterfactual experience distillation (*Recalibrate*).
     - *Key Differences*: SAGE requires an external precomputed equilibrium policy $\pi_{\text{eq}}$ to anchor reasoning (unavailable in large language-rich games like Avalon or Welfare Diplomacy) and relies on free-form prompt counterfactuals without physically isolated memory, anti-leak speech verification, or evolutionary code-space optimization. Conversely, SAGE's *cross-episode opponent-tendency adaptation* highlights an explicit gap in `counterarc`'s current stateless per-deal reset.

4. **Game-Theoretic Pillars: ReBeL (#26), PSRO (#25), JPSRO (#27)**:
   - `counterarc` directly imports **ReBeL (#26)**'s Public Belief State (`PBS`) insight—proving that public signaling must be evaluated strictly against common-knowledge beliefs (`public_space`) rather than private cards (`focal_space`)—and **PSRO (#25)** / **JPSRO (#27)**'s meta-game equilibrium solvers (`ZeroSumMinimaxSolver` + `MaxEntropyCCESolver`).
   - *Key Differences*: Unlike neural ReBeL/PSRO/JPSRO (which require $10^6$–$10^7$ game rollouts and cannot speak natural language), `counterarc` operates in the **low-sample LLM regime** (tens of deals), adding duplicate seat rotations, anytime-valid sequential paired racing, stationary anchor-only Pareto scoring (preventing general-sum transpose corruption), and two-tier `FrozenListenerGate` anti-cipher auditing so cooperative agents cannot cheat via steganography.

---

## 5. Track D: `counterarc` Layer 4 vs. Reflective Harness, Agent & Code-Space Evolution (#34–#40)

### 5.1 Master Comparison Matrix

| Framework | Evolvable Surface | Feedback & Credit Assignment | Archive & Search Algorithm | Safety / Anti-Reward-Hacking Boundary | Multi-Agent / Game-Theoretic Evaluation | Zero-Token Pre-Screening & Numeric Tuning | Cross-Domain Generality |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`counterarc` Layer 4** | **Bounded 6-slot hybrid genome** (`4` pure `.py` w/ `PARAMS` + `2` `.md` playbooks) | **Omniscient hindsight counterfactual 4-branch slot routing** + filtered dual gap trajectories | Immutable `TraceArchive` + `MetaHarnessProposer` + Deb feasibility-first **multi-child `LocalParetoBackend`** or isolated **`GepaEvolutionBackend`** | **Evolutionary Boundary Principle**: immutable verifier/memory/env + AST + persistent `forkserver` sandbox + 6 hard Deb constraints | **Yes** (stationary PSRO Minimax/CCE + duplicate rotations + anti-cipher gate) | **Yes** (`Rung0BehavioralGate` AST/payload diff + zero-LLM OPE + LHS/Sep-CMA-ES) | **Yes** (Universal Epistemic IR across 4 games) |
| **Meta-Harness** (#40, Mar 2026) | **Unconstrained harness codebase** (context/retrieval/prompt code) | Coding agent inspects **full filesystem archive** of prior code, scores & raw traces (`grep`/`cat`) | Filesystem-backed outer-loop search with coding-agent proposer | Task evaluator only (single-agent harness) | No (classification, IMO math, TerminalBench-2) | No AST-equivalence gate / Sep-CMA-ES split | High (general single-agent harnesses) |
| **CSRO** (#39, DeepMind Mar 2026) | **Monolithic Python game-bot classes** synthesized from scratch | Game payoffs + iterative refinement / distributed AlphaEvolve | **PSRO meta-game** with LLM code-space response oracles | Game legality / execution sandbox | **Yes** (PSRO over code bots, incl. Leduc) | No (evaluates candidate bots in tournament) | **Low per bot** (each evolved bot is hardcoded to one game's API; zero NL speech) |
| **GEPA** (#38, ICLR 2026 Oral) | **Multi-prompt compound AI systems** (text prompts) | Natural-language trace reflection on trajectories & tool outputs | **Genetic-Pareto** frontier over prompt candidates | Task evaluator only | No (single-agent tasks, QA, code/CUDA) | No AST / OPE / Deb feasibility layer | High (any multi-prompt pipeline) |
| **AlphaEvolve** (#37, DeepMind 2025) | Whole-codebase algorithmic diffs (Python/scientific code) | Automated deterministic evaluator scores + multi-metric feedback | Distributed evolutionary program database (MAP-Elites style) | Automated verifier / evaluator | No (math, algorithms, scheduling, circuits) | Evaluator-driven | High (verifiable algorithms) |
| **Darwin Gödel Machine (DGM)** (#36, 2025) | **Self-modifying coding agent's own codebase** | Empirical SWE-bench / Polyglot benchmark pass rates | Open-ended Darwinian archive of self-edited agents | Sandboxed container evaluation | No (single-agent coding) | No | Coding agents |
| **ADAS** (#35, ICLR 2025) | Python `forward()` agentic workflow code | Benchmark accuracy + archive inspection | *Meta Agent Search* growing an archive of coded workflows | Execution sandbox | No (single-agent reasoning/QA) | No | High (single-agent workflows) |
| **TextGrad** (#34, Nature 2025) | Prompts, code snippets, molecules inside computation graphs | Backpropagated **textual gradients** from LLM evaluators | Gradient-descent-like local iterative updates | Task evaluator | No (single-agent / scientific optimization) | No | High (differentiable compound graphs) |

### 5.2 Deep-Dive: Direct Cousins vs. `counterarc`

1. **Meta-Harness (#40, Mar 2026)** is the closest *harness-optimization* relative—and the direct conceptual namesake of `counterarc`'s `MetaHarnessProposer` + `TraceArchive`:
   - *Similarities*: Both observe that standard prompt optimizers compress execution traces too aggressively (losing structural bug signal), so both expose a **persistent filesystem archive** of prior candidates' source code, evaluation metrics, unified diffs, and raw diagnostic traces to an LLM proposer.
   - *Differences*: Meta-Harness grants a coding agent unconstrained edit access over a single-agent harness codebase (optimized on classification, math, and TerminalBench-2). In adversarial multi-agent environments, unconstrained self-editing invites **Goodhart reward hacking** (weakening speech verifiers, peeking at hidden state, or inventing covert steganographic ciphers). `counterarc` therefore enforces the **Evolutionary Boundary Principle**—locking verification, memory isolation, and probability invariants inside an immutable core while restricting evolution to 6 bounded, contract-validated slots (`SlotSpec`) with a bounded archive read budget (`max_archive_reads = 6`) and Deb feasibility-first anti-cipher constraints.

2. **GEPA (#38, ICLR 2026 Oral)** is literally embedded inside `counterarc` as `GepaEvolutionBackend` (isolated in a single adapter file `optimizers/gepa_backend.py`):
   - *Similarities*: Both use natural-language reflection over execution traces plus Pareto-frontier selection to outperform high-rollout weight RL (like GRPO) at $10\times$–$35\times$ higher sample efficiency and `0%` catastrophic forgetting.
   - *Differences*: `counterarc` wraps and extends GEPA in four ways needed for multi-agent epistemic games: (i) evolving **hybrid `.py` math + `.md` playbook slots** rather than prompts alone, (ii) replacing generic transcript reflection with **deterministic 4-branch omniscient hindsight counterfactual attribution** (routing blame to the *exact* responsible slot), (iii) adding **zero-token `Rung0BehavioralGate` AST/payload screening** plus **zero-LLM offline OPE + LHS/Sep-CMA-ES continuous tuning** over frozen `PARAMS`, and (iv) enforcing **6 hard Deb feasibility constraints** inside a stationary PSRO league.

3. **CSRO — Code-Space Response Oracles (#39, DeepMind Mar 2026)** is the closest *multi-agent game-theoretic* evolutionary twin:
   - *Similarities*: Both combine **PSRO** empirical game theory with **LLM-evolved interpretable Python code** instead of opaque neural RL policies.
   - *Differences*: CSRO synthesizes **monolithic, domain-hardcoded pure-Python bots** (e.g., a 409-line Leduc bot with hardcoded deck cards and raise sizes) that execute at zero runtime LLM cost but **cannot generalize across games** and **cannot generate or audit natural-language speech** (table talk, persuasion, diplomacy press, Decrypto clues). `counterarc` evolves **universal-IR cognitive slots** (the exact same `Gen0` genome hash plays Avalon, Decrypto, Leduc, and Welfare Diplomacy) and pairs symbolic planning with verified natural-language persuasion.

4. **TextGrad (#34), ADAS (#35), Darwin Gödel Machine (#36), AlphaEvolve (#37)**:
   - All four pioneered automated text/code/agent evolution over archives or computation graphs, and `counterarc` borrows core lessons from each (structured credit assignment from TextGrad, Python-code archive search from ADAS/DGM, evaluator-gated program evolution from AlphaEvolve).
   - None of these four address **multi-agent strategic non-stationarity** (where a static benchmark score can cycle or become exploitable without Minimax/CCE meta-solvers), **epistemic safety / anti-cipher feasibility**, or **separating structural AST evolution from zero-token continuous `PARAMS` tuning**.

---

## 6. Unique White Space & Candid Gap Analysis

### 6.1 The Unoccupied Intersection (`CanonArc` + `CounterArc`)

Across all 40 collected papers, individual components exist in isolation, yet **no single published framework combines all six pillars**:
1. **Zero-copy copy-on-write relational world-state branching (`<0.1 ms`)** paired with **higher-order nested POV, $O(N)$ common knowledge, and 0%-leak deceived-POV vector isolation** (`canonarc`).
2. **Pre-commit deterministic multi-pillar verification** (POV leaks, observer inference probes, ledger consistency, commitment continuity, register/voice alignment) (`canonarc.verify` + `VerifiedSpeechPipeline`).
3. **Strict 5-layer hexagonal domain isolation** with a **Universal Typed Epistemic IR** executing identically across 2-player zero-sum, team zero-sum, and $N$-player general-sum topologies (`counterarc` L1–L2).
4. **Dual/multi-space exact Bayesian filtering** (`public_space` vs. `focal_space` vs. `group_spaces`) structurally gating action shortlists (solving *Make the Graph Think*'s Planner Defiance and *Strategic Play Gaps*' Observation–Belief / Belief–Action gaps) plus **silent common-knowledge symmetry breaking**.
5. **Bounded hybrid `.py`/`.md` cognitive genome evolution** combining **omniscient hindsight counterfactual slot routing**, **zero-token `Rung0BehavioralGate` + OPE/Sep-CMA-ES**, and **Deb feasibility-first stationary PSRO (Minimax LP / Max-Entropy CCE)** with **two-tier anti-steganography gating** (`counterarc` L3–L4).
6. **Zero weight updates (`0%` catastrophic forgetting)** and **`0` runtime CoT tokens** during live play.

### 6.2 Candid Gaps & High-Value Ideas to Adopt From the Corpus

Comparing honestly against these 40 papers also highlights concrete limitations of both `canonarc` and `counterarc`—and specific literature-backed upgrades:

| Target | Candid Gap Exposed by Literature | Source Paper(s) | Concrete Direction |
| :--- | :--- | :--- | :--- |
| **`canonarc`** | **Implicit commonsense state conflicts**: `canonarc` tracks explicit deltas, `as_of_step` watermarks, and `forgotten`/`suppressed` states, but does not automatically detect *implicit* conflicts where a new observation invalidates an older fact without explicit negation. | **STALE / CUPMem** (#09), **StateMem** (#12), **BELIEFMEM** (#15) | Add an optional write-time AGM conflict-resolution pass (`EXP/REV/DUP/CON`) and dependency-propagation check before committing `StepDelta`. |
| **`canonarc`** | **Governed consolidation auditing & hierarchical plot closure**: `consolidate_auto` has structural safety guards, but lacks oracle-style consolidation quality metrics and multi-level event $\to$ scene $\to$ plotline hierarchy. | **ConsolidationBench** (#14), **NarraWorld** (#13) | Add consolidation audit metrics (degenerate-forgetting / utility retention) and optional hierarchical scene/arc aggregation links. |
| **`canonarc`** | **Deep multi-hop static corpus QA & distributed multi-writer scaling**: 1-hop expansion and embedded SQLite are intentionally scoped to storyworlds, trailing dedicated graph/PPR engines on massive static corpora. | **HippoRAG 2** (#05), **Zep/Graphiti** (#03) | Keep SQLite default for local-first worlds; leverage `StorageBackend` for server deployments and optional multi-hop graph traversal plugins when needed. |
| **`counterarc`** | **Cross-episode / cross-hand opponent adaptation**: Stateless `reset()` per deal preserves duplicate paired independence, but forfeits strong exploitation of stationary/repeated opponents (e.g., `+83.3` vs. *CSRO*'s `+551.5 mbb/h` vs. Calling Station in Leduc). | **CSRO** (#39), **SAGE** (#32) | Opt-in domain-neutral `SessionOpponentProfile` with conjugate Dirichlet shrinkage across consecutive hands/rounds. |
| **`counterarc`** | **Exact tabular `ConstraintSpace` scaling ceiling**: Vectorized exact inference over $|\Omega|$ is exact and microsecond-fast up to thousands of worlds, but intractable for combinatorial worlds with $|\Omega| \gg 10^5$ without factoring. | **AutoToM** (#20), **EpiAgent** (#33) | Implement `FactoredConstraintSpace` / particle-belief backend behind the existing `canonarc.tom.BeliefSpace` protocol seam. |
| **`counterarc`** | **Depth-1 lookahead vs. deeper Public-Belief-State (`PBS`) search**: `SpeculativeSignalingPlanner` currently evaluates depth-1 `OutcomeBranchSpec` menus without rolling out multi-round subtrees, leaving worst-case `NashConv` behind multi-million-step tabular/RL solvers. | **ReBeL** (#26), **PSRO/JPSRO** (#25, #27) | Add bounded depth-2 vectorized `PBS` lookahead and population-exploitability (`PE`) candidate selection inside Layer 3–4 evolution. |
| **`counterarc`** | **Open-ended environment onboarding (IR authoring burden)**: Translating a new game requires implementing an `EpisodeEnv` plugin emitting typed `epistemic_ops` and `ActionCandidate` trees—unlike Concordia (#29) or AutoToM (#20), which operate directly over raw prose. | **Concordia** (#29), **AutoToM** (#20), **SWM** (#23) | Use LLM-assisted `EpisodeEnv` scaffolding or `S^3AP`-style structured observation extractors to bridge open-ended prose worlds into the typed Epistemic IR. |

---

## 7. Complete Annotated Index of the 40 Collected Papers

All 40 PDFs and machine-readable metadata live in [`docs/papers/counterarc_canonarc/`](../papers/counterarc_canonarc/manifest.json).

### Track A — CanonArc: Temporal, Graph, Versioned & Narrative World-State Memory (#01–#15)

| # | Paper | Venue / Year | ID / Link | Local PDF (`docs/papers/counterarc_canonarc/`) | Primary Relevance |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **01** | **Generative Agents**: Interactive Simulacra of Human Behavior (Park et al.) | UIST 2023 | [arXiv:2304.03442](https://arxiv.org/abs/2304.03442) | `01_park2023_generative_agents_2304.03442.pdf` | Foundational memory stream + reflection + recency/importance/relevance scoring |
| **02** | **MemGPT**: Towards LLMs as Operating Systems (Packer et al.) | arXiv 2023 | [arXiv:2310.08560](https://arxiv.org/abs/2310.08560) | `02_packer2023_memgpt_2310.08560.pdf` | OS-inspired virtual context paging for long-horizon single-agent chat |
| **03** | **Zep / Graphiti**: A Temporal Knowledge Graph Architecture for Agent Memory (Rasmussen et al.) | arXiv 2025 | [arXiv:2501.13956](https://arxiv.org/abs/2501.13956) | `03_rasmussen2025_zep_graphiti_2501.13956.pdf` | Bi-temporal (`t_valid`/`t_invalid`) KG baseline contrasted directly with `canonarc` |
| **04** | **A-MEM**: Agentic Memory for LLM Agents (Xu et al.) | arXiv 2025 | [arXiv:2502.12110](https://arxiv.org/abs/2502.12110) | `04_xu2025_amem_agentic_memory_2502.12110.pdf` | Zettelkasten dynamic note construction, linking, and memory evolution |
| **05** | **HippoRAG 2**: From RAG to Memory — Non-Parametric Continual Learning (Gutiérrez et al.) | arXiv 2025 | [arXiv:2502.14802](https://arxiv.org/abs/2502.14802) | `05_gutierrez2025_hipporag2_2502.14802.pdf` | KG + Personalized PageRank associative retrieval for large static corpora |
| **06** | **Mem0**: Building Production-Ready AI Agents with Scalable Long-Term Memory (Chhikara et al.) | arXiv 2025 | [arXiv:2504.19413](https://arxiv.org/abs/2504.19413) | `06_chhikara2025_mem0_2504.19413.pdf` | Production extraction/consolidation + graph memory contrasted with `canonarc` |
| **07** | **Git Context Controller (GCC)**: Manage the Context of Agents like Git (Wu et al.) | arXiv 2025/2026 | [arXiv:2508.00031](https://arxiv.org/abs/2508.00031) | `07_wu2025_git_context_controller_2508.00031.pdf` | Closest version-control (`COMMIT`/`BRANCH`/`MERGE`) memory cousin to `canonarc` |
| **08** | **ComoRAG**: Cognitive-Inspired Memory-Organized RAG for Stateful Long Narrative Reasoning (Wang et al.) | arXiv 2025 | [arXiv:2508.10419](https://arxiv.org/abs/2508.10419) | `08_wang2025_comorag_narrative_2508.10419.pdf` | Stateful long-narrative RAG workspace contrasted directly with `canonarc` |
| **09** | **STALE / CUPMem**: Can LLM Agents Know When Their Memories Are No Longer Valid? (Chao et al.) | arXiv 2026 | [arXiv:2605.06527](https://arxiv.org/abs/2605.06527) | `09_chao2026_stale_cupmem_2605.06527.pdf` | Implicit memory conflict & premise resistance benchmark + revision prototype |
| **10** | **ReverieMem**: Staying In Character — Role-Playing Agents with Perspective-Bounded Memory (Tang et al.) | arXiv 2026 | [arXiv:2606.25632](https://arxiv.org/abs/2606.25632) | `10_tang2026_reveriemem_perspective_bounded_2606.25632.pdf` | Closest twin to `canonarc`'s POV filtering + dynamic voice/personality layer (`KBF-QA`) |
| **11** | **Narrative World Model (NWM)**: Narratology-Grounded Writer Memory for Long-Form Fiction (Saifullah et al.) | arXiv 2026 | [arXiv:2607.05577](https://arxiv.org/abs/2607.05577) | `11_saifullah2026_narrative_world_model_2607.05577.pdf` | Typed temporal-state fiction graph (reveal vs. event order, secrets, beats) vs. Zep |
| **12** | **StateMem**: Can Agent Memory Systems Track Evolving State? (Fan et al.) | arXiv 2026 | [arXiv:2608.19652](https://arxiv.org/abs/2608.19652) | `12_fan2026_statemem_evolving_state_2608.19652.pdf` | State-first supersession & dependency propagation vs. recall-only state drift |
| **13** | **NarraWorld**: Shared Worlds, Private Minds — Structured Memory as World Creation (Tian et al.) | arXiv 2026 | [arXiv:2609.32401](https://arxiv.org/abs/2609.32401) | `13_tian2026_narraworld_shared_worlds_private_minds_2609.32401.pdf` | Closest twin to `canonarc`'s shared world + per-character beliefs + branching views |
| **14** | **The Epistemics of Agent Memory**: Measuring & Governing Consolidation (`ConsolidationBench`, Annapureddy & Thamatani) | arXiv 2026 | [arXiv:2609.33013](https://arxiv.org/abs/2609.33013) | `14_annapureddy2026_epistemics_agent_memory_2609.33013.pdf` | Governed, reversible, poison-resistant memory consolidation & anti-leakage protocol |
| **15** | **BELIEFMEM**: Belief-Revising Memory for Conversational LLM Agents (Meng, Wu & McAuley) | EMNLP 2026 Findings | [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.576/) | `15_meng2026_beliefmem_emnlp2026.pdf` | Formal AGM (`EXP`/`REV`/`DUP`/`CON`) belief-revision write semantics & history chains |

### Track B — Epistemic Bridge: Computational ToM, Dynamic Epistemic Logic & Social World Models (#16–#24)

| # | Paper | Venue / Year | ID / Link | Local PDF (`docs/papers/counterarc_canonarc/`) | Primary Relevance |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **16** | **Minding Language Models' (Lack of) ToM**: Plug-and-Play Multi-Character Belief Tracker (Sclar et al.) | ACL 2023 | [arXiv:2306.00924](https://arxiv.org/abs/2306.00924) | `16_sclar2023_minding_lms_tom_2306.00924.pdf` | Foundational symbolic multi-character belief tracker for narratives |
| **17** | **FANToM**: A Benchmark for Stress-Testing Machine Theory of Mind in Interactions (Kim et al.) | EMNLP 2023 | [arXiv:2310.15421](https://arxiv.org/abs/2310.15421) | `17_kim2023_fantom_2310.15421.pdf` | Primary conversational ToM benchmark evaluating `canonarc` |
| **18** | **SimToM**: Think Twice — Perspective-Taking Improves LLMs' Theory-of-Mind (Wilf et al.) | ACL 2024 | [arXiv:2311.10227](https://arxiv.org/abs/2311.10227) | `18_wilf2024_simtom_think_twice_2311.10227.pdf` | Two-stage perspective filtering before ToM reasoning |
| **19** | **TimeToM**: Temporal Space is the Key to Unlocking LLMs' Theory-of-Mind (Hou et al.) | ACL 2024 Findings | [arXiv:2407.01455](https://arxiv.org/abs/2407.01455) | `19_hou2024_timetom_2407.01455.pdf` | Temporal belief-chain spaces (conceptual cousin to `as_of_step` watermarks) |
| **20** | **AutoToM**: Scaling Model-Based Mental Inference via Automated Agent Modeling (Zhang et al.) | NeurIPS 2025 (Spotlight) | [arXiv:2502.15676](https://arxiv.org/abs/2502.15676) | `20_zhang2025_autotom_2502.15676.pdf` | Automated Bayesian inverse planning over latent mental states |
| **21** | **EnigmaToM**: Improving LLMs' ToM with Neural Knowledge Base of Entity States (Xu et al.) | arXiv 2025 | [arXiv:2503.03340](https://arxiv.org/abs/2503.03340) | `21_xu2025_enigmatom_2503.03340.pdf` | Structured entity-state KB for narrative ToM tracking |
| **22** | **DEL-ToM**: Inference-Time Scaling for ToM via Dynamic Epistemic Logic (Wu et al.) | EMNLP 2025 | [arXiv:2505.17348](https://arxiv.org/abs/2505.17348) | `22_wu2025_deltom_2505.17348.pdf` | Formal DEL belief-update simulator + Process Belief Model verifier |
| **23** | **Social World Models (SWM)** (Zhou et al.) | COLM 2026 | [arXiv:2509.00559](https://arxiv.org/abs/2509.00559) | `23_zhou2026_social_world_models_2509.00559.pdf` | Explicit `$S^3AP$` representation–reasoning split matching `canonarc` + `counterarc` |
| **24** | **RecToM**: Mind the Perspective — Let's Reason Recursively for Theory of Mind (Lei et al.) | EMNLP 2026 Findings | [ACL Anthology](https://aclanthology.org/2026.findings-emnlp.276/) | `24_lei2026_rectom_mind_perspective_emnlp2026.pdf` | Recursive higher-order perspective-taking for multi-level belief nesting |

### Track C — CounterArc Layers 1–3: Epistemic Cognitive Architectures & Game-Theoretic MAS (#25–#33)

| # | Paper | Venue / Year | ID / Link | Local PDF (`docs/papers/counterarc_canonarc/`) | Primary Relevance |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **25** | **PSRO**: A Unified Game-Theoretic Approach to Multiagent RL (Lanctot et al.) | NeurIPS 2017 | [arXiv:1711.00832](https://arxiv.org/abs/1711.00832) | `25_lanctot2017_psro_1711.00832.pdf` | Foundational empirical game-theoretic meta-game response-oracle loop |
| **26** | **ReBeL**: Combining Deep RL and Search for Imperfect-Information Games (Brown et al.) | NeurIPS 2020 | [arXiv:2007.13544](https://arxiv.org/abs/2007.13544) | `26_brown2020_rebel_pbs_2007.13544.pdf` | Public Belief States (`PBS`) inspiring `counterarc`'s `public_space` / `focal_space` split |
| **27** | **JPSRO**: Multi-Agent Training beyond Zero-Sum with Correlated Equilibrium Meta-Solvers (Marris et al.) | ICML 2021 | [arXiv:2106.09435](https://arxiv.org/abs/2106.09435) | `27_marris2021_jpsro_ce_2106.09435.pdf` | General-sum Max-Entropy CCE meta-solver theory used in `MetaGameLeague` |
| **28** | **CoALA**: Cognitive Architectures for Language Agents (Sumers et al.) | TMLR 2024 | [arXiv:2309.02427](https://arxiv.org/abs/2309.02427) | `28_sumers2024_coala_2309.02427.pdf` | Direct conceptual cognitive-architecture ancestor generalized by `counterarc` |
| **29** | **Concordia**: Generative Agent-Based Modeling with Physical, Social, or Digital Grounding (Vezhnevets et al.) | DeepMind 2023 | [arXiv:2312.03664](https://arxiv.org/abs/2312.03664) | `29_vezhnevets2023_concordia_2312.03664.pdf` | Modular multi-agent simulation framework with Game Master mediation |
| **30** | **Don't Make the LLM Read the Graph: Make the Graph Think** (Sun et al.) | arXiv 2026 | [arXiv:2604.23057](https://arxiv.org/abs/2604.23057) | `30_sun2026_make_the_graph_think_2604.23057.pdf` | Proves shortlist gating beats prompt graphs & diagnoses *Planner Defiance* |
| **31** | **Why Do LLMs Struggle in Strategic Play?** Broken Links Between Observations, Beliefs & Actions (Sobotka et al.) | arXiv 2026 | [arXiv:2605.00226](https://arxiv.org/abs/2605.00226) | `31_sobotka2026_why_llms_struggle_strategic_play_2605.00226.pdf` | Mechanistically proves Observation–Belief & Belief–Action gaps solved by `counterarc` |
| **32** | **SAGE**: Structured Strategic Reasoning for Efficient LLM Game Playing (Chen et al.) | arXiv 2026 | [arXiv:2609.34342](https://arxiv.org/abs/2609.34342) | `32_chen2026_sage_strategic_reasoning_2609.34342.pdf` | Training-free equilibrium-anchored strategic reasoning & soft opponent adaptation |
| **33** | **EpiAgent**: Epistemic Self-Play for LLM Agents (Jin et al.) | arXiv 2026 | [arXiv:2610.40227](https://arxiv.org/abs/2610.40227) | `33_jin2026_epiagent_epistemic_self_play_2610.40227.pdf` | Closest 2026 epistemic MAS: explicit learnable epistemic layer + bi-level self-play RL |

### Track D — CounterArc Layer 4: Reflective Harness, Agent & Code-Space Evolution (#34–#40)

| # | Paper | Venue / Year | ID / Link | Local PDF (`docs/papers/counterarc_canonarc/`) | Primary Relevance |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **34** | **TextGrad**: Automatic "Differentiation" via Text (Yuksekgonul et al.) | Nature 2025 | [arXiv:2406.07496](https://arxiv.org/abs/2406.07496) | `34_yuksekgonul2025_textgrad_2406.07496.pdf` | Textual feedback backpropagation across compound AI components |
| **35** | **ADAS**: Automated Design of Agentic Systems (Hu, Lu & Clune) | ICLR 2025 | [arXiv:2408.08435](https://arxiv.org/abs/2408.08435) | `35_hu2025_adas_2408.08435.pdf` | Archive-based *Meta Agent Search* evolving Python agent architectures |
| **36** | **Darwin Gödel Machine (DGM)**: Open-Ended Evolution of Self-Improving Agents (Zhang et al.) | arXiv 2025 | [arXiv:2505.22954](https://arxiv.org/abs/2505.22954) | `36_zhang2025_darwin_godel_machine_2505.22954.pdf` | Open-ended Darwinian archive of empirically validated self-modifying coding agents |
| **37** | **AlphaEvolve**: A Coding Agent for Scientific and Algorithmic Discovery (Novikov et al.) | DeepMind 2025 | [arXiv:2506.13131](https://arxiv.org/abs/2506.13131) | `37_novikov2025_alphaevolve_2506.13131.pdf` | Evolutionary LLM code discovery over automated evaluators (also powers CSRO) |
| **38** | **GEPA**: Reflective Prompt Evolution Can Outperform RL (Agrawal et al.) | ICLR 2026 Oral | [arXiv:2507.19457](https://arxiv.org/abs/2507.19457) | `38_agrawal2025_gepa_2507.19457.pdf` | Trace-reflective Genetic-Pareto optimizer integrated directly as `GepaEvolutionBackend` |
| **39** | **CSRO**: Code-Space Response Oracles (Hennes et al.) | DeepMind 2026 | [arXiv:2603.10098](https://arxiv.org/abs/2603.10098) | `39_hennes2026_csro_code_space_psro_2603.10098.pdf` | Closest game-theoretic evolutionary twin: PSRO over LLM-evolved Python game bots |
| **40** | **Meta-Harness**: End-to-End Optimization of Model Harnesses (Lee et al.) | arXiv 2026 | [arXiv:2603.28052](https://arxiv.org/abs/2603.28052) | `40_lee2026_meta_harness_2603.28052.pdf` | Closest harness-evolution twin: filesystem trace archive + agentic code proposer |
