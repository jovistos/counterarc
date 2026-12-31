# 5-Layer Hexagonal Architecture & End-to-End Dataflow

CounterArc v2 separates **domain-general epistemic cognition and evolutionary game theory** from **domain-specific game rules** using a strict five-layer directed acyclic graph (DAG) of Python subpackages under `src/counterarc/`.

> [!IMPORTANT]
> Every architectural boundary documented here is enforced statically on every test run by [`tests/architecture/test_import_dag_and_isolation.py`](../../tests/architecture/test_import_dag_and_isolation.py). Accidental reverse imports, domain string leaks, reflection tunnels, or private `canonarc` accesses fail CI immediately before any runtime code executes.

---

## 1. The Strict 5-Layer Import DAG

Each subpackage in `src/counterarc/` may import **only** from its allowed upstream dependencies:

| Layer | Subpackage(s) | Allowed Internal `counterarc.*` Imports | Third-Party Boundary Notes |
|---:|---|---|---|
| **1** | `counterarc.core` | `counterarc.core` only | `canonarc` (public subpackages), `pydantic`, `numpy`, `scipy` |
| **2** | `counterarc.runtime` | `counterarc.core`, `counterarc.runtime` | `canonarc` (public subpackages), `numpy`; **never** imports `plugins`, `league`, `critic`, `archive`, or `optimizers` |
| **3** | `counterarc.league` | `counterarc.core`, `counterarc.league` | `canonarc` (`epistemics` POVs in anti-cipher), `numpy`, `scipy.optimize` (HiGHS LP & SLSQP), `scipy.stats` |
| **4a** | `counterarc.critic` | `counterarc.core`, `counterarc.critic` | `canonarc` (`epistemics` gap trajectories, `POVSpec`) |
| **4b** | `counterarc.archive` | `counterarc.core`, `counterarc.critic`, `counterarc.archive` | Pure stdlib + `core`/`critic` |
| **4c** | `counterarc.optimizers` | `counterarc.core`, `counterarc.archive`, `counterarc.optimizers` (`protocol.py` & `local_pareto.py` import only `core`, `archive`, and `optimizers.protocol`) | **Only** `optimizers/gepa_backend.py` may import optional `gepa` |
| **5a** | `counterarc.suite` | Layers 1–4 + `counterarc.suite` (never directly imports `plugins` except lazily by module string in `PluginRegistry`) | `concurrent.futures.ThreadPoolExecutor` |
| **5b** | `counterarc.plugins.<env>` | `counterarc.core` + `counterarc.plugins.<env>` (and `counterarc.suite` **only** inside `<env>/package.py`) | `canonarc.tom.ConstraintSpace`, `pydantic`, `numpy`, `scipy` |
| **5c** | `counterarc.cli` | `counterarc.core`, `counterarc.archive`, `counterarc.optimizers`, `counterarc.suite` | Entrypoint `counterarc = "counterarc.cli:main"` |
| **Facade** | `counterarc` (`__init__.py`) | Re-exports 52 curated public symbols across all layers | — |

```mermaid
flowchart BT
    subgraph L1["Layer 1: Foundation"]
        Core["counterarc.core"]
    end

    subgraph L2["Layer 2: Agent Mind"]
        Runtime["counterarc.runtime"]
    end

    subgraph L3["Layer 3: Tournament & EGTA"]
        League["counterarc.league"]
    end

    subgraph L4["Layer 4: Reflection & Evolution"]
        Critic["counterarc.critic"]
        Archive["counterarc.archive"]
        OptProto["optimizers.protocol / local_pareto"]
        OptOther["optimizers.offline_ope / params_tuner / gepa_backend"]
    end

    subgraph L5["Layer 5: Orchestration & Domains"]
        Plugins["plugins.{avalon,decrypto,leduc,welfare_diplomacy}"]
        Pkg["plugins.<env>.package"]
        Suite["counterarc.suite"]
        CLI["counterarc.cli"]
    end

    Runtime --> Core
    League --> Core
    Critic --> Core
    Archive --> Core
    Archive --> Critic
    OptProto --> Core
    OptProto --> Archive
    OptOther --> Core
    OptOther --> Archive
    OptOther --> OptProto
    Plugins --> Core
    Pkg --> Core
    Pkg --> Plugins
    Pkg --> Suite
    Suite --> Core
    Suite --> Runtime
    Suite --> League
    Suite --> Critic
    Suite --> Archive
    Suite --> OptOther
    CLI --> Core
    CLI --> Archive
    CLI --> OptOther
    CLI --> Suite
```

---

## 2. Six Hard Static Isolation Invariants

[`tests/architecture/test_import_dag_and_isolation.py`](../../tests/architecture/test_import_dag_and_isolation.py) parses the AST and token stream of every `.py` file under `src/counterarc/` to enforce six non-negotiable architectural invariants:

1. **Five-Layer Import DAG (`test_strict_five_layer_import_dag`)**: Every `import` and relative `from . import` is resolved to its fully qualified module path and checked against `_allowed_prefixes(path)`. Notice that Layer 2 (`runtime`), Layer 3 (`league`), and Layer 4 (`critic`/`archive`/`optimizers`) are **siblings** above `core`: neither `league` nor `critic` nor `optimizers` imports `CounterArcAgent`, and `runtime` never imports `league` or `plugins`. Only Layer 5 (`suite`) wires them together.
2. **Zero Domain Vocabulary Leakage (`test_zero_avalon_domain_strings_outside_plugin`, `test_zero_welfare_diplomacy_domain_strings_outside_plugin`, `test_zero_manichean_label_strings_outside_avalon`, `test_public_core_does_not_export_domain_types`)**:
   - Role names (`Merlin`, `Morgana`, `Mordred`, `Oberon`, `Percival`, `Assassin`, `quest_leader`), Welfare Diplomacy identifiers (`welfare_points`, `root_nash_welfare`, `szykman`, `cabinet_directive`, `supply_centers`), and Manichean string literals (`"good"`, `"evil"`) are **completely forbidden** outside their owning plugin directories.
   - Instead, plugins lower domain rules into domain-neutral typed epistemic algebra (`SubsetThresholdLeafSpec`, `FragileRoleSurvivalSpec`, `QuotaCoordinationSpec`, `MarkovTransitionOp`, `CommitmentEffectSpec`).
3. **Zero Reflection or Optional-Method Port Tunnels (`test_zero_getattr_port_tunnels`, `test_zero_inspect_signature_port_tunnels`)**:
   - `getattr(...)` and `inspect.signature(...)` are banned across the entire codebase (with the sole explicit exemption of vendored `plugins/<env>/sanitizer.py` scorecard readers).
   - Optional environment capabilities are expressed exclusively through `@runtime_checkable` structural sub-protocols in [`core/ports.py`](../../src/counterarc/core/ports.py) (`isinstance(env, CoarseLabelEnv)`, `isinstance(env, SpeechPreviewEnv)`, `isinstance(env, EmbedderAwareEnv)`, `isinstance(env, ActorStimulusEnv)`).
4. **Single-File `gepa` Isolation (`test_zero_gepa_imports_outside_adapter`)**:
   - Optional `gepa` imports live exclusively inside [`src/counterarc/optimizers/gepa_backend.py`](../../src/counterarc/optimizers/gepa_backend.py). Every other module programs against the zero-dependency `EvolutionBackend` protocol in [`optimizers/protocol.py`](../../src/counterarc/optimizers/protocol.py).
5. **Public-Only `canonarc` Surface (`test_zero_private_canonarc_internal_access`, `test_only_public_canonarc_subpackages_are_imported`)**:
   - Private attributes (`._runtime`), raw timeline store tunnels (`timeline.store`), and underscore-prefixed `canonarc._*` subpackages are prohibited. Only the 16 documented public `canonarc` subpackages may be imported.
6. **Plugin Independence (`test_runtime_never_imports_environment_plugins`)**:
   - Each plugin (`avalon`, `decrypto`, `leduc`, `welfare_diplomacy`) depends only on `counterarc.core` (plus `counterarc.suite.package` in `package.py`) and never cross-imports another plugin or `counterarc.runtime`.

---

## 3. Inner Loop vs. Outer Loop Separation

CounterArc divides cleanly into two nested control loops:

### 3.1 Inner Loop: One Episode Match (`Layers 1 + 2 + Plugin`)

During a single match, [`drive_match()`](../../src/counterarc/core/match.py) mediates all interactions between one `EpisodeEnv` instance and $N$ isolated `EpistemicParticipant` instances (such as [`CounterArcAgent`](../../src/counterarc/runtime/agent.py) or baseline opponents). Seats **never** communicate directly with one another or inspect the environment object.

```mermaid
sequenceDiagram
    participant Driver as drive_match (core/match.py)
    participant Env as EpisodeEnv (plugins/<env>/env.py)
    participant Agent as CounterArcAgent (runtime/agent.py)
    participant Mem as WorldMemoryAdapter & BeliefTracker
    participant Plan as Planner, Coordinator & Selector
    participant Speech as Framer & VerifiedSpeechPipeline

    Driver->>Env: participants(), epistemic_seed(seat), initial_observations()
    loop For each seat
        Driver->>Agent: initialize_epistemics(seed)
        Driver->>Agent: observe(observations_for_seat(initial_events, seat))
        Agent->>Mem: ingest_event() + apply_op()
    end

    loop While stage := env.current_stage() is not terminal
        alt stage.kind == "chance"
            Driver->>Env: advance_chance(stage)
        else sequential or simultaneous decision stage
            Driver->>Agent: belief_view()
            Driver->>Env: legal_actions(actor, stage, belief_view)
            opt communication stage
                Driver->>Env: communication_goals(), sanitizer_for(), preview_speech_ops()
            end
            Driver->>Agent: decide(stage, legal_actions, context=TurnContext)
            Agent->>Plan: evaluate(legal_actions) [Slots 2 & 3] + resolve_coordination() + select() [Slot 5]
            opt stage has ChannelSpec or communication modality
                Agent->>Speech: frame() [Slot 4] + generate() [Slot 6 + 4 canonarc.verify rules]
                Speech->>Mem: commit_speech()
            end
            Agent-->>Driver: TurnDecision(action_id, utterance, metadata)
            Driver->>Env: apply(decisions)
            Env-->>Driver: tuple[ObservationEvent, ...]
        end
        opt stage.calibration_timing == "pre_observe"
            Driver->>Driver: CalibrationEvaluator.evaluate_step()
        end
        loop For each seat
            Driver->>Agent: observe(observations_for_seat(events, seat))
            Agent->>Mem: ingest_event() [breach/hypocrisy check] + apply_op() [Slot 1]
        end
        opt stage.calibration_timing == "post_observe"
            Driver->>Driver: CalibrationEvaluator.evaluate_step()
        end
    end

    Driver->>Env: seat_outcomes(), ground_truth_labels()
    loop For each seat
        Driver->>Agent: finish_match(outcome), exported_world(), cognitive_trace()
    end
    Driver-->>Driver: Return MatchRecord
```

### 3.2 Outer Loop: Tournament Evaluation & Reflective Genome Evolution (`Layers 3 + 4 + 5`)

Around `drive_match()`, [`MatchEvaluator`](../../src/counterarc/suite/evaluator.py) and `suite/` workflows orchestrate duplicate-deal seat rotations, statistical hypothesis tests, equilibrium meta-solvers, hindsight post-mortem critique, offline trace replay, and multi-objective genome search:

```mermaid
flowchart LR
    Seed["Seed Genome (GEN0_GENOME)"] --> Eval["MatchEvaluator.evaluate_batch"]

    subgraph Tournament["Layer 3: Duplicate Tournament"]
        Eval --> Exec["ParallelMatchExecutor (Per-Deal InferenceSession)"]
        Exec --> Runner["DuplicateMatchRunner (Topology Rotations)"]
        Runner --> GateA["FrozenListenerGate (Tier-A Hygiene)"]
        GateA --> Summary["EvaluationSummary & Paired Stats"]
    end

    Summary --> Critic["EpistemicCritic (8-Source 6-Slot Blame Attribution)"]
    Critic --> Harvest["Payload Bank Harvest (Beliefs, Leaves, Frontiers)"]
    Harvest --> Archive["TraceArchive (Immutable Candidate Snapshot + Ledger)"]

    Archive --> Feasibility["Deb Feasibility & Pareto Frontier Update"]
    Feasibility --> Parent["UCB + NSGA-II Crowding Parent Selection"]

    subgraph Offspring["Candidate Generation & Pre-Screening"]
        Parent --> Mutate["MetaHarnessProposer / Slot Crossover / ParamsTuner (OPE + Sep-CMA-ES)"]
        Mutate --> Rung0["Rung0BehavioralGate (AST Hash & Payload Sensitivity)"]
        Rung0 --> Race["Sequential CRN Paired Racing (m = 4 -> 8 -> 16, Empirical Bernstein)"]
    end

    Race -->|"Survives"| Eval
    Race -->|"Early Reject"| RejectLog["rejected_diffs.jsonl"]

    Feasibility -->|"PSRO Mode"| League["MetaGameLeague (Minimax LP / Max-Entropy CCE)"]
    Feasibility -->|"Final Champion"| Sealed["Sealed Holdout Report + Tier-B KL Probe + 6 Report Gates"]
```

---

## 4. Key Architectural Design Choices

### 4.1 Typed Epistemic IR Instead of Prompt Scraping
Environment plugins never return raw text observations for the runtime to regex-parse into beliefs, nor does the runtime know what a "quest fail", "raise", or "winter disband" means. Instead:
- Plugins attach typed [`BeliefUpdateOp`](../reference/layer1-core.md#32-beliefupdateop-discriminated-union-fielddiscriminatorop_kind) payloads (`ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, `CommitmentObservedOp`, `RelationalClaimOp`) to `ObservationEvent.epistemic_ops`.
- Plugins attach typed lookahead trees (`OutcomeBranchSpec` with `PointLeafSpec`, `CredalLeafSpec`, or `SubsetThresholdLeafSpec`), signaling previews (`ActionLikelihoodOp`), survival discounts (`FragileRoleSurvivalSpec`), hard safety vetoes (`SubsetZeroGuard`), and symmetry breakers (`QuotaCoordinationSpec`, `PartitionCoordinationSpec`) to `ActionCandidate`.

### 4.2 Code-and-Prompt Hybrid Genome (4 `.py` + 2 `.md` Slots)
Pure prompt evolution struggles with arithmetic calibration, probability tempering, and Pareto dominance pruning; pure code evolution cannot author flexible natural-language rhetoric or multi-hop tactical plans. CounterArc splits the cognitive genome cleanly across modalities:
- **4 Sandboxed Pure-Python Slots** (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `discourse_policy.py`) control numerical Bayesian evidence tempering, continuation scoring, credal-interval Pareto pruning, and quantitative rhetorical posture—executing deterministically in microseconds with zero LLM token cost and exposing `PARAMS` / `PARAM_BOUNDS` headers for continuous Sep-CMA-ES offline tuning.
- **2 Markdown Prompt Slots** (`strategic_playbook.md`, `persuasion_framer.md`) steer high-level action selection among surviving Pareto-undominated actions and shape natural-language speech drafts before `canonarc.verify` auditing.

### 4.3 Common Random Numbers (CRN) & Topology-Aware Rotations
Multi-agent hidden-information games suffer from severe deal variance (e.g., being dealt a King vs. a Jack in Leduc, or landing on a 2-player Spy team vs. 3-player Resistance in Avalon). CounterArc eliminates deal and seat luck structurally:
- Every preset deal is replayed across complementary faction assignments (`FactionSwapDesign` for 2-faction zero-sum/team-zero-sum; `FocalFactionRotationDesign` 1-vs-$(N-1)$ across all $N$ sovereign powers for general-sum games).
- Per-deal seeds (`base_seed * 100_003 + deal_index * 997`) and per-rotation seeds (`deal_seed + rotation_index * 7919`) depend **only** on the preset index and rotation index—never on worker thread scheduling or cache state—enabling tight paired confidence intervals and early-stopping empirical-Bernstein races after as few as 4 deals.
