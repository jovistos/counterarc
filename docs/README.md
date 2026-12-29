<p align="center">
  <img src="assets/counterarc-logo.jpg" alt="CounterArc" width="460" />
</p>

# CounterArc v2 — System & Architecture Documentation

Welcome to the engineering and architectural documentation hub for **CounterArc v2**: a domain-general **epistemic cognitive architecture** and **empirical game-theoretic evolution harness** for imperfect-information multi-agent environments built on top of the public `canonarc` world-state engine.

---

## Three Lenses on CounterArc

1. **Cognitive & Multi-Agent AI**: Rather than prompting an LLM directly over a flat text transcript (`A0`), CounterArc embeds the model inside **five structured cognitive faculties**—episodic/commitment memory, multi-space Theory of Mind, silent common-knowledge coordination, speculative signaling lookahead with credal Pareto shielding, and audience-aware verified speech—parameterized by a bounded **6-slot cognitive genome** (`DEFAULT_COGNITIVE_SCHEMA`).
2. **Empirical Game Theory & Evolution**: Around that single-seat cognitive runtime, CounterArc wraps topology-aware duplicate-deal rotations, non-parametric paired hypothesis tests, Sequential Probability Ratio / empirical-Bernstein racing, exact LP/SLSQP equilibrium solvers (Minimax and Maximum-Entropy CCE), Stationary PSRO, zero-rollout omniscient hindsight critics, Rung-0 behavioral gates, and offline trace-replay hyperparameter tuning.
3. **Hexagonal Software Systems**: The repository enforces a **strict 5-layer import DAG** with zero domain vocabulary outside environment plugins, zero `getattr`/`inspect.signature` port tunnels, physical per-seat memory isolation, deterministic AST-validated sandboxing, single-file `gepa` isolation, and bit-identical offline multithreaded concurrency.

---

## Visual System Map

```mermaid
flowchart TD
    CLI["Layer 5: CLI & Suite (cli.py, suite/)"]
    Plugins["Layer 5: Environment Plugins (avalon, decrypto, leduc, welfare_diplomacy)"]
    Optimizers["Layer 4: Evolution & Archive (critic/, archive/, optimizers/)"]
    League["Layer 3: League & EGTA (league/)"]
    Runtime["Layer 2: 6-Slot Cognitive Runtime (runtime/)"]
    Core["Layer 1: Core Ports, Epistemic IR, Sandbox, Match Driver (core/)"]
    CanonArc["External Dependency: Public canonarc API"]

    CLI --> Optimizers
    CLI --> Core
    CLI --> Suite["BenchmarkSuite & ParallelMatchExecutor"]
    Suite --> Plugins
    Suite --> Optimizers
    Suite --> League
    Suite --> Runtime
    Suite --> Core
    Plugins --> Core
    Optimizers --> Core
    League --> Core
    Runtime --> Core
    Runtime --> CanonArc
    Core --> CanonArc
```

---

## Modular Documentation Map

This documentation suite is organized into four modular tracks so you can jump straight to architectural invariants, layer-by-layer API internals, environment plugin mechanics, or operational workflows.

### 1. Architecture & Cross-Cutting Invariants (`docs/architecture/`)

| Document | Scope |
|---|---|
| [5-Layer Hexagonal DAG & Dataflow](architecture/overview.md) | Package import DAG, static boundary assertions, online turn dataflow (`drive_match`), and outer evolutionary loop dataflow. |
| [Zero-Leak Epistemic Model & CanonArc Boundary](architecture/epistemic-isolation-and-canonarc.md) | Per-seat `canonarc.World.ephemeral()` isolation, `public`/`group`/`chain` visibility scopes, `focal`/`public`/`group` belief routing, public `canonarc` subpackage boundary, and 5-tier anti-leak speech defense. |
| [6-Slot Cognitive Genome & Sandbox](architecture/cognitive-genome-and-sandbox.md) | `DEFAULT_COGNITIVE_SCHEMA`, exact contracts and bounds for all 6 `.py`/`.md` slots, `PARAMS`/`PARAM_BOUNDS` headers (40 continuous parameters), AST rules, `_MATH_PRELUDE`, and dual-mode `SandboxedSlotRunner` timeout isolation. |

### 2. Layer-by-Layer Module Reference (`docs/reference/`)

| Document | Packages Covered | Key Modules & Abstractions |
|---|---|---|
| [Layer 1: Core Reference](reference/layer1-core.md) | `counterarc.core` | `GameTopology`, `ChannelSpec`, `StageSpec`, `BeliefUpdateOp` (6 variants), `ActionCandidate` lookahead algebra, `EpisodeEnv` & `EpistemicParticipant` protocols (+8 optional sub-protocols), `CalibrationEvaluator`, `QuantalLikelihoodSynthesizer`, `LLMClient`/`InferenceSession`/`ComputeBudget`, `drive_match`. |
| [Layer 2: Cognitive Runtime Reference](reference/layer2-runtime.md) | `counterarc.runtime` | `CounterArcAgent` lifecycle & `fork()`, `WorldMemoryAdapter` & `CommitmentParser`, `HeterogeneousBeliefTracker` (L0/L1/L2 tempered mixture), `SymmetryCoordinator` (SHA-256 rank rotation), `SpeculativeSignalingPlanner` & `FrontierActionSelector`, `CrediblePersuasionFramer` & `VerifiedSpeechPipeline`, `EpisodeCognitiveTrace`. |
| [Layer 3: League & EGTA Reference](reference/layer3-league.md) | `counterarc.league` | Topology-aware `RotationDesign`s, `DuplicateMatchRunner` & `EvaluationSummary`, paired McNemar/sign-flip/bootstrap/empirical-Bernstein racing, Tier-A & Tier-B `FrozenListenerGate`, `ZeroSumMinimaxSolver`, `MaxEntropyCCESolver`, `MetaGameLeague` (Stationary PSRO), `UnilateralRegretEvaluator` (`ApproxNashConv`). |
| [Layer 4: Critic, Archive, & Optimizers Reference](reference/layer4-evolution.md) | `counterarc.critic`, `archive`, `optimizers` | 8-source 6-slot `EpistemicCritic` & `RLVRExporter`, append-only `TraceArchive` disk schema, `MetaHarnessProposer`, `Rung0BehavioralGate`, Deb's lexicographic feasibility, `LocalParetoBackend`, isolated `GepaEvolutionBackend`, zero-LLM `OfflineTraceEvaluator` (OPE), `ParamsTuner` (LHS + Sep-CMA-ES). |
| [Layer 5: Suite, Report Gates, & CLI Reference](reference/layer5-suite-and-cli.md) | `counterarc.suite`, `cli.py`, `scripts/` | `EnvironmentPackage`, `PluginRegistry` & entry points, `ParallelMatchExecutor`, `BenchmarkSuite` (deal caching, grouped `.py`-vs-`.md` Slot Shapley, exact `NashConv`), 6-gate `build_report` pipeline, and complete `counterarc` CLI reference. |

### 3. Environment Plugins (`docs/plugins/`)

| Document | Topology | Highlights |
|---|---|---|
| [Plugin Architecture & Authoring Guide](plugins/README.md) | Any (`zero_sum`, `team_zero_sum`, `general_sum`, `cooperative`) | Standard 8-module plugin layout, zero-leak POV checklist, disjoint CRN preset splits, and step-by-step guide to building a new environment plugin. |
| [Avalon Plugin](plugins/avalon.md) | `team_zero_sum` (`resistance` vs `spies`) | 5p/6p/7p hidden-role variants, asymmetric night vision, world-conditioned `ActionLikelihoodOp`s, anonymous quest constraints/binomial counts, zero-leak `QuotaCoordinationSpec`, Merlin `FragileRoleSurvivalSpec`. |
| [Decrypto Plugin](plugins/decrypto.md) | `team_zero_sum` (`encryptor` vs `interceptor`) | 3-seat asymmetric clue signaling, disjoint 680-word pools, 12-world style `ConstraintSpace` + analytical $O(24)$ code posteriors, neural/n-gram similarity, Hungarian baseline, slot-preserving clue sanitizer. |
| [Leduc Hold'em Plugin](plugins/leduc.md) | `zero_sum` (`player_0` vs `player_1`, `bb`) | 240 canonical deals, silent & `table_talk` variants, 30-world hole-card space + flop card-removal constraints, exact POV equity & Bayesian raise-response EV, free-fold catastrophe guard, exact 288-infoset CFR+ solver & prefix-forking `NashConv`. |
| [Welfare Mini-Diplomacy Plugin](plugins/welfare-diplomacy.md) | `general_sum` (`triad_3p`, `quad_4p`, `WP` & `RNW`) | Instance-isolated DATC adjudicator + voluntary disarmament, bilateral `press:<a>-<b>` group channels + public `summit`, 3-stance `MarkovTransitionOp` drift, `CommitmentEffectSpec` betrayal tracking, cross-channel & cabinet-tag sanitizer. |

### 4. Operations, Configuration, & Testing (`docs/guides/`)

| Document | Scope |
|---|---|
| [Installation, Providers, & Reproducibility](guides/configuration-and-providers.md) | Python environment setup, `.env` keys & endpoints (`stub`, `openai`, `deepseek`, `gemini`, `lmstudio`, `ollama`), proposer/player model routing, neural embedders, and deterministic seeding/concurrency guarantees. |
| [Testing, Static Gates, & Verification](guides/testing-and-verification.md) | Single-threaded BLAS `pytest-xdist` workflow, `ruff` & `mypy` checks, shared `ToyEnv` fixtures, and complete catalog of all 37 test modules across static isolation, zero-leak invariants, and solver correctness. |

---

## Companion Repository Collections

Alongside this engineering reference, `docs/` contains three specialized collections:
- **Conceptual Textbook (`docs/textbook/README.md`)**: Mathematical foundations and pedagogical walkthrough (Chapters 1–9).
- **Benchmark & Metric Atlases (`docs/benchmarks/README.md`)**: Gated empirical evaluations, genome forensics, and SOTA comparisons (Chapters 10–14).
- **Related Work (`docs/related_work/`)**: Architectural comparisons between CounterArc, CanonArc, and external multi-agent / Theory-of-Mind systems.

---

## Repository Directory Layout

```text
counterarc/
├── pyproject.toml                 # Package metadata, dependencies, ruff/mypy/pytest config, CLI script
├── AGENTS.md                      # Workspace testing guidelines (BLAS threads + pytest-xdist)
├── README.md                      # Top-level project overview & quickstart
├── scripts/
│   └── generate_benchmark_tables.py  # Standalone CLI wrapper around counterarc.suite.report.build_report
├── src/counterarc/
│   ├── __init__.py                # 52-symbol top-level public facade
│   ├── cli.py                     # counterarc CLI (crossplay, evolve, ablate, exploit, nash-conv, build-report, inspect-archive)
│   ├── core/                      # Layer 1: Topology, channels, epistemic IR, genome schema, sandbox, ports, QBR, calibration, LLM, match driver
│   ├── runtime/                   # Layer 2: 6-slot cognitive agent (memory, belief tracker, coordinator, planner, selector, persuasion, speech, trace)
│   ├── league/                    # Layer 3: Rotations, duplicate match runner, paired stats/racing, anti-cipher gate, minimax/CCE solvers, regret
│   ├── critic/                    # Layer 4a: 6-slot hindsight epistemic post-mortem critic & RLVR dense reward exporter
│   ├── archive/                   # Layer 4b: Append-only TraceArchive, MetaHarnessProposer, & Rung0BehavioralGate
│   ├── optimizers/                # Layer 4c: EvolutionBackend protocol, LocalParetoBackend, GepaEvolutionBackend, OfflineTraceEvaluator, ParamsTuner
│   ├── suite/                     # Layer 5a: EnvironmentPackage, PluginRegistry, ParallelMatchExecutor, BenchmarkSuite, 6-gate report builder
│   └── plugins/                   # Layer 5b: Four domain-isolated environment packages (avalon, decrypto, leduc, welfare_diplomacy)
├── tests/                         # 37 pytest modules + conftest.py shared ToyEnv fixtures
├── runs/                          # Git-ignored local run artifacts, TraceArchives, & sealed reports
└── docs/
    ├── README.md                  # This documentation hub
    ├── architecture/              # System DAG, epistemic isolation, 6-slot genome & sandbox specs
    ├── reference/                 # Layer 1–5 module & API references
    ├── plugins/                   # Plugin authoring guide + Avalon, Decrypto, Leduc, Welfare Diplomacy references
    ├── guides/                    # Provider configuration, reproducibility, & test suite guide
    ├── assets/                    # Project branding & shared diagrams
    ├── textbook/                  # Conceptual textbook (Ch. 1–9)
    ├── benchmarks/                # Empirical benchmark atlases (Ch. 10–14)
    └── related_work/              # Related work comparisons
```

---

## Core Glossary

| Term | Definition |
|---|---|
| **`A0` (Flat-Transcript Baseline)** | External LLM baseline (`FlatTranscript*Participant`) prompted with a static private role header and a rolling public transcript, without `canonarc` memory, `ConstraintSpace` beliefs, lookahead shielding, or preflight verification. |
| **`BeliefUpdateOp`** | Discriminated Pydantic union (`ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, `CommitmentObservedOp`, `RelationalClaimOp`) attached to `ObservationEvent.epistemic_ops` so plugins drive agent belief updates without mutating agent state directly. |
| **`ConstraintSpace`** | Exact finite joint hypothesis distribution from `canonarc.tom` storing an `(W, E)` integer label matrix and `(W,)` log-weights over all consistent hidden-state worlds. |
| **Credal-Interval Pareto Shield** | Action filter in `SpeculativeSignalingPlanner._apply_shield` (parameterized by Slot 3 `frontier_policy.py`) that prunes actions whose upper credal bounds are dominated by another action's lower credal bounds across `signal`, `continuation`, `safety`, and `exploration` axes. |
| **`focal_space` vs `public_space`** | Dual Theory-of-Mind distributions maintained per seat: `focal_space` incorporates all `public`, `group`, and private `chain` observations visible to the seat; `public_space` incorporates **only** `scope="public"` observations to model an uninformed spectator. |
| **`FrozenListenerGate`** | Two-tier anti-steganography gate (`league/anti_cipher.py`): Tier-A checks deterministic lexical/structural hygiene and mandatory speech compliance on every match; Tier-B compares playbook-equipped vs neutral zero-state listener posteriors via KL divergence (`<= 0.35` nats) plus format/acrostic detectors. |
| **`GroupSpaceSpec`** | Auxiliary `ConstraintSpace` tracking either shared common knowledge of a coalition/channel the seat belongs to (`kind="own"`) or a counterfactual subgroup the seat does not belong to (`kind="projected"`, e.g., `role="adversary_observer"`). |
| **`HarnessGenome` (`GEN0_GENOME`)** | Immutable 6-slot cognitive genome comprising 4 sandboxed pure-Python policies (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `discourse_policy.py`) and 2 Markdown prompt policies (`strategic_playbook.md`, `persuasion_framer.md`). |
| **`Rung0BehavioralGate`** | Millisecond zero-LLM pre-screen (`archive/rung0_gate.py`) that rejects AST-identical no-op mutations and Python slot changes that produce zero output diffs across `TraceArchive`'s harvested `payload_bank.json` (or `SlotSpec.contract_samples`). |
| **Stationary PSRO** | Empirical game-theoretic evolution protocol where Pareto fitness is scored against a frozen anchor pool (preserving cross-generation comparability) while accepted Pareto survivors expand a `MetaGameLeague` solved via HiGHS Minimax LP or 3-stage Max-Entropy CCE. |
