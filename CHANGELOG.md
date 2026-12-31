# Changelog

All notable changes to `counterarc` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

Initial public release of **CounterArc**, a domain-general online epistemic cognitive architecture and empirical game-theoretic evolution lab built on top of [`canonarc>=0.4.0`](https://github.com/jovistos/canonarc).

### Added

- **Layer 1 — Domain-Neutral Core Contracts, Epistemic IR & AST Sandbox (`counterarc.core`):**
  - Reflection-free `EpisodeEnv` and `EpistemicParticipant` protocols supporting sequential and simultaneous multi-agent stages (`StageSpec`, `ChannelSpec`, `GameTopology`).
  - Typed epistemic intermediate representation (`EpistemicSeed`, `ObservationEvent`, `ActionLikelihoodOp`, `ActionCandidate`, `SpeechActSpec`, `GroundTruthTarget`, `EpisodeCognitiveTrace`).
  - Portable 6-slot `HarnessGenome` & `GenomeSchema` with AST-validated pure-function execution (`SandboxValidator`, `SandboxedSlotRunner`) and 40 bounded continuous `PARAMS`.
  - Thread-safe multi-provider `LLMClient`, `InferenceSession` budget accounting, and `CachedEmbedder` supporting `stub` (offline zero-I/O), `openai`, `deepseek`, `gemini`, and `lmstudio` / `ollama`.
  - Quantal-response likelihood synthesis (`QuantalLikelihoodSynthesizer`), proper scoring & ECE `CalibrationEvaluator`, credal Pareto dominance utilities, and flat-transcript `A0` baseline anchor.
- **Layer 2 — Online 6-Slot Epistemic Agent Runtime (`counterarc.runtime`):**
  - `WorldMemoryAdapter` wrapping physically isolated per-seat `canonarc.World.ephemeral()` timelines with `public`, `group`, and `chain` visibility scopes plus bilateral commitment-breach and cross-channel `facade_reversal` tracking.
  - `HeterogeneousBeliefTracker` maintaining parallel Bayesian belief spaces (`focal_space`, `public_space`, and subgroup spaces) over `canonarc.tom.ConstraintSpace`.
  - `SymmetryCoordinator` providing zero-leak common-knowledge allied task partitioning via public-history SHA-256 rank rotation.
  - `SpeculativeSignalingPlanner` & `FrontierActionSelector` combining continuation value, fragile-secret exposure penalty, credal `[lo, hi]` Pareto shielding, mutual-information tie-breaking, and quantal frontier mixing (`--frontier-mix-tau`).
  - `CrediblePersuasionFramer` (forked Inverse-RSA audience preview) & 5-tier `VerifiedSpeechPipeline` enforcing POV secret-leak, public-ledger, commitment-budget, and observer-shift verification gates with deterministic domain sanitizer fallback.
  - Frozen domain-neutral `GEN0_GENOME` (`DEFAULT_COGNITIVE_SCHEMA`: `likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `discourse_policy.py`, `strategic_playbook.md`, `persuasion_framer.md`).
- **Layer 3 — Empirical Game-Theoretic League & Statistical Verification (`counterarc.league`):**
  - Topology-aware duplicate-deal `RotationDesign`s (`crossplay`, `selfplay`, `coalition_defense`) and `DuplicateMatchRunner`.
  - Paired bootstrap 95% confidence intervals, exact two-sided McNemar / sign-flip tests, and empirical-Bernstein early racing.
  - Exact HiGHS LP `ZeroSumMinimaxSolver`, SLSQP `MaxEntropyCCESolver`, Stationary `MetaGameLeague` (PSRO), and out-of-sample `UnilateralRegretEvaluator` (`ApproxNashConv`).
  - Two-tier `FrozenListenerGate` (public secret predictability + held-out frozen-listener KL probe) blocking steganographic prompt ciphers during evolution.
- **Layer 4 — Omniscient Hindsight Critic, Archive & Genome Optimizers (`counterarc.critic`, `counterarc.archive`, `counterarc.optimizers`):**
  - `EpistemicCritic` computing zero-rollout hindsight counterfactual post-mortems and verification/contradiction/calibration `ReflectiveCase`s across all 6 genome slots, with optional RLVR JSONL export.
  - Immutable `TraceArchive` lineage store, `Rung0BehavioralGate`, and archive-grounded `MetaHarnessProposer` with decoupled player/proposer model routing.
  - Zero-dependency `LocalParetoBackend`, isolated optional `GepaEvolutionBackend` (`counterarc[gepa]`), and zero-LLM `OfflineTraceEvaluator` + `Sep-CMA-ES` `ParamsTuner`.
- **Layer 5 — Declarative Suite, CLI & Four First-Party Environment Plugins (`counterarc.suite`, `counterarc.plugins`, `counterarc.cli`):**
  - `EnvironmentPackage`, `PluginRegistry` (including external `[project.entry-points."counterarc.plugins"]` discovery), deterministic `ParallelMatchExecutor`, `MatchEvaluator`, `EvolutionWorkflow`, grouped `.py`-vs-`.md` Slot Shapley ablations, and 6-gate `build_report` integrity validator.
  - **`avalon`** (`team_zero_sum`, 5–7 seats): instance-isolated social-deduction engine, deterministic train/val/holdout preset decks, combinatorial `naive` baseline, public-discussion leak verification, and Merlin camouflage appraisal.
  - **`decrypto`** (`team_zero_sum`, 2v1 signaling): 680-word vocabulary bank, public `clue_broadcast`, Hungarian `linear_sum_assignment` + cached neural/n-gram `naive` baseline, and dual-wall semantic encryption appraisal.
  - **`leduc`** (`zero_sum`, 2-player poker): silent and `table_talk` variants, exact 288-infoset CFR+ Nash solver (`cfr`), `naive` pot-odds and `rlcard_v1` baselines, and exact prefix-tree `NashConv` (`mbb/hand`) evaluator via `CounterArcAgent.fork()`.
  - **`welfare_diplomacy`** (`general_sum`, 3–4 powers): `triad_3p` and `quad_4p` maps, simultaneous order adjudication, bilateral `press` + public `summit` channels, 3-stance Markovian belief tracking, and `SmartDisband` / `exploiter` / `mixed` baselines.
  - `counterarc` CLI providing `crossplay`, `evolve`, `ablate`, `exploit`, `nash-conv`, `build-report`, and `inspect-archive`.
- **Documentation, Textbook, Benchmark Atlases & Research Paper:**
  - Complete 5-layer architecture & API reference (`docs/architecture/`, `docs/reference/`), plugin authoring & provider guides (`docs/plugins/`, `docs/guides/`), 9-chapter conceptual textbook (`docs/textbook/`), 5-chapter empirical benchmark & 70+ paper SOTA atlases (`docs/benchmarks/`), and Quarto research manuscript (`paper/`).
  - Strict static mypy typing across `src` and `tests`, PEP 561 `py.typed` marker, architectural DAG & zero-domain-leak enforcement tests, `CITATION.cff`, and CI / PyPI Trusted Publishing workflows.

[0.1.0]: https://github.com/jovistos/counterarc/releases/tag/v0.1.0
