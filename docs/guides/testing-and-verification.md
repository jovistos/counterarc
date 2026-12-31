# Testing, Static Gates, & Verification Guide

CounterArc ships with **38 `pytest` test modules** organized across **7 architectural layer directories** under [`tests/`](../../tests/) (`architecture/`, `core/`, `runtime/`, `league/`, `evolution/`, `suite/`, and `plugins/`), covering static architectural isolation, AST/process sandboxing, zero-leak POV boundaries, Bayesian belief modulation, credal Pareto shielding, verified speech, EGTA solvers, Stationary PSRO, sequential empirical-Bernstein racing, and all four vendored game engines.

---

## 1. Running Tests, Linting, & Type Checking

### 1.1 Full Test Suite (`pytest-xdist` + Single-Threaded BLAS)
Because CounterArc vectorizes `ConstraintSpace` updates, Sep-CMA-ES, and HiGHS/SLSQP solvers with NumPy and SciPy, always pin BLAS thread pools to `1` when running `pytest -n auto` so parallel worker processes do not oversubscribe CPU cores (per [`AGENTS.md`](../../AGENTS.md)):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -n auto
```

### 1.2 Targeted Single-File or Interactive Debugging Runs
When running a single test file or `--pdb`, omit `-n auto` (or pass `-n 0`) to skip `xdist` worker startup overhead:

```bash
.venv/bin/python -m pytest -n 0 tests/architecture/test_import_dag_and_isolation.py
.venv/bin/python -m pytest -n 0 tests/plugins/leduc/test_epistemics_and_zero_leak.py --pdb
```

### 1.3 Static Linting (`ruff`) & Type Checking (`mypy`)
```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src tests
```
- **Ruff config (`pyproject.toml`)**: `target-version = "py311"`, `line-length = 110`, rules `E`, `F`, `I` (isort), `UP` (pyupgrade), `B` (flake8-bugbear).
- **Mypy config (`pyproject.toml`)**: `python_version = "3.11"`, `check_untyped_defs = true`, `no_implicit_optional = true`, `packages = ["counterarc"]`.

---

## 2. Shared Test Fixtures (`tests/conftest.py`)

[`tests/conftest.py`](../../tests/conftest.py) provides domain-neutral infrastructure fixtures so core, runtime, league, critic, and optimizer tests execute in milliseconds without loading full game engines:

- **`ToyEnv` (`toy_env`)**: Minimal 2-seat (`"s0"`, `"s1"`), 2-faction (`"alpha"`, `"beta"`) `team_zero_sum` `EpisodeEnv` supporting both silent action mode (`talk=False`) and public discussion mode (`talk=True` with `CommitmentObservedOp` and `ActionLikelihoodOp`).
- **`ToyNaiveParticipant`**: Deterministic `BaseParticipantMixin` anchor choosing the first legal action and uttering `"I follow the public record."` on channels.
- **`toy_package` & `toy_suite`**: Complete `EnvironmentPackage` and `MatchEvaluator` wired over `ToyEnv`.
- **`tiny_genome` & `stub_client`**: `GEN0_GENOME` and `LLMClient("stub")`.

---

## 3. Complete Test Suite Catalog (38 Modules Across 7 Layer Folders)

### 3.1 Architectural Isolation (`tests/architecture/` — 1 Module)
| Test Module | Invariants Verified |
|---|---|
| [`architecture/test_import_dag_and_isolation.py`](../../tests/architecture/test_import_dag_and_isolation.py) | Strict 5-layer import DAG, zero `getattr`/`hasattr`/`inspect.signature` port tunnels, single-file `gepa` isolation, zero domain/Manichean vocabulary leaks, public-only `canonarc` imports (blocking `_`-prefixed symbols), and zero concrete slot filename substrings outside `runtime/schema.py`. |

### 3.2 Layer 1 Core Primitives (`tests/core/` — 8 Modules)
| Test Module | Invariants Verified |
|---|---|
| [`core/test_calibration_and_qbr.py`](../../tests/core/test_calibration_and_qbr.py) | `CalibrationEvaluator` multi-class/composite Brier, log-loss, 10-bin ECE, `QuantalLikelihoodSynthesizer`, and `quantal_frontier_distribution` credal tie-set determinism. |
| [`core/test_discourse.py`](../../tests/core/test_discourse.py) | `DiscoursePosture` normalization, commitment budget clamping, and channel modality separation (`action`, `communication`, `joint`). |
| [`core/test_epistemic_ir.py`](../../tests/core/test_epistemic_ir.py) | `BeliefView`, `EpistemicSeed`, 6 `BeliefUpdateOp` discriminated union contracts, `ActionCandidate` lookahead algebra, and `GameTopology` utility normalization. |
| [`core/test_genome_and_roles.py`](../../tests/core/test_genome_and_roles.py) | `SlotSpec`, `GenomeSchema`, `HarnessGenome` auto-defaulted `slot_kinds`, `ProposalBatch`, communication-slot auto-gating, and `GEN0_GENOME` `PARAMS` parity (`b0435c9c04a4`). |
| [`core/test_json_and_sanitizers.py`](../../tests/core/test_json_and_sanitizers.py) | `<think>` stripping, two-compartment JSON extraction, and deterministic `DraftSanitizer` span repair. |
| [`core/test_llm_and_match.py`](../../tests/core/test_llm_and_match.py) | Provider normalization, `contextvars` stage accounting, `ComputeBudget`, `CachedEmbedder`, `drive_match` observation filtering, and pre/post-observe calibration timing. |
| [`core/test_pareto_and_bayesian.py`](../../tests/core/test_pareto_and_bayesian.py) | Pure credal-interval Pareto dominance pruning (`credal_pareto_prune`) and tempered L0/L1/L2 Bayesian mixture updates. |
| [`core/test_sandbox.py`](../../tests/core/test_sandbox.py) | `SandboxValidator` AST whitelist/blacklist, dunder/private attribute bans, `PARAMS`/`PARAM_BOUNDS` validation, `_MATH_PRELUDE` edge cases, main-thread `SIGALRM` and worker-thread `forkserver` timeout kills. |

### 3.3 Layer 2 Cognitive Runtime (`tests/runtime/` — 6 Modules)
| Test Module | Invariants Verified |
|---|---|
| [`runtime/test_belief_tracker.py`](../../tests/runtime/test_belief_tracker.py) | `HeterogeneousBeliefTracker` dual `public_space` vs. `focal_space` isolation, `GroupSpaceSpec` (`off|own|all`, `own` vs. `projected`), Slot 1 modulation bounds, and `RelationalClaimOp` updates. |
| [`runtime/test_coordinator.py`](../../tests/runtime/test_coordinator.py) | `SymmetryCoordinator` common-knowledge group intersection and SHA-256 public-history rank rotation for `QuotaCoordinationSpec` and `PartitionCoordinationSpec`. |
| [`runtime/test_memory_and_commitments.py`](../../tests/runtime/test_memory_and_commitments.py) | Per-seat `WorldMemoryAdapter`, `supersedes_kind` active state formatting, `CommitmentParser`, cross-channel `facade_reversal` hypocrisy, and `OpponentBreachEvent` retirement. |
| [`runtime/test_persuasion_and_speech.py`](../../tests/runtime/test_persuasion_and_speech.py) | Slot 4 `discourse_policy.py` posture adaptation, `CrediblePersuasionFramer`, `VerifiedSpeechPipeline` 4-rule `canonarc.verify` preflight, and speech-act verification stripping. |
| [`runtime/test_planner_and_selector.py`](../../tests/runtime/test_planner_and_selector.py) | `SpeculativeSignalingPlanner`, terminal leaf bypass, `SubsetZeroGuard`, mandatory `"continuation"` Pareto axis, Shannon MI VoI, `FragileRoleSurvivalSpec`, and `FrontierActionSelector` two-compartment advisory/hard selection. |
| [`runtime/test_speech_appraiser.py`](../../tests/runtime/test_speech_appraiser.py) | Zero-LLM `SpeechAppraiser` utterance simulation, `discourse_mode="signaling"` scoring, and recipient-scoped audience shift previews. |

### 3.4 Layer 3 League & EGTA (`tests/league/` — 4 Modules)
| Test Module | Invariants Verified |
|---|---|
| [`league/test_anti_cipher_and_tier_b.py`](../../tests/league/test_anti_cipher_and_tier_b.py) | Tier-A lexical/channel hygiene, mandatory speech enforcement, acrostic/format code detectors, and Tier-B frozen-listener KL divergence probing. |
| [`league/test_metagame_and_regret.py`](../../tests/league/test_metagame_and_regret.py) | HiGHS `ZeroSumMinimaxSolver`, 3-stage HiGHS+SLSQP `MaxEntropyCCESolver`, `MetaGameLeague` faction tensors, and `UnilateralRegretEvaluator` (`ApproxNashConv` + held-out debiasing). |
| [`league/test_rotation_and_runner.py`](../../tests/league/test_rotation_and_runner.py) | Topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `coalition_defense`, `selfplay`), `DuplicateMatchRunner` CRN determinism, and bit-identical multithreaded execution. |
| [`league/test_stats.py`](../../tests/league/test_stats.py) | Exact McNemar test, exact/Monte-Carlo paired sign-flip permutation test, percentile & studentized bootstrap CIs, and Maurer-Pontil empirical-Bernstein sequential racing. |

### 3.5 Layer 4 Critic, Archive, & Optimizers (`tests/evolution/` — 4 Modules)
| Test Module | Invariants Verified |
|---|---|
| [`evolution/test_archive_and_proposer.py`](../../tests/evolution/test_archive_and_proposer.py) | `TraceArchive` atomic writes, `ledger.jsonl`, `list_pareto_elites`, SQLite world export, `Rung0BehavioralGate` AST/payload screening, and stateless `MetaHarnessProposer` `ProposalBatch` retries. |
| [`evolution/test_critic_and_counterfactuals.py`](../../tests/evolution/test_critic_and_counterfactuals.py) | `EpistemicCritic` 4-branch hindsight omniscient counterfactual attribution over `belief_eval_specs`, filtered dual gap-trajectory replay, and synthesized turning points. |
| [`evolution/test_local_pareto_and_gepa.py`](../../tests/evolution/test_local_pareto_and_gepa.py) | Deb feasibility-first Pareto dominance, `LocalParetoBackend` UCB + NSGA-II crowding/crossover/regret masks, and `GepaEvolutionBackend` minibatch `eval_calls.jsonl` separation. |
| [`evolution/test_ope_and_params_tuner.py`](../../tests/evolution/test_ope_and_params_tuner.py) | `OfflineTraceEvaluator` Bayesian half-Brier, leaf Q-concordance, credal-shield prune replay, and `ParamsTuner` stratified LHS + Separable CMA-ES. |

### 3.6 Layer 5 Suite Workflows, Report Gates, & CLI (`tests/suite/` — 3 Modules)
| Test Module | Invariants Verified |
|---|---|
| [`suite/test_cli.py`](../../tests/suite/test_cli.py) | End-to-end `counterarc` CLI argument parsing (`crossplay`, `evolve`, `ablate`, `exploit`, `nash-conv`, `build-report`, `inspect-archive`) and typed report serialization. |
| [`suite/test_evaluator_and_workflows.py`](../../tests/suite/test_evaluator_and_workflows.py) | `MatchEvaluator` 11-tuple deal cache, `PayloadHarvester`, `PSROCoordinator`, `run_slot_ablation` grouped `.py`-vs-`.md` Slot Shapley, and `PluginRegistry`. |
| [`suite/test_report_gates.py`](../../tests/suite/test_report_gates.py) | Strict Pydantic v2 `RunReport` union (`extra="forbid"`) and all 6 `validate_report_record` / `build_report` publication integrity gates. |

### 3.7 Environment Engines, Zero-Leak Contracts, & Smoke Suites (`tests/plugins/` — 12 Modules)
Each of the four built-in domains has a **vendored engine rules suite** (`test_engine.py`), an **epistemic IR + zero-leak contract suite** (`test_epistemics_and_zero_leak.py`), and an **end-to-end `MatchEvaluator` tournament/evolution smoke suite** (`test_smoke.py`):
- **Avalon**: [`plugins/avalon/test_engine.py`](../../tests/plugins/avalon/test_engine.py), [`plugins/avalon/test_epistemics_and_zero_leak.py`](../../tests/plugins/avalon/test_epistemics_and_zero_leak.py), [`plugins/avalon/test_smoke.py`](../../tests/plugins/avalon/test_smoke.py)
- **Decrypto**: [`plugins/decrypto/test_engine.py`](../../tests/plugins/decrypto/test_engine.py), [`plugins/decrypto/test_epistemics_and_zero_leak.py`](../../tests/plugins/decrypto/test_epistemics_and_zero_leak.py), [`plugins/decrypto/test_smoke.py`](../../tests/plugins/decrypto/test_smoke.py)
- **Leduc Hold'em**: [`plugins/leduc/test_engine.py`](../../tests/plugins/leduc/test_engine.py), [`plugins/leduc/test_epistemics_and_zero_leak.py`](../../tests/plugins/leduc/test_epistemics_and_zero_leak.py), [`plugins/leduc/test_smoke.py`](../../tests/plugins/leduc/test_smoke.py)
- **Welfare Mini-Diplomacy**: [`plugins/welfare_diplomacy/test_engine.py`](../../tests/plugins/welfare_diplomacy/test_engine.py), [`plugins/welfare_diplomacy/test_epistemics_and_zero_leak.py`](../../tests/plugins/welfare_diplomacy/test_epistemics_and_zero_leak.py), [`plugins/welfare_diplomacy/test_smoke.py`](../../tests/plugins/welfare_diplomacy/test_smoke.py)
