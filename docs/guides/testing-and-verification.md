# Testing, Static Gates, & Verification Guide

CounterArc ships with **37 `pytest` test modules** under [`tests/`](../../tests/) covering static architectural isolation, AST/process sandboxing, zero-leak POV boundaries, Bayesian belief modulation, credal Pareto shielding, verified speech, EGTA solvers, Stationary PSRO, sequential empirical-Bernstein racing, and all four vendored game engines.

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
.venv/bin/python -m pytest -n 0 tests/test_architecture_isolation.py
.venv/bin/python -m pytest -n 0 tests/test_leduc_plugin_and_zero_leak.py --pdb
```

### 1.3 Static Linting (`ruff`) & Type Checking (`mypy`)
```bash
.venv/bin/ruff check src tests
.venv/bin/mypy src/counterarc
```
- **Ruff config (`pyproject.toml`)**: `target-version = "py311"`, `line-length = 110`, rules `E`, `F`, `I` (isort), `UP` (pyupgrade), `B` (flake8-bugbear).
- **Mypy config (`pyproject.toml`)**: `python_version = "3.11"`, `check_untyped_defs = true`, `no_implicit_optional = true`, `packages = ["counterarc"]`.

---

## 2. Shared Test Fixtures (`tests/conftest.py`)

[`tests/conftest.py`](../../tests/conftest.py) provides domain-neutral infrastructure fixtures so core, runtime, league, critic, and optimizer tests execute in milliseconds without loading full game engines:

- **`ToyEnv` (`toy_env`)**: Minimal 2-seat (`"s0"`, `"s1"`), 2-faction (`"alpha"`, `"beta"`) `team_zero_sum` `EpisodeEnv` supporting both silent action mode (`talk=False`) and public discussion mode (`talk=True` with `CommitmentObservedOp` and `ActionLikelihoodOp`).
- **`ToyNaiveParticipant`**: Deterministic `BaseParticipantMixin` anchor choosing the first legal action and uttering `"I follow the public record."` on channels.
- **`toy_package` & `toy_suite`**: Complete `EnvironmentPackage` and `BenchmarkSuite` wired over `ToyEnv`.
- **`tiny_genome` & `stub_client`**: `GEN0_GENOME` and `LLMClient("stub")`.

---

## 3. Complete Test Suite Catalog (37 Modules)

### 3.1 Architecture, Security Sandbox, & Infrastructure
| Test Module | Invariants Verified |
|---|---|
| [`test_architecture_isolation.py`](../../tests/test_architecture_isolation.py) | Strict 5-layer import DAG, zero `getattr`/`inspect.signature` port tunnels, single-file `gepa` isolation, zero Avalon/Welfare Diplomacy/Manichean vocabulary leaks, public-only `canonarc` subpackages. |
| [`test_sandbox.py`](../../tests/test_sandbox.py) | `SandboxValidator` AST whitelist/blacklist, dunder/private attribute bans, `PARAMS`/`PARAM_BOUNDS` validation, `_MATH_PRELUDE` edge cases (`NaN`, `±inf`, `bool`), main-thread `SIGALRM` and worker-thread `forkserver` timeout kills. |
| [`test_llm_client.py`](../../tests/test_llm_client.py) | Provider normalization, `contextvars` stage accounting, `ComputeBudget` & `BudgetExhaustedError`, `CachedEmbedder` batching. |
| [`test_parallel_executor_and_sessions.py`](../../tests/test_parallel_executor_and_sessions.py) | Bit-identical offline determinism across `concurrency=1` and `concurrency=N`, thread-isolated `InferenceSession` token accounting, simultaneous actor concurrency budgets. |
| [`test_cli.py`](../../tests/test_cli.py) | End-to-end `counterarc` CLI argument parsing, `crossplay`, `evolve`, `exploit`, `inspect-archive`, and JSON output schemas. |

### 3.2 Cognitive Runtime: Memory, Beliefs, Planning, Coordination, & Speech
| Test Module | Invariants Verified |
|---|---|
| [`test_heterogeneous_belief_filter.py`](../../tests/test_heterogeneous_belief_filter.py) | Dual `public_space` vs. `focal_space` isolation and typed `BeliefUpdateOp` dispatch (`ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`, `MarkovTransitionOp`). |
| [`test_group_belief_spaces.py`](../../tests/test_group_belief_spaces.py) | `GroupSpaceSpec` registration and scope routing under `--group-spaces off|own|all`, `own` vs. `projected` spaces. |
| [`test_belief_modulation_invariants.py`](../../tests/test_belief_modulation_invariants.py) | Slot 1 `likelihood_modulator.py` L0/L1/L2 tempering bounds, pinned-actor short-circuiting, zero focal-prior leakage into public/group modulations. |
| [`test_opponent_commitment_breaches.py`](../../tests/test_opponent_commitment_breaches.py) | `CommitmentParser` extraction, cross-channel `facade_reversal` hypocrisy detection, action-vs-promise `OpponentBreachEvent` retirement, and breach telemetry wiring into Slot 1. |
| [`test_qbr_and_calibration.py`](../../tests/test_qbr_and_calibration.py) | `CalibrationEvaluator` multi-class/composite Brier, log-loss, 10-bin ECE, `QuantalLikelihoodSynthesizer`, and `quantal_frontier_distribution` credal tie-set determinism. |
| [`test_epistemic_exposure_and_survival.py`](../../tests/test_epistemic_exposure_and_survival.py) | World-conditioned `ActionLikelihoodOp`s, `adversary_observer` exposure blending, and `FragileRoleSurvivalSpec` continuation discounting. |
| [`test_frontier_planner_invariants.py`](../../tests/test_frontier_planner_invariants.py) | Terminal leaf-evaluator bypass, `SubsetZeroGuard` catastrophe stripping, mandatory `"continuation"` Pareto axis, credal-interval dominance, and `protect_top_priority` soft-veto protection. |
| [`test_runtime_signaling_and_coordination.py`](../../tests/test_runtime_signaling_and_coordination.py) | `SymmetryCoordinator` common-knowledge group intersection and SHA-256 public-history rank rotation for `QuotaCoordinationSpec` and `PartitionCoordinationSpec`. |
| [`test_two_compartment_advisory_and_signaling.py`](../../tests/test_two_compartment_advisory_and_signaling.py) | Two-compartment `"private_plan"` isolation, `frontier_enforcement="advisory"` vs. `"hard"`, and `discourse_mode="signaling"` speech appraisal. |
| [`test_relational_claims_and_persuasion.py`](../../tests/test_relational_claims_and_persuasion.py) | Joint `speaker x target` `RelationalClaimOp` updates, cheap-talk echo discounting, and `CrediblePersuasionFramer` goal previewing. |
| [`test_discourse_policy_and_channel_gating.py`](../../tests/test_discourse_policy_and_channel_gating.py) | Slot 4 `discourse_policy.py` posture adaptation, `requires_communication` slot auto-gating on silent decks, and recipient-scoped listener breach rates. |
| [`test_harness_modality.py`](../../tests/test_harness_modality.py) | Channel modality separation (`action`, `communication`, `joint`) and cross-channel speech confidentiality. |

### 3.3 League, EGTA Solvers, Critic, Archive, & Optimizers
| Test Module | Invariants Verified |
|---|---|
| [`test_metagame_solvers_and_regret.py`](../../tests/test_metagame_solvers_and_regret.py) | HiGHS `ZeroSumMinimaxSolver`, 3-stage HiGHS+SLSQP `MaxEntropyCCESolver`, `MetaGameLeague` faction tensors, `UnilateralRegretEvaluator` (`ApproxNashConv` + held-out debiasing). |
| [`test_meta_harness_archive.py`](../../tests/test_meta_harness_archive.py) | `TraceArchive` atomic writes, `ledger.jsonl`, `list_pareto_elites`, SQLite world export, `diff_genomes`, `MetaHarnessProposer` archive read budgets & rejected-diff memory. |
| [`test_gepa_adapter_contract.py`](../../tests/test_gepa_adapter_contract.py) | `GepaEvolutionBackend` minibatch alignment, reflective dataset construction, `eval_calls.jsonl` separation from validation `ledger.jsonl`. |
| [`test_stage2_contracts_and_parity.py`](../../tests/test_stage2_contracts_and_parity.py) | Stage 2 IR/port contracts and frozen `GEN0_GENOME` `PARAMS` parity. |
| [`test_stage3_and_stage4_invariants.py`](../../tests/test_stage3_and_stage4_invariants.py) | `EpistemicCritic` 4-way hindsight counterfactual attribution, `Rung0BehavioralGate` AST/payload screening, `OfflineTraceEvaluator` (OPE), `ParamsTuner` (LHS + Sep-CMA-ES), `LocalParetoBackend` UCB/crowding/crossover. |
| [`test_stage5_and_stage6.py`](../../tests/test_stage5_and_stage6.py) | Empirical-Bernstein CRN paired racing, Stationary PSRO anchor scoring, Leduc exact `NashConv`, Tier-A/Tier-B `FrozenListenerGate`, grouped `.py`-vs-`.md` Slot Shapley, and all 6 `build_report` integrity gates. |
| [`test_v22_core_upgrades.py`](../../tests/test_v22_core_upgrades.py) | v2.2 upgrades including Shannon mutual-information VoI (`_expected_info_gain`), rotation modes (`coalition_defense`, `selfplay`), and `frontier_mix_tau`. |
| [`test_p0_integrity_fixes.py`](../../tests/test_p0_integrity_fixes.py), [`test_audit_regressions.py`](../../tests/test_audit_regressions.py), [`test_audit_bug_regressions.py`](../../tests/test_audit_bug_regressions.py) | Dedicated regression suites locking in audit integrity, pre-observe calibration timing, speech-act verification stripping, and multi-party win-rate normalization. |

### 3.4 Environment Engines & Zero-Leak Plugin Contract Suites
Each of the four built-in domains has both a **vendored engine rules suite** and a **v2 `EpisodeEnv` + zero-leak contract suite**:
- **Avalon**: [`test_avalon_vendored_engine.py`](../../tests/test_avalon_vendored_engine.py), [`test_avalon_plugin_and_zero_leak.py`](../../tests/test_avalon_plugin_and_zero_leak.py), [`test_avalon_evolution_smoke.py`](../../tests/test_avalon_evolution_smoke.py)
- **Decrypto**: [`test_decrypto_vendored_engine.py`](../../tests/test_decrypto_vendored_engine.py), [`test_decrypto_plugin_and_zero_leak.py`](../../tests/test_decrypto_plugin_and_zero_leak.py)
- **Leduc Hold'em**: [`test_leduc_vendored_engine.py`](../../tests/test_leduc_vendored_engine.py), [`test_leduc_plugin_and_zero_leak.py`](../../tests/test_leduc_plugin_and_zero_leak.py)
- **Welfare Mini-Diplomacy**: [`test_welfare_diplomacy_vendored_engine.py`](../../tests/test_welfare_diplomacy_vendored_engine.py), [`test_welfare_diplomacy_plugin_and_zero_leak.py`](../../tests/test_welfare_diplomacy_plugin_and_zero_leak.py)
