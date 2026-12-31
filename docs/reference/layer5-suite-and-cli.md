# Layer 5 Reference — `counterarc.suite`, Report Integrity Gates, & CLI

Layer 5 is the top-level orchestration shell connecting Layers 1–4 to the four domain plugins (`avalon`, `decrypto`, `leduc`, `welfare_diplomacy`), deterministic multithreaded execution, the 6-gate automated benchmark report builder, and the `counterarc` command-line interface.

---

## Module Map

| File | Responsibility |
|---|---|
| [`suite/package.py`](../../src/counterarc/suite/package.py) | Declarative `EnvironmentPackage`, `OpponentSpec`, `OpponentBuildContext`, `DiagnosticRule`. |
| [`suite/registry.py`](../../src/counterarc/suite/registry.py) | Lazy `PluginRegistry` discovering built-in plugins and external `counterarc.plugins` Python entry points. |
| [`suite/evaluator.py`](../../src/counterarc/suite/evaluator.py) | `ParallelMatchExecutor`, `ParallelBatchResult`, `DealSummary`, & `MatchEvaluator`: per-deal `InferenceSession`s, critique-before-eviction LRU deal caching, cross-play, CRN racing, exact `NashConv`, and exploitability. |
| [`suite/harvester.py`](../../src/counterarc/suite/harvester.py) | `PayloadHarvester`: trace-to-OPE payload harvesting and `BatchEvalResult` assembly. |
| [`suite/psro.py`](../../src/counterarc/suite/psro.py) | `PSROCoordinator`: stationary anchor vs. live-league equilibrium evaluation and persistence. |
| [`suite/ablation.py`](../../src/counterarc/suite/ablation.py) | `SlotAblationRunner`: Leave-One-Out, Add-One-In, and grouped `.py`-vs-`.md` Slot Shapley attribution. |
| [`suite/evolution.py`](../../src/counterarc/suite/evolution.py) | `EvolutionWorkflow` & CLI/API workflow runners emitting typed Pydantic v2 `RunReport`s. |
| [`suite/report.py`](../../src/counterarc/suite/report.py) | Typed Pydantic `RunReport` models, `build_report`, `validate_report_record`, `infer_split_provenance`, and the 6 hard benchmark integrity gates (`REPORT_SCHEMA_VERSION = 2`). |
| [`cli.py`](../../src/counterarc/cli.py) | Thin `counterarc` CLI (`crossplay`, `evolve`, `ablate`, `exploit`, `nash-conv`, `build-report`, `inspect-archive`). |

---

## 1. Declarative Plugin Packaging & Discovery (`suite/package.py`, `registry.py`)

### 1.1 `EnvironmentPackage`
Every plugin exposes a single frozen `PACKAGE = EnvironmentPackage(...)` in `counterarc.plugins.<env>.package`:
- `name: str`, `description: str`, `domain_brief: str` (injected into `MetaHarnessProposer`).
- `env_factory: Callable[[Mapping[str, Any], int], EpisodeEnv]`
- `load_presets: Callable[[str, int | None, int], list[dict[str, Any]]]` & `default_presets: Callable[[int, int], list[dict[str, Any]]]`
- `opponents: Mapping[str, OpponentSpec]` (`OpponentSpec(name, description, builder, requires_llm=False)`), `default_opponent: str`, `psro_anchor_opponents: tuple[str, ...]`
- `extract_objectives: Callable[[DealEvaluationResult], tuple[float, dict[str, float]]]` — Returns `(primary_fitness_score, named_objectives_dict)`.
- `diagnostic_rules: tuple[DiagnosticRule, ...] = ()`
- `supports_communication: Callable[[Sequence[Mapping[str, Any]]], bool]`
- `default_group_space_mode: GroupSpaceMode = "off"`
- `exact_nash_conv: Callable[..., Mapping[str, Any]] | None = None` (wired in `leduc`).

### 1.2 `PluginRegistry`
- Lazily loads built-in environments (`"avalon"`, `"decrypto"`, `"leduc"`, `"welfare_diplomacy"`) only when requested via `PluginRegistry().get(name)` so startup overhead stays minimal.
- Automatically discovers third-party packages advertising `[project.entry-points."counterarc.plugins"]` via `importlib.metadata.entry_points()`, isolating any broken optional external entry point so it cannot crash the CLI.

---

## 2. Two-Level Deterministic Concurrency (`suite/evaluator.py`)

[`ParallelMatchExecutor`](../../src/counterarc/suite/evaluator.py) coordinates two orthogonal concurrency budgets while guaranteeing **bit-identical offline results between `--concurrency 1` and `--concurrency N`**:

1. **Inter-Deal Concurrency (`--concurrency N`)**:
   - Executes inline with zero thread overhead when `concurrency == 1` or `len(items) == 1`; otherwise runs a `ThreadPoolExecutor(max_workers=concurrency)` over `(deal_index, preset)` pairs.
   - Binds an isolated `client.session(ComputeBudget(max_tokens=..., max_calls=...))` per deal via `contextvars` and reassembles `futures` in exact input order.
2. **Intra-Match Simultaneous-Actor Concurrency (`--actor-concurrency M` or `per_match_actor_budget`)**:
   - On simultaneous decision stages (e.g., 5–7 simultaneous Avalon votes or 3–4 simultaneous Welfare Diplomacy order slates), `per_match_actor_budget(num_deals)` allocates spare worker budget (`actor_concurrency` if explicitly passed, else `max(1, concurrency // num_deals)` when `concurrency > num_deals`, else `1`) to `drive_match(..., max_parallel_actors=...)` so simultaneous LLM calls within a match overlap without oversubscribing threads!

---

## 3. `MatchEvaluator` Unified Orchestration (`suite/evaluator.py`)

[`MatchEvaluator`](../../src/counterarc/suite/evaluator.py) wires `CounterArcAgent` together with `DuplicateMatchRunner`, `FrozenListenerGate`, `EpistemicCritic`, `PayloadHarvester`, `PSROCoordinator`, `SlotAblationRunner`, `UnilateralRegretEvaluator`, and `TraceArchive`:

- **11-Key Deterministic Deal Cache (`_deal_cache`)**: Memoizes `DealEvaluationResult`s by `(canonical_genome_hash, opponent_cache_id, preset_sha256_16, deal_seed, use_llm_for_actions, best_of_n, group_space_mode, enable_claim_updates, embedder_id, frontier_mix_tau, rotation_mode)`. Reuses already-played deals across sequential paired racing (`4 -> 8 -> 16`), PSRO anchor scoring, and Leave-One-Out / Add-One-In slot ablations!
- **Key Suite Methods**:
  - `run_crossplay(genome, presets, *, opponent_name=None, opponent_genome=None, rotation_mode="auto", candidate_policy_name=None) -> EvaluationSummary`
  - `compare_genomes(genome_a, genome_b, presets, ...) -> PairedComparisonReport`
  - `race_against_incumbent(candidate, incumbent, presets, *, schedule=(4, 8, 16), alpha=0.05, min_effect=0.0, early_stop_only=False) -> PairedRaceDecision`
  - `run_anti_cipher_tier_b(deals, *, genome=None, max_kl_divergence=0.35, max_probe_samples=8) -> dict[str, Any]`
  - `run_ablation(champion, baseline, presets, *, opponent_name=None) -> dict[str, Any]`:
    - Evaluates `baseline` ($v(\emptyset)$) and `champion` ($v(\{\text{py}, \text{md}\})$).
    - Computes per-slot **Leave-One-Out** (`champion_score - score(champion_with_slot_reverted)`) and **Add-One-In** (`score(baseline_with_slot_added) - baseline_score`) across every changed slot.
    - Computes exact **2-Player Grouped `.py`-vs-`.md` Shapley Attribution** and **Code-Prompt Interaction**:
      $$\phi_{\text{py}} = \frac{1}{2}\big((v(\{\text{py}\}) - v(\emptyset)) + (v(\{\text{py},\text{md}\}) - v(\{\text{md}\}))\big)$$
      $$\phi_{\text{md}} = \frac{1}{2}\big((v(\{\text{md}\}) - v(\emptyset)) + (v(\{\text{py},\text{md}\}) - v(\{\text{py}\}))\big)$$
      $$I(\text{py}, \text{md}) = (v(\{\text{py},\text{md}\}) - v(\{\text{py}\})) - (v(\{\text{md}\}) - v(\emptyset))$$
  - `run_exact_nash_conv(genome, *, small_blind=1, big_blind=2, raise_amount=2, allowed_raise_num=2) -> dict[str, Any]`: Delegates to `package.exact_nash_conv` passing `CounterArcAgent.fork()` for prefix-tree infoset evaluation.
  - `evaluate_batch(...) -> BatchEvalResult`: Executes crossplay or PSRO deals, runs `EpistemicCritic` across all candidate rotations, and harvests up to 256 real modulation, leaf, and frontier records into `archive/payload_bank.json`.
  - `run_exploitability(target_genome, presets, *, eval_presets=None, steps=4, proposer=None) -> RegretReport`.

---

## 4. Six Automated Report Integrity Gates (`suite/report.py`)

Before any run JSON can enter a published Markdown benchmark table via `counterarc build-report`, [`validate_report_record`](../../src/counterarc/suite/report.py) enforces **6 hard integrity gates**:

| Gate | Requirement | Error Code on Failure |
|---:|---|---|
| **1** | `schema_version == 2` (`REPORT_SCHEMA_VERSION`) | `gate1_schema_version` |
| **2** | `split == "sealed_report"` (inferred automatically for `holdout`, `report`, `sealed`, `full_240` preset decks or explicit `--split sealed_report`) | `gate2_split` |
| **3** | Non-empty, unique canonical 6-slot `genome_hash` per `(env, opponent)` pair (blocks duplicate rows) | `gate3_genome_hash` / `gate3_duplicate_hash` |
| **4** | Non-empty semantic AST/prompt diff vs. `GEN0_GENOME` (`changed_slots_vs_gen0`) for all non-baseline rows (recomputed from embedded slots whenever present so comment/whitespace edits cannot bypass) | `gate4_noop_diff` |
| **5** | `anti_cipher.passed == True` (incl. Tier-B on evolved `sealed_report` runs) **and** `speech_fallback_rate <= 0.10` (`MAX_SPEECH_FALLBACK_RATE`, unless `--allow-stub-speech` on `provider=="stub"`) | `gate5_anti_cipher` / `gate5_speech_fallback` |
| **6** | Mandatory 3-element `utility_delta_ci` (`[mean, ci_low, ci_high]`) **and** at least one paired p-value (`sign_flip_p` or `mcnemar_p`) | `gate6_paired_ci` / `gate6_pvalue` |

In default `strict=True` mode, `build_report` raises a `ValueError` (exit code `2`) if even a single input JSON fails any gate; pass `--no-strict` to emit accepted rows while listing rejected files and gate errors in `--output-json`.

---

## 5. Complete `counterarc` CLI Reference (`cli.py`)

### 5.1 Genome Source Resolution (`load_genome`)
Wherever `--genome`, `--champion`, `--baseline`, or `--target` is accepted, you can pass:
1. **`gen0`** (or `gen-0`, `seed`, `gen0-counterarc`): Loads the built-in `GEN0_GENOME`.
2. **An archive candidate or run directory** (e.g., `runs/exp_1/archive/candidates/gen_0002_cand_001`): Reads `genome/*.{py,md}` plus `genome.json` / `ledger.jsonl` lineage metadata.
3. **A JSON genome file** (e.g., `runs/exp_1/champion.json`): Parses `HarnessGenome.from_dict(payload)` or flat `{slot_name: content}` JSON mappings.

### 5.2 Shared Flags Across Execution Subcommands
Available on `crossplay`, `evolve`, `ablate`, `exploit`, and `nash-conv`:

| Flag | Default | Description |
|---|---|---|
| `--env` | `avalon` | Environment plugin name (`avalon`, `decrypto`, `leduc`, `welfare_diplomacy`, or registered external plugin). |
| `--seed` | `0` | Master integer seed driving deterministic preset splits, deal seeds, rotation seeds, and tie-set mixing. |
| `--provider` | `stub` | Player LLM provider (`stub`, `openai`, `deepseek`, `gemini`, `lmstudio`). |
| `--model` | `None` | Provider model override (defaults to provider's canonical default in `LLMClient`). |
| `--embedder-model` | `None` | Optional cached neural embedder spec (`lmstudio:<model>`, `openai:<model>`, `ollama:<model>`). |
| `--max-tokens` | `None` | Max completion tokens per player LLM call. |
| `--reasoning-effort` | `None` | Optional reasoning effort (`none`, `low`, `medium`, `high`) forwarded to compatible providers. |
| `--best-of-n` | `1` | Candidate utterances drafted per communication turn in `VerifiedSpeechPipeline`. |
| `--group-spaces` | `all` | Auxiliary subgroup belief space mode: `all` (`own` + `projected`), `own`, or `off`. |
| `--disable-claim-updates` | `False` | Ablation flag disabling listener `RelationalClaimOp` Bayesian updates while keeping utterance previews. |
| `--concurrency` | `1` | Number of parallel deal evaluation workers (`1` runs inline on the main thread). |
| `--actor-concurrency` | `None` | Explicit intra-match simultaneous-actor `decide()` worker budget. |
| `--cost-objective` | `False` | Appends `efficiency_neg_log_tokens` (`-ln(tokens_per_deal)`) to Pareto optimization objectives. |
| `--frontier-mix-tau` | `0.0` | Credal tie-set Boltzmann mixing temperature (`0.0` = strictly deterministic selection). |
| `--split` | `None` | Explicit split provenance tag override (`train`, `select`, `sealed_report`). |
| `--runs-dir` / `--run-id` | `runs` / auto | Base archive output directory and run identifier (`<command>_<mode>_<UTC_timestamp>` if omitted). |

`evolve` and `exploit` additionally accept independent proposer model overrides so a frontier reasoning model can mutate genomes for a smaller, faster player model:
`--proposer-provider`, `--proposer-model`, `--proposer-max-tokens` (defaults to `max(16384, player_max_tokens)`), `--proposer-base-url`, `--proposer-reasoning-effort`.

### 5.3 Subcommand Reference

#### 1. `counterarc crossplay`
Runs topology-aware duplicate-deal cross-play (or homogeneous self-play) and prints a `schema_version=2` JSON report:
- `--genome <src>` (default `gen0`), `--opponent <name>` (default: package's `default_opponent`), `--candidate-policy <name>` (overrides candidate seats with a named baseline, e.g., `--candidate-policy a0 --rotation-mode selfplay`), `--rotation-mode {auto,coalition_defense,selfplay}`, `--presets <deck_or_json>` (default `train`), `--max-presets <N>`, `--output <path.json>`.

#### 2. `counterarc evolve`
Runs multi-objective reflective genome evolution and writes `runs/<run_id>/result.json`, `champion.json`, and `archive/`:
- `--backend {local,gepa}` (default `local`), `--mode {crossplay,psro}` (default `crossplay`), `--opponent <name>` (for `crossplay` mode), `--presets <train_deck>`, `--val-presets <val_deck>`, `--report-presets <sealed_holdout_deck>`, `--max-presets`, `--max-val-presets`, `--max-report-presets`, `--genome <seed>` (default `gen0`), `--generations <G>` (default `1`), `--children-per-gen <1..4>` (default `1`), `--tune-params` (enables zero-LLM `OfflineTraceEvaluator` + `ParamsTuner` Sep-CMA-ES child slot), `--target-slots <csv>`, `--max-metric-calls <N>` (GEPA budget).
- *(Safety guards: `--provider stub --opponent a0` and `--provider stub` targeting exclusively `.md` slots fail fast with `ValueError` so offline runs never produce misleading prompt benchmarks.)*
- When `--report-presets` is supplied and the evolved champion differs canonically from the baseline genome, `evolve` automatically runs a paired duplicate-deal `sealed_report` comparison (`champion` vs. `baseline`) plus Tier-B Frozen-Listener KL verification!

#### 3. `counterarc ablate`
Runs Leave-One-Slot-Out, Add-One-Slot-In, and exact 2-player grouped `.py`-vs-`.md` Shapley attribution between `--champion <src>` (required) and `--baseline <src>` (default `gen0`) on `--presets` (default `report`) against `--opponent`, optionally writing `--output <path.json>`.

#### 4. `counterarc exploit`
Runs `UnilateralRegretEvaluator` (`ApproxNashConv`) against `--target <src>` (required) for `--steps <M>` (default `2`) adversarial best-response mutations on `--presets` (default `train`), with optional out-of-sample max-noise debiasing on `--eval-presets` (`--max-eval-presets`), saving `runs/<run_id>/best_response.json` and `result.json`.

#### 5. `counterarc nash-conv`
Computes exact 288-infoset prefix-tree `NashConv` (`nash_conv_bb`, `nash_conv_mbb`, `pure_argmax_nash_conv_mbb`) on Leduc Hold'em (`--env leduc`) for `--genome <src>` (default `gen0`), with optional `--presets` (e.g., `deep_raises`) or `--allowed-raise-num` and `--output <path.json>`.

#### 6. `counterarc build-report`
Validates one or more v2 run JSON files or directories (`inputs...`) through all 6 automated report integrity gates and emits a Markdown benchmark table (`--output-md <file.md>`, `--output-json <summary.json>`, `--allow-stub-speech`, `--no-strict`).

#### 7. `counterarc inspect-archive`
Inspects an existing run directory (`--run runs/<run_id>`) and prints JSON containing the full candidate `ledger`, top-10 non-dominated `pareto_elites`, and persistent `metagame` state.
