# The 6-Slot Cognitive Genome & Deterministic Sandbox

Every `CounterArcAgent` is parameterized by an immutable [`HarnessGenome`](../../src/counterarc/core/genome.py) conforming to [`DEFAULT_COGNITIVE_SCHEMA`](../../src/counterarc/runtime/schema.py). The genome cleanly separates **domain-general cognitive mechanics** (fixed in `counterarc.runtime`) from **evolvable cognitive policy** (the 6 bounded genome slots).

---

## 1. Genome Data Model & Canonical Hashing

- **`SlotSpec`** ([`core/genome.py`](../../src/counterarc/core/genome.py)): Declares a slot's `name`, `kind` (`"python"` or `"markdown"`), `requires_communication: bool`, Python `entrypoint`, `return_kind` (`"dict" | "float" | "text"`), output validation bounds (`allowed_return_keys`, `scalar_bounds`, `int_bounds`, `map_value_bounds`, `sequence_choices`, `required_sequence_items`, `bool_keys`, `id_collection_keys`), executable `contract_samples`, human/LLM `contract_doc`, and Gen-0 `seed_content`.
- **`GenomeSchema`** ([`core/genome.py`](../../src/counterarc/core/genome.py)): Immutable container mapping slot names to `SlotSpec`s.
  - **Communication-Slot Auto-Gating (`target_slots`)**: Slots 4 (`discourse_policy.py`) and 6 (`persuasion_framer.md`) declare `requires_communication=True`. When `MatchEvaluator.effective_target_slots(presets, requested)` evaluates a silent preset deck (`package.supports_communication(presets) == False`, e.g., standard silent Leduc Hold'em or `no_press` Welfare Diplomacy) and `--target-slots` was not explicitly forced, `GenomeSchema.target_slots(..., communication_enabled=False)` automatically strips both communication slots so evolutionary budgets focus exclusively on the 4 active decision slots!
- **`HarnessGenome` & `GEN0_GENOME`** ([`core/genome.py`](../../src/counterarc/core/genome.py), [`runtime/schema.py`](../../src/counterarc/runtime/schema.py)):
  - Fields: `genome_id: str`, `generation: int = 0`, `parent_ids: tuple[str, ...] = ()`, `slots: Mapping[str, str]`.
  - `GEN0_GENOME` (`genome_id="gen0-counterarc"`, `generation=0`) holds the hand-engineered domain-neutral baseline implementation of all 6 slots.
- **Byte Hash vs. Canonical Semantic Hash**:
  - `HarnessGenome.content_hash()` computes a raw SHA-256 over sorted `name\0content\0` pairs.
  - [`canonical_genome_hash(genome)`](../../src/counterarc/archive/rung0_gate.py#L64-L70) (in `archive/rung0_gate.py`) computes an AST-normalized digest for `.py` slots (`normalized_python_ast_hash`, stripping comments, formatting, and docstrings) and whitespace/comment-normalized digest for `.md` slots (stripping `<!-- ... -->` and `# Reflection` lines). Both `Rung0BehavioralGate` and Gate 3 / Gate 4 of `counterarc build-report` use `canonical_genome_hash` so cosmetic formatting or comment-only diffs can never masquerade as evolved champions.

---

## 2. Complete Specification of the 6 Cognitive Slots

```mermaid
flowchart LR
    subgraph Obs["Observation Phase"]
        S1["Slot 1: likelihood_modulator.py\nmodulate_observation(payload) -> dict"]
    end

    subgraph Act["Action Planning & Selection Phase"]
        S2["Slot 2: leaf_evaluator.py\nscore_nonterminal_leaf(payload) -> float"]
        S3["Slot 3: frontier_policy.py\nappraise_frontier(payload) -> dict"]
        S5["Slot 5: strategic_playbook.md\nTactical LLM Action & Speech Policy"]
        S2 --> S3 --> S5
    end

    subgraph Comm["Communication Phase (requires_communication=True)"]
        S4["Slot 4: discourse_policy.py\nappraise_discourse(payload) -> dict"]
        S6["Slot 6: persuasion_framer.md\nRhetorical Framing & Anti-Leak Policy"]
        S4 --> S6
    end

    S1 --> S2
    S1 --> S4
    S5 --> S6
```

### Slot 1: `likelihood_modulator.py`
- **Modality & Entrypoint**: `python` | `modulate_observation(payload: dict) -> dict` | `requires_communication=False`
- **Cognitive Role**: Tempers how strongly [`HeterogeneousBeliefTracker`](../reference/layer2-runtime.md#3-faculty-2--theory-of-mind--heterogeneous-belief-tracking-belief_trackerpy) updates world log-weights on an observed `ActionLikelihoodOp` across `focal_space`, `public_space`, and `group` spaces, dynamically weighting uniform noise ($L_0$), public-consensus imitation ($L_1$), and strategic private-information likelihoods ($L_2$).
- **36 Input `payload` Keys**:
  - *Identity & Space*: `action` (`str`), `actor_id` (`str`), `observer_id` (`str`), `space_kind` (`"focal" | "public" | "group"`), `is_self_actor` (`bool`), `choice_count` (`int`), `choice_freedom` (`float`), `space_entropy` (`float`), `is_actor_pinned` (`bool`), `domain_context` (`dict`).
  - *Frequency & Habits*: `actor_action_count`, `actor_total_actions`, `actor_action_share`, `is_novel_for_actor`, `table_action_count`, `table_action_share`, `last_actor_action`, `last_table_action`, `actor_reliability`, `table_reliability`, `is_repeat_actor`, `is_repeat_table`, `actor_frequency_excess`, `consensus_excess`.
  - *Diagnosticity & Surprise*: `labels` (`list[str]`), `label_likelihoods` (`dict[str, float]`), `actor_prior` (`dict[str, float]`), `likelihood_spread`, `likelihood_tv_from_uniform`, `expected_action_likelihood`, `prior_plausibility`, `prior_surprise`, `table_surprise`.
  - *Commitment Breach & Hypocrisy Telemetry*: `actor_breach_count` (`int`), `actor_breach_rate` (`float` in `[0, 1]`), `broke_recent_commitment` (`bool`).
- **Output Contract & Bounds**:
  - `evidence_sharpness`: `float` in `[0.0, 4.0]` (power exponent $\gamma$ applied to blended likelihoods).
  - `strategic_bias`: `float` in `[0.25, 4.0]` (multiplier $b_2$ on the $L_2$ strategic hypothesis weight).
  - `noise_blend`: `float` in `[0.0, 0.95]` (shrinkage $\eta$ toward uniform $L_0$).
  - `mixture_decay`: `float` in `[0.0, 0.50]` (forgetting rate $\delta$ resetting stale actor mixture weights toward prior $(1/3, 1/3, 1/3)$).
  - `label_multipliers`: optional `dict[str, float]` with values in `[0.10, 10.0]` (mean-preserving per-label tilt on $L_2$).
- **Gen-0 Tunable `PARAMS` (15 parameters)**:
  `echo_penalty=0.18 [0, 1]`, `breach_boost_flag=0.45 [0, 2]`, `breach_boost_rate=0.25 [0, 2]`, `sharp_base=0.80 [0.25, 2.5]`, `sharp_diag=0.30 [0, 2]`, `sharp_surprise=0.35 [0, 2]`, `sharp_habit=0.20 [0, 2]`, `bias_base=1.0 [0.25, 3.0]`, `bias_surprise=0.40 [0, 2]`, `bias_breach=0.35 [0, 2]`, `bias_habit=0.25 [0, 2]`, `noise_rel=0.10 [0, 0.5]`, `noise_diag=0.10 [0, 0.5]`, `noise_echo=0.40 [0, 0.9]`, `decay_breach=0.20 [0, 0.5]`.

### Slot 2: `leaf_evaluator.py`
- **Modality & Entrypoint**: `python` | `score_nonterminal_leaf(payload: dict) -> float` | `requires_communication=False`
- **Cognitive Role**: Scores non-terminal continuation leaves (`PointLeafSpec`, `CredalLeafSpec` lower/expected/upper points, and resolved `SubsetThresholdLeafSpec` points) inside [`SpeculativeSignalingPlanner`](../reference/layer2-runtime.md#5-faculty-4--executive-signaling-lookahead--action-selection-plannerpy--selectorpy). *(Hard core invariant: terminal actions and terminal branches bypass `leaf_evaluator.py` completely and fold `terminal_utility` directly.)*
- **11 Input `payload` Keys**:
  `value` (`float`), `confidence` (`float` in `[0, 1]`), `support` (`float` in `[0, 10]`), `support_weight` (`2 * support / (1 + support)`), `risk` (`float` in `[0, 2]`), `outcome` (`str`), `branch_probability` (`float` in `[0, 1]`), `expected_info_gain` (`float`), `action_id` (`str`), `focal_id` (`str`), `domain_features` (`dict[str, float]`).
- **Output Contract & Bounds**: Finite `float` (rejects `bool`, `NaN`, `±inf`; clamped by runtime to `[-10.0, 10.0]`).
- **Gen-0 Tunable `PARAMS` (4 parameters)**:
  `conf_base=0.35 [0, 1]`, `conf_slope=0.65 [0, 2]`, `risk_base=1.15 [0, 3]`, `risk_conf_relief=0.15 [0, 1]`.
  Gen-0 formula: `value * (conf_base + conf_slope * confidence) * support_weight - risk * (risk_base - risk_conf_relief * confidence)`.

### Slot 3: `frontier_policy.py`
- **Modality & Entrypoint**: `python` | `appraise_frontier(payload: dict) -> dict` | `requires_communication=False`
- **Cognitive Role**: Parameterizes the credal-interval Pareto dominance shield, optional soft vetoes, and scalar priority ranking over all non-catastrophic `PlannedAction`s.
- **Input `payload` Keys**:
  - `focal_id` (`str`), `focal_entropy` (`float` in `[0, 1]`), `public_entropy` (`float` in `[0, 1]`).
  - `actions`: `list[dict]`, each containing `action_id`, `unconditional_signal`, `signal_lower`, `signal_upper`, `signal_width`, `public_exposure`, `ally_bonus`, `commitment_breaches`, `continuation_value`, `continuation_lower`, `continuation_upper`, `continuation_width`, `credal_width`, `safety_value`, `total_value`, `expected_risk`, `expected_confidence`, `expected_info_gain`, `terminal_transition`, `domain_features`.
- **Output Contract & Bounds**:
  - `credal_conservatism`: `float` in `[0.0, 1.0]` (interpolates credal interval half-widths around point estimates; `0.0` = point Pareto, `1.0` = full worst/best interval).
  - `dominance_epsilon`: `float` in `[0.0, 10.0]` (tolerance margin in credal interval dominance).
  - `pareto_axes`: sequence subset of `{"signal", "continuation", "safety", "exploration"}` — **must** include `"continuation"` (enforced both by `SlotSpec.required_sequence_items` and runtime `selected_axes.add("continuation")`).
  - `terminal_safety_penalty`: `float` in `[0.0, 2.0]` (subtracted from `safety_value` when `terminal_transition == True`).
  - `protect_top_priority`: `bool` (when `True`, prevents `soft_veto_ids` from pruning the highest-priority undominated action).
  - `priority_scores`: `dict[str, float]` in `[-1e9, 1e9]` (used by deterministic fallback, quantal `frontier_mix_tau` tie-sets, and LLM prompt ranking).
  - `soft_veto_ids`: collection of `action_id` strings to drop after Pareto pruning (ignored if vetoing would empty the surviving set).
- **Gen-0 Tunable `PARAMS` (5 parameters)**:
  `conservatism_low=0.75 [0, 1]`, `conservatism_high=1.0 [0, 1]`, `pessimism_scale=0.25 [0, 1]`, `dominance_epsilon=0.0 [0, 2]`, `terminal_safety_penalty=1.0 [0, 2]`.

### Slot 4: `discourse_policy.py`
- **Modality & Entrypoint**: `python` | `appraise_discourse(payload: dict) -> dict` | **`requires_communication=True`**
- **Cognitive Role**: Computes quantitative rhetorical posture (`DiscoursePosture`) and goal priority rankings for [`CrediblePersuasionFramer`](../reference/layer2-runtime.md#6-faculty-5--pragmatic-persuasion--verified-speech-persuasionpy--speechpy) as a function of focal-vs-audience belief divergence, listener commitment-breach unreliability, and channel scope.
- **13 Input `payload` Keys**:
  `focal_audience_divergence` (`float`), `focal_entropy` (`float`), `audience_entropy` (`float`), `listener_breach_rate` (`float`), `listener_reliability` (`1 - listener_breach_rate`), `speaker_id` (`str`), `channel_id` (`str`), `channel_scope` (`"public" | "group"`), `recipients` (`list[str]`), `undominated_action_count` (`int`), `top_action_credal_width` (`float`), `domain_context` (`dict`), and `goals` (`list[dict]` with `goal_id`, `undominated`, `focal_utility`, `public_plausibility`, `persuasion_utility`, `expected_audience_shift`, `identification_delta`).
- **Output Contract & Bounds**:
  - `plausibility_weight`: `float` in `[0.0, 1.0]` (trade-off between public plausibility/ally alignment and private focal utility).
  - `goal_priority_scores`: `dict[str, float]` in `[-1e9, 1e9]`.
  - `assertiveness`: `float` in `[0.0, 1.0]`.
  - `information_density`: `float` in `[0.0, 1.0]` (controls retrieved public evidence count `top_k = clamp(1 + round(7 * density), 1, 8)`).
  - `commitment_budget`: `int` in `[0, 4]` (hard cap on explicit `CommitmentRecord`s emitted on this speech turn).
  - `observer_shift_penalty`: `float` in `[0.0, 2.0]` (penalizes utterances that shift unauthorized observer posteriors or expose fragile roles).
- **Gen-0 Tunable `PARAMS` (16 parameters)**:
  `plaus_base=0.55`, `plaus_div=0.25`, `plaus_a_ent=0.15`, `plaus_f_cert=0.15`, `assert_base=0.70`, `assert_div=0.35`, `assert_f_ent=0.25`, `density_base=0.65`, `density_div=0.30`, `density_a_cert=0.20`, `budget_base=2.0`, `budget_breach=1.5`, `budget_div=1.0`, `budget_f_ent=0.8`, `shift_pen_base=0.40`, `shift_pen_div=0.80` (total **40 continuous `PARAMS`** across Slots 1–4).

### Slot 5: `strategic_playbook.md`
- **Modality**: `markdown` (`requires_communication=False`)
- **Cognitive Role**: High-level tactical decision policy injected under `PLAYBOOK:` in **both** `FrontierActionSelector` (choosing among surviving Pareto-undominated actions) and `VerifiedSpeechPipeline` (aligning speech strategy with planned actions).

### Slot 6: `persuasion_framer.md`
- **Modality**: `markdown` (**`requires_communication=True`**)
- **Cognitive Role**: Rhetorical framing and epistemic safety instructions injected under `PERSUASION FRAMING:` exclusively on communication turns alongside `CrediblePersuasionFramer`'s `PersuasionBrief`.

---

## 3. Deterministic AST & Process Sandbox (`core/sandbox.py`)

Because LLM proposers author arbitrary Python source code for Slots 1–4 during evolution, [`SandboxValidator`](../../src/counterarc/core/sandbox.py#L591-L737) and [`SandboxedSlotRunner`](../../src/counterarc/core/sandbox.py#L960-L1137) enforce strict static, contract, determinism, and wall-clock timeout isolation.

### 3.1 Static AST Rules (`SandboxValidator.validate`)
Any Python slot failing any rule below raises/records a `SandboxValidation(ok=False, errors=...)` before execution:
- **Allowed Imports (`ALLOWED_MODULES`)**: Only `collections`, `functools`, `itertools`, `json`, `math`, `numpy`, `re`, `statistics`, `typing` (top-level `level == 0` only; enforced both statically in AST and dynamically via `_restricted_import`). Notice **`random`, `time`, `os`, `sys`, `subprocess`, `socket`, `pathlib`, and `inspect` are absent**, guaranteeing pure, side-effect-free determinism!
- **Banned Constructs**:
  - `AsyncFunctionDef`, `AsyncFor`, `Await`, `AsyncWith`
  - `ClassDef`, function decorators (`decorator_list` must be empty), `Global`, `Nonlocal`
  - `BANNED_NAMES`: `__import__`, `breakpoint`, `compile`, `delattr`, `eval`, `exec`, `exit`, `getattr`, `globals`, `help`, `input`, `locals`, `memoryview`, `open`, `quit`, `setattr`, `vars` (plus `print`, `type`, `dir` are omitted from `_SAFE_BUILTIN_NAMES`)
  - Any identifier (`ast.Name` or function name) starting with `"__"`
  - Any attribute access (`ast.Attribute`) starting with `"_"` or named `"store"` (blocks dunder sandbox escapes such as `().__class__.__bases__[0].__subclasses__()` and `timeline.store` access)
- **`PARAMS` / `PARAM_BOUNDS` Header Validation (`validate_params_header`)**: If either `PARAMS` or `PARAM_BOUNDS` is declared at module top level, both must be literal dictionaries (`ast.literal_eval`), and every key in `PARAMS` must appear in `PARAM_BOUNDS` with finite numeric `lo <= value <= hi` (`bool` rejected).
- **Executable Contract Check (`validate_runtime`)**: Runs the slot against every sample dictionary in `SlotSpec.contract_samples` with a `0.25s` timeout and verifies output types, allowed dictionary keys, and numeric/collection bounds.

### 3.2 Injected Pure-Math Prelude (`_MATH_PRELUDE`) & Frozen-Container `isinstance`
Every Python slot executes with numerical helper functions and read-only collection ABCs pre-injected into its global builtins so evolved slots avoid `ZeroDivisionError`, `NaN` propagation, or verbose clamping boilerplate:

| Prelude Symbol | Exact Semantics |
|---|---|
| `safe_float(value, default=0.0)` | Converts `int`/`float` to finite `float`; returns `float(default)` on `bool`, `None`, `NaN`, `±inf`, or non-numeric types. |
| `clamp(value, lo, hi)` | Orders `(lo, hi)`; maps `+inf -> hi`, `-inf -> lo`, and `NaN`/`bool`/`None` -> `lo`. |
| `num(mapping, key, default=0.0)` | Safe mapping lookup: `safe_float(mapping.get(key, default), default)` if `isinstance(mapping, Mapping)` else `safe_float(default)`. |
| `bounded_num(mapping, key, lo, hi, default=0.0)` | Clamped mapping lookup: `clamp(num(mapping, key, default), lo, hi)`, guaranteeing a finite result in `[min(lo, hi), max(lo, hi)]`. |
| `saturate(value, scale=1.0)` | Smooth `[0.0, 1.0)` saturation: `v / (v + max(1e-9, s))` where `v = max(0.0, safe_float(value, 0.0))`. |
| `signed_saturate(value, scale=1.0)` | Smooth `(-1.0, 1.0)` odd saturation: `v / (abs(v) + max(1e-9, s))`. |
| `lerp(low, high, weight)` | Clamped linear interpolation: `lo + clamp(weight, 0.0, 1.0) * (hi - lo)`. |
| `Mapping`, `Sequence` | Pre-imported `collections.abc` ABCs matching read-only payload views without requiring an explicit import. |

Because `_freeze_payload()` converts `dict` $\to$ `MappingProxyType`, `list` $\to$ `tuple`, and `set` $\to$ `frozenset` before execution, `_safe_builtins()` binds `isinstance` to `_sandbox_isinstance`, which transparently normalizes `dict` $\to$ `(dict, Mapping)`, `list` $\to$ `(list, tuple)`, and `set` $\to$ `(set, frozenset)` (including inside nested type tuples and `|` unions). This prevents defensive `if not isinstance(x, dict): x = {}` / `isinstance(actions, list)` guards from silently wiping frozen payloads while keeping `isinstance("approve", list)` and `isinstance(b"x", list)` strictly `False`.

### 3.3 Dual-Mode Wall-Clock Timeout Enforcement (`SandboxedSlotRunner`)
Infinite loops or exponential comprehensions inside an evolved `.py` slot must never hang an evaluation worker, even when `ParallelMatchExecutor` runs multiple matches concurrently across threads:

1. **Main Thread (`threading.current_thread() is threading.main_thread()`)**:
   - Compiles and caches the Python function in-process and arms POSIX `signal.SIGALRM` with `signal.setitimer(signal.ITIMER_REAL, timeout_s)` (`_call_with_signal_timeout`). Any pre-existing outer timer and signal handler are saved, adjusted for elapsed monotonic time, and restored in `finally`.
2. **Worker Threads (`_GLOBAL_WORKER_POOL: _SandboxWorkerPool`)**:
   - Because POSIX signals cannot be delivered to arbitrary Python worker threads (and `os.fork()` inside multi-threaded processes risks mutex deadlocks), worker threads dispatch slot calls over duplex pipes to a lazy, lock-protected pool (`max_workers=8`, `LifoQueue` for warm cache locality) of persistent **`forkserver`** (or `spawn` fallback) daemon child processes.
   - Cold worker spawn uses an independent `10.0s` startup handshake budget so process startup jitter never steals from the slot's `timeout_s` budget.
   - If `conn.poll(timeout_s)` expires or the child crashes, `SandboxedSlotRunner` forcibly terminates (`terminate()` -> `kill()`) and discards the tainted worker process and raises `SandboxTimeoutError` / `SandboxExecutionError`, which `CounterArcAgent` catches cleanly into `counters["reasoning_fallbacks"]` and `slot_errors` without crashing the match!
