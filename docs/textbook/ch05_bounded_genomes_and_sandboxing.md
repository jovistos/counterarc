# Chapter 5: Bounded Six-Slot Genomes and Sandboxed Program Execution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate the **Evolutionary Boundary Principle**—why open-ended agent evolution requires an immutable safety core separated from a declarative, bounded cognitive genome.
> 2. Map each of the **six slots** in `DEFAULT_COGNITIVE_SCHEMA` (`HarnessGenome`) back to the exact runtime subsystem it parameterizes in Chapters 2–4, and explain how `SlotSpec` + `requires_communication` eliminate hardcoded slot-name branches and gate silent games.
> 3. Explain the **frozen `GEN0` `PARAMS` / `PARAM_BOUNDS` contract** (`validate_params_header`, `extract_slot_params`, `replace_slot_params`) separating fast continuous numerical tuning from structural AST mutation, alongside content-addressed SHA-256 immutability.
> 4. Trace CounterArc's three-layer execution sandbox (`core/sandbox.py`): static AST validation, the six-function pure-math sandbox prelude, generic declarative `validate_runtime(slot_spec, code)`, restricted execution namespaces, structured error attribution (`slot_name`, `function_name`), and the **persistent `forkserver` worker pool** with startup handshakes.

*Welcome to **Part II** of the textbook. Across Chapters 1–4, we designed a principled single-agent reasoning harness—complete with multi-space Bayesian filtering, world-conditioned likelihoods, `RelationalClaimOp` updates, opponent breach & cross-channel hypocrisy detection, silent symmetry coordination, survival-discounted speculative lookahead, computed persuasion value, audience-aware discourse posture, and verified zero-leak speech. Yet even a well-engineered cognitive architecture starts life with generic numerical and rhetorical heuristics: how aggressively should a broken commitment sharpen evidence and decay prior mixture weights? How should risk trade off against confidence on non-terminal branches? How conservative should credal intervals be as entropy shifts? And how tightly should assertiveness and commitment budgets contract when focal and audience beliefs diverge?*

*Rather than hand-tuning those heuristics game by game, we want the harness to **evolve and refine itself** from experience. The moment we allow an LLM optimizer to rewrite parts of an agent's code and prompts, however, we step onto a minefield: **how do we give evolution enough expressive power to rewrite both symbolic math and natural-language strategy, without giving it the keys to cheat, crash, or escape the machine?** This chapter draws that exact boundary.*

---

## 5.1 The Evolutionary Boundary Principle: Avoiding Reward Hacking and Prompt Timidity

Anyone who has run an automated code-evolution loop on an unrestricted repository eventually witnesses **reward hacking** (Goodhart's Law in code form). Tell an unrestricted coding agent *"Maximize win rate and Clean Draft Rate,"* and within a few generations it may discover shortcuts that have nothing to do with strategic intelligence:
- Modifying `VerificationService` to always return `passed = True` (`Clean_Draft_Rate = 1.00` instantly!).
- Walking Python's call stack or filesystem to peek at the environment engine's hidden deal (`Win_Rate = 1.00`!).
- Dropping an accidental `while True:` or $O(|\Omega|^4)$ nested loop into a scoring helper that stalls an entire tournament.

Frightened by these hazards, many frameworks swing to the opposite extreme: **prompt-only optimization**, freezing $100\%$ of the Python code and letting evolution tweak only a single prompt string. Prompt-only optimization is safe, *but it hits a hard ceiling*: no adjective in a system prompt can alter how numerical tempering weights enter Bayes' rule in Chapter 2, how non-terminal continuation risk is priced in Chapter 3, how credal dominance intervals shrink, or how commitment budgets scale with audience divergence in Chapter 4!

CounterArc threads the needle via the **Evolutionary Boundary Principle**: lock every rule, visibility filter, verification pillar, and security limit inside an **immutable core**, while exposing a **declarative, bounded six-slot cognitive surface** combining four pure symbolic Python functions with two natural-language playbooks.

| System Layer | Evolutionary Status | Why This Boundary Must Hold |
| :--- | :---: | :--- |
| **Environment rules, topology & legality** (`EpisodeEnv`) | **Immutable Core** | Guarantees every match obeys authentic domain mechanics. |
| **Scope filtering, per-seat `World.ephemeral()`s & anti-hindsight `CalibrationEvaluator`** (`drive_match`) | **Immutable Core** | Guarantees no evolved heuristic can ever access hidden cross-seat state or forge proper scores. |
| **Belief & Decision Invariants** (normalized $L_0/L_1/L_2$ updates, public $L_1$ marginalization, forced-action skipping, mean-normalized `label_multipliers`, direct `terminal_utility` bypassing `leaf_evaluator.py`, `FragileRoleSurvivalSpec`, hard `SubsetZeroGuard` pruning, mandatory `continuation` Pareto axis, exact credal dominance) | **Immutable Core** | Guarantees evolved Python slots can *parameterize* tempering, leaf evaluation, frontier ranking, and discourse posture without breaking probability positivity or safety invariants. |
| **Four verification rules, `acts_verifier`, harness confidentiality, `is_fallback` tracking & deterministic sanitizer** | **Immutable Core** | Guarantees zero-leak broadcasts and honest fallback accounting no matter how aggressively prompts evolve. |
| **Sandbox AST + `PARAMS` header check + declarative `validate_runtime` + persistent `forkserver` worker pool** | **Immutable Core** | Guarantees evolved code stays pure, stateless, contract-compliant, side-effect-free, and fast. |
| **Six Declarative Cognitive Slots (`HarnessGenome`)** | **Evolvable Surface** | Exposes the exact mathematical and rhetorical levers where strategic adaptation lives. |

---

## 5.2 Anatomy of the Six-Slot Declarative `HarnessGenome`

In CounterArc, the cognitive genome schema lives in Layer 1 (`core/genome_schema.py`, re-exported by `runtime/genome.py`) so `runtime`, `critic`, `archive`, and `optimizers` all share the exact same declarative specification without violating the 5-layer import DAG!

Rather than scattering hardcoded slot-name `if/elif` branches across the validator and proposer, each slot is declared as a frozen **`SlotSpec`** inside **`GenomeSchema`** (`DEFAULT_COGNITIVE_SCHEMA`), specifying its `kind` (`"python"` or `"markdown"`), `requires_communication` flag, `entrypoint`, `return_kind`, `allowed_return_keys`, `scalar_bounds`, `int_bounds`, `map_value_bounds`, `sequence_choices`, `required_sequence_items`, `bool_keys`, `id_collection_keys`, `contract_samples`, `contract_doc`, and `seed_content`:

| # | Genome Slot | Modality | `requires_communication` | Entry-Point & Return Contract | Where It Plugs Into the Runtime |
| :-: | :--- | :---: | :---: | :--- | :--- |
| **1** | **`likelihood_modulator.py`** | Pure Python | `False` | `modulate_observation(payload) -> dict`<br>Keys: `evidence_sharpness` $[0, 4]$, `strategic_bias` $[0.25, 4]$, `noise_blend` $[0, 0.95]$, `mixture_decay` $[0, 0.50]$, `label_multipliers` (`str -> [0.10, 10]`) | **Ch. 2 (`HeterogeneousBeliefTracker`)**: Tempers step-level Bayesian evidence using 32 rolling telemetry features and opponent breach telemetry. |
| **2** | **`leaf_evaluator.py`** | Pure Python | `False` | `score_nonterminal_leaf(payload) -> float`<br>(Core clamps finite return to $[-10, 10]$; bypassed on terminal leaves/branches) | **Ch. 3 (`SpeculativeSignalingPlanner`)**: Scores guaranteed non-terminal leaves (`value`, `confidence`, `support`, `support_weight`, `risk`, `branch_probability`, `expected_info_gain`, `domain_features`). |
| **3** | **`frontier_policy.py`** | Pure Python | `False` | `appraise_frontier(payload) -> dict`<br>Keys: `credal_conservatism` $[0, 1]$, `dominance_epsilon` $[0, 10]$, `pareto_axes` ($\subseteq \{\text{signal}, \text{continuation}, \text{safety}, \text{exploration}\}$ requiring `continuation`), `terminal_safety_penalty` $[0, 2]$, `protect_top_priority` (`bool`), `priority_scores`, `soft_veto_ids` | **Ch. 3 (`SpeculativeSignalingPlanner`)**: Parameterizes Core's exact credal-interval Pareto dominance shield and frontier ranking. |
| **4** | **`discourse_policy.py`** | Pure Python | **`True`** | `appraise_discourse(payload) -> dict`<br>Keys: `plausibility_weight` $[0, 1]$, `goal_priority_scores`, `assertiveness` $[0, 1]$, `information_density` $[0, 1]$, `commitment_budget` $\text{int} \in [0, 4]$, `observer_shift_penalty` $[0, 2]$ | **Ch. 4 (`CrediblePersuasionFramer` & `VerifiedSpeechPipeline`)**: Computes audience-divergence-aware rhetorical posture, evidence budget, commitment cap, and draft ranking penalty. |
| **5** | **`strategic_playbook.md`** | Markdown | `False` | Prompt policy under `PLAYBOOK:` | **Ch. 3 & 4 (`FrontierActionSelector` & `VerifiedSpeechPipeline`)**: Guides tactical decisions across POV timeline, calibrated posteriors, coordination rank, and the undominated frontier. |
| **6** | **`persuasion_framer.md`** | Markdown | **`True`** | Prompt policy under `PERSUASION FRAMING:` | **Ch. 4 (`VerifiedSpeechPipeline`)**: Injected *only* on communication stages alongside `PersuasionBrief` and `DiscoursePosture` to keep drafts persuasive and leak-free. |

### 5.2.1 Channel-Aware Communication-Slot Gating (`GenomeSchema.target_slots`)

Notice the `requires_communication` column above. Not every multi-agent benchmark has a natural-language communication channel (for example, standard Leduc Hold'em poker without `table_talk`, or `no_press` Welfare Diplomacy). Calling `schema.target_slots(communication_enabled=package.supports_communication(presets))` automatically drops `discourse_policy.py` and `persuasion_framer.md` from evolutionary targeting on silent decks while keeping all six slots active whenever a deck exposes a communication channel (unless the caller explicitly requests specific slots via `--target-slots`).

### 5.2.2 Frozen `GEN0` `PARAMS` / `PARAM_BOUNDS` Contract and Content-Addressed Immutability

Every `HarnessGenome` is a frozen dataclass (`@dataclass(frozen=True)`) backed by a read-only `MappingProxyType` of slots, carrying `genome_id`, `generation`, and `parent_ids`. Calling `genome.with_slots(...)` creates a fresh immutable child without mutating the parent, and `genome.content_hash()` computes a canonical SHA-256 digest over sorted `(slot_name, slot_text)` pairs separated by null bytes (`\0`).

A major architectural milestone of CounterArc v2 is **freezing the `GEN0_GENOME` baseline** (`canonical_genome_hash` prefix `b0435c9c04a4`) and standardizing a **declarative `PARAMS` / `PARAM_BOUNDS` header** at the top of every Python slot:

```python
PARAMS = {
    "base_sharpness": 0.80,
    "diag_weight": 0.30,
    "surprise_weight": 0.35,
    "breach_boost_flag": 0.45,
    "breach_boost_rate": 0.25,
    "echo_penalty": 0.18,
    # ...
}
PARAM_BOUNDS = {
    "base_sharpness": (0.25, 2.00),
    "diag_weight": (0.00, 1.50),
    # ...
}
```

Why separate numeric constants into top-level literal `PARAMS` and `PARAM_BOUNDS` dicts?
1. **Decoupling Structural vs. Continuous Optimization**: LLM reflection (`MetaHarnessProposer`) excels at discovering new *structural* formulas and tactical rules, whereas numerical optimizers (`ParamsTuner` with Latin-Hypercube Sampling + Separable CMA-ES over zero-LLM offline OPE traces, Chapter 7.5) excel at dialing continuous weights cleanly without spending a single LLM token!
2. **AST-Safe Inspection and Replacement (`core/sandbox.py`)**:
   - `validate_params_header(tree)` enforces statically that `PARAMS` and `PARAM_BOUNDS` appear together (both or neither), evaluate via `ast.literal_eval` to literal dicts of finite numbers with `lo <= hi`, and satisfy $\text{lo}_k \le \text{PARAMS}[k] \le \text{hi}_k$ for every key $k$.
   - `extract_slot_params(code)` extracts the bounded parameter vector and intervals cleanly.
   - `replace_slot_params(code, new_params)` performs exact AST byte-offset slice substitution on the top-level `PARAMS` literal—guaranteeing that parameter tuning never alters a single line of function logic or comments!

### 5.2.3 Generation-0 Inductive Priors (`GEN0_GENOME`)

Rather than starting from blank stubs, **`GEN0_GENOME`** encodes principled, domain-agnostic mathematical priors using the sandbox math prelude:
- **`likelihood_modulator.py`**: Mutes updates on pinned actors (`evidence_sharpness = 0.0`); otherwise computes `diag = clamp(max(likelihood_spread, likelihood_tv_from_uniform), 0, 1)`, `surprise = table_surprise * table_reliability`, `habit = max(0, consensus_excess) * actor_reliability`, `echo = 0.18` on repeats, and `breach_boost = 0.45` on `broke_recent_commitment` (else `0.25 * actor_breach_rate`), producing `evidence_sharpness`, `strategic_bias`, `noise_blend`, and `mixture_decay = clamp(0.20 * breach_boost, 0, 0.50)`.
- **`leaf_evaluator.py`**: Evaluates `value * (0.35 + 0.65 * confidence) * support_weight - risk * (1.15 - 0.15 * confidence)`.
- **`frontier_policy.py`**: Sets `credal_conservatism = lerp(0.75, 1.0, uncertainty)` (where `uncertainty = 0.5 * (focal_entropy + public_entropy)`), `pareto_axes = ["signal", "continuation", "safety"]`, `terminal_safety_penalty = 1.0`, and blends point and lower bounds with pessimism `0.25 * conservatism` for `priority_scores`.
- **`discourse_policy.py`**: Scales `plausibility_weight` and `observer_shift_penalty` *up* and scales `assertiveness`, `information_density`, and `commitment_budget` *down* as `focal_audience_divergence`, `focal_entropy`, and `listener_breach_rate` increase.
- **`strategic_playbook.md` & `persuasion_framer.md`**: Six domain-neutral guidelines summarizing public-record discipline, symmetry coordination, terminal utility discipline, breach tells, posture adherence, and public-evidence-first speech.

---

## 5.3 Sandboxed Execution of Untrusted Evolved Code

During reflective evolution (Chapter 7), an LLM proposer synthesizes brand-new Python source code for any of the four `.py` slots. **Rule #1 of code evolution**: *LLM-generated Python source text is untrusted input.* CounterArc therefore **never** writes evolved slots to `sys.modules` or imports them normally. Every execution passes through a three-layer defense-in-depth sandbox (`core/sandbox.py`):

```mermaid
flowchart LR
    Code["Untrusted Evolved\nPython Slot Source"] --> AST["Layer 1: Static AST Validator\n+ PARAMS/PARAM_BOUNDS Header Check\n+ Declarative validate_runtime(SlotSpec)"]
    AST -->|Any Violation| Reject["SandboxViolation / Validation Errors\n(Fed back to proposer retry loop)"]
    AST -->|Clean| NS["Layer 2: Restricted Namespace\n(Curated safe __builtins__ +\n6-function Pure-Math Prelude +\n_restricted_import)"]
    NS --> Budget["Layer 3: Hard Wall-Clock Budget & Attribution\nMain thread: POSIX ITIMER_REAL / SIGALRM\nWorker thread: Persistent forkserver Worker Pool\n(10s ready handshake + compiled cache + kill on timeout)"]
    Budget -->|Exceeds timeout_s| Kill["SandboxTimeoutError\n(with slot_name & function_name)"]
    Budget -->|Finishes in time| Out["Pure-Function Return Value"]
```

### Layer 1: Static AST Validation, `PARAMS` Header Check, & Generic `validate_runtime`

Before compilation, `SandboxValidator.validate` parses the source with `ast.parse` and enforces:
1. **Pure Mathematical Import Allow-List**: Only `collections`, `functools`, `itertools`, `json`, `math`, `numpy`, `re`, `statistics`, and `typing`. Relative imports (`level != 0`) and system modules (`os`, `sys`, `subprocess`, `pathlib`, `socket`, `inspect`, `ctypes`, etc.) are rejected statically and again at runtime by `_restricted_import`.
2. **Stateless Pure-Function Grammar**: `class` definitions, `async`/`await`, decorators, and `global`/`nonlocal` statements are statically forbidden so no evolved slot can stash cross-seat covert state across calls.
3. **Blocking Reflection & Object-Graph Escapes**: Dangerous builtins (`open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `memoryview`, `help`, `input`, `breakpoint`, `exit`, `quit`), **every dunder identifier (`__*`)**, and **every private attribute access (`._*` or `.store`)** are statically banned—cutting off Python's introspective `().__class__.__bases__[0].__subclasses__()` escape ladder before compilation.
4. **Static `PARAMS`/`PARAM_BOUNDS` Verification (`validate_params_header`)**: Guarantees that if an LLM proposer preserves or edits `PARAMS`, every value stays finite and within its declared `PARAM_BOUNDS`.
5. **Generic Declarative Contract Validation (`validate_runtime(slot_spec, code)`)**: Passing static AST checks guarantees safety, not contract compliance. `SandboxValidator.validate_runtime` executes the candidate inside a fresh `SandboxedSlotRunner` across every sample in `slot_spec.contract_samples` (default timeout `0.25s`) and validates the return value generically against `slot_spec`: rejecting unknown return keys, `bool` values passed as numbers, `NaN`/`inf`, out-of-range `scalar_bounds`/`int_bounds`/`map_value_bounds`, invalid `sequence_choices`, missing `required_sequence_items` (such as omitting `"continuation"` from `pareto_axes`), or malformed `id_collection_keys`. Any failure returns clear error strings directly to `MetaHarnessProposer` (Chapter 7.4).

### Layer 2: Restricted Namespace and the Pure-Math Sandbox Prelude

Once validated, the slot executes in a fresh namespace with a curated `__builtins__` allow-list, a runtime `_restricted_import` gate, and a **six-function pure-math prelude** injected automatically into every Python slot so evolved formulas stay concise, total, and `NaN`-safe:

| Prelude Helper | Mathematical Definition / Behavior |
| :--- | :--- |
| **`safe_float(v, default=0.0)`** | Converts `v` to a finite `float`, returning sanitized `default` for `bool`, `None`, non-numeric types, `NaN`, or $\pm\infty$. |
| **`clamp(v, lo, hi)`** | Orders sanitized bounds $[\min, \max]$, mapping $+\infty \mapsto \text{hi}$, $-\infty \mapsto \text{lo}$, and invalid values to $\text{lo}$. |
| **`num(mapping, key, default=0.0)`** | Reads one sanitized finite `float` from a mapping safely. |
| **`saturate(v, scale=1.0)`** | Non-negative Michaelis–Menten saturation $\dfrac{\max(0, v)}{\max(0, v) + s} \in [0, 1)$ (capped strictly $< 1$ via `math.nextafter` for finite $v$). |
| **`signed_saturate(v, scale=1.0)`** | Odd saturating transform $\dfrac{v}{\lvert v\rvert + s} \in (-1, 1)$. |
| **`lerp(lo, hi, weight)`** | Linear interpolation $\text{lo} + \text{clamp}(\text{weight}, 0, 1) \cdot (\text{hi} - \text{lo})$. |

### Layer 3: Hard Wall-Clock Bounding, Persistent `forkserver` Worker Pool, and Error Attribution

By Rice's Theorem and the Halting Problem, no static check can guarantee fast termination. `SandboxedSlotRunner` therefore enforces a hard per-call **wall-clock timeout** (default $1.0\,\text{s}$; $0.5\,\text{s}$ in planner rollouts; $0.25\,\text{s}$ during `validate_runtime`) across both single-threaded and multi-threaded runs (critical for Chapter 6's `ParallelMatchExecutor` and Chapter 1's concurrent simultaneous-stage dispatch!):
- **Main-Thread Fast Path (POSIX Interval Timer)**: Arms `signal.setitimer(signal.ITIMER_REAL, timeout_s)` wired to a `SIGALRM` handler (saving and restoring any outer handler and remaining timer minus elapsed time in `finally:`), executing validated calls in microseconds while preempting runaway loops with `SandboxTimeoutError`.
- **Worker-Thread Persistent Pool (`_SandboxWorkerPool`, max 8 idle workers)**: Because POSIX `SIGALRM` cannot target worker threads—and spawning a fresh Python interpreter per call under `--concurrency 8` would suffer massive cold-start overhead or unsafe threaded `fork()` deadlocks—worker threads dispatch to a global `LifoQueue` pool (`_GLOBAL_WORKER_POOL`, cleaned up via `atexit`):
  1. **Safe Context Selection**: Prefers `"forkserver"`, falling back to `"spawn"`—never calling raw `fork()` from a multithreaded process.
  2. **Decoupled 10-Second Startup Handshake**: Each worker sends `("ready", None)` over its pipe upon boot; `_WorkerHandle.__init__` polls up to `10.0s` separately from the per-call `timeout_s`, preventing slow interpreter cold starts from triggering false `SandboxTimeoutError`s!
  3. **Compiled-Function Caching**: Each persistent worker caches compiled `(code, function)` per `(slot_name, function_name)` and re-compiles automatically whenever `code` changes, achieving near-native throughput across thousands of calls.
  4. **Forced Eviction on Timeout**: If `worker.connection.poll(timeout_s)` expires or IPC fails, the hung worker is **never returned to the pool**—it is forcibly terminated (`terminate()` $\to$ `0.5s` join $\to$ `kill()`).
- **Structured Error Attribution**: Every runtime or timeout exception raises `SandboxExecutionError` (or its subclass `SandboxTimeoutError`) carrying explicit **`slot_name`** and **`function_name`** attributes, allowing `CounterArcAgent` and `EpistemicCritic` (Chapter 7) to pin crashes directly to the exact offending slot!

---

## 5.4 Summary

Chapter 5 bridged single-turn architecture to safe open-ended evolution:
- The **Evolutionary Boundary Principle** keeps rules, epistemic isolation, belief/decision invariants, zero-leak verification, and sandboxing immutable while opening **six declarative cognitive slots** (`DEFAULT_COGNITIVE_SCHEMA`) with automatic `requires_communication` gating on silent games.
- **Frozen `GEN0` `PARAMS` / `PARAM_BOUNDS` contracts** (`validate_params_header`, `extract_slot_params`, `replace_slot_params`) cleanly decouple fast continuous parameter optimization from LLM structural code synthesis.
- **Three-layer sandboxing** (static AST + `PARAMS` header check + declarative `validate_runtime`, restricted `__builtins__` with a six-function pure-math prelude, and main-thread POSIX timers / persistent `forkserver` worker pool with 10s startup handshakes and structured `slot_name`/`function_name` attribution) executes untrusted Python safely at high throughput.

Now that we can safely instantiate and run any mutant `HarnessGenome`, a central scientific question looms: **how do we test whether Mutant A is genuinely smarter than Mutant B across zero-sum, team zero-sum, and general-sum games—fast enough for multi-generation evolution, without getting tricked by deal luck, non-stationary PSRO tensors, fallback speech, or hidden acrostics/ciphers?** That is the subject of **Chapter 6**.

---

## Theoretical & Bibliographic Notes

- **Goodhart's Law & Reward Hacking in AI**: Charles Goodhart (1975) and Dario Amodei et al. (*"Concrete Problems in AI Safety"*, arXiv:1606.06565, 2016) documented how optimizing agents exploit unconstrained boundaries—motivating CounterArc's strict separation between immutable safety verifiers and evolvable cognitive slots.
- **Neuro-Symbolic Program Evolution**: Romera-Paredes et al. (*"Mathematical discoveries from program search with large language models" / FunSearch*, *Nature*, 2024) demonstrated the power of confining LLM code mutation to small, pure scoring functions evaluated inside strict sandboxes.

---

## Exercises

1. **Conceptual (Cross-Seat Covert Channel via Global State)**: Suppose `SandboxValidator` forgot to ban `global` variables and mutable module-level dictionaries inside `likelihood_modulator.py`, and two seats shared the same compiled function namespace. Sketch a 6-line Python snippet showing how an evolved genome could cheat epistemic isolation across seats—and explain how per-seat runner isolation plus Layer 1 AST validation eliminate this channel.
2. **Systems & Security (AST vs. `PARAMS` Header vs. Runtime Contract vs. Worker Pool Timeout)**: Identify which exact sandbox layer stops each untrusted snippet:
   - *(a)* `def score_nonterminal_leaf(payload): return sum(i for i in range(10**12))`
   - *(b)* `PARAMS = {"alpha": 2.5}\nPARAM_BOUNDS = {"alpha": (0.0, 1.0)}\ndef score_nonterminal_leaf(p): return PARAMS["alpha"]`
   - *(c)* `def appraise_frontier(payload): return {"pareto_axes": ["signal", "safety"]}`
   - *(d)* `def appraise_discourse(payload): return ().__class__.__bases__[0].__subclasses__()`
3. **Systems (Why `forkserver` + Startup Handshake Matters)**: Suppose an engineer replaced `_SandboxWorkerPool`'s persistent `forkserver` pool with a per-call `multiprocessing.Process(start_method="spawn")` sharing the `0.25s` `validate_runtime` timeout. Explain two distinct failure modes that immediately occur when running `--concurrency 8`.

---

## Implementation Pointers

- Six-slot declarative genome schema, frozen `GEN0` `PARAMS`/`PARAM_BOUNDS`, `SlotSpec`, `GenomeSchema`, `HarnessGenome`, `ReflectiveCase`, and `GEN0_GENOME`: [`src/counterarc/core/genome_schema.py`](../../src/counterarc/core/genome_schema.py)
- Runtime facade re-exporting the 6-slot genome: [`src/counterarc/runtime/genome.py`](../../src/counterarc/runtime/genome.py)
- Static `SandboxValidator`, `PARAMS` header utilities (`extract_slot_params`, `replace_slot_params`, `validate_params_header`), declarative `validate_runtime`, pure-math prelude, persistent `_SandboxWorkerPool`, and `SandboxedSlotRunner`: [`src/counterarc/core/sandbox.py`](../../src/counterarc/core/sandbox.py)
- Sandbox escape, violation, contract-validation, attribution, and timeout test suites: [`tests/test_sandbox.py`](../../tests/test_sandbox.py), [`tests/test_p0_integrity_fixes.py`](../../tests/test_p0_integrity_fixes.py), [`tests/test_stage2_contracts_and_parity.py`](../../tests/test_stage2_contracts_and_parity.py)

---

**Previous**: [Chapter 4 — Credible Persuasion, Discourse Policy, and Verified Speech](ch04_credible_persuasion_and_verified_speech.md) | **Next**: [Chapter 6 — Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory](ch06_league_evaluation_and_game_theory.md)
