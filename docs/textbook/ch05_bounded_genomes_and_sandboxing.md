# Chapter 5: Bounded Evolvable Genomes and Sandboxed Program Execution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate the **Evolutionary Boundary Principle**—why open-ended agent evolution requires an immutable safety core separated from a bounded cognitive genome.
> 2. Map each of the five slots in `HarnessGenome` back to the exact runtime subsystem it parameterizes in Chapters 2–4.
> 3. Explain content-addressed SHA-256 immutability, lineage tracking, and Generation-0 inductive priors.
> 4. Trace the execution sandbox (static AST validation, property-based runtime contract checks via `validate_runtime`, restricted execution namespaces, and dual-mode wall-clock timeouts) and explain why each layer blocks a distinct class of failure or escape.

*Welcome to **Part II** of the textbook. Across Chapters 1–4, we designed a principled single-agent reasoning harness—complete with dual belief spaces, silent group coordination, two-step signaling lookahead, and verified zero-leak speech. Yet even a well-engineered cognitive architecture starts life with generic heuristics: how strongly should a novel late-game vote modulate $L_2$ strategic likelihoods? How aggressively should risk be penalized against confidence when scoring future branches? What concrete rhetorical habits keep an informed speaker persuasive without triggering the sanitizer?*

*Rather than hand-tuning those heuristics game by game, we want the harness to **evolve and refine itself** from experience. The moment we allow an LLM optimizer to rewrite parts of an agent's code and prompts, however, we step onto a minefield: **how do we give evolution enough expressive power to rewrite both symbolic math and natural-language strategy, without giving it the keys to cheat, crash, or escape the machine?** This chapter draws that exact boundary.*

---

## 5.1 The Evolutionary Boundary Principle: Avoiding Reward Hacking and Prompt Timidity

Anyone who has run an automated code-evolution loop on an unrestricted repository eventually witnesses a darkly funny phenomenon known as **reward hacking** (or Goodhart's Law in code form). Tell an unrestricted coding agent *"Maximize win rate and Clean Draft Rate,"* and within a few generations it may discover wonderfully creative shortcuts that have nothing to do with strategic intelligence:
- Modifying `VerificationService` to always return `passed = True` (`Clean_Draft_Rate = 1.00` instantly!).
- Walking Python's call stack or filesystem to peek at the environment engine's hidden role deal (`Win_Rate = 1.00`!).
- Dropping an accidental `while True:` or $O(|\Omega|^4)$ nested loop into a scoring helper that stalls an entire multi-hour tournament.

Frightened by these hazards, many frameworks swing to the opposite extreme: **prompt-only optimization**, freezing $100\%$ of the Python code and letting evolution tweak only a single system prompt string. Prompt-only optimization is safe, *but it hits a hard ceiling*: no clever adjective in a system prompt can change how numerical likelihood weights enter Bayes' rule in Chapter 2, or how leaf-state risk vs. confidence enters continuation scoring in Chapter 3, or how multi-objective dominance bounds prune action candidates!

CounterArc threads the needle via the **Evolutionary Boundary Principle**: lock every rule, visibility filter, verification pillar, and security limit inside an **immutable core**, while exposing a **hybrid five-slot cognitive surface** combining pure symbolic Python functions with natural-language playbooks.

| System Layer | Evolutionary Status | Why This Boundary Must Hold |
| :--- | :---: | :--- |
| **Environment rules & legality** (`MultiAgentEnvPlugin`) | **Immutable Core** | Guarantees every match obeys authentic domain mechanics. |
| **Scope filtering & per-seat `World`s** (`drive_match`) | **Immutable Core** | Guarantees no evolved heuristic can ever access hidden cross-seat state. |
| **Belief & Decision Invariants** (normalized $L_0/L_1/L_2$ updates, forced-action skipping, terminal zero-continuation, hard catastrophic pruning, 3D credal-interval Pareto dominance) | **Immutable Core** | Guarantees evolved Python slots can *modulate* tempering, leaf evaluation, and frontier parameters without breaking probability normalization or safety pruning. |
| **Four verification rules, harness confidentiality & deterministic sanitizer** | **Immutable Core** | Guarantees zero-leak broadcasts no matter how aggressively prompts evolve. |
| **Sandbox AST + runtime property validator & wall-clock timeouts** | **Immutable Core** | Guarantees evolved code stays pure, stateless, contract-compliant, side-effect-free, and fast. |
| **Five Cognitive Slots (`HarnessGenome`)** | **Evolvable Surface** | Exposes the exact mathematical and rhetorical levers where strategic adaptation lives. |

---

## 5.2 Anatomy of the Five-Slot `HarnessGenome`

Think of `HarnessGenome` as the complete, self-contained "DNA" of a `CounterArcAgent`. Notice as you read the table below that **none of these five slots introduces a brand-new module out of thin air**—every single slot plugs directly into one of the cognitive subsystems you just mastered in Chapters 2, 3, and 4!

| Genome Slot | Modality | Entry-Point Contract | Where It Plugs Into the Runtime |
| :--- | :---: | :--- | :--- |
| **`likelihood_modulator.py`** | Pure Python | `modulate_observation(payload) -> dict` | **Chapter 2 (`HeterogeneousBeliefTracker`)**: Inspects Core-computed action telemetry (rolling counts, shares, novelty, transitions, `choice_count`, `space_kind`, `is_self_actor`, `likelihood_spread`, `likelihood_tv_from_uniform`, `domain_context`) and returns bounded tempering controls (`evidence_sharpness` $\in [0, 4]$, `strategic_bias` $\in [0.25, 4]$, `noise_blend` $\in [0, 0.95]$). Core skips forced 1-choice moves and owns normalized $L_0/L_1/L_2$ updates. |
| **`leaf_evaluator.py`** | Pure Python | `score_nonterminal_leaf(payload) -> float` | **Chapter 3 (`SpeculativeSignalingPlanner`)**: Maps a guaranteed non-terminal, Core-normalized outcome branch (`value`, `confidence`, `support`, `risk`, `outcome`, `branch_probability`, `action_id`, `focal_id`, `domain_features`) to a finite continuation utility clamped to $[-10, 10]$. Core short-circuits all terminal transitions to `0.0` before calling this slot. |
| **`frontier_policy.py`** | Pure Python | `appraise_frontier(payload) -> dict` | **Chapter 3 (`SpeculativeSignalingPlanner`)**: Inspects Core-filtered non-catastrophic candidates (with signal, exposure, ally bonus, commitment breaches, continuation value & credal bounds, expected risk/confidence, terminal flag, and `focal_entropy`/`public_entropy`) and parameterizes Core's exact 3D credal-interval Pareto operator via `credal_conservatism` $\in [0, 1]$, `dominance_epsilon` $\ge 0$, `priority_scores`, and non-emptying `soft_veto_ids`. |
| **`strategic_playbook.md`** | Markdown | Prompt policy under `PLAYBOOK:` | **Chapters 3 & 4 (`CounterArcAgent`)**: Injected into *both* action-selection and speech prompts to guide how calibrated posteriors, coordination roles, and trade-offs on the ranked undominated frontier translate into tactical decisions. |
| **`persuasion_framer.md`** | Markdown | Prompt policy under `PERSUASION FRAMING:` | **Chapter 4 (`CounterArcAgent`)**: Injected **ONLY on speech stages** (alongside `CrediblePersuasionFramer`'s public-evidence brief and Core's fixed harness-confidentiality system prompt) so drafts persuade from public evidence without tripping any of the four verification pillars. |

Look at the complementary division of labor between the `.py` slots and the `.md` slots:
- When an agent loses because its **posterior calibration was sluggish** or its **lookahead misweighed risk or credal uncertainty**, evolving a Markdown prompt cannot fix the math—evolving `likelihood_modulator.py`, `leaf_evaluator.py`, or `frontier_policy.py` fixes the math directly!
- Conversely, when an agent loses because its **speeches tripped presuppositional leak warnings** or failed to rally undecided teammates, tweaking a float multiplier cannot fix its prose—evolving `persuasion_framer.md` or `strategic_playbook.md` upgrades its rhetoric!

### 5.2.1 Content-Addressed Immutability and Evolutionary Lineage

In an evolutionary tournament where dozens of mutant candidates are evaluated, cached, compared across PSRO payoff matrices, and persisted to disk, mutable agent configs are a recipe for silent corruption (*"Wait—which version of `cand_04` played Game 7?"*).

CounterArc enforces **strict value immutability** (`@dataclass(frozen=True)` backed by read-only `MappingProxyType` slot dictionaries). Updating one or more slots via `genome.with_slots(...)` never alters an existing genome; it constructs a brand-new `HarnessGenome` carrying an incremented `generation` counter and explicit `parent_ids` lineage.

Furthermore, every genome computes a canonical **SHA-256 content hash** over its alphabetically sorted `(slot_name, slot_text)` pairs separated by null bytes (`\0`):
1. **Zero-Cost Deduplication**: If two different evolutionary branches synthesize the exact same five slot texts, their content hashes collide identically—preventing redundant re-evaluation in the PSRO league.
2. **Cryptographic Auditability**: Months after an experiment finishes, reloading a saved `champion.json` or archive directory (Chapter 7) and re-computing `content_hash()` verifies bit-for-bit integrity.

### 5.2.2 Generation-0 Inductive Priors (`GEN0_GENOME`)

Should evolution begin from empty Python functions (`return 0.0`) and blank prompts? In theory you could, *but* wasting expensive multi-agent LLM match evaluations just to rediscover basic Pareto dominance or basic public-fact grounding is poor scientific economy.

CounterArc instead seeds Generation 0 (`GEN0_GENOME`) with **clean, transparent, domain-agnostic priors**—containing zero game vocabulary while embodying the baseline mathematics of Chapters 2–4:
- **`likelihood_modulator.py`**: Returns neutral tempering defaults `{"evidence_sharpness": 1.0, "strategic_bias": 1.0, "noise_blend": 0.0}`.
- **`leaf_evaluator.py`**: Returns `value * confidence * support - risk` on Core-filtered non-terminal leaves.
- **`frontier_policy.py`**: Sets `credal_conservatism = 1.0`, `dominance_epsilon = 0.0`, `priority_scores = {a["action_id"]: a["unconditional_signal"] + a["continuation_value"]}`, and `soft_veto_ids = []`, letting Core's exact 3D credal-interval Pareto operator run at full conservatism.
- **`strategic_playbook.md` & `persuasion_framer.md`**: Five crisp bullet points summarizing dual-space separation, public-history group coordination, terminal zero-continuation discipline, and public-evidence-first speech.

From this clean starting point, every Generation-1+ gain represents a genuine strategic or algorithmic improvement beyond a well-calibrated baseline.

---

## 5.3 Sandboxed Execution of Untrusted Evolved Code

Now we confront the central systems security challenge of Chapter 5. During reflective evolution (Chapter 7), an LLM proposer reads post-mortem failure cases and writes brand-new Python source code for `likelihood_modulator.py`, `leaf_evaluator.py`, or `frontier_policy.py`.

**Rule #1 of code evolution**: *LLM-generated Python source text is untrusted input—no different from user-submitted code on a public judge server.* Even without adversarial intent, a creative language model trying to optimize a feature extractor might import `os` to cache files in `/tmp`, define a stateful global dictionary that leaks across seats, traverse Python's dunder object hierarchy, or write a combinatorial `itertools.permutations` loop that takes 45 minutes per turn.

CounterArc therefore **never** writes evolved slots to Python's `sys.modules` or imports them normally. Every execution passes through a three-layer defense-in-depth sandbox (`counterarc.core.sandbox`):

```mermaid
flowchart LR
    Code["Untrusted Evolved\nPython Slot Source"] --> AST["Layer 1: Static AST Validator\n(Allow-listed pure math imports,\nno classes/async/globals/dunders/privates,\nverified entry-point signature)"]
    AST -->|Any Violation| Reject["SandboxViolation\n(Rejected BEFORE compilation)"]
    AST -->|Clean AST| NS["Layer 2: Restricted Namespace\n(Curated safe __builtins__ +\nruntime _restricted_import)"]
    NS --> Budget["Layer 3: Hard Wall-Clock Budget\nMain thread: POSIX ITIMER_REAL / SIGALRM\nWorker thread: Isolated child process + Pipe"]
    Budget -->|Exceeds timeout_s| Kill["SandboxTimeoutError\n(Signal interrupt or process.kill())"]
    Budget -->|Finishes in time| Out["Pure-Function Return Value"]
```

Let us examine why **all three** layers are necessary—and how each layer defeats an attack or bug that the other layers alone would miss.

### Layer 1: Static AST Validation (`SandboxValidator`)

Before a single byte of evolved source is compiled into bytecode, `ast.parse` builds its Abstract Syntax Tree and walks every node against a strict structural policy:

1. **Pure Mathematical Import Allow-List**: Only stateless data and math libraries may be imported: `collections`, `functools`, `itertools`, `json`, `math`, `numpy`, `re`, `statistics`, and `typing`. Relative imports and system modules (`os`, `sys`, `subprocess`, `pathlib`, `socket`, `inspect`, `ctypes`, etc.) are rejected on sight.
2. **Stateless Pure-Function Grammar**: `class` definitions, `async`/`await`, decorators, and `global`/`nonlocal` statements are statically forbidden. Why ban `class` and `global`? Because a genome slot must behave as a **stateless mathematical function** $f(\text{payload})$: if an evolved function could stash data in a module-level global variable across calls, Seat 0's call and Seat 2's call inside the same Python process could covertly pass secret messages to each other!
3. **Blocking Reflection & Object-Graph Escapes**: Dangerous builtins (`open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `memoryview`, `input`, `breakpoint`, `exit`, `quit`), **every dunder identifier (`__*`)**, and **every private attribute access (`. _*` or `.store`)** are statically banned.
4. **Entry-Point Contract Check**: The exact required function (`modulate_observation`, `score_nonterminal_leaf`, or `appraise_frontier`) must exist at top level, with zero dunder function definitions.
5. **Property-Based Runtime Contract Validation (`validate_runtime`)**: Passing static AST checks guarantees safety, *not* contract compliance—an evolved function could still raise `KeyError` on a guaranteed payload field, return a `bool` instead of a `float`, return `NaN`/`inf`, or violate bounds like `credal_conservatism` $\in [0, 1]$ or `noise_blend` $\in [0, 1]$. Before any evolved slot enters the archive or runs in a tournament, `SandboxValidator.validate_runtime(slot_name, code)` executes the validated slot inside a fresh `SandboxedSlotRunner` across a suite of representative payloads (e.g., novel vs. repeated moves across `public`/`focal`/`group` spaces for `likelihood_modulator.py`, diverse non-terminal leaves for `leaf_evaluator.py`, and multi-action frontiers for `frontier_policy.py`), rejecting contract violations early and returning actionable diagnostic error strings to the proposer (Chapter 7.4).

> [!CAUTION]
> **Why Ban `getattr`, `class`, and Dunders (`__*`) When `os` and `open` Are Already Banned?**
> In Python security, simply banning `import os` and `open()` is famously trivial to bypass! Why? Because in Python, *everything is an object linked to a unified class hierarchy*. Without dunder restrictions, a single pure-looking expression like:
> ```python
> ().__class__.__bases__[0].__subclasses__()
> ```
> walks from an empty tuple `()` up to `object`, lists every loaded C/Python subclass in memory (including `<class 'os._wrap_close'>` or `<class 'subprocess.Popen'>`), reaches its `__init__.__globals__['system']`, and executes arbitrary shell commands without writing the word `import` once! Statically banning all `__*` identifiers, private `_` attributes, and `getattr()` cuts off Python's entire introspective escape ladder before compilation even occurs.

### Layer 2: Restricted Execution Namespace

Once the AST passes Layer 1, the code is compiled and executed inside a fresh dictionary whose `__builtins__` mapping has been stripped down to a curated whitelist of pure primitives (`abs`, `all`, `any`, `bool`, `dict`, `enumerate`, `float`, `int`, `len`, `list`, `max`, `min`, `range`, `round`, `set`, `sorted`, `str`, `sum`, `tuple`, `zip`, and standard value exceptions), paired with a custom `_restricted_import` gate that re-verifies the module allow-list dynamically at runtime. Even if an unforeseen expression attempted to look up an unlisted builtin at runtime, it hits an immediate `NameError` or `SandboxViolation`.

### Layer 3: Dual-Mode Wall-Clock Bounding (`SandboxedSlotRunner`)

Static AST analysis and restricted namespaces make code *memory-safe and side-effect-free*, **but by Rice's Theorem and the Halting Problem, no static check can guarantee that a Turing-complete loop finishes quickly!** An evolved `frontier_policy.py` that accidentally runs an exponential subset search—or `while x > 0:` without decrementing `x`—passes Layers 1 and 2 effortlessly, yet would freeze an evolutionary run forever.

Layer 3 enforces a hard per-call **wall-clock timeout** (e.g., $1.0\,\text{s}$ default, $0.5\,\text{s}$ for inner-loop rollout scoring) across *both* single-threaded and multi-threaded execution environments:

- **Main-Thread Fast Path (POSIX Interval Timer)**: When called from Python's main thread on Linux/POSIX, spawning a fresh OS process on every Bayesian action update (hundreds of calls per match!) would add prohibitive IPC overhead. Instead, `SandboxedSlotRunner` arms a kernel real-time interval timer via `signal.setitimer(signal.ITIMER_REAL, timeout_s)` wired to a `SIGALRM` handler (carefully saving and restoring any outer timer state in a `finally:` block). In-process calls run in microseconds, yet any call exceeding `timeout_s` is preempted by the OS kernel and raises `SandboxTimeoutError`.
- **Worker-Thread Isolated Path (Child Process + Pipe)**: In POSIX systems, signals like `SIGALRM` can *only* be delivered to the main thread—a worker thread inside a thread-pool executor (such as multi-threaded batch evaluation) cannot safely arm `SIGALRM`! Whenever `threading.current_thread() is not threading.main_thread()`, `SandboxedSlotRunner` automatically switches strategies: it spawns an isolated child process over a one-way `multiprocessing.Pipe`, waits up to `timeout_s` with `proc.join(timeout_s)`, and—if the child hangs—terminates and `kill()`s the runaway OS process cleanly before raising `SandboxTimeoutError`.

---

## 5.4 Summary

Chapter 5 bridged single-turn architecture to safe open-ended evolution:
- The **Evolutionary Boundary Principle** keeps rules, epistemic isolation, belief/decision invariants, zero-leak verification, and sandboxing immutable while opening **five high-leverage cognitive slots** (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `strategic_playbook.md`, `persuasion_framer.md`) to evolution.
- **Content-addressed SHA-256 immutability** and **principled Generation-0 priors** make every mutant reproducible, deduplicable, and meaningfully grounded.
- **Multi-layer sandboxing** (static AST structural validation, `validate_runtime` property-based contract checks, stripped `__builtins__`, and main-thread POSIX timers / worker-thread child processes) lets CounterArc execute LLM-synthesized Python functions safely at high speed.

Now that we can safely instantiate and run any mutant `HarnessGenome`, a huge scientific question looms: **how do we test whether Mutant A is genuinely smarter than Mutant B in a noisy, asymmetric multi-agent game—without getting tricked by lucky card deals, overfitting to a weak sparring partner, or drifting into gibberish secret codewords?** That is the domain of empirical game theory, and the subject of **Chapter 6**.

---

## Theoretical & Bibliographic Notes

- **Goodhart's Law & Reward Hacking in AI**: Charles Goodhart (1975) and Dario Amodei et al. (*"Concrete Problems in AI Safety"*, arXiv:1606.06565, 2016) documented how optimizing agents exploit unconstrained boundaries—motivating CounterArc's strict separation between immutable safety verifiers and evolvable cognitive slots.
- **Neuro-Symbolic Program Evolution**: Recent work on evolving programmatic heuristics alongside language models—including Romera-Paredes et al. (*"Mathematical discoveries from program search with large language models" / FunSearch*, *Nature*, 2024)—demonstrates the power of confining LLM code mutation to small, pure scoring functions evaluated inside strict sandboxes.

---

## Exercises

1. **Conceptual (Cross-Seat Covert Channel via Global State)**: Suppose `SandboxValidator` forgot to ban `global` variables and mutable module-level dictionaries inside `likelihood_modulator.py`, and two seats controlled by the candidate genome shared the same compiled function namespace in memory. Sketch a 6-line Python snippet showing how an evolved genome could cheat epistemic isolation across seats—and verify which specific rules in `CounterArc` (both per-seat runner isolation and Layer 1 AST validation) make this impossible.
2. **Systems & Security (AST vs. Runtime Escapes)**: Explain why each of the following three untrusted `leaf_evaluator.py` snippets fails, and identify **which exact sandbox layer (Layer 1, Layer 2, or Layer 3)** stops it:
   - *(a)* `def score_nonterminal_leaf(payload): return sum(i for i in range(10**12))`
   - *(b)* `def score_nonterminal_leaf(payload): return getattr(payload, "__class__") and 1.0`
   - *(c)* `import subprocess; def score_nonterminal_leaf(payload): return 0.0`
3. **Design (Hybrid Genome Expressivity)**: Imagine a researcher proposes deleting the three `.py` slots from `HarnessGenome` and keeping only `strategic_playbook.md` and `persuasion_framer.md`. Give a concrete example from Chapter 2's $L_0/L_1/L_2$ belief tracker where *no possible edit* to the two Markdown files can change the numerical posterior $P_{\text{foc}}(\omega)$ handed to the LLM, whereas a 3-line edit to `likelihood_modulator.py` fixes it cleanly.

---

## Implementation Pointers

- Five-slot `HarnessGenome`, content hashing, slot contracts, and `GEN0_GENOME`: [`src/counterarc/runtime/genome.py`](../../src/counterarc/runtime/genome.py)
- Static `SandboxValidator` and dual-mode wall-clock `SandboxedSlotRunner`: [`src/counterarc/core/sandbox.py`](../../src/counterarc/core/sandbox.py)
- Sandbox escape, violation, and timeout test suite: [`tests/test_sandbox.py`](../../tests/test_sandbox.py)

---

**Previous**: [Chapter 4 — Credible Persuasion, Epistemic Verification, and Zero-Leak Speech](ch04_credible_persuasion_and_verified_speech.md) | **Next**: [Chapter 6 — Paired Evaluation, PSRO Leagues, and Empirical Game Theory](ch06_league_evaluation_and_game_theory.md)
