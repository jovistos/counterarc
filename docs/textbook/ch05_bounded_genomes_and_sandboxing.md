# Chapter 5: Bounded Evolvable Genomes and Sandboxed Program Execution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Articulate the **Evolutionary Boundary Principle**: which parts of an agent harness should evolve and which must remain immutable.
> 2. Describe all five slots of the CounterArc `HarnessGenome` and explain how each parameterizes a specific cognitive subsystem.
> 3. Explain content-addressed immutability and Generation-0 inductive biases.
> 4. Detail the multi-layered security model (static AST validation, restricted namespaces, and wall-clock execution budgets) that allows CounterArc to execute untrusted evolved Python functions safely.

---

## 5.1 The Evolutionary Boundary Principle

When an evolutionary or reflective optimizer is allowed to rewrite an entire agent codebase freely, it quickly discovers **reward-hacking shortcuts**: disabling verification rules, peeking into private state, relaxing legality checks, or modifying evaluation metrics. Conversely, if evolution is restricted solely to tweaking a single system prompt, it cannot improve quantitative algorithmic bottlenecks such as belief feature weighting, dominance filtering, or leaf-state rollout scoring.

CounterArc resolves this tension through the **Evolutionary Boundary Principle**:

| Layer | Status | Rationale |
| :--- | :--- | :--- |
| **Rules & legality checks** (`MultiAgentEnvPlugin`) | **Immutable Core** | Guarantees every match obeys exact environment rules. |
| **Epistemic isolation & scope filtering** (`drive_match`, per-seat `World`) | **Immutable Core** | Guarantees no genome can ever read another seat's secrets. |
| **Verification rules & sanitizer** (`VerificationService`, `on_verify_failure="sanitize"`) | **Immutable Core** | Guarantees zero-leak public speech regardless of evolved text. |
| **Sandbox limits & wall-clock budgets** (`SandboxValidator`, `SandboxedSlotRunner`) | **Immutable Core** | Guarantees untrusted evolved code cannot escape, hang, or perform I/O. |
| **Five Cognitive Slots** (`HarnessGenome`) | **Evolvable Surface** | Captures *both* algorithmic scoring heuristics (pure Python) and strategic/persuasive guidance (Markdown). |

---

## 5.2 Anatomy of the Five-Slot `HarnessGenome`

A `HarnessGenome` is an **immutable, content-addressed snapshot** containing its `genome_id`, `generation` index, `parent_ids` lineage, and exactly **five named slots**—three executable pure-function Python slots and two natural-language Markdown slots:

| Slot Name | Kind | Required Interface | Cognitive Role in Runtime |
| :--- | :--- | :--- | :--- |
| **`belief_features.py`** | Pure Python | `extract_belief_features(payload)` | Maps an observed action and context (including `seen_actions`) to feature weights (`novelty`, `public_weight`, `strategic_weight`) that modulate the $L_1$ and $L_2$ components of the heterogeneous belief tracker (Ch. 2). |
| **`dominance_shield.py`** | Pure Python | `filter_dominated_actions(payload)` | Takes scored action candidates and objective names, returning the subset of undominated, non-catastrophic action IDs for the reasoning model (Ch. 3). |
| **`rollout_scorer.py`** | Pure Python | `score_leaf_state(payload)` | Evaluates a non-terminal outcome branch's leaf features (`value`, `confidence`, `support`, `risk`, `terminal`) to compute continuation value in the speculative planner (Ch. 3). |
| **`strategic_playbook.md`** | Natural Language | Markdown prompt fragment | Encodes high-level strategic principles (tracking public surprise vs. consensus, separating truth from public defensibility, respecting group coordination, terminal discipline, calibrated accusations). |
| **`persuasion_framer.md`** | Natural Language | Markdown prompt fragment | Encodes communication discipline (leading with verifiable public facts, prioritizing publicly plausible goals, avoiding presuppositional leaks, maintaining explicit commitments). |

### 5.2.1 Content-Addressed Immutability and Lineage

Every `HarnessGenome` exposes a deterministic **SHA-256 content hash** computed over its sorted `(slot_name, slot_text)` pairs, separated by null delimiters. This gives the evolutionary system three important properties:
1. **Deduplication**: Two mutations that produce identical slot contents map to the same content hash and PSRO policy identity.
2. **Auditability**: Any archived candidate (Chapter 7) can be reconstructed bit-for-bit from its immutable genome directory and verified against its recorded hash.
3. **Lineage Tracking**: Updating slots via `with_slots(...)` never mutates an existing genome; it returns a new `HarnessGenome` recording `parent_ids` and incremented `generation`.

### 5.2.2 Generation-0 Inductive Biases (`GEN0_GENOME`)

Rather than starting evolution from blank files or random noise, CounterArc seeds Generation 0 (`GEN0_GENOME`) with clean, principled, domain-agnostic baselines:
- `belief_features.py`: assigns `novelty = 1.0` for unseen actions ($0.0$ otherwise) and unit weights `public_weight = 1.0`, `strategic_weight = 1.0`.
- `dominance_shield.py`: implements exact multi-objective Pareto dominance filtering while excluding any action flagged `catastrophic`.
- `rollout_scorer.py`: enforces `0.0` on terminal leaves and scores non-terminal leaves as $\text{base} \cdot \text{confidence} \cdot \text{support} - \text{risk}$.
- `strategic_playbook.md` and `persuasion_framer.md`: articulate the core epistemic principles derived in Chapters 2–4 without mentioning any specific game.

---

## 5.3 Sandboxed Execution of Untrusted Evolved Code

Because the three `.py` genome slots are proposed by an LLM reflective optimizer (Chapter 7), CounterArc treats their source text as **untrusted code**. Evolved slots are *never* imported as normal Python modules. Instead, they pass through a three-layer defense:

```mermaid
flowchart LR
    Code["Untrusted Evolved\nPython Slot Source"] --> AST["Layer 1: Static AST Validator\n(Allow-listed imports, banned names,\nno classes/async/decorators/privates,\nrequired function signature)"]
    AST -->|Violation| Reject["SandboxViolation\n(Rejected before execution)"]
    AST -->|Valid| NS["Layer 2: Restricted Namespace\n(Curated safe __builtins__ +\nrestricted __import__)"]
    NS --> Budget["Layer 3: Wall-Clock Budget\nMain thread: POSIX SIGALRM/ITIMER_REAL\nWorker thread: Isolated child process + Pipe"]
    Budget -->|Timeout| Kill["SandboxTimeoutError\n(Timer interrupt or process.kill())"]
    Budget -->|Success| Out["Return Pure-Function Result"]
```

### Layer 1: Static AST Validation (`SandboxValidator`)

Before any byte of evolved code is compiled or executed, `ast.parse` inspects the complete abstract syntax tree and rejects the slot if any of the following violations appear:
- **Disallowed imports**: Only pure mathematical/data standard libraries and NumPy are allow-listed (`collections`, `functools`, `itertools`, `json`, `math`, `numpy`, `re`, `statistics`, `typing`). Relative imports are forbidden.
- **Disallowed language constructs**: Class definitions (`class`), async constructs (`async def`, `await`, `async for`, `async with`), decorators, and `global`/`nonlocal` statements are banned—forcing slots to remain simple, stateless pure functions.
- **Banned identifiers & reflection**: Builtins that enable escape or I/O (`open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, `setattr`, `delattr`, `globals`, `locals`, `vars`, `memoryview`, `input`, `breakpoint`, `exit`, `quit`) and any dunder identifier (`__...`) are rejected.
- **Private attribute access**: Any attribute access beginning with `_` or named `store` is rejected statically, preventing sandboxed code from inspecting private engine internals or object graphs.
- **Contract enforcement**: Every required entry-point function (e.g., `extract_belief_features`) must be explicitly defined, and no private helper functions starting with `_` are permitted.

### Layer 2: Restricted Execution Namespace

Validated code is compiled and executed inside an isolated dictionary whose `__builtins__` contains only a curated whitelist of safe pure builtins (arithmetic, containers, standard exceptions) plus a custom `_restricted_import` function that re-enforces the module allow-list at runtime.

### Layer 3: Dual-Mode Wall-Clock Bounding (`SandboxedSlotRunner`)

Even syntactically pure functions can contain infinite loops or $O(n^5)$ blowups. CounterArc enforces a strict per-call wall-clock timeout (e.g., `1.0s` default, `0.5s` for rollout scoring) using two thread-safe execution paths:
1. **Main-thread fast path**: Uses POSIX interval timers (`signal.setitimer(ITIMER_REAL, timeout_s)`) and `SIGALRM` to interrupt runaway calls with minimal overhead, carefully saving and restoring any prior timer/handler.
2. **Worker-thread isolated path**: Because POSIX signals can only be delivered to the main thread, calls from worker threads spawn an isolated child process (`multiprocessing` with a one-way `Pipe`). If the child does not respond within `timeout_s`, the parent terminates (and if necessary `kill`s) the child process and raises `SandboxTimeoutError`.

---

## 5.4 Summary

CounterArc makes open-ended harness evolution safe and tractable by:
- Separating **immutable core invariants** (rules, isolation, verification, sandboxing) from a **five-slot bounded genome**.
- Combining **symbolic pure-function slots** with **natural-language strategic slots** under content-addressed immutability.
- Protecting every evolved Python call with **static AST verification, restricted namespaces, and hard wall-clock timeouts**.

In Chapter 6, we move from single-agent architecture to **multi-agent evaluation and empirical game theory**—how candidate genomes are measured fairly and trained against evolving populations without collapsing.

---

## Study Questions

1. Why does CounterArc place `belief_features.py`, `dominance_shield.py`, and `rollout_scorer.py` inside the evolvable genome while keeping `HeterogeneousBeliefTracker`'s Bayesian update equations and `VerificationService`'s four hard rules in the immutable core?
2. Why is static AST validation alone insufficient to prevent a malicious or buggy evolved slot from hanging an evaluation run? How does Layer 3 handle both single-threaded and multi-threaded callers?
3. Why does the AST validator ban `class` definitions, `getattr`, and dunder names (`__*`) even when `os` and `open` are already banned? (Hint: consider Python object-hierarchy sandbox escapes via `__class__.__bases__[0].__subclasses__()`.)

---

## Implementation Pointers

- Five-slot `HarnessGenome` and `GEN0_GENOME`: [`src/counterarc/runtime/genome.py`](../../src/counterarc/runtime/genome.py)
- AST validator and wall-clock `SandboxedSlotRunner`: [`src/counterarc/core/sandbox.py`](../../src/counterarc/core/sandbox.py)
- Sandbox security and timeout tests: [`tests/test_sandbox.py`](../../tests/test_sandbox.py)
