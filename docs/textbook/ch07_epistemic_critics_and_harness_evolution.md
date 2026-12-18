# Chapter 7: Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how reflective harness evolution improves agent cognition without updating neural network weights.
> 2. Trace how `EpistemicCritic` replays private `canonarc` worlds using dual gap trajectories (`omniscient` vs. `public` and `focal` vs. `public`) to extract turning points.
> 3. Describe deterministic credit assignment—routing each failure class to its responsible genome slot.
> 4. Explain the structure and read-only inspection tools of the Meta-Harness filesystem archive, including Pareto elites, unified diffs, and rejected-diff memory.
> 5. Contrast the zero-dependency `LocalParetoBackend` with the single-file isolated `GepaEvolutionBackend`, and understand optional dense RLVR reward export.

---

## 7.1 Learning Without Gradient Updates: Reflective Harness Evolution

In reinforcement learning, an agent improves by backpropagating scalar rewards into billions of neural weights—a process that is sample-inefficient, opaque, and difficult to diagnose when multiple epistemic failure modes co-occur.

CounterArc implements a complementary paradigm: **Reflective Harness Evolution**. Instead of collapsing an entire match into a single scalar win/loss signal, CounterArc performs a structured **epistemic post-mortem** over every candidate seat's private `canonarc.World`, compiles failures into **slot-targeted `ReflectiveCase`s**, stores immutable snapshots in a **Meta-Harness Archive**, and asks an archive-grounded reflective proposer to synthesize targeted mutations to the five-slot `HarnessGenome`.

```mermaid
flowchart LR
    Worlds["Candidate Private Worlds\n+ Seat Metrics + Scorecards"] --> Critic["EpistemicCritic\n(Dual Gap Trajectories,\nCalibration, Contradictions)"]
    Critic --> Cases["Slot-Targeted\nReflectiveCases"]
    Cases --> Archive["Meta-Harness TraceArchive\n(Immutable Dirs, Ledger,\nSQLite Worlds, Pareto Elites)"]
    Archive --> Proposer["MetaHarnessProposer\n(Bounded Read-Only Archive Tools\n+ Sandbox Validation\n+ Rejected-Diff Memory)"]
    Cases --> Proposer
    Proposer --> Backend["EvolutionBackend\n(LocalParetoBackend or\nIsolated GepaEvolutionBackend)"]
    Backend --> NextGen["Validated Child Genome"]
    NextGen --> Worlds
```

---

## 7.2 The Epistemic Critic: Dual Gap Trajectories and Turning Points

After a match concludes, `EpistemicCritic` inspects each candidate seat's private `canonarc.World` and compiles four distinct sources of diagnostic evidence into ranked `ReflectiveCase` objects.

### 7.2.1 Dual Gap-Trajectory Replay

Using `canonarc.epistemics.trace_gap_trajectory`, the critic replays the timeline from `start_step` to `head_step` **twice**:

1. **Omniscient vs. Public (`observer_a="omniscient"`, `observer_b=POVSpec.public()`)**: Tracks the epistemic gap between ground truth and the public table—catching moments when hidden secrets reached the public table or when deception began or collapsed.
2. **Focal vs. Public (`observer_a=POVSpec.single(focal_id)`, `observer_b=POVSpec.public()`)**: Tracks the epistemic gap between what the candidate seat knew and what the public table knew—diagnosing whether the seat managed its own informational advantage effectively.

Both trajectories yield discrete **turning points** with ranked severities:

| Turning-Point Kind | Severity | Epistemic Meaning |
| :--- | :---: | :--- |
| **`gap_closed`** | `0.85` | A hidden fact became publicly known (potential leak or cover loss). |
| **`deception_started`** | `0.65` | A belief divergence / deceptive state was initiated. |
| **`deception_pierced`** | `0.55` | An opponent's or ally's cover was pierced by public evidence. |
| **`gap_opened`** | `0.45` | New private or asymmetric information widened the epistemic gap. |
| **`stale_diverged`** | `0.40` | A seat's belief drifted out of sync with reality due to stale inference. |

### 7.2.2 Verification Scorecards, Contradictions, and Calibration Spikes

In addition to turning points, the critic ingests:
- **Verification scorecards**: Error-level issues (`severity = 0.90`) and warning-level issues (`severity = 0.55`) with offending text spans and repair hints.
- **Contradiction records**: Commitment breaches and speech-action contradictions (`severity = 0.75`), carrying intervening-episode evidence.
- **Calibration spikes and seat metrics**: Any step or aggregate posterior Brier error exceeding `DEFAULT_BRIER_ERROR_THRESHOLD` ($0.25$), terminal identification accuracy below $0.50$, or positive tactical blunder counters (`double_fail_quests`, `self_excluding_proposals`, `verification_sanitizations`).

---

## 7.3 Deterministic Credit Assignment (Slot Routing)

A key weakness of generic prompt optimizers is **diffuse credit assignment**: dumping an entire match log into an LLM and asking it to "improve everything." CounterArc solves this via **deterministic slot routing** (`critic/_routing.py` and `critic/postmortem.py`), mapping each diagnostic category directly to the single genome slot responsible for it:

| Failure / Diagnostic Signal | Target Genome Slot | Rationale |
| :--- | :--- | :--- |
| `epistemic_safety` verification issues, `gap_closed`, `deception_started`, `commitment_breach`, leak/sanitization/contradiction metrics | **`persuasion_framer.md`** | Governs how public speech is framed, grounded in public evidence, and kept leak-free. |
| `gap_opened`, `deception_pierced`, `fact`/`commitment` ledger issues, `self_excluding_proposals` | **`strategic_playbook.md`** | Governs high-level strategic judgment, proposal logic, and exploiting pierced deceptions. |
| Brier calibration spikes ($> 0.25$), `stale_diverged`, `terminal_identification_miss` ($< 0.5$) | **`belief_features.py`** | Governs how actions are weighted in the heterogeneous belief filter. |
| `double_fail_quests`, tactical/dominance blunder counters | **`dominance_shield.py`** | Governs pruning of strictly dominated and catastrophic actions. |
| `rollout` blunder counters | **`rollout_scorer.py`** | Governs evaluation of non-terminal continuation branches. |

Cases are sorted by descending severity and capped (`max_cases`), giving the proposer a concise, high-signal surgical brief for each slot.

---

## 7.4 The Meta-Harness Filesystem Archive and Reflective Proposer

Evolutionary search often suffers from **amnesia**: once a generation ends, the optimizer forgets why earlier mutations failed or what distinguished strong Pareto elites from weak ones. CounterArc's **`TraceArchive`** provides an **append-only, immutable filesystem memory** for every run:

- **Immutable Candidate Directories** (`candidates/gen_XXXX_cand_YYY/`): Each evaluated candidate receives its own directory containing:
  - `genome/` — exact raw text of all five slots,
  - `genome.json` — ID, generation, parent lineage, and SHA-256 content hash,
  - `metrics_by_seat.json` — strictly seat-scoped candidate and opponent metrics,
  - `epistemic_postmortems.md` & `.json` — compiled reflective cases,
  - `worlds/*.sqlite` — exported `canonarc` SQLite world snapshots for offline forensic replay.
- **Append-Only JSONL Ledger** (`ledger.jsonl`): Indexed record of every candidate's objectives, primary score, hash, and lineage.
- **PSRO Payoff Matrix Snapshot** (`psro_payoff_matrix.json`): Persisted Good/Evil/Combined matrices and Meta-Nash equilibrium weights.
- **Rejected-Diff Memory** (`rejected_diffs.jsonl`): Persistent set of cryptographic signatures for mutations that failed validation or were rejected, preventing the proposer from wasting budget proposing the exact same broken diff repeatedly.

### 7.4.1 Archive-Grounded Reflective Proposals (`MetaHarnessProposer`)

When generating a mutation, `MetaHarnessProposer` is granted a **bounded read-only tool budget** (`max_archive_reads`, default 6) to inspect the archive:
1. `list_pareto_elites()` — retrieves the current multi-objective non-dominated frontier.
2. `diff_genomes(current, top_elite)` — computes unified diffs showing what changed between the current candidate and top elites.
3. `read_failure_turning_points()` — inspects historical turning points from prior candidates.

Combined with the current genome's five slots and its slot-grouped `ReflectiveCase`s, the proposer queries the LLM for complete replacement slot texts. Every returned Python slot is **statically validated through `SandboxValidator`** before acceptance; proposals matching a signature in `rejected_diffs.jsonl` are skipped; and if the LLM fails or is in offline `stub` mode, a deterministic reflection fallback ensures the pipeline remains testable and reproducible.

---

## 7.5 Multi-Objective Evolution Backends & RLVR Export

CounterArc decouples *what* is evolved from *how* the Pareto search is orchestrated via the zero-dependency **`EvolutionBackend`** protocol. Two interchangeable backends are provided:

### 1. `LocalParetoBackend` (Zero-Dependency Offline Engine)
Maintains the exact **Pareto frontier** over all multi-objective vectors (where candidate $A$ dominates $B$ iff $A$ is at least as good on every objective and strictly better on at least one). To avoid greedy collapse onto a single mean-best candidate, it selects parents by **deterministic rotation across the score-sorted Pareto elites**, routes their reflective cases to `MetaHarnessProposer`, validates every update, persists rejections, and archives every child.

### 2. `GepaEvolutionBackend` (Single-File Isolated Adapter)
Bridges CounterArc to upstream **GEPA** (Genetic-Pareto prompt/artifact optimization) in a *single* isolated file. It implements the three hooks upstream GEPA expects:
- `evaluate(batch, candidate, capture_traces)` — validates Python slots via `SandboxValidator`, executes the benchmark evaluator, writes to `TraceArchive`, and returns a GEPA `EvaluationBatch` with per-scenario scores, multi-objective dicts, and reflective trajectories.
- `make_reflective_dataset(candidate, eval_batch, components_to_update)` — maps CounterArc's slot-targeted `ReflectiveCase`s into GEPA's component-keyed reflective dataset format.
- `propose_new_texts(candidate, reflective_dataset, components_to_update)` — delegates directly to `MetaHarnessProposer`, preserving archive grounding, sandbox validation, and rejected-diff memory without forking GEPA's core loop.

### 3. Optional Dense RLVR Export (`critic/rlvr_export.py`)
While CounterArc's primary learning loop is weight-free harness evolution, its verification scorecards and runtime diagnostics also yield **dense, verifiable per-step rewards** (`StepReward` with independently inspectable components: `verification`, `stealth`, `consistency`, `calibration`, `persuasion`). The `RLVRExporter` streams these records to deterministic JSONL files, enabling optional downstream weight-level training via GRPO or Expert Iteration.

---

## 7.6 Summary

Chapter 7 closes CounterArc's self-improvement loop:
- **Dual gap-trajectory replay** pinpoints exact epistemic turning points in private worlds.
- **Deterministic slot routing** solves credit assignment across the five genome slots.
- **Immutable filesystem archives** with Pareto-elite diffs and rejected-diff memory give the reflective proposer long-term scientific memory.
- **Protocol-isolated backends** allow seamless switching between zero-dependency local Pareto search and upstream GEPA, with optional dense RLVR export.

In Chapter 8, we examine how all seven chapters come together in CounterArc's first complete environment plugin: **Avalon**.

---

## Study Questions

1. Why does `EpistemicCritic` run `trace_gap_trajectory` *twice*—once for `omniscient` vs. `public` and once for `focal` vs. `public`? Give an example of a turning point visible in one trajectory that would be invisible in the other.
2. How does deterministic slot routing improve sample efficiency compared to passing an undifferentiated match transcript to an LLM optimizer?
3. Why does `LocalParetoBackend` rotate across the Pareto frontier when selecting parents instead of always mutating the candidate with the highest scalar mean score?

---

## Implementation Pointers

- Epistemic critic and dual gap-trajectory post-mortems: [`src/counterarc/critic/postmortem.py`](../../src/counterarc/critic/postmortem.py)
- Deterministic slot routing: [`src/counterarc/critic/_routing.py`](../../src/counterarc/critic/_routing.py)
- Dense RLVR JSONL exporter: [`src/counterarc/critic/rlvr_export.py`](../../src/counterarc/critic/rlvr_export.py)
- Meta-Harness filesystem archive: [`src/counterarc/archive/store.py`](../../src/counterarc/archive/store.py)
- Archive-grounded reflective proposer: [`src/counterarc/archive/proposer.py`](../../src/counterarc/archive/proposer.py)
- Evolution protocols, Local Pareto, and isolated GEPA adapter: [`src/counterarc/optimizers/protocol.py`](../../src/counterarc/optimizers/protocol.py), [`src/counterarc/optimizers/local_pareto.py`](../../src/counterarc/optimizers/local_pareto.py), [`src/counterarc/optimizers/gepa_backend.py`](../../src/counterarc/optimizers/gepa_backend.py)
