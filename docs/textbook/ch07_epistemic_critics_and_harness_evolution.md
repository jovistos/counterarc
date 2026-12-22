# Chapter 7: Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Contrast scalar gradient-based reinforcement learning with structured, weight-free **Reflective Harness Evolution**.
> 2. Explain why `EpistemicCritic` replays every candidate seat's private `canonarc.World` along *two* distinct gap trajectories (`omniscient` vs. `public` and `focal` vs. `public`) and interpret all five turning-point classes.
> 3. Trace deterministic credit assignment—routing specific diagnostic failures directly to the responsible slot of the five-slot `HarnessGenome`.
> 4. Describe how the immutable Meta-Harness filesystem archive, Pareto-elite diffing tools, and `rejected_diffs.jsonl` prevent evolutionary amnesia.
> 5. Contrast `LocalParetoBackend` with the single-file isolated `GepaEvolutionBackend`, and explain how dense per-step RLVR rewards bridge harness evolution to optional weight fine-tuning.

*In Chapter 5, we defined the five-slot `HarnessGenome` and its execution sandbox; in Chapter 6, we built a paired duplicate runner and PSRO league capable of scoring any candidate genome fairly. Now we close Part II by answering the central learning question of the entire book: **after a batch of matches finishes, how does CounterArc figure out WHY a genome lost—and turn that diagnosis into a sharper next-generation genome?***

---

## 7.1 Learning Without Gradient Updates: The Credit-Assignment Bottleneck

Think about what happens at the end of a 25-step game of *Avalon* or *Decrypto* when a candidate loses. Suppose the candidate played Good, navigated three missions brilliantly, passed all three missions, and then lost at the very final second when the opposing Assassin correctly guessed Merlin!

If you train an agent using classical episodic Reinforcement Learning (collapsing the whole 25-step episode into a single terminal scalar $R = -1$), almost every decision in the match receives noisy negative blame: *"Did we lose because our Bayesian filter misweighed Round 1 votes? Because our rollout scorer misjudged Mission 2? Because an uninformed teammate proposed a suboptimal roster? Or because Merlin spoke slightly too aggressively on Round 2?"* Untangling that credit-assignment knot from scalar $-1$ rewards alone takes tens of thousands of games.

On the other hand, naive "LLM prompt reflection"—dumping a 400-line raw match transcript into an optimizer prompt with *"Here is a game you lost; rewrite your system prompt to win next time"*—suffers from the exact opposite pathology: **unfocused cognitive overload**. Faced with an undifferentiated wall of text, the LLM proposer guesses wildly, often rewriting a perfectly healthy rollout function while missing the one sentence in Round 2 where Merlin's cover slipped.

CounterArc replaces both extremes with **Reflective Harness Evolution**:
1. **Forensic Replay (`EpistemicCritic`)**: Replay each candidate seat's structured `canonarc.World` timeline to detect exact *epistemic turning points*, calibration spikes, and verification warnings.
2. **Surgical Credit Assignment (Deterministic Slot Routing)**: Route each diagnosed failure strictly to the *one* genome slot (`likelihood_modulator.py`, `leaf_evaluator.py`, `frontier_policy.py`, `strategic_playbook.md`, or `persuasion_framer.md`) whose code or guidance governs that mechanism.
3. **Long-Term Scientific Memory (`TraceArchive` + `MetaHarnessProposer`)**: Ground every proposed mutation in an immutable archive of Pareto elites, unified genome diffs, and previously rejected diffs, orchestrated by interchangeable multi-objective Pareto backends.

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

To understand how `EpistemicCritic` diagnoses a match without knowing a single domain rule of Avalon or Decrypto, ask yourself: **what is an imperfect-information game, viewed from above?** It is a dynamic dance of **epistemic gaps**—divergences between *what is true*, *what Seat $i$ believes*, and *what the public table believes*.

When a match ends, `EpistemicCritic` opens each candidate seat's isolated `canonarc.World` and runs `canonarc.epistemics.trace_gap_trajectory` from `start_step` to `head_step` **along two distinct observer pairs**:

1. **Trajectory A — Omniscient Truth vs. Public Table (`observer_a="omniscient"`, `observer_b=POVSpec.public()`)**: Compares the full ground truth available inside that world against what a purely public spectator can see. This trajectory catches **objective table-level shifts**: moments when a hidden fact leaked or collapsed into public knowledge, or when an active deception was initiated or pierced by public evidence.
2. **Trajectory B — Focal Seat vs. Public Table (`observer_a=POVSpec.single(focal_id)`, `observer_b=POVSpec.public()`)**: Compares *what candidate seat `focal_id` personally knew* against what the public table knew. Why run Trajectory B in addition to Trajectory A? Because an uninformed loyal servant is *not* omniscient! Comparing `focal` against `public` measures how Seat $i$ managed **its own specific informational asymmetry**—catching moments when Seat $i$'s private inferences went stale or when Seat $i$ personally squandered an informational edge.

Across both replays, `trace_gap_trajectory` flags five canonical **turning-point events**, ranked by diagnostic severity:

| Turning-Point Kind | Default Severity | Plain-Language Epistemic Meaning | Concrete Match Example |
| :--- | :---: | :--- | :--- |
| **`gap_closed`** | `0.85` | A previously hidden asymmetry collapsed into public visibility—often signaling cover loss or unintended exposure. | An undercover player's identity becomes unmistakable to the public table after a reckless speech or vote. |
| **`deception_started`** | `0.65` | A divergence between surface claims and private state began. | An informed speaker stakes out a public commitment diverging from private truth. |
| **`deception_pierced`** | `0.55` | Public evidence contradicted and punctured a previously maintained cover story. | A failed 2-person mission exposes a player who had pledged loyalty on Round 1. |
| **`gap_opened`** | `0.45` | New asymmetric information widened the gap between private knowledge and the public record. | A new private code draw or asymmetric check creates fresh strategic leverage to exploit. |
| **`stale_diverged`** | `0.40` | The focal seat's internal beliefs drifted out of alignment with accumulating evidence. | Failing to update suspicion after an opponent repeatedly broke consensus. |

### Beyond Gap Trajectories: Scorecards, Contradictions, and Calibration Spikes

Gap trajectories tell half the forensic story; quantitative runtime telemetry tells the rest. Alongside turning points, `EpistemicCritic` sweeps three concrete numerical audit trails from the candidate seat:
- **Preflight Verification Scorecards (Chapter 4)**: Every error-level issue (`severity = 0.90`, e.g., a caught POV leak that forced Stage 3 sanitization) and warning-level issue (`severity = 0.55`) is packaged with its exact offending text span and repair hint.
- **Contradiction & Breach Records (Chapters 3–4)**: Any speech-action contradiction or unjustified commitment reversal (`severity = 0.75`), complete with intervening-episode diagnostics.
- **Posterior Calibration & Tactical Blunder Counters**: Any step or match where posterior Brier error exceeds `0.25`, terminal target identification accuracy drops below `0.50`, or tactical blunder counters (`double_fail_quests`, `self_excluding_proposals`, `verification_sanitizations`) exceed zero.

---

## 7.3 Deterministic Credit Assignment (Surgical Slot Routing)

Once `EpistemicCritic` collects a dozen diagnostic findings from a batch of matches, where do they go?

If all findings were dumped into one giant prompt asking an LLM to rewrite all five genome slots at once, evolution would thrash—mutating `likelihood_modulator.py` when the real culprit was a leaky phrase in `persuasion_framer.md`! CounterArc prevents cross-slot thrashing via **deterministic slot routing** (`critic/_routing.py`), which acts like a hospital triage desk: every diagnostic category is routed strictly to the **single genome slot** architecturally responsible for it:

| Diagnosed Signal or Failure Mode | Target Genome Slot | Architectural Justification |
| :--- | :--- | :--- |
| `epistemic_safety` verification issues, `gap_closed`, `deception_started`, `commitment_breach`, sanitization/contradiction counters, `merlin_cover_pierced` | **`persuasion_framer.md`** | Controls how public utterances are framed, hedged, grounded in public evidence, and kept free of presuppositional leaks. |
| `gap_opened`, `deception_pierced`, `fact`/`commitment` ledger issues, `self_excluding_proposals` | **`strategic_playbook.md`** | Controls high-level tactical judgment: how to capitalize on pierced opponent covers and avoid self-sabotaging proposals. |
| Posterior Brier error $> 0.25$, `stale_diverged`, terminal identification miss ($< 0.50$) | **`likelihood_modulator.py`** | Controls step-level `evidence_sharpness`, `strategic_bias`, and `noise_blend` tempering in the $L_0/L_1/L_2$ Bayesian filter (Chapter 2). |
| `double_fail_quests`, tactical/dominance blunder counters | **`frontier_policy.py`** | Controls `credal_conservatism`, `dominance_epsilon`, `priority_scores`, and `soft_veto_ids` for Core's 3D credal-interval Pareto shield (Chapter 3). |
| `rollout` continuation misvaluation counters | **`leaf_evaluator.py`** | Controls how Core-normalized non-terminal leaf features (`value`, `confidence`, `support`, `risk`, `domain_features`) combine into branch continuation scores (Chapter 3). |

Within each target slot, `ReflectiveCase` records are sorted by descending severity and capped (`max_cases`), handing the proposer a razor-sharp engineering brief rather than a noisy transcript dump.

![Dual Epistemic Gap-Trajectory Replay and Deterministic Credit Assignment](figures/ch07_gap_trajectories.svg)

*Reading Figure 7.1*: Replaying a candidate seat's private `canonarc.World` along both `omniscient` vs. `public` (solid purple) and `focal` vs. `public` (dashed blue) isolates distinct failure signatures—for instance, `stale_diverged` at Step 10 appears specifically on the `focal` curve (routing to `likelihood_modulator.py`), whereas `gap_closed` at Step 16 flags sudden public cover collapse (routing to `persuasion_framer.md`), leaving healthy slots untouched.

> **End-to-End Walkthrough: Tracing One Failure From Match Loss to Genome Diff**
> Let us watch this credit-assignment pipeline solve our opening mystery—the candidate that passed three missions as Good in *Avalon*, only to get assassinated at Step 18!
> 1. **Match Detection**: `AvalonBenchmark` sees Good won 3 quests (`quest_successes == 3`), yet lost the match (`terminal_assassination_loss`). Simultaneously, `EpistemicCritic` replays Merlin's private `canonarc.World` and spots a `gap_closed` turning point (`severity = 0.85`) on Round 2 where Merlin led the charge against a hidden minion before any public failure had implicated that minion, plus two `verification_sanitizations` where Merlin's draft tried to reference private certainty.
> 2. **Deterministic Triage**: Notice what the router *does not* touch! Because Brier calibration was sharp ($0.11 < 0.25$) and zero quests failed improperly, `likelihood_modulator.py`, `leaf_evaluator.py`, and `frontier_policy.py` receive **zero** blame and remain untouched. Both `merlin_cover_pierced` and the `epistemic_safety` cases route straight to **`persuasion_framer.md`**.
> 3. **Targeted Mutation**: `MetaHarnessProposer` inspects the `persuasion_framer.md` brief alongside the Round 2 `public_events` digest and adds an explicit asymmetric-cover rule: *when holding high private certainty not yet mirrored by public failures, ask open comparative questions or let uninformed seats initiate focal accusations rather than leading the first charge.* On Generation 2, Good still passes three missions—and the Assassin misses!

---

## 7.4 The Meta-Harness Filesystem Archive and Archive-Grounded Proposer

Even with surgical slot routing, evolutionary search faces a second classic trap: **generational amnesia**. In standard memoryless mutation loops, Generation 4 has no idea *why* Generation 2 outperformed Generation 1 on stealth, nor does it remember that three generations ago it already tried dividing `risk` by zero in `leaf_evaluator.py` and failed validation!

CounterArc cures evolutionary amnesia with **`TraceArchive`**—an append-only, immutable scientific laboratory notebook written directly to disk for every run:

- **Immutable Candidate Snapshots (`candidates/gen_XXXX_cand_YYY/`)**: Once written, a candidate's folder is never overwritten. It preserves:
  - `genome/` & `genome.json` — raw source files of all five slots, lineage `parent_ids`, and SHA-256 content hash;
  - `metrics_by_seat.json` — strictly separated candidate vs. opponent seat-scoped metrics;
  - `epistemic_postmortems.md` & `.json` — human-readable and structured `ReflectiveCase` reports;
  - `worlds/*.sqlite` — full exported `canonarc` SQLite databases so a researcher (or offline tool) can reopen any seat's exact epistemic timeline months later!
- **Append-Only Run Indices**:
  - `ledger.jsonl` — chronological table of every evaluated candidate's five-objective vector, mean score, hash, and parents;
  - `psro_payoff_matrix.json` — latest faction-split $G, E, A$ matrices and LP Meta-Nash weights;
  - `rejected_diffs.jsonl` — persistent cryptographic fingerprints of every proposed slot update that failed `SandboxValidator` or regressed, ensuring the proposer never wastes LLM calls re-inventing the same broken mutation twice.

### How `MetaHarnessProposer` Uses Read-Only Archive Tools

Before proposing a new version of a targeted slot, `MetaHarnessProposer` exercises a bounded read-only inspection budget (`max_archive_reads`, default $6$ calls) against `TraceArchive`:
1. **`list_pareto_elites()`**: Pulls the current non-dominated multi-objective frontier (e.g., seeing that `cand_02` leads on `Evil_WR` while `cand_05` leads on `Clean_Draft_Rate`).
2. **`diff_genomes(current, elite)`**: Generates standard unified diffs (`--- / +++`) between the parent genome and top Pareto elites so the proposer sees *exact code and text deltas* associated with higher objective scores.
3. **`read_failure_turning_points()`**: Reviews recurring turning-point patterns across recent candidates.

Armed with archive diffs, slot contracts (`GENOME_SLOT_CONTRACTS`), and the slot's routed `ReflectiveCase`s, the proposer synthesizes complete replacement slot text, runs **`SandboxValidator.validate_runtime()`** immediately on any `.py` slot (combining static AST checks with property-based runtime smoke tests), and checks `rejected_diffs.jsonl` to skip known-bad signatures. Crucially, whenever a Python slot fails validation, `MetaHarnessProposer` **captures the exact sandbox error strings** (`last_validation_errors` / `_recent_validation_errors`) and feeds them directly back into the next retry attempt (`PREVIOUS ATTEMPT FAILED VALIDATION`)—so the LLM repairs syntax, banned-name, or contract-range bugs on the spot instead of blindly retrying! When testing offline with `--provider stub`, it falls back gracefully to deterministic rule-based reflection.

---

## 7.5 Interchangeable Multi-Objective Backends & Optional RLVR Export

Remember our Hexagonal Isolation discipline from Chapter 1: *core reasoning and archiving must never become locked to a single external optimization library.* CounterArc defines a minimal, zero-dependency **`EvolutionBackend`** port (`optimizers/protocol.py`) and ships two full implementations—plus a bridge to weight-level RL:

### 1. `LocalParetoBackend` (Zero-Dependency Multi-Objective Engine)
Built strictly on Python's standard library, `LocalParetoBackend` validates proposed Python slots via `SandboxValidator.validate_runtime()`, logs any `proposer_validation_errors` into candidate archive metadata for post-hoc inspection, and maintains the exact **five-objective Pareto frontier** across all evaluated candidates: Candidate $A$ dominates Candidate $B$ iff $f_m(A) \ge f_m(B)$ for all five objectives $m$ and $f_m(A) > f_m(B)$ for at least one.

> [!TIP]
> **Why Rotate Across the Pareto Frontier Instead of Always Mutating the Highest-Mean Candidate?**
> Suppose Candidate 1 scores $(0.90, 0.40, 0.80, 0.85, 1.00)$ (brilliant as Good, weak as Evil, mean $= 0.79$) while Candidate 2 scores $(0.60, 0.85, 0.75, 0.80, 0.90)$ (brilliant as Evil, mean $= 0.78$). If you greedily mutated *only* the highest-mean candidate every generation, you would throw away Candidate 2's Evil-side breakthrough! `LocalParetoBackend` selects parents by **deterministic round-robin rotation across all non-dominated Pareto elites**, preserving strategic diversity across all five objectives until a child integrates both strengths.

### 2. `GepaEvolutionBackend` (Single-File Isolated GEPA Adapter)
When upstream **GEPA** (Genetic-Pareto reflective prompt/program optimization) is installed (`pip install -e '.[gepa]'`), `optimizers/gepa_backend.py`—the *only* file in the entire repository permitted to `import gepa`—adapts CounterArc seamlessly to GEPA's three-hook contract without forking a single line of GEPA:
- `evaluate(batch, candidate, capture_traces)` validates Python slots in the sandbox, runs paired duplicate benchmarks, records snapshots into `TraceArchive`, and returns per-scenario scores, five-objective vectors, and trace payloads.
- `make_reflective_dataset(candidate, eval_batch, components_to_update)` translates CounterArc's slot-routed `ReflectiveCase`s directly into GEPA's component-keyed dataset dictionary.
- `propose_new_texts(...)` delegates directly to `MetaHarnessProposer`, giving GEPA's Pareto population engine full access to CounterArc's archive tools, AST sandbox checks, and rejected-diff memory!

### 3. Bridging Back to Neural Weights: Dense RLVR Export (`RLVRExporter`)
What if, after evolving a strong five-slot `HarnessGenome`, you *also* want to fine-tune the underlying open-weights language model via Reinforcement Learning with Verifiable Rewards (RLVR, such as GRPO or Expert Iteration)?

Instead of training on sparse end-of-match win/loss bits, `critic/rlvr_export.py` converts CounterArc's per-turn runtime diagnostics into **dense, verifiable per-step `StepReward` records** streamed to JSONL—decomposed transparently into five auditable sub-rewards (`verification`, `stealth`, `consistency`, `calibration`, `persuasion`). Thus weight-free harness evolution and weight-updating RLVR complement rather than compete with each other!

---

## 7.6 Summary: Completing Part II (The Self-Improving Population)

Chapters 5–7 transformed our single-turn epistemic agent into a **scientifically auditable, self-improving system**:
- **Chapter 5** confined evolution to five expressive, sandboxed slots (`HarnessGenome`) surrounded by immutable safety laws.
- **Chapter 6** evaluated candidates without deal luck, opponent contamination, cycling, or secret ciphers via paired duplicates, PSRO Meta-Nash LPs, `FrozenListenerGate`, and `ApproxNashConv`.
- **Chapter 7** closed the loop by replaying dual epistemic gap trajectories (`EpistemicCritic`), routing credit deterministically to individual slots, grounding mutations in an immutable `TraceArchive`, and running multi-objective Pareto evolution across local or GEPA backends.

Now we enter **Part III** of the textbook—where theory meets real benchmarks! Across **Chapters 8 and 9**, we put CounterArc's core claim of *zero-vocabulary domain-generality* to the ultimate test by watching this exact same unmodified architecture play two radically different games: **Avalon** (5–7 player social deduction) and **Decrypto** (3-player semantic encryption and codebreaking).

---

## Theoretical & Bibliographic Notes

- **Quality-Diversity & Pareto Archives**: Jean-Baptiste Mouret and Jeff Clune (*"Illuminating search spaces by mapping elites" / MAP-Elites*, arXiv:1504.04909, 2015) and Kalyanmoy Deb et al. (*NSGA-II*, *IEEE TEVC*, 2002) demonstrated that maintaining diverse non-dominated archives prevents premature convergence onto brittle local optima.
- **Reflective Prompt & Program Evolution (GEPA & TextGrad)**: Lakshya A. Agrawal et al. (*"GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"*, 2025) and Mert Yuksekgonul et al. (*TextGrad*, *Nature*, 2025) showed that structured natural-language diagnostic traces paired with Pareto selection achieve dramatic sample-efficiency gains over scalar RL.
- **RL with Verifiable Rewards (RLVR / GRPO)**: Zhihong Shao et al. (*DeepSeekMath / GRPO*, 2024) established dense verifiable step rewards as a scalable driver for reasoning-model post-training.

---

## Exercises

1. **Conceptual (Why Two Gap Trajectories?)**: Construct a concrete situation in 6-player Avalon (`6p_percival_morgana`) for an **uninformed Loyal Servant (`seat_3`)** where a turning point appears in the `omniscient` vs. `public` trajectory at Step 8, *but does not appear* in `seat_3`'s `focal` vs. `public` trajectory—and conversely, a turning point at Step 10 (such as `stale_diverged`) that is diagnostic specifically in `focal` vs. `public`.
2. **Design (Credit-Assignment Precision)**: Suppose a candidate genome suffers high posterior Brier error ($0.38$) *and* zero verification sanitizations (`Clean_Draft_Rate = 1.00`), yet loses three matches in a row because the Assassin guesses randomly at the end. Trace which exact slot `_routing.py` targets, which four slots are left untouched, and why mutating `persuasion_framer.md` in that situation would be pure evolutionary noise.
3. **Systems (Single-File Upgrade Isolation)**: Check how `GepaEvolutionBackend` bridges CounterArc to `gepa`. Suppose upstream `gepa` releases a major version 2.0 that renames a parameter on its `optimize()` entrypoint. How many files in `src/counterarc/` need to be edited, and why do `LocalParetoBackend` and all offline unit tests keep passing without `gepa` installed?

---

## Implementation Pointers

- Epistemic critic and dual gap-trajectory post-mortems: [`src/counterarc/critic/postmortem.py`](../../src/counterarc/critic/postmortem.py)
- Deterministic failure-to-slot routing rules: [`src/counterarc/critic/_routing.py`](../../src/counterarc/critic/_routing.py)
- Dense per-step RLVR JSONL exporter: [`src/counterarc/critic/rlvr_export.py`](../../src/counterarc/critic/rlvr_export.py)
- Immutable Meta-Harness filesystem archive (`TraceArchive`): [`src/counterarc/archive/store.py`](../../src/counterarc/archive/store.py)
- Archive-grounded reflective proposer (`MetaHarnessProposer`): [`src/counterarc/archive/proposer.py`](../../src/counterarc/archive/proposer.py)
- Multi-objective `EvolutionBackend` port, `LocalParetoBackend`, and isolated `GepaEvolutionBackend`: [`src/counterarc/optimizers/protocol.py`](../../src/counterarc/optimizers/protocol.py), [`src/counterarc/optimizers/local_pareto.py`](../../src/counterarc/optimizers/local_pareto.py), [`src/counterarc/optimizers/gepa_backend.py`](../../src/counterarc/optimizers/gepa_backend.py)

---

**Previous**: [Chapter 6 — Paired Evaluation, PSRO Leagues, and Empirical Game Theory](ch06_league_evaluation_and_game_theory.md) | **Next**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md)
