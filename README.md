<p align="center">
  <img src="docs/assets/counterarc-logo.jpg" alt="CounterArc" width="520" />
</p>

# CounterArc v2

CounterArc is a domain-general **epistemic cognitive architecture** and
**empirical game-theoretic evolution harness** for multi-agent environments
built above the public `canonarc` world-state engine. Environment rules live in
plugins; the cognitive runtime, league, critic, archive, and optimizers are
strictly domain-neutral.

Depending on your vantage point, CounterArc can be understood through three
complementary lenses:

- **Plain English**: *A cognitive architecture that gives LLM agents Theory of
  Mind, leak-free memory, and game-theoretic planning across hidden-information
  games.*
- **Research / Cognitive & Multi-Agent AI**: *A domain-general epistemic
  cognitive architecture paired with an empirical game-theoretic evolution
  harness.*
- **Systems / Software Engineering**: *A 5-layer hexagonal cognitive runtime
  and tournament harness for imperfect-information multi-agent environments.*

> **Documentation**:
> - [System & Architecture Documentation (`docs/README.md`)](docs/README.md) — modular engineering reference covering the 5-layer DAG, zero-leak CanonArc boundaries, 6-slot cognitive genome & sandbox, Layers 1–5 APIs, all four environment plugins, CLI, provider setup, and test suite.
> - [Conceptual Textbook (`docs/textbook/`)](docs/textbook/README.md) — full architectural and mathematical walkthrough (starting with [Chapter 1](docs/textbook/ch01_foundations_and_architecture.md)).
> - [Benchmark & Metric Atlases (`docs/benchmarks/`)](docs/benchmarks/README.md) — gated empirical evaluations and SOTA comparisons.

## Epistemic Cognitive Architecture + Game-Theoretic Evolution Lab

In cognitive science and AI (from classic systems such as ACT-R and Soar to
modern language-agent frameworks such as CoALA), a **cognitive architecture**
defines the fixed mental organization of an agent—separating *how* perception,
memory, beliefs, planning, and speech interact from the rules of any single
task.

Rather than treating one raw LLM prompt as the entire agent (the flat-transcript
`A0` baseline), CounterArc embeds the LLM inside **five structured cognitive
faculties** parameterized by a bounded **6-slot cognitive genome**
(`DEFAULT_COGNITIVE_SCHEMA`) and recorded turn-by-turn in an
`EpisodeCognitiveTrace`:

1. **Episodic & Social Memory (`WorldMemoryAdapter`)** — owns a physically
   isolated per-seat `canonarc.World.ephemeral()` timeline, tracks visibility
   provenance (`public`, `group`, `chain`), and detects opponent commitment
   breaches and cross-channel hypocrisy.
2. **Theory of Mind / Dual-Space Belief Updating (`HeterogeneousBeliefTracker`)** —
   maintains parallel probability distributions separating *what this seat
   privately knows* (`focal_space`) from *what a neutral spectator or rival
   coalition believes* (`public_space` and subgroup/projected spaces).
3. **Silent Team Coordination (`SymmetryCoordinator`)** — breaks symmetry on
   simultaneous allied tasks silently via `scope="group"` common knowledge and
   public-history SHA-256 rank rotation.
4. **Executive Signaling Lookahead & Action Selection (`SpeculativeSignalingPlanner` + `FrontierActionSelector`)** —
   weighs future continuation payoffs against what an action reveals about the
   agent's own private secrets (fragile-role survival discounting and
   credal-interval Pareto shielding).
5. **Pragmatic Speech & Self-Censorship (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)** —
   previews how listeners will update beliefs on candidate arguments, adapts
   rhetorical posture to audience divergence and trustworthiness, and audits
   drafts against four hard anti-leak verification rules before speaking.

Two design distinctions set CounterArc apart from conventional LLM agent
frameworks:

- **Epistemic (Theory-of-Mind) cognition vs. single-agent tool loops**: Most LLM
  agent frameworks (ReAct, Reflexion, graph/tool-calling loops) optimize a
  single agent acting in a non-adversarial environment. CounterArc is built
  around **asymmetric information**—keeping private secrets from contaminating
  public actions and speech while inferring what other minds believe.
- **One agent's mind (Layers 1–2) vs. the evolutionary & game-theoretic lab
  wrapped around it (Layers 3–4)**: Layers 1–2 (`core` + `runtime`) define the
  per-seat cognitive architecture on a single turn; Layers 3–4 (`league` +
  `critic` + `archive` + `optimizers`) wrap that mind inside topology-aware
  tournaments, stationary PSRO equilibrium solvers, hindsight counterfactual
  critics, and sandboxed multi-objective genome evolution.

## Architecture (strict 5-layer DAG)

| Layer | Packages | Role |
|---|---|---|
| 1 | `core` | Topology, channels, typed epistemic IR, genome schema, sandbox, ports, calibration, QBR, thread-safe LLM/sessions, match driver |
| 2 | `runtime` | 6-slot cognitive agent: world memory, belief tracking, symmetry coordination, speculative planner, persuasion, verified speech, action selection |
| 3 | `league` | Topology-aware rotations, clean aggregates, paired statistics, anti-cipher gate, minimax/CCE meta-solvers, unilateral regret |
| 4 | `critic`, `archive`, `optimizers` | 6-slot epistemic post-mortems, immutable archive, local Pareto and isolated GEPA backends |
| 5 | `suite`, `plugins`, `cli` | Declarative environment packages, registry, parallel executor, benchmark harness, four environment plugins, CLI |

Imports are checked statically by `tests/test_architecture_isolation.py`
(five-layer import DAG, zero `getattr` port tunnels, single-file `gepa` import,
public `canonarc` API use, and domain-vocabulary isolation).

### Core contracts

- `EpisodeEnv` and `EpistemicParticipant` are explicit reflection-free protocols.
- `GameTopology` replaces `Side`; `ChannelSpec`/`StageSpec` model communication.
- Plugins return typed `ActionCandidate` lookahead: `ActionLikelihoodOp`,
  `OutcomeBranchSpec` with `PointLeafSpec`/`CredalLeafSpec`/
  `SubsetThresholdLeafSpec`, `SubsetZeroGuard`, `SubsetProbabilityTarget`,
  `QuotaCoordinationSpec`/`PartitionCoordinationSpec`, and
  `CommitmentEffectSpec`.
- `ObservationEvent.epistemic_ops` carries typed `BeliefUpdateOp` variants:
  action likelihood, subset constraint, subset-count likelihood, Markov
  transition, and observed commitments.
- `SeatOutcome` is strictly seat-scoped and carries raw/normalized utility,
  faction id, counters/sums, Brier/log-loss fields, and ECE.

### 6-slot cognitive genome

`DEFAULT_COGNITIVE_SCHEMA` defines six declarative `SlotSpec` contracts:

1. `likelihood_modulator.py` - evidence tempering incl. opponent commitment
   breach telemetry (P1).
2. `leaf_evaluator.py` - non-terminal continuation leaf scoring.
3. `frontier_policy.py` - credal-interval Pareto shield and priority ranking.
4. `discourse_policy.py` - audience-divergence-aware rhetorical posture (P4).
5. `strategic_playbook.md` - action-selection policy.
6. `persuasion_framer.md` - speech-framing policy.

The two communication slots declare `requires_communication=True` and are
automatically gated off when an environment deck has no communication channel.
Phase 1 features include incoming opponent commitment and breach tracking,
quantal-response likelihood synthesis (P2), thread-safe `InferenceSession`/
`ComputeBudget` with `ParallelMatchExecutor` (P3a), and channel-aware anti-cipher
gating (P4).

## Environment plugins

All four plugins implement the v2 `EpisodeEnv` and expose a declarative
`EnvironmentPackage` (`PACKAGE`) through `counterarc.suite.registry.PluginRegistry`:

- **Avalon** - `team_zero_sum`, factions `("resistance", "spies")`, public
  discussion channel, typed proposals/votes/quests/assassination, quota
  coordination.
- **Decrypto** - `team_zero_sum`, factions `("encryptor", "interceptor")`,
  public `clue_broadcast` channel, own/projected group belief spaces.
- **Leduc** - `zero_sum`, `player_0`/`player_1`, `bb` utility, optional public
  `table_talk` channel, typed card-removal constraints, free-fold catastrophe.
- **Welfare Diplomacy** - `general_sum`, power factions, bilateral
  `press:<a>-<b>` group channels plus a public `summit`, Markov latent-stance
  drift, DMZ/attack commitment effects.

Each plugin keeps its vendored `engine.py`, `presets.py`, `sanitizer.py`, and
`schemas.py`; the old per-plugin `experiment.py` glue is deleted.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -n auto
.venv/bin/ruff check src tests
.venv/bin/mypy src/counterarc
```

### CLI

```bash
counterarc crossplay --env avalon --opponent naive --presets 5p_standard --max-presets 1
counterarc crossplay --env decrypto --opponent naive --presets train --max-presets 1
counterarc crossplay --env leduc --opponent naive --presets train --max-presets 1
counterarc crossplay --env welfare_diplomacy --opponent naive --presets triad_3p --max-presets 1 --group-spaces own

counterarc evolve --env leduc --backend local --mode crossplay --opponent naive \
  --presets train --generations 2 --run-id exp_leduc
counterarc evolve --env welfare_diplomacy --backend local --mode psro \
  --presets triad_3p --generations 2 --concurrency 2 --run-id exp_wd
counterarc exploit --env avalon --target gen0 --presets 5p_standard --steps 2
counterarc inspect-archive --run runs/exp_leduc
```

The default `stub` provider is deterministic and is used for offline smoke
tests. Use `--provider gemini|deepseek|openai|lmstudio` for live validation.
Crossplay/evolve/exploit support `--concurrency N`; results are reassembled in
exact input order so offline runs at concurrency 1 and N produce identical
deals.

## Public canonarc API

CounterArc consumes only the public canonarc surface (worlds, timelines,
epistemic, verification, retrieval, extraction, and commitment-detection APIs).
It never accesses private timeline store internals.
