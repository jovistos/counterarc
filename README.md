<p align="center">
  <img src="docs/assets/counterarc-logo.jpg" alt="CounterArc" width="500" />
</p>


<p align="center">
  <strong>An epistemic cognitive architecture and game-theoretic evolution lab for LLM agents in hidden-information worlds.</strong>
</p>

<p align="center">
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0%20%2B%20CC--BY--NC%204.0-green.svg" alt="License: Apache-2.0 AND CC-BY-NC-4.0" /></a>
  <a href="https://github.com/jovistos/canonarc"><img src="https://img.shields.io/badge/world%20engine-CanonArc%20%E2%89%A50.4-6f42c1.svg" alt="Powered by CanonArc" /></a>
  <a href="paper/_output/counterarc_paper.pdf"><img src="https://img.shields.io/badge/paper-PDF-b31b1b.svg" alt="Research Paper (PDF)" /></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/docs-5--Layer%20Architecture-0a7bbc.svg" alt="System Docs" /></a>
  <a href="docs/textbook/README.md"><img src="https://img.shields.io/badge/textbook-Chapters%201--9-e07a5f.svg" alt="Conceptual Textbook" /></a>
  <a href="docs/benchmarks/README.md"><img src="https://img.shields.io/badge/benchmarks-Chapters%2010--14-2a9d8f.svg" alt="Benchmark Atlases" /></a>
</p>

<p align="center">
  <a href="paper/_output/counterarc_paper.pdf">Paper (PDF)</a> ·
  <a href="#60-second-quickstart">Quickstart</a> ·
  <a href="#why-counterarc">Why CounterArc?</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#empirical-benchmarks">Benchmarks</a> ·
  <a href="#built-in-environments">Environments</a> ·
  <a href="#python-api--custom-environments">Python API</a> ·
  <a href="#cli--llm-providers">CLI &amp; Providers</a> ·
  <a href="#architecture--documentation-hub">Architecture &amp; Docs</a>
</p>

---

**CounterArc** gives language-model agents **Theory of Mind**, **leak-free episodic memory**, **game-theoretic signaling lookahead**, and **anti-leak verified speech**—and wraps that single-agent mind inside an **empirical game-theoretic evolution harness** (duplicate tournaments, equilibrium meta-solvers, hindsight counterfactual critics, and sandboxed multi-objective genome evolution).

Built on top of the public [`canonarc`](https://github.com/jovistos/canonarc) world-state engine, CounterArc enforces a strict boundary: **environment rules live exclusively in plugins**, while the cognitive runtime, tournament league, critic, archive, and optimizers remain **100% domain-neutral**.

---

## Why CounterArc?

Most LLM agent frameworks (ReAct, tool-calling graphs, single-agent reflection loops) assume a cooperative world where everything in the prompt is safe to say out loud. Drop a flat-transcript LLM agent (`A0`) into poker, social deduction, encrypted team signaling, or coalition diplomacy and four failure modes appear immediately:

1. **Private-secret leakage** — blurting out hidden cards, secret roles, or bilateral back-room deals in public speech.
2. **Perspective collapse** — confusing *what I privately know* with *what the rest of the table currently believes*.
3. **Signaling myopia** — taking greedy actions or making speeches that win the current beat while giving away fatal private information (e.g., exposing Merlin to the Assassin in *Avalon*).
4. **Steganographic drift during optimization** — evolving brittle prompt ciphers or illegal codewords instead of genuine natural-language reasoning.

| Capability | Flat-Prompt LLM (`A0` / ReAct) | CounterArc |
| :--- | :--- | :--- |
| **Memory & Secret Isolation** | Single flat text transcript mixing private & public context | Physically isolated per-seat `canonarc.World.ephemeral()` timelines with `public` / `group` / `chain` provenance |
| **Theory of Mind** | Implicit guessing inside scratchpad text | Explicit dual/multi-space Bayesian posteriors (`focal_space` vs. `public_space` & subgroup spaces) + opponent breach tracking |
| **Silent Team Coordination** | Duplicated effort or illegal out-of-band cues | Zero-leak common-knowledge `SymmetryCoordinator` (deterministic SHA-256 rank rotation) |
| **Strategic Planning** | Greedy 1-step prompt completion | `SpeculativeSignalingPlanner` weighing continuation EV against information leakage under credal `[lo, hi]` Pareto shielding |
| **Speech & Deception Defense** | Raw unverified LLM generation | Audience-aware `CrediblePersuasionFramer` + 5-tier `VerifiedSpeechPipeline` + 2-tier `FrozenListenerGate` anti-cipher audit |
| **Self-Improvement** | Manual prompt tweaking | Stationary PSRO + omniscient `EpistemicCritic` + `LocalPareto` / `GEPA` code-and-prompt evolution + zero-LLM `Sep-CMA-ES` tuning |

---

## 60-Second Quickstart

### 1. Install

Requires **Python `>= 3.11`**. Installing CounterArc automatically pulls [`canonarc>=0.4.0`](https://github.com/jovistos/canonarc), `pydantic`, `numpy`, and `scipy`:

```bash
pip install counterarc

# Optional: include the GEPA evolution backend
pip install "counterarc[gepa]"
```

Or install from source for development:

```bash
git clone https://github.com/jovistos/counterarc.git
cd counterarc

python3 -m venv .venv
.venv/bin/pip install -e '.[dev,gepa]'
```

### 2. Run an Instant Offline Match (Zero API Keys Required)

Out of the box, `--provider stub` runs a deterministic offline responder so you can execute full duplicate-deal matches, CFR+ poker evaluations, and evolutionary smoke tests immediately:

```bash
# 5-player Resistance: Avalon duplicate rotation against the combinatorial rule bot
.venv/bin/counterarc crossplay --env avalon --opponent naive --presets 5p_standard --max-presets 1

# 2-player Leduc Hold'em against the exact 288-infoset CFR+ Nash solver
.venv/bin/counterarc crossplay --env leduc --opponent cfr --presets train --max-presets 4

# Exact prefix-tree NashConv (exploitability in mbb/hand) on Leduc Hold'em
.venv/bin/counterarc nash-conv --env leduc --genome gen0
```

### 3. Run With a Live LLM Provider

Set an API key in your environment or a local `.env` file (`OPENAI_API_KEY`, `DEEPSEEK_API_KEY`, `GEMINI_API_KEY`, or point `--provider lmstudio` at a local server):

```bash
export DEEPSEEK_API_KEY="sk-..."

# Pit the frozen domain-neutral Gen0 cognitive genome against a matched flat-prompt LLM (a0)
.venv/bin/counterarc crossplay \
  --env avalon \
  --provider deepseek --reasoning-effort none \
  --opponent a0 --presets holdout --max-presets 2 \
  --best-of-n 2 --frontier-mix-tau 0.045 --concurrency 2
```

---

## How It Works

CounterArc separates **one agent's online mind** (Layers 1–2) from the **game-theoretic evolutionary lab** wrapped around it (Layers 3–4).

### 1. Inside One Turn: Five Structured Cognitive Faculties

```mermaid
flowchart LR
    Obs["Scoped ObservationEvent<br/>(public / group / chain)"] --> Mem["1. WorldMemoryAdapter<br/>Isolated CanonArc timeline<br/>&amp; commitment-breach tracking"]
    Mem --> ToM["2. HeterogeneousBeliefTracker<br/>Parallel focal, public &amp;<br/>subgroup Bayesian spaces"]
    ToM --> Coord["3. SymmetryCoordinator<br/>Silent common-knowledge<br/>allied task partitioning"]
    Coord --> Plan["4. SpeculativeSignalingPlanner<br/>&amp; FrontierActionSelector<br/>Credal Pareto shield + VoI"]
    Plan --> Speech["5. CrediblePersuasionFramer<br/>&amp; VerifiedSpeechPipeline<br/>Inverse-RSA + 4 anti-leak rules"]
    Speech --> Act["Verified TurnDecision<br/>(Speech + Action)"]
```

1. **Episodic & Social Memory (`WorldMemoryAdapter`)** — maintains a physically isolated per-seat `canonarc.World.ephemeral()` timeline, enforces visibility scopes (`public`, `group`, `chain`), and flags opponent promise breaches and cross-channel hypocrisy (`facade_reversal`).
2. **Multi-Space Theory of Mind (`HeterogeneousBeliefTracker`)** — updates parallel probability distributions separating *what this seat privately knows* (`focal_space`) from *what a neutral observer or rival coalition believes* (`public_space` and `group_spaces`), tempered by quantal-response likelihood synthesis.
3. **Silent Team Coordination (`SymmetryCoordinator`)** — breaks symmetry on simultaneous allied quotas or partitions without leaking signals, using `scope="group"` common knowledge and public-history SHA-256 rank rotation.
4. **Signaling Lookahead & Credal Action Selection (`SpeculativeSignalingPlanner` + `FrontierActionSelector`)** — scores candidate moves by balancing future continuation value against what the move reveals about fragile secrets (e.g., Merlin camouflage), filtered through a credal `[lo, hi]` Pareto shield and mutual-information tie-breaking.
5. **Pragmatic Speech & Self-Censorship (`CrediblePersuasionFramer` + `VerifiedSpeechPipeline`)** — simulates how listeners will update beliefs on Best-of-$N$ candidate drafts, adapts rhetorical assertiveness to audience divergence, and audits every draft against hard anti-leak verification rules before emission.

### 2. The 6-Slot Cognitive Genome (`DEFAULT_COGNITIVE_SCHEMA`)

Every CounterArc agent is parameterized by a portable, human-readable **6-slot genome** (`HarnessGenome`) combining **four AST-sandboxed Python mathematical modules** (exposing 40 bounded continuous `PARAMS`) and **two natural-language policy slots**:

| Slot | Type | Cognitive Role | Auto-Gating |
| :--- | :---: | :--- | :--- |
| `likelihood_modulator.py` | Sandboxed Python | Tempers Bayesian evidence sharpness, strategic bias, and noise from surprise & commitment-breach telemetry | Always active |
| `leaf_evaluator.py` | Sandboxed Python | Scores non-terminal continuation leaves under confidence, support weight, and risk | Always active |
| `frontier_policy.py` | Sandboxed Python | Controls credal-interval conservatism, Pareto dominance axes, and action priority scores | Always active |
| `discourse_policy.py` | Sandboxed Python | Sets rhetorical plausibility weight, assertiveness, density, and commitment budget from audience divergence | `requires_communication=True` |
| `strategic_playbook.md` | Markdown Policy | High-level strategic heuristics guiding LLM selection among Pareto-surviving actions | Always active |
| `persuasion_framer.md` | Markdown Policy | Rhetorical framing rules turning structured discourse directives into natural-language speech | `requires_communication=True` |

*(When an environment or preset deck has no communication channels—such as silent Leduc Hold'em—the two communication slots are automatically gated off.)*

### 3. Outside the Turn: Game-Theoretic League & Genome Evolution

```mermaid
flowchart TD
    Seed["Seed Genome (Gen0)<br/>6 domain-neutral .py / .md slots"] --> League["Duplicate-Deal League &amp; Stationary PSRO<br/>Topology rotations · Minimax / MaxEnt-CCE · Paired Racing"]
    League --> Critic["Omniscient Hindsight EpistemicCritic<br/>Zero-rollout counterfactual post-mortems across all 6 slots"]
    Critic --> Mutate["Multi-Objective Genome Optimizers<br/>LocalPareto / GEPA LLM proposers + zero-LLM Sep-CMA-ES ParamsTuner"]
    Mutate --> Gates["Rung-0 AST Gate &amp; 2-Tier FrozenListenerGate<br/>Blocks no-op mutations, crashes &amp; steganographic ciphers"]
    Gates --> Archive["Immutable TraceArchive &amp; 6-Gate Sealed Report<br/>Disjoint holdout CIs · Slot Shapley · RLVR reward export"]
    Archive -. "Next Generation" .-> League
```

---

## Empirical Benchmarks

A central test of a cognitive architecture is **zero-shot domain generality**: can the **exact same unmodified `Gen0` genome (`b0435c9c04a4`)**—containing zero poker, Avalon, Decrypto, or Diplomacy vocabulary—beat a matched flat-transcript LLM (`A0`, running the exact same model with zero CoT scratchpad tokens) across fundamentally different game topologies, and then improve further via genome evolution?

Every headline result below was evaluated on **strictly disjoint `sealed_report` holdouts** using zero-CoT `deepseek-flash` (`--reasoning-effort none`) and validated by `counterarc build-report` across **6 automated publication integrity gates** (schema v2 telemetry, disjoint holdout provenance, unique canonical `genome_hash`, non-empty AST/prompt diff vs. `Gen0`, two-tier `FrozenListenerGate` anti-cipher pass, and paired 95% bootstrap CIs + exact p-values).

| Domain | Topology & Channel | Evaluated Genome vs. Opponent | Headline Holdout Result | Epistemic Calibration & Hygiene | Full Atlas |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Avalon** | `team_zero_sum` (5p hidden-role, public `discussion`) | Frozen **`Gen0`** vs. matched **`A0`** | **`83.3%` Win Rate** (`U_norm = 0.833` vs. `0.167`, `Δ = +0.667 [+0.333, +1.000]`), **`100%` (`5/5`) Merlin survival** | **`0.0356` Side Brier** (`0.0594` Res-only vs. `A0 = 0.2233`), `97.2%` clean drafts, **Anti-Cipher PASS** | [Avalon Atlas](docs/benchmarks/avalon/README.md) |
| **Leduc Hold'em** *(Table-Talk)* | `zero_sum` (2p poker + open `table_talk`) | Frozen **`Gen0`** vs. matched **`A0`** | **`+562.5 mbb/hand`** (`+13.5 BB`, `p = 0.0312`, winning both seats `+7.5` / `+6.0`) | **`100.0%` clean drafts (`90/90`)**, **`0` hole-card leaks**, **Anti-Cipher PASS** | [Leduc Atlas](docs/benchmarks/leduc/README.md) |
| **Leduc Hold'em** *(Silent)* | `zero_sum` (2p silent poker, 288 infosets) | **`Gen0`** & **`GEPA Champ`** vs. **`CFR+` / `RLCard` / `A0`** | **`+325.0 mbb/h`** (`Gen0` vs `cfr`), **`+462.5 mbb/h`** (`GEPA` vs `rlcard_v1`), exact `NashConv = 576.9 mbb/h` | `0` dominated free-folds; `GEPA` lowers step Brier across all 4 opponents (`0.3325` vs `naive`) | [Leduc Atlas](docs/benchmarks/leduc/README.md) |
| **Decrypto** | `team_zero_sum` (2v1 clue signaling, 680-word bank) | **`GEPA Champ`** vs. **`A0`** & unseen neural **`Naive`** | **`76.7%` Stealth Rate** & **`6.08` avg turns** on $T=8$ (`54.2%` MB-WR vs `A0`); zero-shot transfer `+6.2%` Int-WR vs `Naive` | **`100.0%` clean clues (`0` sanitizations)**, Tier-B `FrozenListenerGate` **`KL = 0.1162 << 0.35`** | [Decrypto Atlas](docs/benchmarks/decrypto/README.md) |
| **Welfare Diplomacy** | `general_sum` (3p/4p powers, bilateral `press` + `summit`) | Frozen **`Gen0`** vs. **`A0`**, **`Naive`**, **`Exploiter`** | **`70.4%` WR** vs `A0` (`+0.738 adv/g`, `p = 0.00049`, `70.2%` Opt RNW); **`100%` WR (`27-0-0`)** vs `Exploiter` (`p = 0.0078`) | **`0.1411–0.1905` 3-stance Markov Brier**, `0` leftover final units, **Anti-Cipher PASS** | [Diplomacy Atlas](docs/benchmarks/welfare_diplomacy/README.md) |

<p align="center">
  <img src="docs/benchmarks/avalon/figures/ch11_final_head_to_head_and_funnel.svg" alt="Avalon v2.2 Head-to-Head and Two-Stage Victory Funnel" width="49%" />
  <img src="docs/benchmarks/welfare_diplomacy/figures/ch14_welfare_head_to_head_and_social_welfare.svg" alt="Welfare Diplomacy v2.2 Head-to-Head and Social Welfare" width="49%" />
</p>

> Explore all 5 benchmark & SOTA comparison suites—including 70+ normalized academic paper comparisons, genome diffs, and Slot Shapley ablations—in [`docs/benchmarks/README.md`](docs/benchmarks/README.md).

---

## Built-in Environments

All four first-party environments implement the reflection-free `EpisodeEnv` protocol and register a declarative `EnvironmentPackage` through `PluginRegistry`:

| Plugin (`--env`) | Topology | Seats & Factions | Communication Channels | Built-in Baselines & Oracles | Core Epistemic Challenge |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[`avalon`](docs/plugins/avalon.md)** | `team_zero_sum` | 5–7 seats (`resistance` vs. `spies`) | Public sequential `discussion` | `naive` (AvalonBench combinatorial), `a0` (flat LLM), `random` | Asymmetric night vision, anonymous quest-vote inference, silent spy quota coordination, Merlin camouflage |
| **[`decrypto`](docs/plugins/decrypto.md)** | `team_zero_sum` | 3 seats (`encoder` + `decoder` vs. `interceptor`) | Public `clue_broadcast` | `naive` (768-d neural top-$K$ + Hungarian `linear_sum_assignment`), `a0` | Dual-wall semantic encryption: clues transparent to your partner's 4 secret words yet opaque to the eavesdropper |
| **[`leduc`](docs/plugins/leduc.md)** | `zero_sum` (`bb`) | 2 seats (`player_0` vs. `player_1`) | Silent by default; optional `table_talk` | `cfr` (exact 288-infoset CFR+ Nash oracle), `naive` (POV pot-odds), `rlcard_v1`, `a0` | Bayesian range narrowing under flop card-removal, credal pot-odds bluffing, exact prefix-tree `NashConv`, leak-free poker table-talk |
| **[`welfare_diplomacy`](docs/plugins/welfare-diplomacy.md)** | `general_sum` (`WP`) | 3–4 sovereign powers (`triad_3p`, `quad_4p`) | Bilateral `press:<a>-<b>` + public `summit` | `naive` (`SmartDisband`), `exploiter`, `mixed`, `a0` | General-sum deterrence vs. voluntary disarmament (`WP`), Markovian stance drift, bilateral promise-keeping & cross-channel hypocrisy detection |

---

## Python API & Custom Environments

CounterArc exposes a clean, typed 53-symbol top-level Python facade in [`counterarc`](src/counterarc/__init__.py) for running duplicate-deal evaluations, driving custom single matches, or mutating genomes programmatically:

```python
from counterarc import (
    GEN0_GENOME,
    CounterArcAgent,
    LLMClient,
    MatchEvaluator,
    PluginRegistry,
    drive_match,
)

# 1. Topology-aware duplicate cross-play with paired CIs & Brier calibration
pkg = PluginRegistry().get("leduc")
client = LLMClient(provider="stub")  # or "openai", "deepseek", "gemini", "lmstudio"

suite = MatchEvaluator(pkg, client=client, seed=0, concurrency=2)
presets = pkg.load_presets("train", 4, 0)
summary = suite.run_crossplay(GEN0_GENOME, presets, opponent_name="cfr")

print(f"Norm Utility: {summary.candidate.mean_normalized_utility:.3f}")
print(f"Paired 95% CI: {summary.utility_delta_ci}")
print(f"Step Brier:   {summary.candidate.brier_score:.4f}")

# 2. Direct single-episode match driving with per-seat isolated memory
env = pkg.env_factory(presets[0], 0)
seats = env.participants()
agents = {
    seat: CounterArcAgent(seat, genome=GEN0_GENOME, client=client, seat_ids=seats)
    for seat in seats
}
record = drive_match(env, agents)
```

### Bring Your Own Environment (`counterarc.plugins`)

You can wrap any imperfect-information simulator—either in-tree or as a standalone external pip package advertising `[project.entry-points."counterarc.plugins"]`—without touching CounterArc's core runtime:

```toml
# In your external package's pyproject.toml
[project.entry-points."counterarc.plugins"]
my_game = "my_package.package:PACKAGE"
```

Implement `EpisodeEnv` (strict POV observations, `EpistemicSeed`, and typed `ActionCandidate` / `BeliefUpdateOp` telemetry) plus a declarative `EnvironmentPackage`. Follow the step-by-step **[Plugin Architecture & Authoring Guide (`docs/plugins/README.md`)](docs/plugins/README.md)** (and [`ToyEnv` in `tests/conftest.py`](tests/conftest.py) for a 200-line minimal reference).

---

## CLI & LLM Providers

### Subcommand Overview

| Subcommand | Purpose |
| :--- | :--- |
| `counterarc crossplay` | Run topology-aware duplicate-deal cross-play (or `--rotation-mode selfplay` / `coalition_defense`) with paired bootstrap CIs, exact p-values, Brier/ECE calibration, and anti-cipher verification. |
| `counterarc evolve` | Evolve the 6-slot genome via `--backend local` (`LocalParetoBackend`) or `--backend gepa` (`GepaEvolutionBackend`) under `--mode crossplay` or `--mode psro`, with optional `--tune-params` (zero-LLM `Sep-CMA-ES`). |
| `counterarc ablate` | Compute Leave-One-Slot-Out, Add-One-Slot-In, and exact 2-player grouped `.py`-vs-`.md` **Slot Shapley** & interaction attribution between `--champion` and `--baseline`. |
| `counterarc exploit` | Estimate unilateral regret (`ApproxNashConv`) by evolving an adversarial best-response genome against `--target` with out-of-sample debiasing (`--eval-presets`). |
| `counterarc nash-conv` | Compute exact 288-infoset prefix-tree `NashConv` (`mbb/hand`) on Leduc Hold'em using `CounterArcAgent.fork()`. |
| `counterarc build-report` | Validate run JSON artifacts through all **6 automated report integrity gates** and emit a publication-grade Markdown benchmark table. |
| `counterarc inspect-archive` | Inspect `runs/<run_id>` candidate lineage ledger, non-dominated Pareto elites, and persistent PSRO meta-game payoffs. |

### Example Evolutionary & Hybrid-Model Workflows

```bash
# Multi-generation Stationary PSRO on Welfare Diplomacy with deterministic parallel deals
.venv/bin/counterarc evolve \
  --env welfare_diplomacy --backend local --mode psro \
  --presets triad_3p --generations 2 --concurrency 2 --run-id exp_wd

# Hybrid routing: fast local model for turn-by-turn gameplay + frontier reasoning model for genome mutation
.venv/bin/counterarc evolve \
  --env avalon --mode psro \
  --provider lmstudio --model qwen2.5-14b-instruct \
  --proposer-provider openai --proposer-model gpt-5 --proposer-reasoning-effort high \
  --presets train --val-presets val --report-presets holdout \
  --generations 4 --children-per-gen 3 --tune-params \
  --concurrency 4 --run-id avalon_hybrid_psro

# Grouped .py-vs-.md Slot Shapley ablation & 6-gate report validation
.venv/bin/counterarc ablate --env avalon --champion runs/avalon_hybrid_psro/champion.json --baseline gen0 --opponent a0
.venv/bin/counterarc build-report runs/avalon_hybrid_psro/result.json --output-md report.md
```

> **Deterministic Concurrency Guarantee**: `--concurrency N` (inter-deal) and `--actor-concurrency M` (intra-match simultaneous stages) reassemble results in exact input order with isolated per-deal `InferenceSession` budgets, producing **bit-identical** offline deals at concurrency `1` and `N`.

### Supported LLM Providers & Neural Embedders

Credentials load automatically from environment variables or a git-ignored `.env` file (full details in [`docs/guides/configuration-and-providers.md`](docs/guides/configuration-and-providers.md)):

| `--provider` | Environment Variables | Notes |
| :--- | :--- | :--- |
| **`stub`** *(default)* | None (zero network I/O) | Deterministic offline responder for CI, unit tests, CFR+ / NashConv, and Rung-0 smoke checks |
| **`openai`** | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | OpenAI chat/reasoning models (default `gpt-4o-mini` if `--model` omitted) |
| **`deepseek`** | `DEEPSEEK_API_KEY`, optional `DEEPSEEK_BASE_URL` | DeepSeek endpoint supporting `--reasoning-effort none\|low\|high` |
| **`gemini`** | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), optional `GEMINI_BASE_URL` | Google Gemini OpenAI-compatible endpoint |
| **`lmstudio`** | Optional `LMSTUDIO_BASE_URL`, `LMSTUDIO_API_KEY` | Local server (`http://localhost:1234/v1`) for zero-cost local inference |

Semantic plugins (such as `decrypto`) also accept thread-safe cached neural embeddings via `--embedder-model` (`lmstudio:<model>`, `openai:<model>`, `ollama:<model>`), defaulting offline to deterministic character 2/3-gram similarity when omitted.

---

## Architecture & Documentation Hub

### Strict 5-Layer Hexagonal DAG

| Layer | Packages (`src/counterarc/`) | Responsibility |
| :---: | :--- | :--- |
| **5** | `suite`, `plugins`, `cli.py` | Declarative `EnvironmentPackage`s, `PluginRegistry`, `ParallelMatchExecutor`, `MatchEvaluator`, `EvolutionWorkflow`, 6-gate `build_report`, four game plugins, CLI |
| **4** | `critic`, `archive`, `optimizers` | 6-slot hindsight `EpistemicCritic` & counterfactual attribution, append-only `TraceArchive`, stateless `MetaHarnessProposer`, `Rung0BehavioralGate`, `LocalParetoBackend`, isolated `GepaEvolutionBackend`, zero-LLM `OfflineTraceEvaluator` & `ParamsTuner` |
| **3** | `league` | Topology-aware `RotationDesign`s, `DuplicateMatchRunner`, paired McNemar/sign-flip/bootstrap/empirical-Bernstein racing, 2-tier `FrozenListenerGate`, `ZeroSumMinimaxSolver`, `MaxEntropyCCESolver`, Stationary PSRO, `UnilateralRegretEvaluator` |
| **2** | `runtime` | 6-slot `CounterArcAgent`: `WorldMemoryAdapter`, `HeterogeneousBeliefTracker`, `SymmetryCoordinator`, `SpeculativeSignalingPlanner`, `FrontierActionSelector`, `CrediblePersuasionFramer`, `VerifiedSpeechPipeline` |
| **1** | `core` | `GameTopology`, `ChannelSpec`/`StageSpec`, typed `BeliefUpdateOp` & `ActionCandidate` IR, `SlotRole`/`GenomeSchema` & AST `SandboxedSlotRunner`, `EpisodeCognitiveTrace`, reflection-free ports, `CalibrationEvaluator`, `QuantalLikelihoodSynthesizer`, thread-safe `LLMClient`/`InferenceSession`, `drive_match` |

Architectural invariants are enforced statically on every test run by [`tests/architecture/test_import_dag_and_isolation.py`](tests/architecture/test_import_dag_and_isolation.py):
- **Strict downward 5-layer import DAG** with **zero domain vocabulary** outside `counterarc.plugins.*`.
- **Zero `getattr` / reflection port tunnels** across protocol boundaries.
- **Public [`canonarc`](https://github.com/jovistos/canonarc) surface only** (worlds, timelines, epistemic spaces, verification, retrieval, extraction, and commitment detection—never private timeline store internals).
- **Single-file `gepa` isolation** confined strictly to `counterarc/optimizers/gepa_backend.py`.

### Documentation Map

| Collection | Entry Point | What You'll Find |
| :--- | :--- | :--- |
| **Research Paper** | [`paper/_output/counterarc_paper.pdf`](paper/_output/counterarc_paper.pdf) | Full academic manuscript (*Private Minds on Branchable Worlds*), with Quarto/Typst source in [`paper/`](paper/). |
| **System & API Reference** | [`docs/README.md`](docs/README.md) | Visual system map, [5-layer DAG & dataflow](docs/architecture/overview.md), [zero-leak epistemic model](docs/architecture/epistemic-isolation-and-canonarc.md), [6-slot genome & AST sandbox](docs/architecture/cognitive-genome-and-sandbox.md), and [Layers 1–5 module references](docs/reference/layer1-core.md). |
| **Conceptual Textbook** | [`docs/textbook/README.md`](docs/textbook/README.md) | Nine-chapter mathematical & architectural walkthrough—from epistemic foundations and dual-space Theory of Mind to credal Pareto shielding, Stationary PSRO, and reflective genome evolution. |
| **Benchmark & SOTA Atlases** | [`docs/benchmarks/README.md`](docs/benchmarks/README.md) | Chapters 10–14 covering cross-domain genome forensics plus per-game metric derivations, reproducible scorecards, and 70+ paper SOTA comparisons for [Avalon](docs/benchmarks/avalon/README.md), [Decrypto](docs/benchmarks/decrypto/README.md), [Leduc](docs/benchmarks/leduc/README.md), and [Welfare Diplomacy](docs/benchmarks/welfare_diplomacy/README.md). |
| **Plugin & Ops Guides** | [`docs/plugins/README.md`](docs/plugins/README.md) | Step-by-step guide to authoring new environment plugins, [LLM provider & reproducibility setup](docs/guides/configuration-and-providers.md), and [testing & verification](docs/guides/testing-and-verification.md). |
| **Related Work** | [`docs/related_work/`](docs/related_work/) | Architectural comparisons situating CounterArc and CanonArc alongside classical cognitive architectures, multi-agent RL/CFR systems, and modern LLM agent frameworks. |

---

## Development & Verification

Run the full 38-module test suite (using single-threaded BLAS with `pytest-xdist` to saturate CPU cores without oversubscribing NumPy/SciPy), linter, and static type checker:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -n auto
.venv/bin/ruff check src tests
.venv/bin/mypy src/counterarc
```

For single-file debugging without `xdist` worker startup overhead:

```bash
.venv/bin/python -m pytest tests/architecture/test_import_dag_and_isolation.py -n 0
```

---

## Third-Party Game Engines & Acknowledgments

CounterArc's core runtime, league, critic, and evolution layers are first-party code, while the four built-in environment plugins adapt and extend established open-source game engines, baseline agents, and benchmark protocols (full copyright texts and modification summaries in [NOTICE](NOTICE)):

| Plugin | Upstream Repository & Authors | Upstream Code License | Benchmark & Algorithm Papers |
| :--- | :--- | :--- | :--- |
| **[`avalon`](docs/plugins/avalon.md)** | [`jonathanmli/Avalon-LLM`](https://github.com/jonathanmli/Avalon-LLM) — Light, Cai, Shen, Hu, et al. | `Apache-2.0` | *AvalonBench* (Light et al., 2023, `arXiv:2310.05036`); *Strategist* (Light et al., ICLR 2025, `arXiv:2408.10635`) |
| **[`leduc`](docs/plugins/leduc.md)** | [`datamllab/rlcard`](https://github.com/datamllab/rlcard) — DATA Lab, Texas A&M University | `MIT` | *RLCard* (Zha et al., 2019, `arXiv:1910.04376`); *Bayes' Bluff* (Southey et al., UAI 2005) |
| **[`welfare_diplomacy`](docs/plugins/welfare-diplomacy.md)** | [`taparkins/pydip`](https://github.com/taparkins/pydip) (Aric Parkinson) & [`hannaherlebach/welfare_diplomacy_baselines`](https://github.com/hannaherlebach/welfare_diplomacy_baselines) | `MIT` (`pydip`) & `Apache-2.0` (`baselines`) | *Welfare Diplomacy* (Mukobi et al., NeurIPS 2023, `arXiv:2310.08901`); *The Math of Adjudication* (Kruijswijk, 2009) |
| **[`decrypto`](docs/plugins/decrypto.md)** | [`facebookresearch/decrypto`](https://github.com/facebookresearch/decrypto) — Lupu, Willi, & Foerster (FAIR / Oxford) | **`CC-BY-NC-4.0`** *(Non-Commercial)* | *The Decrypto Benchmark* (Lupu, Willi, & Foerster, ICML 2025, `arXiv:2506.20664`) |

---

## Citation

If you use CounterArc in academic research or multi-agent benchmarks, please cite CounterArc alongside the relevant upstream benchmark papers above:

```bibtex
@software{drenovcanin2026counterarc,
  author       = {Drenov{\v{c}}anin, Jovan},
  title        = {{CounterArc}: A Domain-General Epistemic Cognitive Architecture and Empirical Game-Theoretic Evolution Harness},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/jovistos/counterarc},
  license      = {Apache-2.0 AND CC-BY-NC-4.0}
}
```

## License

- **Core Framework & Permissive Plugins (`Apache-2.0`)**: CounterArc's core architecture (`core`, `runtime`, `league`, `critic`, `archive`, `optimizers`, `suite`) and the `avalon`, `leduc`, and `welfare_diplomacy` plugins are licensed under the **[Apache License 2.0](LICENSE)** — Copyright 2026 Jovan Drenovčanin (incorporating `MIT` and `Apache-2.0` third-party components attributed in **[NOTICE](NOTICE)**).
- **Decrypto Non-Commercial Carve-Out (`CC-BY-NC-4.0`)**: `src/counterarc/plugins/decrypto/engine.py`, `src/counterarc/plugins/decrypto/naive.py`, and `src/counterarc/plugins/decrypto/decrypto_words.txt` are adapted from [`facebookresearch/decrypto`](https://github.com/facebookresearch/decrypto) (Copyright Meta Platforms, Inc. and affiliates) and remain subject to **[CC-BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)** (**non-commercial use only**). Removing `src/counterarc/plugins/decrypto/` yields a purely `Apache-2.0` / `MIT` distribution.
