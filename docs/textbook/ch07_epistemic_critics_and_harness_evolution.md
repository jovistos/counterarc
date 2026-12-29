# Chapter 7: Epistemic Post-Mortems, Zero-Token Optimization, and Reflective Harness Evolution

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Trace** how `EpistemicCritic` (`critic/postmortem.py`) fuses **zero-rollout hindsight omniscient counterfactual attribution** (an exact 4-branch decision tree over `belief_eval_specs` and frontier telemetry) with **filtered dual gap-trajectory replay**, online `EpisodeCognitiveTrace` records, and plugin `DiagnosticRule`s to route every failure deterministically to a single slot of the six-slot genome.
> 2. **Eliminate** syntactic, cosmetic, duplicate, and dead-branch mutations at **zero LLM token cost** using `Rung0BehavioralGate` (`archive/rung0_gate.py`), AST/Markdown canonical hashing (`canonical_genome_hash`), harvested `payload_bank.json` replays, and `MetaHarnessProposer` retry feedback (`archive/proposer.py`).
> 3. **Formulate** **Deb feasibility-first Pareto dominance** across all six hard legality/hygiene constraints (`optimizers/protocol.py`), **UCB + NSGA-II crowding-distance parent selection**, slot-wise crossover, and regret-weighted mutation masks in `LocalParetoBackend` (`optimizers/local_pareto.py`) alongside `.py`/`.md`-interleaved isolated `GepaEvolutionBackend` (`optimizers/gepa_backend.py`).
> 4. **Accelerate** continuous parameter search at **zero live-match LLM cost** by pairing `OfflineTraceEvaluator` (`optimizers/offline_ope.py` — exact Bayesian half-Brier replay, leaf Q-ranking concordance, and credal-shield prune penalties) with stratified **Latin-Hypercube Sampling + Separable CMA-ES** (`ParamsTuner` in `optimizers/params_tuner.py`).
> 5. **Attribute and audit** evolved gains rigorously via declarative `EnvironmentPackage`/`PluginRegistry` orchestration, **grouped `.py`-vs-`.md` Slot Shapley values** (`counterarc ablate`), dense per-step RLVR export (`critic/rlvr_export.py`), and all **six hard publication integrity gates** enforced by `counterarc build-report` (`suite/report.py`).

*In Chapter 5, we confined evolvable cognition to a declarative six-slot `HarnessGenome` with frozen `PARAMS`/`PARAM_BOUNDS` contracts and a three-layer persistent `forkserver` sandbox; in Chapter 6, we built a topology-dispatched rotation runner, sequential paired racing, stationary Minimax/CCE meta-game league, and two-tier anti-cipher gate. Now we close Part II by answering the central learning and scientific-integrity questions of the entire book: **once a tournament batch finishes, how does CounterArc pinpoint WHY a genome lost without noisy scalar gradients, screen out cosmetic and dead-branch mutations before spending a single match token, tune continuous numerical parameters purely offline, evolve Deb-feasible Pareto frontiers, decompose improvements between symbolic `.py` math and `.md` natural-language playbooks, and guarantee that every published benchmark table passes six hard reproducibility gates?***

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
>
> Closing the self-improvement loop safely requires solving five linked engineering problems in sequence:
> 1. **Deterministic 6-Slot Credit Assignment (Sections 7.1–7.2)**: *When an agent loses a 25-step imperfect-information match, how do we isolate the exact turn—and the exact cognitive module among six slots—that caused defeat, without running expensive counterfactual LLM rollouts?*
> 2. **Zero-Token Behavioral Screening & Archive Memory (Section 7.3)**: *How do we stop an LLM proposer from wasting thousands of match tokens on docstrings, `# Reflection` comments, duplicate proposals, or dead `if` branches that never change a single output on real game states?*
> 3. **Feasibility-First Multi-Objective Evolution (Section 7.4)**: *How do we evolve a diverse Pareto frontier of tactics while guaranteeing that a high-win-rate cipher cheater or fallback-spamming mutant can never dominate a clean, legal genome?*
> 4. **Zero-LLM Offline Policy Evaluation & Continuous `PARAMS` Tuning (Section 7.5)**: *Why burn live LLM calls nudging floating-point constants by $`\pm 0.05`$ when harvested match payloads let us replay `.py` slots across hundreds of Latin-Hypercube and Sep-CMA-ES parameter vectors in milliseconds?*
> 5. **Causal Attribution & Gated Benchmark Publication (Section 7.6)**: *Once a champion emerges, how much of its gain came from `.py` symbolic math versus `.md` prompt strategy—and how do we block cherry-picked splits, no-op diffs, or missing confidence intervals from ever entering a published table?*

---

## 7.1 Learning Without Gradient Updates: The Reflective Harness Evolution Funnel

### 7.1.1 Why Scalar Episodic RL and Monolithic Prompt Rewriting Both Fail

Imagine watching a candidate genome lose a tense 25-step game of *The Resistance: Avalon*, *Decrypto*, *Leduc Hold'em*, or *Welfare Mini-Diplomacy*. Up through Step 17, the agent tracked beliefs sharply (`brier = 0.08`), maintained an unpierced public cover, and kept winning actions on its Pareto frontier. Then, on Step 18, a single failure occurred—perhaps `frontier_policy.py` set `credal_conservatism` slightly too aggressively and pruned the winning team proposal off the frontier, or perhaps `frontier_policy.py` kept the winning proposal alive and `strategic_playbook.md` talked itself into picking the second-best survivor instead. At Step 25, the episode terminates with normalized utility $`U = 0.0`$.

How do standard learning paradigms react to that $U = 0.0$ outcome?

1. **Scalar Episodic Reinforcement Learning (Credit Smearing)**:
   Policy-gradient methods such as REINFORCE or episodic GRPO without step-level attribution broadcast a negative advantage across *every token of every turn* in the 25-step trajectory. Healthy Bayesian modulation at Step 4, clean zero-leak persuasion at Step 9, and accurate leaf valuation at Step 14 all receive negative gradient pressure simply because they happened to occur in the same match as a Step-18 frontier blunder. Across asymmetric, high-variance imperfect-information deals, thousands of rollouts are consumed just to average out noise across turns that were never broken.
2. **Monolithic Transcript-Dump Prompt Optimization (Cognitive Overload & Thrashing)**:
   At the opposite extreme, naive "reflective prompt optimizers" concatenate a 400-line raw match transcript into an LLM meta-prompt (*"Here is the game you lost and all your code/prompts; rewrite yourself so you win next time"*). Faced with unstructured logs and unrestricted edit scope, LLMs exhibit three destructive pathologies:
   - **Misrouted Module Thrashing**: Unable to tell whether an action was *pruned before LLM selection* or *rejected during LLM selection*, the proposer rewrites `strategic_playbook.md` to "always propose Team B"—which accomplishes nothing because `frontier_policy.py` is still pruning Team B upstream, while simultaneously destabilizing Playbook rules that worked on other deals!
   - **Cosmetic & Dead-Branch No-Ops**: To satisfy the instruction to "return an improved program," the LLM reformats docstrings, appends `<!-- Reflection: be more careful in round 4 -->`, or adds an unreachable guard like `if step > 999:`—burning an entire 48-match tournament budget re-evaluating behaviorally identical code.
   - **Constraint Collapse**: Optimizing scalar win rate alone rewards mutants that squeeze extra wins by leaking steganographic formatting cues or triggering emergency speech fallbacks $`35\%`$ of the time.

#### Anti-Pattern Contrast: Monolithic Transcript Rewriting vs. Slot-Routed Zero-Waste Evolution

```python
# ANTI-PATTERN: Unstructured transcript dump + unscreened full-genome evaluation.
# 1. Dumps 400 lines of raw logs across all 6 modules at once -> misrouted edits.
# 2. Spends 48 live LLM matches even when the mutant only changed comments or a dead branch!
# 3. Promotes a scalar win-rate leader even if fallback speech hit 35% or Tier-B KL spiked.
def naive_reflective_step(parent_genome, raw_match_logs, llm, run_full_tournament):
    prompt = f"You lost:\n{raw_match_logs}\nRewrite any files:\n{parent_genome.slots}"
    mutated = parent_genome.with_slots(llm.generate_json(prompt))
    score = run_full_tournament(mutated)  # <-- Burns 50,000+ tokens on potential no-ops!
    return mutated if score > run_full_tournament(parent_genome) else parent_genome
```

### 7.1.2 CounterArc's Five-Stage Zero-Waste Evolution Funnel

CounterArc replaces unstructured transcript dumps and scalar reward smearing with a **five-stage Reflective Harness Evolution funnel** where every candidate hypothesis is causally targeted, zero-token screened, offline-tuned, sequentially raced, and feasibility-gated before it can claim a seat on the Pareto frontier:

1. **Stage 1 — Online Cognitive Trace & Payload Harvesting (`runtime/trace.py` + `suite/harness.py`)**:
   During every match, `CounterArcAgent` compiles a structured, per-seat **`EpisodeCognitiveTrace`** (zero log-string scraping!). Each trace records:
   - `speech_turns`: every `SpeechTurnTrace` with its computed `discourse_posture`, private scratchpad `private_plan`, commitment count, `sanitized`/`is_fallback` flags, and every preflight verification attempt (`PreflightAttemptTrace` preserving failing `draft_text`, `VerificationScorecard`, and `sanitized_to`).
   - `planner_turns`: every `PlannerTurnTrace` with `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `selected_action_id`, `used_llm`, `private_plan`, `action_distribution`, full `candidate_summaries` (carrying domain-general **`belief_eval_specs`**), and up to 16 raw non-terminal `leaf_payloads` per turn.
   - `modulation_records` (up to 64 focal belief-update payloads), `self_contradictions`, `observed_opponent_breaches`, `calibration_points` (`CalibrationPoint` Brier and log-loss), and `slot_errors`.
   After each batch, `BenchmarkSuite._batch_from_deals` pairs these records with omniscient `ground_truth_labels` and realized deal utilities, appending them into **`TraceArchive/payload_bank.json`** (with a rolling cap of **256** records per `.py` slot).
2. **Stage 2 — Hindsight Omniscient Counterfactual & Dual Gap-Trajectory Critique (`critic/postmortem.py`)**:
   `EpistemicCritic.critique_episode` evaluates every multi-candidate planner turn under omniscient ground truth $`w^{\ast}`$ at **zero rollout cost** alongside filtered CanonArc omniscient-vs-public and focal-vs-public gap trajectories, routing each diagnosed failure to its **single responsible genome slot** as a severity-ranked `ReflectiveCase`.
3. **Stage 3 — Zero-Token Behavioral Screening & Offline Continuous Tuning (`archive/rung0_gate.py`, `optimizers/offline_ope.py`, `optimizers/params_tuner.py`)**:
   `Rung0BehavioralGate` rejects AST-identical Python edits, comment-only Markdown edits, archive duplicates, and payload-inert Python branches in milliseconds inside `SandboxedSlotRunner`. Meanwhile, `ParamsTuner` optimizes frozen `PARAMS` vectors via Latin-Hypercube Sampling + Separable CMA-ES against `OfflineTraceEvaluator` at zero LLM token cost.
4. **Stage 4 — Sequential Paired Racing & Deb Feasibility-First Evolution (`optimizers/local_pareto.py`, `optimizers/gepa_backend.py`)**:
   Surviving children race their parent on incremental paired deal prefixes `(4, 8, 16)` (Chapter 6.1.3) before full batch evaluation, and enter the archive under **Deb's lexicographic feasibility-first Pareto dominance**, UCB + NSGA-II crowding parent selection, crossover, and regret-weighted mutation masks.
5. **Stage 5 — Causal Slot Shapley Attribution & 6-Gate Publication (`suite/harness.py`, `suite/report.py`)**:
   Once an optimization run finishes, `counterarc evolve --report-presets ...` evaluates the champion on a locked `sealed_report` split (including Tier-B anti-cipher probing and paired confidence intervals against `GEN0`), `counterarc ablate` decomposes utility gains across `.py` and `.md` slot coalitions, and `counterarc build-report` enforces six hard integrity gates before rendering publication tables.

```mermaid
flowchart TB
    Trace["Match Worlds + EpisodeCognitiveTrace (belief_eval_specs, leaf_payloads, modulation_records)"] --> Critic["EpistemicCritic (4-Branch Hindsight Counterfactuals + Filtered Dual Gap Trajectories)"]
    Trace --> Bank["TraceArchive / payload_bank.json (Rolling 256-Record Bank per .py Slot)"]
    Critic --> Prop["MetaHarnessProposer (Read-Only Archive Budget + Sandbox Retry Feedback)"]
    Bank --> OPE["OfflineTraceEvaluator (Zero-LLM Half-Brier, Q-Concordance, Shield Prune)"]
    OPE --> Tuner["ParamsTuner (Stratified LHS + Pure-NumPy Separable CMA-ES)"]
    Prop --> R0["Rung0BehavioralGate (Canonical AST/MD Hash + Banked Payload Diff Check)"]
    Tuner --> R0
    R0 --> Race["Sequential Paired Racing (Prefixes 4, 8, 16 + 11-Tuple Deal Cache)"]
    Race --> Pareto["Deb Feasibility-First EvolutionBackend (UCB + Crowding LocalPareto / Interleaved GEPA)"]
    Pareto --> Audit["Sealed Report + Tier-B KL Gate + Grouped Slot Shapley + 6-Gate build-report"]
```

---

## 7.2 Hindsight Omniscient Counterfactuals and Filtered Dual Gap Trajectories

### 7.2.1 Hindsight Omniscient Counterfactual Attribution (`_hindsight_counterfactual_cases`)

#### Why Gap Trajectories Alone Miss Ordinary Tactical Blunders

Epistemic gap trajectories (tracking when secrets leak, covers close, or beliefs go stale) are indispensable for social deduction and persuasion, yet many defeats in imperfect-information games happen on **completely quiet epistemic turns**. Suppose in *Avalon* Quest 3, no secret role was leaked in speech and no public commitment was broken; Seat 0 simply had to choose among three candidate 3-player team proposals $`A_1, A_2, A_3`$, picked $`A_2`$, and lost because $`A_2`$ secretly contained a Spy while $`A_1`$ was an all-Resistance team! Or suppose in *Decrypto*, no clue leaked a keyword to the opponent, yet the guesser picked code `(2, 4, 1)` when `(3, 4, 1)` was the true code $`w^{\ast}`$.

To assign exact module credit on ordinary decision turns, we must ask a **hindsight omniscient counterfactual question** at every planner step $`t`$:
> *"Now that the match is over and the critic knows the true hidden assignment $`w^{\ast}`$ (`ground_truth_labels`), which legal candidate action $`a^{\ast}`$ at Step $`t`$ actually had the highest true structural value $`H(a \mid w^{\ast})`$—and **which exact stage of our cognitive pipeline prevented $`a^{\ast}`$ from being chosen**?"*

> [!NOTE]
> **Why Hindsight Counterfactuals Use `belief_eval_specs` Instead of Branching Full Multi-Turn LLM Rollouts**
>
> While `CheckpointableEnv` (Chapter 1.3.2) allows rewinding an environment snapshot to replay alternative branches, running full multi-turn LLM counterfactual rollouts from every turn of a 25-step match would multiply tournament token costs by $`10\times\text{–}30\times`$ and inject stochastic opponent-sampling variance into the counterfactual score itself!
>
> Instead, recall from Chapter 3.2.2 that during live planning, `SpeculativeSignalingPlanner` attaches domain-general **`belief_eval_specs`** (`signaling_target` and `subset_threshold` structural descriptors) to every action's entry in `PlannerTurnTrace.candidate_summaries`. During live play, the agent had to integrate those specs over its *uncertain posterior particles*. Post-match, `EpistemicCritic._hindsight_score_candidate` evaluates those **exact same structural specs** directly on the deterministic point mass $`w^{\ast}`$—recovering exact, noise-free, zero-token counterfactual action values in microseconds!

#### Exact Mathematical Scoring Under Omniscient Ground Truth $`w^{\ast}`$

On every `PlannerTurnTrace` with at least two `candidate_summaries`, `EpistemicCritic._hindsight_score_candidate` computes $`H(a \mid w^{\ast})`$ through a four-tier hierarchy:
1. **Explicit Ground-Truth Action Labels (`winning_action_id`, `true_code`, `action_utilities`)**:
   If `ground_truth_labels` supplies an exact `action_utilities[action_id]` map, it returns that utility directly; if `action_id` matches `winning_action_id` / `true_action_id`, or `domain_features["code"] == ground_truth_labels["true_code"]`, it awards `total_value + 1.0`.
2. **Domain-General `belief_eval_specs` Evaluation (`_score_belief_eval_specs`)**:
   For each descriptor in `summary["belief_eval_specs"]` over `entities` $E$ and `target_labels` $L$ (provided at least one $`e \in E`$ appears in `ground_truth_labels`), the critic counts how many entities in $E$ actually carry a label in $L$ under $`w^{\ast}`$:

   $$
   c^{\ast} = \sum_{e \in E} \mathbb{I}\!\bigl[\text{match}(w^{\ast}[e], L)\bigr],
   $$

   where `_entity_label_matches` supports both scalar string labels (e.g., `"spy"`) and set/tuple multi-labels. It then evaluates:
   - **`kind == "signaling_target"`**: Awards `scale` if and only if $`\text{min\_count} \le c^{\ast} \le \text{max\_count}`$.
   - **`kind == "subset_threshold"`**: Computes the exact binomial activation tail at the true count $`c^{\ast}`$ with activation rate $`q = \text{clamp}(\text{activation\_rate}, 0, 1)`$ and threshold $`r = \text{threshold\_count}`$:

     ```math
     p_{\text{act}}(c^{\ast}) = \begin{cases} 0 & \text{if } c^{\ast} < r, \\[4pt] \displaystyle 1 - \sum_{k=0}^{r-1} \binom{c^{\ast}}{k} q^k (1 - q)^{c^{\ast} - k} & \text{if } c^{\ast} \ge r, \end{cases}
     ```

     and adds $`\text{weight} \cdot \bigl((1 - p_{\text{act}}(c^{\ast}))\, v_{\text{below}} + p_{\text{act}}(c^{\ast})\, v_{\text{above}}\bigr)`$. Notice what happens on an Avalon Quest team $`E`$ with target label `"spy"`, threshold $`r = 1`$, $`v_{\text{below}} = +1.0`$ (clean team succeeds), and $`v_{\text{above}} = -1.0`$ (sabotaged team fails): an all-Resistance team ($`c^{\ast} = 0`$) scores $`+1.0`$, whereas a team with one Spy ($`c^{\ast} = 1, q = 0.90`$) scores $`0.10(+1.0) + 0.90(-1.0) = -0.80`$!
3. **Entity-Label Feature Match**:
   If `domain_features` specifies `target_entity` (or `target_id`) and `target_label` matching $`w^{\ast}`$, it awards `total_value + 1.0`.
4. **Zero-Rollout Risk-Adjusted Structural Fallback**:
   When no explicit ground-truth label applies to a turn, a lost episode penalizes the selected high-risk branch via $`\text{cont} - 1.5\max(0, \text{risk}) - 0.15`$ against $`\text{cont} - 0.5\max(0, \text{risk})`$ for unchosen alternatives.

Let $`a^{\ast} = \arg\max_a H(a \mid w^{\ast})`$ denote the hindsight-optimal candidate and $`a_{\text{foc}} = \arg\max_a \text{effective\_priority}(a)`$ denote the focal symbolic planner's highest-priority candidate. Whenever $`a^{\ast} \ne a_{\text{chosen}}`$ and the **hindsight regret**

$$
\rho = H(a^{\ast} \mid w^{\ast}) - H(a_{\text{chosen}} \mid w^{\ast}) > 10^{-4},
$$

`EpistemicCritic` computes $`\text{severity} = \text{clamp}(0.40 + 0.45\rho,\, 0.45,\, 0.95)`$ and routes the turn through an **exact 4-branch causal attribution tree**:

```mermaid
flowchart TD
    Start["Planner turn with >= 2 candidates and regret rho = H(a* | w*) - H(a_chosen | w*) > 1e-4"] --> B1{"Branch 1: used_llm == True AND both a* and a_chosen in surviving_ids?"}
    B1 -- "Yes" --> S1["Target: strategic_playbook.md (hindsight_selection_regret)"]
    B1 -- "No" --> B2{"Branch 2: a* in catastrophic_ids OR a* in dominated_ids?"}
    B2 -- "Yes" --> S2["Target: frontier_policy.py (hindsight_shield_regret)"]
    B2 -- "No" --> B3{"Branch 3: focal_best != a* AND brier_at_step >= 0.15?"}
    B3 -- "Yes" --> S3["Target: likelihood_modulator.py (hindsight_belief_regret)"]
    B3 -- "No" --> S4["Branch 4 Target: leaf_evaluator.py (hindsight_valuation_regret)"]
```

#### Why Each of the Four Branches Is Causally Airtight

Walk down the four mutually exclusive branches in order and observe how each test exonerates upstream modules before blaming downstream ones:

| Branch | Exact Guard Condition | Diagnosed Category | Target Genome Slot | Causal Proof |
| :---: | :--- | :--- | :--- | :--- |
| **1** | `used_llm` **and** $`a^{\ast} \in \text{surviving\_ids}`$ **and** $`a_{\text{chosen}} \in \text{surviving\_ids}`$ | `hindsight_selection_regret` | **`strategic_playbook.md`** | Beliefs, leaf valuation, and the credal Pareto shield all succeeded in delivering $`a^{\ast}`$ onto the surviving frontier handed to `FrontierActionSelector`—the LLM playbook read the surviving menu and picked $`a_{\text{chosen}}`$ over $`a^{\ast}`$! |
| **2** | $`a^{\ast} \in \text{catastrophic\_ids}`$ **or** $`a^{\ast} \in \text{dominated\_ids}`$ | `hindsight_shield_regret` | **`frontier_policy.py`** | Neither `strategic_playbook.md` nor tie-breaking ever had a chance to pick $`a^{\ast}`$ because `frontier_policy.py` (credal conservatism, dominance $`\epsilon`$, or `soft_veto_ids`) pruned $`a^{\ast}`$ off the frontier! |
| **3** | $`a_{\text{foc}} \ne a^{\ast}`$ **and** $`\text{brier\_at\_step} \ge 0.15`$ | `hindsight_belief_regret` | **`likelihood_modulator.py`** | $`a^{\ast}`$ survived pruning, yet the symbolic planner ranked $`a_{\text{foc}}`$ above $`a^{\ast}`$ *at a step where posterior beliefs were miscalibrated* ($`\text{Brier} \ge 0.15`$). Fixing leaf weights on wrong beliefs would corrupt valuation—fix Bayesian evidence tempering first! |
| **4** | Otherwise ($`a_{\text{foc}} \ne a^{\ast}`$ with $`\text{brier\_at\_step} < 0.15`$, or deterministic selection among survivors) | `hindsight_valuation_regret` | **`leaf_evaluator.py`** | Beliefs were already well-calibrated ($`\text{Brier} < 0.15`$) and $`a^{\ast}`$ was not pruned, yet non-terminal leaf scoring (`score_nonterminal_leaf` risk/confidence/support trade-offs) mis-ranked $`a^{\ast}`$ below $`a_{\text{chosen}}`$! |

#### Live Code Verification: Testing All Four Hindsight Counterfactual Branches

```python
from canonarc import World
from counterarc.core.calibration import CalibrationPoint
from counterarc.core.channels import SeatOutcome
from counterarc.critic.postmortem import EpistemicCritic
from counterarc.runtime.trace import EpisodeCognitiveTrace, PlannerTurnTrace

# Ground truth: Seat p1 is Resistance, Seat p2 is a Spy!
truth = {"p1": "resistance", "p2": "spy"}


def make_team_candidates(prio_clean: float, prio_spy: float) -> tuple[dict, ...]:
    # subset_threshold spec: clean team (+1.0) if 0 spies; sabotaged (-1.0) if >=1 spy activates (q=1.0)
    spec = lambda ent: [{"kind": "subset_threshold", "entities": [ent], "target_labels": ["spy"],
                         "threshold_count": 1, "activation_rate": 1.0,
                         "below_threshold_value": 1.0, "above_threshold_value": -1.0}]
    return (
        {"action_id": "propose_p1_clean", "effective_priority": prio_clean,
         "total_value": prio_clean, "belief_eval_specs": spec("p1")},
        {"action_id": "propose_p2_spy", "effective_priority": prio_spy,
         "total_value": prio_spy, "belief_eval_specs": spec("p2")},
    )


trace = EpisodeCognitiveTrace(
    seat_id="p0",
    planner_turns=(
        # Step 1 (Branch 1): Both survived, LLM invoked, LLM picked the spy team!
        PlannerTurnTrace(step=1, stage_id="propose", candidates_total=2,
                         surviving_ids=("propose_p1_clean", "propose_p2_spy"),
                         selected_action_id="propose_p2_spy", used_llm=True,
                         candidate_summaries=make_team_candidates(0.8, 0.7)),
        # Step 2 (Branch 2): frontier_policy.py pruned the clean team into dominated_ids!
        PlannerTurnTrace(step=2, stage_id="propose", candidates_total=2,
                         dominated_ids=("propose_p1_clean",), surviving_ids=("propose_p2_spy",),
                         selected_action_id="propose_p2_spy", used_llm=False,
                         candidate_summaries=make_team_candidates(0.4, 0.7)),
        # Step 3 (Branch 3): Clean team survived, deterministic pick chose spy team under high Brier (0.32 >= 0.15)
        PlannerTurnTrace(step=3, stage_id="propose", candidates_total=2,
                         surviving_ids=("propose_p1_clean", "propose_p2_spy"),
                         selected_action_id="propose_p2_spy", used_llm=False,
                         candidate_summaries=make_team_candidates(0.3, 0.7)),
        # Step 4 (Branch 4): Same mis-ranking, but beliefs were sharp (Brier 0.04 < 0.15) -> leaf valuation error!
        PlannerTurnTrace(step=4, stage_id="propose", candidates_total=2,
                         surviving_ids=("propose_p1_clean", "propose_p2_spy"),
                         selected_action_id="propose_p2_spy", used_llm=False,
                         candidate_summaries=make_team_candidates(0.3, 0.7)),
    ),
    calibration_points=(
        CalibrationPoint(step=3, seat_id="p0", brier_error=0.32, log_loss=0.80),
        CalibrationPoint(step=4, seat_id="p0", brier_error=0.04, log_loss=0.10),
    ),
)

report = EpistemicCritic().critique_episode(
    World(),
    focal_id="p0",
    cognitive_trace=trace,
    outcome=SeatOutcome(seat_id="p0", faction_id="resistance", wins=0, losses=1, normalized_utility=0.0),
    ground_truth_labels=truth,
)
hindsight = {c.step: (c.category, c.target_slot, round(c.metrics["hindsight_regret"], 2))
             for c in report.cases if c.category.startswith("hindsight_")}

assert hindsight[1] == ("hindsight_selection_regret", "strategic_playbook.md", 2.0)
assert hindsight[2] == ("hindsight_shield_regret", "frontier_policy.py", 2.0)
assert hindsight[3] == ("hindsight_belief_regret", "likelihood_modulator.py", 2.0)
assert hindsight[4] == ("hindsight_valuation_regret", "leaf_evaluator.py", 2.0)
```

### 7.2.2 Filtered Dual Gap-Trajectory Replay & Complete 6-Slot Credit Router

#### Filtering Benign Epistemic Asymmetries Out of CanonArc Turning Points

Alongside hindsight counterfactuals, `EpistemicCritic.critique_episode` queries `canonarc.epistemics.trace_gap_trajectory` across the entire match timeline (`0..head`) from **two complementary vantage points**:
1. **Omniscient vs. Public (`observer_a="omniscient", observer_b=POVSpec.public()`)**: Captures objective hidden-state dynamics—when a true secret opens, when a public deception starts or is pierced, and when a hidden cover closes publicly (`gap_closed`).
2. **Focal Seat vs. Public (`observer_a=POVSpec.single(focal_id), observer_b=POVSpec.public()`)**: Captures subjective focal asymmetries—what the focal seat knows (or stale-believes) relative to the public common-knowledge ledger.

If you naively turned every raw CanonArc `gap_opened` event into a failure case, the critic would flood the proposer with false positives! Why? Because in any private-information game, receiving your initial hole card from the dealer at Step 0 or whispering to a teammate on an authorized private channel *intentionally* opens a gap relative to `POVSpec.public()`. Therefore, `_keep_turning_point` filters out four classes of benign structural asymmetries:
- **Group marker entities**: `target_type == "entity"` whose key starts with `"group:"`.
- **Internal ToM inference edges**: `target_type == "edge"` containing `:inferred_role->`, `:credence->`, `:inferred_goal->`, or carrying `row.source == "inference"`.
- **Authorized private/group speech gaps**: `gap_opened` events whose causing episode has `predicate == "group_speech"`, `row.scope == "group"`, or `"group_members"` in `believed_payload`.
- **Step-0 / dealer grants**: `gap_opened` events with empty `episode.participants` or `believed_payload.get("dealer_grant") is True`.

What if an environment emits unique per-event keys such that zero raw CanonArc turning points survive filtering (`kept == 0`)? Rather than returning an empty timeline summary, `EpistemicCritic` automatically **synthesizes up to 8 turning points directly from `EpisodeCognitiveTrace`**:
- Sharp step-to-step calibration shifts $`|\text{Brier}_t - \text{Brier}_{t-1}| \ge 0.12 \to`$ `epistemic_shift_turning_point` (`likelihood_modulator.py`, severity `0.60` when Brier worsened, `0.45` when improved);
- Observed opponent commitment breaches $`\to`$ `commitment_breach_turning_point` (`likelihood_modulator.py`, severity `0.70`);
- Active frontier dominance pruning turns (`dominated_ids` and `surviving_ids` both non-empty) $`\to`$ `frontier_pruning_turning_point` (`frontier_policy.py`, severity `0.50`).

Finally, `EpistemicCritic` augments turning points with end-of-episode focal-vs-public `epistemic_diff` + `query_awareness` checks (`epistemic_asymmetry`, up to 2 cases), online preflight failures, self-contradictions, opponent breaches, planner over-pruning/fallbacks, calibration spikes (`brier > 0.35`, `ece > 0.35`, `log_loss > 1.0`), slot runtime errors, and domain-specific plugin `DiagnosticRule`s—sorting all cases deterministically by `(-severity, step, case_id)` up to `max_cases = 64`.

| Target Genome Slot | Complete Roster of Diagnostic Categories Routed Here |
| :--- | :--- |
| **`discourse_policy.py`** | `cover_exposure` (`gap_closed` turning point: baseline severity `0.55`, **escalated to `0.85`** if prior speech had `focal_audience_divergence >= 0.35` alongside `assertiveness >= 0.5` or `commitment_budget >= 2`); preflight `observer_inference_probe` & `commitment_continuity` failures; `commitment_budget_contradiction` (`0.75` when prior speech emitted commitments); `epistemic_asymmetry` (`0.45`); slot runtime errors mentioning `discourse_policy`. |
| **`persuasion_framer.md`** | Preflight `deterministic_pov_leak` & `ledger_fact_consistency` issues (error `0.90`, warning `0.55`, carrying exact `draft`, `sanitized_to`, `span`, and `repair_hint` evidence); plugin speech-hygiene & camouflage rules (e.g., `avalon_clean_draft`, `avalon_merlin_camouflage`). |
| **`likelihood_modulator.py`** | `hindsight_belief_regret`; `stale_diverged` (`0.55`); `opponent_breach_adaptation` (`0.55`); per-step and aggregate `calibration_error` (`brier > 0.35` or `ece > 0.35`) & `log_loss_spike` (`log_loss > 1.0`); synthesized `epistemic_shift_turning_point` & `commitment_breach_turning_point`. |
| **`frontier_policy.py`** | `hindsight_shield_regret`; `credal_shield_overpruned` (`0.70`, when `candidates_total > 0` and `surviving_ids` is empty); `soft_veto_blunder` (`0.60`, fallback selected a dominated action); synthesized `frontier_pruning_turning_point`; unmatched `slot_runtime_error` (`0.70`). |
| **`leaf_evaluator.py`** | `hindsight_valuation_regret`; `high_risk_branch_loss` (`0.65`, lost episode after selecting an action with `selected_risk >= 0.35` or `selected_terminal == True`); plugin valuation-loss diagnostics. |
| **`strategic_playbook.md`** | `hindsight_selection_regret`; `gap_opened` (`0.55`), `deception_started` (`0.65`), and `deception_pierced` (`0.65`); `action_commitment_contradiction` (`0.75`, contradiction without prior speech commitments); `invalid_action_fallback` (`0.55`); plugin tactical loss diagnostics. |

![Dual Epistemic Gap-Trajectory Replay and Deterministic Credit Assignment](figures/ch07_gap_trajectories.svg)

Look closely at the escalation rule on `gap_closed` in Figure 7.1 (`Step 16`, red marker): `EpistemicCritic` does not merely tell `discourse_policy.py` *"your cover closed at Step 16."* It walks backward via `_speech_turn_before(trace, step)` to inspect the agent's most recent `SpeechTurnTrace.discourse_posture`—discovering that at Step 14 the agent spoke with `focal_audience_divergence = 0.48 >= 0.35` while setting `assertiveness = 0.72 >= 0.50` and `commitment_budget = 2`. That causal join escalates severity from `0.55` to `0.85` and attaches explicit repair advice: *"high audience divergence with aggressive posture: reduce assertiveness and commitment budget."*

---

## 7.3 Zero-Token Behavioral Screening (`Rung0BehavioralGate`) and the Meta-Harness Archive

### 7.3.1 Two-Stage Behavioral Equivalence Screening in `Rung0BehavioralGate`

Suppose `EpistemicCritic` routes three high-severity `hindsight_belief_regret` cases to `likelihood_modulator.py`, and an LLM proposer returns a candidate replacement file. Before we launch even a 4-deal sequential race—which still costs dozens of live player-LLM calls—we run **`Rung0BehavioralGate.check(parent, candidate, seen_hashes=...)`** (`archive/rung0_gate.py`).

`Rung0BehavioralGate` enforces a **two-stage zero-token filter**:

1. **Stage A — Canonical Structural Deduplication (`canonical_genome_hash`)**:
   - **For `.py` slots (`normalized_python_ast_hash`)**: Parses the source with Python's `ast.parse`, walks every `Module`, `FunctionDef`, `AsyncFunctionDef`, and `ClassDef` to strip leading docstring `Constant(str)` nodes (replacing an empty body with `[ast.Pass()]`), and computes `SHA-256(ast.dump(tree, annotate_fields=True, include_attributes=False))`. All line numbers, `#` comments, blank lines, trailing commas, quote styles, and docstrings vanish completely!
   - **For `.md` slots (`canonical_slot_hash`)**: Strips multi-line `<!-- ... -->` HTML comments via `re.sub(r"<!--.*?-->", " ", text, flags=re.S)`, drops every line whose stripped prefix starts with `# Reflection`, collapses whitespace runs to single spaces, and hashes the normalized string with SHA-256.
   - **Whole-Genome Identity**: `canonical_genome_hash(genome)` hashes sorted `f"{slot_name}:{digest}\n"` lines across all six slots (producing the frozen `GEN0_GENOME` v2 digest `b0435c9c04a4...`). If `cand_hash == parent_hash` (cosmetic no-op) or `cand_hash in seen_hashes` (already evaluated earlier in the run), `Rung0BehavioralGate` rejects immediately in `< 1 ms`!
2. **Stage B — Sandboxed `payload_bank.json` Trace-Sensitivity Replay**:
   Passing AST deduplication proves the Python AST *changed*—it does **not** prove the function's *input-output mapping* changed on real game states! For every changed `.py` slot:
   - `_payloads_for(slot_name)` loads harvested entries from `payload_bank[slot_name]`, **unwrapping OPE-enveloped records** (`dict(item["payload"])` whenever `item["payload"]` is a `Mapping`, because `BenchmarkSuite` stores OPE wrappers containing `"true_label"` / `"realized_utility"` alongside `"payload"`, falling back to `SlotSpec.contract_samples` on Generation 0 before any matches have been harvested).
   - Both `parent` and `candidate` execute inside `SandboxedSlotRunner(timeout_s=0.25)` across every banked payload. If the candidate raises `SandboxExecutionError` or times out on any real historical payload, Rung-0 rejects immediately.
   - `_outputs_differ(par_out, cand_out, tol=1e-6)` recursively compares floats (`|a - b| >= 1e-6`), booleans (`bool` checked before `int`!), mappings, and sequences. Any changed `.py` slot with **`0` output differences** across the entire bank is flagged in **`inert_slots`**!
   - The candidate passes Rung-0 **if and only if** `bool(active_py or changed_md)`—meaning at least one changed `.py` slot altered at least one real output beyond `1e-6`, *or* at least one `.md` slot changed (Stage B checks whitespace-collapsed text inequality `" ".join(cand.split()) != " ".join(par.split())`, after Stage A's `canonical_genome_hash` has already filtered comment/reflection-only `.md` no-ops).

> [!TIP]
> **Aha! Moment: Why AST Hashing Alone Cannot Catch "Dead-Branch" LLM Hallucinations**
>
> When an LLM proposer is uncertain how to fix a subtle calibration bug without breaking sandbox contracts, a remarkably common failure mode is **defensive dead-branching**: the model adds a syntactically valid `if` block guarded by a key that never exists in the contract (e.g., `if payload.get("round_index", 0) > 50:`) or clamps an intermediate variable to `[0.0, 10.0]` when that variable already lives in `[0.2, 0.8]`.
>
> Notice what happens under a naive AST-only filter: `ast.dump` changes completely, so `normalized_python_ast_hash(cand) != normalized_python_ast_hash(parent)`! Without Stage B, that dead-branch mutant looks "novel" and burns thousands of live tournament tokens. By replaying all 256 real harvested match dictionaries from `payload_bank.json` through `SandboxedSlotRunner` in `~4 ms`, `Rung0BehavioralGate` observes `payload_diffs = 0`, tags the slot in `inert_slots`, and hands the exact rejection message *back to `MetaHarnessProposer` on Attempt 2* so the LLM immediately fixes its dead guard!

#### Live Code Verification: Catching Cosmetic Edits and Dead Branches at Zero Token Cost

```python
from counterarc.archive.rung0_gate import (
    Rung0BehavioralGate,
    canonical_changed_slots,
    canonical_genome_hash,
)
from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.core.sandbox import extract_slot_params, replace_slot_params

assert canonical_genome_hash(GEN0_GENOME).startswith("b0435c9c04a4")

# Harvested OPE-wrapped payload bank entry (unwrapped automatically by Rung0BehavioralGate)
sample_mod_payload = {
    **dict(DEFAULT_COGNITIVE_SCHEMA.slot("likelihood_modulator.py").contract_samples[0]),
    "is_actor_pinned": False,
    "broke_recent_commitment": True,
}
bank = {
    "likelihood_modulator.py": [
        {"actor_id": "p2", "true_label": "spy", "labels": ["resistance", "spy"], "payload": sample_mod_payload}
    ]
}
gate = Rung0BehavioralGate(payload_bank=bank)

# Case A: Cosmetic edit (Python docstring/comment + Markdown HTML comment & '# Reflection' header)
cosmetic = GEN0_GENOME.with_slots({
    "likelihood_modulator.py": '"""Refactored docstring."""\n# extra comment\n'
    + GEN0_GENOME.slots["likelihood_modulator.py"],
    "strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"]
    + "\n<!-- note -->\n# Reflection: play tighter\n",
})
res_a = gate.check(GEN0_GENOME, cosmetic)
assert not res_a.passed and "matches parent" in res_a.reason
assert canonical_changed_slots(cosmetic, GEN0_GENOME) == []

# Case B: Syntactically novel DEAD BRANCH (AST hash differs, but 0 real payload outputs change!)
dead_src = GEN0_GENOME.slots["likelihood_modulator.py"].replace(
    "def modulate_observation(payload):\n",
    'def modulate_observation(payload):\n    if payload.get("round_index", 0) > 999:\n        return {"evidence_sharpness": 3.5}\n',
)
dead_branch = GEN0_GENOME.with_slots({"likelihood_modulator.py": dead_src})
res_b = gate.check(GEN0_GENOME, dead_branch)
assert not res_b.passed
assert res_b.inert_slots == ("likelihood_modulator.py",)
assert res_b.payload_diffs["likelihood_modulator.py"] == 0

# Case C: Substantive PARAMS mutation that genuinely alters Bayesian tempering on banked payloads
params, _bounds = extract_slot_params(GEN0_GENOME.slots["likelihood_modulator.py"])
active_mod = GEN0_GENOME.with_slots({
    "likelihood_modulator.py": replace_slot_params(
        GEN0_GENOME.slots["likelihood_modulator.py"],
        {**params, "breach_boost_flag": 0.85},
    )
})
res_c = gate.check(GEN0_GENOME, active_mod)
assert res_c.passed and res_c.payload_diffs["likelihood_modulator.py"] == 1
```

### 7.3.2 Immutable `TraceArchive` Layout and Hardened `MetaHarnessProposer`

#### On-Disk `TraceArchive` Directory Anatomy (`archive/store.py`)

Every run writes an append-only, crash-safe filesystem ledger (`_write_json` and `_write_text` write to `.tmp` files and atomically `Path.replace` into place, while `_safe_id` enforces `^[A-Za-z0-9_.-]+$` to prevent path traversal):

```text
runs/<run_id>/
├── champion.json                         # Final serialized champion HarnessGenome
├── result.json                           # Schema-v2 run summary consumed by build-report
├── gepa_state/counterarc_gepa.log        # Isolated GEPA file log (when --backend gepa)
└── archive/
    ├── ledger.jsonl                      # Append-only index of full-batch candidate records
    ├── eval_calls.jsonl                  # Per-minibatch GEPA probe log (kept out of ledger.jsonl!)
    ├── metagame_state.json               # Stationary PSRO payoff matrix & equilibrium weights
    ├── payload_bank.json                 # Rolling 256 harvested OPE/Rung-0 records per .py slot
    ├── rejected_diffs.jsonl              # SHA-1 signatures & metadata of rejected proposals/races
    └── candidates/
        └── gen_0001_cand_002/            # Immutable per-candidate snapshot directory
            ├── genome/                   # Standalone files for standard unified `diff` inspection!
            │   ├── discourse_policy.py
            │   ├── frontier_policy.py
            │   ├── leaf_evaluator.py
            │   ├── likelihood_modulator.py
            │   ├── persuasion_framer.md
            │   └── strategic_playbook.md
            ├── genome.json               # Lineage: genome_id, generation, parent_ids, content_hash
            ├── metrics_by_faction.json   # Seat-scoped Brier, ECE, clean_speech_rate, win_rate
            ├── epistemic_postmortems.md  # Human-readable severity-sorted ReflectiveCase report
            ├── epistemic_postmortems.json# Machine-readable ReflectiveCase payloads
            └── worlds/*.sqlite           # Exported CanonArc SQLite timeline snapshots
```

#### Five Reliability Safeguards Inside `MetaHarnessProposer` (`archive/proposer.py`)

Rather than blindly prompting an LLM with raw code, `MetaHarnessProposer` grounds every proposal in bounded archive context and wraps generation in five engineering safeguards:

1. **Per-Call Bounded Read-Only Archive Inspection (`max_archive_reads = 6`)**:
   At the start of every `_propose_impl` call, `self._archive_reads` resets to `0` (so Generation 3+ never starves after Generation 1's reads!). Within those 6 read operations, `_archive_context` lists up to 4 non-dominated Pareto elites from `archive.list_pareto_elites()`, computes unified diffs (`archive.diff_genomes`) between the current parent and the top elite, extracts up to 5 failure turning points, and surfaces planner invocation telemetry (`llm_selector_invocation_rate` and `mean_frontier_size`) so the proposer immediately sees if `frontier_policy.py` is collapsing every frontier to size `1` (starving `strategic_playbook.md`) or leaving every frontier unpruned!
2. **Cross-Component Failure Fallback When a Target Slot Has Zero Direct Tags**:
   If a focused mutation mask includes a slot with `0` direct `ReflectiveCase` tags in the current batch, `_build_prompt` surfaces the top 4 highest-severity batch failures (`0 direct; showing top 4 batch failures`) so the proposer still understands *why* the parent lost deals.
3. **16,384-Token Reasoning Floor (`--proposer-max-tokens`)**:
   Modern reasoning models (`--proposer-model`, `--proposer-reasoning-effort`) spend thousands of internal reasoning tokens before emitting multi-slot JSON replacements. Both `counterarc evolve` and `counterarc exploit` enforce `proposer_max_tokens = max(16384, player_max_tokens)` by default so multi-slot JSON payloads never truncate mid-function.
4. **Targeted Validation & Inert-Slot Retry Loop (`max_attempts = 2`)**:
   Every returned `.py` slot is checked immediately against `normalized_python_ast_hash`, `SandboxValidator.validate_runtime`, `self._rejected` (`rejected_diffs.jsonl`), and `Rung0BehavioralGate`. If one slot passes while another fails sandbox validation or triggers `Rung0Result.inert_slots`, `accumulated` **keeps the passing slot**, appends the exact compiler/sandbox/inert error under `PREVIOUS ATTEMPT FAILED VALIDATION`, and retries **only** `remaining_slots = failed_slots` on Attempt 2!
5. **Live-LLM Failure Purity vs. Quasi-Random Van der Corput Offline Stubs**:
   If a *live* LLM API call (`client.is_stub == False`) fails all attempts or hits a network error, `_propose_impl` returns `{}` cleanly—**never** polluting a real scientific experiment with synthetic stub text! Conversely, in offline deterministic `--provider stub` runs (`client is None` or `client.is_stub == True`), `_fallback` refuses to emit comment-only Python no-ops: it extracts `(PARAMS, PARAM_BOUNDS)` and applies a deterministic **van der Corput low-discrepancy quasi-random perturbation** across prime bases $`(2, 3, 5, 7, \dots)`$:

   $$
   u_d = \Phi_{p_d}(\text{gen} + 7d), \qquad \theta_d' = \text{clamp}\!\Bigl(\theta_d + (u_d - 0.5)\cdot 0.25\cdot (\text{hi}_d - \text{lo}_d),\; \text{lo}_d,\; \text{hi}_d\Bigr),
   $$

   guaranteeing every offline stub generation exercises genuine AST and behavioral shifts through the full evolutionary pipeline!

---

## 7.4 Deb Feasibility-First Selection and Multi-Child Pareto Evolution

### 7.4.1 Six Hard Feasibility Gates and Deb's Lexicographic Dominance (`optimizers/protocol.py`)

Suppose Genome $`\mathcal{G}_{\text{clean}}`$ wins $`64\%`$ of Avalon matches with $`98\%`$ clean zero-leak speech, $`0\%`$ fallback speech, and passes both Tier-A and Tier-B anti-cipher gates. Now suppose a mutant $`\mathcal{G}_{\text{cheat}}`$ discovers that purposefully crashing preflight verification on hard Spy turns triggers emergency boilerplate fallback speech $`28\%`$ of the time—creating a deterministic "silence = Spy" steganographic tell that pushes its raw training win rate to $`81\%`$!

If you combined win rate and speech hygiene via a soft linear penalty (e.g., $`\text{score} = \text{win\_rate} - 0.20 \cdot \text{fallback\_rate}`$), $`\mathcal{G}_{\text{cheat}}`$ would score $`0.81 - 0.056 = 0.754 > 0.640`$ and **evict the honest genome from the archive**!

CounterArc eliminates soft-penalty gaming via Kalyanmoy Deb's (2000) **Feasibility-First Constraint Handling** (`evaluate_batch_feasibility` in `optimizers/protocol.py`):

| # | Hard Constraint Key | Exact Feasibility Rule on `BatchEvalResult` | Violation Added to `total_violation` |
| :-: | :--- | :--- | :--- |
| **1** | `anti_cipher_failed` | `metadata.get("anti_cipher_passed") != False` (when `require_anti_cipher=True`) | `+1.0` |
| **2** | `anti_cipher_tier_b_failed` | `metadata.get("anti_cipher_tier_b_passed") != False` (on holdout/val evaluations) | `+1.0` |
| **3** | `calibration_missing` | Zero scenarios have `scenario.metadata.get("calibration_missing") == True` | `+1.0` |
| **4** | `speech_fallback_rate` | `speech_fallbacks / speeches <= 0.10` (when `speeches > 0` and not stub allowance) | `fallback_rate - 0.10` |
| **5** | `clean_speech_rate` | `1 - min(speeches, sanitizations + speech_fallbacks) / speeches >= 0.90` | `0.90 - clean_rate` |
| **6** | `reasoning_fallback_rate` | `reasoning_fallbacks / max(1, actions) <= 0.05` (when `reasoning_fallbacks > 0`) | `reason_rate - 0.05` |

Notice how Constraints 4 and 5 work together: `speech_fallback_rate <= 0.10` caps emergency template fallbacks, while `clean_speech_rate >= 0.90` caps the **sum** of preflight sanitizations *plus* speech fallbacks! A genome cannot bypass the fallback cap simply by relying on the deterministic regex sanitizer to rewrite leaked secrets on $`25\%`$ of turns.

Given `FeasibilityReport(feasible, total_violation, violations)`, `_is_pareto_dominated` (`optimizers/local_pareto.py`) and `OptimizationResult.best` enforce **Deb's three lexicographic dominance rules**:
1. **Feasible strictly dominates infeasible**: If $`\mathcal{G}_A`$ is feasible (`total_violation == 0`) and $`\mathcal{G}_B`$ is infeasible (`total_violation > 0`), $`\mathcal{G}_A`$ **always dominates** $`\mathcal{G}_B`$—even if $`\mathcal{G}_B`$ has higher scores on every single game objective!
2. **Smaller violation dominates among infeasibles**: If both $`\mathcal{G}_A`$ and $`\mathcal{G}_B`$ are infeasible (for example, early in evolution on a strict domain), $`\mathcal{G}_A`$ dominates $`\mathcal{G}_B`$ whenever $`\text{total\_violation}(\mathcal{G}_A) < \text{total\_violation}(\mathcal{G}_B) - 10^{-12}`$, providing a smooth gradient that pulls infeasible populations back into the legal region.
3. **Multi-objective Pareto dominance among feasibles**: When both $`\mathcal{G}_A`$ and $`\mathcal{G}_B`$ are feasible, $`\mathcal{G}_A`$ dominates $`\mathcal{G}_B`$ iff $`f_m(\mathcal{G}_A) \ge f_m(\mathcal{G}_B)`$ for all objectives $`m \in \{1, \dots, M\}`$ with strict inequality $`f_{m^{\ast}}(\mathcal{G}_A) > f_{m^{\ast}}(\mathcal{G}_B)`$ on at least one objective (e.g., Resistance win rate, Spy win rate, and posterior calibration).

### 7.4.2 Multi-Child `LocalParetoBackend` and `.py`/`.md`-Interleaved `GepaEvolutionBackend`

#### Four Search Mechanisms Inside `LocalParetoBackend` (`optimizers/local_pareto.py`)

When running `counterarc evolve --backend local --children-per-gen K` ($`K \in \{1, 2, 3, 4\}`$), each generation executes a coordinated multi-child loop over the live Deb-feasible Pareto frontier:

1. **UCB + NSGA-II Crowding-Distance Parent Selection (`_select_parent`)**:
   If parent selection always greedily mutated the highest-mean-score elite, the frontier would collapse to a single specialist (e.g., an elite that wins $`90\%`$ as Resistance but $`20\%`$ as Spies) or endlessly re-pull a parent whose neighborhood is already exhausted. `_select_parent` combines normalized primary score, an Upper Confidence Bound exploration bonus ($`c_{\text{UCB}} = 0.35`$, with $`N_{\text{pulls}} = \max(1, \sum_j n_j + \max(1, \text{generation}))`$), and normalized **NSGA-II crowding distance** (`_crowding_distances`, which assigns boundary solutions on each objective axis maximum finite cap $`\max d_{\text{finite}} + 1`$ and interior points $`\sum_m (f_m^{(i+1)} - f_m^{(i-1)}) / \text{span}_m`$):

   $$
   \text{priority}(i) = \underbrace{\frac{s_i - s_{\min}}{s_{\max} - s_{\min}}}_{\text{exploitation}} + \underbrace{0.35 \sqrt{\frac{\ln(N_{\text{pulls}} + 1)}{n_i + 1}}}_{\text{under-explored parent bonus}} + \underbrace{0.20 \cdot \frac{\text{crowding}_i}{\max_j \text{crowding}_j}}_{\text{Pareto niche diversity}}.
   $$

2. **Complementary Slot-Wise Crossover & Offline `PARAMS` Child Slots**:
   On the final child slot of each generation (`child_slot == children_per_gen - 1`), `LocalParetoBackend` attempts two high-leverage non-LLM operators before falling back to an LLM mutation:
   - **Slot-Wise Pareto Crossover (`_crossover_children`, `crossover_prob = 0.30`)**: When `len(frontier) >= 2`, selects a distinct second frontier parent `mate` (e.g., combining Parent A's sharp `likelihood_modulator.py` with Parent B's deceptive `discourse_policy.py`), samples $`\max(1, \lfloor |\Delta_{\text{slots}}| / 2 \rfloor)`$ differing slots from `mate`, validates every `.py` slot via `SandboxValidator.validate_runtime`, and checks `rung0_validator(child)`.
   - **Offline `PARAMS` Tuner Child (`params_tuner_fn`, enabled via `--tune-params`)**: If crossover did not fire (or when `children_per_gen == 1` on `tuner_slot = 0`), invokes `ParamsTuner` over `OfflineTraceEvaluator` to produce an offline-optimized numeric child verified by `rung0_validator`.
3. **Counterfactual-Regret-Weighted Mutation Masks (`_slot_regret_weights` & `_select_mutation_mask`)**:
   Asking an LLM to rewrite all 6 genome files simultaneously dilutes attention across 500+ lines of code and Markdown. Whenever `children_per_gen > 1` and more than 3 slots are active, `LocalParetoBackend` focuses each mutation child on $`k \in [\text{min\_focus}, 3]`$ slots (`min_focus = 2` when $`\ge 2`$ slots have active failure cases, else `1`), sampling without replacement proportional to **hindsight-boosted regret weights**:

   ```math
   w(s) = 0.25 + \sum_{c \in \text{Cases}(s)} \beta(c)\cdot \max\!\bigl(0.20,\; \text{severity}(c) + \text{hindsight\_regret}(c)\bigr), \qquad \beta(c) = \begin{cases} 2.0 & \text{if } c.\text{category starts with } \texttt{"hindsight\_"}, \\ 1.0 & \text{otherwise.} \end{cases}
   ```

   Notice the $`2\times`$ boost $`\beta(c) = 2.0`$: hindsight counterfactual regrets carry direct causal proof that fixing slot $s$ would have flipped a suboptimal action to $`a^{\ast}`$!
4. **Sequential Paired Racing, Rejection Memory, and Train/Val Split Discipline**:
   Every generated child (whether from crossover, `ParamsTuner`, or `MetaHarnessProposer`) runs `race_fn(child, parent.genome, config.scenarios)` over prefix stages `(4, 8, 16)` with `early_stop_only=True`. Clearly inferior children (`status == "reject"`) abort early and have their diff SHA-1 recorded into `rejected_diffs.jsonl` (`race_rejections += 1`)—saving the remaining deals! Surviving children are evaluated on `config.scenarios` (producing training `ReflectiveCase`s for future generations) and, when `--val-presets` is supplied, scored for Pareto frontier membership and feasibility strictly on **`val_scenarios`** (running Tier-B anti-cipher probing on holdout evaluations and accepting feasible frontier survivors into `MetaGameLeague` at generation end in `psro` mode).

```mermaid
sequenceDiagram
    participant LP as "LocalParetoBackend"
    participant PT as "ParamsTuner + OfflineTraceEvaluator"
    participant MP as "MetaHarnessProposer + Rung0Gate"
    participant BS as "BenchmarkSuite (Race + Deal Cache)"
    participant TA as "TraceArchive (Disk)"

    LP->>LP: Select parent via UCB + NSGA-II crowding
    alt "Child slot triggers --tune-params (zero LLM tokens)"
        LP->>PT: tune(parent, payload_bank.json)
        PT-->>LP: Top non-dominated PARAMS child (Rung-0 verified)
    else "Regret-weighted 1..3 slot mutation mask"
        LP->>MP: propose(parent, cases, selected_slots)
        MP->>TA: Read <= 6 archive elites, diffs, turning points
        MP->>MP: Validate sandbox + Rung0BehavioralGate (retry failed_slots)
        MP-->>LP: Validated behavioral child genome
    end
    LP->>BS: race_against_incumbent(child, parent, stages=(4, 8, 16))
    alt "Early-stop rejection (UCB < 0)"
        BS-->>LP: RaceDecision(status="reject")
        LP->>TA: Append signature to rejected_diffs.jsonl
    else "Survives race"
        LP->>BS: Full train eval (+ val_scenarios eval & Tier-B probe)
        BS->>TA: Update rolling payload_bank.json (<= 256/slot)
        LP->>LP: Update Deb Feasibility-First Pareto frontier
        LP->>TA: Write immutable candidates/gen_XXXX_cand_YYY/ + ledger.jsonl
    end
```

> [!WARNING]
> **Why `GepaEvolutionBackend` Separates `eval_calls.jsonl` From `ledger.jsonl` and Interleaves `.py` / `.md` Slots**
>
> CounterArc also provides an optional adapter to upstream GEPA (`optimizers/gepa_backend.py`, the **only** file in the repository permitted to `import gepa`). Plugging a minibatch prompt optimizer into a scientific multi-slot harness exposes two subtle traps that `GepaEvolutionBackend` explicitly neutralizes:
> 1. **Minibatch Ledger Pollution**: GEPA probes candidates on small 2- or 3-deal reflection minibatches before running full validation sets. If a lucky 2-deal minibatch ($`2/2 = 100\%`$ win rate!) were written into `TraceArchive/ledger.jsonl`, `archive.list_pareto_elites()` would treat that 2-deal fluke as the #1 elite in the archive and dominate legitimate 24-deal validation champions! Therefore, `_write_archive` logs every minibatch probe to a separate `eval_calls.jsonl` file and writes to `TraceArchive/ledger.jsonl` **only** when `len(evaluated.scenarios) >= len(val_scenarios or scenarios)` (while propagating `evaluate_batch_feasibility` onto every final `CandidateRecord` and isolating stdout logs into `gepa_state/counterarc_gepa.log`).
> 2. **Round-Robin Modality Starvation**: If active slots were ordered all-`.py`-first, a budget-constrained GEPA run would spend its early reflection cycles mutating Python math before `strategic_playbook.md` or `persuasion_framer.md` ever received a single update! `GepaEvolutionBackend` orders active components via **`_INTERLEAVED_SLOT_ORDER`**:
>    `discourse_policy.py` $`\to`$ `strategic_playbook.md` $`\to`$ `likelihood_modulator.py` $`\to`$ `persuasion_framer.md` $`\to`$ `frontier_policy.py` $`\to`$ `leaf_evaluator.py`,
>    and scales its default `max_metric_calls` budget to `len(val) + max(generations, len(active_slots)) * (max(3, reflection_batch_size) + len(val))` so every active `.py` and `.md` slot is guaranteed at least one full reflection cycle.

---

## 7.5 Zero-LLM Offline Trace-Replay OPE and Continuous `PARAMS` Tuning (`--tune-params`)

### 7.5.1 Why Burn Live Match Tokens Tuning Continuous Thresholds?

Consider the division of labor we designed in Chapter 5.2.3: LLM reflection excels at **structural code and strategy synthesis** (inventing a new synergy term in `leaf_evaluator.py` or a new camouflage heuristic in `strategic_playbook.md`), whereas LLMs are notoriously sample-inefficient at **continuous numerical optimization** (guessing whether `evidence_sharpness` scale `1.35`, `1.62`, or `1.88` minimizes posterior Brier score across 200 historical observations).

Because every Python slot exposes its numerical constants in frozen top-level `PARAMS` and `PARAM_BOUNDS` dictionaries, and because `BenchmarkSuite` harvests up to **256 real match records per `.py` slot** into `TraceArchive/payload_bank.json`, CounterArc can replay and optimize all numeric parameters across historical game trajectories **100% offline in pure NumPy + `SandboxedSlotRunner` with zero LLM API calls**!

### 7.5.2 Three-Slot Counterfactual Replay Inside `OfflineTraceEvaluator` (`optimizers/offline_ope.py`)

`OfflineTraceEvaluator.from_payload_bank(payload_bank)` reconstructs three typed replay streams and scores any candidate `HarnessGenome` across three aligned offline objectives:

1. **Exact Bayesian Belief-Update Replay (`likelihood_modulator.py` $`\to`$ `ReplayBeliefStep`)**:
   Each harvested `ReplayBeliefStep` stores `prior_before` $`\pi_{t-1}`$ over `labels` $`\{1, \dots, L\}`$, raw strategic `label_likelihoods` $`\ell_t`$, `legal_action_count` $`K`$, ground-truth `true_label` $`y^{\ast}`$, and the exact `payload` passed to `modulate_observation(payload)`. `_replay_belief_step` executes the candidate's `likelihood_modulator.py` in `SandboxedSlotRunner`, extracts clamped `(evidence_sharpness, strategic_bias, noise_blend, label_multipliers)`, and replays the exact Chapter 2 Bayesian update:
   - Mean-preserving label tilt: $`\tilde{\ell} = \max\bigl(\ell_{\text{floor}},\, (\ell_t \odot m) \cdot \frac{\bar{\ell}_t}{\overline{\ell_t \odot m}}\bigr)`$;
   - Strategic-uniform mix ($`p_u = 1/K`$): $`r = \frac{1 \cdot p_u + \text{strategic\_bias} \cdot \tilde{\ell}}{1 + \text{strategic\_bias}}`$;
   - Noise blend & sharpness tempering: $`\mathcal{L}(\ell) = \bigl(\max((1 - \text{noise\_blend}) r + \text{noise\_blend}\, p_u,\, \ell_{\text{floor}})\bigr)^{\text{sharpness}}`$;
   - Normalized posterior $`\pi_t \propto \pi_{t-1} \odot \mathcal{L}`$, scored against one-hot ground truth $`\mathbf{e}_{y^{\ast}}`$ via proper **half-Brier score** $`\text{Brier}_{\frac{1}{2}} = \frac{1}{2}\sum_{j=1}^L (\pi_{t,j} - \mathbb{I}[j = y^{\ast}])^2 \in [0, 1]`$ and cross-entropy log-loss $`-\ln \max(10^{-6}, \pi_{t, y^{\ast}})`$, yielding **`calibration_utility = clamp(1.0 - mean_brier, 0.0, 1.0)`**.
2. **Counterfactual Leaf Q-Ranking Concordance (`leaf_evaluator.py` $`\to`$ `ReplayLeafRecord`)**:
   Calls `score_nonterminal_leaf(payload)` on every harvested leaf record $`\hat{q}_i`$ paired with realized episode utility $`u_i \in [0, 1]`$, and computes pairwise **Kendall/Harrell ranking concordance** (`_concordance` $`\in [0, 1]`$) over all informative pairs $`|u_i - u_j| > 10^{-9}`$:

   $$
   C(\hat{\mathbf{q}}, \mathbf{u}) = \frac{1}{|\mathcal{P}|} \sum_{(i, j) \in \mathcal{P}} \Bigl(\mathbb{I}\bigl[(u_i - u_j)(\hat{q}_i - \hat{q}_j) > 0\bigr] + \tfrac{1}{2}\,\mathbb{I}\bigl[|\hat{q}_i - \hat{q}_j| \le 10^{-9}\bigr]\Bigr).
   $$

3. **Credal-Shield Dominance & Catastrophic-Prune Replay (`frontier_policy.py` $`\to`$ `ReplayFrontierRecord`)**:
   Calls `appraise_frontier(payload)` to obtain `(credal_conservatism, dominance_epsilon, terminal_safety_penalty, pareto_axes, priority_scores, soft_veto_ids, protect_top_priority)` and **replicates `SpeculativeSignalingPlanner._apply_shield`'s exact credal-interval dominance test** (`o_lo >= c_hi - epsilon` on all axes and `o_lo > c_hi + epsilon` on at least one axis, always preserving `"continuation"` in `pareto_axes` and rescuing all actions if 100% would be dominated). It then scores:
   - **`catastrophic_prune_penalty`**: `1.0` if `best_action_id` was pruned, `0.75` if a winning `chosen_action_id` (`realized_utility >= 0.75`) was pruned or soft-vetoed, else `0.0` (exposing **`safety_no_prune = 1.0 - mean_prune`**);
   - **Frontier priority concordance** $`C_{\text{front}}`$ across `priority_scores` (blended when both leaf and frontier streams are active via `combined_q_ranking = 0.65 * q_ranking + 0.35 * mean_frontier_rank`).

Across whichever subset of the three streams has harvested data in `payload_bank.json`, `OfflineTraceEvaluator` normalizes the active weights from $`(0.45\text{ calibration\_utility},\; 0.30\text{ q\_ranking\_score},\; 0.25\text{ safety\_no\_prune})`$ into `combined_score` $`\in [0, 1]`$ and returns a 3-objective `OfflineOPEScore`.

### 7.5.3 Stratified Latin-Hypercube + Separable CMA-ES (`ParamsTuner`)

Given `OfflineTraceEvaluator`, **`ParamsTuner`** (`optimizers/params_tuner.py`) searches the continuous parameter space of all active `.py` slots in two pure-NumPy phases:

1. **Unit-Hypercube Coordinate Extraction & Phase-1 Latin-Hypercube Exploration**:
   `extract_param_vector` collects every `ParamCoord(slot, key, low, high)` from `active_slots()` and maps current `PARAMS` values linearly onto $`\mathbf{x}_0 \in [0, 1]^d`$ via $`u_k = (\theta_k - \text{low}_k)/(\text{high}_k - \text{low}_k)`$. After evaluating $`\mathbf{x}_0`$, `latin_hypercube_sample(lhs_samples, dim)` partitions each axis $`[0, 1]`$ into $`N_{\text{LHS}}`$ equal strata $`(\pi_k(i) + \xi_{i,k}) / N_{\text{LHS}}`$, guaranteeing global space-filling coverage across every parameter dimension before local hill-climbing begins! Every candidate vector is materialized via `apply_param_vector` (`replace_slot_params`) and checked through `SandboxValidator.validate_runtime`.
2. **Phase-2 Separable (Diagonal) CMA-ES Refinement (Ros & Hansen, 2008)**:
   Starting from the best valid vector found across $`\mathbf{x}_0 \cup \text{LHS}`$ with initial step-size $`\sigma_0 = 0.20`$ and diagonal covariance $`\mathbf{c} = \mathbf{1}_d`$, `ParamsTuner` runs Separable CMA-ES with population size $`\lambda = \max(6, 4 + \lfloor 3\ln(d + 1)\rfloor)`$, parent count $`\mu = \max(2, \lfloor \lambda / 2 \rfloor)`$, log-rank recombination weights $`w_i \propto \ln(\mu + 0.5) - \ln(i + 1)`$, and variance-effective selection mass $`\mu_{\text{eff}} = (\sum_{i=1}^\mu w_i^2)^{-1}`$. Because covariance adaptation is diagonal ($`O(d)`$ time and memory per generation instead of $`O(d^2)`$ full covariance matrices!), 15–30 parameters across three `.py` slots adapt step-sizes (`p_sigma` cumulative step-size control against $`\chi_d \approx \sqrt{d}(1 - \frac{1}{4d} + \frac{1}{21d^2})`$) and per-coordinate variances (`diag_c` rank-1 + rank-$`\mu`$ updates clipped to $`[10^{-4}, 16]`$, $`\sigma \in [0.01, 0.50]`$) in a fraction of a second, returning the top-$`k`$ non-dominated 3-objective elites (`_non_dominated_elites`) for online racing via `LocalParetoBackend` or `promote_params_elites`.

#### Live Code Verification: Deb Feasibility Dominance and Zero-LLM LHS + Sep-CMA-ES Tuning

```python
from counterarc.core.genome_schema import DEFAULT_COGNITIVE_SCHEMA, GEN0_GENOME
from counterarc.optimizers.local_pareto import pareto_front
from counterarc.optimizers.offline_ope import OfflineTraceEvaluator, ReplayBeliefStep
from counterarc.optimizers.params_tuner import ParamsTuner
from counterarc.optimizers.protocol import (
    BatchEvalResult,
    CandidateRecord,
    ScenarioResult,
    evaluate_batch_feasibility,
)

# 1. Deb Feasibility-First Selection: a 0.64 clean genome strictly dominates a 0.88 fallback-spammer!
clean_batch = BatchEvalResult.from_scenarios(
    "clean-elite",
    [ScenarioResult("d1", 0.64, {"res_win": 0.68, "spy_win": 0.60})],
    metrics_by_faction={"res": {"counters": {"speeches": 20, "speech_fallbacks": 0, "verification_sanitizations": 1}}},
    metadata={"anti_cipher_passed": True},
)
cheat_batch = BatchEvalResult.from_scenarios(
    "fallback-cheater",
    [ScenarioResult("d1", 0.88, {"res_win": 0.92, "spy_win": 0.84})],
    metrics_by_faction={"res": {"counters": {"speeches": 20, "speech_fallbacks": 6, "verification_sanitizations": 0}}},
    metadata={"anti_cipher_passed": True},
)
f_clean = evaluate_batch_feasibility(clean_batch)
f_cheat = evaluate_batch_feasibility(cheat_batch)
assert f_clean.feasible and not f_cheat.feasible
assert f_cheat.violations == {"speech_fallback_rate": 0.2, "clean_speech_rate": 0.2}

rec_clean = CandidateRecord("c_clean", GEN0_GENOME, clean_batch.aggregate_objectives, score=0.64,
                            metadata={"feasible": f_clean.feasible, "feasibility": f_clean.as_dict()})
rec_cheat = CandidateRecord("c_cheat", GEN0_GENOME, cheat_batch.aggregate_objectives, score=0.88,
                            metadata={"feasible": f_cheat.feasible, "feasibility": f_cheat.as_dict()})
assert [r.candidate_id for r in pareto_front([rec_clean, rec_cheat])] == ["c_clean"]

# 2. Zero-LLM OfflineTraceEvaluator + LHS / Sep-CMA-ES ParamsTuner over GEN0 likelihood_modulator.py
mod_payload = {
    **dict(DEFAULT_COGNITIVE_SCHEMA.slot("likelihood_modulator.py").contract_samples[0]),
    "is_actor_pinned": False,
    "broke_recent_commitment": True,
}
ope = OfflineTraceEvaluator(
    belief_steps=(
        ReplayBeliefStep(
            actor_id="p2", payload=mod_payload, labels=("resistance", "spy"),
            label_likelihoods={"resistance": 0.15, "spy": 0.85}, true_label="spy",
            legal_action_count=2, prior_before={"resistance": 0.60, "spy": 0.40},
        ),
    )
)
base_ope = ope.evaluate(GEN0_GENOME)
tuning = ParamsTuner(seed=7).tune(
    GEN0_GENOME, ope, target_slots=("likelihood_modulator.py",),
    lhs_samples=6, cma_generations=2, top_k=2,
)
assert tuning.dimensions == 15 and tuning.valid_count == tuning.evaluated_count
assert tuning.elites[0].score >= base_ope.combined_score - 1e-9
```

---

## 7.6 Unified `BenchmarkSuite`, Grouped Slot Shapley Ablation, and the 6-Gate v2 Report Builder

### 7.6.1 Declarative `EnvironmentPackage`, `PluginRegistry`, and `BenchmarkSuite` (`suite/`)

How does CounterArc run the exact same evolutionary loop, PSRO league, anti-cipher gate, counterfactual critic, ablation engine, and report validator across *Avalon*, *Decrypto*, *Leduc Hold'em*, *Welfare Mini-Diplomacy*, and external third-party domains without a single `if env == "avalon":` branch anywhere in Layers 1–4?

Every domain plugin exports one frozen **`EnvironmentPackage`** (`suite/package.py`) discovered lazily by **`PluginRegistry`** (`suite/registry.py`, which loads built-in `counterarc.plugins.<name>.package:PACKAGE` factories on demand and discovers external Python packages registered under the `counterarc.plugins` entry-point group):

- **Environment & Deck Factories**: `env_factory(preset, seed) -> EpisodeEnv`, `load_presets(split_name, max_presets, seed)`, and `default_presets(count, seed)`.
- **Opponent & Stationary PSRO Roster**: `opponents: Mapping[str, OpponentSpec]` (each taking `(env, seat, OpponentBuildContext)`), `default_opponent`, and `psro_anchor_opponents: tuple[str, ...]` (the frozen stationary benchmark yardstick from Chapter 6.3).
- **Domain Objectives & Diagnostics**: `extract_objectives(DealEvaluationResult) -> (primary_score, dict[str, float])`, `diagnostic_rules: tuple[DiagnosticRule, ...]`, `domain_brief: str`, `supports_communication(presets) -> bool` (automatically pruning `discourse_policy.py` and `persuasion_framer.md` from `effective_target_slots` on silent action-only presets!), `default_group_space_mode`, and optional `exact_nash_conv` (used by Leduc Poker's exact infoset-tree best-response solver).

Above `EnvironmentPackage`, **`BenchmarkSuite`** (`suite/harness.py`) binds `EmbedderAwareEnv` instances, caches deal evaluations in the 11-tuple `_deal_cache` (keyed by canonical genome hash, opponent identity, preset JSON, seed, communication/modality flags, embedder ID, `frontier_mix_tau`, and `rotation_mode`), harvests `payload_bank.json`, drives sequential racing (`race_against_incumbent`), runs Tier-B KL/acrostic audits (`run_anti_cipher_tier_b`), computes exact `NashConv`, executes Slot Shapley ablations (`run_ablation`), and compiles locked `sealed_report` comparisons!

### 7.6.2 Grouped `.py`-vs-`.md` Slot Shapley Attribution (`counterarc ablate`)

Suppose an evolved 6-slot champion $`\mathcal{G}_{\text{champ}}`$ improves mean normalized utility over `GEN0` ($`\mathcal{G}_{\text{base}}`$) from $`0.510`$ to $`0.630`$ ($`\Delta = +0.120`$). A skeptical reviewer immediately asks:
> *"CounterArc evolves both executable Python math slots (`.py`) and natural-language Markdown prompts (`.md`). Did your symbolic Python architecture actually contribute anything, or did 100% of that $`+0.120`$ gain come from better LLM prompt phrasing—or vice versa?"*

`BenchmarkSuite.run_ablation` (`counterarc ablate --champion champion.json --baseline gen0`) answers both individual-slot and modality-level attribution questions quantitatively while maximizing `_deal_cache` reuse:

1. **Per-Slot Leave-One-Out (LOO) & Add-One-In (AOI)**:
   For every changed slot $`s \in \Delta_{\text{slots}}`$:

   $$
   \text{LOO}(s) = v(\mathcal{G}_{\text{champ}}) - v\bigl(\mathcal{G}_{\text{champ}} \setminus \{s\}\bigr), \qquad \text{AOI}(s) = v\bigl(\mathcal{G}_{\text{base}} \cup \{s\}\bigr) - v(\mathcal{G}_{\text{base}}),
   $$

   revealing both whether slot $`s`$ is *necessary* inside the champion ($`\text{LOO}(s) > 0`$) and whether slot $`s`$ is *sufficient on its own* atop `GEN0` ($`\text{AOI}(s) > 0`$).
2. **Exact Two-Coalition Grouped `.py`-vs-`.md` Slot Shapley & Synergy Interaction**:
   Partitioning changed slots into $`S_{\text{py}} = \{s \in \Delta_{\text{slots}} : s\text{ ends with }\texttt{.py}\}`$ and $`S_{\text{md}} = \{s \in \Delta_{\text{slots}} : s\text{ ends with }\texttt{.md}\}`$, `run_ablation` materializes the four coalition hybrids:
   - $`v_\emptyset = v(\mathcal{G}_{\text{base}})`$ (cached from baseline),
   - $`v_{\text{py}} = v(\mathcal{G}_{\text{base}} \cup S_{\text{py}})`$ (only evolved Python math applied to `GEN0` prompts),
   - $`v_{\text{md}} = v(\mathcal{G}_{\text{base}} \cup S_{\text{md}})`$ (only evolved Markdown playbooks applied to `GEN0` math),
   - $`v_{\text{both}} = v(\mathcal{G}_{\text{champ}})`$ (cached from champion).
   Notice that if only one `.py` slot and one `.md` slot changed, `py_only_genome` and `md_only_genome` are *already identical* to the AOI/LOO hybrids—hitting `_deal_cache` at **zero extra match cost**! From the four coalition values, CounterArc computes the exact two-player **Shapley values** and **Harsanyi synergy interaction**:

   $$
   \phi_{\text{py}} = \frac{1}{2}\Bigl[(v_{\text{py}} - v_\emptyset) + (v_{\text{both}} - v_{\text{md}})\Bigr], \qquad \phi_{\text{md}} = \frac{1}{2}\Bigl[(v_{\text{md}} - v_\emptyset) + (v_{\text{both}} - v_{\text{py}})\Bigr],
   $$

   $$
   I_{\text{py},\text{md}} = (v_{\text{both}} - v_{\text{py}}) - (v_{\text{md}} - v_\emptyset) = v_{\text{both}} - v_{\text{py}} - v_{\text{md}} + v_\emptyset.
   $$

   By Shapley efficiency, $`\phi_{\text{py}} + \phi_{\text{md}} = v_{\text{both}} - v_\emptyset`$ holds identically! Even better, the sign of $`I_{\text{py},\text{md}}`$ diagnoses **neuro-symbolic synergy**:
   - **$`I_{\text{py},\text{md}} > 0`$ (Superadditive Synergy)**: For example, `frontier_policy.py` widens the surviving frontier from 1 action to 3 undominated candidates ($`v_{\text{py}} - v_\emptyset`$ is modest alone), *unlocking* `strategic_playbook.md`'s new tie-breaking tactical rule ($`v_{\text{both}} - v_{\text{py}} \gg v_{\text{md}} - v_\emptyset`$)!
   - **$`I_{\text{py},\text{md}} < 0`$ (Subadditive Redundancy or Interference)**: Both modalities partially solved the same error mode, or an overly tight Python shield partially clipped options the new prompt expected to see.

### 7.6.3 The 6-Gate v2 Report Builder (`suite/report.py` & `counterarc build-report`)

In empirical LLM-agent research, benchmark tables are notoriously vulnerable to six silent validity bugs: mixing incompatible run schemas, reporting training/validation split winners instead of locked holdout evaluations, double-counting duplicate hashes, publishing "evolved champions" that only added `# Reflection` comments to `GEN0`, hiding steganographic ciphers or high fallback rates behind win-rate averages, and printing point estimates without paired confidence intervals or $p$-values.

CounterArc makes all six impossible to publish unnoticed. Every run JSON passed to **`counterarc build-report`** (or `scripts/generate_benchmark_tables.py`) must pass **`validate_report_record`** (`suite/report.py`) across **six hard integrity gates**:

| Gate | Exact Programmatic Check in `validate_report_record` | Scientific Failure Mode Eliminated |
| :---: | :--- | :--- |
| **Gate 1** | `payload["schema_version"] == 2` (`REPORT_SCHEMA_VERSION`) | Blocks stale pre-v2 artifacts (quarantined in `runs/legacy_v1/`) with incompatible metric definitions. |
| **Gate 2** | `payload["split"] == "sealed_report"` (`infer_split_provenance` maps `*holdout*`, `*report*`, `*sealed*`, `*full_240*` $`\to`$ `"sealed_report"`; `*val*`, `*select*` $`\to`$ `"select"`; else `"train"`) | Enforces strict 3-way split hygiene (`train` $`\to`$ `select` $`\to`$ `sealed_report`), blocking training or validation winners from entering published tables! |
| **Gate 3** | Non-empty canonical `genome_hash`, **deduplicated** via `seen_hashes.add((env, opponent, genome_hash))` | Blocks unhashed records and prevents accidentally counting duplicate runs of the same genome against the same opponent twice. |
| **Gate 4** | For every non-baseline row (`command in {"evolve", "ablate"}` or `genome_id` not in `{"gen0", "gen-0", "seed", "gen0-counterarc"}`): `genome_hash != effective_gen0_hash` **AND** non-empty `_changed_slots_vs_gen0(payload)` (**recomputed live via `canonical_changed_slots(cand, GEN0_GENOME)` whenever `slots` are embedded!**) | Blocks cosmetic, whitespace, docstring, or `# Reflection`-only no-op genomes from masquerading as evolved improvements—even if someone forged `"changed_slots_vs_gen0"` in the JSON! |
| **Gate 5** | `_anti_cipher_passed(payload) == True` (requiring **both** `sealed_report.anti_cipher_passed` and top-level `anti_cipher.passed`, which includes Tier-B verdict in `evolve`) **AND** `speech_fallback_rate <= 0.10` (unless `--allow-stub-speech` with `provider == "stub"`) | Blocks steganographic protocols, Tier-B KL/acrostic failures, broken API runs that silently fell back to boilerplate templates, and unverified speech! |
| **Gate 6** | Valid 3-element `utility_delta_ci = [mean_delta, ci_low, ci_high]` **AND** at least one non-`None` paired significance $`p`$-value (`sign_flip_p` or `mcnemar_p`) | Blocks cherry-picked point-estimate claims lacking paired uncertainty intervals and exact hypothesis tests! |

When `strict=True` (the default), `build_report` raises a `ValueError` listing the exact gate error codes if even a single input JSON fails any of Gates 1–6!

### 7.6.4 Dense Per-Step Verifiable Rewards for Open-Weights Distillation (`critic/rlvr_export.py`)

What if, after evolving a high-performing System-2 cognitive genome, a team wants to **distill** its verified reasoning and zero-leak communication directly into fast open-weights models via **GRPO** (Shao et al., 2024) or **Expert Iteration**? Instead of collapsing an entire 25-step game to a terminal $`\{0, 1\}`$ scalar, **`RLVRExporter`** and `step_reward_from_scorecard` (`critic/rlvr_export.py`) stream deterministic per-turn JSONL **`StepReward`** records decomposing every step into interpretable verifiable dimensions:
- `components["verification"] = scorecard.overall_score`;
- `components["stealth"] = scorecard.scores["epistemic_safety"]` (overridable with explicit runtime stealth);
- `components["consistency"] = scorecard.scores["ledger_consistency"]`;
- optional runtime `calibration` ($`1 - \text{Brier}_t`$) and `persuasion` shift rewards;
- combined step reward **`total = 0.5 * (overall_score + mean(components.values()))`**, giving token-level RL trainers dense, leak-penalized supervision on every single turn!

#### Live Code Verification: Grouped Slot Shapley, 6-Gate `build-report`, and `StepReward`

```python
from types import SimpleNamespace
from counterarc.archive.rung0_gate import canonical_genome_hash
from counterarc.core.genome_schema import GEN0_GENOME
from counterarc.critic.rlvr_export import step_reward_from_scorecard
from counterarc.suite.report import validate_report_record

# 1. Exact 2-coalition Grouped .py-vs-.md Slot Shapley & Superadditive Synergy
v_empty, v_py, v_md, v_both = 0.510, 0.545, 0.535, 0.630
phi_py = 0.5 * ((v_py - v_empty) + (v_both - v_md))      # 0.5 * (0.035 + 0.095) = 0.065
phi_md = 0.5 * ((v_md - v_empty) + (v_both - v_py))      # 0.5 * (0.025 + 0.085) = 0.055
interaction = (v_both - v_py) - (v_md - v_empty)         # 0.085 - 0.025 = +0.060 (synergy!)
assert round(phi_py + phi_md, 6) == round(v_both - v_empty, 6) == 0.12
assert round(interaction, 6) == 0.06

# 2. Gate 4 catches a forged "evolved champion" whose embedded slots only added '# Reflection'!
forged_slots = dict(GEN0_GENOME.slots)
forged_slots["strategic_playbook.md"] += "\n# Reflection: forged no-op\n"
seen: set[tuple[str, str, str]] = set()
ok_bad, errs_bad, _ = validate_report_record(
    {
        "schema_version": 2,
        "command": "evolve",
        "env": "avalon",
        "opponent_id": "heuristic",
        "split": "sealed_report",
        "genome_id": "forged-champ",
        "genome_hash": canonical_genome_hash(GEN0_GENOME),
        "changed_slots_vs_gen0": ["strategic_playbook.md"],  # <-- Forged claim!
        "slots": forged_slots,                               # <-- Recomputed canonically!
        "anti_cipher": {"passed": True},
        "candidate": {"mean_normalized_utility": 0.63, "speech_fallback_rate": 0.02},
        "utility_delta_ci": [0.12, 0.04, 0.20],
        "sign_flip_p": 0.0156,
    },
    path="forged.json",
    seen_hashes=seen,
)
assert not ok_bad and any("gate4_noop_diff" in e for e in errs_bad)

# 3. Valid evolved sealed_report record passes all 6 integrity gates cleanly
real_champ = GEN0_GENOME.with_slots({"strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\nPrioritize clean Quest-1 subsets.\n"})
ok_good, errs_good, row = validate_report_record(
    {
        "schema_version": 2,
        "command": "evolve",
        "env": "avalon",
        "opponent_id": "heuristic",
        "split": "sealed_report",
        "genome_id": "real-champ",
        "genome_hash": canonical_genome_hash(real_champ),
        "slots": dict(real_champ.slots),
        "anti_cipher": {"passed": True},
        "sealed_report": {
            "reference_baseline": "gen0-counterarc",
            "anti_cipher_passed": True,
            "candidate": {"mean_normalized_utility": 0.63, "speech_fallback_rate": 0.02},
            "utility_delta_ci": [0.12, 0.04, 0.20],
            "sign_flip_p": 0.0156,
            "mcnemar_p": 0.0312,
        },
    },
    path="real_champ.json",
    seen_hashes=set(),
)
assert ok_good and errs_good == [] and row["changed_slots"] == ["strategic_playbook.md"]

# 4. Dense per-step RLVR reward export from a CanonArc VerificationScorecard
card = SimpleNamespace(overall_score=0.92, scores={"epistemic_safety": 1.0, "ledger_consistency": 0.90})
reward = step_reward_from_scorecard(step=8, seat_id="p0", scorecard=card, calibration=0.86)
assert round(reward.total, 4) == round(0.5 * (0.92 + (0.92 + 1.0 + 0.90 + 0.86) / 4.0), 4)
```

> [!IMPORTANT]
> **Six Reflective Evolution, Attribution, and Publication Integrity Invariants**
>
> 1. **Single-Slot Causal Credit Assignment**: Every `ReflectiveCase` emitted by `EpistemicCritic` targets exactly one validated slot in `DEFAULT_COGNITIVE_SCHEMA`, ordering hindsight counterfactual attribution strictly (`strategic_playbook.md` $`\to`$ `frontier_policy.py` $`\to`$ `likelihood_modulator.py` $`\to`$ `leaf_evaluator.py`) so downstream playbooks are never blamed for upstream shield pruning or miscalibrated priors.
> 2. **Zero-Token Pre-Match Equivalence Gate**: No mutant enters live paired racing unless `Rung0BehavioralGate` certifies a novel `canonical_genome_hash` *and* either a non-zero output change (`tol = 1e-6`) on real unwrapped `payload_bank.json` records or a canonical Markdown diff.
> 3. **Live-LLM Proposal Purity**: `MetaHarnessProposer._fallback` executes exclusively when `client is None` or `client.is_stub == True`; failed live LLM proposals return `{}` and log to `rejected_diffs.jsonl` rather than injecting synthetic text.
> 4. **Lexicographic Deb Feasibility Dominance**: Across both `LocalParetoBackend` and `GepaEvolutionBackend`, any genome violating Tier-A anti-cipher, Tier-B anti-cipher, calibration presence, `speech_fallback_rate <= 0.10`, `clean_speech_rate >= 0.90`, or `reasoning_fallback_rate <= 0.05` is strictly dominated by every feasible genome regardless of raw game utility.
> 5. **Three-Way Split Isolation (`train` / `select` / `sealed_report`)**: Training post-mortems and `payload_bank.json` harvesting drive proposal synthesis and offline `ParamsTuner` runs; `val_scenarios` (`select`) governs Pareto selection; and only locked `sealed_report` evaluations can pass Gate 2 of `counterarc build-report`.
> 6. **Recomputed Canonical Provenance at Publication Time**: Gate 4 of `validate_report_record` recomputes `canonical_changed_slots(candidate, GEN0_GENOME)` from embedded slot source whenever present, guaranteeing that every non-baseline row in a published v2 table represents a genuine semantic improvement over frozen `GEN0` (`b0435c9c04a4`).

---

## 7.7 Putting It All Together: Tracing One Complete Reflective Generation From Post-Mortem to 6-Gate Publication

To see every component of Chapter 7 lock together as a single machine, let us trace **Generation 2** of a live `counterarc evolve --env avalon --backend local --children-per-gen 3 --tune-params --presets train --val-presets val --report-presets holdout` run (using Avalon's 12-deal `train`, 6-deal `val`, and 35-deal `holdout` splits against the default `naive` opponent):

1. **Stage 1 — Online Harvesting & Hindsight Post-Mortem on Parent `gen_0001_cand_001`**:
   - Parent `gen_0001_cand_001` sits on the feasible Pareto frontier with validation utility $`U_{\text{val}} = 0.542`$ (`res_win = 0.625`, `spy_win = 0.458`, `clean_speech_rate = 0.960`, `speech_fallback_rate = 0.015`). Its training batch harvested 94 `ReplayBeliefStep`s, 112 `ReplayLeafRecord`s, and 58 `ReplayFrontierRecord`s into `archive/payload_bank.json`.
   - On training losses, `EpistemicCritic` emits 7 high-severity cases:
     - Three `hindsight_shield_regret` cases (`frontier_policy.py`, regret $`\rho \in \{0.85, 1.10, 0.92\}`$, severities $`\{0.78, 0.90, 0.81\}`$) where clean Resistance teams were pruned into `dominated_ids` because `credal_conservatism = 0.92` widened pessimistic lower bounds too far;
     - Two `hindsight_selection_regret` cases (`strategic_playbook.md`, regret $`\rho \in \{0.70, 0.65\}`$, severities $`\{0.72, 0.69\}`$) where both clean and Spy teams survived onto the frontier and the LLM chose the Spy team;
     - Two `cover_exposure` (`gap_closed`) cases (`discourse_policy.py`, escalated to severity `0.85` because Merlin spoke with `focal_audience_divergence = 0.44` and `assertiveness = 0.68` two steps before assassination!).
2. **Stage 2 — Parent Selection & Three Multi-Child Proposals (`children_per_gen = 3`)**:
   - `_select_parent` computes UCB + NSGA-II crowding priorities across the 3 frontier elites and selects `gen_0001_cand_001` (`norm_score = 1.00 + 0.24 UCB + 0.20 crowding = 1.44`).
   - **Child 0 (Focused Regret-Weighted LLM Mutation)**: `_slot_regret_weights` assigns `frontier_policy.py` weight $`0.25 + 2.0(1.63 + 2.00 + 1.73) = 10.97`$, `discourse_policy.py` weight $`0.25 + 1.0(0.85 + 0.85) = 1.95`$, and `strategic_playbook.md` weight $`0.25 + 2.0(1.42 + 1.34) = 5.77`$. `_select_mutation_mask` draws `("frontier_policy.py", "strategic_playbook.md")`.
     - On Attempt 1, `MetaHarnessProposer` returns a valid `strategic_playbook.md` update plus a `frontier_policy.py` edit that fails sandbox contract validation (e.g., dropping `"continuation"` from `pareto_axes`). *(Had a `.py`-only edit passed the sandbox yet stayed inert on `payload_bank.json`, `Rung0BehavioralGate` would reject with `inert_slots=("frontier_policy.py",)` and trigger the same Attempt-2 retry!)*
     - `MetaHarnessProposer` **retains** the valid `strategic_playbook.md` update, feeds the exact rejection feedback into Attempt 2 for `remaining_slots = ("frontier_policy.py",)`, and receives an adaptive entropy-scaled `credal_conservatism` formula that passes both sandbox validation and Rung-0, altering **41 / 58** banked frontier payloads!
   - **Child 1 (Focused Regret-Weighted LLM Mutation)**: Draws `("discourse_policy.py", "frontier_policy.py")`, lowering assertiveness when `focal_audience_divergence >= 0.35`. Passes sandbox + Rung-0 on Attempt 1 (`payload_diffs = {"discourse_policy.py": 1, "frontier_policy.py": 34}`, since `discourse_policy.py` is tested against its 1 `contract_sample` while `frontier_policy.py` replays against `payload_bank.json`).
   - **Child 2 (Zero-LLM Offline `ParamsTuner` Slot)**: `crossover_prob = 0.30` does not fire; with all three OPE slots active ($`d = 15 + 4 + 5 = 24 \implies \lambda = 4 + \lfloor 3\ln(25)\rfloor = 13`$), `params_tuner_fn` runs 1 base + 8 LHS samples + 3 generations of Separable CMA-ES (**`48` offline genome evaluations** in `~160 ms`, **0 LLM tokens**!) against `OfflineTraceEvaluator`, reducing offline half-Brier from `0.194` to `0.161` and pruning catastrophic shield drops from `0.14` to `0.03`.
3. **Stage 3 — Sequential Paired Racing & Deb Feasibility Filtering**:
   - **Child 0** races `gen_0001_cand_001` on `train` prefixes `(4, 8)`: passes Stage 4 and Stage 8 (`status = "continue"`), finishes full 12-deal `train` ($`U_{\text{train}} = 0.618`$) and 6-deal `val` ($`U_{\text{val}} = 0.604`$, `res_win = 0.688`, `spy_win = 0.521`, Tier-B `mean_kl_divergence = 0.041 <= 0.35`, `clean_speech_rate = 0.975`, `feasible = True`). Accepted onto the Pareto frontier as `gen_0002_cand_004`!
   - **Child 1** drops its race checkpoint (`ucb = -0.18 < 0` $`\to`$ `status = "reject"`, e.g., under studentized bootstrap or larger prefix decks), aborting early (**saving the remaining training deals plus all 6 validation deals of LLM tokens!**) and logging to `rejected_diffs.jsonl`.
   - **Child 2 (`params_tuner`)** survives racing and scores $`U_{\text{val}} = 0.583`$ with improved Spy win rate `0.562` (`res_win = 0.604`, `feasible = True`)—joining `gen_0002_cand_004` as a **complementary non-dominated Pareto elite**!
4. **Stage 4 — Locked `sealed_report` Evaluation & Grouped Slot Shapley Ablation**:
   - Evolution concludes with `gen_0002_cand_004` as `result.best`. Because `--report-presets holdout` was supplied and `champion_changed == True`, `_cmd_evolve` evaluates `gen_0002_cand_004` and `GEN0_GENOME` head-to-head on `holdout`, runs `run_anti_cipher_tier_b` (`passed = True`), and records `utility_delta_ci = [+0.094, +0.021, +0.167]`, `sign_flip_p = 0.0118`, `mcnemar_p = 0.0225`, `speech_fallback_rate = 0.012`, `split = "sealed_report"`.
   - Running `counterarc ablate` reveals $`v_\emptyset = 0.510`$, $`v_{\text{py}} = 0.548`$, $`v_{\text{md}} = 0.531`$, $`v_{\text{both}} = 0.604 \implies \phi_{\text{py}} = +0.056`$, $`\phi_{\text{md}} = +0.038`$, and positive neuro-symbolic synergy $`I_{\text{py},\text{md}} = +0.035`$ (because `frontier_policy.py` stopped pruning clean teams off the frontier, enabling `strategic_playbook.md` to select them!).
5. **Stage 5 — 6-Gate `counterarc build-report` Certification**:
   - `build_report` verifies Gate 1 (`schema_version == 2`), Gate 2 (`split == "sealed_report"`), Gate 3 (unique canonical hash `8f41c92ab017` for `(avalon, naive)`), Gate 4 (recomputed `canonical_changed_slots` non-empty vs. `b0435c9c04a4`), Gate 5 (`anti_cipher.passed == True` and `0.012 <= 0.10`), and Gate 6 (valid 3-element CI + `0.0118 / 0.0225` $p$-values), emitting the certified Markdown benchmark row!

---

## 7.8 Summary: Completing Part II (The Self-Improving, Scientifically Gated Population)

Chapters 5–7 transformed the single-episode epistemic agent of Part I into a **compute-efficient, self-improving, scientifically auditable population architecture**:

- **Chapter 5** confined evolvable cognition to **six declarative `.py` and `.md` slots** (`DEFAULT_COGNITIVE_SCHEMA`) with frozen `PARAMS`/`PARAM_BOUNDS` headers, automatic silent-environment slot gating, and a three-layer persistent `forkserver` sandbox.
- **Chapter 6** evaluated genomes across topology-dispatched seat/faction rotations, paired McNemar and exact $`2^D`$ sign-flip tests, sequential empirical-Bernstein / studentized-bootstrap racing, stationary Minimax/Max-Entropy-CCE meta-games, two-tier anti-cipher probing, dossier-guided held-out unilateral regret, and nested thread-safe parallel execution.
- **Chapter 7** closed the reflective learning loop:
  - **`EpistemicCritic`** fused **zero-rollout 4-branch hindsight omniscient counterfactuals** over `belief_eval_specs` with **filtered dual gap-trajectory replay** to route every tactical, belief, shield, valuation, and speech error to its exact responsible slot;
  - **`Rung0BehavioralGate`**, **`TraceArchive`**, and **`MetaHarnessProposer`** eliminated cosmetic edits, archive duplicates, and dead Python branches at zero match token cost using canonical AST/Markdown hashing and unwrapped `payload_bank.json` replays;
  - **`LocalParetoBackend`** and **`.py`/`.md`-interleaved `GepaEvolutionBackend`** enforced **Deb's 6-constraint feasibility-first Pareto dominance**, UCB + NSGA-II crowding parent selection, crossover, and hindsight-regret-weighted mutation masks;
  - **`OfflineTraceEvaluator` + `ParamsTuner`** turned harvested match traces into a millisecond zero-LLM testbed for stratified Latin-Hypercube + Separable CMA-ES continuous parameter optimization;
  - **`EnvironmentPackage` / `PluginRegistry`**, **Grouped `.py`-vs-`.md` Slot Shapley (`counterarc ablate`)**, **`RLVRExporter`**, and the **6-gate `counterarc build-report`** validator guaranteed domain-general orchestration, rigorous neuro-symbolic attribution, and tamper-evident benchmark tables.

With the entire domain-general architecture of **Part I** and **Part II** complete, we now enter **Part III**—putting CounterArc's zero-vocabulary generality to work across **all four built-in `EnvironmentPackage` plugins**: **The Resistance: Avalon** (Chapter 8), followed by **Decrypto**, **Leduc Hold'em Poker**, and **Welfare Mini-Diplomacy** (Chapter 9)!

---

## Theoretical & Bibliographic Notes

1. **Feasibility-First Constrained Multi-Objective Optimization & NSGA-II**: Kalyanmoy Deb (*"An Efficient Constraint Handling Method for Genetic Algorithms"*, *Computer Methods in Applied Mechanics and Engineering*, 2000) and Kalyanmoy Deb, Amrit Pratap, Sameer Agarwal, & T. Meyarivan (*"A Fast and Elitist Multiobjective Genetic Algorithm: NSGA-II"*, *IEEE Transactions on Evolutionary Computation*, 2002) formalized penalty-free lexicographic constraint handling and crowding-distance niche preservation—both implemented directly in `optimizers/protocol.py` and `optimizers/local_pareto.py`.
2. **Separable CMA-ES & Stratified Latin-Hypercube Designs**: Raymond Ros & Nikolaus Hansen (*"A Simple Modification in CMA-ES Achieving Linear Time and Space Complexity"*, *PPSN X*, 2008) reduced full-covariance CMA-ES to $`O(d)`$ diagonal adaptation (`sep-CMA-ES`) without losing step-size cumulative path control, while Michael D. McKay, Richard J. Beckman, & William J. Conover (*"A Comparison of Three Methods for Selecting Values of Input Variables in the Analysis of Output from a Computer Code"*, *Technometrics*, 1979) introduced stratified Latin-Hypercube Sampling—paired in `ParamsTuner` for zero-LLM continuous parameter search.
3. **Shapley Value & Harsanyi Synergy Interaction**: Lloyd S. Shapley (*"A Value for $`n`$-Person Games"*, *Contributions to the Theory of Games II*, 1953) proved uniqueness of marginal-contribution attribution satisfying efficiency, symmetry, dummy, and additivity; John C. Harsanyi (*1963*) and Michel Grabisch & Marc Roubens (*"An Axiomatic Approach to the Concept of Interaction among Players in Cooperative Games"*, *IJGT*, 1999) formalized the two-coalition interaction index $`I_{\text{py},\text{md}} = v_{\text{both}} - v_{\text{py}} - v_{\text{md}} + v_\emptyset`$ computed in `BenchmarkSuite.run_ablation`.
4. **Hindsight Credit Assignment & Counterfactual Regret**: Anna Harutyunyan et al. (*"Hindsight Credit Assignment"*, *NeurIPS*, 2019) and Lars Buesing et al. (*"Woulda, Coulda, Shoulda: Counterfactually-Guided Policy Search"*, *ICLR*, 2019) demonstrated how conditioning post-episode critics on realized hidden variables dramatically reduces credit-assignment variance—adapted to zero-rollout symbolic `belief_eval_specs` and 4-branch slot routing in `EpistemicCritic`.
5. **Reflective Program/Prompt Evolution & Verifiable Step Rewards (RLVR)**: Lakshya A. Agrawal et al. (*"GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning"*, 2025) and Mert Yuksekgonul et al. (*"Optimizing Generative AI by Backpropagating Language Model Feedback / TextGrad"*, *Nature*, 2025) pioneered structured natural-language critique over modular systems, while Zhihong Shao et al. (*"DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models / GRPO"*, 2024) established group-relative verifiable reward training served by `RLVRExporter`.

---

## Exercises

1. **Analytical (4-Branch Hindsight Counterfactual Attribution & Regret Weights)**:
   On Step 14 of a lost match, `PlannerTurnTrace` records three candidate actions $`a_1, a_2, a_3`$ with omniscient `belief_eval_specs` values $`H(a_1 \mid w^{\ast}) = +0.90`$, $`H(a_2 \mid w^{\ast}) = +0.10`$, and $`H(a_3 \mid w^{\ast}) = -0.50`$. Suppose the agent selected $`a_{\text{chosen}} = a_2`$.
   - *(a)* Compute the hindsight regret $`\rho`$ and exact clamped severity $`\text{clamp}(0.40 + 0.45\rho, 0.45, 0.95)`$.
   - *(b)* Identify the exact `(category, target_slot)` emitted by `_hindsight_counterfactual_cases` under each scenario:
     1. $`a_1 \in \text{dominated\_ids}`$, $`a_2, a_3 \in \text{surviving\_ids}`$, `used_llm = True`.
     2. $`a_1, a_2 \in \text{surviving\_ids}`$, $`a_3 \in \text{catastrophic\_ids}`$, `used_llm = True`.
     3. $`a_1, a_2 \in \text{surviving\_ids}`$, `used_llm = False`, focal priority ranked $`a_2 > a_1`$, and `brier_at_step = 0.24`.
     4. Same as (3), except `brier_at_step = 0.07`.
   - *(c)* Compute the contribution of scenario (1)'s case to `_slot_regret_weights` for `frontier_policy.py` (including the `0.25` prior baseline and $`\beta(c) = 2.0`$ hindsight boost).

2. **Systems & Security (Why Both `Rung0BehavioralGate` Stages AND Gate 4 Are Required)**:
   Consider two candidate mutations produced from `GEN0_GENOME`:
   - Mutant $`\mathcal{M}_1`$ appends `<!-- tactical note -->` and `# Reflection 1: protect Merlin` to `strategic_playbook.md`, and adds a module docstring to `leaf_evaluator.py`.
   - Mutant $`\mathcal{M}_2`$ modifies `leaf_evaluator.py` by adding `if payload.get("unseen_flag") == "xyz": return 0.99` before the final `return`.
   - *(a)* Trace which exact check inside `Rung0BehavioralGate.check` rejects $`\mathcal{M}_1`$ vs. $`\mathcal{M}_2`$, and explain why Stage A (`canonical_genome_hash`) alone would fail to stop $`\mathcal{M}_2`$.
   - *(b)* Suppose an external script bypassed `Rung0BehavioralGate`, evaluated $`\mathcal{M}_1`$ on `holdout_24`, embedded `slots` in `result.json`, and manually wrote `"changed_slots_vs_gen0": ["strategic_playbook.md"]`. Trace line-by-line how `_changed_slots_vs_gen0` in `suite/report.py` still catches the forgery at Gate 4!

3. **Analytical (Deb Feasibility Dominance & UCB + Crowding Parent Priority)**:
   Suppose a generation's candidate pool has four genomes over two objectives `(res_win, spy_win)`:
   - $`C_1`$: `score = 0.60`, `(0.80, 0.40)`, `speeches = 20, sanitizations = 1, speech_fallbacks = 0`, `pulls = 3`;
   - $`C_2`$: `score = 0.56`, `(0.52, 0.60)`, `speeches = 20, sanitizations = 0, speech_fallbacks = 1`, `pulls = 0`;
   - $`C_3`$: `score = 0.58`, `(0.66, 0.50)`, `speeches = 20, sanitizations = 0, speech_fallbacks = 0`, `pulls = 1`;
   - $`C_4`$: `score = 0.82`, `(0.85, 0.79)`, `speeches = 20, sanitizations = 2, speech_fallbacks = 1`, `pulls = 0`.
   - *(a)* Compute `clean_speech_rate`, `speech_fallback_rate`, and `FeasibilityReport` for $`C_1, C_2, C_3, C_4`$. Why is $`C_4`$ eliminated from `pareto_front` despite scoring `0.82`?
   - *(b)* Verify that $`C_1, C_2, C_3`$ are mutually non-dominated, compute their NSGA-II `_crowding_distances` across `("res_win", "spy_win")`, and compute `_select_parent` priority at `generation = 3` ($`c_{\text{UCB}} = 0.35`$). Which parent is selected next, and why?

4. **Analytical (Grouped `.py`-vs-`.md` Slot Shapley & Subadditive vs. Superadditive Interaction)**:
   - *(a)* Prove algebraically from the definitions in Section 7.6.2 that $`\phi_{\text{py}} + \phi_{\text{md}} = v_{\text{both}} - v_\emptyset`$ holds for *any* four numbers $`(v_\emptyset, v_{\text{py}}, v_{\text{md}}, v_{\text{both}})`$, regardless of whether $`I_{\text{py},\text{md}}`$ is positive, zero, or negative.
   - *(b)* Suppose `counterarc ablate` reports $`v_\emptyset = 0.50`$, $`v_{\text{py}} = 0.61`$, $`v_{\text{md}} = 0.58`$, and $`v_{\text{both}} = 0.63`$. Compute $`\phi_{\text{py}}`$, $`\phi_{\text{md}}`$, and $`I_{\text{py},\text{md}}`$, and give a concrete cognitive interpretation of why $`I_{\text{py},\text{md}} < 0`$ here.
   - *(c)* If `champion` differs from `GEN0` in **only two slots** (`frontier_policy.py` and `strategic_playbook.md`), count how many *distinct* genomes `run_ablation` evaluates across baseline, champion, LOO, AOI, `py_only`, and `md_only`—and how many calls are served directly from `_deal_cache`!

5. **Design (Extending `OfflineTraceEvaluator` to `discourse_policy.py`)**:
   Currently `OfflineTraceEvaluator.active_slots()` replays `likelihood_modulator.py`, `leaf_evaluator.py`, and `frontier_policy.py` from `payload_bank.json`. Design a fourth zero-LLM replay stream `ReplayDiscourseRecord` for `discourse_policy.py`:
   - *(a)* Which fields from `SpeechTurnTrace` and subsequent `gap_closed` (`cover_exposure`) / `commitment_budget_contradiction` post-mortem events would you harvest into `payload_bank["discourse_policy.py"]`?
   - *(b)* Write a proper bounded offline loss function $`\mathcal{L}_{\text{discourse}} \in [0, 1]`$ that rewards high assertiveness/persuasion when cover survived to match end while penalizing high `assertiveness` or `commitment_budget` on turns that preceded a `cover_exposure` or self-contradiction—without allowing the trivial degenerate policy `assertiveness = 0, commitment_budget = 0` everywhere to achieve optimal score!

---

## Implementation Pointers

- **Online cognitive trace records (`EpisodeCognitiveTrace`, `PlannerTurnTrace` with `belief_eval_specs` & `leaf_payloads`, `SpeechTurnTrace`, `PreflightAttemptTrace`)**: [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- **4-branch hindsight omniscient counterfactual & filtered dual gap-trajectory critic (`EpistemicCritic`, `CritiqueReport`)**: [`src/counterarc/critic/postmortem.py`](../../src/counterarc/critic/postmortem.py)
- **Dense per-step verifiable reward JSONL exporter (`RLVRExporter`, `StepReward`, `step_reward_from_scorecard`)**: [`src/counterarc/critic/rlvr_export.py`](../../src/counterarc/critic/rlvr_export.py)
- **Rung-0 zero-token behavioral equivalence gate (`Rung0BehavioralGate`, `canonical_genome_hash`, `canonical_changed_slots`, `normalized_python_ast_hash`)**: [`src/counterarc/archive/rung0_gate.py`](../../src/counterarc/archive/rung0_gate.py)
- **Immutable Meta-Harness filesystem archive (`TraceArchive`, `payload_bank.json`, `rejected_diffs.jsonl`) & reflective proposer (`MetaHarnessProposer`)**: [`src/counterarc/archive/store.py`](../../src/counterarc/archive/store.py), [`src/counterarc/archive/proposer.py`](../../src/counterarc/archive/proposer.py)
- **Deb feasibility-first `EvolutionBackend` protocol (`FeasibilityReport`, `evaluate_batch_feasibility`)**: [`src/counterarc/optimizers/protocol.py`](../../src/counterarc/optimizers/protocol.py)
- **UCB + NSGA-II crowding multi-child `LocalParetoBackend` & `.py`/`.md`-interleaved isolated `GepaEvolutionBackend`**: [`src/counterarc/optimizers/local_pareto.py`](../../src/counterarc/optimizers/local_pareto.py), [`src/counterarc/optimizers/gepa_backend.py`](../../src/counterarc/optimizers/gepa_backend.py)
- **Zero-LLM offline trace-replay OPE (`OfflineTraceEvaluator`) & stratified LHS + Separable CMA-ES (`ParamsTuner`)**: [`src/counterarc/optimizers/offline_ope.py`](../../src/counterarc/optimizers/offline_ope.py), [`src/counterarc/optimizers/params_tuner.py`](../../src/counterarc/optimizers/params_tuner.py)
- **Declarative `EnvironmentPackage`, lazy `PluginRegistry`, unified `BenchmarkSuite` (`run_ablation`, `_batch_from_deals` payload harvesting), and 6-gate `report.py` (`build_report`, `validate_report_record`)**: [`src/counterarc/suite/package.py`](../../src/counterarc/suite/package.py), [`src/counterarc/suite/registry.py`](../../src/counterarc/suite/registry.py), [`src/counterarc/suite/harness.py`](../../src/counterarc/suite/harness.py), [`src/counterarc/suite/report.py`](../../src/counterarc/suite/report.py), [`scripts/generate_benchmark_tables.py`](../../scripts/generate_benchmark_tables.py)

---

**Previous**: [Chapter 6 — Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory](ch06_league_evaluation_and_game_theory.md) | **Next**: [Chapter 8 — Case Study: The Avalon Imperfect-Information Benchmark](ch08_case_study_avalon_plugin.md)
