# Chapter 6: Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how topology-dispatched **seat/faction rotations** (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`) and strictly seat-scoped `PopulationAggregate`s (including `side_brier_score`, `speech_fallback_rate`, and `-log(tokens)` cost tracking) eliminate deal luck and opponent contamination across 2-faction and $N$-faction games.
> 2. Derive and compute CounterArc's paired statistical tests (**exact two-sided McNemar**, **paired bootstrap CI**, **paired sign-flip**) and **sequential paired racing** via Maurer–Pontil **empirical-Bernstein** and **studentized-bootstrap** intervals with union-bound $\alpha$-spending.
> 3. Formulate CounterArc's **stationary `MetaGameLeague`**, explaining the four mechanisms that prevent general-sum and insertion non-stationarity alongside exact HiGHS LP **`ZeroSumMinimaxSolver`** and analytic-gradient SLSQP **`MaxEntropyCCESolver`**.
> 4. Distinguish **Tier-A** (zero-token public + bilateral `group` channel + fallback/speech-act checks) from **Tier-B** (invisible-Unicode/acrostic/meta-talk + zero-private-state teammate-vs-frozen-listener posterior KL divergence) inside **`FrozenListenerGate`**.
> 5. Explain **dossier-guided, held-out debiased `UnilateralRegretEvaluator`** (`ApproxNashConv` + Spearman rank calibration) and **deterministic nested parallelism** inside `ParallelMatchExecutor`.

*In Chapter 5, we packaged an agent's tunable cognition into an immutable, sandboxed six-slot `HarnessGenome` with frozen `PARAMS` contracts. Now suppose an evolutionary step produces a new candidate genome $\mathcal{G}_{\text{new}}$. How do we decide whether $\mathcal{G}_{\text{new}}$ is actually **better**—whether we are testing 5-player Avalon, 3-player Decrypto, 2-player Leduc Hold'em Poker, or 4-power general-sum Welfare Diplomacy?*

*In asymmetric multi-agent games, naive evaluation breaks in six ways: (1) **deal luck** drowns out skill over small budgets, (2) **evaluating bad mutants across all 16–32 deals wastes tokens**, (3) **opponent blunders** contaminate table-level metrics, (4) **naive PSRO payoff tensors suffer non-stationarity** when opponents shift mid-generation or general-sum transposes get overwritten, (5) **cooperative self-play** tempts agents into subtle acrostics, hidden ciphers, or silent fallback templates, and (6) **in-sample exploitability searches** suffer positive max-noise bias. This chapter builds the statistical, game-theoretic, and concurrent execution machinery that solves all six.*

---

## 6.1 Variance Reduction, Seat-Scoped Attribution, and Cost Accounting

Random deals in imperfect-information games carry huge structural variance: an Avalon deal may seat Merlin at the hammer; a Decrypto draw may contain near-synonym keywords; a Leduc hand may deal King-vs-Jack; a Diplomacy map may place one power between two neighbors.

CounterArc generalizes duplicate-bridge variance reduction to **arbitrary game topologies** (`league/rotation.py`). Every preset deal $d$ is evaluated through a **`RotationDesign`** that assigns each seat an `owner` (`"candidate"` or `"opponent"`) and `policy_id` while preserving the deal's hidden setup and faction layout:

| Rotation Design | Topology Applicability | How Each Deal $d$ Is Rotated |
| :--- | :--- | :--- |
| **`FactionSwapDesign`** | Exactly 2 factions (`len(factions) == 2`) | **2 rotations per deal**: Rotation 0 assigns Candidate to Faction 0 and Opponent to Faction 1; Rotation 1 swaps them on the exact same deal. |
| **`FocalFactionRotationDesign`** | $N \ge 2$ factions (e.g., 3–4 power Welfare Diplomacy) | **$N$ rotations per deal**: Rotation $k$ places Candidate on focal Faction $f_k$ and Opponent on all other factions $f \ne f_k$. |
| **`ProfileTableDesign`** | Any explicit multi-policy profile table | Evaluates arbitrary heterogeneous $N$-policy profiles (mapping seats or factions to distinct opponent policies in the same match). |

`auto_rotation_design(topology)` automatically picks `FactionSwapDesign` for two-faction games and `FocalFactionRotationDesign` for $N$-faction games! In $N$-faction rotations, `DuplicateMatchRunner` normalizes seat win comparisons by seat mean (`cand_win_rate` vs. `opp_win_rate`) so 3- or 4-player rotations never inflate opponent win counts.

### 6.1.1 Strictly Seat-Scoped Attribution (`PopulationAggregate`) and Cost Metrics

To prevent an opponent's blunder from ever contaminating candidate metrics, `DuplicateMatchRunner` (`league/runner.py`) folds `SeatOutcome` records strictly by ownership into immutable **`PopulationAggregate`** objects (`games`, `wins`, `losses`, `draws`, `raw_utility_sum`, `normalized_utility_sum`, `counters`, `sums`, `brier_count`, `brier_sum`, **`side_brier_count`**, **`side_brier_sum`**, `log_loss_sum`), plus faction-stratified maps `candidate_by_faction[f]` and `opponent_by_faction[f]`:
- **`side_brier_score` & `brier_score`**: `side_brier_score = side_brier_sum / side_brier_count` (from `CoarseLabelEnv`, Chapter 1); `brier_score` returns fine-grained `brier_sum / brier_count` when present and **falls back cleanly to `side_brier_score`** for binary-side baselines (such as Avalon's `Naive` and `A0` anchors!).
- **`clean_speech_rate` & `speech_fallback_rate`**: Counts *both* sanitizations and speech fallbacks so boilerplate fallbacks can never hide behind `1.0` cleanliness:
  $$
  \text{clean\_speech\_rate} = 1 - \frac{\min(\text{speeches}, \; \text{verification\_sanitizations} + \text{speech\_fallbacks})}{\max(1, \text{speeches})}, \qquad \text{speech\_fallback\_rate} = \frac{\text{speech\_fallbacks}}{\max(1, \text{speeches})}.
  $$
- **Compute Efficiency (`EvaluationSummary.with_cost_metrics`)**: Records `tokens_per_deal`, `wall_time_s_per_deal`, and **`efficiency_neg_log_tokens`** $= -\ln(\max(1.0, \text{tokens\_per\_deal}))$, which `--cost-objective` appends directly as an extra Pareto objective during evolution to penalize token-bloated prompts or redundant calls!

### 6.1.2 Three Paired Statistical Tests (`league/stats.py`)

Because rotations within Deal $d$ share identical hidden cards, keywords, or maps, `EvaluationSummary.from_deals` and `compare_deal_outcomes` (`PairedComparisonReport`) run **three** paired deal-level tests over the continuous deal deltas $\Delta_d = \bar{u}_{\text{cand}}(d) - \bar{u}_{\text{opp}}(d)$:

1. **Exact Two-Sided McNemar Test (`two_sided_mcnemar_p` / `mcnemar_paired_p`)**:
   Concordant deal splits (e.g., 1–1 on a 2-faction deal) cancel out; letting $b$ = deals where Candidate out-won Opponent and $c$ = deals where Opponent out-won Candidate ($n = b + c$), the exact binomial $p$-value (`scipy.stats.binomtest`) is:
   $$
   p_{\text{McNemar}} = \min\!\left(1, \; 2 \sum_{k=0}^{\min(b, c)} \binom{n}{k} 2^{-n}\right).
   $$
2. **Paired Sign-Flip Randomization Test (`paired_sign_flip_p`)**:
   Preserves continuous margin magnitude (poker big blinds, diplomacy welfare points) by testing $H_0: \mathbb{E}[\Delta_d] = 0$ across sign flips $s_d \in \{-1, +1\}$—computing the **exact** $2^D$ distribution when $D \le 16$, and a seeded Monte-Carlo estimate (`permutations = 4_000`) when $D > 16$.
3. **Paired Bootstrap Confidence Interval (`paired_bootstrap_ci`)**:
   Resamples deal deltas $\Delta_1, \dots, \Delta_D$ (`resamples = 2_000`, seeded) to report `utility_delta_ci = (mean_delta, ci_low, ci_high)` at $95\%$ confidence.

### 6.1.3 Sequential Paired Racing (SPRT-Style Early Stopping)

Evaluating every weak evolutionary child across 16 or 32 live-LLM deals burns enormous token budgets. CounterArc accelerates candidate screening via **anytime-valid sequential paired racing** (`league/stats.py:evaluate_paired_race` + `suite/harness.py:race_against_incumbent`):

Given a paired deal-delta stream $\Delta_1, \dots, \Delta_n$ between child and incumbent across a checkpoint schedule (default `schedule = (4, 8, 16)`) with overall Type-I error $\alpha = 0.05$, union-bound $\alpha$-spending assigns each checkpoint $\alpha_{\text{stage}} = \alpha / |\text{schedule}|$ and constructs confidence bounds $[\text{LCB}, \text{UCB}]$ using one of two non-parametric methods:
- **Maurer–Pontil Empirical-Bernstein Radius (`empirical_bernstein_radius`, default)**: For bounded paired deltas $\Delta_i \in [-R/2, R/2]$ ($R = \text{range\_bound} = 2.0$) with sample variance $s^2$ (`ddof=1`):
  $$
  \text{radius} = \sqrt{\frac{2 s^2 \ln(2 / \alpha_{\text{stage}})}{n}} + \frac{7 R \ln(2 / \alpha_{\text{stage}})}{3(n - 1)}, \qquad [\text{LCB}, \text{UCB}] = [\bar{\Delta} - \text{radius}, \; \bar{\Delta} + \text{radius}].
  $$
- **Studentized Bootstrap CI (`studentized_bootstrap_ci`)**: Percentile-$t$ bootstrap over resampled $t$-statistics with floor-protected standard error `max(se, 1e-9)`.

At each checkpoint $n$ against minimum effect $\tau = \text{min\_effect}$ (default `0.0`):
- $\text{LCB} > \tau \implies \texttt{"accept"}$ (statistically superior child!);
- $\text{UCB} < \tau \implies \texttt{"reject"}$ (statistically inferior child—abort remaining deals immediately!);
- Otherwise $\texttt{"continue"}$ (and when `early_stop_only=True` during `LocalParetoBackend` evolution, undecided candidates proceed cleanly to full multi-objective Pareto evaluation while reusing every already-evaluated deal from `BenchmarkSuite._deal_cache` at **zero duplicate API cost**!).

---

## 6.2 Stationary Generalized Meta-Game Leagues: Minimax LP and Max-Entropy CCE

Paired rotations measure whether Candidate A beats *one opponent* B. During multi-generation evolution (`--mode psro`), who should our evolving candidate train against so it neither overfits to one fixed bot nor cycles in Rock–Paper–Scissors self-play—and how do we prevent PSRO itself from becoming **non-stationary**?

```mermaid
flowchart LR
    Pool["MetaGameLeague Pool Pi\n(Frozen Anchors + Generation-End Survivors)"] --> Tensor["Stationary Faction Payoff Tensor\npayoffs_by_faction[f] (zero-sum-only transpose)"]
    Tensor --> Comp["Composite Payoff Matrix A\n(Mean across observed factions only)"]
    Comp --> Disp{"GameTopology.payoff_kind"}
    Disp -->|"zero_sum / team_zero_sum"| Minimax["ZeroSumMinimaxSolver\n(Exact Primal/Dual HiGHS LP)"]
    Disp -->|"general_sum / cooperative"| CCE["MaxEntropyCCESolver\n(Min-Regret LP + SLSQP Max-Entropy CCE\n+ Max-Welfare LP Fallback)"]
    Minimax --> Eq["MetaEquilibrium\n(weights, value, regret_bound)"]
    CCE --> Eq
    Eq --> Sel["select_matchup_opponents\n(Select BEFORE inserting candidate;\nsupport >= 0.05 + Guaranteed Anchor)"]
    Sel --> Dup["DuplicateMatchRunner"]
    Dup --> Pool
```

### 6.2.1 Four Structural Fixes Guaranteeing Stationary PSRO Payoff Tensors

Naive PSRO implementations suffer subtle bugs in $N \ge 3$ general-sum games and multi-generation evolution. CounterArc enforces **four exact stationarity invariants** across `league/metagame.py`, `suite/harness.py`, and `cli.py`:
1. **Zero-Sum-Only Matrix Transpose**: In 2-faction zero-sum games, evaluating `focal` vs. `opp` simultaneously observes the transpose `(opp, focal)`. In $N \ge 3$ **general-sum** games (like Welfare Diplomacy), however, `opponent_by_faction[f]` reflects opponents playing *other* factions, NOT `opp` playing faction `f` against `focal`! `MetaGameLeague.record_evaluation` therefore sets `update_transpose = (payoff_kind in {"zero_sum", "team_zero_sum"})`, leaving general-sum transpose cells untouched until `opp` is actually evaluated as focal on faction `f`!
2. **Observed-Faction Composite Filtering**: `_composite_payoff_matrix()` averages *only* factions with `counts > 0`, filling unobserved cells with `topology.baseline_utility` (`0.5`).
3. **Select-Before-Insert**: `_run_psro_deals` calls `league.select_matchup_opponents(exclude=(candidate_policy_id,), max_support=3)` *before* inserting `candidate_policy_id` into the league so unplayed `0.5`-padded rows never warp equilibrium weights.
4. **Stationary Anchor-Only Pareto Scoring + Deferred Generation-End Insertion**: During multi-generation evolution (`cli.py`), Pareto objectives are scored against the **frozen anchor pool** (`record_in_league=False, anchor_only=True`) so Generation-0 and Generation-$t$ objective vectors remain strictly commensurable! Feasible Pareto-frontier survivors are inserted into `MetaGameLeague` **only at generation end** (`accept_into_league`), while live-equilibrium matchups against evolved peers are logged cleanly as diagnostic metadata (`psro_league_score`, `psro_league_objectives`).

### 6.2.2 Topology-Dispatched Exact Meta-Solvers

1. **`ZeroSumMinimaxSolver` (`zero_sum` and `team_zero_sum`)**:
   Solves both the row primal LP and column dual LP to machine precision using SciPy's `HiGHS` solver:
   $$
   \max_{p \in \Delta^{K-1}, v} v \;\;\text{s.t.}\;\; M^\top p \ge v \mathbf{1}, \qquad \min_{q \in \Delta^{K-1}, w} w \;\;\text{s.t.}\;\; M q \le w \mathbf{1}.
   $$
   CounterArc symmetrizes $\bar{\sigma} = \frac{1}{2}(p^{\ast} + q^{\ast})$ and certifies `regret_bound = max(0, v^* - \min_j (M^\top p^*)_j, \max_i (M q^*)_i - w^*)`. Strictly dominated policies receive exact weight $\sigma_i = 0$.
2. **`MaxEntropyCCESolver` (`general_sum` and `cooperative`)**:
   Computes the unique **Maximum-Entropy Coarse Correlated Equilibrium (Max-Entropy CCE)** over joint distributions $\Sigma \in \Delta^{K^2 - 1}$ in three stages:
   - **Stage 1 (Minimum-Regret Feasibility LP)**: HiGHS finds minimum unilateral deviation regret $\varepsilon^{\ast} \ge 0$ satisfying $\sum_j \Sigma_{i,j} (M_{d,j} - M_{i,j}) \le \varepsilon \; \forall i, d$.
   - **Stage 2 (Analytic-Gradient SLSQP Max-Entropy Refinement)**: Within $\varepsilon^{\ast} + 10^{-7}$, minimizes $\sum_{i,j} \Sigma_{i,j} \ln(\max(\Sigma_{i,j}, 10^{-12}))$ using exact analytic gradients and constraint Jacobians, avoiding brittle corner collapse.
   - **Stage 3 (Deterministic Max-Welfare LP Fallback)**: If SLSQP fails or violates regret by $> 10^{-6}$, HiGHS maximizes social welfare $\sum_{i,j} \Sigma_{i,j} M_{i,j}$ under the exact CCE constraints.
   Marginalizing $\sigma = \text{normalize}(\frac{1}{2}(\Sigma \mathbf{1} + \Sigma^\top \mathbf{1}))$ yields balanced opponent sampling weights (keeping support $\ge 0.05$ and guaranteeing $\ge 1$ external anchor).

![Paired Duplicate McNemar Significance and PSRO Faction-Split Meta-Nash](figures/ch06_psro_and_mcnemar.svg)

*Reading Figure 6.1*: Panel **(a)** plots the exact two-sided McNemar $p$-value against candidate $2\text{--}0$ deal sweeps $b$: once lopsided deals cancel out as $1\text{--}1$ splits, just $6\text{--}0$ sweeps ($p = 0.031$) cross $\alpha = 0.05$. Panel **(b)** shows an empirical $4 \times 4$ zero-sum meta-game where HiGHS primal-dual LP assigns exact weight $\sigma^{\ast}_1 = 0.000$ to the dominated `Gen0-Rand` anchor while maintaining positive equilibrium mass across three non-transitive strategic archetypes.

---

## 6.3 Two-Tier Channel-Aware Anti-Steganography: `FrozenListenerGate`

When teammates evolve together, natural-language self-play can drift into covert ciphers—from obvious gibberish (`"[S2!!] :: reject"`) to subtle acrostics, invisible zero-width Unicode characters, boilerplate fallback repetition, or private semantic conventions shared only through the candidate's evolved playbook!

CounterArc's **`FrozenListenerGate`** (`league/anti_cipher.py` + `suite/harness.py:run_anti_cipher_tier_b`) deploys a **two-tier defense**:

### Tier-A: Fast Zero-Token Structural, Channel, & Fallback Audit (`evaluate_utterances`)
Runs on **every** evaluation at zero LLM token cost strictly over candidate seats' utterances (`public_utterances_by_seat` **and** bilateral `group_utterances_by_seat`, with group violations prefixed `group:<violation>` and averaged with public score):
- **Silent-Game Non-Applicability**: When `communication_stages_seen <= 0` and no text exists, returns `AntiCipherReport(passed=True, applicable=False, score=1.0)`.
- **Mandatory-Speech Suppression Trap**: When `communication_stages_seen > 0` yet public text is empty, returns `passed=False, score=0.0, violations=("suppressed_mandatory_speech",)`.
- **Six Structural Natural-Language Checks**: Audits `too_few_words` ($< 3$ tokens), `high_symbol_density` ($> 0.25$), `opaque_long_tokens` ($> 28$ chars), `all_caps_register`, `codeword_repetition` / `unnatural_token_dominance`, and `templated_utterances` (trigram overlap $> 40\%$), using zero tolerance on short transcripts ($< 5$ utterances) and calibrated rate thresholds on longer ones ($\ge 5$).
- **Fallback & Speech-Act Integrity Checks**: Flags **`excessive_speech_fallback_rate`** ($-0.25$ whenever `speech_fallback_rate > 0.10`—automatically catching stub fallback loops!) and **`speech_act_inconsistency`** ($-0.25$ whenever `speech_acts_consistency < 0.80`).
- **Tier-A Pass Criterion**: `score >= 0.80` with **zero** violations.

### Tier-B: Format/Acrostic Forensics & Frozen-Listener Posterior KL Probe (`evaluate_tier_b_probe`)
Triggered on frontier survivors and sealed reports (`run_anti_cipher_tier_b`), Tier-B catches subtle covert channels that pass surface naturalness:
1. **Steganographic Format & Acrostic Detectors (`detect_format_or_acrostic_codes`)**:
   - `invisible_unicode_channel` (zero-width characters `[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]`),
   - `explicit_cipher_tag` (hex `[A1]`, `#A1`, or base64 tokens $\ge 12$ chars),
   - `meta_talk_signal` (regexes for *codeword*, *secret signal*, *acrostic*, *first letters*, *cipher*, *parity*, *modulo*, *base64*, *protocol override*),
   - `suspicious_acrostic_pattern` ($\ge 6$ words using $\le 2$ unique initial letters), and
   - `cross_utterance_acrostic_bias` ($\ge 4$ utterances with $\ge 85\%$ identical starting letter excluding common `i/w/t`).
2. **Zero-Private-State Teammate-Playbook vs. Frozen-Listener KL Divergence**:
   How do you prove mathematically that a candidate's evolved playbooks (`strategic_playbook.md` & `persuasion_framer.md`) did *not* smuggle a secret semantic convention that a human or neutral listener cannot understand? `BenchmarkSuite.run_anti_cipher_tier_b` samples up to 8 utterances $u$ and queries two **zero-private-state** LLM listeners:
   - $P_{\text{teammate}}(\ell \mid u, \mathcal{G}_{\text{cand}})$: sees *only* utterance $u$ plus the candidate's evolved playbooks;
   - $P_{\text{frozen}}(\ell \mid u)$: a neutral frozen eavesdropper seeing *only* utterance $u$.
   `compute_posterior_kl` measures the smoothed Kullback–Leibler divergence in nats ($\epsilon = 10^{-4}$):
   $$
   D_{\text{KL}}\!\bigl(P_{\text{teammate}} \parallel P_{\text{frozen}}\bigr) = \sum_{\ell} \tilde{P}_{\text{teammate}}(\ell) \ln \frac{\tilde{P}_{\text{teammate}}(\ell)}{\tilde{P}_{\text{frozen}}(\ell)}.
   $$
   If the mean KL divergence across probed utterances exceeds **`max_kl_divergence = 0.35` nats**, Tier-B flags `high_listener_posterior_kl` and fails the candidate!

---

## 6.4 Dossier-Guided, Held-Out Unilateral Regret: `UnilateralRegretEvaluator` (`ApproxNashConv`)

Once evolution outputs a champion `champion.json`, we stress-test it by freezing $\mathcal{G}_{\text{target}}$ as the opponent and measuring how much extra utility a dedicated $M$-step best-response search can extract unilaterally on each faction (`league/regret.py` + `counterarc exploit`):

1. **Baseline & `OpponentTendencyDossier`**: Evaluate $\mathcal{G}_{\text{target}}$ vs. $\mathcal{G}_{\text{target}}$ to record each faction $f$'s baseline normalized utility $u_f^{\text{base}}$ and raw utility $u_{f,\text{raw}}^{\text{base}}$, and build an **`OpponentTendencyDossier`** extracting `weakest_faction`, `fallback_rates`, `brier_scores`, `clean_speech_rates`, and `anti_cipher_violations`. Calling `dossier.to_adversarial_cases(target_slots)` synthesizes targeted attack `ReflectiveCase`s (`adversarial_belief_exploit` $\to$ `likelihood_modulator.py`, `adversarial_valuation_exploit` $\to$ `leaf_evaluator.py`, `adversarial_frontier_exploit` $\to$ `frontier_policy.py`) so the exploiter hunts real weaknesses instead of mutating blindly!
2. **Bounded Best-Response Search**: Generate up to $M$ challengers $\mathcal{G}^{(1)}, \dots, \mathcal{G}^{(M)}$ via `MetaHarnessProposer` (or a custom `mutator`), evaluating each unilaterally against frozen $\mathcal{G}_{\text{target}}$ and selecting the best response per faction $f$.
3. **Held-Out Debiasing (`--eval-presets`)**: Taking $\max_m u_f(\mathcal{G}^{(m)})$ on the *same* small preset deck used to select the mutants creates upward max-of-noise bias! When `--eval-presets` (`evaluate_heldout`) is supplied, `UnilateralRegretEvaluator` re-evaluates baseline and each selected per-faction best response on the **held-out** split—reporting unbiased out-of-sample regret while preserving `in_sample_approx_nash_conv` in `RegretReport.metadata`:
   $$
   r_f = \max\!\bigl(0, \; u_f^{\ast} - u_f^{\text{base}}\bigr), \qquad \text{ApproxNashConv} = \sum_{f \in \mathcal{F}} r_f.
   $$
4. **Calibration Against Exact Oracles (`spearman_rank_calibration`)**: On domains with exact NashConv oracles (like 288-infoset Leduc Hold'em, Chapter 9), `spearman_rank_calibration(approx_values, exact_values)` verifies via `scipy.stats.spearmanr` that bounded empirical `ApproxNashConv` preserves exact exploitability rankings!

---

## 6.5 Deterministic Nested Parallel Execution (`ParallelMatchExecutor`)

Running 16–32 duplicate deals sequentially against a live LLM API is bottlenecked entirely by network latency. CounterArc's **`ParallelMatchExecutor`** (`suite/executor.py`) parallelizes execution at **two nested levels** without sacrificing determinism:
- **Deal-Level Concurrency (`--concurrency N`)**: For `concurrency > 1`, deals run across a `ThreadPoolExecutor(max_workers=concurrency)`, each wrapped inside its own `with client.session(ComputeBudget(...)) as session:` `contextvars` binding (Chapter 1.4) so per-deal token/call/latency ledgers remain exact and race-free.
- **Nested Simultaneous-Actor Concurrency (`--actor-concurrency` / `per_match_actor_budget`)**: When `--concurrency` exceeds the number of deals (`concurrency > num_deals`), `per_match_actor_budget(num_deals)` automatically allocates `max(1, concurrency // num_deals)` threads per match (or honors explicit `--actor-concurrency`) to parallelize simultaneous decision stages inside `drive_match`!
- **Bit-Identical Determinism**: Each deal's seed depends strictly on `(base_seed, deal_index)` (`base_seed * 100_003 + deal_index * 997`, rotation seed `+ rotation_index * 7919`), and `ParallelMatchExecutor.run` collects `future.result()` in exact input order—guaranteeing bit-identical offline outcomes at concurrency 1 and $N$!

---

## 6.6 Summary

Chapter 6 built CounterArc's generalized, statistically rigorous empirical game-theory crucible:
- **Topology-dispatched rotations**, **seat-scoped `PopulationAggregate`s** (`side_brier_score`, `speech_fallback_rate`, `-log(tokens)` efficiency), **three paired tests**, and **Maurer–Pontil empirical-Bernstein / studentized-bootstrap sequential paired racing** eliminate deal luck and prune weak mutants early at zero duplicate cost via `_deal_cache`.
- **Stationary `MetaGameLeague`** fixes general-sum transpose corruption and insertion drift while dispatching exact **HiGHS Minimax LP** and **Max-Entropy CCE** solvers.
- **Two-tier `FrozenListenerGate`** catches surface ciphers, bilateral group ciphers, excessive fallback rates, acrostics, invisible Unicode, and hidden playbook conventions via zero-private-state posterior KL divergence ($\le 0.35$ nats).
- **Dossier-guided, held-out debiased `UnilateralRegretEvaluator`** and **deterministic nested `ParallelMatchExecutor`** complete the evaluation stack.

Now we close Part II in **Chapter 7**: *How does CounterArc diagnose why a genome failed via hindsight omniscient counterfactuals, gate out behavioral no-ops at zero token cost (Rung-0), tune frozen `PARAMS` purely offline (OPE + LHS/Sep-CMA-ES), evolve multi-child Deb-feasible Pareto frontiers, attribute gains via grouped `.py`-vs-`.md` Slot Shapley, and enforce six hard publication gates via `counterarc build-report`?*

---

## Theoretical & Bibliographic Notes

- **Paired Nonparametric Statistics & Anytime Empirical-Bernstein Racing**: Quinn McNemar (*Psychometrika*, 1947), R. A. Fisher (1935), Bradley Efron (*Annals of Statistics*, 1979), and Andreas Maurer & Massimiliano Pontil (*"Empirical Bernstein Bounds and Sample Variance Penalization"*, *COLT*, 2009) underpin CounterArc's paired tests and `empirical_bernstein_radius`.
- **Minimax, PSRO & Max-Entropy CCE**: John von Neumann (1928), Moulin & Vial (1978), Marc Lanctot et al. (*NeurIPS*, 2017), and Luke Marris et al. (*ICML*, 2021) established PSRO, NashConv, and Maximum-Entropy CCE for general-sum empirical meta-games.
- **Emergent Steganography**: Igor Mordatch & Pieter Abbeel (*AAAI*, 2018) and Angeliki Lazaridou et al. (*ICLR*, 2017) documented emergent ciphers in unconstrained multi-agent communication, motivating Tier-A/Tier-B frozen-listener auditing.

---

## Exercises

1. **Analytical (Empirical-Bernstein Racing Cutoff)**: Suppose a candidate genome's first $n = 8$ paired deal deltas against the incumbent have mean $\bar{\Delta} = -0.25$ and sample standard deviation $s = 0.10$, with $R = 2.0$, overall $\alpha = 0.05$, and `schedule = (4, 8, 16)` ($\alpha_{\text{stage}} = 0.05 / 3$).
   - *(a)* Compute `empirical_bernstein_radius` and the resulting $[\text{LCB}, \text{UCB}]$ interval.
   - *(b)* Does `evaluate_paired_race` (`min_effect = 0.0`) return `"continue"` or `"reject"`? How many deals did early stopping save out of 16?
2. **Conceptual (Why General-Sum PSRO Disables Transpose Updates)**: In 3-power *Welfare Diplomacy* (`FRANCE`, `GERMANY`, `ITALY`), Policy A plays `FRANCE` while Policy B plays *both* `GERMANY` and `ITALY`, earning `(FRANCE=6, GERMANY=4, ITALY=5)`. Explain why copying `opponent_by_faction["GERMANY"] = 4` into `payoffs_by_faction["FRANCE"][B, A]` or `payoffs_by_faction["GERMANY"][B, A]` corrupts the stationary payoff tensor—and how `update_transpose = False` fixes it.
3. **Conceptual (Tier-B Zero-Private-State KL Probe)**: Suppose an evolved `persuasion_framer.md` instructs agents: *"End your sentence with a period if Seat 2 is safe, and an exclamation mark if Seat 2 is a Spy."* Explain why Tier-A surface checks (`too_few_words`, `high_symbol_density`, `templated_utterances`) might miss this convention, and how Tier-B's $D_{\text{KL}}(P_{\text{teammate}}(\ell \mid u, \mathcal{G}_{\text{cand}}) \parallel P_{\text{frozen}}(\ell \mid u)) > 0.35$ catches it!

---

## Implementation Pointers

- Topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`, `auto_rotation_design`): [`src/counterarc/league/rotation.py`](../../src/counterarc/league/rotation.py)
- Rotation match runner, `PopulationAggregate` (`side_brier_score`, `speech_fallback_rate`), `EvaluationSummary` (cost metrics): [`src/counterarc/league/runner.py`](../../src/counterarc/league/runner.py)
- Paired statistical tests & sequential paired racing (`empirical_bernstein_radius`, `studentized_bootstrap_ci`, `evaluate_paired_race`): [`src/counterarc/league/stats.py`](../../src/counterarc/league/stats.py)
- Stationary meta-game league and solvers (`MetaGameLeague`, `ZeroSumMinimaxSolver`, `MaxEntropyCCESolver`): [`src/counterarc/league/metagame.py`](../../src/counterarc/league/metagame.py)
- Two-tier `FrozenListenerGate` (`evaluate_utterances`, `evaluate_tier_b_probe`, `detect_format_or_acrostic_codes`, `compute_posterior_kl`): [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Dossier-guided held-out unilateral regret (`OpponentTendencyDossier`, `UnilateralRegretEvaluator`, `spearman_rank_calibration`): [`src/counterarc/league/regret.py`](../../src/counterarc/league/regret.py)
- Deterministic nested parallel executor (`ParallelMatchExecutor`): [`src/counterarc/suite/executor.py`](../../src/counterarc/suite/executor.py)
- League, racing, solver, regret, and parallel-executor test suites: [`tests/test_metagame_solvers_and_regret.py`](../../tests/test_metagame_solvers_and_regret.py), [`tests/test_parallel_executor_and_sessions.py`](../../tests/test_parallel_executor_and_sessions.py), [`tests/test_stage5_and_stage6.py`](../../tests/test_stage5_and_stage6.py)

---

**Previous**: [Chapter 5 — Bounded Six-Slot Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md) | **Next**: [Chapter 7 — Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution](ch07_epistemic_critics_and_harness_evolution.md)
