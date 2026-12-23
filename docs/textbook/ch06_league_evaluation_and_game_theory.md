# Chapter 6: Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how topology-dispatched **seat/faction rotations** (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`) and strictly seat-scoped `PopulationAggregate`s eliminate deal luck and opponent contamination across 2-faction and $N$-faction games.
> 2. Derive and compute the three paired statistical tests over duplicate deals: **exact two-sided McNemar**, **paired bootstrap confidence intervals**, and **exact/Monte-Carlo paired sign-flip randomization**.
> 3. Formulate CounterArc v2's **`MetaGameLeague`**, contrasting exact primal-dual HiGHS LP **`ZeroSumMinimaxSolver`** (for `zero_sum`/`team_zero_sum`) with **`MaxEntropyCCESolver`** (minimum-regret LP + analytic-gradient SLSQP maximum-entropy Coarse Correlated Equilibrium for `general_sum`/`cooperative`).
> 4. Explain how channel-aware **`FrozenListenerGate`** detects emergent steganography and suppressed mandatory speech strictly from candidate seats' public utterances.
> 5. Define generalized per-faction unilateral regret (**`UnilateralRegretEvaluator`** / `ApproxNashConv`) and explain how **`ParallelMatchExecutor`** guarantees deterministic bit-identical offline execution across `--concurrency N`.

*In Chapter 5, we packaged an agent's tunable cognition into an immutable, sandboxed six-slot `HarnessGenome`. Now suppose an evolutionary step produces a new candidate genome $\mathcal{G}_{\text{new}}$. How do we decide whether $\mathcal{G}_{\text{new}}$ is actually **better**—whether we are testing 5-player Avalon, 3-player Decrypto, 2-player Leduc Hold'em Poker, or 4-power general-sum Welfare Diplomacy?*

*In asymmetric multi-agent games, naive evaluation breaks in five ways: (1) **deal luck** drowns out genuine skill over small budgets, (2) **opponent blunders** contaminate table-level metrics, (3) **training against one opponent** breeds brittle specialists or Rock–Paper–Scissors cycles, (4) **binary zero-sum minimax fails in $N$-player general-sum worlds** where cooperation creates positive-sum surplus, and (5) **cooperative self-play** tempts agents into steganographic shorthand or silent speech suppression. This chapter builds the statistical, game-theoretic, and concurrent execution machinery that solves all five.*

---

## 6.1 Variance Reduction and Fair Attribution: Topology-Aware Rotations

Random deals in imperfect-information games carry huge structural variance: an Avalon deal may seat Merlin at the hammer; a Decrypto draw may contain near-synonym keywords; a Leduc hand may deal King-vs-Jack; a Diplomacy map may place one power between two neighbors.

CounterArc v2 generalizes duplicate-bridge variance reduction to **arbitrary game topologies** (`league/rotation.py`). Every preset deal $d$ is evaluated through a **`RotationDesign`** that assigns each seat an `owner` (`"candidate"` or `"opponent"`) and `policy_id` while preserving the deal's hidden setup and faction layout:

| Rotation Design | Topology Applicability | How Each Deal $d$ Is Rotated |
| :--- | :--- | :--- |
| **`FactionSwapDesign`** | Exactly 2 factions (`len(factions) == 2`) | **2 rotations per deal**: Rotation 0 assigns Candidate to Faction 0 and Opponent to Faction 1; Rotation 1 swaps them on the exact same deal. |
| **`FocalFactionRotationDesign`** | $N \ge 2$ factions (e.g., 3–4 power Welfare Diplomacy) | **$N$ rotations per deal**: Rotation $k$ places Candidate on focal Faction $f_k$ and Opponent on all other factions $f \ne f_k$. |
| **`ProfileTableDesign`** | Any explicit multi-policy profile table | Evaluates arbitrary heterogeneous $N$-policy profiles (mapping seats or factions to distinct opponent policies in the same match). |

`auto_rotation_design(topology)` automatically picks `FactionSwapDesign` for two-faction games and `FocalFactionRotationDesign` for $N$-faction games!

### 6.1.1 Strictly Seat-Scoped Attribution (`PopulationAggregate`)

To prevent an opponent's blunder from ever contaminating candidate metrics, `DuplicateMatchRunner` (`league/runner.py`) aggregates `SeatOutcome` records **strictly by ownership**:
- Every rotation partitions outcomes into `candidate_seats` and `opponent_seats`, folding them into separate immutable **`PopulationAggregate`** objects (`games`, `wins`, `losses`, `draws`, `raw_utility_sum`, `normalized_utility_sum`, `counters`, `sums`, `brier_count`, `brier_sum`, `log_loss_sum`) plus faction-stratified maps `candidate_by_faction[f]` and `opponent_by_faction[f]`.
- Derived properties stay completely domain-neutral: `win_rate`, `mean_raw_utility`, `mean_normalized_utility`, `brier_score`, `brier_calibration` ($= \text{clamp}(1 - \text{brier\_score}, 0, 1)$), `log_loss`, and `clean_speech_rate` ($= 1 - \text{verification\_sanitizations} / \max(1, \text{speeches})$).
- Each deal computes a paired continuous **`utility_delta`** $= \bar{u}_{\text{cand}}(d) - \bar{u}_{\text{opp}}(d)$ in normalized $[0, 1]$ utility space.

### 6.1.2 Three Complementary Paired Statistical Tests (`league/stats.py`)

Because rotations within Deal $d$ share identical hidden cards, keywords, or maps, unpaired tests violate independence. `EvaluationSummary.from_deals` runs **three** paired deal-level statistical diagnostics:

1. **Exact Two-Sided McNemar Test (`two_sided_mcnemar_p` / `mcnemar_paired_p`)**:
   For each deal $d \in \{1, \dots, D\}$, we compare Candidate's rotation wins on Deal $d$ against Opponent's rotation wins on Deal $d$:
   - **Concordant splits** (e.g., 1–1 on a 2-faction deal, where faction bias rather than policy strength decided both games) cancel out and are excluded!
   - **Discordant deal sweeps**: $b$ = deals where Candidate out-won Opponent (e.g., 2–0 sweeps), $c$ = deals where Opponent out-won Candidate (e.g., 0–2 sweeps), with $n = b + c$.
   Under $H_0$, every discordant deal is a fair coin toss, giving the exact binomial $p$-value (computed via `scipy.stats.binomtest`):
   $$
   p_{\text{McNemar}} = \min\!\left(1, \; 2 \sum_{k=0}^{\min(b, c)} \binom{n}{k} 2^{-n}\right).
   $$

> **Worked Numerical Walkthrough: Paired Duplicate Variance Reduction**
> Suppose Candidate $\mathcal{G}_1$ plays `A0` across $D = 15$ paired deals ($30$ games): $8$ lopsided deals split $1\text{--}1$; on the $7$ decisive deals, $\mathcal{G}_1$ sweeps $b = 6$ deals ($2\text{--}0$) and `A0` sweeps $c = 1$ deal ($0\text{--}2$).
> $$
> p_{\text{McNemar}} = 2 \left[\binom{7}{0} + \binom{7}{1}\right] 2^{-7} = \frac{16}{128} = 0.125.
> $$
> With one more sweep ($b = 7, c = 0$), $p_{\text{McNemar}} = 2/128 = 0.0156 < 0.05$—clean statistical significance on just $15$ deals!

2. **Paired Sign-Flip Randomization Test (`paired_sign_flip_p`)**:
   In continuous-payoff games like Leduc Hold'em (big blinds) or Welfare Diplomacy (welfare points), binary win/loss throws away margin magnitude! Given per-deal utility deltas $\Delta = (\Delta_1, \dots, \Delta_D)$, `paired_sign_flip_p` tests $H_0: \mathbb{E}[\Delta_d] = 0$ by flipping signs $s_d \in \{-1, +1\}$—computing the **exact** $2^D$ randomization distribution when $D \le 16$, and a seeded Monte-Carlo sign-flip estimate (`permutations = 4_000`) when $D > 16$.
3. **Paired Bootstrap Confidence Interval (`paired_bootstrap_ci`)**:
   Resamples the deal deltas $\Delta_1, \dots, \Delta_D$ with replacement (`resamples = 2_000`, seeded) to report `utility_delta_ci = (mean_delta, ci_low, ci_high)` at $95\%$ confidence.

---

## 6.2 Generalized Meta-Game Leagues: Minimax LP and Max-Entropy CCE

Paired rotations measure whether Candidate A beats *one opponent* B. During multi-generation evolution (`--mode psro`), who should our evolving candidate train against so it neither overfits to one fixed bot nor cycles endlessly in Rock–Paper–Scissors self-play?

CounterArc v2 generalizes Policy-Space Response Oracles (PSRO) across **all four payoff topologies** inside **`MetaGameLeague`** (`league/metagame.py`):

```mermaid
flowchart LR
    Pool["MetaGameLeague Pool Pi\n(Anchor Policies + Evolved Genomes)"] --> Tensor["Faction-Indexed Payoff Tensor\npayoffs_by_faction[f] & counts_by_faction[f]"]
    Tensor --> Comp["Composite Payoff Matrix A\n(Mean across observed factions)"]
    Comp --> Disp{"GameTopology.payoff_kind"}
    Disp -->|"zero_sum / team_zero_sum"| Minimax["ZeroSumMinimaxSolver\n(Exact Primal/Dual HiGHS LP)"]
    Disp -->|"general_sum / cooperative"| CCE["MaxEntropyCCESolver\n(Min-Regret LP + SLSQP Max-Entropy CCE\n+ Max-Welfare LP Fallback)"]
    Minimax --> Eq["MetaEquilibrium\n(weights, value, regret_bound)"]
    CCE --> Eq
    Eq --> Sel["select_matchup_opponents\n(Top equilibrium support >= 0.05\n+ Guaranteed Anchor Coverage)"]
    Sel --> Dup["DuplicateMatchRunner"]
    Dup --> Pool
```

### 6.2.1 Faction-Indexed Payoff Tensor and Composite Matrix

For every faction $f \in \mathcal{F}$, `MetaGameLeague` maintains a $K \times K$ running-mean empirical payoff matrix `payoffs_by_faction[f]` (in normalized $[0, 1]$ utility) alongside an integer observation-count matrix `counts_by_faction[f]`. Whenever policy $i$ is evaluated against policy $j$, `record_evaluation` updates `payoffs_by_faction[f][i, j]` with candidate faction $f$'s mean normalized utility and—when $i \ne j$—updates the transpose cell `[j, i]` with the opponent's faction-$f$ utility (`opponent_by_faction[f]`, falling back to `opponent_mean_normalized_utility` or $1 - u$ if unspecified), incrementing exact counts so incremental updates form true unweighted sample means.

Averaging across all factions with at least one observation produces the composite $K \times K$ empirical meta-game matrix $A$ (defaulting unobserved cells to `topology.baseline_utility`).

### 6.2.2 Topology-Dispatched Exact Meta-Solvers

1. **`ZeroSumMinimaxSolver` (for `zero_sum` and `team_zero_sum`)**:
   Solves both the row player's primal LP and the column player's dual LP to machine precision using SciPy's `HiGHS` solver:
   $$
   \max_{p \in \Delta^{K-1}, v} v \;\;\text{s.t.}\;\; A^\top p \ge v \mathbf{1}, \qquad \min_{q \in \Delta^{K-1}, w} w \;\;\text{s.t.}\;\; A q \le w \mathbf{1}.
   $$
   By von Neumann's Minimax Theorem and strong duality, $v^{\ast} = w^{\ast}$ is the meta-game value; CounterArc averages $\bar{\sigma} = \frac{1}{2}(p^{\ast} + q^{\ast})$ (normalized) and certifies `regret_bound = max(0, v^* - \min_j (A^\top p^*)_j, \max_i (A q^*)_i - w^*)`. Strictly dominated policies automatically receive exact weight $\sigma_i = 0$!

2. **`MaxEntropyCCESolver` (for `general_sum` and `cooperative`)**:
   In a general-sum diplomacy game, minimizing the opponent's payoff is **not** optimal—two cooperative policies can both earn high welfare! Instead of minimax, the canonical tractable solution concept for $N$-player general-sum meta-games is the **Maximum-Entropy Coarse Correlated Equilibrium (Max-Entropy CCE)** over joint action-pair distributions $\Sigma \in \Delta^{K^2 - 1}$:
   - **Stage 1 (Minimum-Regret Feasibility LP)**: Uses HiGHS to find the smallest achievable deviation regret $\varepsilon^{\ast} \ge 0$ satisfying all unilateral deviation constraints:
     $$
     \sum_{j=1}^{K} \Sigma_{i,j} \bigl(A_{d, j} - A_{i, j}\bigr) \le \varepsilon \qquad \forall i, d \in \{1, \dots, K\}, \quad \sum_{i,j} \Sigma_{i,j} = 1, \quad \Sigma_{i,j} \ge 0.
     $$
   - **Stage 2 (Maximum-Entropy Refinement via Analytic-Gradient SLSQP)**: Within the feasible CCE polytope (tolerance $\varepsilon^{\ast} + 10^{-7}$), minimizes negative Shannon entropy $\sum_{i,j} \Sigma_{i,j} \log \Sigma_{i,j}$ using exact analytic gradients and constraint Jacobians, selecting the unique maximally diverse equilibrium distribution that avoids brittle corner collapse!
   - **Stage 3 (Deterministic Max-Welfare LP Fallback)**: If SLSQP fails to converge or violates regret tolerance, a HiGHS LP maximizes expected social welfare $\sum_{i,j} \Sigma_{i,j} A_{i,j}$ subject to the exact CCE regret constraints.
   Finally, marginalizing $\sigma = \frac{1}{2}(\Sigma \mathbf{1} + \Sigma^\top \mathbf{1})$ gives balanced opponent sampling weights.

3. **Support Selection With Guaranteed Anchor Coverage (`select_matchup_opponents`)**:
   When selecting up to `max_support` (default $3$) opponents for a new candidate, `MetaGameLeague` ranks policies by descending equilibrium weight, keeps policies with weight $\ge 0.05$, and guarantees that at least one external anchor (`anchor_policy_ids`) remains in the evaluation mix so evolution can never drift into an isolated self-play bubble!

![Paired Duplicate McNemar Significance and PSRO Faction-Split Meta-Nash](figures/ch06_psro_and_mcnemar.svg)

*Reading Figure 6.1*: Panel **(a)** plots the exact two-sided McNemar $p$-value on a logarithmic scale against candidate $2\text{--}0$ deal sweeps $b$: once lopsided deals cancel out as $1\text{--}1$ splits, just $6\text{--}0$ sweeps ($p = 0.031$) or $9\text{--}1$ sweeps ($p = 0.021$) cross $\alpha = 0.05$. Panel **(b)** shows an empirical $4 \times 4$ zero-sum meta-game where HiGHS primal-dual LP assigns exact weight $\sigma^{\ast}_1 = 0.000$ to the dominated `Gen0-Rand` anchor while maintaining positive equilibrium mass across three non-transitive strategic archetypes.

---

## 6.3 Channel-Aware Anti-Steganography: `FrozenListenerGate` (P4)

When teammates evolve together, natural-language self-play can drift into covert ciphers (`"[S2!!] :: reject"`)—or, even sneakier, an agent can try to "ace" intelligibility checks by **refusing to speak at all**!

CounterArc v2 makes **`FrozenListenerGate`** (`league/anti_cipher.py`) **channel-aware** and strictly seat-scoped:
- `DuplicateMatchRunner` collects **only candidate seats' public utterances** (`record.public_utterances_by_seat[seat]`) alongside candidate seats' count of **mandatory communication stages seen** (`record.mandatory_comm_stages_by_seat[seat]`), so neither an opponent's gibberish nor private bilateral press contaminates the public intelligibility gate.
- **Silent-Game Non-Applicability**: When a game has zero mandatory communication stages (`communication_stages_seen <= 0`) and zero utterances, `FrozenListenerGate` returns `AntiCipherReport(passed=True, applicable=False, score=1.0)`—silent games never falsely fail!
- **Mandatory-Speech Suppression Trap**: When a game *did* expose mandatory public speech (`communication_stages_seen > 0`) yet the candidate emitted zero non-empty text, `FrozenListenerGate` returns `passed=False, score=0.0, violations=("suppressed_mandatory_speech",)`!
- **Six Structural Natural-Language Checks**: On non-empty public transcripts, the gate audits `too_few_words`, `high_symbol_density`, `opaque_long_tokens`, `all_caps_register`, `codeword_repetition` / `unnatural_token_dominance`, and `templated_utterances` (trigram overlap), using strict zero-tolerance on short transcripts ($< 5$ utterances) and calibrated rate thresholds on longer transcripts ($\ge 5$ utterances). Passing requires `score >= 0.80` with zero violations.

---

## 6.4 Generalized Unilateral Regret: `UnilateralRegretEvaluator` (`ApproxNashConv`)

Once evolution outputs a champion `champion.json`, we stress-test it by freezing $\mathcal{G}_{\text{target}}$ as the opponent and measuring how much extra utility a dedicated $M$-step best-response search can extract unilaterally on each faction (`league/regret.py` + `BenchmarkSuite.run_exploitability`):

1. **Baseline Self-Play**: Evaluate $\mathcal{G}_{\text{target}}$ against $\mathcal{G}_{\text{target}}$ across the preset deck to record each faction $f$'s baseline normalized utility $u_f^{\text{base}}$ and raw utility $u_{f, \text{raw}}^{\text{base}}$.
2. **Bounded Best-Response Search**: Generate up to $M$ mutated challengers $\mathcal{G}^{(1)}, \dots, \mathcal{G}^{(M)}$ via `MetaHarnessProposer` (or a custom `mutator`) rotating across active `target_slots`, evaluating each mutant unilaterally against the frozen $\mathcal{G}_{\text{target}}$.
3. **Per-Faction Unilateral Regret & `ApproxNashConv`**: For every faction $f \in \mathcal{F}$, let $u_f^{\ast} = \max(u_f^{\text{base}}, \max_m u_f(\mathcal{G}^{(m)}))$. The empirical exploitability (in normalized and raw units) is:

$$
r_f = \max\!\bigl(0, \; u_f^{\ast} - u_f^{\text{base}}\bigr), \qquad \text{ApproxNashConv} = \sum_{f \in \mathcal{F}} r_f.
$$

**Reading the Generalized Formula**:
- Notice that in a 2-faction zero-sum win-rate game where baseline self-play averages $0.50$ per faction, if a challenger wins $100\%$ on both factions ($u_f^{\ast} = 1.0$), then $\sum_{f \in \{0, 1\}} (1.0 - 0.5) = 1.0 = 2(\bar{w} - 0.5)$—recovering the classical two-player zero-sum formula identically!
- Better yet, the exact same sum $\sum_{f \in \mathcal{F}} r_f$ now works seamlessly for **Leduc Hold'em Poker** (`approx_nash_conv_raw` directly in big blinds / `mbb/hand`) and **$N$-power Welfare Diplomacy** (`approx_nash_conv_raw` directly in Welfare Points across all $N$ powers!), while `RegretReport` preserves both `best_genome_by_faction` and the overall `best_response_genome`.

---

## 6.5 Deterministic Parallel Deal Execution (`ParallelMatchExecutor`, P3a)

Running 16–32 duplicate deals sequentially against a live LLM API is bottlenecked entirely by network latency. Yet naive multithreading breaks reproducibility and scrambles token accounting!

CounterArc v2's **`ParallelMatchExecutor`** (`suite/executor.py`) parallelizes deals cleanly with `--concurrency N`:
- When `concurrency == 1`, deals execute inline with zero thread-pool overhead.
- When `concurrency > 1`, deals execute on a `ThreadPoolExecutor(max_workers=concurrency)`, wrapping each deal inside its own `with client.session(ComputeBudget(...)) as session:` `contextvars` binding (Chapter 1.4) so per-deal token/call/latency ledgers remain exact and race-free while `CachedEmbedder` uses lock-protected caching.
- **Bit-Identical Determinism**: Each deal's seed depends strictly on `(base_seed, deal_index)` (`base_seed * 100_003 + deal_index * 997`, rotation seed `+ rotation_index * 7919`), and `ParallelMatchExecutor.run` collects `future.result()` in exact input order—guaranteeing that offline runs at `--concurrency 1` and `--concurrency N` produce **bit-identical** match outcomes and summaries!

---

## 6.6 Summary

Chapter 6 built CounterArc v2's generalized empirical game-theory crucible:
- **Topology-dispatched rotations** (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`) and **strictly seat-scoped `PopulationAggregate`s** cancel deal bias and prevent opponent contamination across any number of factions.
- **Three paired statistical tests** (deal-paired exact two-sided McNemar, paired bootstrap CI, and exact/MC paired sign-flip) handle both binary wins and continuous utilities rigorously.
- **`MetaGameLeague`** maintains faction-indexed payoff tensors and dispatches exact **HiGHS Minimax LP** for zero-sum games and **Max-Entropy CCE** (min-regret LP + analytic-gradient SLSQP + max-welfare LP fallback) for general-sum games.
- **Channel-aware `FrozenListenerGate`** catches both emergent ciphers and mandatory-speech suppression, **`UnilateralRegretEvaluator`** computes generalized per-faction `ApproxNashConv`, and **`ParallelMatchExecutor`** accelerates evaluation deterministically.

We now know how to *run* a six-slot genome safely (Chapter 5) and *evaluate* it rigorously across arbitrary topologies (Chapter 6). One crucial piece of Part II remains: **how does CounterArc diagnose *why* a genome failed from its online traces and private worlds, route credit to the right one of the six slots, and evolve a smarter next generation?** That is the subject of **Chapter 7**.

---

## Theoretical & Bibliographic Notes

- **Paired Nonparametric Statistics**: Quinn McNemar (*Psychometrika*, 1947) introduced paired discordant testing; R. A. Fisher (1935) introduced exact sign-flip randomization tests; Bradley Efron (*Annals of Statistics*, 1979) introduced bootstrap confidence intervals; duplicate-deal variance reduction originates in duplicate bridge and modern AI poker evaluation (Bowling et al., *Science*, 2015).
- **Minimax, PSRO & Max-Entropy CCE**: John von Neumann (1928) proved minimax duality; H. Peyton Young (2004) and Moulin & Vial (1978) formalized Coarse Correlated Equilibria; Marc Lanctot et al. (*NeurIPS*, 2017) introduced PSRO and NashConv; and Gemp et al. / Marris et al. (*ICML*, 2021) established Maximum-Entropy (M)CCE as a principled, unique equilibrium selector for general-sum empirical meta-games.
- **Emergent Language Drift**: Igor Mordatch & Pieter Abbeel (*AAAI*, 2018) and Angeliki Lazaridou et al. (*ICLR*, 2017) documented emergent steganography in unconstrained multi-agent communication.

---

## Exercises

1. **Analytical (Deal-Level vs. Rotation-Level McNemar)**: Candidate $\mathcal{G}_{\text{champ}}$ plays `A0` across $D = 10$ paired 2-faction deals ($20$ games): $6$ deals are Candidate $2\text{--}0$ sweeps and $4$ deals are lopsided $1\text{--}1$ splits.
   - *(a)* Compute the exact deal-paired McNemar $p$-value ($b = 6, c = 0$). Is it significant at $\alpha = 0.05$?
   - *(b)* Explain why wrongly feeding individual rotations (instead of paired deals) into McNemar yields $b' = 16, c' = 4$ and inflates Type-I error on $3$ sweeps ($b = 3, c = 0$ would falsely look like $6\text{--}0$)!
2. **Analytical (Minimax vs. Max-Entropy CCE)**: Consider a 2-policy general-sum meta-game with payoff matrix $A = \begin{pmatrix} 0.9 & 0.1 \\ 0.2 & 0.3 \end{pmatrix}$ (mutual cooperation yields $0.9$ each, mutual defection $0.3$).
   - *(a)* Verify that putting all mass on the cooperative pair $\Sigma_{0,0} = 1.0$ satisfies the CCE regret constraint ($\sum_j \Sigma_{i,j}(A_{d,j} - A_{i,j}) \le 0$) with $\varepsilon = 0$ and social welfare $0.9$.
   - *(b)* Why does `MetaGameLeague` dispatch `MaxEntropyCCESolver` for `payoff_kind="general_sum"` instead of `ZeroSumMinimaxSolver`?
3. **Conceptual (Channel-Aware Anti-Cipher Hygiene)**: Compare two candidates evaluated on standard 5-player Avalon (`mandatory=True` discussion channel) versus no-talk Leduc Hold'em (`supports_communication=False`):
   - Candidate X emits zero speech on no-talk Leduc Hold'em.
   - Candidate Y emits empty strings on every Avalon discussion turn.
   What `AntiCipherReport` verdict (`passed`, `applicable`, `violations`) does `FrozenListenerGate` return for X and Y, and why?

---

## Implementation Pointers

- Topology-dispatched rotations (`FactionSwapDesign`, `FocalFactionRotationDesign`, `ProfileTableDesign`, `auto_rotation_design`): [`src/counterarc/league/rotation.py`](../../src/counterarc/league/rotation.py)
- Rotation match runner, `PopulationAggregate`, `DealEvaluationResult`, `EvaluationSummary`: [`src/counterarc/league/runner.py`](../../src/counterarc/league/runner.py)
- Paired statistical tests (`two_sided_mcnemar_p`, `mcnemar_paired_p`, `paired_bootstrap_ci`, `paired_sign_flip_p`): [`src/counterarc/league/stats.py`](../../src/counterarc/league/stats.py)
- Generalized meta-game league and solvers (`MetaGameLeague`, `ZeroSumMinimaxSolver`, `MaxEntropyCCESolver`, `MetaEquilibrium`): [`src/counterarc/league/metagame.py`](../../src/counterarc/league/metagame.py)
- Channel-aware public-POV anti-cipher gate (`FrozenListenerGate`, `AntiCipherReport`): [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Bounded best-response unilateral regret (`UnilateralRegretEvaluator`, `RegretReport`): [`src/counterarc/league/regret.py`](../../src/counterarc/league/regret.py)
- Deterministic parallel deal executor (`ParallelMatchExecutor`): [`src/counterarc/suite/executor.py`](../../src/counterarc/suite/executor.py)
- League, solver, regret, and parallel-executor test suites: [`tests/test_metagame_solvers_and_regret.py`](../../tests/test_metagame_solvers_and_regret.py), [`tests/test_parallel_executor_and_sessions.py`](../../tests/test_parallel_executor_and_sessions.py), [`tests/test_discourse_policy_and_channel_gating.py`](../../tests/test_discourse_policy_and_channel_gating.py)

---

**Previous**: [Chapter 5 — Bounded Six-Slot Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md) | **Next**: [Chapter 7 — Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution](ch07_epistemic_critics_and_harness_evolution.md)
