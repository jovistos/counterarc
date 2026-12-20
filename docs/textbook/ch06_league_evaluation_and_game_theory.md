# Chapter 6: Paired Evaluation, PSRO Leagues, and Empirical Game Theory

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why paired duplicate deals and strictly seat-scoped attribution are essential for low-variance, uncontaminated evaluation in asymmetric games.
> 2. Derive and interpret the exact two-sided McNemar test for paired binary match outcomes.
> 3. Formulate Policy-Space Response Oracles (PSRO) with faction-split payoff matrices and exact Linear Programming (LP) Meta-Nash equilibrium mixtures.
> 4. Explain why self-play can drift into emergent steganography and how the frozen-listener anti-cipher gate detects it from the public POV alone.
> 5. Define empirical `ApproxNashConv` exploitability and describe how bounded best-response search audits a champion genome.

---

## 6.1 Variance Reduction and Fair Attribution: Paired Duplicate Deals

Evaluating an agent in an asymmetric hidden-role game is notoriously noisy. In a single match of 5-player Avalon, a particular role deal or starting quest leader may strongly favor Good or Evil regardless of agent skill. Comparing two agents on unpaired random deals requires hundreds of games to separate genuine strategic gains from deal luck.

Drawing inspiration from **duplicate bridge**, CounterArc's `DuplicateMatchRunner` evaluates every preset deal $d$ as a **paired duplicate**:

- **Game 1**: The candidate genome controls all seats of Faction A (e.g., `good`), while the opponent controls all seats of Faction B (`evil`).
- **Game 2**: On the *exact same deal* (identical role permutation and starting leader), the sides swap—the candidate controls Faction B (`evil`) and the opponent controls Faction A (`good`).

This pairing cancels out deal-level asymmetry and naturally yields faction-stratified performance: `candidate_good`, `candidate_evil`, and combined `candidate` aggregates.

### 6.1.1 Strictly Seat-Scoped Attribution

A subtle but pervasive bug in multi-agent benchmarks is **table-level metric contamination**: counting total double-fail quests or total verification sanitizations across the *entire match* and attributing them to the candidate. If the opponent's evil seats double-fail a quest while the candidate is playing Good, attributing that blunder to the candidate corrupts both evaluation and evolutionary feedback.

CounterArc enforces **strictly seat-scoped attribution**:
- Every metric (`wins`, `losses`, `brier_sum`, `brier_count`, `double_fail_quests`, `self_excluding_proposals`, `speech_action_contradictions`, `verification_sanitizations`, `terminal_identification_hits`) is recorded per seat inside `SeatMatchMetrics`.
- `DuplicateMatchRunner` aggregates metrics into `candidate` *exclusively* from seats controlled by the candidate in each game, while keeping opponent seat metrics in a separate `opponent` audit aggregate.

### 6.1.2 Exact Two-Sided McNemar Test

Because each preset deal $d$ produces a paired binary outcome—whether the candidate won as Good ($Y_{d,G} \in \{0, 1\}$) and whether it won as Evil ($Y_{d,E} \in \{0, 1\}$)—split deals where each side wins once ($1\text{--}1$) are concordant ties driven by deal asymmetry. The discordant pairs that directly measure **Candidate vs. Opponent** superiority are the **2–0 sweeps**:

- Let $b = \left|\{d : Y_{d,G} = 1 \land Y_{d,E} = 1\}\right|$ be the number of **candidate sweeps** (candidate won both sides of deal $d$).
- Let $c = \left|\{d : Y_{d,G} = 0 \land Y_{d,E} = 0\}\right|$ be the number of **opponent sweeps** (opponent won both sides of deal $d$).

With $n = b + c$ discordant deals, under the null hypothesis of equal strength ($p = 0.5$), CounterArc computes the **exact two-sided McNemar test** (avoiding chi-square continuity approximations that break at small sample sizes):

$$p_{\text{McNemar}} = \min\!\left(1, \; 2 \sum_{k=0}^{\min(b, c)} \binom{n}{k} 2^{-n}\right).$$

---

## 6.2 Policy-Space Response Oracles (PSRO) and Exact Meta-Nash Mixtures

Optimizing an agent against a *single fixed opponent* (e.g., a rule-based naive bot) inevitably leads to **overfitting**: the evolved genome learns brittle exploits against that specific bot's quirks while losing badly to stronger or different strategies. Conversely, naive self-play (playing only against the latest generation) suffers from **strategic cycling** (Rock–Paper–Scissors dynamics) and **forgetting** earlier defenses.

CounterArc implements **Policy-Space Response Oracles (PSRO)**—an empirical game-theoretic framework that maintains a growing population (league) of immutable policies $\Pi = \{\pi_1, \dots, \pi_K\}$ and trains new candidates against a **game-theoretic equilibrium mixture** of the population.

```mermaid
flowchart LR
    Pool["PSRO Policy Pool\n(Gen0-CounterArc, Gen0-Shallow,\nGen0-Random, + Evolved Candidates)"] --> Matrices["Faction Payoff Matrices\nGood WR Matrix G\nEvil WR Matrix E"]
    Matrices --> Comb["Combined Meta-Game\nA = 0.5 (G + E)"]
    Comb --> LP["Exact SciPy HiGHS LP\nRow & Column Meta-Nash\n(sigma_r, sigma_c)"]
    LP --> Sample["Sample Opponents from\nEquilibrium Mixture"]
    Sample --> Dup["Paired Duplicate Matches"]
    Dup --> Pool
```

### 6.2.1 Seeded Diversity and Faction-Split Payoff Matrices

Every `PSROLeague` is seeded with three diverse Generation-0 anchors:
- `Gen0-CounterArc` (full epistemic runtime with Generation-0 genome),
- `Gen0-Shallow` (cautious public-convention baseline), and
- `Gen0-Random` (uniformly randomized legal baseline).

Because Good and Evil seats have fundamentally different strategic incentives, the league maintains **two separate empirical win-rate matrices** $G, E \in [0, 1]^{K \times K}$ (with boolean observation masks so unobserved entries default to a neutral $0.5$):
- $G_{i,j}$: empirical win rate when policy $\pi_i$ plays Good against $\pi_j$ playing Evil.
- $E_{i,j}$: empirical win rate when policy $\pi_i$ plays Evil against $\pi_j$ playing Good.

The combined empirical meta-game payoff matrix $A \in [0, 1]^{K \times K}$ averages observed faction payoffs:
$$A_{i,j} = \frac{1}{2}\bigl(G_{i,j} + E_{i,j}\bigr)$$
(falling back to the single observed faction when only one side has been played, or $0.5$ if unobserved).

### 6.2.2 Exact Linear Programming Meta-Nash Solver

To compute the Nash equilibrium of the two-player zero-sum meta-game defined by $A$, CounterArc solves **both the primal (row player) and dual (column player) linear programs** exactly via SciPy's HiGHS solver:

- **Row Player Primal LP** (maximizing worst-case expected payoff $v$):
  $$\max_{p \in \mathbb{R}^K, \, v \in \mathbb{R}} v \quad \text{subject to} \quad A^\top p \ge v \mathbf{1}, \quad \sum_{i=1}^K p_i = 1, \quad p_i \ge 0.$$
- **Column Player Dual LP** (minimizing worst-case loss $w$):
  $$\min_{q \in \mathbb{R}^K, \, w \in \mathbb{R}} w \quad \text{subject to} \quad A q \le w \mathbf{1}, \quad \sum_{j=1}^K q_j = 1, \quad q_j \ge 0.$$

By von Neumann's minimax theorem and strong LP duality, $v^* = w^*$ is the exact game value. Because the empirical matrix $A$ need not be perfectly skew-symmetric, CounterArc retains both equilibrium mixtures $(\sigma_r, \sigma_c)$ and uses their normalized average $\bar{\sigma} = \frac{1}{2}(\sigma_r + \sigma_c)$ as the symmetric league weighting, while sampling opponents from the equilibrium mixture to ensure new candidates must defeat every active strategic archetype in the pool.

---

## 6.3 Preventing Emergent Steganography: The Frozen-Listener Anti-Cipher Gate

A well-documented hazard of multi-agent natural-language self-play is **language drift and emergent steganography**: allied agents evolve compact, unnatural codewords, symbol-heavy shorthand, or rigid templates that allow them to coordinate covertly while becoming completely unintelligible to human observers or fresh agents.

CounterArc guards against this with **`FrozenListenerGate`**—a deterministic, public-POV-only intelligibility gate that evaluates **strictly the candidate-controlled seats' public utterances** (`MatchRecord.speech_by_seat`) from every paired match *without ever inspecting private worlds* and without allowing opponent speech to contaminate the candidate's score. It checks six structural natural-language properties:

1. **Minimum natural-language word count**: Flags terse, telegraphic utterances (`too_few_words`).
2. **Symbol/punctuation density**: Flags non-prose symbolic encoding (`high_symbol_density`).
3. **Opaque long tokens**: Flags concatenated hash-like or encoded strings exceeding `max_token_length` (`opaque_long_tokens`).
4. **Register anomalies**: Flags all-caps signaling (`all_caps_register`).
5. **Codeword repetition & token dominance**: After filtering English stopwords, flags abnormal repetition of content words (`codeword_repetition`) or single-token dominance (`unnatural_token_dominance`).
6. **Cross-utterance templating**: Computes word trigrams across utterances and flags rigid repetitive templates (`templated_utterances`).

For short transcripts ($< 5$ utterances), any single occurrence of checks 1–4 triggers a violation; for longer transcripts ($\ge 5$ utterances), checks 1–4 use **rate-based thresholds** ($> 20\%$ short utterances, $> 10\%$ high-symbol, $> 10\%$ opaque-long-token, $> 15\%$ all-caps) so an occasional terse reply in a long match does not cause a false positive while systematic steganography is reliably caught. Each violation deducts a bounded penalty from a starting score of $1.0$, and all triggered violation tags are surfaced in `PairedMatchResult.anti_cipher_violations`. A match passes the anti-cipher gate only if its intelligibility score meets the threshold (default $0.80$) **and** zero structural violations occurred.

---

## 6.4 Auditing Robustness: Bounded Best-Response `ApproxNashConv`

Even if a champion genome achieves a high win rate against fixed baselines and within its PSRO league, how do we know it does not harbor a hidden vulnerability that a dedicated adversary could exploit?

In game theory, the gold-standard measure of strategic robustness is **NashConv** (exploitability): the sum of gains each player could achieve by unilaterally deviating to an exact best response against the target strategy. In complex LLM-augmented games, computing an exact best response over all possible prompts and functions is intractable, so CounterArc measures **empirical bounded exploitability (`ApproxNashConv`)** via `ExploitabilityEvaluator`:

1. **Freeze the target**: Lock the champion genome $\mathcal{G}_{\text{target}}$.
2. **Bounded $M$-step best-response search**: Starting from a clone of $\mathcal{G}_{\text{target}}$, iteratively propose $M$ mutant challenger genomes (via a mutator or `MetaHarnessProposer` prompted specifically to increase two-sided pressure against the frozen target) and evaluate each challenger in paired duplicate deals against $\mathcal{G}_{\text{target}}$.
3. **Compute empirical `ApproxNashConv`**: Let $\bar{w}_{\text{cand}} = \frac{1}{2}(w_{\text{cand, good}} + w_{\text{cand, evil}})$ be the highest two-sided win rate achieved by any challenger against the frozen target. Since a perfectly unexploitable symmetric strategy yields $\bar{w}_{\text{cand}} = 0.5$, the empirical exploitability is:

$$\text{ApproxNashConv}(\mathcal{G}_{\text{target}}) = \max\!\bigl(0, \; 2(\bar{w}_{\text{cand}} - 0.5)\bigr) \in [0, 1].$$

- $\text{ApproxNashConv} = 0$: No challenger within the $M$-step search budget beat the frozen champion above $50\%$ across both factions.
- $\text{ApproxNashConv} \to 1$: A challenger found a decisive exploit achieving near-$100\%$ win rate against the champion.

---

## 6.5 Summary

Chapter 6 establishes the scientific and game-theoretic backbone of CounterArc's evaluation:
- **Paired duplicate deals** and **strictly seat-scoped metrics** eliminate deal variance and opponent contamination.
- **Exact two-sided McNemar tests** provide rigorous paired significance testing.
- **PSRO leagues with exact LP Meta-Nash mixtures** prevent overfitting and cycling across Good and Evil factions.
- **Frozen-listener anti-cipher gating** keeps self-play grounded in intelligible natural language.
- **Bounded best-response `ApproxNashConv`** directly stress-tests champion genomes for hidden exploits.

In Chapter 7, we examine how CounterArc turns match traces and failures into structured, slot-targeted improvements via the Epistemic Critic, Meta-Harness Archive, and multi-objective evolution backends.

---

## Study Questions

1. Why does `PSROLeague` store separate `good_payoff_matrix` and `evil_payoff_matrix` arrays instead of a single win-rate matrix? What strategic distortion would occur if a policy only played one faction?
2. Why does `DuplicateMatchRunner` keep opponent seat counters separate from candidate seat counters? Give a concrete example of how mixing them would mislead the evolutionary proposer.
3. Explain the factor of $2$ in $\text{ApproxNashConv} = \max(0, 2(\bar{w}_{\text{cand}} - 0.5))$. What value does it take when $\bar{w}_{\text{cand}} = 0.5$ versus $\bar{w}_{\text{cand}} = 1.0$?

---

## Implementation Pointers

- PSRO league and exact SciPy HiGHS Meta-Nash LP solver: [`src/counterarc/league/psro.py`](../../src/counterarc/league/psro.py)
- Paired duplicate match runner, seat-scoped aggregation, and McNemar test: [`src/counterarc/league/runner.py`](../../src/counterarc/league/runner.py)
- Frozen-listener anti-cipher gate: [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Bounded best-response exploitability evaluator: [`src/counterarc/league/exploiter.py`](../../src/counterarc/league/exploiter.py)
- League and metrics tests: [`tests/test_psro_league_and_metrics.py`](../../tests/test_psro_league_and_metrics.py)
