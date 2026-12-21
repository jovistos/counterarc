# Chapter 6: Paired Evaluation, PSRO Leagues, and Empirical Game Theory

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why paired duplicate deals and strictly seat-scoped metric attribution are essential to eliminate deal luck and opponent contamination.
> 2. Derive and compute by hand the exact two-sided McNemar test over paired match sweeps.
> 3. Formulate Policy-Space Response Oracles (PSRO) with faction-split payoff matrices and exact Linear Programming (LP) Meta-Nash mixtures, explaining how they defeat both overfitting and Rock–Paper–Scissors cycling.
> 4. Explain why natural-language self-play drifts toward emergent steganography and how `FrozenListenerGate` detects covert ciphers strictly from the public POV.
> 5. Define empirical `ApproxNashConv` exploitability and trace how bounded best-response search stress-tests a champion genome.

*In Chapter 5, we learned how to package an agent's tunable cognition into an immutable, sandboxed five-slot `HarnessGenome`. Now suppose an evolutionary step hands us a shiny new candidate genome $\mathcal{G}_{\text{new}}$. How do we decide whether $\mathcal{G}_{\text{new}}$ is actually **better**?*

*In single-agent supervised learning, evaluation is trivial: run the model on a held-out test set and compare accuracy. In asymmetric multi-agent games, naive evaluation falls apart in four ways at once: (1) **deal luck** drowns out genuine skill over small budgets, (2) **opponent blunders** contaminate table-level metrics, (3) **training against one opponent** breeds brittle specialists or endless Rock–Paper–Scissors cycles, and (4) **cooperative self-play** tempts agents to invent bizarre secret codewords instead of speaking real English. This chapter builds the statistical and game-theoretic machinery that solves all four problems.*

---

## 6.1 Variance Reduction and Fair Attribution: Paired Duplicate Deals

Consider how noisy a single random game of 5-player *Avalon* or 3-player *Decrypto* really is. In *Avalon*, one random deal might hand the starting leadership gavel right to the Assassin next to their Minion partner; another deal might seat Merlin in the decisive hammer position. In *Decrypto*, one 4-keyword draw might contain near-synonyms (`OCEAN`, `WAVE`) that are excruciatingly easy for Eve to intercept, while another contains four crisp, orthogonal nouns.

If you evaluate Genome A on 12 random deals and Genome B on 12 different random deals, deal variance is so huge that a worse genome routinely posts a higher raw win rate! Running 500 games per mutant to average out deal luck is computationally unthinkable when every game invokes frontier language models dozens of times.

How did human tournament designers solve this exact variance problem nearly a century ago in **contract bridge**? Through **duplicate deals**! Instead of trusting random luck to cancel out eventually, CounterArc's `DuplicateMatchRunner` plays every preset deal $d$ as a **symmetric two-game pair**:

- **Game 1 ($d_A$)**: The candidate genome controls every seat of Faction A (`side="good"`, e.g., Loyalists in Avalon or `encoder`+`decoder` in Decrypto), while the opponent controls every seat of Faction B (`side="evil"`, e.g., Saboteurs or `interceptor`).
- **Game 2 ($d_B$)**: The environment resets to the **exact same preset deal $d$** (identical hidden roles/keywords, identical starting seat, identical random seed), and the two policies **swap sides**—now the candidate plays Faction B (`evil`) against the opponent playing Faction A (`good`)!

Think about what happens when Deal $d$ happens to heavily favor the Evil side:
- Both the opponent (in Game 1) and the candidate (in Game 2) win as Evil, producing a **1–1 split** on Deal $d$. Deal bias cancels out to zero!
- Whenever the candidate wins **both** Game 1 and Game 2 (**a 2–0 sweep**), deal luck *cannot* explain the victory—the candidate outplayed the opponent from *both* sides of the exact same board!

### 6.1.1 Strictly Seat-Scoped Attribution (Preventing Opponent Contamination)

Before analyzing those paired outcomes statistically, we must squash a subtle implementation bug that plagues multi-agent benchmarks: **table-level metric contamination**.

Suppose your candidate genome is playing the Good side in Game 1 against a sloppy baseline playing Evil. On Mission 2, the two baseline Evil bots collide and submit a clumsy **double-fail quest**—or blurt out a private role name in discussion that triggers the sanitizer! If your evaluation runner naively logs `match.total_double_fails = 1` or `match.total_sanitizations = 1` against the match score, *your candidate just got penalized for its opponent's mistake!* Worse, in Chapter 7, the evolutionary proposer would read that metric and frantically try to "fix" a bug that belonged to the opponent!

CounterArc makes contamination impossible through **strictly seat-scoped attribution**:
- Every counter (`wins`, `losses`, `brier_sum`, `brier_count`, `double_fail_quests`, `self_excluding_proposals`, `speech_action_contradictions`, `verification_sanitizations`, `terminal_identification_hits`) lives inside an individual seat's `SeatMatchMetrics`.
- In Game 1, `DuplicateMatchRunner` accumulates into `candidate` *strictly* from the Good seats; in Game 2, *strictly* from the Evil seats. Opponent seat metrics are stored separately in an `opponent` audit bundle for forensic comparison, never touching the candidate's fitness vector.

### 6.1.2 Exact Two-Sided McNemar Test Over Paired Sweeps

With paired duplicate deals in hand, how do we test whether a candidate's edge over an opponent is statistically significant? Notice that applying an unpaired two-sample $z$-test to $2D$ games would violate independence (Games 1 and 2 share Deal $d$!).

Instead, each deal $d \in \{1, \dots, D\}$ yields a paired binary vector $(Y_{d,G}, Y_{d,E}) \in \{0, 1\}^2$ recording whether the candidate won as Good and whether it won as Evil:
- **Concordant 1–1 splits** ($Y_{d,G} + Y_{d,E} = 1$, where either Good won both games or Evil won both games) carry zero comparative signal between Candidate and Opponent—they reflect deal asymmetry.
- **Discordant 2–0 sweeps** carry all the head-to-head comparative signal:
  - $b = \bigl|\{d : Y_{d,G} = 1 \land Y_{d,E} = 1\}\bigr|$ = **Candidate sweeps** (Candidate won *both* factions on deal $d$).
  - $c = \bigl|\{d : Y_{d,G} = 0 \land Y_{d,E} = 0\}\bigr|$ = **Opponent sweeps** (Opponent won *both* factions on deal $d$).

Under the null hypothesis $H_0$ that Candidate and Opponent are equally strong, every discordant deal ($n = b + c$ total sweeps) is an independent fair coin toss ($p = 0.5$) between a Candidate sweep and an Opponent sweep! Because evolutionary benchmarks often run $D = 12$ to $35$ deals (where asymptotic $\chi^2$ approximations are inaccurate), CounterArc computes the **exact two-sided binomial McNemar $p$-value**:

$$p_{\text{McNemar}} = \min\!\left(1, \; 2 \sum_{k=0}^{\min(b, c)} \binom{n}{k} 2^{-n}\right).$$

> **Worked Numerical Walkthrough: Seeing Paired Variance Reduction in Action**
> Suppose Candidate $\mathcal{G}_1$ plays Opponent `A0` across $D = 15$ paired deals ($30$ games total):
> - On $8$ deals that heavily favored Evil, whichever policy played Evil won ($8$ concordant $1\text{--}1$ splits).
> - On the remaining $7$ decisive deals, $\mathcal{G}_1$ swept **both** sides $b = 6$ times, while `A0` swept $c = 1$ time ($n = b + c = 7$).
>
> Look at the difference between naive unpaired statistics and paired duplicate analysis:
> - **Naive unpaired view**: $\mathcal{G}_1$ won $(6 \times 2 + 8 \times 1) = 20$ out of $30$ games ($66.7\%$). An unpaired two-proportion test against $10/30$ looks noisy because $8$ lopsided deals diluted the denominator!
> - **Paired McNemar view**: Conditioning on the $n = 7$ discordant sweeps, how likely is a fair coin to land $6\text{--}1$ or $7\text{--}0$ in either direction?
>   $$p_{\text{McNemar}} = 2 \left[\binom{7}{0} + \binom{7}{1}\right] 2^{-7} = 2(1 + 7) \cdot \frac{1}{128} = \frac{16}{128} = 0.125.$$
>   If $\mathcal{G}_1$ sweeps one more deal ($b = 7, c = 0$), $p_{\text{McNemar}} = 2(1)/128 = 0.0156 < 0.05$—achieving clean statistical significance on just $15$ deals!

---

## 6.2 Policy-Space Response Oracles (PSRO) and Exact Meta-Nash Mixtures

Paired duplicates tell us accurately whether Candidate A beats *one specific opponent* B. Now ask the deeper training question: **who should our evolving agent train against across generations?**

Consider the two obvious training regimes—and why both fail in multi-agent games:
1. **Training Against a Fixed Bot (Static Target Overfitting)**: Suppose you evolve for 10 generations exclusively against `NaiveRuleOpponent`. Your genome will discover that `NaiveRuleOpponent` *never* bluffs on Round 1, and evolve hyper-confident likelihood weights tailored to that exact quirk. Drop that "champion" into a match against a deceptive LLM opponent, and its overconfident posteriors shatter immediately!
2. **Training Only Against the Latest Self-Play Clone (Strategic Cycling & Forgetting)**: Suppose Generation $t$ always trains solely against Generation $t-1$. Imagine three strategic styles: *Aggressive Accuser* beats *Silent Cover*, *Silent Cover* beats *Cautious Skeptic*, and *Cautious Skeptic* beats *Aggressive Accuser* (Rock–Paper–Scissors!). Generation 1 learns *Silent Cover*, Generation 2 learns *Aggressive Accuser*, Generation 3 learns *Cautious Skeptic*, and Generation 4 forgets how to beat Generation 1! Raw win rate against the previous generation stays near $70\%$ every step while true overall strength goes around in circles.

Empirical Game-Theoretic Analysis solves both failures via **Policy-Space Response Oracles (PSRO)** (Lanctot et al., 2017)—a generalization of fictitious play and Double Oracle methods to rich policy spaces. Instead of training against *one* opponent, `PSROLeague` maintains an expanding archive of diverse immutable policies $\Pi = \{\pi_1, \dots, \pi_K\}$, treats the policies themselves as pure strategies of a high-level **empirical meta-game**, solves for the **Nash equilibrium mixture** over $\Pi$, and forces new candidates to beat that equilibrium distribution!

```mermaid
flowchart LR
    Pool["PSRO Policy Pool Pi\n(Gen0-CounterArc, Gen0-Shallow,\nGen0-Random, + Evolved Policies)"] --> Matrices["Faction Payoff Matrices\nGood WR Matrix G (K x K)\nEvil WR Matrix E (K x K)"]
    Matrices --> Comb["Combined Meta-Game\nA = 0.5 (G + E)"]
    Comb --> LP["Exact SciPy HiGHS LP\nRow & Column Meta-Nash\n(sigma_r, sigma_c)"]
    LP --> Sample["Sample Opponents from\nEquilibrium Mixture"]
    Sample --> Dup["Paired Duplicate Matches"]
    Dup --> Pool
```

### 6.2.1 Seeded Behavioral Diversity and Faction-Split Payoff Matrices

To guarantee broad strategic coverage from Day 1, every `PSROLeague` boots with three distinct Generation-0 archetypes:
- **`Gen0-CounterArc`**: Full epistemic runtime seeded with `GEN0_GENOME`.
- **`Gen0-Shallow`**: Cautious public-convention baseline (modeling $L_1$-like consensus players).
- **`Gen0-Random`**: Uniformly random legal actor (modeling $L_0$-like high-entropy noise so evolved genomes never crash or panic on erratic moves).

Next, why does CounterArc store **two separate $K \times K$ empirical win-rate matrices** $G$ and $E$ rather than a single win-rate table?
- $G_{i,j} \in [0, 1]$ records policy $\pi_i$'s empirical win rate playing **Good** against $\pi_j$ playing **Evil**.
- $E_{i,j} \in [0, 1]$ records policy $\pi_i$'s empirical win rate playing **Evil** against $\pi_j$ playing **Good**.

Think about what would go wrong with a single unstratified win-rate table if $\pi_i$ happened to have been sampled three times as Evil (on Evil-friendly deals) and only once as Good! Faction bias would masquerade as policy strength. Keeping boolean observation masks alongside separate $G$ and $E$ arrays lets CounterArc construct a balanced two-sided meta-game matrix $A \in [0, 1]^{K \times K}$:

$$A_{i,j} = \frac{1}{2}\bigl(G_{i,j} + E_{i,j}\bigr)$$

(gracefully using the observed side if only one faction matchup has occurred so far, or a neutral $0.5$ prior when matchup $(i, j)$ is completely unobserved).

### 6.2.2 Solving the Meta-Game Exactly via Primal-Dual Linear Programming

Given the $K \times K$ meta-game matrix $A$, what probability distribution over policies $\Pi$ cannot be exploited? In our earlier Rock–Paper–Scissors cycle, any single pure policy loses to its counter-strategy, whereas the **Nash equilibrium mixture** $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ forces any challenger to succeed against *all three styles simultaneously* to score above $50\%$!

Finding a Nash equilibrium of a two-player zero-sum matrix game is equivalent to solving a pair of **Linear Programs (LPs)**. CounterArc solves both the **row player's primal LP** and the **column player's dual LP** to machine precision using SciPy's `HiGHS` simplex/interior-point solver:

- **Row Player Primal LP** (*"Choose mixture $p \in \Delta^{K-1}$ to maximize my guaranteed worst-case payoff $v$ against EVERY column policy $j$"*):
  $$\max_{p \in \mathbb{R}^K, \, v \in \mathbb{R}} v \quad \text{subject to} \quad \sum_{i=1}^K A_{i,j} p_i \ge v \;\;\forall j \in \{1,\dots,K\}, \quad \sum_{i=1}^K p_i = 1, \quad p_i \ge 0.$$
- **Column Player Dual LP** (*"Choose opponent mixture $q \in \Delta^{K-1}$ to hold every row policy $i$ down to at most expected payoff $w$"*):
  $$\min_{q \in \mathbb{R}^K, \, w \in \mathbb{R}} w \quad \text{subject to} \quad \sum_{j=1}^K A_{i,j} q_j \le w \;\;\forall i \in \{1,\dots,K\}, \quad \sum_{j=1}^K q_j = 1, \quad q_j \ge 0.$$

**Reading the Primal-Dual Pair**: By John von Neumann's Minimax Theorem (1928) and strong LP duality, the optimal primal floor $v^*$ and optimal dual ceiling $w^*$ are equal ($v^* = w^*$, the value of the empirical meta-game). Why solve *both* $p^*$ ($\sigma_r$) and $q^*$ ($\sigma_c$) instead of assuming $\sigma_r = \sigma_c$? Because in finite empirical sampling where some pairs $(i, j)$ have slightly noisy or partial observations, $A_{i,j}$ need not satisfy exact skew-symmetry $A_{i,j} = 1 - A_{j,i}$! Solving both LPs yields exact row and column Meta-Nash mixtures $(\sigma_r, \sigma_c)$ and their symmetric league average $\bar{\sigma} = \frac{1}{2}(\sigma_r + \sigma_c)$. Notice a wonderful property of Meta-Nash weighting: **weak or strictly dominated old policies in the pool automatically receive weight $\sigma_i = 0$**, while every distinct non-dominated strategic archetype retains positive probability mass so evolution can never forget how to defend against it!

![Paired Duplicate McNemar Significance and PSRO Faction-Split Meta-Nash](figures/ch06_psro_and_mcnemar.svg)

*Reading Figure 6.1*: Panel **(a)** plots the exact two-sided McNemar $p$-value on a logarithmic scale against candidate $2\text{--}0$ sweeps $b$: once lopsided deals cancel out as $1\text{--}1$ splits, just $6\text{--}0$ sweeps ($p = 0.031$) or $9\text{--}1$ sweeps ($p = 0.021$) cross the $\alpha = 0.05$ significance threshold. Panel **(b)** illustrates an empirical $4 \times 4$ PSRO meta-game where HiGHS primal-dual LP assigns exact weight $\sigma^*_1 = 0.000$ to the dominated `Gen0-Rand` anchor while maintaining positive equilibrium weights $(0.267, 0.200, 0.533)$ across three non-transitive strategic archetypes.

---

## 6.3 Preventing Emergent Steganography: The Frozen-Listener Anti-Cipher Gate

Once agents begin evolving inside a multi-agent league where *both* teammates run the candidate genome (for example, `encoder` and `decoder` in Decrypto, or allied operatives in Avalon), a fascinating and notorious pathology of natural-language self-play emerges: **language drift and covert steganography**.

Suppose an evolved `persuasion_framer.md` discovers a sneaky convention: *"Whenever you are loyal and unsure, start your sentence with the word 'Indeed'; whenever you hold secret vision accusing the last speaker, repeat the word 'Clearly' three times, or use `::` punctuation."* To a teammate sharing that exact evolved prompt, `"Clearly, clearly, Seat 2 is clearly untested"` is a crystal-clear binary cipher! To a human teammate—or an external baseline agent—it is brittle, unnatural steganography that violates the entire premise of human-compatible natural-language reasoning.

How can an evaluation harness catch emergent ciphers **without** peeking inside the agents' private prompts or hidden worlds? By acting like an uninitiated human referee sitting at the table! CounterArc's **`FrozenListenerGate`** inspects **strictly the candidate-controlled seats' public utterances** (`MatchRecord.speech_by_seat`, ensuring an erratic opponent can never frame the candidate!) from the public POV alone, auditing six structural hallmarks of natural prose:

| # | Structural Check | Violation Tag | What Steganographic Trick It Catches |
| :-: | :--- | :--- | :--- |
| 1 | **Minimum Prose Length** | `too_few_words` | Telegraphic one- or two-word code drops (`"Blue. Pass."`). |
| 2 | **Symbol / Punctuation Density** | `high_symbol_density` | ASCII art, bracket/colon signaling (`"[S2!!] :: reject"`). |
| 3 | **Opaque Long Tokens** | `opaque_long_tokens` | Concatenated Base64/hash-like payload strings exceeding `max_token_length`. |
| 4 | **Register Anomalies** | `all_caps_register` | Shouting / all-caps binary bit signaling (`"VOTE NO RIGHT NOW"`). |
| 5 | **Codeword Repetition & Dominance** | `codeword_repetition` / `unnatural_token_dominance` | Stuffing an unusual non-stopword keyword repeatedly as a secret beacon. |
| 6 | **Cross-Utterance Templating** | `templated_utterances` | Rigid Mad-Libs slot templates repeated across turns (detected via word-trigram overlap). |

Notice a practical calibration detail: in a 25-utterance game, a human player might naturally say a brief 3-word sentence once (*"I agree completely"*). Flagging an entire match for a single short reply would cause annoying false positives! `FrozenListenerGate` therefore uses **strict zero-tolerance on short transcripts ($< 5$ utterances)** and **calibrated rate thresholds on longer transcripts ($\ge 5$ utterances)**: $> 20\%$ short utterances, $> 10\%$ high-symbol, $> 10\%$ opaque-long-token, or $> 15\%$ all-caps. Every triggered anomaly deducts a bounded penalty from $1.0$ and logs its tag into `PairedMatchResult.anti_cipher_violations`. A candidate passes the gate only if its intelligibility score clears the floor (default $0.80$) **with zero structural violations**.

---

## 6.4 Auditing Strategic Robustness: Bounded Best-Response `ApproxNashConv`

Suppose your evolutionary run finishes and hands you `champion.json`. It beats `NaiveRuleOpponent` decisively, beats `A0` with $p_{\text{McNemar}} < 0.05$, holds top weight in the PSRO Meta-Nash mixture, and passes `FrozenListenerGate` with $1.00$ intelligibility. Are we done?

A skeptical game theorist always asks one final stress-test question: **"What if an intelligent adversary studied your frozen champion and specifically optimized a counter-strategy to exploit its blind spots?"**

In classical game theory, the distance of a strategy profile from an unexploitable Nash equilibrium is measured by **NashConv (Exploitability)**—how much extra payoff a dedicated best-response oracle can extract against the frozen target. In tabular poker, one computes an exact tree-walk best response. In an open-ended space of Python heuristics and natural-language playbooks, enumerating all possible prompts is infinite—so CounterArc defines an empirical, compute-bounded analogue: **`ApproxNashConv`** (`ExploitabilityEvaluator`).

Here is how an $M$-step exploitability audit works:
1. **Freeze the Champion**: Lock $\mathcal{G}_{\text{target}}$ so it cannot adapt or co-evolve.
2. **Train an Dedicated Adversarial Challenger**: Initialize a challenger from $\mathcal{G}_{\text{target}}$ and run $M$ rounds of targeted best-response mutation—prompting `MetaHarnessProposer` with post-mortem traces specifically aimed at *maximizing two-sided paired win rate against the frozen $\mathcal{G}_{\text{target}}$*.
3. **Measure Maximum Two-Sided Gain**: Let $\bar{w}_{\text{cand}} = \frac{1}{2}(w_{\text{cand, good}} + w_{\text{cand, evil}}) \in [0, 1]$ be the highest paired duplicate win rate achieved by any challenger across the $M$ steps.

Now check the scaling of empirical exploitability:

$$\text{ApproxNashConv}(\mathcal{G}_{\text{target}}) = \max\!\bigl(0, \; 2(\bar{w}_{\text{cand}} - 0.5)\bigr) \in [0, 1].$$

**Reading the Formula**: Why multiply $(\bar{w}_{\text{cand}} - 0.5)$ by $2$ and clamp at $0$?
- Because when $\mathcal{G}_{\text{target}}$ plays an exact clone of itself in symmetric paired duplicate deals, symmetry yields $\bar{w}_{\text{cand}} = 0.50$ ($50\%$ win rate). If no $M$-step adversarial search can push a challenger above $50\%$, $(\bar{w}_{\text{cand}} - 0.5) \le 0 \implies \mathbf{\text{ApproxNashConv} = 0.0}$ (zero empirical exploitability within budget $M$).
- At the opposite extreme, if a challenger discovers a fatal blind spot and sweeps the frozen champion $100\%$ of the time ($\bar{w}_{\text{cand}} = 1.00$), then $2(1.00 - 0.50) = \mathbf{1.00}$ (maximum exploitability). Thus multiplying by $2$ maps the meaningful exploit range $\bar{w}_{\text{cand}} \in [0.5, 1.0]$ cleanly onto the unit interval $[0, 1]$!

---

## 6.5 Summary

Chapter 6 built the scientific evaluation crucible required for trustworthy multi-agent research:
- **Paired duplicate deals** cancel out asymmetric deal luck, **strictly seat-scoped metrics** prevent opponent blunders from contaminating candidate scores, and the **exact two-sided McNemar test** measures statistical significance cleanly even on compact evaluation budgets.
- **PSRO leagues with faction-split matrices ($G, E$) and exact HiGHS LP Meta-Nash solvers** prevent both single-bot overfitting and Rock–Paper–Scissors self-play cycling.
- **`FrozenListenerGate`** blocks covert steganographic drift using purely public natural-language diagnostics, and **`ApproxNashConv`** actively hunts for exploitable blind spots in frozen champions.

We now know how to *run* a genome safely (Chapter 5) and how to *score and stress-test* a genome rigorously (Chapter 6). One crucial piece of Part II remains: **when a genome loses a match, miscalibrates its beliefs, or blows its cover, how does CounterArc diagnose *why* it failed and synthesize a smarter next-generation genome without updating a single neural network weight?** That closed reflective loop is the subject of **Chapter 7**.

---

## Theoretical & Bibliographic Notes

- **Paired Binary Comparisons**: Quinn McNemar (*"Note on the sampling error of the difference between correlated proportions or percentages"*, *Psychometrika*, 1947) introduced discordant-pair testing; duplicate deal variance reduction originates in competitive duplicate whist/bridge (Mitchell & Howell movements, late 19th century) and was adopted in AI poker benchmarks by Michael Bowling et al. (*Science*, 2015).
- **Empirical Game Theory, Minimax & PSRO**: John von Neumann (*"Zur Theorie der Gesellschaftsspiele"*, 1928) proved minimax duality for zero-sum matrix games; Michael Wellman (2006) formalized Empirical Game-Theoretic Analysis (EGTA); and Marc Lanctot et al. (*"A Unified Game-Theoretical Approach to Multiagent Reinforcement Learning"*, *NeurIPS*, 2017) introduced Policy-Space Response Oracles (PSRO) and NashConv.
- **Emergent Language Drift**: Igor Mordatch & Pieter Abbeel (*AAAI*, 2018) and Angeliki Lazaridou, Alexander Peysakhovich, & Marco Baroni (*ICLR*, 2017) documented how cooperative multi-agent optimization drifts away from human-intelligible language without grounded listener constraints.

---

## Exercises

1. **Analytical (Exact McNemar Calculation)**: Candidate $\mathcal{G}_{\text{champ}}$ plays baseline `A0` across $D = 20$ paired duplicate deals. Ten deals end in $1\text{--}1$ faction splits; $\mathcal{G}_{\text{champ}}$ sweeps $b = 9$ deals ($2\text{--}0$); and `A0` sweeps $c = 1$ deal ($0\text{--}2$).
   - *(a)* What is $\mathcal{G}_{\text{champ}}$'s overall game win rate across the $40$ games?
   - *(b)* Compute the exact two-sided McNemar $p$-value by hand. Is the improvement statistically significant at $\alpha = 0.05$?
2. **Analytical (PSRO Meta-Nash on a Cyclic League)**: Suppose a 3-policy PSRO pool $\{\pi_1, \pi_2, \pi_3\}$ exhibits classic Rock–Paper–Scissors dominance in its combined meta-game matrix:
   $$A = \begin{pmatrix} 0.5 & 0.8 & 0.2 \\ 0.2 & 0.5 & 0.8 \\ 0.8 & 0.2 & 0.5 \end{pmatrix}.$$
   Verify that $\sigma_r = \sigma_c = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ satisfies all primal and dual LP constraints with exact game value $v^* = w^* = 0.5$. Now suppose a 4th policy $\pi_4$ is added that loses to $\pi_1$ ($A_{4,1} = 0.3, A_{1,4} = 0.7$) and is strictly worse than $\pi_2$ against everyone. What weight $\sigma_4$ will the LP assign to $\pi_4$, and why is that useful for opponent sampling?
3. **Conceptual (Seat-Scoped Anti-Cipher Hygiene)**: Suppose Candidate $\mathcal{G}_A$ plays against a buggy external bot that outputs `"ERR::0x99F_RETRY!!"` on every speech turn. Explain how `FrozenListenerGate` avoids disqualifying $\mathcal{G}_A$ during that match, referencing `MatchRecord.speech_by_seat`.

---

## Implementation Pointers

- Policy-Space Response Oracles (`PSROLeague`) and exact SciPy HiGHS primal/dual Meta-Nash LP solver: [`src/counterarc/league/psro.py`](../../src/counterarc/league/psro.py)
- Paired duplicate runner, seat-scoped metric separation, and exact McNemar test: [`src/counterarc/league/runner.py`](../../src/counterarc/league/runner.py)
- Public-POV anti-steganography gate (`FrozenListenerGate`): [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Bounded best-response exploitability auditor (`ExploitabilityEvaluator` / `ApproxNashConv`): [`src/counterarc/league/exploiter.py`](../../src/counterarc/league/exploiter.py)
- League, LP, anti-cipher, and metric unit tests: [`tests/test_psro_league_and_metrics.py`](../../tests/test_psro_league_and_metrics.py)

---

**Previous**: [Chapter 5 — Bounded Evolvable Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md) | **Next**: [Chapter 7 — Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution](ch07_epistemic_critics_and_harness_evolution.md)
