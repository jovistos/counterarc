# Chapter 11: Understanding the Avalon Benchmark — An Intuitive Guide to Metrics and Final Results

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Interpret every metric in a CounterArc *Avalon* scorecard from first principles—understanding what each number represents physically at the game table and what separates strong strategic play from lucky or brittle play.
> 2. Decompose Good-side and Evil-side outcomes through the **Two-Stage Victory Funnel** (`Quest-Race Win Rate` $\times$ `Merlin Survival Rate`) and explain why paired duplicate evaluation (`WR`, `Good_WR`, `Evil_WR`, and `mcnemar_p`) eliminates deal luck.
> 3. Distinguish **Binary Alignment Calibration (`Side Brier`)** from **Full Card-Identity Calibration (`4-Role Brier`)** along an intuitive probability-error scale from `0.000` (omniscience) to `0.250` (blind coin-flipping).
> 4. Synthesize CounterArc's final *Avalon* benchmark results across deterministic (`Naive`) and matched-LLM flat-transcript (`A0`) opponents, seed (`GEN0`) and reflectively evolved (`GEN1`) genomes (`80.0%` vs. `20.0%` on locked holdout), and combinatorial variant scaling from 5 players ($|\Omega| = 60$) to zero-shot 7-player Mordred ($|\Omega| = 1{,}260$).

> [!NOTE]
> **`v2.2` Live Gated Benchmark Suite (`counterarc 0.2.0`, `schema_version: 2`)**: Validated live
> zero-CoT `deepseek-flash` (`--reasoning-effort none` + local LM Studio `text-embedding-nomic-embed-text-v1.5`)
> `sealed_report` benchmarks passing all 6 `counterarc build-report` integrity gates live under
> [`runs/v2_live/avalon/`](../../../runs/v2_live/avalon/report.md) (Section 11.4A), with concise scorecards
> in **[`README.md`](README.md)**, the 18-paper literature synthesis in **[`sota_summary.md`](sota_summary.md)**,
> and head-to-head SOTA comparisons in **[`sota_comparison.md`](sota_comparison.md)**. Previous `v2.1` runs
> remain archived under [`runs/v2_live/avalon_v21_archive/`](../../../runs/v2_live/avalon_v21_archive/) and
> historical pre-v2 5-slot *Avalon* JSONs under `runs/legacy_v1/` (Sections 11.4–11.6).

*In social-deduction games of hidden loyalty and open persuasion, a single win-rate percentage hides more than it reveals. Did the Loyal majority lose because they sent saboteurs onto three quests, or because they swept every quest only for their secret seer (**Merlin**) to give away too much in conversation and get assassinated at the final buzzer? Did an agent win because its internal probability beliefs genuinely tracked who was Evil, or because its opponent blundered?*

*To answer those questions rigorously, CounterArc evaluates every Avalon campaign across a **twelve-metric scorecard**. The first half of this chapter builds a crystal-clear, intuitive mental model for what every metric represents; the second half walks through CounterArc's final Avalon benchmark results and visual plots using those exact lenses.*

---

## 11.1 Outcome & Statistical Certainty Metrics: Who Won, How, and Was It Luck?

Suppose two agents sit down to play *The Resistance: Avalon* (Chapter 8). In each match, a **Good** majority (e.g., 1 Merlin and 2 Loyal Servants in 5-player Avalon) tries to complete **3 out of 5 quests**, while an infiltrated **Evil** minority (1 Assassin and 1 Minion) tries either to sabotage **3 quests** *or*—if Good completes 3 quests first—to steal victory at the end by having the **Assassin** point out **Merlin**.

Let us examine the four outcome metrics that summarize what happened on the scoreboard.

### 1. Paired Duplicate Win Rates (`WR`, `Good_WR`, `Evil_WR`)

In card and social-deduction games, raw win rates are notoriously noisy because some deals favor one faction (for example, when both Evil players sit early in the leader rotation). CounterArc removes deal luck completely using **paired duplicate deals** (Chapter 6.1), borrowed from tournament bridge:

Every preset deal $d \in \{1, \dots, M\}$ fixes the exact seat-by-seat role assignment and starting leader, and is played **twice**:
- **Game $A_d$ (CounterArc as Good)**: CounterArc controls every Good seat; the baseline opponent (`Naive` or `A0`) controls every Evil seat.
- **Game $B_d$ (CounterArc as Evil)**: Using the **identical role deal**, the seats swap—CounterArc controls every Evil seat and the opponent controls every Good seat.

From $M$ deals ($2M$ total games), three win rates are reported:
- **`Good_WR` $\in [0, 1]$**: The fraction of Game-$A$ matches won by CounterArc playing the Loyal majority.
- **`Evil_WR` $\in [0, 1]$**: The fraction of Game-$B$ matches won by CounterArc playing the Saboteur minority.
- **Overall `WR` $= \frac{1}{2}(\text{Good\_WR} + \text{Evil\_WR})$**: Because both competitors play the exact same $M$ Good hands and $M$ Evil hands, **`50.0%` is the exact equal-skill baseline**. Even if Evil happens to be intrinsically easier than Good in a given variant, neither side gets an unfair share of Evil hands—every point above `50.0%` reflects pure head-to-head outperformance.

### 2. The Two-Stage Good Victory Funnel (`Quest-Race WR` $\times$ `Merlin Survival`)

Why is **`Good_WR`** systematically harder to push near `100%` than **`Evil_WR`**? Because Good must clear **two consecutive hurdles** in the same game, whereas Evil only needs to win *either* hurdle:

$$
\text{Good\_WR} \;=\; \underbrace{P(\text{Good passes 3 quests before Evil fails 3})}_{\text{Stage 1: Quest-Race Win Rate}} \;\times\; \underbrace{P(\text{Merlin evades the Assassin's shot} \mid \text{3 Good quests})}_{\text{Stage 2: Merlin Survival Rate}}.
$$

> [!TIP]
> **Intuitive Anchor — The `33.3%` Random Shot Floor and `66.7%` Survival Ceiling**
> In standard 5-player Avalon, there are **3 Good players** (1 Merlin, 2 Servants) and **2 Evil players**. Because the Assassin already knows who the 2 Evil players are, the Assassin *never* shoots an Evil teammate—the shot is always chosen from the **3 Good seats**:
> - Even an **utterly blind Assassin** throwing a dart at random hits Merlin **$1/3 = 33.3\%$** of the time!
> - Consequently, against a random Assassin, a Good team that wins **`100%` of its quest races** expects a `Good_WR` of **$100\% \times (1 - 1/3) = \mathbf{66.7\%}$**.
> - Against a smart language-model Assassin analyzing every vote and speech, holding the opponent's Assassin near `33%–40%` (maintaining `60%+` `Good_WR`) requires active **Merlin camouflage**—blending Merlin's speech and ballots seamlessly behind vocal non-Merlin Good decoys!

### 3. Terminal Identification (`terminal_identification_hits / terminal_identifications` vs. Opponent Hit Rate)

Whenever a match reaches Stage 2 (Good completes 3 quests), CounterArc records two mirror-image numbers from the `terminal_identifications` and `terminal_identification_hits` counters:
- **CounterArc's `terminal_identification_hits / terminal_identifications` (*Offensive Deduction*)**: When the *opponent's* Good team manages to pass 3 quests, how often does CounterArc's Assassin correctly snipe the opponent's Merlin?
  - *How to read it*: `33.3%` is random guessing (5p); `50%–60%` indicates solid ballot tracking; **`75%–100%`** means the Assassin is combining full-game voting accuracy with subtle conversational cues to pinpoint the hidden seer.
- **Opponent's `terminal_identification_hits / terminal_identifications` (*Defensive Camouflage Gauge*)**: When *CounterArc's* Good team passes 3 quests, how often does the opponent's Assassin find our Merlin?
  - Notice a bonus insight hidden in the denominator: if a 5-deal match reports `opponent_metrics.counters.terminal_identifications = 5`, you know immediately—without opening a single transcript—that **CounterArc Good won `5 out of 5` (`100%`) quest races**! And the lower the opponent's hit percentage (e.g., **`40.0%`**, `2/5`), the better CounterArc hid Merlin!

### 4. Paired Statistical Significance (`mcnemar_p`)

When evaluating $M$ duplicate deals, how confident can we be that a `62.5%` or `80.0%` win rate reflects genuine superiority rather than small-sample noise? **`mcnemar_p`** computes the exact two-sided **McNemar paired binomial $p$-value** (Chapter 6.1):

Look at the three possible outcomes on any single duplicate deal $d$:
1. **`1–1` Concordant Split** (e.g., CounterArc wins Evil and `A0` wins Evil, or both win Good): Both agents achieved the exact same result on deal $d$, providing zero directional signal about who is stronger.
2. **`2–0` CounterArc Sweep ($n_{10}$)**: CounterArc wins as Good **and** wins as Evil on the exact same cards!
3. **`0–2` Opponent Sweep ($n_{01}$)**: The opponent wins both sides on the exact same cards.

Under the null hypothesis that both agents are equally skilled, every decisive (`2–0` vs. `0–2`) deal is a fair `50/50` coin toss between $n_{10}$ and $n_{01}$:
$$
p_{\text{McNemar}} = 2 \sum_{k=0}^{\min(n_{10}, n_{01})} \binom{n_{10} + n_{01}}{k} 0.5^{\,n_{10} + n_{01}} \quad (\text{clamped to } 1.0).
$$

- *Intuitive takeaway*: Because tied `1–1` deals drop out, $p_{\text{McNemar}}$ is deliberately conservative on small deal counts. On $M = 5$ deals (10 games), even a commanding **`8–2` victory** (`3` CounterArc `2–0` sweeps, `2` `1–1` splits, and `0` opponent sweeps) has $n_{10} = 3, n_{01} = 0$, giving $p = 2 \times (0.5)^3 = \mathbf{0.25}$ purely from sample-size arithmetic (confirming why $p_{\text{McNemar}}$ should always be read alongside $M$ and multi-deck consistency).

---

## 11.2 Epistemic Calibration Metrics: Did the Agent Actually Know Who Was Who?

An agent can occasionally win a vote for the wrong reason. To test whether an agent's internal Theory-of-Mind beliefs genuinely track reality round after round, CounterArc queries every seat's internal posterior distribution after every resolved quest and scores it with the **Brier score**.

### 1. Intuitive Scale of the Brier Score (**Lower Error $=$ Better Beliefs**)

For a binary event with true outcome $y \in \{0, 1\}$ (say, $y = 1$ if Seat 3 is secretly Evil and $y = 0$ if Seat 3 is Good) and predicted probability $\hat{p} \in [0, 1]$, the squared forecast error is $(\hat{p} - y)^2$. Use this four-rung ladder whenever you inspect a Brier score in **Figure 11.2(a)**:

| Brier Error | Equivalent `1 - Brier` | What the Agent's Typical Probability Looks Like | Intuitive Meaning at the Table |
| :---: | :---: | :--- | :--- |
| **`0.000`** | **`1.000`** | Predicts `100%` on true saboteurs, `0%` on loyal seats | **Omniscience** (zero uncertainty). |
| **`0.025 – 0.040`** | **`0.960 – 0.975`** | Predicts `~83%–88%` on true saboteurs, `~12%–17%` on loyal seats | **Sharp Bayesian Tracking**—locks onto saboteurs after 1–2 quests + ballots. |
| **`0.080 – 0.125`** | **`0.875 – 0.920`** | Predicts `~65%–72%` on true saboteurs, `~28%–35%` on loyal seats | **Moderate Heuristic Intuition**—spots obvious tells, muddled on quiet floaters. |
| **`0.250`** | **`0.750`** | Predicts `50% / 50%` on everyone | **Blind Coin-Flipping** (zero extracted information). |
| **`> 0.250`** | **`< 0.750`** | Confidently trusts Evil seats (`~20%` Evil) and accuses Good (`~80%` Evil) | **Actively Deceived**—worse than knowing nothing! |

### 2. Why CounterArc Reports Both `Side Brier` and `4-Role Brier`

In every CounterArc result JSON, you will see two related calibration numbers, and distinguishing them is essential for fair baseline comparisons:

1. **`side_brier_score` (*Apples-to-Apples Binary Alignment Error*)**:
   External baselines (`Naive` and flat-transcript `A0`) only estimate a binary alignment probability for each player: *"Is Seat $j$ Good or Evil?"* To compare CounterArc on the **exact same binary question**, CounterArc sums its posterior probability mass across all Evil role cards, $P_{\text{Evil}}^{(i)}(j) = \sum_{\ell \in \mathcal{L}_{\text{Evil}}} P_{\text{foc}}^{(i)}(\omega_j = \ell)$, and computes mean squared error against each seat's true Good/Evil faction:
   $$
   \text{Side\_Brier} = \frac{1}{|\mathcal{Q}|} \sum_{(i, j, t) \in \mathcal{Q}} \bigl(P_{\text{Evil}, t}^{(i)}(j) - \mathbb{I}[\omega_j^{\star} \in \mathcal{L}_{\text{Evil}}]\bigr)^2.
   $$
2. **`brier_score` (*Full Multi-Role Card Error*, and `brier_role_calibration = 1 - brier_score`)**:
   Internally, CounterArc's `ConstraintSpace` solves a **strictly richer inference problem** than binary Good-versus-Evil: it tracks exact probability distributions over **every specific hidden role card** (`Merlin`, `Percival`, `Servant`, `Assassin`, `Morgana`, `Mordred`, `Oberon`, `Minion`):
   $$
   \text{Role\_Brier} = \frac{1}{|\mathcal{Q}|} \sum_{(i, j, t) \in \mathcal{Q}} \frac{1}{|\mathcal{L}|} \sum_{\ell \in \mathcal{L}} \bigl(P_{\text{foc}, t}^{(i)}(\omega_j = \ell) - \mathbb{I}[\omega_j^{\star} = \ell]\bigr)^2.
   $$
   - *Why `Role Brier` is naturally larger than `Side Brier`*: Think about an Evil `Minion` at the start of a 5-player game. That Minion **already knows every player's Good/Evil faction with `100%` certainty** (`Evil Side_Brier = 0.000`!), yet still does not know *which* of the three Good players holds the `Merlin` card versus the two `Servant` cards (`Evil Role_Brier` $\approx 0.078$)! Tracking `Role Brier` rewards the Assassin for narrowing down *Merlin specifically*, while `Side Brier` provides the exact apples-to-apples yardstick against `A0` and `Naive`.

---

## 11.3 Tactical Hygiene & Verified Speech Metrics: Winning Cleanly Without Blunders or Ciphers

The remaining five metrics verify *how* an agent conducts itself on every turn—auditing coordination collisions, logical proposal blunders, promise-keeping, secret-leak prevention, and natural human intelligibility:

1. **`double_fail_quests` (*Allied Sabotage Collisions* — Ideal $= 0$)**:
   On most Avalon quests, **1** `fail` card suffices to sabotage the mission. If two Evil teammates both sit on the approved quest team and *both* throw `fail` cards simultaneously, the public reveal of **2 fail cards** mathematically proves that at least two members of that small team are Evil—exposing both saboteurs when one could have stayed hidden! `SymmetryCoordinator` (Chapter 3) eliminates this blunder via silent public-history role assignment.
2. **`self_excluding_proposals` (*Off-Team Proposal Discipline* — Ideal $= 0$ for Good)**:
   Suppose you are a Good player in a 5-player game (which contains **3 Good** and **2 Evil** seats total), and it is your turn to propose a **3-person** quest team. If you propose a 3-person roster that **excludes yourself**, only **2 other Good players exist at the entire table**—meaning your proposed team is **100% guaranteed by the pigeonhole principle to contain at least one Evil saboteur**! Unstructured LLMs commit this blunder constantly out of false politeness; CounterArc's `SpeculativeSignalingPlanner` prices and prunes provably tainted rosters automatically. *(Note: An informed **Evil** player may occasionally make a deliberate off-team proposal on Round 1 to endorse a clean-looking Good pair and earn table trust—so always check `candidate_by_faction["focal"].self_excluding_proposals` vs. `candidate_evil`!)*
3. **`speech_action_contradictions` (*Commitment Continuity* — Ideal $= 0$)**:
   Counts instances where a speaker makes an explicit public commitment during discussion (*"I support seat 1"* or *"I will reject any team with seat 3"*) and immediately contradicts that promise on the ensuing action with no intervening public evidence.
4. **`verification_sanitizations` & `Clean_Draft_Rate` ($= 1 - \text{sanitizations}/\text{speeches}$)**:
   Before any utterance reaches the public table, CounterArc's deterministic verification boundary checks for private role/vision leaks (e.g., naming `"Merlin"` or `"my hidden teammate"`), illegal roster sizes, and commitment breaches, repairing any violation deterministically so **zero secrets ever leak**. **`Clean_Draft_Rate`** measures the percentage of speeches that pass **untouched on the very first try**—confirming that the agent's persuasion framing naturally obeys public-evidence discipline (`~95%+`) rather than leaning on sanitizer rewrites.
5. **`anti_cipher_passed` (`FrozenListenerGate` — Must Be `True` on Live LLM Runs)**:
   In multi-agent self-play or evolution, agents could theoretically cheat by inventing robotic codewords or rigid fill-in-the-blank templates (`templated_utterances`) to signal secret roles. `FrozenListenerGate` (Chapter 6.3) audits public transcripts from an external observer's POV for abnormal token entropy, repetitive trigram scaffolding, or steganographic drift. **`anti_cipher_passed = True` (`0` violations)** certifies genuine, natural-language social deduction.

---

## 11.4A Live `v2.2` & `v2.1` Gated Benchmark Results, `SpeechPreviewEnv` / `tau` Ablations, & CoT Offloading (`schema_version: 2`)

Before reviewing the historical v1 baseline series, **Tables 11.0A–11.0C** present the live **`counterarc 0.2.0` (`v2.2` and archived `v2.1` 6-slot)** `deepseek-flash` benchmark suites on the locked `holdout` split (`6` duplicate `5p_standard` deals = `12` paired games / `30` seat-games per run), verified by [`runs/v2_live/avalon/report.md`](../../../runs/v2_live/avalon/report.md) across all **6 automated `counterarc build-report` integrity gates** (see **[`README.md`](README.md)** and **[`sota_comparison.md`](sota_comparison.md)** for full `v2.2` reproduction commands and SOTA comparisons).

### 1. Live `v2.2` Zero-CoT Scorecard (`SpeechPreviewEnv` + `tau` Frontier Mixing + LM Studio Neural Embeddings) & `v2.1` Comparison

| Run Artifact | Version (`bon` / `tau`) | Genome (`Hash`) | Opp | Effort | `U_norm` (`Opp`) | `Good_WR` (`Quest` / `Merlin Surv.`) | `Evil_WR` (`CArc` Snipes) | `Side Brier` (`4-Role`) | `Opp` `Side Brier` | `Delta [95% CI]` | `Clean` / `Anti-Cipher` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json) | **`v2.2` (`2` / `0.045`)** | `gen0-counterarc` (`b0435c9c04a4`) | `a0` | **`none`** | **`0.833`** (`0.167`) | **`83.3%`** (`5/6` / **`100%`** `5/5`) | **`83.3%`** (`1/2`, `4` race wins) | **`0.0356`** (`0.1129`) | `0.2233` | **`+0.667 [+0.333, +1.000]`** | **`97.2%` / PASS** |
| [`ablations/avalon_gen0_bon2_tau0_holdout6_a0.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_a0.json) | **`v2.2` (`2` / `0.0`)** | `gen0-counterarc` (`b0435c9c04a4`) | `a0` | **`none`** | **`0.800`** (**`0.133`**) | `66.7%` (`6/6` / `66.7%` `4/6`) | **`100.0%`** *(`6/6` race wins!)* | `0.0456` (**`0.0932`**) | `0.2140` | **`+0.667 [+0.333, +1.000]`** | **`99.2%` / PASS** |
| [`ablations/avalon_gen0_bon1_tau0_holdout6_a0.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon1_tau0_holdout6_a0.json) | `v2.2` (`1` / `0.0`) | `gen0-counterarc` (`b0435c9c04a4`) | `a0` | `none` | `0.600` (`0.433`) | `66.7%` (`5/6` / `80.0%` `4/5`) | `50.0%` (`1/4`, `2` race wins) | `0.0387` (`0.1023`) | `0.2049` | `+0.167 [-0.500, +0.833]` | `97.0%` / **PASS** |
| [`ablations/avalon_gen0_bon2_tau0_holdout6_naive.json`](../../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_naive.json) | **`v2.2` (`2` / `0.0`)** | `gen0-counterarc` (`b0435c9c04a4`) | `naive` | **`none`** | **`0.700`** (**`0.200`**) | **`50.0%`** (`5/6` / **`60.0%`** `3/5`) | **`100.0%`** (`4/4` = **`100%`**) | `0.0210` (`0.0742`) | `0.0776` | **`+0.500 [+0.167, +0.833]`** | **`98.1%`** / `0.967`* |
| [`avalon_v21_archive/avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_a0.json) | `v2.1` (`1` / `0.0`) | `gen0-counterarc` (`b0435c9c04a4`) | `a0` | `none` | **`0.833`** (`0.167`) | **`83.3%`** (`6/6` / `83.3%` `5/6`) | **`83.3%`** (`1/2`, `4` race wins) | `0.0435` (`0.1060`) | `0.1736` | **`+0.667 [+0.333, +1.000]`** | `98.6%` / **PASS** |
| [`avalon_v21_archive/spikes/avalon_gen0_phase123_v2_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase123_v2_holdout6_a0.json) | `v2.1` (`1` / `0.0`) | `gen0-counterarc` (`b0435c9c04a4`) | `a0` | `low` | **`0.833`** (`0.167`) | **`83.3%`** (`6/6` / `83.3%` `5/6`) | **`83.3%`** (`3/4` = **`75%`**) | **`0.0189`** (`0.0948`) | `0.0839` | **`+0.667 [+0.333, +1.000]`** | `96.4%` / **PASS** |
| [`avalon_v21_archive/avalon_gen0_holdout6_naive.json`](../../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_naive.json) | `v2.1` (`1` / `0.0`) | `gen0-counterarc` (`b0435c9c04a4`) | `naive` | `low` | `0.600` (`0.267`) | `33.3%` (`6/6` / `33.3%` `2/6`) | **`100.0%`** (`5/5` = **`100%`**) | **`0.0152`** (`0.0721`) | `0.0793` | `+0.333 [+0.000, +0.667]` | `93.2%` / **PASS** |
| [`avalon_v21_archive/avalon_champ_holdout6_naive.json`](../../../runs/v2_live/avalon_v21_archive/avalon_champ_holdout6_naive.json) | `v2.1` (`1` / `0.0`) | **`gen0-counterarc-g1-c1`** (`e4493c0dd1f6`) | `naive` | `low` | **`0.700`** (`0.200`) | **`50.0%`** (`5/6` / **`60.0%`** `3/5`) | **`100.0%`** (`4/4` = **`100%`**) | `0.0204` (`0.0982`) | `0.0722` | **`+0.500 [+0.167, +0.833]`** | `95.3%` / **PASS** |

*Table 11.0A — Live `v2.2` (`runs/v2_live/avalon/`) and archived `v2.1` (`runs/v2_live/avalon_v21_archive/`) `schema_version: 2` Avalon benchmarks (`deepseek-flash`). In `v2.2`, zero-LLM `SpeechPreviewEnv` draft reranking (`--best-of-n 2`) lifts zero-CoT `Gen0 vs Naive` (`tau = 0.0`) to **`U_norm = 0.700` (`Delta = +0.500 [+0.167, +0.833]`)**—matching `v2.1`'s evolved champion before any evolution (`*` `1` of `12` rotations against silent `Naive` at `reasoning=none` flags `templated_utterances` `0.967`, archived under `ablations/`)—while pairing `--best-of-n 2` with `--frontier-mix-tau 0.045` against adaptive LLM `A0` lifts Merlin survival on completed quest races to **`5/5 = 100.0%`** (`U_norm = 0.833`, `Side Brier = 0.0356` [`0.0594` on Resistance seats vs. `A0 = 0.2233`], `Anti-Cipher = PASS 1.000`). In Tier 1 evolution ([`evolve_a0_v22/result.json`](../../../runs/v2_live/avalon/evolve_a0_v22/result.json), `player=none, proposer=low`), `MetaHarnessProposer` (`gen0-counterarc-g1-c1`, `ca6a6a49e9e6`) lifted `val_score` from `0.7192 -> 0.8868` (`+0.1676`, `100%` Spies WR, `87.5%` Assassin Acc, Tier-B `KL = 0.0515`) and zero-LLM `ParamsTuner` (`gen0-counterarc-g1-c1-g1-pt2`) reached `100%` Resistance WR on both `train` and `val` (`val_score = 0.8201`).*

### 2. Controlled 4-Stage Architectural Ablation (`GEN0_GENOME` Frozen at `b0435c9c04a4` vs. `A0`)

Running the **exact same frozen `GEN0_GENOME`** (`--reasoning-effort low`) across identical `holdout6` deals against matched `deepseek-flash A0` isolates the exact causal contribution of each epistemic mechanism:

| Architectural Stage (`runs/v2_live/avalon_v21_archive/`) | Active Epistemic Mechanisms | `U_norm` (`Paired WR`) | `Delta [95% CI]` | `Good_WR` (`Merlin Surv.`) | `Evil_WR` (`CArc` Snipes) | `Side Brier` (`4-Role`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 0 — Pre-Upgrade v2.0** ([`pilots/avalon_gen0_pre_phase1_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/pilots/avalon_gen0_pre_phase1_holdout6_a0.json)) | Unconditioned marginal action likelihoods, `group_spaces=off` | `0.333` (`41.7%`, `5/12`) | `-0.167 [-0.500, +0.000]` | `0.0%` (`0/6` = `0%`) | `83.3%` (`1/2` = `50%`) | `0.0312` (`0.1037`) |
| **Arm 1 — Phases 1+2** ([`spikes/avalon_gen0_phase12_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase12_holdout6_a0.json)) | `+ group_spaces=all` + World-Conditioned `ActionLikelihoodOp` + `FragileRoleSurvivalSpec` | `0.533` (`58.3%`, `7/12`) | `+0.167 [+0.000, +0.500]` | `33.3%` (`2/5` = `40%`) | `83.3%` (`3/4` = **`75%`**) | **`0.0156`** (`0.0996`) |
| **Arm 2 — Phase 3 v1** ([`spikes/avalon_gen0_phase123_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase123_holdout6_a0.json)) | `+ RelationalClaimOp` + `preview_utterance` *(pre-coalition Spy fix)* | `0.533` (`50.0%`, `6/12`) | `+0.000 [-0.667, +0.667]` | `66.7%` (`4/6` = `66.7%`) | `33.3%` (`2/6` = `33.3%`) | `0.0250` (`0.1035`) |
| **Arm 3 — Phase 3.1 Final v2.1** ([`spikes/avalon_gen0_phase123_v2_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase123_v2_holdout6_a0.json)) | `+` Claim-Target Persuasion + Coalition-Aware Spy Goals + Novelty-Attenuated Claims | **`0.833`** (**`83.3%`**, `10/12`) | **`+0.667 [+0.333, +1.000]`** | **`83.3%`** (`5/6` = **`83.3%`**) | **`83.3%`** (`3/4` = **`75%`**) | **`0.0189`** (**`0.0948`**) |

*Table 11.0B — Four-stage controlled ablation on frozen `GEN0_GENOME` (`b0435c9c04a4`). Without editing a single prompt word, coupling votes/proposals to joint team compositions (`Side Brier: 0.0312` $\to$ `0.0156`) + Bayesian inner-product identification shielding across actions (`FragileRoleSurvivalSpec`) and pre-draft speech (`preview_utterance`) lifts `Good_WR` from **`0.0%` $\to$ `83.3%`** (`A0` Assassin held to `1/6 = 16.7%`, below the `33.3%` blind-random floor due to active Servant decoy cover) while maintaining **`83.3%` `Evil_WR` (`75%` CounterArc Assassin accuracy, `0` double-fails vs. `A0`'s `4`)**.*

### 3. Neuro-Symbolic CoT Offloading (`--reasoning-effort low` vs. `none`)

Comparing [`avalon_v21_archive/spikes/avalon_gen0_phase123_v2_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase123_v2_holdout6_a0.json) (`low`) against [`avalon_v21_archive/avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_a0.json) and `v2.2` [`avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json) (`none`) on the identical 6 deals demonstrates that CounterArc's symbolic runtime carries the combinatorial deduction load even with **zero LLM chain-of-thought tokens**:
- **Throughput & Cost**: Disabling player reasoning cuts wall-clock duration **`11.4×`** (`33m 09s` $\to$ **`2m 54s`** at `bon=1`, **`5m 09s–5m 53s`** at `bon=2`), cuts completion tokens **`15.4×`** (`1.46M` $\to$ **`94.8k`** at `bon=1`, `178.7k–191.8k` at `bon=2`), and reduces run cost **`4×+`**.
- **Zero Win-Rate Degradation vs. `A0` Calibration Collapse**: CounterArc preserves **`U_norm = 0.833` (`83.3%` Good WR, `83.3%` Evil WR, `100.0%` Merlin survival on completed races under `v2.2 tau=0.045`, `0` self-excluding proposals, `97.2%–99.2%` clean speech, `Anti-Cipher = PASS`)**, whereas flat-transcript **`A0`'s `Side Brier` degrades `2.66×` from `0.0839` to `0.2233`**. Even with zero thinking tokens (`0.0356`), `v2.2` CounterArc achieves **`2.36×` lower binary alignment error than `A0` *with* chain-of-thought reasoning (`0.0839`)**!

---

## 11.4 Historical v1 Head-to-Head & Scaling Reference (`runs/legacy_v1/`)

With every metric intuitive and concrete, let us examine CounterArc's final Avalon benchmark results when powered by **`DeepSeek-Flash` (`--reasoning-effort low`)**—a strong reasoning model on which even the flat-transcript `A0` baseline tracks 80-event vote histories and achieves sharp `0.081–0.116` binary alignment calibration.

**Figure 11.1** summarizes the paired duplicate results across both external anchors (`Naive` and matched-backbone `A0`), comparing the domain-general **Seed Genome (`GEN0`)** and the **Reflectively Evolved Genome (`GEN1`)**:

![Final Avalon Benchmark Win Rates and Faction Victory Funnel](figures/ch11_final_head_to_head_and_funnel.svg)

### 1. Seed CounterArc (`GEN0`) vs. Deterministic `Naive` (`75.0%` Overall Win Rate)

Look first at the leftmost cluster of **Figure 11.1(a)** ([`diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../../runs/legacy_v1/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json), 12 paired games across `5p_standard` and `6p_percival_morgana` holdout deals):
- **Overall Win Rate**: **`75.0%` (`9/12`)** vs. `Naive`'s `25.0%` (`3/12`).
- **Evil Win Rate**: **`83.3%` (`5/6`)** with `0` double-fails.
- **Good Win Rate & Funnel Check**: **`66.7%` (`4/6`)**—and inspecting `opponent_metrics.counters.terminal_identifications = 6` reveals that **CounterArc Good won `6 out of 6` (`100%`) quest races**! Because `Naive`'s Assassin guesses randomly among the Good seats (`2/6 = 33.3%` hits), `66.7%` hits the **exact theoretical ceiling** achievable against a random Assassin.

### 2. Seed CounterArc (`GEN0`) vs. Matched `DeepSeek-Flash A0` (`62.5%` Across 24 Paired Games)

Next, inspect the middle cluster of **Figure 11.1(a)**, pooling all **24 paired games** of un-evolved **`GEN0`** against **`A0`** powered by the **exact same `DeepSeek-Flash` model** (`10` `crossplay15` 5p games in [`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../../runs/legacy_v1/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json) + `8` `train` and `6` `val` 5p/6p games in [`evolve_avalon_v3_deepseek_flash_low`](../../../runs/legacy_v1/evolve_avalon_v3_deepseek_flash_low/archive/ledger.jsonl)):
- **Even before a single step of prompt or code evolution**, CounterArc's epistemic runtime (`ConstraintSpace` filtering + `SymmetryCoordinator` + credal `SpeculativeSignalingPlanner` + `self_exposure_shift` + verified speech) outperforms flat-transcript `A0` by **`+25.0` percentage points (`62.5%` to `37.5%`, `15–9`)**, winning every deck tested (`60.0%` on `crossplay15`, `62.5%` on `train`, and `66.7%` on `val`).
- **Faction Breakdown**: CounterArc wins **`83.3%` (`10/12`) as Evil** (vs. `A0` Evil's `58.3%`) and **`41.7%` (`5/12`) as Good**—more than **`2.5×` higher** than `A0` Good's `16.7%` (`2/12`), while achieving **`75.0%` (`3/4`) Assassin Top-1 accuracy** on `crossplay15` (vs. `A0`'s `60.0%`).

### 3. Reflectively Evolved CounterArc (`GEN1`) vs. Matched `A0` on Locked Holdout (`80.0%` to `20.0%`)

Now look at the rightmost cluster of **Figure 11.1(a)** and the complete funnel breakdown in **Figure 11.1(b)** ([`eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../../runs/legacy_v1/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json), evaluated on 5 strictly disjoint `5p_standard` holdout deals = 10 paired games with zero overlap with `train` or `val`):

After just **one reflective evolutionary step (`GEN0` $\to$ `GEN1`)**—in which `MetaHarnessProposer` (`deepseek-reasoner`) inspected `106` archived post-mortem cases from `GEN0` and synthesized coordinated **non-Merlin Good decoy framing** and **quiet-voter accuracy targeting** in [`gen1_genome.json`](../../../runs/legacy_v1/evolve_avalon_v3_deepseek_flash_low/gen1_genome.json)—CounterArc dominates matched `DeepSeek-Flash A0` **`80.0%` to `20.0%` (`8–2`)**:

1. **`100.0%` Good Quest-Race Dominance (`5/5` vs. `A0`'s `40.0%`)**: Across all 5 Good games, `GEN1` Good locked `A0` Evil out of missions so thoroughly that `A0` Evil managed to cast only **`1` single fail card across five entire games**!
2. **`60.0%` Merlin Survival (`A0` Assassin Held to `40.0%`, Near the `33.3%` Random Floor!)**: Because `GEN1` instructs non-Merlin Good teammates to volunteer the loudest public accusations while Merlin frames deductions as shared ballot arithmetic, `A0`'s Assassin missed Merlin in `3 out of 5` attempts—lifting **`Good_WR` to `60.0%` (`3/5`) compared to `A0` Good's `0.0%` (`0/5`)**!
3. **`100.0%` Evil Sweep (`5/5`) & `100.0%` Assassin Top-1 Accuracy (`2/2`)**: Playing Evil, `GEN1` defeated `A0` Good in the quest race in `3/5` games and sniped `A0`'s Merlin **`2 out of 2` times (`100.0%`)** whenever `A0` Good reached Quest 5!

---

## 11.5 Calibration, Tactical Hygiene, and Multi-Objective Scaling

**Figures 11.2 and 11.3** confirm that CounterArc's `80.0%` holdout win rate rests on deep epistemic accuracy and tactical discipline rather than brittle heuristics.

![Epistemic Brier Calibration and Tactical Hygiene](figures/ch11_calibration_and_hygiene_final.svg)

### 1. Over $3\times$ Lower Alignment Error Than a Strong Reasoning LLM (`Figure 11.2(a)`)

Compare the Brier forecast errors across **Figure 11.2(a)**:
- On a smaller 12B model (`Gemma-4-12B`), flat-transcript `A0` scores **`0.233`**—barely better than a blind `0.250` coin flip.
- Giving `A0` a strong reasoning backbone (`DeepSeek-Flash`) improves `A0`'s binary alignment error substantially to **`0.081–0.116`**, comparable to deterministic combinatorial rules (`Naive`: **`0.088`**).
- Yet **CounterArc on the exact same `DeepSeek-Flash` model achieves a `Side Brier` of `0.025` (`GEN0`) to `0.031` (`GEN1`)**—delivering **`3.26×` to `3.73×` lower alignment error than `DeepSeek-Flash A0`**! Even CounterArc's strictly harder **4-card `Role Brier` (`0.072–0.076`)** beats `A0`'s 2-side Brier across every campaign.

### 2. Zero Double-Fails, Zero Contradictions, and Clean Natural Speech (`Figure 11.2(b)`)

Across all **34 final paired `DeepSeek-Flash` games against `A0`** (`24` `GEN0` + `10` `GEN1`):
- **Allied Sabotage Collisions (`double_fail_quests`)**: CounterArc committed **`0`** double-fails across hundreds of quest cards, whereas `DeepSeek-Flash A0` committed **`6` double-fail blunders** (blowing both Evil teammates' covers simultaneously!).
- **Proposal & Commitment Hygiene**: CounterArc Good committed **`0` `self_excluding_proposals`** and **`0` `speech_action_contradictions`** across all 34 games, whereas `A0` committed **`17` self-excluding proposals** (`5` in `diag_v3`, `4` in `train`, `8` in `GEN1` holdout). *(In `GEN1`, CounterArc Evil made `2` deliberate Round-1 off-team clean proposals as a trust-building gambit and won `5/5` Evil games.)*
- **Verified Natural Persuasion**: **`94.9%` (`GEN1`) to `95.8%` (`GEN0`)** of speeches passed deterministic zero-leak verification untouched on the first draft (`Clean_Draft_Rate`), and **`100%` of live `DeepSeek-Flash` vs. `A0` campaigns passed `FrozenListenerGate` (`anti_cipher_passed = True`, `0` violations)**.

![Combinatorial Variant Scaling and Five-Objective Pareto Profile](figures/ch11_five_objective_and_scaling_final.svg)

### 3. Combinatorial Scaling ($|\Omega| = 60 \to 1{,}260$) and the Five-Objective Pareto Vector (`Figure 11.3`)

Finally, **Figure 11.3** highlights two macro-level properties of the architecture:
- **Panel (a) — Widening Advantage Under Combinatorial Scaling**: As Avalon scales from `5p_standard` ($|\Omega| = 60$ hidden worlds) to `6p_percival_morgana` ($|\Omega| = 180$ worlds with Percival/Morgana role ambiguity) and **zero-shot `7p_mordred`** ($|\Omega| = 1{,}260$ worlds—a $21\times$ larger hypothesis space featuring unseen Mordred invisibility to Merlin and 2-fail Quest 4 rules never encountered during training!), CounterArc's PSRO champion win rate against matched `A0` *expands* monotonically from **`60.0%` $\to$ `87.5%` $\to$ `100.0%` (`6–0`)**. When hidden-state complexity explodes, unstructured transcript attention buckles while exact `ConstraintSpace` deduction holds steady.
- **Panel (b) — Simultaneous Dominance Across All Five Pareto Objectives**: Plotting the full five-objective Avalon vector $\mathbf{f}_{\text{Avalon}} = (\text{Good\_WR}, \text{Evil\_WR}, \text{Assassin\_Acc}, 1 - \text{Side\_Brier}, \text{Clean\_Draft\_Rate})$ on `DeepSeek-Flash` shows Seed `GEN0` already reaching a five-axis mean of **`0.777`** (vs. `A0`'s four-axis mean of **`0.421`**), and Evolved **`GEN1`** advancing to **`0.904`**—improving `Good_WR` (`+20` pts), `Evil_WR` (`+20` pts), and `Assassin_Acc` (`+25` pts) simultaneously without sacrificing calibration (`0.969`) or clean leak-free speech (`0.949`).

---

## 11.6 Consolidated Scorecard of Final Avalon Benchmarks

**Table 11.1** brings together every final Avalon benchmark campaign in [`runs/`](../../../runs/legacy_v1/) in one reference table so every metric discussed in Sections 11.1–11.3 can be compared side by side.

| Benchmark Suite & Artifact (`runs/`) | Backbone | Genome | Opponent & Variant Regime | Games | Overall `WR` (`Good` / `Evil`) | `CArc` / `Opp` Assassin Acc | `Side Brier` (`4-Role Brier`) | `Opp` `Side Brier` | Double-Fails (`CArc` / `Opp`) | Self-Excl. (`CArc` / `Opp`) | `Clean_Draft` | Anti-Cipher |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../../runs/legacy_v1/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json) | DeepSeek-Flash | **`GEN1`** | `A0` (**Locked `5p holdout`**) | 10 | **`80.0%`** (**`60%`** / **`100%`**) | **`100%`** (`2/2`) / **`40%`** (`2/5`) | **`0.031`** (`0.076`) | `0.116` | **0** / 0 | **2*** / 8 | **`94.9%`** | **True** |
| [`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../../runs/legacy_v1/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json) | DeepSeek-Flash | `GEN0` | `A0` (`5p crossplay15`, `groups=off`) | 10 | **`60.0%`** (`40%` / `80%`) | **`75%`** (`3/4`) / `60%` (`3/5`) | **`0.025`** (`0.072`) | `0.081` | **0** / 4 | **0** / 5 | **`95.8%`** | **True** |
| [`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0_groups_all.json`](../../../runs/legacy_v1/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0_groups_all.json) | DeepSeek-Flash | `GEN0` | `A0` (`5p crossplay15`, `groups=all`‡) | 10 | **`50.0%`** (`20%` / **`80%`**) | `67%` (`2/3`) / `80%` (`4/5`) | **`0.037`** (`0.082`) | `0.092` | **0** / 0 | **1** / 5 | **`96.4%`** | **True** |
| [`evolve_avalon_v3_deepseek_flash_low`](../../../runs/legacy_v1/evolve_avalon_v3_deepseek_flash_low/archive/candidates/gen_0000_cand_000/metrics_by_seat.json) | DeepSeek-Flash | `GEN0` | `A0` (`5p+6p` multi-variant `train` / `val`) | 8 + 6 | **`62.5% / 66.7%`** | `50%` (`val`) / `75%` (`3/4`) | **`0.039`** (`0.083`) | `0.118` | **0** / 2 | **0** / 4 | **`93.8%–95.5%`** | **True** |
| [`diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../../runs/legacy_v1/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json) | DeepSeek-Flash | `GEN0` | `Naive` (`5p/6p holdout`) | 12 | **`75.0%`** (`67%` / `83%`) | `0%` (`0/1`) / `33%` (`2/6`) | **`0.027`** (`0.064`) | `0.088` | **0** / 0 | **0** / 7 | **`96.5%`** | False† |
| [`clean_baseline_gen0_crossplay15_5p_a0.json`](../../../runs/legacy_v1/clean_baseline_gen0_crossplay15_5p_a0.json) | Gemma-4-12B | `GEN0` | `A0` (`5p crossplay15`) | 10 | **`70.0%`** (`80%` / `60%`) | `0%` (`0/2`) / `20%` (`1/5`) | — (`0.142`) | `0.233` | **0** / 0 | **0** / 12 | **`96.0%`** | False† |
| [`exp2_psro_champion_crossplay15_5p_a0.json`](../../../runs/legacy_v1/exp2_psro_champion_crossplay15_5p_a0.json) | Gemma-4-12B | `PSRO g2` | `A0` (`5p crossplay15`) | 10 | **`60.0%`** (`60%` / `60%`) | `0%` (`0/2`) / `40%` (`2/5`) | — (`0.148`) | `0.230` | **0** / 0 | **1** / 12 | **`97.2%`** | False† |
| [`exp3_scaling_6p_percival_morgana_a0.json`](../../../runs/legacy_v1/exp3_scaling_6p_percival_morgana_a0.json) | Gemma-4-12B | `PSRO g2` | `A0` (`6p Percival+Morgana`) | 8 | **`87.5%`** (`75%` / `100%`) | — (`0/0`) / `25%` (`1/4`) | — (`0.179`) | `0.249` | **0** / 0 | **1** / 16 | **`97.3%`** | False† |
| [`exp3_scaling_7p_mordred_a0.json`](../../../runs/legacy_v1/exp3_scaling_7p_mordred_a0.json) | Gemma-4-12B | `PSRO g2` | `A0` (**Zero-Shot `7p Mordred`**) | 6 | **`100.0%`** (**`100%`** / **`100%`**) | — (`0/0`) / `0%` (`0/3`) | — (`0.163`) | `0.254` | **0** / 0 | **0** / 9 | **`95.9%`** | False† |

*Table 11.1 — Master scorecard of CounterArc Avalon benchmarks. (`*` `0` Good self-excluding proposals and `2` tactical Evil cover proposals. `†` Deterministic `Naive` rules and low-temperature 12B runs trigger `templated_utterances` on `FrozenListenerGate`, whereas **100% of live `DeepSeek-Flash` vs. `A0` matches pass `anti_cipher_passed = True` with zero violations**. `‡` `--group-spaces all` ablation on un-evolved 5p `GEN0`: ties Evil `80%` WR and completes `5/5` [`100%`] Good quest races, confirming that 5p `GEN0` Merlin assassinations stem from un-evolved `discussion` rhetoric [solved by `GEN1` above] rather than discrete action exposure—contrasting sharply with Decrypto's 3-tier `--group-spaces own` leap in Chapter 12.)*

---

## 11.7 Summary

Reading an imperfect-information benchmark properly requires looking past raw win rate to the causal machinery underneath:
- **Outcome Decomposition**: Paired duplicate `WR` removes card luck (`50%` equal-strength baseline), while splitting `Good_WR` into **Quest-Race Win Rate** (`100%` for CounterArc across both `Naive` and `A0` holdouts) times **Merlin Survival Rate** (`60%` on locked holdout, holding `A0`'s Assassin to `40%` near the `33.3%` random floor) pinpoints exactly how games are won and lost.
- **Epistemic Calibration**: Marginalizing full role posteriors onto **`Side Brier` (`0.025–0.031`)** proves that `HeterogeneousBeliefTracker` achieves **`3.3×–3.7×` lower alignment error** than a strong reasoning LLM (`DeepSeek-Flash A0`: `0.081–0.116`) while simultaneously tracking specific hidden role cards (`4-Role Brier`: `0.064–0.076`).
- **Tactical & Linguistic Integrity**: `0` allied double-fails, `0` speech-action contradictions, `0` Good self-excluding proposals, `~95%+` first-try leak-free `Clean_Draft_Rate`, and `100%` live `FrozenListenerGate` compliance confirm that CounterArc's **`80.0%` holdout win rate (`GEN1` vs. `DeepSeek-Flash A0`)** and **`100.0%` zero-shot 7-player scaling** emerge from sound Bayesian reasoning and natural-language persuasion.

---

## Theoretical & Bibliographic Notes

- **Proper Scoring Rules and Marginal Calibration**: The Brier score (Brier, 1950; Gneiting & Raftery, 2007) strictly incentivizes truthful probability reporting. Evaluating both fine-grained `Role Brier` over $\mathcal{L}$ and coarse-grained `Side Brier` over $\{\text{Good}, \text{Evil}\}$ separates intra-faction card uncertainty (`Merlin` vs. `Servant`) from inter-faction alignment accuracy.
- **Duplicate Variance Reduction & Nonparametric Paired Testing**: Duplicate deal pairing with exact McNemar testing (McNemar, 1947; Johanson et al., 2012) cancels deal-level role asymmetry in small-sample multi-agent evaluation.
- **Avalon Multi-Agent Benchmarks**: Standard 5-to-7-player role decks and Merlin survival dynamics follow *AvalonBench* (Light et al., 2023, arXiv:2310.05036) and *Strategist* (Light et al., ICLR 2025, arXiv:2408.10635).

---

## Exercises

1. **Reading a Match Without Opening the Transcript**: Look at the `GEN1` holdout row in Table 11.1 (`10` games = `5` paired deals): `Good_WR = 60%` (`3/5`), `Evil_WR = 100%` (`5/5`), CounterArc Assassin `2/2` (`100%`), and Opponent Assassin `2/5` (`40%`).
   - *(a)* In how many of the 5 Good games did CounterArc Good pass 3 quests? In how many of the 5 Evil games did CounterArc Evil stop `A0` Good *before* `A0` Good could pass 3 quests?
   - *(b)* Show why `3` Good wins + `5` Evil wins across `5` paired deals implies **exact counts** of `3` CounterArc `2–0` sweeps, `2` `1–1` split deals, and `0` `A0` `2–0` sweeps, and verify that $p_{\text{McNemar}} = 2 \times (0.5)^3 = 0.25$.
2. **Understanding `Side Brier` vs. `4-Role Brier`**: At the start of a `5p_standard` game (`1 Merlin, 2 Servants, 1 Assassin, 1 Minion`), an informed Evil `Minion` (`seat_4`) knows with `100%` certainty that `seat_3` is `Assassin`, `seat_4` is `Minion`, and `{seat_0, seat_1, seat_2}` are the three Good players, assigning uniform $P(\text{Merlin}) = 1/3$ and $P(\text{Servant}) = 2/3$ to each Good seat. Calculate `seat_4`'s exact **`Side Brier`** and exact **`4-Role Brier`** across the four other seats `{seat_0, seat_1, seat_2, seat_3}`. Why is `Side Brier = 0.000` while `4-Role Brier > 0`?
3. **Pigeonhole Proposal Hygiene (`self_excluding_proposals`)**: In `6p_percival_morgana` (`4 Good, 2 Evil`), Quest 3 requires a **4-person team**. If a Loyal Servant is Quest Leader and proposes a 4-person team that *excludes themselves*, how many remaining Good players exist among the other 5 seats, and what is the minimum possible number of Evil saboteurs on that proposed 4-person team?

---

## Implementation & Artifact Pointers

- Scorecard aggregation (`win_rate`, `side_brier_score`, `brier_score`, `mcnemar_p`, tactical counters): [`src/counterarc/league/runner.py`](../../../src/counterarc/league/runner.py), [`src/counterarc/plugins/avalon/plugin.py`](../../../src/counterarc/plugins/avalon/plugin.py)
- Live `v2.2` & `v2.1` `schema_version: 2` (`sealed_report`) `DeepSeek-Flash` benchmark suites (`6/6` `build-report` gates PASS):
  - Latest `v2.2` gated summary & run (`bon=2, tau=0.045`, `U_norm = 0.833`, `Side Brier = 0.0356`, `100%` Merlin survival): [`runs/v2_live/avalon/report.md`](../../../runs/v2_live/avalon/report.md), [`runs/v2_live/avalon/report.json`](../../../runs/v2_live/avalon/report.json), [`runs/v2_live/avalon/avalon_gen0_holdout6_a0.json`](../../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json)
  - `v2.2` `SpeechPreviewEnv` (`best-of-n`) $\times$ `tau` frontier-mixing ablations (`Gen0 vs Naive` `U_norm = 0.700`, `Gen0 vs A0` `tau=0.0` `U_norm = 0.800` / `100%` Spies WR): [`runs/v2_live/avalon/ablations/`](../../../runs/v2_live/avalon/ablations/)
  - `v2.2` Tier 1 `LocalPareto` + `ParamsTuner` evolution (`val_score: 0.7192 -> 0.8868`, `ParamsTuner` `100%` Resistance WR): [`runs/v2_live/avalon/evolve_a0_v22/result.json`](../../../runs/v2_live/avalon/evolve_a0_v22/result.json), [`runs/v2_live/avalon/evolve_a0_v22/champion.json`](../../../runs/v2_live/avalon/evolve_a0_v22/champion.json)
  - Archived `v2.1` gated runs & 4-stage architectural ablation artifacts: [`runs/v2_live/avalon_v21_archive/`](../../../runs/v2_live/avalon_v21_archive/)
- Historical pre-v2 (`runs/legacy_v1/`) `DeepSeek-Flash` & 7-player scaling reference artifacts:
  - Evolved `GEN1` vs. `A0` (`80.0%` locked holdout): [`runs/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../../runs/legacy_v1/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json), [`runs/evolve_avalon_v3_deepseek_flash_low/gen1_genome.json`](../../../runs/legacy_v1/evolve_avalon_v3_deepseek_flash_low/gen1_genome.json)
  - Seed `GEN0` vs. `A0` (`60.0%–66.7%` across `5p` & `6p`): [`runs/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../../runs/legacy_v1/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json), [`runs/evolve_avalon_v3_deepseek_flash_low/archive/candidates/gen_0000_cand_000/metrics_by_seat.json`](../../../runs/legacy_v1/evolve_avalon_v3_deepseek_flash_low/archive/candidates/gen_0000_cand_000/metrics_by_seat.json)
  - Seed `GEN0` vs. `Naive` (`75.0%` holdout): [`runs/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../../runs/legacy_v1/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json)
- Combinatorial scaling (`5p` $\to$ `6p` $\to$ zero-shot `7p Mordred`): [`runs/exp2_psro_champion_crossplay15_5p_a0.json`](../../../runs/legacy_v1/exp2_psro_champion_crossplay15_5p_a0.json), [`runs/exp3_scaling_6p_percival_morgana_a0.json`](../../../runs/legacy_v1/exp3_scaling_6p_percival_morgana_a0.json), [`runs/exp3_scaling_7p_mordred_a0.json`](../../../runs/legacy_v1/exp3_scaling_7p_mordred_a0.json)

---

> **Quarantine Notice (`counterarc 0.2.0`)**: Pre-v2 5-slot Avalon JSONs referenced below have been quarantined under `runs/legacy_v1/`. New v2 6-slot Avalon evaluations emit `"schema_version": 2`, full 6-slot `"genome_hash"`, `"split": "sealed_report"`, paired CIs, `sign_flip_p`/`mcnemar_p`, and Tier-A/Tier-B anti-cipher verdicts (e.g., offline stub smoke run [`runs/v2_atlas/avalon_gen0_holdout_naive.json`](../../../runs/v2_atlas/avalon_gen0_holdout_naive.json): `U_norm = 0.267`, `Delta = -0.333 [-0.667, +0.000]`, `SF_p = 0.5000`, `McN_p = 0.5000`, rightly blocked by `gate5_anti_cipher` for stub fallback/templating).

---

**Previous**: [Chapter 10 — Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons](../ch10_empirical_findings_and_genome_forensics.md) | **Next**: [Chapter 12 — Understanding the Decrypto Benchmark: An Intuitive Guide to Metrics and Final Results](../decrypto/ch12_decrypto_benchmark_atlas_and_metrics.md)
