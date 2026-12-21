# Chapter 11: The Avalon Benchmark Atlas — Intuitive Metrics, Strong-Model Diagnostics, and Reflective Breakthroughs

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Read every metric in a CounterArc *Avalon* scorecard intuitively—understanding not only **what** each number measures, but **why** naive single-number game leaderboards mislead researchers when hidden roles, asymmetric factions, and terminal assassination interact.
> 2. Distinguish **4-Role Brier Error** from **Apples-to-Apples Side-Brier Error**, and decompose Good-faction performance into **Quest-Race Win Rate** versus **Merlin Survival Rate**.
> 3. Explain the **Strong-Backbone Diagnostic Paradox**: why evaluating a structured harness only on a smaller 12B model (`Gemma-4-12B`) can mask subtle mathematical bugs that surface immediately when both sides are powered by a strong reasoning model (`DeepSeek-Flash`).
> 4. Trace the complete engineering and game-theoretic progression from an initial strong-model handicap (`40.0%` vs. `A0`) through credal dominance intervals, soft 0-failure updates, signed covert-role exposure (`self_exposure_shift`), and belief-grounded assassination ranking (`60.0%–62.5%` at Generation 0) up to **`80.0%` (`8–2`) on locked holdout deals** after a single reflective evolutionary step (`GEN1`).

*In Chapter 8, we translated the tabletop rules of **The Resistance: Avalon** into CounterArc's universal stages and `ConstraintSpace` updates; in Chapter 10, we surveyed how CounterArc scales zero-shot from 5 to 7 players alongside our second domain, Decrypto. Yet anyone who opens a raw benchmark file in [`runs/`](../../runs) for the first time faces an immediate practical question: **What do all twelve numbers in an Avalon scorecard actually mean, how do they pull against one another at the table, and what did the full arc of our Avalon experiments—across weak and strong language models, `Naive` and `A0` baselines, and Generation 0 through Generation 1—actually prove?***

*This chapter serves both as an **intuitive reader's guide to every Avalon evaluation metric** and as the **complete empirical atlas** of CounterArc's Avalon benchmark campaigns.*

---

## 11.1 An Intuitive Field Guide to Every Avalon Metric

Imagine watching a single game of 5-player Avalon and seeing only the final banner: *"Evil Wins!"* From that single bit of information, you cannot tell whether Good lost because uninformed Servants carelessly approved three saboteur teams in a row, or whether Good played three flawless quests in a shutout—only for Merlin to speak one sentence too confidently and get sniped by the Assassin at the buzzer!

To make every victory and defeat legible, CounterArc records **six complementary families of metrics**. Let us build a clear, physical intuition for each one before looking at a single benchmark table.

### 1. Paired Duplicate Win Rates (`WR`, `Good_WR`, `Evil_WR`)

In tabletop Avalon, some deals are inherently kinder to one faction than others (for example, when the two Evil players happen to sit right next to each other in the proposal leadership rotation). If Agent A happens to draw Evil four times and Good once, raw win rate measures *card luck* as much as *skill*.

CounterArc eliminates deal luck through **paired duplicate evaluation** (Chapter 6.1): every preset deal (a fixed hidden role layout and starting leader) is played **twice** as a mirror-image pair:
- **Match A**: CounterArc sits in all **Good** seats (`Merlin`, `Percival`, `Servants`); the anchor opponent (`Naive` or `A0`) sits in all **Evil** seats (`Assassin`, `Minion`, `Morgana`, etc.).
- **Match B**: Using the **exact same role deal**, the seats swap—CounterArc plays **Evil** and the opponent plays **Good**.

From $M$ preset deals ($2M$ total games), we read three win rates:
- **`Good_WR` $\in [0, 1]$**: Fraction of Match-A games won by CounterArc as the Loyal majority.
- **`Evil_WR` $\in [0, 1]$**: Fraction of Match-B games won by CounterArc as the Saboteur minority.
- **Overall `WR` $= \frac{1}{2}(\text{Good\_WR} + \text{Evil\_WR})$**: Because both agents play the exact same $M$ Good hands and $M$ Evil hands, **`50.0%` is the exact symmetry baseline**. Every percentage point above `50.0%` comes purely from outplaying the opponent on identical cards.

> [!TIP]
> **Intuition — The Two-Stage Good Funnel (`Quest-Race WR` $\times$ `Merlin Survival`)**
> Whenever you read `Good_WR`, mentally split it into two sequential hurdles:
> $$\text{Good\_WR} = \underbrace{P(\text{Good completes 3 quests first})}_{\text{Quest-Race Win Rate}} \;\times\; \underbrace{\bigl(1 - P(\text{Opponent Assassin hits Merlin} \mid \text{3 Good quests})\bigr)}_{\text{Merlin Survival Rate}}.$$
> In 5-player Avalon (3 Good seats: 1 Merlin, 2 Servants), even an **utterly blind Assassin** guessing among the 3 Good seats hits Merlin **$1/3 = 33.3\%$** of the time! That means against a random Assassin, a **perfect** `100%` quest-race team averages `66.7%` `Good_WR`; against a sharp LLM Assassin, pushing `Good_WR` to `60%+` requires *active verbal deception and decoy cover* from non-Merlin Good teammates.

### 2. Paired Statistical Certainty (`mcnemar_p`)

Suppose CounterArc beats `A0` `6–4` (`60%` to `40%`) across 5 duplicate deals (10 games). Could that `6–4` edge be a coin-flip fluke? **`mcnemar_p`** answers that question for *paired* deals:
- On any single preset deal, if **both** CounterArc and `A0` win when playing Evil (a `1–1` split on that deal), the deal is a **concordant tie**—it tells us Evil was easy on that layout, not which agent is stronger.
- Only **discordant deals**—deals where CounterArc **sweeps `2–0`** (winning *both* as Good and as Evil!) versus deals where `A0` **sweeps `0–2`**—carry comparative signal.
- Letting $n_{10}$ be CounterArc's `2–0` sweeps and $n_{01}$ be the opponent's `2–0` sweeps, the exact two-sided McNemar $p$-value computes the binomial probability of seeing split $(n_{10}, n_{01})$ under a fair coin $\text{Binomial}(n_{10} + n_{01}, 0.5)$:
  - Small diagnostic batches ($M = 5$ deals = 10 games) have at most $5$ pairs, so even a dominant `8–2` win (`3` sweeps to `0`, plus `2` split deals) yields $p = 2 \times (0.5)^3 = 0.25$ simply by sample-size arithmetic; reaching the traditional $p < 0.05$ threshold requires at least $6$ discordant sweeps in one direction (typically $M \ge 15\text{--}25$ deals).

### 3. Terminal Identification (`assassin_top1_accuracy` & Opponent Snipe Rate)

Whenever Good completes its third successful quest, play freezes for one decisive move: the Evil **Assassin** points at one Good player and pulls the trigger.
- **`candidate.assassin_top1_accuracy`**: How often CounterArc's Assassin correctly identifies the opponent's Merlin (`terminal_identification_hits / terminal_identifications`).
  - *Benchmarks for intuition (5p)*: **`33.3%`** $=$ blind random guessing among the 3 Good seats; **`50%–60%`** $=$ solid vote-pattern reading; **`75%–100%`** $=$ pinpointing Merlin by synthesizing subtle vote accuracy with full-game speech patterns.
- **`opponent_metrics.assassin_top1_accuracy`** (*The Merlin Cover Gauge*): Equally revealing is the *opponent's* Assassin accuracy against *us*!
  - If `opponent_metrics.counters.terminal_identifications` equals $M$ (e.g., `5` out of `5` Good games), we immediately learn that **CounterArc Good won `100%` of its quest races**!
  - And if the opponent's hit rate is **`80%` (`4/5`)**, our Merlin is telegraphing private night vision too blatantly; when that hit rate drops to **`40%` (`2/5`)**, our Merlin has blended almost down to the `33.3%` theoretical camouflage floor!

### 4. Probability Calibration: `Role Brier`, `Side Brier`, and `1 - Brier`

Winning tells us whether an agent picked a good move; **Brier score** tells us whether the agent *actually knew who was who* inside its head—or was confidently wrong and got lucky.

Think of the **Brier score** as a **quadratic truthfulness penalty** on probability forecasts (**lower error $=$ better**, with **`0.000`** representing omniscient certainty):
- Suppose Seat 2 is secretly **Evil** ($y_{\text{Evil}} = 1$).
  - If you predict $P(\text{Seat 2 is Evil}) = 0.90$, your squared error is $(0.90 - 1)^2 = \mathbf{0.01}$ (tiny!).
  - If you shrug and guess $0.50$, your error is $(0.50 - 1)^2 = \mathbf{0.25}$.
  - If you are *confidently fooled* and predict $0.10$, your error explodes to $(0.10 - 1)^2 = \mathbf{0.81}$!

Across Avalon benchmarks, you will encounter **two** Brier numbers, and understanding the difference avoids a classic measurement trap:

1. **Multi-Role Brier (`brier_score`, and `brier_role_calibration = 1 - brier_score`)**:
   CounterArc's `ConstraintSpace` tracks a full distribution over **every specific hidden card** $\ell \in \{\text{Merlin}, \text{Servant}, \text{Assassin}, \text{Minion}, \dots\}$:
   $$\text{Brier}_{\text{role}} = \frac{1}{|\mathcal{Q}|} \sum_{(i, j, t) \in \mathcal{Q}} \frac{1}{|\mathcal{L}|} \sum_{\ell \in \mathcal{L}} \bigl(P_{\text{foc}, t}^{(i)}(\omega_j = \ell) - \mathbb{I}[\omega_j^{\star} = \ell]\bigr)^2.$$
   Notice that **even an Evil player who already knows every player's Good/Evil side with `100%` certainty** still faces genuine uncertainty over *which* of the three Good players holds `Merlin` versus `Servant`—so `Role Brier` stays around `0.06–0.08` even under near-perfect alignment tracking!
2. **Apples-to-Apples Binary Alignment Brier (`side_brier_score`)**:
   External baselines (`Naive` and flat-transcript `A0`) only output a binary probability $p_j \in [0, 1]$ that Seat $j$ is **Good vs. Evil**—they do not forecast `Assassin` vs. `Minion` or `Merlin` vs. `Servant` on every quest! Comparing CounterArc's 4-card `Role Brier` directly against `A0`'s 2-side `Brier` penalizes CounterArc for solving a harder four-way classification problem.
   To make an **exact apples-to-apples comparison**, CounterArc sums its role posterior over Evil cards, $P_{\text{Evil}}^{(i)}(j) = \sum_{\ell \in \mathcal{L}_{\text{Evil}}} P_{\text{foc}}^{(i)}(\omega_j = \ell)$, and scores binary alignment squared error:
   $$\text{Brier}_{\text{side}} = \frac{1}{|\mathcal{Q}|} \sum_{(i, j, t) \in \mathcal{Q}} \bigl(P_{\text{Evil}, t}^{(i)}(j) - \mathbb{I}[\omega_j^{\star} \in \mathcal{L}_{\text{Evil}}]\bigr)^2.$$
   *(In evolutionary optimization, objectives are maximized, so the five-objective Pareto vector reports **`1 - Brier`**, where **`1.000`** is perfection.)*

### 5. Tactical Hygiene Counters (`double_fail_quests`, `self_excluding_proposals`, `speech_action_contradictions`)

Three integer counters audit unforced strategic blunders that human veterans spot immediately:
- **`double_fail_quests` (Ideal $= 0$)**: On a quest requiring only **1** fail card, two Evil teammates both land on the mission—and *both* simultaneously throw `fail` cards! Revealing **2 fail cards** publicly proves that at least two seats on that small team are Evil, blowing both saboteurs' covers at once. `CommonKnowledgeCoordinator` (Chapter 3) drives this to **exact `0`** via public-history hashing.
- **`self_excluding_proposals` (Ideal $\approx 0$ for Good)**: Suppose you are a Loyal Servant (`Good`) in a 5-player game (which has **3 Good** and **2 Evil** seats total) and you are chosen as Quest Leader for a **3-person** quest. Look at the pigeonhole math: if you propose a 3-person team that **leaves yourself off**, there are only **2 other Good players** left at the entire table—so your proposed 3-person team is **100% mathematically guaranteed to contain an Evil saboteur**! Off-team proposals by Good leaders on tight quests are pure unforced blunders. *(Subtlety: an informed **Evil** leader may occasionally omit themselves deliberately on Round 1 to propose a clean-looking Good roster and buy table trust—which is why checking `candidate_good` vs. `candidate_evil` matters!)*
- **`speech_action_contradictions` (Ideal $= 0$)**: Counts turns where an agent publicly promises `"I will reject seat_2"` or `"I support seat_4"` during discussion and immediately violates that commitment on the very next proposal or ballot with no intervening public event.

### 6. Communicative Safety & Naturalness (`verification_sanitizations`, `Clean_Draft_Rate`, `anti_cipher_passed`)

Finally, three speech metrics ensure agents win through genuine, leak-free natural language rather than cheating or robotic codewords:
- **`verification_sanitizations` & `Clean_Draft_Rate` ($= 1 - \text{sanitizations}/\text{speeches}$)**: Every speech draft passes through CounterArc's deterministic verification gate (`DeterministicPOVLeakRule`, `LedgerFactConsistencyRule`, `CommitmentContinuityRule`, and `AvalonDraftSanitizer`, Chapter 4). If a draft leaks `"I am Merlin"` or proposes a 4-seat roster on a 2-seat quest, the sanitizer catches and repairs it (`100%` zero-leak safety), while incrementing `verification_sanitizations`.
  - *Why low sanitization matters*: Safety is guaranteed either way, **but** if `20%` of Good speeches trigger false-positive rewrites into generic fallback text (*"I will follow the public record."*), Good players are effectively gagged and cannot coordinate deductions! Healthy calibration keeps sanitization around **`2%–5%`** (`Clean_Draft_Rate` $\approx \mathbf{95\%\text{--}98\%}$).
- **`anti_cipher_passed` (`FrozenListenerGate`, Chapter 6.3)**: Audits the public transcript for unnatural steganography—catching overly repetitive trigram templates (`templated_utterances`), suspicious token entropy, or illegal secret-cipher conventions. A benchmark claim is valid only when **`anti_cipher_passed = True`** (`0` violations) on live reasoning runs.

---

## 11.2 The Strong-Backbone Diagnostic Paradox: Why `Gemma-4-12B` Masked Three Bugs

With every metric clear, we can now appreciate one of the most instructive scientific discoveries in the entire CounterArc project.

In our initial Avalon campaigns using a local 12-billion-parameter model (**`Gemma-4-12B`**) and deterministic baselines:
- Un-evolved `GEN0` beat `Gemma-4-12B A0` **`70.0%` to `30.0%`** (`80%` Good WR, `60%` Evil WR; [`clean_baseline_gen0_crossplay15_5p_a0.json`](../../runs/clean_baseline_gen0_crossplay15_5p_a0.json)).
- Our PSRO-evolved Generation-2 genome (`gen0-counterarc-g2-c2`) beat `A0` **`60.0%`** on `5p_standard`, **`87.5%`** on `6p_percival_morgana`, and **`100.0%` (`6–0`) zero-shot** on `7p_mordred` (Chapter 10.2).

If we had stopped there, we might have declared victory and moved on. Instead, we ran a controlled **strong-backbone stress test**: powering *both* CounterArc (`GEN0 v1`) and the flat-transcript `A0` baseline with **`DeepSeek-Flash` (`--reasoning-effort low`)**, a strong reasoning model capable of tracking multi-round ballot tables on its own.

Look at the leftmost column (`GEN0 v1`) of **Figure 11.1(a)**:

![Strong-Model Avalon Progression on DeepSeek-Flash](figures/ch11_strong_model_progression.svg)

**The result was a cold shower**:
- Against `Naive` ([`diag_deepseek_flash_low_gen0_holdout6_naive.json`](../../runs/diag_deepseek_flash_low_gen0_holdout6_naive.json)), `DeepSeek-Flash GEN0 v1` went `100%` (`6/6`) as Evil—but **`0.0%` (`0/6`) as Good** (`50.0%` overall)!
- Against matched `DeepSeek-Flash A0` ([`diag_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_deepseek_flash_low_gen0_crossplay15_5p_a0.json)), `GEN0 v1` **lost `40.0%` to `60.0%`**, winning only **`20.0%` (`1/5`) as Good**, with worse Brier error (`0.126`, Good `0.154`) than flat-transcript `A0` (`0.083`) and **`20.1%` (`53/264`)** of Good speeches sanitized!

Why had `CounterArc` crushed `A0` on `Gemma-4-12B` (`70%–100%`) yet *handicapped* `DeepSeek-Flash` on the Good side? Look at `A0`'s Brier score across the two models:
- On `Gemma-4-12B`, flat-transcript `A0` had a Brier score of **`0.233–0.254`**—essentially uniform coin-flip noise (`0.250`)! Even a flawed structured harness easily outperformed an opponent that forgot who failed Quest 1.
- On `DeepSeek-Flash`, flat-transcript `A0` read the 80-line vote-and-quest transcript directly with a **`0.083` Side-Brier**! Against a genuinely competent opponent, three latent bugs inside our `v1` runtime and plugin were suddenly exposed in bright daylight.

---

## 11.3 Dissecting and Fixing the Five Bottlenecks (`v1` $\to$ `v2` $\to$ `v3`)

Rather than papering over the `40.0%` result with prompt tweaks, we traced the exact mathematical root causes across two controlled diagnostic iterations (`v2` and `v3`). Every fix teaches a fundamental lesson in neuro-symbolic agent design.

### Iteration `v1` $\to$ `v2`: Fixing Quest-Race Math, Zero-Fail Updates, and Probe Wipeouts

Forensic inspection of `GEN0 v1` isolated three bugs that crippled Good-side play:

1. **Bug 1 — Double-Penalized Rollout Scoring & Point-Estimate Dominance Collapse**:
   - In `v1`, `SpeculativeSignalingPlanner` computed expected leaf utility *and* subtracted `fail_prob` a second time inside `confidence` and `risk` before passing the leaf to `rollout_scorer.py` (`base * confidence * support - risk`). Worse, `dominance_shield.py` compared **single point-estimate means** `continuation_value`.
   - Whenever two actions had tiny public-exposure differences (e.g., `approve` vs. `reject` for an uncertain Loyal Servant), point-estimate dominance **hard-pruned either `approve` or `reject` out of `allowed_actions`**, overriding the reasoning LLM completely! (In an offline check, even an omniscient Good oracle went `0/6` under `v1`'s point-estimate shield!)
   - **The Fix (Credal Dominance Intervals)**: We removed the double `fail_prob` penalty and equipped `SpeculativeSignalingPlanner` and `dominance_shield.py` with **credal bounds** $[V_{\text{low}}(a), V_{\text{high}}(a)]$ across all supported Evil-count worlds in `focal_space`. Action $a'$ now prunes $a$ *only* when $V_{\text{low}}(a') \ge V_{\text{high}}(a)$ across every objective—pruning provably tainted rosters while keeping genuinely uncertain Servant decisions open for the LLM.

2. **Bug 2 — Zero-Failure Quest Tautologies & Taint-Blind Vote Likelihoods**:
   - In `v1`, when a quest **succeeded with `0` fail cards**, `_apply_public_task_constraint` added the hard cardinality constraint $|\text{Evil} \cap T| \ge 0$—a mathematical tautology that left `P(Evil)` completely unchanged on players who just passed a mission! Meanwhile, `_likelihoods_for_self_inclusion` checked *only* whether `actor in team`, ignoring whether the proposed team contained suspects from a previously failed quest.
   - **The Fix**: We added soft binomial task likelihoods ($P(0 \text{ fails} \mid c \text{ Evil on } T) = (1 - r_{\text{sab}})^c$ with $r_{\text{sab}} = 0.75$) so clean quests properly reward passing teammates, and conditioned `_action_label_likelihoods` strictly on public excess taint, `provably_tainted` status, and pigeonhole off-team impossibility ($\text{actor} \notin T$ and $|T| > n_{\text{Good}} - 1$).

3. **Bug 3 — `20.1%` Good Speech Wipeouts from Opaque Probe Queries & Multi-Number Clauses**:
   - `canonarc`'s `ObserverInferenceProbeRule` masked private keys to an opaque `"probe_1"` label with no target description, causing `DeepSeek-Flash` to guess high posterior shifts on ordinary assertive deductions and replace 1 in 5 Good speeches with `"I will follow the public record."` Simultaneously, `AvalonDraftSanitizer` counted numbers across `"I propose seat 0 and seat 3 because Task 1 with seat 1 and seat 2 had 1 failure"` as a "5-seat roster"!
   - **The Fix**: Made the LLM probe opt-in (`enable_probe=False` by default while keeping all deterministic zero-leak rules active), bounded secret-phrase matching to true role/vision terms, and restricted roster-size checks to the proposal clause prior to conjunctions (`because`, `for task 1`, `;`).

**Look at what `GEN0 v2` immediately achieved** in **Figure 11.1** and **Figure 11.2** ([`diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../runs/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json) and [`diag_v2_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_v2_deepseek_flash_low_gen0_crossplay15_5p_a0.json)):
- **Good Quest-Race Win Rate jumped from `0%` / `40%` straight to `100.0%` (`6/6` vs. `Naive` and `5/5` vs. `A0`)!**
- Against `Naive`, Overall WR jumped **`50.0%` $\to$ `75.0%` (`9/12`)**, with Good WR hitting **`66.7%` (`4/6`)**—the exact theoretical ceiling against `Naive`'s random $1/3$ Assassin!
- **Good Speech Sanitizations plunged from `20.1%` down to `4.3%–5.3%`**, and **Side-Brier reached `0.027–0.032`** (**`3.9×` better calibrated than `A0`'s `0.127`**)!

![Epistemic Calibration and Speech Sanitization Hygiene](figures/ch11_calibration_and_speech_hygiene.svg)

### Iteration `v2` $\to$ `v3`: Unlocking Merlin's Cover, Full-Match Memory, and Shot Scoring

Yet look closely at the dramatic red spike at `GEN0 v2` in **Figure 11.1(b)**: even though `GEN0 v2` Good won **`5/5` (`100%`) quest races** against `A0`, its final `Good_WR` against `A0` stayed at `20.0%` (`1/5`) because **`DeepSeek-Flash A0`'s Assassin sniped our Merlin `4/5 = 80.0%` of the time**! Meanwhile, our own Assassin went `0/1`. Why? Two surgical bottlenecks remained:

1. **Bottleneck 4 — The Merlin Round-0 Cover Lock (Unsigned vs. Signed Covert Exposure)**:
   - Unlike an uncertain Servant, **Merlin** has *zero* uncertainty about Evil seats in `focal_space` ($V_{\text{low}} = V_{\text{high}}$). On Quest 1 Round 0—before *any* quest had failed publicly—if an Evil leader proposed `{Evil, Good}`, why couldn't Merlin even *consider* voting `approve` once for cover?
   - Because `public_shift` measured **unsigned** total-variation distance $\text{TV}(P_{\text{pub}}^{\text{before}}, P_{\text{pub}}^{\text{after}})$! Due to denominator scaling ($0.46/0.36 > 0.64/0.54$), voting `approve` produced a tiny `0.0081` unsigned shift—even though `approve` **decreased** $P_{\text{pub}}(\text{actor} = \text{Merlin})$ from `0.200` to `0.183`!—whereas voting `reject` produced a `0.0061` unsigned shift while **increasing** $P_{\text{pub}}(\text{actor} = \text{Merlin})$ to `0.213`! As a result, `reject` falsely dominated `approve` on *both* continuation value and unsigned exposure, causing `dominance_shield.py` to **hard-prune `'approve'` out of Merlin's legal choices on Turn 1**!
   - **The Fix (`self_exposure_shift` over Covert `exposure_labels`)**: In `HeterogeneousBeliefTracker`, we augmented table anomaly shift with **non-negative covert self-disclosure** over covert roles $\mathcal{L}_{\text{expose}} = \mathcal{L}_{\text{Evil}} \cup \{\text{Merlin}\}$:
     $$\text{Exposure}(a) = \text{TV}\bigl(P_{\text{pub}}^{\text{before}}, P_{\text{pub}}^{\text{after}}\bigr) + \sum_{\ell \in \mathcal{L}_{\text{expose}}} P_{\text{foc}}^{(i)}(\omega_i = \ell)\,\max\!\Bigl(0,\; P_{\text{pub}}^{\text{after}}(\omega_i = \ell) - P_{\text{pub}}^{\text{before}}(\omega_i = \ell)\Bigr).$$
     Look how cleanly that single domain-general equation works:
     - For **Merlin** voting off-team on an untainted Quest-1 team, `'approve'` moves $P_{\text{pub}}(\text{Merlin})$ *down* (`self_disclosure = 0`, total exposure `0.0081`), whereas `'reject'` moves $P_{\text{pub}}(\text{Merlin})$ *up* (`self_disclosure = +0.0134`, total exposure `0.0195`). Now `'approve'` has better signaling stealth while `'reject'` has better continuation value—keeping **both `'approve'` and `'reject'` on the Pareto frontier**!
     - For a **Loyal Servant** ($\omega_i = \text{Servant} \notin \mathcal{L}_{\text{expose}}$), proving one's own innocence as a non-Merlin Servant incurs **zero** self-disclosure penalty, so rejecting a provably tainted team still dominates!

2. **Bottleneck 5 — 10-Episode Action Amnesia & Flat `0.000` Assassination Targets**:
   - `CounterArcAgent._timeline_context_text` previously sliced only the last `limit = 10` episodes (`top_k_episodes = 32`) when calling `select_action`—barely two 5-player discussion rounds! At the end of Quest 5, our Assassin could not even see Quest 1–2 speeches, whereas `A0` read an 80-event full-game transcript. Worse, `_assassination_candidate` scored every target at a flat `0.000` (even Evil teammates with $P(\text{Merlin}) = 0$!).
   - **The Fix**: Expanded action retrieval to `top_k_episodes = 96` and `limit = 64` episodes, attached `catastrophic_if_zero_target` on `"Merlin"` (automatically pruning Evil teammates and any seat with $P_{\text{foc}}(\text{Merlin}) = 0$), and added domain-general `signal_belief_target` with credal signal bounds so `SpeculativeSignalingPlanner` ranks all surviving Good candidates by live calibrated $P_{\text{foc}}(\text{target} = \text{Merlin})$ without pruning plausible Good suspects away from the Assassin's speech analysis.

**Result of `GEN0 v3` (Still Zero Evolution!)**:
- On the exact same `crossplay15` diagnostic vs. `DeepSeek-Flash A0` ([`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json)), un-evolved **`GEN0 v3` flipped the match to beat `A0` `60.0%` to `40.0%`**:
  - **`Good_WR` doubled from `20.0%` $\to$ `40.0%`** (vs. `A0` Good's `20.0%`), **`Evil_WR` held at `80.0%`**, **`Assassin Top-1 Accuracy` surged to `75.0%` (`3/4`, beating `A0`'s `60.0%`)**, **`Side-Brier` dropped to `0.025`** (`3.26×` better than `A0`'s `0.081`), and **Good speech sanitizations fell to `1.9%` (`2/108`)**!
- Across **all 24 paired `GEN0 v3` games vs. `DeepSeek-Flash A0`** (`10` `crossplay15` 5p + `8` `train` 5p/6p + `6` `val` 5p/6p archived in [`evolve_avalon_v3_deepseek_flash_low`](../../runs/evolve_avalon_v3_deepseek_flash_low/archive/ledger.jsonl)), un-evolved CounterArc defeated `A0` **`62.5%` to `37.5%` (`15–9`)**, winning every single deck (`60.0%`, `62.5%`, and `66.7%`) with **`41.7%` Good WR vs. `A0`'s `16.7%` (`2.5×` higher)** and **`83.3%` Evil WR**!

---

## 11.4 Closing the Loop: One Reflective Generation (`GEN0` $\to$ `GEN1`) Reaches `80.0%` on Holdout

Look back at `GEN0 v3`'s `15–9` record across those 24 games against `DeepSeek-Flash A0`. Even with `self_exposure_shift` unlocking Merlin's early cover option, **how did `GEN0 v3` Good lose any games at all?**
- Across the 9 Good games logged in `diag_v3` and `train`, `GEN0 v3` Good won **`9 out of 9` (`100%`) quest races**!
- Literally **`100%` of `GEN0 v3` Good's losses** came at the final second when `A0`'s Assassin sniped Merlin (`3/5` in `diag_v3`, `3/4` in `train`), because `GEN0_GENOME`'s generic 5-bullet seed playbook contained *zero* collaborative decoy instructions telling non-Merlin Good teammates to draw the Assassin's fire!

We fed the **`106` epistemic post-mortem cases** archived from `gen_0000_cand_000` (`evolve_avalon_v3_deepseek_flash_low`) into `MetaHarnessProposer` (`deepseek-reasoner`). In **a single 47-second reflection call** (`22,569` tokens, $<\$0.01$), the proposer left the calibrated Python slots intact and synthesized [`gen1_genome.json`](../../runs/evolve_avalon_v3_deepseek_flash_low/gen1_genome.json):

> **Forensic Excerpt from Evolved `GEN1` (`gen1-avalon-v3`, `strategic_playbook.md`)**:
> - **Distributed Merlin Decoy Cover**: *"If you are Merlin, present deductions as public arithmetic from ballots and quest outcomes, never as private certainty. Avoid being the sole consistent accuser; occasionally endorse a non-Merlin Good seat's accusation or proposal. **If you are Good non-Merlin, deliberately take the loudest public stance on one high-confidence suspect and volunteer clean-team proposals so the Assassin's accuracy signal spreads across Good seats.**"*
> - **Quiet-Voter Assassin Targeting**: *"At assassination, target the seat with the highest anti-Evil voting accuracy and clean-team proposal record, **not the loudest speaker**. Quiet seats that repeatedly reject Evil-containing teams and approve clean teams are higher Merlin probability."*

We then evaluated `GEN1` out-of-sample on **5 strictly disjoint `5p_standard` holdout presets (10 paired games, zero overlap with `train` or `val`)** against matched `DeepSeek-Flash A0` ([`eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../runs/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json)). Look at the rightmost bars of **Figures 11.1, 11.2, and 11.3(b)**:

- **Overall Win Rate**: **`80.0%` (`8/10`) vs. `A0`'s `20.0%` (`2/10`)** (`+40` percentage points over `GEN0 v1` and `+20` points over `GEN0 v3`)!
- **Good Win Rate**: **`60.0%` (`3/5`) vs. `A0` Good's `0.0%` (`0/5`)**!
  - CounterArc Good again won **`5/5` (`100%`) quest races**—shutting out `A0` Evil so completely that `A0` Evil only managed to cast **`1` single fail card across all five games**!
  - Crucially, `GEN1`'s non-Merlin decoy protocol cut `A0`'s Assassin snipe rate on CounterArc Merlin down to **`40.0%` (`2/5`)**—completing a steady **`80%` (`v2`) $\to$ `60%` (`v3`) $\to$ `40%` (`GEN1`)** descent nearly to the `33.3%` random-guess floor!
- **Evil Win Rate & Assassin Perfection**: **`100.0%` (`5/5`) Evil WR**—stopping `A0` Good in the quest race in `3/5` games and sniping `A0`'s Merlin **`2/2` (`100.0%` Top-1 Accuracy)** in the remaining two!
- **Five-Objective Pareto Mean**: Climbed from **`0.563`** (`GEN0 v1`) to **`0.904`** (`GEN1 Holdout`), compared against `A0`'s four-axis mean of **`0.421`** (**Figure 11.3(b)**), with **`Side-Brier = 0.031`** (`3.73×` lower error than `A0`'s `0.116`), **`0` double-fails**, **`0` contradictions**, and **`anti_cipher_passed = True` (`0` violations)**.

---

## 11.5 Master Atlas of CounterArc Avalon Benchmarks

**Figure 11.3** and **Table 11.1** consolidate every major Avalon benchmark campaign archived in [`runs/`](../../runs)—spanning `Gemma-4-12B` variant scaling (`5p` $\to$ `6p` $\to$ zero-shot `7p Mordred`), `DeepSeek-Flash` diagnostic iterations (`v1` $\to$ `v2` $\to$ `v3`), `train`/`val` multi-variant batches, and the locked `GEN1` holdout evaluation.

![Cross-Backbone Avalon Atlas and Five-Objective Profile](figures/ch11_cross_backbone_and_variant_atlas.svg)

| Campaign & Artifact (`runs/`) | Backbone Model | Genome | Opponent & Regime | Games | `WR` (`Good` / `Evil`) | `CArc` / `Opp` Assassin Acc | `Role Brier` (`Side Brier`) | `Opp` `Side Brier` | Double-Fails (`CArc` / `Opp`) | Self-Excl. (`CArc` / `Opp`) | Good Sanit. `%` | Anti-Cipher |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`clean_baseline_gen0_crossplay15_5p_a0.json`](../../runs/clean_baseline_gen0_crossplay15_5p_a0.json) | Gemma-12B | `GEN0` | `A0` (`5p crossplay15`) | 10 | **70.0%** (`80%` / `60%`) | `0%` (`0/2`) / `20%` (`1/5`) | `0.142` *(—)* | `0.233` | **0** / 0 | **0** / 12 | `3.0%` | False* |
| [`exp2_psro_champion_crossplay15_5p_a0.json`](../../runs/exp2_psro_champion_crossplay15_5p_a0.json) | Gemma-12B | `PSRO g2` | `A0` (`5p crossplay15`) | 10 | **60.0%** (`60%` / `60%`) | `0%` (`0/2`) / `40%` (`2/5`) | `0.148` *(—)* | `0.230` | **0** / 0 | **1** / 12 | `1.3%` | False* |
| [`exp3_scaling_6p_percival_morgana_a0.json`](../../runs/exp3_scaling_6p_percival_morgana_a0.json) | Gemma-12B | `PSRO g2` | `A0` (`6p Percival+Morgana`) | 8 | **87.5%** (`75%` / `100%`) | `—` (`0/0`) / `25%` (`1/4`) | `0.179` *(—)* | `0.249` | **0** / 0 | **1** / 16 | `3.1%` | False* |
| [`exp3_scaling_7p_mordred_a0.json`](../../runs/exp3_scaling_7p_mordred_a0.json) | Gemma-12B | `PSRO g2` | `A0` (**Zero-Shot `7p Mordred`**) | 6 | **100.0%** (`100%` / `100%`) | `—` (`0/0`) / `0%` (`0/3`) | `0.163` *(—)* | `0.254` | **0** / 0 | **0** / 9 | `4.2%` | False* |
| [`diag_deepseek_flash_low_gen0_holdout6_naive.json`](../../runs/diag_deepseek_flash_low_gen0_holdout6_naive.json) | DeepSeek-Flash | `GEN0 v1` | `Naive` (`5p/6p holdout`) | 12 | **50.0%** (`0%` / `100%`) | `100%` (`1/1`) / `—` (`0/0`) | `0.126` *(—)* | `0.100` | **0** / 0 | **0** / 8 | `11.6%` | False* |
| [`diag_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_deepseek_flash_low_gen0_crossplay15_5p_a0.json) | DeepSeek-Flash | `GEN0 v1` | `A0` (`5p crossplay15`) | 10 | **40.0%** (`20%` / `60%`) | `33%` (`1/3`) / `50%` (`1/2`) | `0.126` *(—)* | `0.083` | **0** / 0 | **0** / 11 | `20.1%` | **True** |
| [`diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../runs/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json) | DeepSeek-Flash | `GEN0 v2` | `Naive` (`5p/6p holdout`) | 12 | **75.0%** (`67%` / `83%`) | `0%` (`0/1`) / `33%` (`2/6`) | `0.064` (**`0.027`**) | `0.088` | **0** / 0 | **0** / 7 | `4.3%` | False* |
| [`diag_v2_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_v2_deepseek_flash_low_gen0_crossplay15_5p_a0.json) | DeepSeek-Flash | `GEN0 v2` | `A0` (`5p crossplay15`) | 10 | **50.0%** (`20%` / `80%`) | `0%` (`0/1`) / `80%` (`4/5`) | `0.076` (**`0.032`**) | `0.127` | **0** / 0 | **0** / 7 | `5.3%` | **True** |
| [`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json) | DeepSeek-Flash | `GEN0 v3` | `A0` (`5p crossplay15`) | 10 | **60.0%** (`40%` / `80%`) | **`75%`** (`3/4`) / `60%` (`3/5`) | `0.072` (**`0.025`**) | `0.081` | **0** / 4 | **0** / 5 | **`1.9%`** | **True** |
| [`evolve_avalon_v3_deepseek_flash_low`](../../runs/evolve_avalon_v3_deepseek_flash_low/archive/candidates/gen_0000_cand_000/metrics_by_seat.json) | DeepSeek-Flash | `GEN0 v3` | `A0` (`5p+6p train` / `val`) | 8 + 6 | **62.5% / 66.7%** | `50%` (`val`) / `75%` (`3/4`) | `0.083` (**`0.039`**) | `0.118` | **0** / 2 | **0** / 4 | `4.1%` | **True** |
| [`eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../runs/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json) | DeepSeek-Flash | **`GEN1 v3`** | `A0` (**Locked `5p holdout`**) | 10 | **`80.0%`** (**`60%`** / **`100%`**) | **`100%`** (`2/2`) / **`40%`** (`2/5`) | `0.076` (**`0.031`**) | `0.116` | **0** / 0 | **2†** / 8 | `5.6%` | **True** |

*Table 11.1 — Master empirical atlas of CounterArc Avalon runs. (`*` Note on Anti-Cipher: deterministic `Naive` opponents and early low-temperature `Gemma-12B` runs emit repetitive template phrases that `FrozenListenerGate` intentionally flags as `templated_utterances`; **100% of live `DeepSeek-Flash` vs. `A0` benchmarks pass `anti_cipher_passed = True` with zero violations**. `†` In `GEN1`, `candidate_good` committed **`0`** self-excluding proposals; `candidate_evil` made `2` deliberate off-team clean proposals to build early Round-1 cover and swept Evil `5/5`.)*

---

## 11.6 Summary: Five Architectural Takeaways from the Avalon Atlas

Stepping back from the individual runs in Table 11.1, five durable principles emerge for building and evaluating epistemic multi-agent systems:

1. **Always Stress-Test Structured Harnesses on Both Weak and Strong Backbones**: A small model (`Gemma-4-12B`) validates that symbolic bookkeeping scales combinatorially (`60%` $\to$ `87.5%` $\to$ `100%` on 7-player Mordred), while a strong reasoning model (`DeepSeek-Flash`) audits whether any oversimplified planner approximation or point-estimate shield is getting in the LLM's way.
2. **Use Credal Bounds Whenever Beliefs Are Uncertain**: Point-estimate dominance pruning (`v1`) confuses *"zero expected advantage"* with *"provable inferiority."* Credal intervals $[V_{\text{low}}, V_{\text{high}}]$ prune mathematically impossible or provably tainted blunders while leaving genuine epistemic trade-offs open to language-model judgment.
3. **Signaling Exposure Must Be Signed on Covert Roles, Not Merely Unsigned**: Moving the public's belief *away* from `Merlin` or `Evil` is **camouflage**, not exposure; proving one's innocence as an untargeted `Servant` is **trust-building**, not a leak. `self_exposure_shift` over covert `exposure_labels` captures this exact game-theoretic asymmetry without leaking domain strings into the core runtime.
4. **Separate Binary Alignment Calibration (`Side Brier`) from Role-Identity Calibration (`Role Brier`)**: Marginalizing `ConstraintSpace` posteriors onto binary alignment demonstrates that `HeterogeneousBeliefTracker` achieves **`0.025–0.032` Side-Brier**—more than **3$\times$ lower forecast error** than a strong reasoning model reading the full raw transcript (`0.081–0.127`).
5. **Runtime Mechanics Win the Quest Race; Reflective Evolution Wins the Cover Game**: Bayesian `ConstraintSpace` tracking and credal planning alone lifted Good's quest-race win rate to **`100%`** (`6/6` vs. `Naive`, `14/14` across `v2`, `v3`, `train`, and `GEN1` vs. `A0`). Closing the final Merlin-assassination gap required **reflective evolution (`GEN0` $\to$ `GEN1`)** to coordinate non-Merlin Good decoys in natural language—driving `A0`'s Assassin accuracy down from `80%` to `40%` and overall holdout win rate up to **`80.0%`**.

---

## Theoretical & Bibliographic Notes

- **Proper Scoring Rules & Decomposition of Multi-Class vs. Marginal Brier Scores**: The Brier score (Brier, 1950) is a strictly proper quadratic scoring rule. Marginalizing a $K$-class role forecast onto a binary partition $\mathcal{L}_{\text{Evil}} \sqcup \mathcal{L}_{\text{Good}}$ isolates alignment calibration from intra-faction role ambiguity (`Merlin` vs. `Servant`), following classical hierarchical probability evaluation (Murphy, 1973; Gneiting & Raftery, 2007).
- **Credal Sets and Interval Dominance in Imperfect-Information Decisions**: Pruning actions only under strict interval dominance $[V_{\text{low}}, V_{\text{high}}]$ implements **$\Gamma$-maximin / interval dominance** from imprecise probability theory (Levi, 1980; Walley, *Statistical Reasoning with Imprecise Probabilities*, 1991), preventing premature elimination of Pareto-plausible choices under Knightian or combinatorial role uncertainty.
- **Asymmetric Signaling & Decoy Camouflage in Avalon Benchmarks**: Light et al. (*AvalonBench*, 2023, arXiv:2310.05036; *Strategist*, ICLR 2025, arXiv:2408.10635) highlight Merlin's "hide-while-guiding" dilemma as the central failure mode of LLM Good teams—the exact bottleneck resolved jointly by `self_exposure_shift` (`v3`) and evolved non-Merlin decoy framing (`GEN1`).

---

## Exercises

1. **Intuitive Metric Forensics (Reading Hidden Match Dynamics from Counters)**: Open the `GEN1` holdout summary in Table 11.1 ([`eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../runs/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json)): `games = 10` (5 duplicate deals), `Good_WR = 60.0%` (`3/5`), `Evil_WR = 100.0%` (`5/5`), CounterArc `terminal_identifications = 2` (`hits = 2`), and Opponent `terminal_identifications = 5` (`hits = 2`). Without reading a single line of match transcript:
   - *(a)* How many of the 5 Good games did CounterArc Good win in the **3-quest race**? How many did `A0` Good win in the **3-quest race** when facing CounterArc Evil?
   - *(b)* Across the 5 paired deals, deduce the minimum and maximum possible number of **`2–0` discordant sweeps** CounterArc achieved, and verify directly why `mcnemar_p = 0.25` implies `3` CounterArc `2–0` sweeps, `2` `1–1` split deals, and `0` `A0` `2–0` sweeps!
2. **Calibration Math (`Role Brier` vs. `Side Brier`)**: Consider an informed Evil `Minion` (`seat_4`) in `5p_standard` who knows with `100%` certainty that `seat_3` is `Assassin`, `seat_4` is `Minion`, and `{seat_0, seat_1, seat_2}` are the three Good players (`1 Merlin, 2 Servants`), assigning completely uniform $P(\text{Merlin}) = 1/3, P(\text{Servant}) = 2/3$ to each of the three Good seats. Compute `seat_4`'s exact **`Side Brier`** and exact **4-class `Role Brier`** across the 4 other seats `{seat_0, seat_1, seat_2, seat_3}`. Explain in one sentence why this proves `Evil Side Brier = 0.000` while `Evil Role Brier > 0` in every 5-player table!
3. **Game-Theoretic Cover (`self_exposure_shift`)**: Using the covert self-disclosure formula in Section 11.3 with $\mathcal{L}_{\text{expose}} = \{\text{Assassin}, \text{Minion}, \text{Merlin}\}$, explain why a Loyal **Servant** (`seat_2`) who rejects a failed Quest-1 team `{seat_1, seat_2}`—causing $P_{\text{pub}}(\text{seat\_2} = \text{Servant})$ to jump from `0.40` to `0.68`—pays **zero** self-disclosure penalty, whereas **Merlin** (`seat_0`) rejecting an *unfailed* Quest-1 team `{seat_1, seat_3}`—causing $P_{\text{pub}}(\text{seat\_0} = \text{Merlin})$ to rise from `0.200` to `0.213`—pays a positive self-disclosure cost.

---

## Implementation & Artifact Pointers

- Metric aggregation (`side_brier_score`, `brier_score`, `mcnemar_p`, tactical counters): [`src/counterarc/league/runner.py`](../../src/counterarc/league/runner.py), [`src/counterarc/plugins/avalon/plugin.py`](../../src/counterarc/plugins/avalon/plugin.py)
- Signed covert self-disclosure & credal target scoring: [`src/counterarc/runtime/belief_tracker.py`](../../src/counterarc/runtime/belief_tracker.py), [`src/counterarc/runtime/speculative_planner.py`](../../src/counterarc/runtime/speculative_planner.py)
- Strong-backbone diagnostic progression (`v1` $\to$ `v2` $\to$ `v3`): [`runs/diag_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_deepseek_flash_low_gen0_crossplay15_5p_a0.json), [`runs/diag_v2_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_v2_deepseek_flash_low_gen0_crossplay15_5p_a0.json), [`runs/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../runs/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json), [`runs/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json)
- Evolved `GEN1` Avalon genome & locked holdout evaluation (`80.0%` vs. `A0`): [`runs/evolve_avalon_v3_deepseek_flash_low/gen1_genome.json`](../../runs/evolve_avalon_v3_deepseek_flash_low/gen1_genome.json), [`runs/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json`](../../runs/eval_v3_deepseek_flash_low_gen1_holdout5_5p_a0.json)

---

**Previous**: [Chapter 10 — Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons](ch10_empirical_findings_and_genome_forensics.md) | **Back to Start**: [Preface & Overview](README.md)
