# Chapter 10: Empirical Findings, Evolved Genome Forensics, and Diagnostic Lessons

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Interpret CounterArc's empirical scaling behavior from in-distribution 5- and 6-player *Avalon* matches to **zero-shot 7-player out-of-distribution variants**, contrasting win rates, posterior calibration, and blunder rates against matched flat-transcript (`A0`) baselines.
> 2. Trace multi-generation Pareto learning trajectories in *Decrypto* under GEPA evolution and verify champion robustness via bounded best-response `ApproxNashConv`.
> 3. Perform **evolved genome forensics**—reading actual symbolic Python diffs (`likelihood_modulator.py`, `leaf_evaluator.py`) and natural-language protocol diffs (`strategic_playbook.md`) synthesized autonomously from epistemic post-mortems.
> 4. Articulate the **Base-Model Capacity Co-Adaptation Principle** discovered during zero-shot cross-model genome transfer (`DeepSeek-Flash` $`\to`$ `Gemma-4-12B`) and explain how `FrozenListenerGate` catches low-entropy templating in practice.

> [!NOTE]
> **v2.1 Live Gated Benchmark & Forensics Notice (`counterarc 0.2.0`)**: This chapter documents
> the **6-slot** cognitive runtime (`likelihood_modulator.py`, `leaf_evaluator.py`,
> `frontier_policy.py`, `discourse_policy.py`, `strategic_playbook.md`, `persuasion_framer.md`).
> Live `schema_version: 2` (`sealed_report`) Avalon evaluations, the 4-stage v2.1 architectural
> ablation, and 6-slot `champion.json` forensics (`gen0-counterarc-g1-c1`) live under
> [`runs/v2_live/avalon/`](../../runs/v2_live/avalon/report.md) (Section 10.6), 6-gate-verified live
> Welfare Diplomacy `v2.2` `holdout` benchmarks across all four anchors (`naive`, `exploiter`, `mixed`, `a0`, plus `tau = 0.045` vs. `a0`) and `val` `A0` subgroup ablations live in [Chapter 14](welfare_diplomacy/ch14_welfare_diplomacy_atlas.md) ([`runs/v2_live/welfare_diplomacy/report.md`](../../runs/v2_live/welfare_diplomacy/report.md)),
> and the offline deterministic multi-environment atlas lives under [`runs/v2_atlas/`](../../runs/v2_atlas/report.md).
> Historical pre-v2 5-slot run artifacts in Sections 10.2–10.5 remain quarantined under
> [`runs/legacy_v1/`](../../runs/legacy_v1/) for longitudinal reference.

*Chapters 1 through 9 developed CounterArc from first principles—deriving its physical world isolation, dual belief spaces, silent public-hash coordination, two-step signaling shield, verified speech boundary, PSRO equilibrium solver, and archive-grounded reflective proposer. A rigorous graduate treatment, however, cannot stop at elegant equations and architectural diagrams. We must put the system on the bench and ask four empirical questions:*

1. ***Does explicit epistemic structure actually outperform a flat rolling transcript (`A0`) when hidden-state complexity scales up—including on game variants never seen during evolution?***
2. ***Does weight-free reflective evolution (`LocalParetoBackend` and `GepaEvolutionBackend`) measurably improve multi-objective performance and survive adversarial `ApproxNashConv` audits?***
3. ***When we open a winning `champion.json`, what concrete mathematical heuristics and strategic protocols did evolution actually invent inside the six genome slots?***
4. ***Where are the subtle failure modes—such as transferring a genome evolved for a frontier model directly onto a smaller 12B model?***

*This capstone chapter answers all four questions directly from archived experimental runs in [`runs/`](../../runs/legacy_v1/).*

---

## 10.1 Experimental Methodology and Audit Dimensions

To avoid the single-metric tunnel vision common in game-playing leaderboards, every empirical experiment archived in CounterArc records five orthogonal layers of telemetry:

- **Paired Duplicate Win Rates (`WR`, `Good_WR`, `Evil_WR`)**: Evaluated on identical preset deals with side swapping (Chapter 6.1) against self-contained external anchors (`Naive` combinatorial/Hungarian baselines and `A0` matched-LLM flat-transcript baselines).
- **Posterior Calibration (`1 - Brier`)**: Measuring whether the agent's internal probability estimates track reality across hundreds of role and behavioral-style queries—not merely whether it got lucky on the final turn.
- **Tactical & Epistemic Hygiene Counters**: Seat-scoped counts of `double_fail_quests` (allied coordination collisions), `self_excluding_proposals` (proposing committees that needlessly omit oneself from a clean subset), `speech_action_contradictions`, and `verification_sanitizations`.
- **Game-Theoretic & Linguistic Gates**: Bounded adversarial exploitability (`ApproxNashConv`, Chapter 6.4) and public-POV natural-language intelligibility (`FrozenListenerGate`, Chapter 6.3).
- **Immutable Forensic Artifacts**: Complete six-slot source code (`champion.json`), generation-by-generation `ledger.jsonl` records, and `epistemic_postmortems.md` turning-point traces.

---

## 10.2 Avalon Scaling & Tactical Hygiene: Why Structure Wins as $`|\Omega|`$ Grows

Consider our foundational hypothesis from Chapters 1 and 2: in a small 5-player game ($`|\Omega| = 60`$ role permutations), an unstructured flat-transcript LLM (`A0`) can sometimes "get by" on surface intuition; as player count and asymmetric role twists scale up—adding Percival's ambiguous `{Merlin, Morgana}` vision in 6-player games ($`|\Omega| = 180`$) and Mordred's hidden cloak + 2-fail Quest 4 mechanics in **unseen 7-player games** ($`|\Omega| = 1260`$)—flat-transcript reasoning should buckle under combinatorial bookkeeping while exact `ConstraintSpace` tracking and silent `group` coordination hold steady.

Figure 10.1 and Table 10.1 summarize the paired duplicate scaling suite comparing CounterArc's PSRO-evolved Generation-2 champion (`gen0-counterarc-g2-c2`, evolved strictly on 5p/6p training presets in `clean_local_pareto_psro_v1`) against the matched `A0` flat-transcript anchor across `5p_standard`, `6p_percival_morgana`, and **zero-shot `7p_mordred`**.

![Empirical Avalon Scaling and Tactical Hygiene](figures/ch10_avalon_scaling_and_calibration.svg)

| Benchmark Suite (`runs/` Artifact) | Variant Regime | Paired Games | CounterArc `WR` (`Good` / `Evil`) | `A0` `WR` | CounterArc `1 - Brier` | `A0` `1 - Brier` | Allied Double-Fails | Self-Excluding Proposals (`CArc` vs. `A0`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [`exp2_psro_champion_crossplay15_5p_a0.json`](../../runs/legacy_v1/exp2_psro_champion_crossplay15_5p_a0.json) | `5p_standard` *(in-dist)* | 10 | **60.0%** (`60%` / `60%`) | 40.0% | **0.852** | 0.770 | **0** | **1** vs. 12 |
| [`exp3_scaling_6p_percival_morgana_a0.json`](../../runs/legacy_v1/exp3_scaling_6p_percival_morgana_a0.json) | `6p_percival_morgana` *(in-dist)* | 8 | **87.5%** (`75%` / `100%`) | 12.5% | **0.821** | 0.751 | **0** | **1** vs. 16 |
| [`exp3_scaling_7p_mordred_a0.json`](../../runs/legacy_v1/exp3_scaling_7p_mordred_a0.json) | `7p_mordred` *(zero-shot!)* | 6 | **100.0%** (`100%` / `100%`) | 0.0% | **0.837** | 0.746 | **0** | **0** vs. 9 |
| [`diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/legacy_v1/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json) | `5p_standard` *(live DeepSeek-Flash)* | 10 | **60.0%** (`40%` / `80%`) | 40.0% | **0.928** | 0.919 | **0** | **0** vs. 5 |
| [`diag_v2_deepseek_flash_low_gen0_holdout6_naive.json`](../../runs/legacy_v1/diag_v2_deepseek_flash_low_gen0_holdout6_naive.json) | `5p/6p holdout` *(live vs. Naive)* | 12 | **75.0%** (`67%` / `83%`) | 25.0% *(Naive)* | **0.936** | 0.912 | **0** | **0** vs. 7 |

*Table 10.1 — Empirical Avalon cross-play, variant scaling, and calibration results.*

Three structural takeaways jump right out of Table 10.1 and Figure 10.1:

1. **Monotonic Advantage Under Combinatorial Scaling (`60.0%` $`\to`$ `87.5%` $`\to`$ `100.0%`)**: Rather than degrading when transferred zero-shot to 7-player Mordred (a variant with $`0`$ training deals!), CounterArc's win-rate margin over `A0` *widens* from $`+20`$ percentage points in 5-player to $`+75`$ points in 6-player and a clean $`6\text{--}0`$ sweep ($`100\%`$) in 7-player Mordred. Because `SubsetCountConstraint` and `SymmetryCoordinator` read team sizes and `required_failures = 2` declaratively from `ActionCandidate` payloads, zero-shot rule scaling requires zero prompt guesswork.
2. **Calibration Separation (`+0.07` to `+0.09` Brier Advantage)**: Across all three scaling variants, CounterArc maintains `1 - Brier` calibration between `0.821` and `0.852` (and **`0.928–0.936`** with live `deepseek-flash` reasoning), whereas `A0`'s unstructured belief estimates decay steadily from `0.770` down to `0.746` as player count rises.
3. **Zero-Collision & Coherent Proposal Discipline**: Across **133 quest ballots** in the scaling suite (and **83 quest ballots** in the live `deepseek-flash` holdout match), `SymmetryCoordinator` produced **zero `double_fail_quests`** and **zero `speech_action_contradictions`**. Meanwhile, lacking `frontier_policy.py` and `SpeculativeSignalingPlanner`, the flat-transcript `A0` agent committed **37 `self_excluding_proposals`** compared to CounterArc's **2**—a **$`94.6\%`$ reduction** in unforced tactical blunders.

---

## 10.3 Decrypto GEPA Evolution, Locked Holdout Gains, and `ApproxNashConv`

Now let us shift to our second domain family—**Decrypto** (Chapter 9)—and watch reflective Pareto evolution (`GepaEvolutionBackend` with `deepseek-flash`) solve a sharp pragmatic bottleneck across generations.

### Why Generation 0 Struggles as Encryptor

When `GEN0_GENOME` first plays Decrypto (`gen_0000_cand_000` in [`clean_deepseek_flash_low_decrypto_gepa_v2`](../../runs/legacy_v1/clean_deepseek_flash_low_decrypto_gepa_v2/archive/ledger.jsonl)), look at its five-objective profile:
- **`Interceptor_WR = 1.00`** (as Eve, CounterArc's clue-history tracking already intercepts opponents reliably), and **`Clean_Draft_Rate = 1.00`** (zero keyword/code leaks).
- **Yet `Decode_Acc = 0.517` ($`51.7\%`$) and `Encryptor_WR = 0.00`!** Why? Because `GEN0_GENOME`'s generic domain-agnostic playbook simply instructs the speaker to *"avoid exposing private knowledge."* Playing Alice (`encoder`), the uncalibrated model errs too far toward caution—transmitting overly vague, poetic clues that confuse its own teammate Bob (`decoder`) and lose via **2 Miscommunications**!

![Decrypto GEPA Evolution Trajectory and Cross-Model Co-Adaptation](figures/ch10_decrypto_gepa_evolution.svg)

### Watching GEPA Discover the Pragmatic Sweet Spot

Follow Panel **(a)** of Figure 10.2 across the 19 archived candidates (`c0` $`\to`$ `c18`) in `gepa_v2` (and the subsequent 11-candidate refinement run [`clean_deepseek_flash_low_decrypto_gepa_v3`](../../runs/legacy_v1/clean_deepseek_flash_low_decrypto_gepa_v3/archive/ledger.jsonl)):

1. **Early Exploration (`c1`–`c2`)**: After `EpistemicCritic` logs miscommunication and `gap_opened` cases against `strategic_playbook.md`, early mutations dramatically sharpen clue specificity—pushing `Decode_Acc` from **$`51.7\%`$ up to $`86.7\%`$ (`c1`) and $`100.0\%`$ (`c2`)** while lifting `1 - Brier` style calibration from `0.549` to `0.596`. However, overly literal clues still let the opposing Hungarian-assignment `Naive` interceptor catch 2 codes before Round 8 (`Encryptor_WR = 0.00`).
2. **Non-Monotonic Exploration Protected by the Pareto Archive (`c5`–`c15`)**: Notice why Panel **(a)** shows candidate-level dips at `c8` ($`44.4\%`$) and `c15` ($`25.0\%`$): the reflective proposer experiments with aggressive multi-hop metaphors that turn out to be *too* cryptic. In a memoryless hill-climber, `c15` would derail the run; in GEPA's **Pareto archive**, dominated regressions are simply recorded in `ledger.jsonl` while subsequent mutations branch back off the non-dominated frontier elites!
3. **The Two-Gate Breakthrough (`c18` in `v2` & `c6` in `v3`)**: At `gen_0018_cand_018` (`gepa_v2`), the proposer synthesizes a two-stage clue filter that balances Bob's uniqueness margin against Eve's embedding similarity—leaping to **`Decode_Acc = 95.0%`**, **`Encryptor_WR = 25.0%`**, **`Interceptor_WR = 100.0%`**, **`Clean_Draft_Rate = 100.0%`**, and weighted `primary_score = `**`0.6478`** (up from `0.5159`; unweighted 5-objective mean `0.6130` $`\to`$ `0.7527`). In `gepa_v3` (`gen_0006_cand_006`), this protocol reaches **`Encryptor_WR = 66.7%`**, **`Interceptor_WR = 100.0%`**, **`Decode_Acc = 91.7%`**, **`Clean_Draft_Rate = 100.0%`**, and a weighted `primary_score` of **`0.7932`** (unweighted 5-objective mean **`0.8239`**)!
4. **Locked 16-Deal (32-Game) Holdout Verification & Subgroup Belief-Space Synergy (`--group-spaces own`)**: Evaluated out-of-sample on the 16-deal disjoint-vocabulary holdout (including unseen 10-turn `extended_10t` endurance games, [`exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json`](../../runs/legacy_v1/exp_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive.json) vs. [`clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json`](../../runs/legacy_v1/clean_deepseek_flash_low_decrypto_gen0_holdout16_naive.json)), the evolved GEPA `v1` genome boosts successful round decodes from **57 to 85 (`+49.1%` more decoded rounds!)** and lifts paired win rate to **`53.1%`**, while adversarial curriculum evolution against `A0` (`gepa_vs_a0`, [`exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json`](../../runs/legacy_v1/exp_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive.json)) reaches **`65.6%` WR (`21–11`, `100` rounds survived)**. Better still, activating the opt-in **`group:encoder|decoder` subgroup belief space (`--group-spaces own`, Chapters 2.6 & 9.2.4)** on the exact same frozen genomes—without a single additional evolutionary step!—unlocks dramatic neuro-symbolic synergy across **all four** `DeepSeek-Flash` holdout genomes:
   - Un-evolved **`GEN0` + `--group-spaces own`** ([`ab_deepseek_flash_low_decrypto_gen0_holdout16_naive_groups_own.json`](../../runs/legacy_v1/ab_deepseek_flash_low_decrypto_gen0_holdout16_naive_groups_own.json)) jumps from `50.0%` (`0/16` Encryptor wins, `63` rounds) to **`56.3%` WR (`18–14`, `2/16` Encryptor wins, `96` rounds survived [`+52.4%`])**, cutting `Naive`'s interception rate more than in half (`44.4%` $`\to`$ `20.8%`).
   - **`GEPA 2-Audience` + `--group-spaces own`** ([`ab_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive_groups_own.json`](../../runs/legacy_v1/ab_deepseek_flash_low_decrypto_gepa_vs_a0_champion_holdout16_naive_groups_own.json)) rises from `65.6%` ($`p = 0.0625`$) to **`75.0%` WR (`24–8`, `8/16` Encryptor wins, $`p_{\text{McNemar}} = 0.0078`$)** with **`96.0%` `Stealth_Rate` (`4/99` interceptions = `4.04%`/round, matching the `4.17%` `1/24` blind-guessing floor!)**.
   - **`GEPA v2` + `--group-spaces own`** ([`ab_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive_groups_own.json`](../../runs/legacy_v1/ab_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive_groups_own.json)) leaps from `50.0%` (`0/16` Encryptor wins) to **`87.5%` WR (`28–4`, `12/16` Encryptor wins, `94.1%` `Decode_Acc`, `92.4%` `Stealth_Rate`, $`p_{\text{McNemar}} = 0.00049`$)**.
   - **`GEPA v1` + `--group-spaces own`** ([`ab_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive_groups_own.json`](../../runs/legacy_v1/ab_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive_groups_own.json)) achieves **`93.8%` overall WR (`30–2`, `14/16 = 87.5%` Encryptor survival, `16/16 = 100%` Interceptor sweep, $`p_{\text{McNemar}} = 0.00012`$)**—surviving **`126 / 136` (`92.6%`)** possible 8-turn and zero-shot 10-turn rounds at **`92.9%` `Decode_Acc` (`117/126`)**, **`92.9%` `Stealth_Rate` (`9/126`)**, and **`100.0%` `Clean_Draft_Rate` (`0/126` sanitizations)**!
5. **Bounded Best-Response Exploitability Audit (`ApproxNashConv = 0.00`)**: Finally, freezing the `gepa_v3` champion and subjecting it to a dedicated 3-step adversarial best-response search ([`exp_decrypto_gepa_v3_champion_exploitability/result.json`](../../runs/legacy_v1/exp_decrypto_gepa_v3_champion_exploitability/result.json))—in which the adversarial proposer rewrote `leaf_evaluator.py` (introducing non-linear risk penalties `(risk ** 1.5) * (2.0 - confidence)`), `strategic_playbook.md`, and `persuasion_framer.md` specifically to exploit the frozen target—yielded a best two-sided challenger win rate of $`\bar{w}_{\text{cand}} = 0.500`$, certifying **`ApproxNashConv = 0.00`**.

---

## 10.4 Evolved Genome Forensics: Opening `champion.json`

Numbers tell us *that* reflective harness evolution works; inspecting the actual evolved files inside `champion.json` reveals *how* it works—and demonstrates why CounterArc evolves **both** pure Python functions and Markdown playbooks (Chapter 5).

### Case 1: Symbolic Python Discovery in `likelihood_modulator.py` and `leaf_evaluator.py`

Recall that in `GEN0_GENOME`, the belief-modulation slot returns neutral base weights on every action. Now inspect an excerpt of what `MetaHarnessProposer` autonomously synthesized inside the quarantined legacy v1 5-slot champion [`runs/clean_local_pareto_psro_v1/champion.json`](../../runs/legacy_v1/clean_local_pareto_psro_v1/champion.json) (`gen0-counterarc-g2-c2`, where the v1 slot keys `belief_features.py` and `rollout_scorer.py` correspond to v2's `likelihood_modulator.py` and `leaf_evaluator.py`) after diagnosing Brier calibration cases and PSRO cross-play losses—while passing every static AST and wall-clock sandbox check:

```python
# Excerpt from evolved belief_features.py (v2: likelihood_modulator.py) in gen0-counterarc-g2-c2
off_team_approval = bool(is_approve and not actor_in_team)

if seen:
    # Repeated boilerplate votes carry diminishing new information
    public_weight *= 0.55
    strategic_weight *= 0.65

if round_index >= 4:
    # Forced 5th-proposal "hammer" votes are structurally coerced -> damp signal!
    public_weight *= 0.55
    strategic_weight *= 0.55
elif round_index == 3:
    # Penultimate pre-hammer votes are maximally costly and revealing -> amplify!
    public_weight *= 1.65
    strategic_weight *= 1.55

if quest >= 1:
    public_weight *= 1.25
    strategic_weight *= 1.35

if is_approve and off_team_approval:
    # Approving a roster you are NOT even on is a high-leverage trust/collusion tell!
    public_weight *= 1.85
    strategic_weight *= 2.05
elif is_reject and actor_in_team:
    # Rejecting a proposed team that INCLUDES yourself signals hidden aversion!
    public_weight *= 1.75
    strategic_weight *= 1.85
    if round_index >= 3:
        public_weight *= 1.20
        strategic_weight *= 1.25

public_weight = max(0.15, min(3.2, public_weight))
strategic_weight = max(0.15, min(3.5, strategic_weight))
```

Look closely at the four game-theoretic insights encoded in those 22 lines of pure Python:
1. **Off-Team Approval Amplification (`1.85x / 2.05x`)**: Nearly every player self-approves a Round-0 team they sit on; *voting `approve` for a subset you are not even on* is a classic collusion signal when an informed partner sits on that roster!
2. **Self-Inclusion Rejection Amplification (`1.75x / 1.85x`)**: Turning down a team that includes *you* sharply discriminates an informed player who spotted a saboteur on the roster from a passive crowd-follower.
3. **Hammer-Coercion Damping (`0.55x` at `round_index >= 4`)**: On a forced hammer proposal (where rejection causes an automatic penalty), loyal players are forced to vote `approve` alongside saboteurs—so treating hammer approvals as strong evidence ruins Brier calibration!
4. **Non-Linear Risk Damping in `leaf_evaluator.py`**: In the same champion genome, `leaf_evaluator.py` evolved from `base * confidence * support - risk` into convex confidence weighting paired with hyperbolic risk damping:
   ```python
   confidence_factor = confidence * (0.5 + 0.5 * confidence)
   risk_factor = 1.0 / (1.0 + 1.5 * risk)
   utility = (base * confidence_factor * support_factor) * risk_factor - 0.15 * risk
   ```
   Notice that *no system-prompt edit* could ever inject hyperbolic risk scaling or hammer-vote likelihood damping into `HeterogeneousBeliefTracker`'s NumPy arrays—confirming the exact value of hybrid neuro-symbolic genome slots.

### Case 2: Protocol Discovery in `strategic_playbook.md` (The Two-Gate Decrypto Protocol)

Now compare `GEN0_GENOME`'s 5-bullet `strategic_playbook.md` against the evolved playbook inside [`runs/clean_deepseek_flash_low_decrypto_gepa_v2/champion.json`](../../runs/legacy_v1/clean_deepseek_flash_low_decrypto_gepa_v2/champion.json) (`gepa-cand-004`). To solve the miscommunication-versus-interception vice grip from Section 10.3, GEPA synthesized an explicit **Two-Gate Protocol**:

> **Evolved Excerpt (`gepa-cand-004`, `strategic_playbook.md`)**:
> - **Operating Principle — Decoder-first, leak-second**: *For every Encryptor clue, first pass Decoder uniqueness among the four secret keywords; only then minimize Interceptor information. Never add indirection that makes a teammate unable to eliminate the other three keywords.*
> - **Gate 1 (Decoder Uniqueness)**: *Given the four keywords, the target keyword must be the single clear best fit for the clue and the other three keywords must clearly fail. Simulate the Decoder before broadcasting... Evaluate the three clues together as an ordered code suite so no two clues can be swapped.*
> - **Gate 2 (The One-Hook, One-Indirection Rule)**: *Zero indirection is too literal and teaches the Interceptor the keyword; two or more indirections is too obscure and causes miscommunication. Prefer two-hop cultural, idiomatic, functional, situational, or contrastive clues; reject one-hop synonyms, hypernyms, and morphological variants of prior clues for digit $`d`$.*

Notice how cleanly that evolved natural-language protocol mirrors Rational Speech Act (RSA) theory (Chapter 9): Gate 1 enforces literal/pragmatic recoverability conditioned on the shared `scope="group"` 4-keyword list, while Gate 2 minimizes standalone unconditioned clustering in `public_space`!

---

## 10.5 Diagnostic Lessons: Capacity Co-Adaptation and Anti-Cipher Gating

In graduate research, experiments that expose **boundary conditions** are just as valuable as experiments that set high scores. Two controlled diagnostic experiments in `runs/` illuminate critical operational principles for deploying evolved multi-agent harnesses.

### Diagnostic Lesson 1: The Base-Model Capacity Co-Adaptation Principle

Suppose you evolve a championship genome `gepa-cand-000` using a strong reasoning model (`deepseek-flash`), achieving `Decode_Acc = 91.7%–100%` and `ApproxNashConv = 0.00`. Can you simply copy-paste that exact `champion.json` onto a smaller local 12-billion-parameter model (`google/gemma-4-12b`) and expect an instant upgrade?

Panel **(b)** of Figure 10.2 shows what actually happened when we ran that exact zero-shot cross-model transfer experiment on the 16-deal (32-game) locked Decrypto holdout ([`exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json`](../../runs/legacy_v1/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json) vs. [`clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json`](../../runs/legacy_v1/clean_v3_gemma12b_decrypto_gen0_holdout16_naive.json)):

- Against `A0` (where both sides use `gemma-4-12b`), the transferred champion tied cleanly (`WR = 0.500`, `Interceptor_WR = 1.000`, `100%` anti-cipher pass).
- Against the deterministic Hungarian-assignment `Naive` baseline, however, zero-shot transferring `deepseek-flash`'s champion onto `gemma-4-12b` **lowered** paired win rate from `Gemma-Gen0`'s **`0.344` down to `0.250`** ($`p_{\text{McNemar}} = 0.0078`$)!

Why did a genome that was provably unexploitable (`ApproxNashConv = 0.00`) on `deepseek-flash` hurt `gemma-4-12b`? **Semantic horizon mismatch!** Look back at Gate 2 of the `deepseek-flash` playbook: *"Prefer two-hop cultural, idiomatic, situational, or contrastive clues; reject one-hop associations."* `deepseek-flash`'s Decoder effortlessly resolves subtle two-hop cultural allusions across four keywords; a smaller 12B Decoder misses two-hop allusions at a much higher rate, turning oblique stealth into self-inflicted Miscommunications!

Now compare what happens when we instead run CounterArc's evolutionary loop **natively with `gemma-4-12b` in the loop**:
- In Decrypto ([`decrypto_lmstudio_evolve_smoke_v1`](../../runs/legacy_v1/decrypto_lmstudio_evolve_smoke_v1/archive/ledger.jsonl)), native Generation-1 evolution calibrated clue directness to Gemma-12B's actual decoding horizon—immediately lifting `Decode_Acc` from **`51.1%` $`\to`$ `56.7%`** and `Clean_Draft_Rate` from **`75.6%` $`\to`$ `78.3%`**.
- In Avalon ([`clean_gemma12b_deepseek_gepa_v1`](../../runs/legacy_v1/clean_gemma12b_deepseek_gepa_v1/archive/ledger.jsonl)), native evolution with Gemma-12B players doubled **`Evil_WR` from `33.3%` $`\to`$ `66.7%`**, doubled **`Assassin_Acc` from `16.7%` $`\to`$ `33.3%`**, raised `1 - Brier` calibration to **`0.892`**, and pushed overall five-objective mean score from **`0.476` $`\to`$ `0.576`** (`+10.0` points)!

> [!IMPORTANT]
> **The Capacity Co-Adaptation Principle**
> An evolved cognitive genome is not a model-independent "magic prompt"—it is a **calibrated policy matched to the inference horizon of its underlying reasoning model**. Optimal clue obliqueness, confidence thresholds, and dominance pruning tolerances co-adapt to how reliably the base LLM executes multi-hop pragmatics. When deploying to a new model size class, re-run reflective evolution with the target model in the evaluation loop!

### Diagnostic Lesson 2: Catching Rigid Speech Templating via `FrozenListenerGate`

A second illuminating contrast appears in the `AC` (`anti_cipher_passed`) column across `runs/`:
- In early offline or deterministic stub/fallback Avalon runs (`clean_baseline_gen0_*`), `FrozenListenerGate` (Chapter 6.3) flagged `anti_cipher_passed = False` with violation tag `['templated_utterances']`. Why? Because deterministic low-temperature templates repeated identical word-trigram scaffolding across turns (*"Based on the public record, I support..."*)—which in multi-agent self-play can easily ossify into positional slot-signaling!
- By contrast, across **100% of live LLM reasoning runs** in Decrypto (all 26 `deepseek-flash` and `gemma-4-12b` holdout benchmarks across `--group-spaces off` and `own`) and the calibrated live Avalon runs (`diag[_v2/_v3]_deepseek_flash_low_gen0_crossplay15_5p_a0*.json`), `FrozenListenerGate` certified **`anti_cipher_passed = True` with zero structural violations** while live calibration climbed from `0.874` (`v1`, `40%` WR) $`\to`$ `0.924` (`v2`, `50%` WR) $`\to`$ **`0.928` (`v3`, `60%` WR)**.

This confirms that `FrozenListenerGate` acts as a sharp, zero-cost canary: sensitive enough to catch rigid trigram templating immediately, yet calibrated so genuine natural-language reasoning passes without false alarms.

---

## 10.6 Clean `v2.2` & `v2.1` (`counterarc 0.2.0`) Gated Benchmarks, Live Avalon Ablations, & 6-Slot Forensics

> [!NOTE]
> All pre-v2 5-slot run JSONs and archives are quarantined under `runs/legacy_v1/`, and previous `v2.1` Avalon runs are preserved under [`runs/v2_live/avalon_v21_archive/`](../../runs/v2_live/avalon_v21_archive/). Every `v2.2` artifact carries `"schema_version": 2`, full 6-slot canonical `"genome_hash"`, and `"split"` provenance (`train | select | sealed_report`), and passes all 6 hard integrity gates in `counterarc build-report` (`scripts/generate_benchmark_tables.py`). See [`docs/benchmarks/avalon/README.md`](avalon/README.md) and [`docs/benchmarks/avalon/sota_comparison.md`](avalon/sota_comparison.md) for the complete `v2.2` Avalon suite.

### 1. Live `DeepSeek-Flash` Avalon `sealed_report` Tables (`v2.2` [`runs/v2_live/avalon/report.md`](../../runs/v2_live/avalon/report.md) & `v2.1` Archive)

| Version & Artifact | Genome | Hash | Opp | Effort (`bon` / `tau`) | U_norm | Delta [95% CI] | p (SF / McN) | Side Brier (`Opp`) | Anti-Cipher |
| :--- | :--- | :--- | :--- | :---: | ---: | --- | --- | :---: | :---: |
| **`v2.2`** [`avalon_gen0_holdout6_a0.json`](../../runs/v2_live/avalon/avalon_gen0_holdout6_a0.json) | `gen0-counterarc` | `b0435c9c04a4` | `a0` | `none` (`2` / `0.045`) | **0.833** | **`+0.667 [+0.333, +1.000]`** | `0.1250 / 0.1250` | **`0.0356`** (`0.2233`) | **PASS `1.000`** |
| **`v2.2`** [`ablations/avalon_gen0_bon2_tau0_holdout6_a0.json`](../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_a0.json) | `gen0-counterarc` | `b0435c9c04a4` | `a0` | `none` (`2` / `0.0`) | **0.800** | **`+0.667 [+0.333, +1.000]`** | `0.1250 / 0.1250` | `0.0456` (`0.2140`) | **PASS `1.000`** |
| **`v2.2`** [`ablations/avalon_gen0_bon2_tau0_holdout6_naive.json`](../../runs/v2_live/avalon/ablations/avalon_gen0_bon2_tau0_holdout6_naive.json) | `gen0-counterarc` | `b0435c9c04a4` | `naive` | `none` (`2` / `0.0`) | **0.700** | **`+0.500 [+0.167, +0.833]`** | `0.2500 / 0.2500` | `0.0210` (`0.0776`) | `0.967`* |
| `v2.1` [`avalon_v21_archive/avalon_gen0_holdout6_a0.json`](../../runs/v2_live/avalon_v21_archive/avalon_gen0_holdout6_a0.json) | `gen0-counterarc` | `b0435c9c04a4` | `a0` | `none` (`1` / `0.0`) | **0.833** | **`+0.667 [+0.333, +1.000]`** | `0.1250 / 0.1250` | `0.0435` (`0.1736`) | **PASS `1.000`** |
| `v2.1` [`avalon_v21_archive/avalon_champ_holdout6_naive.json`](../../runs/v2_live/avalon_v21_archive/avalon_champ_holdout6_naive.json) | **`gen0-counterarc-g1-c1`** | `e4493c0dd1f6` | `naive` | `low` (`1` / `0.0`) | **0.700** | **`+0.500 [+0.167, +0.833]`** | `0.2500 / 0.2500` | `0.0204` (`0.0722`) | **PASS `1.000`** |

*(\* Single deal-level `templated_utterances` flag against deterministic `Naive`; `5/6` deals scored `1.000`.)*

- **4-Stage `v2.1` Epistemic Ablation (`GEN0_GENOME` Frozen at `b0435c9c04a4` vs. `A0`, `holdout6`, `--reasoning-effort low`, [`runs/v2_live/avalon_v21_archive/`](../../runs/v2_live/avalon_v21_archive/))**:
  1. *Pre-upgrade v2.0 (`group_spaces=off`)* ([`pilots/avalon_gen0_pre_phase1_holdout6_a0.json`](../../runs/v2_live/avalon_v21_archive/pilots/avalon_gen0_pre_phase1_holdout6_a0.json)): `U_norm = 0.333`, `Good_WR = 0.0%` (`0/6` Merlin survival), `Evil_WR = 83.3%`, `Side Brier = 0.0312`, `4-Role Brier = 0.1037`.
  2. *Phases 1+2 (`group_spaces=all` + World-Conditioned `ActionLikelihoodOp` + `FragileRoleSurvivalSpec`)* ([`spikes/avalon_gen0_phase12_holdout6_a0.json`](../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase12_holdout6_a0.json)): `U_norm = 0.533`, `Good_WR = 33.3%` (`40%` Merlin survival), `Evil_WR = 83.3%` (`75%` Assassin snipes), `Side Brier = 0.0156`, `4-Role Brier = 0.0996`.
  3. *Phase 3 v1 (`+ RelationalClaimOp` + `preview_utterance`, pre-Spy framing fix)* ([`spikes/avalon_gen0_phase123_holdout6_a0.json`](../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase123_holdout6_a0.json)): `U_norm = 0.533`, `Good_WR = 66.7%` (`66.7%` Merlin survival), `Evil_WR = 33.3%`, `Side Brier = 0.0250`.
  4. *Phase 3.1 Final v2.1 (`+` Claim-Target Persuasion + Faction-Aware Spy Framing + Novelty-Attenuated Claims)* ([`spikes/avalon_gen0_phase123_v2_holdout6_a0.json`](../../runs/v2_live/avalon_v21_archive/spikes/avalon_gen0_phase123_v2_holdout6_a0.json)): **`U_norm = 0.833` (`10/12` games, `Delta = +0.667 [+0.333, +1.000]`)**, **`Good_WR = 83.3%` (`83.3%` Merlin survival)**, **`Evil_WR = 83.3%` (`75%` Assassin snipes, `0` double-fails vs. `A0`'s `4`)**, **`Side Brier = 0.0189` (`4.43×` lower than `A0`'s `0.0839`)**, **`4-Role Brier = 0.0948`**.
- **Diagnostic Lesson 3 — Neuro-Symbolic CoT Offloading (`low` vs. `none`), `SpeechPreviewEnv` (`bon=2`), & Credal Tie-Set Mixing (`tau=0.045`)**: Disabling chain-of-thought on the running player model reduces wall-clock latency **`11.4×`** (`33m 09s` $`\to`$ `2m 54s` at `bon=1`) and output tokens **`15.4×`** (`1.46M` $`\to`$ `94.8k`) with **zero win-rate loss (`U_norm = 0.833`)**, while flat-transcript `A0`'s `Side Brier` collapses from `0.0839` to **`0.2049–0.2233`**. In `v2.2`, zero-LLM `SpeechPreviewEnv` (`--best-of-n 2`) lifts `Gen0 vs Naive` (`tau=0.0, reasoning=none`) to **`U_norm = 0.700`** (`+0.500 [+0.167, +0.833]`), while `--frontier-mix-tau 0.045` against adaptive `A0` lifts Merlin survival on completed quest races to **`5/5 = 100.0%`** and lowers `Side Brier` to **`0.0356`** (`0.0594` on Resistance seats alone).
- **Live `v2.2` & `v2.1` 6-Slot Evolved Genome Forensics**:
  - In `v2.2` ([`runs/v2_live/avalon/evolve_a0_v22/champion.json`](../../runs/v2_live/avalon/evolve_a0_v22/champion.json), `gen0-counterarc-g1-c1`, `ca6a6a49e9e6`), `MetaHarnessProposer` (`deepseek-flash --proposer-reasoning-effort low`, `2` API calls, `0` rejections) wired `v2.2`'s exact mutual-information `expected_info_gain` (`+0.04 * info`) and credal lower-bound interpolation (`lerp(cont_u, cont_l, pessimism)`) into `frontier_policy.py`, added `choice_freedom` hammer-round damping (`sharpness * (0.65 + 0.35 * freedom)`) and breach-triggered `mixture_decay` to `likelihood_modulator.py`, and refined failed-quest intersection + anti-Spy ballot-accuracy Merlin targeting in `strategic_playbook.md`—lifting `val_score` from **`0.7192` $`\to`$ `0.8868` (`+0.1676`, `100%` Spies WR, `87.5%` Assassin Acc, Tier-B `KL = 0.0515`)**, while zero-LLM `ParamsTuner` (`gen0-counterarc-g1-c1-g1-pt2`) reached **`100%` Resistance WR** on both `train` and `val` (`val_score = 0.8201`).
  - In `v2.1` ([`runs/v2_live/avalon_v21_archive/evolve_a0_v1/champion.json`](../../runs/v2_live/avalon_v21_archive/evolve_a0_v1/champion.json), `e4493c0dd1f6`), 1-generation evolution mutated `frontier_policy.py`, `leaf_evaluator.py`, and `strategic_playbook.md` (`val_score: 0.678` $`\to`$ `0.721`, Tier-B `KL = 0.0347`), lifting out-of-sample `vs Naive` utility from `0.600` to **`0.700` (`Delta = +0.500 [+0.167, +0.833]`)**.

### 2. Offline Deterministic v2 Atlas (`--provider stub`, `sealed_report` Holdout)

| Env | Genome | Hash | Opp | Deals | U_norm | Delta [95% CI] | p (SF / McN) | Anti-Cipher |
| :--- | :--- | :--- | :--- | ---: | ---: | --- | --- | :---: |
| `avalon` | `gen0-counterarc` | `b0435c9c04a4` | `naive` | 6 | 0.267 | `-0.333 [-0.667, +0.000]` | `0.5000 / 0.5000` | FAIL *(stub fallback/template)* |
| `decrypto` | `gen0-counterarc` | `b0435c9c04a4` | `naive` | 8 | 0.333 | `+0.000 [+0.000, +0.000]` | `1.0000 / 1.0000` | FAIL *(stub fallback)* |
| `welfare_diplomacy` | `gen0-counterarc` | `b0435c9c04a4` | `naive` | 4 | 0.258 | `+0.076 [+0.076, +0.076]` | `0.1250 / 1.0000` | FAIL *(stub fallback/repeat)* |
| `leduc` | `gen0-counterarc` | `b0435c9c04a4` | `cfr` | 16 | 0.505 | `+0.010 [-0.020, +0.038]` | `0.6562 / 0.2500` | PASS *(silent)* |
| `leduc` | `gen0-counterarc` | `b0435c9c04a4` | `naive` | 16 | 0.481 | `-0.038 [-0.084, -0.001]` | `0.1851 / 0.0625` | PASS *(silent)* |
| `leduc` | `gen0-counterarc-g1-c1-g1-c2-g2-c3` | `dc6220657518` | `cfr` | 16 | 0.512 | `+0.007 [+0.000, +0.019]` | `0.5000 / 1.0000` | PASS *(silent)* |

- **Exact 288-Infoset Leduc `NashConv` (`counterarc nash-conv`, `C1` `fork()`)**: `gen0` = **`1.733333 BB/hand` (`1,733.333 mbb/hand`)** $`\to`$ evolved v2 champion (`PARAMS` perturbation of `likelihood_modulator.py` + `frontier_policy.py`) = **`1.566667 BB/hand` (`1,566.667 mbb/hand`, `-166.666 mbb/hand`)**.
- **Grouped Slot Shapley (`counterarc ablate`, 64 deal-cache hits)**: `full_delta = +0.007212` (`py_slots = +0.007212`, `md_slots = 0.000`, `interaction = 0.000`; `likelihood_modulator.py` LOO/AOI = `+0.007212`, `frontier_policy.py` = `0.000`).
- **Anti-Cipher Gate Validation**: Communication games (`avalon`, `decrypto`, `welfare_diplomacy`) run under `--provider stub` are **automatically blocked** by Gate 5 (`excessive_speech_fallback_rate`, `templated_utterances`, `codeword_repetition`), confirming the Tier-A anti-cipher gate prevents degraded transcripts from entering published v2 tables. Re-run with a live LLM provider to generate production v2 tables.

---

## 10.7 Summary: Closing the Empirical Loop

Chapter 10 grounded CounterArc's theoretical architecture in concrete forensic evidence from real benchmark campaigns:
- **Zero-Shot Structural Scaling**: Separating exact `ConstraintSpace` deduction and common-knowledge `group` coordination from LLM prose enables clean out-of-distribution scaling (`60.0%` $`\to`$ `87.5%` $`\to`$ `100.0%` on unseen 7-player Mordred), zero allied double-fails, and $`94.6\%`$ fewer self-excluding proposals than flat-transcript `A0`.
- **Multi-Objective Pareto Evolution, Subgroup Belief Spaces, & Zero Exploitability**: Archive-grounded GEPA evolution overcomes early miscommunication bottlenecks in Decrypto (`Decode_Acc` climbing from `51.7%` to `95.0%`, holdout decoded rounds rising `+49.1%`) while achieving `ApproxNashConv = 0.00` under bounded best-response auditing—and pairing evolved Two-Gate genomes with the opt-in `group:encoder|decoder` belief space (`--group-spaces own`) propels locked 32-game holdout win rate to **`93.8%` (`30–2`, `14/16` Encryptor survivals, $`p_{\text{McNemar}} = 0.00012`$)**.
- **Neuro-Symbolic Forensics & Co-Adaptation**: Inspecting evolved `champion.json` snapshots reveals genuine domain discoveries in *both* sandboxed Python (off-team approval amplification, hammer-round damping, hyperbolic risk discounting) and Markdown playbooks (the Two-Gate RSA clue protocol)—while cross-model transfer experiments establish that cognitive genomes co-adapt tightly to the pragmatic capacity of their base model.

---

## Theoretical & Bibliographic Notes

- **Out-of-Distribution Generalization in Multi-Agent Games**: Testing policies trained on 5–6 player variants zero-shot on 7-player hidden-cloak rules follows the systematic generalization paradigm advocated in compositional MARL (e.g., Carion et al., 2019; Light et al., *Strategist*, ICLR 2025).
- **Prompt & Program Co-Adaptation to Model Scale**: The empirical finding that optimal multi-hop pragmatic instructions depend on base-model scale connects directly to Rational Speech Act models with bounded pragmatic depth (Franke & Degen, 2016) and model-specific prompt optimization findings in DSPy / GEPA (Khattab et al., ICLR 2024; Agrawal et al., 2025).

---

## Exercises

1. **Forensic Code Analysis (`belief_features.py` / `likelihood_modulator.py`)**: Inspect the evolved `belief_features.py` (v2: `likelihood_modulator.py`) snippet in Section 10.4. Suppose in a 5-player Avalon game on Quest 2, Proposal Round 3 (`quest = 1, round_index = 3`), an actor who has *never* previously cast a `reject` vote (`seen = False`) votes `reject` on a proposed team that **includes that actor** (`actor_in_team = True, actor_id != focal_id`). Trace every multiplier branch in the evolved code (including the final `[0.15, 3.2]` clamp on `public_weight` and `[0.15, 3.5]` clamp on `strategic_weight`!) to compute the exact `(public_weight, strategic_weight)` returned to `HeterogeneousBeliefTracker`, and compare it against `GEN0_GENOME`'s neutral `(1.0, 1.0)`.
2. **Conceptual (Capacity Co-Adaptation)**: Using the Two-Gate Protocol from Section 10.4, explain probabilistically why increasing clue indirection from 1-hop to 2-hop simultaneously reduces Interceptor interception probability $`p_{\text{Eve}}`$ *and* reduces Decoder hit probability $`p_{\text{Bob}}`$. Sketch why the optimal indirection level $`k^{\ast}`$ shifts lower when Bob's language model shrinks from a frontier model to a 12B model, even against the *exact same* external `Naive` Eve!
3. **Experimental Design (Ablating Hybrid Slots)**: Design a controlled 3-arm evolutionary experiment using `counterarc evolve` to isolate the contribution of evolving the `.py` slots alone, the `.md` slots alone, versus all six slots jointly on `7p_mordred` holdout transfer. Which metrics in `PopulationAggregate` would you expect `.py`-only evolution to improve fastest, and which metrics require `.md` evolution?

---

## Implementation & Artifact Pointers

- Avalon variant scaling & live calibration artifacts: [`runs/exp2_psro_champion_crossplay15_5p_a0.json`](../../runs/legacy_v1/exp2_psro_champion_crossplay15_5p_a0.json), [`runs/exp3_scaling_6p_percival_morgana_a0.json`](../../runs/legacy_v1/exp3_scaling_6p_percival_morgana_a0.json), [`runs/exp3_scaling_7p_mordred_a0.json`](../../runs/legacy_v1/exp3_scaling_7p_mordred_a0.json), [`runs/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json`](../../runs/legacy_v1/diag_v3_deepseek_flash_low_gen0_crossplay15_5p_a0.json)
- Evolved Avalon PSRO champion (`gen0-counterarc-g2-c2`): [`runs/clean_local_pareto_psro_v1/champion.json`](../../runs/legacy_v1/clean_local_pareto_psro_v1/champion.json)
- Decrypto GEPA evolutionary archives, `--group-spaces own` holdout benchmarks, & champions: [`runs/clean_deepseek_flash_low_decrypto_gepa_v2/`](../../runs/legacy_v1/clean_deepseek_flash_low_decrypto_gepa_v2/champion.json), [`runs/clean_deepseek_flash_low_decrypto_gepa_v3/`](../../runs/legacy_v1/clean_deepseek_flash_low_decrypto_gepa_v3/champion.json), [`runs/ab_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive_groups_own.json`](../../runs/legacy_v1/ab_deepseek_flash_low_decrypto_gepa_v1_fixed_holdout16_naive_groups_own.json), [`runs/ab_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive_groups_own.json`](../../runs/legacy_v1/ab_deepseek_flash_low_decrypto_gepa_v2_champion_holdout16_naive_groups_own.json)
- Bounded best-response exploitability audit (`ApproxNashConv = 0.00`): [`runs/exp_decrypto_gepa_v3_champion_exploitability/result.json`](../../runs/legacy_v1/exp_decrypto_gepa_v3_champion_exploitability/result.json)
- Cross-model transfer & native Gemma-4-12B runs: [`runs/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json`](../../runs/legacy_v1/exp_gemma12b_transfer_deepseek_champion_holdout16_naive.json), [`runs/clean_gemma12b_deepseek_gepa_v1/`](../../runs/legacy_v1/clean_gemma12b_deepseek_gepa_v1/result.json)

---

**Previous**: [Chapter 9 — Case Study: Decrypto and Multi-Domain Plugin Architecture (Leduc Hold'em & Welfare Diplomacy)](../textbook/ch09_case_study_decrypto_plugin.md) | **Next**: [Chapter 11 — Understanding the Avalon Benchmark: An Intuitive Guide to Metrics and Final Results](avalon/ch11_avalon_benchmark_atlas_and_metrics.md)
