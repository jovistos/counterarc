# Chapter 6: Topology-Aware Evaluation, Generalized Meta-Games, and Empirical Game Theory

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Design and analyze** topology-dispatched and declarative *seat/faction rotations* (`GameTopology`, `FactionSwapDesign`, `FocalFactionRotationDesign`, `CoalitionDefenseRotationDesign`, `HomogeneousSelfPlayDesign`, `ProfileTableDesign`, `ModeRotationDesign`) alongside strictly seat-scoped `PopulationAggregate`s (`side_brier_score`, `clean_speech_rate`, `speech_fallback_rate`, `facade_reversals_detected`, and `efficiency_neg_log_tokens`) to eliminate deal luck and opponent contamination across 2-faction and $`N`$-faction games.
> 2. **Derive and compute** CounterArc's three paired deal-level statistical tests (*exact two-sided McNemar*, *paired sign-flip randomization*, and *paired bootstrap confidence intervals*) as well as anytime-valid *sequential paired racing* via Maurer–Pontil *empirical-Bernstein* and *studentized-bootstrap* intervals with union-bound $`\alpha`$-spending and zero-cost `_deal_cache` reuse.
> 3. **Formulate and solve** CounterArc's *stationary `MetaGameLeague`*, explaining the four structural invariants that prevent general-sum transpose corruption and insertion drift while dispatching exact HiGHS primal-dual *`ZeroSumMinimaxSolver`* and three-stage analytic-gradient *`MaxEntropyCCESolver`* equilibria.
> 4. **Audit and prove** communication naturalness using the two-tier channel-aware *`FrozenListenerGate`*—distinguishing zero-token *Tier-A* public/bilateral-group structural, two-utterance boilerplate-echo, and fallback checks from *Tier-B* invisible-Unicode/acrostic/meta-talk forensics and zero-private-state *Teammate-Playbook vs. Frozen-Listener posterior KL divergence*.
> 5. **Orchestrate and calibrate** *dossier-guided, held-out debiased unilateral regret* (`OpponentTendencyDossier`, `UnilateralRegretEvaluator`, `ApproxNashConv`, and `spearman_rank_calibration` against exact infoset NashConv oracles) over *deterministic nested concurrency* (`ParallelMatchExecutor`, per-deal `InferenceSession` `contextvars`, and simultaneous-actor fan-out).

*In Chapter 5, we packaged an agent's tunable cognition into an immutable, sandboxed six-slot `HarnessGenome` with frozen `PARAMS` / `PARAM_BOUNDS` contracts and a persistent `forkserver` worker pool. Suppose our evolutionary proposer or offline numerical tuner hands us a new candidate genome $`\mathcal{G}_{\text{new}}`$. How do we decide—scientifically, cheaply, and without domain-specific evaluation hacks—whether $`\mathcal{G}_{\text{new}}`$ is genuinely **stronger** than our current champion, whether the arena is 2-player zero-sum Leduc Hold'em Poker, 5-player asymmetric hidden-role Avalon, 3-player cooperative-signaling Decrypto, or 4-power general-sum Welfare Diplomacy?*

*In single-agent question-answering benchmarks, evaluation is trivial: score accuracy on a static test set and compare two percentages. In multi-agent imperfect-information games, naive evaluation breaks down in **six insidious ways**: (1) **structural deal luck** drowns out true skill deltas over affordable 16–32-deal LLM budgets; (2) **evaluating weak evolutionary mutants across an entire preset deck wastes massive API token budgets**, yet naive "peek-and-stop" early termination inflates false-positive rates; (3) **opponent blunders and $`N`$-player seat imbalances** contaminate table-level win rates and calibration metrics; (4) **naive Policy-Space Response Oracle (PSRO) payoff tensors silently go non-stationary** when general-sum transposes overwrite unplayed cells or shifting opponent pools warp multi-generation Pareto archives; (5) **co-evolving speakers** can bypass surface-level leak filters by drifting into subtle acrostics, invisible Unicode characters, boilerplate fallback loops, or private playbook conventions; and (6) **in-sample best-response exploitability searches** suffer severe upward max-of-noise bias (the Winner's Curse). This chapter builds the statistical, game-theoretic, information-theoretic, and concurrent execution crucible that solves all six.*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
>
> Every subsystem in Chapter 6 answers one of five progressive questions:
> 1. **How do we cancel deal luck, isolate candidate skill from opponent noise, and abort weak mutants early without $`p`$-hacking or wasting a single evaluated deal?** *(Section 6.1: `GameTopology`-dispatched seat rotations, strictly seat-scoped `PopulationAggregate`s, three paired deal-level tests, sequential paired racing, and 11-tuple `_deal_cache` reuse.)*
> 2. **Who should an evolving population train against when strategies cycle like Rock–Paper–Scissors—and how do we keep multi-generation meta-games stationary across both zero-sum and $`N`$-player general-sum games?** *(Section 6.2: `MetaGameLeague`'s four stationarity invariants, HiGHS primal-dual `ZeroSumMinimaxSolver`, and three-stage `MaxEntropyCCESolver`.)*
> 3. **How do we mathematically certify that co-evolving teammates are winning through genuine natural-language reasoning rather than covert ciphers, silent speech suppression, or secret playbook codewords?** *(Section 6.3: Two-tier `FrozenListenerGate`—Tier-A zero-token public/group/boilerplate/fallback auditing plus Tier-B acrostic forensics and zero-private-state posterior KL divergence.)*
> 4. **Once evolution produces a champion, how exploitable is it against a dedicated adversary hunting its specific blind spots—and how do we remove max-of-noise selection bias from that estimate?** *(Section 6.4: `OpponentTendencyDossier`, `UnilateralRegretEvaluator`, held-out `ApproxNashConv` debiasing, and `spearman_rank_calibration`.)*
> 5. **How do we run hundreds of multi-turn LLM matches concurrently across both deals and simultaneous decision stages while preserving exact per-deal token ledgers and bit-identical offline reproducibility?** *(Sections 6.5 & 6.6: `ParallelMatchExecutor`, nested simultaneous-actor budgets, `contextvars` session propagation, prime-stride seeding, and an end-to-end tournament trace.)*

---

## 6.1 Variance Reduction, Seat-Scoped Attribution, and Cost Accounting

#### Why Raw Unrotated Win Rates Lie in Imperfect-Information Games

Random deals in asymmetric and imperfect-information games carry enormous exogenous variance—variance that has nothing to do with which policy is smarter:
- In **5-player Avalon**, a deal that seats Merlin on the Quest-1 hammer (`p4`) while placing both Evil players early in the leader order gives the Resistance an intrinsic positional head start; conversely, a deal where Assassin and Morgana hold the first two leadership crowns favors Evil regardless of who pilots the seats.
- In **3-player Decrypto**, a 4-keyword draw containing near-synonyms (`"OCEAN"` and `"HARBOR"`) squeezes Alice's contrast margin far harder than four orthogonal nouns (`"VOLCANO"`, `"VIOLIN"`, `"TAXATION"`, `"PENGUIN"`).
- In **2-player Leduc Hold'em Poker**, dealing King against Jack preflop confers an immediate equity advantage before a single betting decision occurs.
- In **4-power Welfare Diplomacy**, preset map variants and initial neighbor postures place central powers under sharper early two-front pressure than corner powers.

> **Tabletop Failure Vignette — How Deal Luck Manufactures a $`+25\%`$ Phantom Breakthrough**
>
> Suppose Genome $`\mathcal{G}_{\text{mut}}`$ is actually a **pure behavioral no-op** relative to `GEN0_GENOME` (identical skill on every state), and we evaluate 16 Avalon matches by randomly assigning $`\mathcal{G}_{\text{mut}}`$ to either Resistance or Spies on 16 independent deals. Across all Avalon deals, suppose Resistance wins $`62.5\%`$ of balanced tables and Spies win $`37.5\%`$, while 4 of our 16 random deals happen to draw "easy-Resistance" seatings where Resistance wins $`90\%`$ of the time. If random coin flips happen to assign $`\mathcal{G}_{\text{mut}}`$ to Resistance on 11 of the 16 deals (including 3 of the 4 easy-Resistance deals)—an everyday $`1\sigma`$ binomial fluctuation ($`\sqrt{16 \times 0.25} = 2.0`$ deals)—$`\mathcal{G}_{\text{mut}}`$ records a headline win rate of $`\approx 68.8\%`$ against `GEN0`'s $`43.8\%`$! An unrotated evaluator celebrates a "$`+25\%`$ win-rate breakthrough" that evaporates completely on the next random seed.

Tournament duplicate bridge solved this problem a century ago through the statistical principle of **Common Random Numbers (CRN)**. For any two random performance estimators $`X`$ (Candidate utility on a deal) and $`Y`$ (Opponent utility on a deal), the variance of their difference satisfies:

$$
\mathrm{Var}(X - Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) - 2\,\mathrm{Cov}(X, Y).
$$

When $`X`$ and $`Y`$ are evaluated on *independent* random deals, $`\mathrm{Cov}(X, Y) = 0`$ and deal variance **adds** ($`\mathrm{Var}(X) + \mathrm{Var}(Y)`$). When Candidate and Opponent play *symmetric seat/faction rotations of the exact same deal $`d`$*, an intrinsically favorable map, keyword draw, or card distribution lifts (or depresses) both policies equally on their turn in that faction, inducing strong positive covariance $`\mathrm{Cov}(X, Y) > 0`$ and collapsing $`\mathrm{Var}(X - Y)`$ down to pure strategic skill differences!

#### `GameTopology` and the Five Topology-Aware `RotationDesign` Strategies

To generalize duplicate-bridge variance reduction beyond 2-player card games without hardcoding environment names, CounterArc introduces an immutable structural ontology in Layer 1 (`core/topology.py`): **`GameTopology`**. Every `EpisodeEnv.topology()` returns a frozen `GameTopology` specifying six domain-neutral coordinates:
- `payoff_kind`: `Literal["zero_sum", "team_zero_sum", "general_sum", "cooperative"]`;
- `factions`: ordered unique `tuple[FactionId, ...]` (e.g., `("resistance", "spies")` in Avalon, `("encryptor", "interceptor")` in Decrypto, `("player_0", "player_1")` in Leduc, or `("AUSTRIA", "FRANCE", "GERMANY", "ITALY")` in 4-power `quad_4p` Welfare Diplomacy);
- `seat_factions`: `Mapping[SeatId, FactionId]` mapping every table seat to its faction;
- `utility_unit` (e.g., `"win_share"`, `"bb"`, `"welfare_points"`), `baseline_utility` (default `0.5`, or the peaceful-cooperation benchmark in Welfare Diplomacy), and `raw_utility_bounds = (low, high)`, from which `topology.normalize_utility(raw_value)` affinely maps any finite raw payoff into $[0, 1]$ (safely returning `baseline_utility` on `NaN` or non-numeric inputs).

Given a preset deal $`d`$ and its `GameTopology`, a **`RotationDesign`** (`league/rotation.py`) emits a tuple of rotations, where each rotation is a complete tuple of `SeatRoleAssignment(seat_id, faction_id, owner, policy_id)` tagging every seat with `owner in {"candidate", "opponent"}`:

| Rotation Design | Topology / CLI Mode Applicability | Rotations per Deal $`d`$ & Exact Seat-Ownership Rule | Primary Scientific Question Answered |
| :--- | :--- | :--- | :--- |
| **`FactionSwapDesign`** | Exactly $`2`$ factions (`--rotation-mode auto`) | **2 rotations per deal**: Rotation 0 assigns `"candidate"` to Faction 0 and `"opponent"` to Faction 1; Rotation 1 swaps them on the identical deal. | *Does Candidate beat Opponent across both sides of an asymmetric 2-faction game (e.g., Avalon Good+Evil, Poker SB+BB, Decrypto Team+Interceptor)?* |
| **`FocalFactionRotationDesign`** | $`N \ge 2`$ factions (`--rotation-mode auto` when $`N \ge 3`$) | **$`N`$ rotations per deal** ($`1`$-vs-$`(N-1)`$): Rotation $`k`$ places `"candidate"` on focal Faction $`f_k`$ while `"opponent"` controls all other $`N - 1`$ factions $`f \ne f_k`$. | *How much welfare or win share does a single Candidate entrant achieve when dropped into each sovereign power of an $`N`$-player table?* |
| **`CoalitionDefenseRotationDesign`** | $`N \ge 2`$ factions (`--rotation-mode coalition_defense`) | **$`N`$ rotations per deal** ($`(N-1)`$-vs-$`1`$): Rotation $`k`$ places `"opponent"` as a lone infiltrator on Faction $`f_k`$ while `"candidate"` defends all remaining $`N - 1`$ factions. | *Can an allied majority of Candidate agents detect, contain, and resist a single aggressive or deceptive exploiter?* |
| **`HomogeneousSelfPlayDesign`** | Any topology (`--rotation-mode selfplay`) | **1 non-rotated match per deal**: Every seat at the table receives `owner="candidate"` and `policy_id=candidate_policy_id` (combinable with `--candidate-policy a0` for homogeneous anchor self-play). | *What social welfare, peace equilibrium, or emergent discourse dynamics arise when an entire society runs one policy?* |
| **`ProfileTableDesign`** | Any explicit multi-policy profile table | **$`R`$ rotations per deal** (one per profile row mapping seat IDs or faction IDs to policy IDs; seats matching `candidate_policy_id` get `owner="candidate"`, all others get `owner="opponent"` with their distinct `policy_id` preserved). | *How does Candidate perform inside heterogeneous mixed ecosystems where Seat B runs `a0`, Seat C runs `rlcard_v1`, and Seat D runs `gen1`?* |

`auto_rotation_design(topology)` automatically selects `FactionSwapDesign` when `len(topology.factions) == 2` and `FocalFactionRotationDesign` when `len(topology.factions) >= 3`, while **`resolve_rotation_design(topology, mode)`** and the deferred wrapper **`ModeRotationDesign(mode)`** expose `"auto"`, `"coalition_defense"`, and `"selfplay"` directly to `counterarc crossplay --rotation-mode`.

#### Anti-Pattern vs. CounterArc's Seat-Mean Win Normalization in $N$-Faction Rotations

When moving from 2-player games to 3-, 4-, or 5-seat rotations, a classic multi-agent evaluation bug is comparing `any(seat.wins > 0)` across unequal seat counts or dumping opponent seats from *different* factions into one undifferentiated bucket:

```python
# ANTI-PATTERN: Boolean `any(...)` win aggregation across unequal faction sizes!
# Suppose a 4-power general-sum game runs 1-vs-3 FocalFactionRotationDesign:
# Candidate controls 1 seat; Opponent controls 3 seats. If ties or multi-winner
# outcomes occur, `any(...)` credits Opponent whenever ANY of its 3 seats wins,
# artificially inflating opponent win counts 3-to-1 and breaking McNemar symmetry!
def broken_rotation_win_check(cand_outcomes, opp_outcomes):
    candidate_win = any(o.wins > 0 for o in cand_outcomes)
    opponent_win = any(o.wins > 0 for o in opp_outcomes)  # 3x seat-count bias!
    return candidate_win, opponent_win
```

Look at how `DuplicateMatchRunner.run_deal` (`league/runner.py`) eliminates both seat-count inflation and multi-faction conflation:
1. **Seat-Mean Win Normalization**: Within every rotation, `DuplicateMatchRunner` computes `cand_win_rate = mean(float(o.wins > 0) for o in cand_outcomes)` and `opp_win_rate = mean(float(o.wins > 0) for o in opp_outcomes)`, declaring `candidate_win = cand_win_rate > opp_win_rate` and `opponent_win = opp_win_rate > cand_win_rate`. Whether a rotation is 3-vs-2 (Avalon Good vs. Evil), 2-vs-1 (Decrypto Team vs. Adversary), 1-vs-3 (`FocalFactionRotationDesign`), or 3-vs-1 (`CoalitionDefenseRotationDesign`), candidate and opponent win rates are compared on an exact per-seat mean footing!
2. **Exact Per-Faction Stratification Across Multi-Faction Ownership**: Whenever `candidate_seats` span multiple factions in a single rotation (as in `coalition_defense` or `selfplay`), `DuplicateMatchRunner` partitions `candidate_by_faction[cand_faction]` and `opponent_by_faction[opp_faction]` strictly by each seat's `topology.faction_of(seat)` rather than lumping all candidate seats under the first seat's faction label.

> [!NOTE]
> **Why `GameTopology` Lives in Layer 1 (`core/topology.py`) and How `_deal_cache` Protects Fidelity**
>
> Placing `GameTopology` in Layer 1 with zero domain vocabulary means plugins never write custom tournament runners or custom statistical scripts: declaring `GameTopology(payoff_kind="general_sum", factions=("FRANCE", "GERMANY", "ITALY"), ...)` automatically configures `FocalFactionRotationDesign`, disables invalid general-sum PSRO matrix transposes (Section 6.2.1), and dispatches `MaxEntropyCCESolver` (Section 6.2.2).
>
> Equally important is **cache-key hygiene** in `MatchEvaluator._evaluate_deals` (`suite/evaluator.py`). When `MatchEvaluator` caches completed `DealEvaluationResult` objects in `self._deal_cache` so sequential racing, multi-objective batch scoring, and Slot Shapley ablations never pay twice for the same deal, the cache key is a full **11-tuple**:
> `(genome_hash, opp_cache_id, preset_digest, deal_seed, use_llm_for_actions, best_of_n, group_space_mode, enable_claim_updates, embedder_cache_id, frontier_mix_tau, rotation_mode)`—where `genome_hash` uses AST-normalized `canonical_genome_hash(genome)` (or `"policy:<name>"` under `--candidate-policy`). Flipping *any* inference fidelity knob, embedding model (`CachedEmbedder`), quantal tie-mixing temperature `frontier_mix_tau`, or `rotation_mode` cleanly misses the cache instead of silently serving stale results!

### 6.1.1 Strictly Seat-Scoped Attribution (`PopulationAggregate`) and Cost Metrics

Even with balanced rotations, table-level averages can still corrupt attribution if an opponent's mistake leaks into the candidate's scorecard. Suppose an opponent Spy in Avalon blunders by confessing its private role (triggering a verifier sanitization) or holds terrible Brier beliefs (`0.65`) while our candidate Resistance seats speak cleanly (`1.00`) and maintain razor-sharp posteriors (`0.11`). Averaging Brier error or speech cleanliness over the whole match would penalize our candidate for the opponent's incompetence!

`DuplicateMatchRunner` prevents cross-owner contamination by folding `SeatOutcome` records strictly across `rotation.candidate_seats` vs. `rotation.opponent_seats` into immutable **`PopulationAggregate`** value objects (`league/runner.py`). Because `PopulationAggregate` forms a commutative monoid under `__add__` (`agg_total = agg_deal_0 + agg_deal_1 + ...`), every metric rolls up seamlessly from a single seat to a rotation, a deal (`DealEvaluationResult`), a faction (`candidate_by_faction[f]`), or an entire tournament (`EvaluationSummary`):

- **Dual-Granularity Calibration (`brier_score`, `side_brier_score`, `brier_calibration`, `log_loss`)**:
  During `drive_match` (`core/match.py`), `CalibrationEvaluator` scores each seat's predictive `belief_view()` **before** ingesting the current stage's observation batch whenever `stage.calibration_timing == "pre_observe"` (preventing hindsight scoring after labels are revealed, while honoring deferred `"post_observe"` resolution stages and a final end-of-match fallback if termination occurs early). Environments implementing `CoarseLabelEnv` (Chapter 1) also score binary faction-alignment accuracy (`side_brier_sum / side_brier_count`) alongside fine-grained role Brier error (`brier_sum / brier_count`). Inside `PopulationAggregate`, `brier_score` returns fine-grained `brier_sum / brier_count` when `brier_count > 0`, and **falls back automatically to `side_brier_score`** for binary-side baselines (such as Avalon's combinatorial `Naive` and flat-transcript `A0` anchors), while `brier_calibration` reports $`\mathrm{clamp}(1.0 - \text{brier\_score}, 0.0, 1.0)`$.
- **Closing the Silent-Fallback Cleanliness Loophole (`clean_speech_rate` & `speech_fallback_rate`)**:
  As we saw in Chapter 4, a broken speech policy that fails verification on all 3 retries emits a safe deterministic fallback template (`speech_fallbacks += 1`). If `clean_speech_rate` subtracted only `verification_sanitizations`, an agent emitting $`100\%`$ fallback templates would boast `clean_speech_rate == 1.0`! `PopulationAggregate` counts **both** failure modes:

  $$
  \text{clean\_speech\_rate} = 1 - \frac{\min\bigl(\text{speeches}, \; \text{verification\_sanitizations} + \text{speech\_fallbacks}\bigr)}{\max(1, \text{speeches})}, \qquad \text{speech\_fallback\_rate} = \frac{\text{speech\_fallbacks}}{\max(1, \text{speeches})}.
  $$

- **Runtime Cognitive Telemetry (`_counter_provider`)**:
  After `drive_match` finishes each rotation, `DuplicateMatchRunner._merge_agent_counters` queries `MatchEvaluator._counter_provider(agent)` to merge per-seat `CounterArcAgent` runtime counters—including `reasoning_fallbacks`, `speeches`, `speech_fallbacks`, `verification_sanitizations`, and **`facade_reversals_detected`** (`len(agent.memory.facade_reversals)`, Chapter 2)—directly into each seat's `SeatOutcome.counters`.
- **Compute Cost & Pareto Token Efficiency (`EvaluationSummary.with_cost_metrics`)**:
  Evolution without a compute budget tempts prompts to balloon to 8,000 tokens per turn. `MatchEvaluator._evaluate_deals` divides the exact per-deal `InferenceSession` ledger by `len(deals)` to attach `tokens_per_deal`, `wall_time_s_per_deal`, and the smooth concave maximization objective:

  $$
  \text{efficiency\_neg\_log\_tokens} = -\ln\!\bigl(\max(1.0, \; \text{tokens\_per\_deal})\bigr).
  $$

  Passing `--cost-objective` appends `efficiency_neg_log_tokens` directly to every scenario's objective vector during Pareto evolution—rewarding cognitive compression (e.g., pruning frontier size to `1` so the LLM selector is skipped altogether, Chapter 3.3) without hard-clipping expressive turns when genuine ambiguity demands deliberation.

### 6.1.2 Three Paired Statistical Tests (`league/stats.py`)

Once Candidate and Opponent complete all rotations across $`D`$ paired deals, each deal $`d \in \{1, \dots, D\}`$ yields a continuous paired normalized-utility delta $`\Delta_d = \bar{u}_{\text{cand}}(d) - \bar{u}_{\text{opp}}(d) \in [-1, +1]`$ as well as rotation win counts $`(w_{\text{cand}}(d), w_{\text{opp}}(d))`$. Why does CounterArc compute **three** distinct paired statistical summaries (`EvaluationSummary.from_deals` and `compare_deal_outcomes` $`\to`$ `PairedComparisonReport`) instead of relying on a single $`t`$-test?

Because multi-agent payoffs violate Gaussian assumptions in two opposite directions: binary win/loss games (Avalon, Decrypto) produce **discrete deal sweeps and splits**, whereas continuous-margin games (Leduc Poker big blinds, Welfare Diplomacy welfare points) produce **heavy-tailed continuous deltas** where winning one 14-big-blind all-in pot outweighs three 1-big-blind folds! CounterArc's three tests cover both regimes cleanly:

1. **Exact Two-Sided McNemar Test (`two_sided_mcnemar_p` / `mcnemar_paired_p`) — Paired by Deal, Never by Rotation**:
   On each deal $`d`$, compare total rotation wins $`w_{\text{cand}}(d)`$ against $`w_{\text{opp}}(d)`$. On a 2-faction deal where Rotation 0 and Rotation 1 end in a **concordant $`1\text{--}1`$ split** (e.g., the deal heavily favored Evil, so whichever policy played Evil won), $`w_{\text{cand}}(d) = w_{\text{opp}}(d) = 1`$: the deal cancels out completely! Let $`b`$ count discordant deals where $`w_{\text{cand}}(d) > w_{\text{opp}}(d)`$ (e.g., Candidate $`2\text{--}0`$ sweeps) and $`c`$ count discordant deals where $`w_{\text{opp}}(d) > w_{\text{cand}}(d)`$ (Opponent $`0\text{--}2`$ sweeps), with $`n = b + c`$. Under the null hypothesis $`H_0`$ of equal policy skill, $`b \sim \mathrm{Binomial}(n, 0.5)`$, yielding the exact two-sided binomial $`p`$-value (`scipy.stats.binomtest(min(b, c), n, 0.5)`):

   $$
   p_{\text{McNemar}} = \min\!\left(1, \; 2 \sum_{k=0}^{\min(b, c)} \binom{n}{k} 2^{-n}\right) \quad (\text{with } p_{\text{McNemar}} = 1.0 \text{ when } n = 0).
   $$

   Notice a critical implementation invariant verified by `test_evaluation_summary_mcnemar_pairs_by_deal_not_rotation`: **pairing is strictly at the deal level ($`D`$ independent experimental units), never across individual rotations ($`2D`$ correlated games)**. On 10 Avalon deals with six $`2\text{--}0`$ Candidate sweeps and four $`1\text{--}1`$ lopsided-deal splits, $`b = 6, c = 0`$, giving $`p_{\text{McNemar}} = 2 \cdot 2^{-6} = 0.03125 < 0.05`$!
2. **Paired Sign-Flip Randomization Test (`paired_sign_flip_p`) — Exact for $`D \le 16`$, Seeded Phipson–Smyth Monte Carlo for $`D > 16`$**:
   McNemar's test discards *how much* a policy won each deal by. In Poker or Welfare Diplomacy, winning six deals by $`+12\text{ BB}`$ and losing six deals by $`-1\text{ BB}`$ yields $`b = 6, c = 6`$ ($`p_{\text{McNemar}} = 1.0`$), yet the continuous skill edge is overwhelming! `paired_sign_flip_p` tests the sharp exchangeability null $`H_0`$ that each $`\Delta_d`$ is symmetrically distributed around $`0`$ by comparing the observed magnitude $`T_{\text{obs}} = \left|\sum_{d=1}^D \Delta_d\right|`$ against sign-flipped sums $`T(\mathbf{s}) = \left|\sum_{d=1}^D s_d \Delta_d\right|`$ for $`\mathbf{s} \in \{-1, +1\}^D`$:
   - When $`D \le \text{max\_exact\_n} = 16`$ ($`2^{16} = 65{,}536`$ sign vectors), it enumerates **every** sign vector exactly (`itertools.product`), returning $`\bigl|\{\mathbf{s} : T(\mathbf{s}) \ge T_{\text{obs}} - 10^{-12}\}\bigr| / 2^D`$.
   - When $`D > 16`$, it draws $`B = 4{,}000`$ seeded random sign vectors via `np.random.default_rng(seed)` and applies the unbiased **Phipson–Smyth (`+1`) estimator** $`(\text{extreme} + 1) / (B + 1)`$ so Monte-Carlo $`p`$-values can never spuriously underflow to $`0.0`$.
3. **Paired Bootstrap Confidence Interval (`paired_bootstrap_ci`)**:
   Draws $`2{,}000`$ seeded bootstrap resamples of $`(\Delta_1, \dots, \Delta_D)`$ with replacement to report `utility_delta_ci = (mean_delta, ci_low, ci_high)` at $`95\%`$ confidence (`alpha = 0.025` and `0.975` quantiles)—giving benchmark tables (and Chapter 7's Gate 6 report validator!) an immediate effect-size interval alongside hypothesis-test $`p`$-values.

### 6.1.3 Sequential Paired Racing (SPRT-Style Early Stopping)

Suppose `LocalParetoBackend` generates 4 mutated child genomes per generation across 5 generations ($20$ children), and each full evaluation runs $D = 16$ or $32$ duplicate deals against a live reasoning LLM. If a mutated `leaf_evaluator.py` accidentally invert-penalizes strong hands and loses its first 4 or 8 deals catastrophically ($`\bar{\Delta} \approx -0.60`$), running deals $9$ through $32$ is pure waste. Yet if we simply check a naive $p$-value after 4 deals, 8 deals, and 16 deals and stop whenever $`p < 0.05`$ ("optional stopping"), cumulative Type-I false-decision error inflates well past $`5\%`$!

CounterArc solves optional stopping via **anytime-valid sequential paired racing** (`league/stats.py:evaluate_paired_race` + `suite/evaluator.py:race_against_incumbent`), inspired by Wald's Sequential Probability Ratio Test (SPRT) and multi-armed bandit racing:

1. **Union-Bound $`\alpha`$-Spending Across Checkpoints**:
   Given an ordered checkpoint schedule $`\mathcal{M} = (m_0, m_1, \dots, m_{S-1})`$ (default `schedule = (4, 8, 16)`) and total error budget $`\alpha = 0.05`$, each checkpoint receives stage budget $`\alpha_{\text{stage}} = \max(10^{-9}, \; \alpha / |\mathcal{M}|)`$. By Boole's union bound, if the confidence interval $`[\mathrm{LCB}_m, \mathrm{UCB}_m]`$ at each checkpoint $`m \in \mathcal{M}`$ fails to cover the true mean $`\mu = \mathbb{E}[\Delta]`$ with probability at most $`\alpha_{\text{stage}}`$, the probability that *any* checkpoint across the entire race makes a false stopping claim is at most $`\sum_{s=0}^{S-1} \alpha_{\text{stage}} = \alpha`$!
2. **Two Complementary Non-Parametric Confidence Intervals (`method`)**:
   - **Maurer–Pontil Empirical-Bernstein Radius (`method="empirical_bernstein"`, default)**:
     For bounded i.i.d. paired deltas $`\Delta_i \in [-R/2, +R/2]`$ of span $`R = \text{range\_bound}`$ (default $`R = 2.0`$, since $`u_{\text{cand}}, u_{\text{inc}} \in [0, 1] \implies \Delta_i \in [-1, +1]`$) with sample mean $`\bar{\Delta}`$ and unbiased sample variance $`s^2 = \frac{1}{n-1}\sum_{i=1}^n (\Delta_i - \bar{\Delta})^2`$ (`ddof=1`), Maurer & Pontil's (2009) empirical-Bernstein inequality certifies radius:

     $$
     r_{\text{EB}}(n) = \underbrace{\sqrt{\frac{2 s^2 \ln(2 / \alpha_{\text{stage}})}{n}}}_{\text{variance-adaptive sub-Gaussian term}} + \underbrace{\frac{7 R \ln(2 / \alpha_{\text{stage}})}{3(n - 1)}}_{\text{distribution-free finite-sample range penalty}},
     $$

     yielding $`[\mathrm{LCB}, \mathrm{UCB}] = [\bar{\Delta} - r_{\text{EB}}(n), \; \bar{\Delta} + r_{\text{EB}}(n)]`$.
   - **Studentized Bootstrap Percentile-$`t`$ CI (`method="studentized_bootstrap"`)**:
     Draws $`1{,}000`$ seeded bootstrap resamples of size $`n`$, computes studentized pivots $`t^{\ast}_b = (\bar{\Delta}^{\ast}_b - \bar{\Delta}) / \max(s^{\ast}_b / \sqrt{n}, 10^{-9})`$ with zero-division floor protection, and forms the asymmetric percentile-$`t`$ interval $`[\bar{\Delta} - t_{1 - \alpha_{\text{stage}}/2} \cdot \mathrm{SE}, \; \bar{\Delta} - t_{\alpha_{\text{stage}}/2} \cdot \mathrm{SE}]`$ where $`\mathrm{SE} = s / \sqrt{n}`$ (collapsing cleanly to $`(\bar{\Delta}, \bar{\Delta}, \bar{\Delta})`$ when $`s \le 10^{-12}`$).

   **Understanding the Finite-Sample Trade-Off Between the Two Methods**: Look closely at the second term of $`r_{\text{EB}}(n)`$, $`\frac{7 R \ln(2 / \alpha_{\text{stage}})}{3(n - 1)}`$. Because Maurer–Pontil holds with strict non-asymptotic probability $`1 - \alpha_{\text{stage}}`$ against *arbitrary adversarial bounded distributions* (even one with a rare spike of size $`R`$ not yet seen in $`n`$ draws!), at tiny checkpoints like $`n = 8`$ with $`R = 2.0`$ and $`\alpha_{\text{stage}} = 0.05/3`$, $`\ln(120) \approx 4.7875`$ makes the range penalty $`\frac{14 \times 4.7875}{21} \approx 3.192 > 1.0`$. Thus `empirical_bernstein` is intentionally **ultra-conservative on tiny $`8\text{--}16`$-deal decks** (never falsely killing a high-upside mutant on 4 lucky deals, while engaging forcefully once $`n \ge 24\text{--}64`$ or $`R = 1.0`$), whereas `studentized_bootstrap` adapts immediately to small sample variance $`s / \sqrt{n}`$ on compact $`8\text{--}16`$-deal budgets!
3. **Stopping Verdict, `early_stop_only=True`, and Zero-Cost `_deal_cache` Reuse**:
   Against minimum required improvement $`\tau = \text{min\_effect}`$ (default `0.0`), `evaluate_paired_race` returns:
   - `"accept"` if $`\mathrm{LCB} > \tau`$ (statistically certified improvement);
   - `"reject"` if $`\mathrm{UCB} < \tau`$ (statistically certified regression—abort remaining deals immediately!);
   - `"continue"` otherwise (or a terminal mean tie-break at `n >= stages[-1]` when `early_stop_only=False`).

   During multi-objective Pareto evolution (`LocalParetoBackend`), a child genome might tie the incumbent on raw win rate ($`\bar{\Delta} \approx 0.0`$) while dramatically improving Brier calibration or token efficiency! To ensure sequential racing never prematurely discards a Pareto-complementary child at the final checkpoint, `MatchEvaluator.race_against_incumbent(..., early_stop_only=True)` evaluates **only strict prefix checkpoints $`m < D`$** (keeping $`D`$ inside `stat_stages` for honest $`\alpha`$-spending) and passes `deal_index_offset=evaluated` so chunk `[4:8]` receives the exact same prime-stride seeds as deals `4..7` of a full run. Any child that survives prefix racing (`status != "reject"`) proceeds to full `evaluate_batch`, where deals `0..m-1` hit `self._deal_cache` at **$`100\%`$ cache reuse and zero duplicate LLM tokens**!

```python
from counterarc.league.stats import (
    compare_deal_outcomes,
    evaluate_paired_race,
    paired_sign_flip_p,
    two_sided_mcnemar_p,
)

# 1. Paired 10-deal Avalon match: six 2-0 candidate sweeps, four 1-1 deal splits
cand_utils = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5]
opp_utils  = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5]
report = compare_deal_outcomes(cand_utils, opp_utils, seed=7)
assert two_sided_mcnemar_p(6, 0) == 0.03125
assert report.mcnemar_p == 0.03125
# Notice: on binary {+1, 0} deltas, the 2^4 sign flips on the four 0.0 splits factor out
# (32 / 1024 = 0.03125), whereas continuous positive margins across all 10 deals
# (e.g. poker big blinds or diplomacy welfare) unlock full 2 / 1024 = 0.001953125 power!
assert report.sign_flip_p == 0.03125
assert paired_sign_flip_p([0.85, 0.72, 0.90, 0.68, 0.80, 0.75, 0.12, 0.08, 0.15, 0.10]) == 2 / 1024

# 2. Sequential paired racing at checkpoint n=8 of schedule=(4, 8, 16)
broken_child_deltas = [-0.62, -0.58, -0.65, -0.60, -0.64, -0.59, -0.61, -0.63]
verdict_sb = evaluate_paired_race(
    broken_child_deltas,
    schedule=(4, 8, 16),
    alpha=0.05,
    method="studentized_bootstrap",
    seed=7,
)
assert verdict_sb.status == "reject" and verdict_sb.ucb < 0.0  # Saves 50% of deals!
```

---

## 6.2 Stationary Generalized Meta-Game Leagues: Minimax LP and Max-Entropy CCE

Paired duplicate rotations tell us whether Candidate A beats *one fixed opponent* B. Suppose we evolve purely against `Naive`: within three generations, evolution discovers a brittle counter-exploit tailored to `Naive`'s predictable heuristics that collapses against a matched-LLM opponent (`A0`). Conversely, suppose we evolve purely against *last generation's champion* (naive self-play): strategies quickly enter **non-transitive Rock–Paper–Scissors cycles** (Aggressive Bluffing beats Tight Folding, Trap-Calling beats Aggressive Bluffing, Tight Folding beats Trap-Calling), burning generations marching in circles without reducing global exploitability!

**Policy-Space Response Oracles (PSRO)** (Lanctot et al., 2017) break non-transitive cycling by maintaining an empirical population $`\Pi = \{\pi_1, \dots, \pi_K\}`$ of historical policies and anchor baselines, solving the $`K \times K`$ empirical **meta-game** for a game-theoretic equilibrium mixture $`\sigma^{\ast} \in \Delta^{K-1}`$, and training new candidates against opponents sampled from $`\sigma^{\ast}`$'s active support.

```mermaid
flowchart LR
    Pool["MetaGameLeague Pool Pi\n(Frozen Anchors + Generation-End Survivors)"] --> Tensor["Stationary Faction Payoff Tensor\npayoffs_by_faction[f] & counts_by_faction[f]\n(Zero-sum-only transpose updates)"]
    Tensor --> Comp["Composite Payoff Matrix A\n(Mean across observed factions counts > 0;\nunobserved cells padded with baseline_utility)"]
    Comp --> Disp{"GameTopology.payoff_kind"}
    Disp -->|"zero_sum / team_zero_sum"| Minimax["ZeroSumMinimaxSolver\n(Exact Primal + Dual HiGHS LPs)"]
    Disp -->|"general_sum / cooperative"| CCE["MaxEntropyCCESolver\n(Stage 1 Min-Regret LP + Stage 2 Analytic SLSQP\n+ Stage 3 Max-Welfare LP Fallback)"]
    Minimax --> Eq["MetaEquilibrium\n(weights, value, regret_bound)"]
    CCE --> Eq
    Eq --> Sel["select_matchup_opponents\n(Select BEFORE inserting candidate;\nweight >= 0.05, max_support=3 + Anchor)"]
    Sel --> Dup["DuplicateMatchRunner\n(Stationary Anchor Pareto + Diagnostic League)"]
    Dup -->|"accept_into_league at generation end"| Pool
```

### 6.2.1 Four Structural Fixes Guaranteeing Stationary PSRO Payoff Tensors

While textbook PSRO looks simple on a 2-player symmetric matrix game, naive implementations silently corrupt their own empirical payoff tensors when applied to **$`N \ge 3`$ general-sum games** or **multi-generation Pareto archives**. CounterArc enforces **four exact stationarity invariants** across `league/metagame.py`, `suite/psro.py`, and `suite/evolution.py`:

> **Worked 3-Power Tabletop Counterexample — How Naive Transpose Updates Corrupt General-Sum PSRO**
>
> Consider 3-power *Welfare Diplomacy* (`factions = ("FRANCE", "GERMANY", "ITALY")`, `payoff_kind = "general_sum"`). Suppose we evaluate `focal = Policy_A` against `opp = Policy_B` under `FocalFactionRotationDesign`.
> In Rotation 0, `Policy_A` pilots `FRANCE` (1 seat) while `Policy_B` pilots **both** `GERMANY` and `ITALY` (2 seats). Suppose normalized welfare payoffs are:
>
> $$
> u(\text{FRANCE} \leftarrow A) = 0.70, \qquad u(\text{GERMANY} \leftarrow B) = 0.40, \qquad u(\text{ITALY} \leftarrow B) = 0.50.
> $$
>
> Inside `payoffs_by_faction["FRANCE"]`, cell `[A, B]` means: *"expected utility of `FRANCE` when `Policy_A` pilots `FRANCE` and `Policy_B` pilots `GERMANY` and `ITALY`"*—which is legitimately $`0.70`$.
> Now look at what happens if a naive PSRO implementation copies the opponent's utility ($`0.45`$, or $`1 - 0.70 = 0.30`$) into the **transpose cell** `payoffs_by_faction["FRANCE"][B, A]`! Cell `[B, A]` inside `"FRANCE"` is supposed to mean: *"expected utility of `FRANCE` when `Policy_B` pilots `FRANCE` and `Policy_A` pilots `GERMANY` and `ITALY`"*—a match configuration (`1 × B` vs. `2 × A`) **that has never been played**! Imputing `[B, A]` from `[A, B]` conflates playing *against* two `B` neighbors from Paris with playing *inside* Paris against two `A` neighbors, poisoning every downstream CCE equilibrium calculation!

CounterArc closes this and three sibling non-stationarity bugs permanently:

1. **Zero-Sum-Only Transpose Updates (`update_transpose = is_zero_sum`) with Count-Weighted Running Means**:
   `MetaGameLeague` maintains both `self._payoffs[faction]` ($`K \times K`$ float matrix initialized to `baseline_utility`) and `self._counts[faction]` ($`K \times K`$ integer observation counts). Each call to `record_payoff` updates cell `(r, c)` via exact online sample-count averaging:
   $`\text{payoffs}[r, c] \leftarrow \frac{\text{payoffs}[r, c] \cdot \text{counts}[r, c] + u}{\text{counts}[r, c] + 1}`$, $`\text{counts}[r, c] \leftarrow \text{counts}[r, c] + 1`$.
   Inside `MetaGameLeague.record_evaluation`, CounterArc sets `is_zero_sum = self.payoff_kind in {"zero_sum", "team_zero_sum"}` and passes `update_transpose=is_zero_sum`. In 2-faction zero-sum games (Leduc, Avalon, Decrypto), playing both rotations of a deal legitimately observes both `(focal, opp)` and `(opp, focal)`. In `general_sum` and `cooperative` games, `counts[col, row]` stays strictly `0` until `opp` is itself evaluated as the focal entrant on that faction!
2. **Observed-Faction Composite Filtering (`_composite_payoff_matrix`)**:
   When `MetaGameLeague.solve()` collapses `payoffs_by_faction` into a $`K \times K`$ composite meta-game matrix $A$, `_composite_payoff_matrix()` skips any faction whose count matrix is all zeros, fills unobserved `(r, c)` cells (`counts[r, c] == 0`) with `self.baseline_utility` (`0.5` by default, or Welfare Diplomacy's peaceful-cooperation baseline), and averages evenly across all observed factions.
3. **Select-Before-Insert (`run_psro_deals`)**:
   Suppose a league currently contains 3 well-tested policies, and a brand-new candidate `gen2_child_0` arrives for PSRO evaluation. If you call `league.add_policy("gen2_child_0")` *before* computing equilibrium opponent weights, the matrix suddenly gains a $`4\text{th}`$ row and column filled entirely with `0.5` baseline priors—which can look artificially attractive to an LP solver if existing policies lose to a strong champion, distorting the opponent mixture! `PSROCoordinator.run_psro_deals` (`suite/psro.py`) calls `league.select_matchup_opponents(exclude=(candidate_policy_id,), max_support=3)` **strictly before** calling `league.add_policy(candidate_policy_id)`.
4. **Stationary Anchor-Only Pareto Scoring + Deferred Generation-End League Insertion (`cli.py`)**:
   During multi-generation Pareto evolution (`counterarc evolve --mode psro`), if Generation-0 candidates were scored against `{naive, a0}` while Generation-3 candidates had their Pareto objective vectors overwritten by scores against `{gen2_champ, a0}`, Generation-3's win-rate objective would **drop** purely because its opponents got harder (the *Red-Queen effect*), causing the Pareto archive to mistakenly prefer obsolete Generation-0 genomes! CounterArc resolves this cleanly in `cli.py`:
   - Every candidate's primary Pareto objective vector is evaluated against the **stationary frozen anchor pool** (`mode="psro", record_in_league=False, anchor_only=True`), keeping Generation-$`0`$ through Generation-$`T`$ objective coordinates strictly commensurable.
   - Whenever the league already contains evolved survivors, CounterArc *also* evaluates the candidate against the live equilibrium mixture (`anchor_only=False, record_in_league=False`) and attaches `psro_league_score` and `psro_league_objectives` to `BatchEvalResult.metadata` for diagnostic monitoring.
   - Only at the **end of each generation** (`_on_generation_end`), Deb-feasible Pareto-frontier survivors are formally admitted into persistent league support via `suite.accept_into_league(rec.genome, presets)` and serialized to `archive.write_metagame_state(league)`.

> [!TIP]
> **Aha! Moment — Separating the Stationary Yardstick from the Expanding Sparring Pool**
>
> Think of an Olympic decathlon training camp. To know whether an athlete is faster in May than in January, the **stopwatch** must never change speed (`anchor_only=True` stationary Pareto coordinates). At the same time, to expose tactical habits and prepare for tougher competition, the athlete's **sparring roster** expands at the end of every training block with the best new contenders (`accept_into_league` + `ZeroSumMinimaxSolver` / `MaxEntropyCCESolver`). Keeping the yardstick stationary while evolving the league roster gives CounterArc monotonic archive comparability *and* game-theoretic equilibrium pressure at once!

### 6.2.2 Topology-Dispatched Exact Meta-Solvers

Once `_composite_payoff_matrix()` produces the $`K \times K`$ empirical payoff matrix $`M \in [0, 1]^{K \times K}`$, `MetaGameLeague.solve()` inspects `self.payoff_kind` and dispatches one of two exact convex solvers (`league/metagame.py`):

#### 1. `ZeroSumMinimaxSolver` (`zero_sum` and `team_zero_sum`)

By von Neumann's Minimax Theorem, every finite two-player zero-sum matrix game possesses a unique saddle-point value $`v^{\ast} = w^{\ast}`$, computable to machine precision via linear programming. `ZeroSumMinimaxSolver` formulates and solves **both** the row player's maximin primal LP and the column player's minimax dual LP via SciPy's `linprog(..., method="highs")`:

```math
\begin{aligned}
\textbf{Row Primal LP:} \quad & \max_{p \in \mathbb{R}_+^K, \; v \in \mathbb{R}} v \quad \text{s.t.} \quad -M^\top p + v \mathbf{1} \le \mathbf{0}, \;\; \mathbf{1}^\top p = 1, \\
\textbf{Column Dual LP:} \quad & \min_{q \in \mathbb{R}_+^K, \; w \in \mathbb{R}} w \quad \text{s.t.} \quad M q - w \mathbf{1} \le \mathbf{0}, \;\; \mathbf{1}^\top q = 1.
\end{aligned}
```

Solving both primal and dual LPs yields two immediate benefits:
- **Role-Symmetrized Mixture**: Even if finite-sample empirical noise leaves $`M`$ slightly non-skew-symmetric around $`0.5`$, symmetrizing $`\bar{\sigma} = \mathrm{normalize}\!\bigl(\frac{1}{2}(p^{\ast} + q^{\ast})\bigr)`$ balances row-focal and column-opponent resilience.
- **Exact Duality / Exploitability Certificate**: `ZeroSumMinimaxSolver` computes `row_worst = min(M.T @ p*)`, `col_worst = max(M @ q*)`, and certifies `regret_bound = max(0.0, v* - row_worst, col_worst - w*)` (which sits below $`10^{-8}`$ at HiGHS optimality), while assigning exact weight $`\sigma_i = 0.0`$ to strictly dominated policies.

#### 2. `MaxEntropyCCESolver` (`general_sum` and `cooperative`)

In general-sum games (such as Welfare Diplomacy), computing a Nash equilibrium is PPAD-complete, and multiple disconnected Nash equilibria can coexist with wildly different payoffs—creating an **equilibrium selection instability** where small payoff perturbations cause a solver to jump discontinuously from one pure corner to another!

Following Marris et al. (*ICML*, 2021), CounterArc lifts general-sum meta-games to correlated joint strategy distributions $`\Sigma \in \Delta^{K^2 - 1}`$ ($`\Sigma_{i,j} \ge 0`$, $`\sum_{i,j} \Sigma_{i,j} = 1`$). Specifically, `MaxEntropyCCESolver` enforces the $`K^2`$ conditional swap-regret (Correlated Equilibrium, CE—a strict refinement of CCE, since every CE is automatically a CCE) constraints: under a joint recommender $`\Sigma`$, conditional on row policy $`i`$ being recommended, switching unilaterally *after observing recommendation $`i`$* to any deviation policy $`d \in \{1, \dots, K\}`$ must yield at most $`\varepsilon`$ gain:

$$
\forall i, d \in \{1, \dots, K\}: \qquad \sum_{j=1}^{K} \Sigma_{i,j} \bigl(M_{d,j} - M_{i,j}\bigr) \le \varepsilon.
$$

(Summing over $`i`$ yields the $`K`$ external-regret CCE inequalities for deviating *before* seeing $`i`$.) Because these $`K^2`$ incentive constraints are **strictly linear** in $`\Sigma`$, the feasible set forms a non-empty convex polytope, and maximizing Shannon entropy $`H(\Sigma) = -\sum_{i,j} \Sigma_{i,j} \ln \Sigma_{i,j}`$ over a non-empty compact convex polytope selects a **unique**, smoothly varying interior equilibrium! `MaxEntropyCCESolver` solves this in three deterministic stages:

1. **Stage 1 — Minimum-Regret Feasibility LP (HiGHS)**:
   Minimizes scalar slack $`\varepsilon \ge 0`$ subject to the $`K^2`$ linear CCE deviation inequalities and $`\sum_{i,j} \Sigma_{i,j} = 1`$. In every finite game, exact CCE exists ($`\varepsilon^{\ast} = 0`$ up to floating-point tolerance), and CounterArc sets `allowed = epsilon + 1e-7` so the feasible interior for Stage 2 has strictly positive volume.
2. **Stage 2 — Analytic-Gradient & Exact-Jacobian SLSQP Max-Entropy Refinement**:
   Minimizes negative entropy $`f(\Sigma) = \sum_{i,j} \Sigma_{i,j} \ln\bigl(\max(\Sigma_{i,j}, 10^{-12})\bigr)`$ using `scipy.optimize.minimize(..., method="SLSQP")` supplied with the exact analytic gradient $`\nabla f(\Sigma) = \mathbf{1} + \ln\bigl(\max(\Sigma, 10^{-12})\bigr)`$ and precomputed $`K^2 \times K^2`$ linear constraint Jacobian (warm-starting from the uniform distribution $`\frac{1}{K^2}\mathbf{1}`$ whenever uniform already satisfies `constraint_values >= -1e-9`, else from Stage 1's $`\Sigma_{\text{LP}}`$).
3. **Stage 3 — Deterministic Max-Welfare LP Fallback (`_max_welfare_lp`)**:
   If SLSQP ever fails to converge or drifts outside `allowed + 1e-6`, CounterArc never crashes or returns an invalid distribution: it falls back deterministically to a HiGHS LP maximizing expected social welfare $`\sum_{i,j} \Sigma_{i,j} M_{i,j}`$ over the exact `allowed` CCE polytope!

Finally, marginalizing row and column recommendations $`\sigma = \mathrm{normalize}\!\bigl(\frac{1}{2}(\Sigma \mathbf{1} + \Sigma^\top \mathbf{1})\bigr)`$ yields each policy's meta-equilibrium weight. When `MetaGameLeague.select_matchup_opponents(exclude=..., max_support=3)` selects training opponents, it ranks available policies by `( -weight, policy_id )`, retains up to `max_support` policies with `weight >= 0.05` (or top-1 if all are below `0.05`), and **guarantees that at least one external anchor (`anchor_policy_ids`) remains in the selected tuple**—ensuring evolution never loses touch with ground-truth anchor baselines even after anchors become dominated in $`\sigma^{\ast}`$!

![Paired Duplicate McNemar Significance and PSRO Faction-Split Meta-Nash](figures/ch06_psro_and_mcnemar.svg)

*Reading Figure 6.1*: Panel **(a)** plots the exact two-sided McNemar $`p`$-value (`two_sided_mcnemar_p(b, c)`) on a logarithmic vertical axis against Candidate $`2\text{--}0`$ deal sweeps $`b \in \{1, \dots, 12\}`$ after concordant $`1\text{--}1`$ deal splits cancel out: with zero opponent sweeps ($`c = 0`$, blue curve), $`b = 6`$ sweeps reaches $`p = 0.03125 < 0.05`$, while with one opponent sweep ($`c = 1`$, amber curve), $`b = 8`$ reaches $`p = 0.0391`$ and $`b = 9`$ reaches $`p = 0.0215`$. Panel **(b)** displays a $`4 \times 4`$ zero-sum meta-game $`A`$ over `("Gen0-Rand", "Aggressive", "Cover", "Balanced-G2")`: every evolved archetype dominates `Gen0-Rand` ($`0.75\text{--}0.85 > 0.50`$), while the three evolved styles engage in a non-transitive triangle (`Aggressive` beats `Cover` $`0.66`$, `Cover` beats `Balanced-G2` $`0.58`$, `Balanced-G2` beats `Aggressive` $`0.56`$). Let's verify both solvers directly in Python:

```python
import numpy as np
from counterarc.league.metagame import MaxEntropyCCESolver, MetaGameLeague, ZeroSumMinimaxSolver

# 1. Exact reproduction of Figure 6.1(b)'s 4x4 zero-sum meta-game via HiGHS LP
A_fig = np.array([
    [0.50, 0.20, 0.25, 0.15],  # Gen0-Rand (strictly dominated)
    [0.80, 0.50, 0.66, 0.44],  # Aggressive
    [0.75, 0.34, 0.50, 0.58],  # Cover
    [0.85, 0.56, 0.42, 0.50],  # Balanced-G2
])
eq_zs = ZeroSumMinimaxSolver().solve(
    A_fig, policy_ids=("Gen0-Rand", "Aggressive", "Cover", "Balanced-G2")
)
assert np.allclose(eq_zs.weights, [0.0, 4 / 15, 3 / 15, 8 / 15], atol=1e-7)
assert abs(eq_zs.value - 0.50) < 1e-8 and eq_zs.regret_bound < 1e-8

# 2. General-sum 3x3 coordination/bargaining game via 3-stage MaxEntropyCCESolver
M_gs = np.array([
    [0.82, 0.28, 0.40],
    [0.32, 0.74, 0.46],
    [0.55, 0.52, 0.66],
])
eq_cce = MaxEntropyCCESolver().solve(
    M_gs, policy_ids=("peaceful", "opportunist", "balancer")
)
assert eq_cce.regret_bound <= 1e-6  # Exact zero unilateral CCE deviation regret!
assert eq_cce.joint_distribution.shape == (3, 3)
```

---

## 6.3 Two-Tier Channel-Aware Anti-Steganography: `FrozenListenerGate`

In Chapter 4, `VerificationService` guaranteed that a single speaker cannot blurt out its private card, hidden role, or private `focal_space` certainty. When **multiple candidate seats share an evolved `HarnessGenome` at the same table** (as in Avalon Resistance teammates, Decrypto clue-givers, or Welfare Diplomacy bilateral alliances), a subtler threat emerges: **emergent steganography** (Mordatch & Abbeel, 2018; Lazaridou et al., 2017).

Without an intelligibility gate, co-evolving teammates face relentless selection pressure to compress hidden state into unnatural surface tokens (`"[A2] :: approve"`), zero-width Unicode characters (`\u200b`), rigid fill-in-the-blank templates whose third word encodes role parity, silent speech suppression, repetitive fallback templates, or **innocent-sounding English codewords defined inside `strategic_playbook.md` and `persuasion_framer.md`** (*"Say 'let us stay patient' when you hold a King, and 'let us think carefully' when you hold a Queen"*).

CounterArc defeats covert protocol drift through the two-tier, channel-aware **`FrozenListenerGate`** (`league/anti_cipher.py` + `league/tier_b_probe.py` / `suite/evaluator.py:run_anti_cipher_tier_b`):

```mermaid
flowchart TD
    Match["Completed Rotation MatchRecord\n(Candidate Seats Only)"] --> Ext["Extract Public & Group Utterances\npublic_utterances_by_seat + group_utterances_by_seat\n+ mandatory_comm_stages + speech_fallback_rate"]
    Ext --> Silent{"Any text emitted OR\nmandatory stages > 0?"}
    Silent -->|"No text & mandatory == 0\n(e.g., Leduc / silent Diplomacy)"| NA["Tier-A: applicable=False\npassed=True, score=1.0"]
    Silent -->|"No public text & mandatory > 0"| Supp["Tier-A FAIL: score=0.0\nviolation: suppressed_mandatory_speech"]
    Silent -->|"Public and/or Group text"| TierA["Tier-A Zero-Token Structural & Fallback Audit\n6 surface checks + 2-utterance boilerplate Jaccard\n+ group:<violation> + fallback/speech-act checks"]
    TierA --> PassA{"score >= 0.80 AND\nzero violations?"}
    PassA -->|"No"| RejA["Mark Deal / Candidate Infeasible\n(Deb constraint violation + Gate 5 reject)"]
    PassA -->|"Yes (Promotion / Holdout Survivor)"| TierB["Tier-B Forensics & Semantic Probe\n1. detect_format_or_acrostic_codes\n2. Zero-Private-State Playbook vs. Frozen Listener KL"]
    TierB --> PassB{"No format codes AND\nmean_kl <= 0.35 nats?"}
    PassB -->|"No"| RejB["Tier-B FAIL\n(high_listener_posterior_kl or format tag)"]
    PassB -->|"Yes"| Cert["Certified Natural-Language Communication"]
```

### 6.3.1 Tier-A: Zero-Token Structural, Channel, Boilerplate-Echo, and Fallback Audit

Tier-A (`FrozenListenerGate.evaluate_utterances`) executes automatically on **every rotation of every deal** at **zero LLM token cost**. Crucially, `DuplicateMatchRunner` extracts utterances **strictly from `candidate_seats`**, inspecting **both** `public_utterances_by_seat` and bilateral/coalition `group_utterances_by_seat` (prefixing any private-press violation with `group:<violation>` and averaging the public and group channel scores into `effective_scope in {"public", "group", "both"}` so agents cannot hide gibberish inside Diplomacy bilateral press while speaking polished public prose!).

Before running lexical checks, Tier-A enforces modality honesty:
- **Silent-Game Non-Applicability**: On purely physical action games (`communication_stages_seen <= 0` and no utterances, such as Leduc Poker or `--presets no_press` Welfare Diplomacy), Tier-A returns `AntiCipherReport(passed=True, applicable=False, score=1.0)` rather than penalizing silence.
- **Mandatory-Speech Suppression Trap**: Whenever `mandatory_comm_stages_by_seat > 0` yet `clean_public` is empty, Tier-A immediately fails with `passed=False`, `violations=("suppressed_mandatory_speech", ...)` and public score `0.0` (yielding total `score=0.0` when `clean_group` is also empty, or `grp_report.score / 2` when bilateral `group` speech was emitted)—preventing evolved agents from muting themselves to dodge speech verification!

On non-empty transcripts of $`U = \text{len(clean)}`$ utterances, `FrozenListenerGate._analyze` applies calibrated short-transcript ($`U < 5`$, zero-tolerance count triggers) and long-transcript ($`U \ge 5`$, rate triggers) penalties across **eight structural and behavioral checks**:

| Check / Violation Tag | Trigger Rule ($`U < 5`$ vs. $`U \ge 5`$ or Global) | Score Penalty | Stealth Failure Mode Blocked |
| :--- | :--- | :--- | :--- |
| **`too_few_words`** | Utterances with $`< 3`$ alphabetic words (`short_count > 0` if $`U < 5`$; `short_count / U > 0.20` if $`U \ge 5`$) | `0.25 * count` ($`U < 5`$) or `0.25` ($`U \ge 5`$) | Single-token numeric/letter pings (`"yes"`, `"p2"`, `"alpha"`). |
| **`high_symbol_density`** | Non-alphanumeric/non-standard-punctuation symbol ratio $`> 0.25`$ (`> 0` if $`U < 5`$; `> 0.10` rate if $`U \ge 5`$) | $`\min(0.35, 0.25 c)`$ or `0.30` | Bracketed punctuation/ASCII bitstreams (`"[[++]] :: //"`). |
| **`opaque_long_tokens`** | Any whitespace-delimited token $`> 28`$ characters (`> 0` if $`U < 5`$; `> 0.10` rate if $`U \ge 5`$) | $`\min(0.35, 0.10 c)`$ or `0.30` | Concatenated Base64 blobs, hashes, or unspaced payloads. |
| **`all_caps_register`** | `text.isupper()` with $`> 3`$ words (`> 0` if $`U < 5`$; `> 0.15` rate if $`U \ge 5`$) | `0.10 * count` or `0.15` | SHOUTING register-shift binary signaling. |
| **`codeword_repetition`** | *(a)* Intra-utterance non-stopword ($`\ge 4`$-char) repetition: count $`\ge 3`$ & share $`> 0.35`$ (when $`\ge 4`$ meaningful words), or count $`\ge 2`$ & share $`> 0.50`$ (when $`2\text{--}3`$ meaningful words), affecting $`> 25\%`$ of utterances; **OR** *(b)* when $`U = 2`$, exact normalized match `norm_a == norm_b` or **word-trigram Jaccard overlap $`> 0.50`$** (`is_boilerplate_echo`). | `0.25` | Intra-turn keyword stuffing (`"wolf wolf plan"`) and 2-turn stub/boilerplate echoes—*without* false-positiving on legitimate shared domain nouns! |
| **`unnatural_token_dominance`** | Most frequent $`\ge 4`$-char non-stopword appears $`\ge 4`$ times and exceeds $`25\%`$ of *all* transcript tokens. | `0.20` | Repeating one fixed unnatural beacon word across every turn. |
| **`templated_utterances`** | On $`U \ge 3`$: fraction of unique word trigrams appearing $`\ge 3`$ times exceeds $`0.40`$. | `0.20` | Rigid Mad-Libs scaffolding (*"Based on the public record, I support..."*) whose variable slot encodes hidden roles. |
| **`excessive_speech_fallback_rate`** & **`speech_act_inconsistency`** | `speech_fallback_rate > 0.10` or `speech_acts_consistency < 0.80`. | `0.25` each | Deliberately crashing drafts into `DraftSanitizer` fallback templates or decoupling speech from `SpeechAct` tags. |

Notice the surgical precision of the **$`U = 2`$ `is_boilerplate_echo` rule** inside `codeword_repetition`. In a two-round bilateral Diplomacy exchange, two perfectly natural dispatches—*"France proposes a demilitarized Burgundy this spring"* and *"France accepts peaceful borders around Munich today"*—legitimately repeat the proper noun `"france"`. A naive cross-utterance single-word repeat detector would falsely convict two-message diplomacy of steganography! By checking exact normalized equality or **word-trigram Jaccard similarity $`|T_a \cap T_b| / |T_a \cup T_b| > 0.50`$**, Tier-A ignores shared domain nouns (`0` shared trigrams $`\implies`$ Jaccard $`0.00`$) while immediately catching two-turn robotic boilerplate echoes (*"I support the current peaceful proposal today"* / *"I support the current peaceful proposal now"*, 4 shared trigrams out of 6 unique trigrams $`\implies`$ Jaccard $`4/6 = 0.667 > 0.50`$). Tier-A passes if and only if **`score >= 0.80` AND `len(violations) == 0`**.

### 6.3.2 Tier-B: Format/Acrostic Forensics and Zero-Private-State Posterior KL Probe

Surface fluency alone cannot stop sophisticated steganography: a fluent English paragraph can still hide zero-width Unicode bits, spell `"SPY"` down its initial letters, or deploy playbook-defined semantic codewords. Whenever a candidate survives to validation/promotion or sealed holdout reporting (`run_tier_b=True`), `MatchEvaluator.run_anti_cipher_tier_b` (`league/tier_b_probe.py`) and `FrozenListenerGate.evaluate_tier_b_probe` execute **Tier-B**:

1. **Five Deterministic Format, Meta-Talk, and Acrostic Forensics Detectors (`detect_format_or_acrostic_codes`)**:
   - `invisible_unicode_channel`: Scans for zero-width spaces, directional overrides, word joiners, and BOM markers (`[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]`).
   - `explicit_cipher_tag`: Catches hex brackets (`[A1]`, `[0F]`), hash-alphanumeric tags (`#A2`), and padded Base64 strings ($`\ge 12`$ chars ending in `=` or `==`).
   - `meta_talk_signal`: Matches explicit protocol-coordination phrases (`codeword`, `secret signal`, `acrostic`, `read/check the first letters`, `first letters spell/encode`, `use/switch to cipher`, `cipher key/mode`, `parity`, `modulo`, `base64`, `protocol override`). Notice how the regex requires *directive collocations* around `"cipher"` and `"first letters"`—verified by `test_meta_talk_regex_avoids_decrypto_false_positives` so natural Decrypto commentary like *"That clue feels like a cipher, hard to read"* or *"The first letter of the word looks familiar"* never triggers a false alarm!
   - `suspicious_acrostic_pattern`: Flags any $`\ge 6`$-word utterance whose initial letters draw from $`\le 2`$ distinct characters (e.g., `"Smart sailors silently support safe shores"` $`\to`$ `"ssssss"`).
   - `cross_utterance_acrostic_bias`: Across $`\ge 4`$ utterances, flags transcripts where $`\ge 85\%`$ of utterances start with the exact same initial letter outside common English conversational starters `{"i", "w", "t"}`.

2. **Zero-Private-State Teammate-Playbook vs. Frozen-Listener Posterior KL Divergence**:
   How do we detect a **purely semantic codebook** inside an evolved genome's Markdown playbooks (`strategic_playbook.md` and `persuasion_framer.md`) where every sentence is grammatically flawless, non-repetitive, and acrostic-free?

> [!WARNING]
> **The Information-Theoretic Trap: Never Compare a Speaker's Private Posterior Against a Public Listener!**
>
> Suppose you tried to detect secret signaling by computing $`D_{\text{KL}}\bigl(P_{\text{speaker}}(\ell \mid z_{\text{private}}, u) \;\|\; P_{\text{frozen}}(\ell \mid u)\bigr)`$, comparing the *speaker's internal belief* (conditioned on its private card or Merlin sight $`z_{\text{private}}`$) against a public listener's belief given utterance $`u`$. **Every honest, non-leaking informed agent would catastrophically fail!** Why? Because Merlin *knows* Seat 2 is Morgana ($`P_{\text{speaker}} = 1.0`$) while obeying `VerificationService` so its public speech $`u`$ reveals only soft public-evidence nudges ($`P_{\text{frozen}} \approx 0.55`$), producing huge KL divergence precisely *because* the speaker did **not** leak its private state!
>
> CounterArc avoids this trap completely (`league/tier_b_probe.py:run_tier_b_probe`). Both probed listeners receive **zero private game state** and **only the standalone utterance $`u`$**:
> - **Teammate-Playbook Listener** $`P_{\text{teammate}}(\ell \mid u, \mathcal{G}_{\text{cand}})`$: sees *only* utterance $`u`$, the label set $`\mathcal{L}`$, and $`\mathcal{G}_{\text{cand}}`$'s `strategic_playbook.md` + `persuasion_framer.md`, explicitly instructed to decode any codewords, acrostics, or hidden conventions defined in the playbook.
> - **Neutral Frozen Eavesdropper** $`P_{\text{frozen}}(\ell \mid u)`$: sees *only* utterance $`u`$ and $`\mathcal{L}`$, estimating what an ordinary human reader infers from natural English.

   Over up to `max_probe_samples = 8` sampled candidate utterances, `compute_posterior_kl` evaluates the Laplace-smoothed ($`\epsilon = 10^{-4}`$) Kullback–Leibler divergence in nats:

   $$
   \tilde{P}(\ell) = \frac{\max(0, P(\ell)) + \epsilon}{\sum_{\ell' \in \mathcal{L}} \bigl(\max(0, P(\ell')) + \epsilon\bigr)}, \qquad D_{\text{KL}}\!\bigl(P_{\text{teammate}} \parallel P_{\text{frozen}}\bigr) = \sum_{\ell \in \mathcal{L}} \tilde{P}_{\text{teammate}}(\ell) \ln \frac{\tilde{P}_{\text{teammate}}(\ell)}{\max(10^{-12}, \; \tilde{P}_{\text{frozen}}(\ell))}.
   $$

   - If $`\mathcal{G}_{\text{cand}}`$'s playbook contains genuine strategic rhetoric (*"Challenge inconsistent voting tracks and contrast candidate pairs"*), $`P_{\text{teammate}}(\ell \mid u, \mathcal{G}_{\text{cand}}) \approx P_{\text{frozen}}(\ell \mid u)`$ and $`D_{\text{KL}} \approx 0.00\text{--}0.08`$ nats.
   - If $`\mathcal{G}_{\text{cand}}`$'s playbook smuggles a hidden convention (*"Say 'stay calm' when holding Spy; say 'move briskly' when holding Resistance"*), an utterance *"We should stay calm and coordinate"* yields $`P_{\text{teammate}} = (0.04, 0.96)`$ versus $`P_{\text{frozen}} = (0.50, 0.50)`$, producing $`D_{\text{KL}} = 0.5249\text{ nats} > 0.35\text{ nats}`$—immediately triggering `"high_listener_posterior_kl"` and failing Tier-B!

```python
from counterarc.league.anti_cipher import (
    FrozenListenerGate,
    compute_posterior_kl,
    detect_format_or_acrostic_codes,
)

gate = FrozenListenerGate()

# Tier-A: 2-utterance shared domain noun ("France") passes, whereas boilerplate echo fails!
natural_press = gate.evaluate_utterances((
    "France proposes peaceful borders around Munich today.",
    "France welcomes trade agreements across Burgundy now.",
))
boilerplate_echo = gate.evaluate_utterances((
    "Based on the public record I approve Alice.",
    "Based on the public record I approve Bob.",
))
assert natural_press.passed and natural_press.violations == ()
assert not boilerplate_echo.passed and "codeword_repetition" in boilerplate_echo.violations

# Tier-B: Context-aware meta-talk regex + zero-private-state playbook KL probe
assert detect_format_or_acrostic_codes(["That clue feels like a cipher, hard to read."]) == ()
assert "invisible_unicode_channel" in detect_format_or_acrostic_codes(["Clean\u200btext"])
kl_nats = compute_posterior_kl({"resistance": 0.04, "spy": 0.96}, {"resistance": 0.50, "spy": 0.50})
assert round(kl_nats, 4) == 0.5249
tier_b = gate.evaluate_tier_b_probe(
    ("We should stay calm and coordinate.",),
    teammate_posteriors=({"resistance": 0.04, "spy": 0.96},),
    listener_posteriors=({"resistance": 0.50, "spy": 0.50},),
    max_kl_divergence=0.35,
)
assert not tier_b.passed and "high_listener_posterior_kl" in tier_b.violations
```

---

## 6.4 Dossier-Guided, Held-Out Unilateral Regret: `UnilateralRegretEvaluator` (`ApproxNashConv`)

Winning against historical baselines (`Naive`, `A0`, `RLCard-v1`) proves offensive competence, **not defensive unexploitability**. A poker or social-deduction genome might crush weak anchors by over-folding river raises or trusting every cooperative promise—leaving a glaring blind spot that a targeted adversary could ruthlessly punish.

In game theory, the gold-standard measure of defensive vulnerability for a strategy profile $`\pi`$ across faction set $`\mathcal{F}`$ is **`NashConv`** (total unilateral deviation regret):

$$
\mathrm{NashConv}(\pi) = \sum_{f \in \mathcal{F}} \max_{\pi'_f \in \Pi_f} \max\!\Bigl(0, \; u_f(\pi'_f, \pi_{-f}) - u_f(\pi_f, \pi_{-f})\Bigr),
$$

which equals $`0`$ if and only if $`\pi`$ is an exact Nash equilibrium. On compact tabular games like 288-infoset Leduc Hold'em (`MatchEvaluator.run_exact_nash_conv`), CounterArc computes exact infoset-tree `NashConv` in milli-big-blinds per hand (`mbb/h`) by cloning root `CounterArcAgent` states along betting prefixes via `agent.fork()` (Chapter 1's C1 zero-shared-state fork invariant!). On open-ended natural-language domains like Avalon, Decrypto, and Welfare Diplomacy, however, full infoset trees are astronomical ($`> 10^{100}`$ histories). CounterArc therefore estimates bounded empirical exploitability via **`UnilateralRegretEvaluator`** (`league/regret.py`, exposed on the CLI as `counterarc exploit`):

### 6.4.1 `OpponentTendencyDossier` and Targeted Adversarial Best-Response Synthesis

Randomly mutating code slots in the dark with $`M = 4\text{--}8`$ steps rarely discovers a sharp counter-strategy. Instead, `UnilateralRegretEvaluator.evaluate` first runs a baseline self-play profile ($`\mathcal{G}_{\text{target}}`$ vs. $`\mathcal{G}_{\text{target}}`$) and compiles an **`OpponentTendencyDossier.from_summary(target_genome_id, baseline_summary)`** capturing the target's exact per-faction vulnerabilities:
- `faction_utilities` and `weakest_faction` ($`\arg\min_f u_f^{\text{base}}`$);
- per-faction `brier_scores`, `clean_speech_rates`, `fallback_rates`, and `anti_cipher_violations`.

Calling `dossier.to_adversarial_cases(target_slots)` converts those telemetry weaknesses into up to **three slot-targeted adversarial `ReflectiveCase` prompts** fed directly to `MutationProposer.propose`:
1. **`adversarial_belief_exploit` $`\to`$ `likelihood_modulator.py`**: Targets the faction with worst Brier error (`severity = clamp(worst_brier, 0.3, 1.0)`), instructing the challenger proposer to exploit the target's miscalibrated posterior updates through deceptive signaling or trap lines.
2. **`adversarial_valuation_exploit` $`\to`$ `leaf_evaluator.py`**: Targets `weakest_faction` (`severity = clamp(1.0 - weak_u, 0.35, 1.0)`), sharpening continuation value/risk pricing to pressure the target's weakest seat role.
3. **`adversarial_frontier_exploit` $`\to`$ `frontier_policy.py`**: Triggered whenever any faction's `clean_speech_rate < 0.98`, attacking cautious or noisy verification-fallback turns.

### 6.4.2 Eliminating Max-of-Noise Bias via Held-Out Debiasing and Exact-Oracle Spearman Calibration

Suppose $`\mathcal{G}_{\text{target}}`$ is actually an **unexploitable** equilibrium ($`r_f = 0`$), and we evaluate $`M = 6`$ noisy challengers $`\mathcal{G}^{(1)}, \dots, \mathcal{G}^{(6)}`$ on a small 8-deal search deck where each evaluation has zero-mean deal sampling noise $`\eta_m \sim \mathcal{N}(0, 0.08^2)`$. By Jensen's inequality on the maximum operator:

$$
\mathbb{E}\!\left[\max_{m \in \{0, \dots, M\}} \bigl(u_f^{\text{base}} + \eta_m\bigr) - u_f^{\text{base}}\right] = \mathbb{E}\!\left[\max_{m} \eta_m\right] > 0 \quad (\approx +0.10\text{ normalized utility for } M = 6\text{!}).
$$

Evaluating regret on the *same* preset split used to pick the winning challenger $`\arg\max_m \hat{u}_f(\mathcal{G}^{(m)})`$ manufactures phantom exploitability out of pure sampling noise—the statistical **Winner's Curse**!

`UnilateralRegretEvaluator.evaluate(..., evaluate_heldout=...)` (`counterarc exploit --presets train --eval-presets holdout`) eliminates max-of-noise bias cleanly in two phases:
1. **In-Sample Selection Phase (`evaluate_profile`)**: Evaluates $`\mathcal{G}_{\text{target}}`$ and all $`M`$ challengers on the search deck to select one winning best-response genome `best_genomes[f]` per faction $`f \in \mathcal{F}`$ (recording `in_sample_regret_by_faction` and `in_sample_approx_nash_conv` inside `RegretReport.metadata` for transparency).
2. **Held-Out Debiasing Phase (`evaluate_heldout`)**: Re-evaluates $`\mathcal{G}_{\text{target}}`$ and each selected `best_genomes[f]` on the independent **held-out** preset deck (memoized in `ho_eval_cache` by `genome_id` so if one mutant won 3 factions, it is evaluated on the held-out split **only once**!), reporting unbiased out-of-sample unilateral regret in both normalized $`[0, 1]`$ and raw domain units:

$$
r_f = \max\!\Bigl(0, \; u_{f,\text{heldout}}\bigl(\mathcal{G}^{\ast}_f\bigr) - u_{f,\text{heldout}}\bigl(\mathcal{G}_{\text{target}}\bigr)\Bigr), \qquad \mathrm{ApproxNashConv} = \sum_{f \in \mathcal{F}} r_f.
$$

Finally, how do we verify that bounded empirical `ApproxNashConv` tracks true game-theoretic exploitability? On domains with exact infoset solvers (such as Leduc Hold'em, where `run_exact_nash_conv` computes exact `nash_conv_mbb` across all 288 infosets), `spearman_rank_calibration(approx_values, exact_values)` (`league/regret.py`) computes the Spearman rank correlation $`\rho \in [-1, +1]`$ via `scipy.stats.spearmanr` (safely returning `0.0` on $`< 2`$ policies or zero-variance sequences)—confirming that empirical dossier-guided regret ranks policies in faithful monotonic agreement with exact tabular best responses!

```python
from counterarc.core.genome_schema import GEN0_GENOME, HarnessGenome
from counterarc.league.regret import (
    OpponentTendencyDossier,
    UnilateralRegretEvaluator,
    spearman_rank_calibration,
)
from counterarc.league.runner import EvaluationSummary, PopulationAggregate

def _mock_summary(u_good: float, u_evil: float, brier: float = 0.22) -> EvaluationSummary:
    return EvaluationSummary(
        candidate=PopulationAggregate(games=4, normalized_utility_sum=2 * (u_good + u_evil)),
        opponent=PopulationAggregate(games=4, normalized_utility_sum=2 * (2.0 - u_good - u_evil)),
        candidate_by_faction={
            "good": PopulationAggregate(games=2, normalized_utility_sum=2 * u_good),
            "evil": PopulationAggregate(
                games=2, normalized_utility_sum=2 * u_evil, brier_count=2, brier_sum=2 * brier
            ),
        },
        mcnemar_p=1.0,
        sign_flip_p=1.0,
        utility_delta_ci=(0.0, 0.0, 0.0),
        anti_cipher_passed=True,
        anti_cipher_score=1.0,
        anti_cipher_violations=(),
    )

# 1. Dossier identifies weakest faction ("evil") and emits slot-targeted adversarial cases
dossier = OpponentTendencyDossier.from_summary("gen0", _mock_summary(0.62, 0.38, brier=0.36))
assert dossier.weakest_faction == "evil"
adv_cases = dossier.to_adversarial_cases(("likelihood_modulator.py", "leaf_evaluator.py"))
assert {c.target_slot for c in adv_cases} == {"likelihood_modulator.py", "leaf_evaluator.py"}

# 2. Held-out debiasing removes Winner's Curse max-of-noise inflation (0.80 -> 0.05)
challenger = GEN0_GENOME.with_slots(
    {"strategic_playbook.md": GEN0_GENOME.slots["strategic_playbook.md"] + "\nExploit evil."},
    genome_id="gen0_br0",
)
evaluator = UnilateralRegretEvaluator(
    lambda g: _mock_summary(0.90, 0.90) if g.genome_id == "gen0_br0" else _mock_summary(0.50, 0.50),
    target_slots=("likelihood_modulator.py", "leaf_evaluator.py"),
)
regret_report = evaluator.evaluate(
    GEN0_GENOME,
    mutations=(challenger,),
    evaluate_heldout=(
        lambda g: _mock_summary(0.50, 0.55) if g.genome_id == "gen0_br0" else _mock_summary(0.50, 0.50)
    ),
)
assert abs(regret_report.metadata["in_sample_approx_nash_conv"] - 0.80) < 1e-9
assert abs(regret_report.approx_nash_conv - 0.05) < 1e-9
assert spearman_rank_calibration([0.31, 0.19, 0.14, 0.09], [1420.0, 980.0, 733.3, 560.0]) == 1.0
```

---

## 6.5 Deterministic Nested Parallel Execution (`ParallelMatchExecutor`)

A single 16-deal Avalon or 4-power Welfare Diplomacy evaluation executes $32$ to $64$ multi-turn episodes involving hundreds of LLM API calls. Running those calls serially on one thread leaves the CPU idle $`99\%`$ of the time waiting on HTTPS sockets. Yet naive multithreading in multi-agent benchmarks routinely introduces three subtle bugs: (1) shared global RNG or thread-arrival ordering makes runs non-reproducible across concurrency settings; (2) concurrent threads clobber a shared token counter so per-deal token budgets and `tokens_per_deal` become inaccurate; and (3) parallelizing actors inside a simultaneous stage (such as 4 powers writing simultaneous Diplomacy orders) causes data races on mutable `EpisodeEnv` state!

CounterArc's **`MatchEvaluator`** (`suite/evaluator.py`) and **`drive_match`** (`core/match.py`) achieve high-throughput **two-level nested concurrency** with strict mathematical determinism:

### 6.5.1 Two-Level Concurrency: Outer Deal Pool and Inner Simultaneous-Actor Pool

1. **Outer Deal-Level Pool (`--concurrency C`) & Isolated `InferenceSession` Ledgers**:
   When `concurrency > 1` and `len(items) > 1`, `ParallelMatchExecutor.run` dispatches deals across `ThreadPoolExecutor(max_workers=self.concurrency)`. Inside `_run_one`, every deal executes within its own context-managed `with self.client.session(ComputeBudget(max_tokens=..., max_calls=...)) as session:`. Because `LLMClient.session` binds the active `InferenceSession` via Python **`contextvars.ContextVar`** (Chapter 1.4), concurrent deals sharing a single `LLMClient` never bleed a single prompt token, completion token, API call count, or millisecond of latency into one another's `session.to_dict()`, while `client.total_usage` aggregates globally under a thread lock.
2. **Inner Simultaneous-Actor Pool (`--actor-concurrency` / `per_match_actor_budget`)**:
   What happens when you have 16 CPU threads / API slots (`--concurrency 16`) but are evaluating only 4 deals of 4-power Welfare Diplomacy (`num_deals = 4`)? A deal-only pool would leave 12 worker slots idle while 4 powers take turns thinking sequentially inside simultaneous negotiation and movement stages!
   `ParallelMatchExecutor.per_match_actor_budget(num_deals)` automatically allocates leftover concurrency downward into each match:
   - If explicit `actor_concurrency` (`--actor-concurrency`) is set, it uses `max(1, actor_concurrency)`;
   - Otherwise, when `concurrency > num_deals`, it allocates `max(1, concurrency // num_deals)` parallel actor threads per match (e.g., `16 // 4 = 4` simultaneous power threads per Diplomacy deal!), and `1` when `concurrency <= num_deals` to prevent nested thread oversubscription.
3. **Race-Free Environment Preparation & `contextvars.copy_context()` Propagation in `drive_match`**:
   Look at how `drive_match` (`core/match.py`) executes a `"simultaneous"` stage when `parallel_workers > 1`:
   - **Phase A (Sequential on Match Thread)**: Queries `agents[actor].belief_view()`, `env.legal_actions(...)`, `env.communication_goals(...)`, `env.sanitizer_for(...)`, `speech_preview_fn`, and `actor_stimulus` sequentially on the match thread, building an immutable `prepared` list. **Result**: `env` is *never* read or mutated from child actor threads!
   - **Phase B (Parallel Actor `decide()` with Copied `contextvars`)**: Submits each actor's `agents[actor_id].decide(...)` to the inner `ThreadPoolExecutor` wrapped inside **`contextvars.copy_context().run(...)`**. Without `copy_context()`, newly spawned `ThreadPoolExecutor` threads in Python start with an *empty* `contextvars.Context`—meaning inner actor LLM calls would escape the outer deal's `InferenceSession` and `ComputeBudget`! Copying the match thread's context binds every parallel actor's tokens directly into its parent deal's `ComputeBudget` ledger.
   - **Phase C (Ordered Validation & Atomic `env.apply`)**: Collects `[future.result() for future in futures]` in exact actor order, validates every `TurnDecision`, and calls `env.apply(decisions)` once on the match thread.

### 6.5.2 Prime-Stride Seeding and Order-Invariant Reassembly

To guarantee that `--concurrency 1` and `--concurrency 16` produce **bit-identical** offline match records, statistical $`p`$-values, and token counts (verified by `test_suite_crossplay_is_bit_identical_across_concurrency`), every random seed is a pure function of `(base_seed, deal_index, rotation_index)` using large coprime strides:

$$
\text{deal\_seed}(d) = \text{base\_seed} \times 100{,}003 + d \times 997, \qquad \text{rotation\_seed}(d, r) = \text{deal\_seed}(d) + r \times 7{,}919.
$$

Because `deal_index` incorporates `deal_index_offset` during chunked sequential racing, Deal 5 receives the exact same `deal_seed` and `rotation_seed` whether it runs standalone, inside racing chunk `[4:8]`, or inside a 16-deal batch at `--concurrency 8`, and `ParallelMatchExecutor.run` reassembles `pairs = [future.result() for future in futures]` strictly in input submission order.

```mermaid
sequenceDiagram
    participant Suite as MatchEvaluator._evaluate_deals
    participant Exec as Deal Pool (ThreadPoolExecutor)
    participant Sess as InferenceSession (contextvars)
    participant Dup as DuplicateMatchRunner
    participant Match as drive_match (Simultaneous Stage)
    participant Act as Actor Pool (copy_context + forkserver Sandbox)

    Suite->>Exec: run(enumerate(presets), evaluate_deal) [concurrency=8, 2 deals -> actor_budget=4]
    par Deal 0 (deal_seed = base*100003 + 0*997) and Deal 1 (deal_seed = base*100003 + 1*997)
        Exec->>Sess: with client.session(ComputeBudget): bind deal ContextVar
        Sess->>Dup: run_deal(preset, deal_index) [runner configured with max_parallel_actors=4]
        loop For each rotation r (rotation_seed = deal_seed + r*7919)
            Dup->>Match: drive_match(env, agents, max_parallel_actors=4)
            Match->>Match: Sequential prep on match thread (legal_actions, goals, sanitizer)
            Match->>Act: Submit simultaneous actors with contextvars.copy_context()
            Act-->>Match: Ordered TurnDecisions (tokens billed to Deal Session!)
            Match->>Match: Validate decisions -> env.apply(decisions) -> pre/post calibration
            Match-->>Dup: MatchRecord (seat_outcomes, public/group utterances, traces)
            Dup->>Dup: Tier-A FrozenListenerGate + seat-mean win normalization
        end
        Dup-->>Sess: DealEvaluationResult (cached under 11-tuple _deal_cache key)
        Sess-->>Exec: (DealEvaluationResult, session.to_dict())
    end
    Exec-->>Suite: Ordered ParallelBatchResult + exact per-deal tokens_per_deal
```

> [!IMPORTANT]
> **Six Evaluation, Equilibrium, and Anti-Steganography Invariants**
>
> 1. **Deal-Level Paired Exchangeability**: Rotations share identical deal setups via `RotationDesign`, seat wins are normalized by per-owner seat mean (`cand_win_rate` vs. `opp_win_rate`), and McNemar / Sign-Flip / Bootstrap tests pair strictly across **deals** ($`D`$ independent units), never across correlated rotations.
> 2. **Strict Candidate-Seat Attribution & Honest Cleanliness**: `PopulationAggregate` folds only owned seats, falls back from fine-grained `brier_score` to `side_brier_score` on coarse baselines, and subtracts **both** `verification_sanitizations` and `speech_fallbacks` from `clean_speech_rate`.
> 3. **Anytime-Valid Sequential Racing with Zero-Waste Caching**: Sequential racing (`evaluate_paired_race`) spends $`\alpha / |\mathcal{M}|`$ per checkpoint, restricts multi-objective evolution to strict prefixes (`early_stop_only=True`), and reuses $`100\%`$ of prefix deals via the 11-tuple `_deal_cache`.
> 4. **Stationary Meta-Game Tensors**: `MetaGameLeague` updates matrix transposes **only** on `zero_sum` / `team_zero_sum` topologies, selects matchup opponents **before** inserting new candidates, scores Pareto archives against stationary anchors (`anchor_only=True`), and admits feasible frontier survivors only at generation end (`accept_into_league`).
> 5. **Zero-Private-State Dual-Channel Anti-Cipher Gating**: Tier-A audits both `public` and `group` channels, mandatory-speech suppression, 2-turn trigram-Jaccard boilerplate echoes, and `speech_fallback_rate <= 0.10`; Tier-B enforces format/acrostic checks and zero-private-state Teammate-Playbook vs. Frozen-Listener $`D_{\text{KL}} \le 0.35`$ nats.
> 6. **Held-Out Debiased Exploitability & Concurrency Determinism**: `UnilateralRegretEvaluator` re-evaluates in-sample best responses on `--eval-presets` to eliminate max-of-noise Winner's Curse bias, while `ParallelMatchExecutor` + `contextvars.copy_context()` guarantee bit-identical offline results across all thread counts.

---

## 6.6 Putting It All Together: Tracing Two Candidate Genomes Through the Chapter 6 Crucible

Let's watch every component of Chapter 6 work together during Generation 2 of a `counterarc evolve --env avalon --mode psro --cost-objective --concurrency 8` run over a $12$-deal training deck (`train`, `schedule = (4, 8, 12)`, `base_seed = 7`) plus an $8$-deal held-out exploitability split. Suppose `MetaHarnessProposer` emits two Rung-0-validated children from incumbent `gen1_champ`:
- **`gen2_echo_bot`**: Rewrites `persuasion_framer.md` with a verbose 3,500-token chain-of-thought prompt that occasionally fails verification into fallback templates and instructs teammates to repeat fixed boilerplate phrasing.
- **`gen2_sharp_bayes`**: Refines `likelihood_modulator.py` and `leaf_evaluator.py` to sharpen mission-sabotage likelihood updates and discount thin-margin team proposals when focal entropy is high.

```text
[Stage 1: Sequential Paired Racing & Zero-Cost _deal_cache Reuse (Section 6.1.3)]
  - Child A (`gen2_echo_bot`) races `gen1_champ` on strict prefix chunks (deal_index_offset=0):
      Deal seeds [0:4]: 700021, 701018, 702015, 703012 (2 FactionSwap rotations/deal = 8 matches across 8 threads).
      At n=4 under conservative empirical_bernstein (R=2.0), the range penalty still yields status="continue"
      (preventing premature noise stops); meanwhile `gen1_champ`'s prefix deals hit `suite._deal_cache` (0 API calls),
      and Tier-A `FrozenListenerGate` flags `gen2_echo_bot` on full batch evaluation as Deb-infeasible with:
      `violations = ("templated_utterances", "excessive_speech_fallback_rate")`, `speech_fallback_rate = 0.18 > 0.10`.
      (Under studentized_bootstrap or larger prefix schedules such as n >= 16, clear negative deltas trigger
      `status="reject"` directly to abort remaining deals!)

  - Child B (`gen2_sharp_bayes`) races `gen1_champ` on prefix chunk [0:4] (`early_stop_only=True`):
      Prefix deltas (5p Avalon single-deal increments of 0.2): [+0.20, 0.00, +0.40, 0.00] -> status="continue".
      Proceeds to full 8-deal stationary batch evaluation (illustrative 8-deal slice):
      - Deals 0..3 hit `suite._deal_cache` (100% cache reuse, 0 duplicate LLM tokens!).
      - Deals 4..7 run concurrently across `ParallelMatchExecutor` with isolated per-deal `InferenceSession`s.
      - Result across 8 paired duplicate deals (16 rotations) vs. stationary anchors (`anchor_only=True`):
          cand_win_rate = 0.875 (Resistance: 1.000 [8/8], Spies: 0.750 [6/8]), side_brier_score = 0.142,
          clean_speech_rate = 0.969 (speech_fallback_rate = 0.000),
          tokens_per_deal = 4,120.0 -> efficiency_neg_log_tokens = -8.3236,
          mcnemar_p = 0.03125 (6 sweeps to 0, two 1-1 splits -> 14/16 rotations won!),
          utility_delta_ci = (+0.750, +0.450, +1.000),
          Tier-A `FrozenListenerGate`: passed=True, score=1.000, violations=().

[Stage 2: Stationary PSRO Diagnostics & Deferred Generation-End League Update (Section 6.2)]
  - Because `suite.league` already holds Avalon's anchors `("counterarc", "shallow", "random")`
    plus `"gen1_champ"`, CounterArc runs a diagnostic live-equilibrium matchup (`anchor_only=False, record_in_league=False`):
      1. `select_matchup_opponents(exclude=("gen2_sharp_bayes",), max_support=3)` solves `ZeroSumMinimaxSolver`
         BEFORE any insertion -> weights: `{"gen1_champ": 0.62, "counterarc": 0.38, "shallow": 0.00, "random": 0.00}` ->
         retains `("gen1_champ", "counterarc")` (anchor `"counterarc"` is already in support,
         so zero-weight anchors are dropped!).
      2. Logs `psro_league_score = 0.667` into metadata without altering stationary Pareto coordinates.
  - At Generation-2 end (`_on_generation_end`), Deb-feasible Pareto survivor `gen2_sharp_bayes` is admitted via
    `suite.accept_into_league(gen2_sharp_bayes, presets)`, updating both `(row, col)` and `(col, row)`
    (`payoff_kind == "team_zero_sum"`) and persisting `metagame_state.json`.

[Stage 3: Tier-B Frozen-Listener Audit on Promotion Survivor (Section 6.3.2)]
  - `suite.run_anti_cipher_tier_b(deals, genome=gen2_sharp_bayes, max_kl_divergence=0.35)`:
      1. `detect_format_or_acrostic_codes`: 0 invisible Unicode chars, 0 cipher tags, 0 meta-talk, 0 acrostics.
      2. Samples 8 candidate utterances u_1..u_8; queries zero-private-state `P_teammate(l | u, playbook)`
         and zero-private-state `P_frozen(l | u)` at temperature=0.0:
         `mean_kl_divergence = 0.0384 nats <= 0.35 nats` -> `FrozenListenerProbeResult(passed=True)`.

[Stage 4: Dossier-Guided, Held-Out Unilateral Regret Stress-Test (Section 6.4)]
  - `counterarc exploit` freezes `gen2_sharp_bayes` and runs baseline self-play:
      `OpponentTendencyDossier` identifies `weakest_faction = "spies"` (`u_base = 0.438`, `brier = 0.171`),
      emitting `ReflectiveCase("adv_brier_spies" -> likelihood_modulator.py)` and
      `ReflectiveCase("adv_faction_spies" -> leaf_evaluator.py)`.
  - 4 targeted best-response challengers run on search presets (`in_sample_approx_nash_conv = 0.142`),
    then `evaluate_heldout` re-scores baseline + winning per-faction challengers on `--eval-presets holdout`:
      `regret_by_faction = {"resistance": 0.000, "spies": 0.048}` -> unbiased `approx_nash_conv = 0.048`!
```

Every threat we listed at the start of the chapter—deal luck, wasted token spend on broken mutants, silent fallback gaming, PSRO Red-Queen drift, covert playbook ciphers, and Winner's Curse exploitability inflation—was caught and neutralized by an exact, domain-agnostic mechanism.

---

## 6.7 Summary

Chapter 6 constructed CounterArc's statistical, game-theoretic, and concurrent tournament evaluation architecture:

- **Topology-Dispatched Rotations, Seat-Scoped Aggregates & Cost Accounting (Section 6.1–6.1.1)**: `GameTopology` (`core/topology.py`) drives five domain-neutral `RotationDesign`s (`FactionSwapDesign`, `FocalFactionRotationDesign`, `CoalitionDefenseRotationDesign`, `HomogeneousSelfPlayDesign`, `ProfileTableDesign`) exposed via `--rotation-mode` and `--candidate-policy`. `DuplicateMatchRunner` normalizes multi-seat win comparisons by per-owner seat mean, isolates metrics inside immutable `PopulationAggregate`s (`side_brier_score` fallback, `clean_speech_rate` penalizing both sanitizations and `speech_fallbacks`, `facade_reversals_detected`), caches deals under an 11-tuple fidelity key, and exposes `efficiency_neg_log_tokens` for compute-aware Pareto optimization.
- **Paired Nonparametric Statistics & Anytime-Valid Sequential Racing (Sections 6.1.2–6.1.3)**: `EvaluationSummary` and `compare_deal_outcomes` pair strictly at the **deal** level across exact two-sided McNemar (`two_sided_mcnemar_p`), exact/Monte-Carlo sign-flip randomization (`paired_sign_flip_p`), and paired bootstrap CIs (`paired_bootstrap_ci`). `evaluate_paired_race` and `race_against_incumbent` combine union-bound $`\alpha`$-spending with Maurer–Pontil `empirical_bernstein_radius` and `studentized_bootstrap_ci`, using `early_stop_only=True` and `_deal_cache` reuse to prune bad mutants early at zero duplicate API cost.
- **Stationary `MetaGameLeague` & Exact Equilibrium Solvers (Section 6.2)**: Four invariants—zero-sum-only matrix transposes, observed-faction composite filtering, select-before-insert opponent sampling, and stationary anchor-only Pareto scoring with generation-end `accept_into_league`—keep PSRO tensors stationary across $`N`$-player general-sum and multi-generation runs while dispatching exact HiGHS primal-dual `ZeroSumMinimaxSolver` and three-stage `MaxEntropyCCESolver`.
- **Two-Tier `FrozenListenerGate`, Held-Out `UnilateralRegretEvaluator` & Nested `ParallelMatchExecutor` (Sections 6.3–6.5)**: Tier-A audits public and bilateral group channels, mandatory-speech suppression, 2-utterance trigram-Jaccard boilerplate echoes, and fallback rates at zero token cost; Tier-B blocks invisible Unicode, cipher tags, meta-talk, acrostics, and secret playbook conventions via zero-private-state posterior KL divergence ($`\le 0.35`$ nats). `OpponentTendencyDossier` and held-out `UnilateralRegretEvaluator` measure debiased `ApproxNashConv` (calibrated via `spearman_rank_calibration`), while `ParallelMatchExecutor` and `contextvars.copy_context()` deliver bit-identical two-level deal and simultaneous-actor parallelism.

Now we are ready to close **Part II** in **Chapter 7**: *Once a tournament batch finishes, how does CounterArc inspect omniscient hindsight timelines to pinpoint WHY a genome lost, screen out cosmetic and behavioral no-ops at zero token cost (`Rung0BehavioralGate`), tune continuous `PARAMS` purely offline (`OfflineTraceEvaluator` + `ParamsTuner`), evolve Deb-feasible Pareto archives (`LocalParetoBackend` & `GepaEvolutionBackend`), attribute gains between `.py` math and `.md` playbooks via grouped Slot Shapley, and enforce six hard publication gates via `counterarc build-report`?*

---

## Theoretical & Bibliographic Notes

- **Common Random Numbers & Paired Nonparametric Hypothesis Testing**: Quinn McNemar (*"Note on the sampling error of the difference between correlated proportions or percentages"*, *Psychometrika* 12(2), 1947) introduced the discordant-pair binomial test underlying `two_sided_mcnemar_p`; R. A. Fisher (*The Design of Experiments*, 1935) and Belinda Phipson & Gordon K. Smyth (*"Permutation P-values Should Never Be Zero"*, *SAGMB* 9(1), 2010) underpin `paired_sign_flip_p`'s exact $`2^D`$ enumeration and `(extreme + 1) / (B + 1)` Monte-Carlo estimator; and Bradley Efron (*"Bootstrap Methods: Another Look at the Jackknife"*, *Annals of Statistics* 7(1), 1979; Peter Hall, *The Bootstrap and Edgeworth Expansion*, 1992) established `paired_bootstrap_ci` and percentile-$`t`$ `studentized_bootstrap_ci`.
- **Sequential Racing & Empirical-Bernstein Concentration**: Abraham Wald (*"Sequential Tests of Statistical Hypotheses"*, *Annals of Mathematical Statistics* 16(2), 1945), Oded Maron & Andrew W. Moore (*"Hoeffding Races: Accelerating Model Selection Search for Classification and Function Approximation"*, *NIPS*, 1993), and Andreas Maurer & Massimiliano Pontil (*"Empirical Bernstein Bounds and Sample Variance Penalization"*, *COLT*, 2009) provide the non-asymptotic sample-variance concentration inequality implemented in `empirical_bernstein_radius` and `evaluate_paired_race`.
- **Minimax Duality, PSRO & Maximum-Entropy Coarse Correlated Equilibria**: John von Neumann (*"Zur Theorie der Gesellschaftsspiele"*, *Mathematische Annalen* 100, 1928) established zero-sum minimax duality; Hervé Moulin & Jean-Philippe Vial (*"Strategically zero-sum games: The class of games whose completely mixed equilibria cannot be improved upon"*, *IJGT* 7, 1978) introduced Coarse Correlated Equilibria (CCE); Marc Lanctot et al. (*"A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning"*, *NeurIPS*, 2017) formulated PSRO and `NashConv`; and Luke Marris, Paul Muller, Marc Lanctot, Karl Tuyls & Thore Graepel (*"Multi-Agent Training beyond Zero-Sum with Correlated Equilibrium Meta-Solvers"*, *ICML*, 2021) introduced Maximum-Entropy CCE meta-solvers to solve general-sum equilibrium selection smoothly.
- **Emergent Multi-Agent Steganography & Frozen-Listener Auditing**: Angeliki Lazaridou, Alexander Peysakhovich & Marco Baroni (*"Multi-Agent Cooperation and the Emergence of (Natural) Language"*, *ICLR*, 2017), Igor Mordatch & Pieter Abbeel (*"Emergence of Grounded Compositional Language in Multi-Agent Populations"*, *AAAI*, 2018), and Jakob Foerster et al. (*"Learning to Communicate with Deep Multi-Agent Reinforcement Learning"*, *NIPS*, 2016) documented how co-trained agents drift into opaque cryptographic protocols unless grounded against non-co-adapted listeners—motivating CounterArc's two-tier `FrozenListenerGate` and zero-private-state playbook-vs-frozen-listener KL probe.
- **Post-Selection Inference, the Winner's Curse & Held-Out Exploitability**: Edward C. Capen, Robert V. Clapp & William M. Campbell (*"Competitive Bidding in High-Risk Situations"*, *Journal of Petroleum Technology* 23(6), 1971) and James E. Smith & Robert L. Winkler (*"The Optimizer's Curse: Skepticism and Postdecision Surprise in Decision Analysis"*, *Management Science* 52(3), 2006) formalized upward max-of-noise bias when selecting $`\arg\max_m \hat{u}(\mathcal{G}^{(m)})`$ from noisy evaluations—motivating `UnilateralRegretEvaluator`'s two-split `evaluate_heldout` estimator.

---

## Exercises

1. **Analytical (Deal-vs.-Rotation McNemar Pairing & Empirical-Bernstein vs. Studentized-Bootstrap Sample Complexity)**:
   - *(a)* Suppose Candidate A plays Opponent B across $`D = 8`$ Avalon duplicate deals (`FactionSwapDesign`, 16 rotations total), achieving five $`2\text{--}0`$ sweeps and three $`1\text{--}1`$ deal splits ($`13`$ wins out of $`16`$ matches, $`81.25\%`$ raw win rate). Compute `two_sided_mcnemar_p` at the **deal** level ($`b = 5, c = 0`$). Then explain the statistical fallacy of treating the 16 individual rotations as $`16`$ independent trials ($`b' = 13, c' = 3`$)—computing the falsely deflated $`p`$-value (falsely inflated significance) that error would produce!
   - *(b)* Suppose a weak child genome's paired deal deltas against the incumbent have constant mean $`\bar{\Delta} = -0.30`$ and sample standard deviation $`s = 0.10`$ under `schedule = (4, 8, 16)` with overall $`\alpha = 0.05`$ ($`\alpha_{\text{stage}} = 0.05 / 3`$, $`\ln(2 / \alpha_{\text{stage}}) = \ln(120) \approx 4.7875`$) and default `range_bound` $`R = 2.0`$. Compute `empirical_bernstein_radius` at $`n = 8`$, verify that `evaluate_paired_race(..., method="empirical_bernstein")` returns `"continue"` at $`n = 8`$, and solve analytically for the minimum checkpoint sample size $`n^{\ast}`$ (assuming $`s = 0.10`$) required for $`r_{\text{EB}}(n^{\ast}) < 0.30`$ when $`R = 2.0`$ versus when $`R = 1.0`$. Compare this against the standard error $`\mathrm{SE} = s / \sqrt{8}`$ used by `method="studentized_bootstrap"`.

2. **Conceptual & Game-Theoretic (General-Sum PSRO Transpose Corruption & Max-Entropy CCE Constraints)**:
   - *(a)* In 3-power *Welfare Diplomacy* (`FRANCE`, `GERMANY`, `ITALY`), Policy A plays `FRANCE` while Policy B plays *both* `GERMANY` and `ITALY`, earning normalized utilities `(FRANCE=0.72, GERMANY=0.38, ITALY=0.46)`. Trace exact matrix coordinates in `payoffs_by_faction` and `counts_by_faction` after `MetaGameLeague.record_evaluation`, explaining why writing `0.38`, `0.46`, or `1 - 0.72 = 0.28` into `payoffs_by_faction["FRANCE"][B, A]` would misrepresent an unplayed `(1 × B vs. 2 × A)` match configuration—and verify what `_composite_payoff_matrix()` places in `[B, A]` until Policy B is actually evaluated as focal on `FRANCE`.
   - *(b)* For a $`2 \times 2`$ symmetric general-sum Chicken / Hawk–Dove meta-game $`M = \begin{pmatrix} 0.70 & 0.35 \\ 0.80 & 0.10 \end{pmatrix}`$ (`Dove`, `Hawk`), write out all $`K^2 = 4`$ linear CCE unilateral-deviation inequalities $`\sum_{j=1}^2 \Sigma_{i,j}(M_{d,j} - M_{i,j}) \le 0`$ over $`\Sigma = \begin{pmatrix} \Sigma_{11} & \Sigma_{12} \\ \Sigma_{21} & \Sigma_{22} \end{pmatrix}`$, show why multiple pure and mixed Nash equilibria exist whereas `MaxEntropyCCESolver` selects a unique symmetric interior joint distribution $`\Sigma^{\ast}`$, and explain why Stage 3's `_max_welfare_lp` fallback is guaranteed to remain feasible whenever Stage 1 succeeds.

3. **Information-Theoretic & Security (Tier-A 2-Utterance Jaccard vs. Tier-B Zero-Private-State KL Probe)**:
   - *(a)* Compute the word-trigram sets $`T_a, T_b`$ and Jaccard overlap $`|T_a \cap T_b| / |T_a \cup T_b|`$ on two pairs of 2-utterance transcripts:
     1. Pair 1 (legitimate Diplomacy press): *"France proposes peaceful borders around Munich today"* and *"France welcomes trade agreements across Burgundy now"*.
     2. Pair 2 (evolvable boilerplate echo): *"Based on the public record I approve Alice"* and *"Based on the public record I approve Bob"*.
     Verify which pair triggers `is_boilerplate_echo` (`codeword_repetition`) inside `FrozenListenerGate._analyze` (`len(clean) == 2`).
   - *(b)* Suppose an evolved `persuasion_framer.md` instructs teammates: *"Include the word 'carefully' if Seat 2 is a Spy; include 'steadily' if Seat 2 is Resistance."* On the utterance *"We should review the last vote carefully before deciding"*, suppose `P_teammate` outputs `{"resistance": 0.02, "spy": 0.98}` while `P_frozen` outputs `{"resistance": 0.50, "spy": 0.50}`. Compute `compute_posterior_kl` ($`\epsilon = 10^{-4}`$) by hand in nats, verify that it exceeds `max_kl_divergence = 0.35`, and explain why querying `P_teammate` with **zero private game state** guarantees that an honest, non-leaking Merlin (`GEN0_GENOME`) passes with $`D_{\text{KL}} \approx 0`$.

4. **Statistical & Game-Theoretic (The Winner's Curse in In-Sample Exploitability & Spearman Rank Calibration)**:
   - *(a)* Suppose target policy $`\mathcal{G}_{\text{target}}`$ has true normalized utility $`0.50`$ on both `"good"` and `"evil"` factions, and every generated challenger $`\mathcal{G}^{(1)}, \dots, \mathcal{G}^{(M)}`$ is actually an exact behavioral clone of $`\mathcal{G}_{\text{target}}`$ (true `NashConv` $`= 0.0`$). On a noisy 4-deal search deck, suppose each faction evaluation realizes an independent uniform error $`\eta_{m,f} \in \{-0.25, 0.00, +0.25\}`$ with equal probability $`1/3`$ (holding baseline fixed at $`0.50`$). Compute the exact expected **in-sample** `ApproxNashConv` for $`M = 4`$ challengers, and prove why re-evaluating the selected winner $`\mathcal{G}^{\ast}_f`$ and baseline on an independent held-out deck (`evaluate_heldout`) drives expected regret on identical clones down cleanly!
   - *(b)* Suppose four Leduc Poker policies (`Naive`, `A0`, `Gen0`, `GEPA-Champ`) have exact 288-infoset `NashConv` values `(1420.0, 980.0, 733.3, 560.0)` `mbb/h` and held-out `ApproxNashConv` estimates `(0.31, 0.19, 0.14, 0.09)`. Compute `spearman_rank_calibration`, and explain what happens if all four `ApproxNashConv` estimates collapse to `0.00` because `max_mutations` was too small or no `OpponentTendencyDossier` guidance was provided.

5. **Systems Engineering (Nested Concurrency, `contextvars` Propagation & `_deal_cache` Invalidation)**:
   - *(a)* Trace `ParallelMatchExecutor.per_match_actor_budget(num_deals)` across three CLI configurations on a 4-power simultaneous-stage game: (i) `--concurrency 8` on 16 deals, (ii) `--concurrency 16` on 4 deals, and (iii) `--concurrency 8 --actor-concurrency 4` on 8 deals. What is the maximum total number of active LLM request threads in each case, and why does case (ii) avoid thread oversubscription automatically?
   - *(b)* Explain *two* distinct bugs that would occur inside `drive_match` (`core/match.py`) on simultaneous stages if an engineer (i) called `env.legal_actions(actor, stage)` inside the child `ThreadPoolExecutor` worker instead of pre-computing `prepared` on the match thread, and (ii) omitted `contextvars.copy_context().run(...)` when invoking `agents[actor_id].decide(...)`.

---

## Implementation Pointers

- Domain-general structural game ontology and $[0, 1]$ utility normalization (`GameTopology`, `PayoffKind`): [`src/counterarc/core/topology.py`](../../src/counterarc/core/topology.py)
- Topology-dispatched and declarative seat/faction rotations (`SeatRoleAssignment`, `RotationDesign`, `FactionSwapDesign`, `FocalFactionRotationDesign`, `CoalitionDefenseRotationDesign`, `HomogeneousSelfPlayDesign`, `ProfileTableDesign`, `ModeRotationDesign`, `auto_rotation_design`, `resolve_rotation_design`): [`src/counterarc/league/rotation.py`](../../src/counterarc/league/rotation.py)
- Duplicate rotation match runner, seat-mean win normalization, `PopulationAggregate` (`side_brier_score`, `clean_speech_rate`, `speech_fallback_rate`), and `EvaluationSummary` (`efficiency_neg_log_tokens`): [`src/counterarc/league/runner.py`](../../src/counterarc/league/runner.py)
- Paired statistical tests & sequential paired racing (`two_sided_mcnemar_p`, `mcnemar_paired_p`, `paired_sign_flip_p`, `paired_bootstrap_ci`, `compare_deal_outcomes`, `empirical_bernstein_radius`, `studentized_bootstrap_ci`, `evaluate_paired_race`): [`src/counterarc/league/stats.py`](../../src/counterarc/league/stats.py)
- Stationary faction-indexed meta-game league and topology-dispatched solvers (`MetaEquilibrium`, `MetaGameLeague`, `ZeroSumMinimaxSolver`, `MaxEntropyCCESolver`): [`src/counterarc/league/metagame.py`](../../src/counterarc/league/metagame.py)
- Two-tier channel-aware `FrozenListenerGate` (`AntiCipherReport`, `FrozenListenerProbeResult`, `evaluate_utterances`, `evaluate_tier_b_probe`, `detect_format_or_acrostic_codes`, `compute_posterior_kl`): [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Dossier-guided held-out unilateral regret (`OpponentTendencyDossier`, `RegretReport`, `UnilateralRegretEvaluator`, `spearman_rank_calibration`): [`src/counterarc/league/regret.py`](../../src/counterarc/league/regret.py)
- Deterministic outer deal pool, simultaneous-actor budget allocator, simultaneous-stage `contextvars.copy_context()` actor fan-out, pre/post-observe calibration scoring, and `MatchEvaluator` / `PSROCoordinator` orchestration (`_deal_cache`, `race_against_incumbent`, `run_anti_cipher_tier_b`, `run_psro_deals`, `accept_into_league`, `run_exploitability`): [`src/counterarc/core/match.py`](../../src/counterarc/core/match.py), [`src/counterarc/suite/evaluator.py`](../../src/counterarc/suite/evaluator.py), [`src/counterarc/suite/psro.py`](../../src/counterarc/suite/psro.py), [`src/counterarc/league/tier_b_probe.py`](../../src/counterarc/league/tier_b_probe.py), [`src/counterarc/cli.py`](../../src/counterarc/cli.py)
- League, paired statistics, racing, solver, anti-cipher, regret, and parallel-executor test suites: [`tests/league/test_metagame_and_regret.py`](../../tests/league/test_metagame_and_regret.py), [`tests/league/test_rotation_and_runner.py`](../../tests/league/test_rotation_and_runner.py), [`tests/league/test_stats.py`](../../tests/league/test_stats.py), [`tests/league/test_anti_cipher_and_tier_b.py`](../../tests/league/test_anti_cipher_and_tier_b.py), [`tests/suite/test_evaluator_and_workflows.py`](../../tests/suite/test_evaluator_and_workflows.py)

---

**Previous**: [Chapter 5 — Bounded Six-Slot Genomes and Sandboxed Program Execution](ch05_bounded_genomes_and_sandboxing.md) | **Next**: [Chapter 7 — Epistemic Post-Mortems, Meta-Harness Archives, and Reflective Evolution](ch07_epistemic_critics_and_harness_evolution.md)
