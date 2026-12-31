# Leduc Hold'em Environment Plugin (`counterarc.plugins.leduc`)

The **Leduc Hold'em** plugin ([`src/counterarc/plugins/leduc/`](../../src/counterarc/plugins/leduc/)) serves as CounterArc's **exact game-theoretic calibration ground truth**. Because standard Leduc Hold'em has exactly **288 canonical information sets**, the plugin includes both an exact tabular **CFR+ Nash solver** (`cfr.py`) and a prefix-forking **exact `NashConv` best-response evaluator** (`nash_eval.py`), allowing CounterArc's general 6-slot cognitive runtime, credal tie-set mixing (`--frontier-mix-tau`), and `ApproxNashConv` estimator to be audited directly against exact Nash equilibria.

---

## 1. Rules, Topology, Variants, & Canonical 240-Deal Decks

- **Adapter Class**: `LeducEnvPlugin` ([`leduc/env.py`](../../src/counterarc/plugins/leduc/env.py), [`leduc/epistemics.py`](../../src/counterarc/plugins/leduc/epistemics.py), [`leduc/appraisal.py`](../../src/counterarc/plugins/leduc/appraisal.py)), wrapping the instance-isolated `LeducholdemGame` ([`leduc/engine.py`](../../src/counterarc/plugins/leduc/engine.py), adapted from `datamllab/rlcard`).
- **6-Card Deck & Rules**:
  - Cards: `("SJ", "HJ", "SQ", "HQ", "SK", "HK")` (2 suits $\times$ 3 ranks `J < Q < K`; $6 \times 5 \times 4 \times 2 = 240$ total ordered canonical deals `(p0_card, p1_card, public_card, sb_seat)`).
  - **Round 0 (Pre-Flop)**: Small Blind posts `1` chip, Big Blind posts `2` chips; SB acts first; fixed raise size = `2` chips (`allowed_raise_num=2`).
  - **Round 1 (Post-Flop)**: `public_card` revealed; fixed raise size doubles to `4` chips; first actor is `(last_round0_actor + 1) % 2`.
  - **Showdown**: Board pair (`hole.rank == public_card.rank`) beats any unpaired hand; otherwise higher rank wins; equal ranks split the pot.
- **`GameTopology`**:
  - `payoff_kind="zero_sum"`, `factions=("player_0", "player_1")`, `utility_unit="bb"` (`chips_payoff / big_blind`), `raw_utility_bounds=(-13.0, 13.0)`, `baseline_utility=0.5`.

### Variants & Five Named Decks (`leduc/presets.py`)
- **Variants**: `"standard"` (`allowed_raise_num=2, table_talk=False`), `"table_talk"` (`table_talk=True`, adds public `"table_talk"` speech turns before each bet), and `"deep_raises"` (`allowed_raise_num=3, table_talk=False`).
- **Disjoint Splits**: `"train"` (12 `standard` deals), `"val"` (6 `standard` deals), `"holdout"` (16 `standard` + 4 `deep_raises` deals).
- **Zero-Variance Benchmark Decks**:
  - `"stratified_24"`: 24 deals covering every valid `(r0, r1, pub_rank)` rank triple once (48 duplicate hands).
  - `"full_240"`: All 240 canonical deals (480 duplicate hands, zero sampling variance).
- **Automatic Silent-Slot Gating**: On silent decks (`table_talk=False`), `supports_communication(presets)` returns `False`, so `GenomeSchema.target_slots` automatically gates off `discourse_policy.py` and `persuasion_framer.md`!

---

## 2. Exact 30-World `ConstraintSpace`, Card Removal, & Lookahead

1. **Dual Hole-Card Belief Spaces (`_seed_belief_spaces`)**:
   - `public_space`: Exact `ConstraintSpace` over all $6 \times 5 = 30$ ordered distinct hole-card pairs `(c0, c1)` (`c0 != c1`).
   - `_focal_spaces[seat]`: Pins `seat` to `{my_card}` (`5` remaining opponent cards pre-flop).
2. **Flop Card-Removal Constraint (`SubsetConstraintOp`)**:
   - Revealing `public_card` emits `SubsetConstraintOp(entities=("player_0", "player_1"), target_labels=(public_card,), min_count=0, max_count=0)`, pruning impossible deals (`30 -> 20` public worlds; `5 -> 4` focal opponent cards).
3. **Pot-Odds-Calibrated Public Likelihoods (`public_action_card_likelihoods`)**:
   - Emits strictly public `ActionLikelihoodOp`s reflecting 25% pre-flop pot odds (`J` defends single raises at `0.78` with 30% equity, folding `0.58` to re-raises; `K` raises `0.86`) and post-flop hand strength tiers (Board Pair `100%` equity, Top Unpaired `62.5%` equity, Bottom Unpaired `12.5%` equity).
4. **POV Equity, Bayesian Raise-Response EV, & Free-Fold Guard (`legal_actions`)**:
   - Computes exact combinatorial `pov_showdown_equity` weighted by focal `opp_probs`.
   - For `"raise"`, applies Bayes' rule over `opp_probs` (blended `0.75 * bayes_fold + 0.25 * observed_fold_rate`) to compute opponent `fold_prob` and conditional `eq_called`, mapping sunk-cost chip EV deltas across `[-6 BB, +6 BB]` into `[0, 1]` **`CredalLeafSpec`** branches (`credal_half_width = 0.11`, plus opponent `fold`/`call` `observation_op`s on Round-0 raises).
   - **Free-Fold Catastrophe Guard**: Whenever `action == "fold"` while `"check"` is legal, sets `ActionCandidate(..., catastrophic=True)` so `SpeculativeSignalingPlanner` strips dominated free folds unconditionally.
   - **Horizon-Tempered Signaling Previews**: Hand-closing terminal bets (`fold`, Round-1 closing `call`/`check`) set `signaling_preview = None` (zero post-hand exposure); non-terminal bets scale preview likelihood spreads by `horizon_alpha = 0.06` (Round 0) / `0.03` (Round 1).

---

## 3. Exact 288-Infoset CFR+ Solver & Prefix-Forking `NashConv` (`cfr.py`, `nash_eval.py`)

### 3.1 Tabular CFR+ (`LeducCFRSolver`, `leduc/cfr.py`)
- Compiles the rank-independent betting tree across all 24 weighted rank-equivalence chance deals `(sb_rank, bb_rank, pub_rank, weight)`, yielding **288 canonical infosets** (`"{SB|BB}|{hole_rank}|{pub_rank_or__}|{r0_actions}/{r1_actions}"`) under `allowed_raise_num=2`.
- Runs alternating tabular **CFR+** ($R^+ = \max(0, R + \Delta R)$, Tammelin 2014) with linear strategy averaging after a 10% burn-in and `tremble=0.002` exploration, converging to `NashConv < 2 mbb/hand` in 1,200 iterations (cached via `@lru_cache` `get_solved_cfr()`).

### 3.2 Prefix-Tree Agent `NashConv` (`evaluate_leduc_agent_nash_conv`, `leduc/nash_eval.py`)
Evaluates **any** `CounterArcAgent` genome across all 288 infosets via `counterarc nash-conv --env leduc`:
1. Groups all 288 infosets by `(is_sb, hole_rank, pub_rank)` and traverses shared betting prefixes using **`CounterArcAgent.fork()`**, so each infoset inherits the exact episodic timeline and `HeterogeneousBeliefTracker` state produced along that betting sequence without redundant replays or state mutation!
2. Extracts `decision.metadata["action_distribution"]` (capturing exact mixed strategies when `--frontier-mix-tau > 0`, alongside pure argmax strategies) and computes exact infoset-constrained best responses:
   $$\text{NashConv}(\pi) = \max\big(0,\; \text{BR}_{\text{SB}}(\pi_{\text{BB}}) + \text{BR}_{\text{BB}}(\pi_{\text{SB}})\big) \quad [\text{BB/hand}]$$

---

## 4. Opponents, Sanitizer, & Multi-Objective Fitness

- **Built-in Opponents ([`leduc/naive.py`](../../src/counterarc/plugins/leduc/naive.py) & [`core/anchors.py`](../../src/counterarc/core/anchors.py))**: `"cfr"` (exact 1,200-iter CFR+ equilibrium policy), `"naive"` (bug-fixed POV equity vs. pot-odds rule bot), `"rlcard_v1"` (exploitable aggressive baseline), `"a0"` (`FlatTranscriptLLMParticipant`), `"shallow"`, `"random"`, `"counterarc"`. `psro_anchor_opponents = ("cfr", "naive")`.
- **Sanitizer (`LeducDraftSanitizer`)**: Registers `FACT_PREDICATES = ("bet_action", "public_card_reveal", "hand_outcome")` and blocks hole-card confessions and every surface spelling of `secret_card` (`"SK"`, `"KS"`, `"♠K"`, `"king of spades"`, etc.).
- **5 Pareto Objectives (`leduc/package.py`)**: `Duplicate_EV` (`clamp(0.5 + (p0_bb + p1_bb) / 8.0, 0, 1)`, where `0.50` = breakeven `0 mbb/hand`), `Seat0_WR`, `Seat1_WR`, `Calibration_1_minus_Brier` (3-rank `J/Q/K` posterior calibration), and `Clean_Draft_Rate`.
