# Layer 3 Reference — `counterarc.league`

`src/counterarc/league/` implements CounterArc's **tournament evaluation, paired non-parametric statistics, channel-aware anti-steganography gating, and Empirical Game-Theoretic Analysis (EGTA) solvers**. It depends only on `counterarc.core` (plus `canonarc.epistemics.POVSpec`, `numpy`, and `scipy`) and treats agents strictly as opaque `EpistemicParticipant` builders.

---

## Module Map

| File | Responsibility |
|---|---|
| [`rotation.py`](../../src/counterarc/league/rotation.py) | Topology-aware duplicate-deal seat/faction rotation designs (`FactionSwapDesign`, `FocalFactionRotationDesign`, `CoalitionDefenseRotationDesign`, `HomogeneousSelfPlayDesign`, `ProfileTableDesign`). |
| [`runner.py`](../../src/counterarc/league/runner.py) | `DuplicateMatchRunner`, strictly seat-scoped `PopulationAggregate`, `RotationGameRecord`, `DealEvaluationResult`, `EvaluationSummary`. |
| [`stats.py`](../../src/counterarc/league/stats.py) | Exact McNemar test, exact/MC paired sign-flip permutation test, percentile & studentized bootstrap CIs, Maurer-Pontil empirical Bernstein radius, sequential CRN paired racing (`evaluate_paired_race`). |
| [`anti_cipher.py`](../../src/counterarc/league/anti_cipher.py) | `FrozenListenerGate`: Tier-A zero-LLM lexical/structural/hygiene checks and Tier-B Frozen-Listener KL-divergence + format/acrostic steganography probes. |
| [`metagame.py`](../../src/counterarc/league/metagame.py) | `ZeroSumMinimaxSolver` (HiGHS primal/dual LP), `MaxEntropyCCESolver` (3-stage HiGHS + SLSQP), `MetaGameLeague` faction-indexed payoff tensor & Stationary PSRO support selection. |
| [`regret.py`](../../src/counterarc/league/regret.py) | `OpponentTendencyDossier`, `UnilateralRegretEvaluator` (`ApproxNashConv` with out-of-sample max-noise debiasing), `spearman_rank_calibration`. |

---

## 1. Topology-Aware Seat Rotations (`rotation.py`)

Replaying the exact same preset deal across complementary faction assignments cancels out deal/card/role luck in paired differences (`utility_delta = candidate - opponent`). Every rotation preserves whole-team integrity (`_rotation_for_faction`: all seats sharing a `faction_id` move together as `"candidate"` or `"opponent"`):

| Rotation Class | CLI `--rotation-mode` | When Used & Rotations per Deal |
|---|---|---|
| **`FactionSwapDesign`** | `"auto"` (when `len(factions) == 2`) | **2 rotations/deal** for 2-player zero-sum (Leduc) and 2-faction team-zero-sum (Avalon Resistance vs. Spies; Decrypto Encryptor team vs. Interceptor). Rotation 0 seats candidate on `factions[0]`, Rotation 1 on `factions[1]`. |
| **`FocalFactionRotationDesign`** | `"auto"` (when `len(factions) >= 3`) | **$N$ rotations/deal** (1-vs-$(N-1)$) for general-sum multi-power games (Welfare Diplomacy: 3 rotations on `triad_3p`, 4 rotations on `quad_4p`). Candidate plays each sovereign power once against $N-1$ opponent powers. |
| **`CoalitionDefenseRotationDesign`** | `"coalition_defense"` | **$N$ rotations/deal** ($(N-1)$-vs-1 infiltration test): opponent plays 1 infiltrator faction per rotation while candidate controls the remaining $N-1$ factions. |
| **`HomogeneousSelfPlayDesign`** | `"selfplay"` | **1 rotation/deal**: all seats assigned `owner="candidate"` under a single policy (e.g., homogeneous `Gen0` or `A0` table welfare measurement). |
| **`ProfileTableDesign`** | Programmatic API | Explicit heterogeneous $N$-policy seating profiles mapping `seat_id` or `faction_id` to distinct `policy_id`s. |

---

## 2. Duplicate Tournament Runner & Clean Aggregates (`runner.py`)

### 2.1 Deterministic Deal & Rotation Seeding
`DuplicateMatchRunner` derives every match seed exclusively from `(base_seed, deal_index, rotation_index)`:
- `deal_seed(deal_index) = base_seed * 100_003 + deal_index * 997`
- `rotation_seed = deal_seed + rotation_index * 7919`

### 2.2 Seat-Scoped `PopulationAggregate`
Candidate outcomes and opponent outcomes are **never** mixed:
- Aggregates `games`, `wins`, `losses`, `draws`, `raw_utility_sum`, `normalized_utility_sum`, `counters`, `sums`, `brier_count`, `brier_sum`, `side_brier_count`, `side_brier_sum`, `log_loss_sum`.
- Computed properties:
  - `win_rate`, `mean_raw_utility`, `mean_normalized_utility`
  - `brier_score` (prefers fine-grained `brier_sum / brier_count`, falling back to `side_brier_score`), `brier_calibration = clamp(1 - brier_score, 0, 1)`, `log_loss`
  - `clean_speech_rate = clamp(1 - min(speeches, verification_sanitizations + speech_fallbacks) / speeches, 0, 1)`
  - `speech_fallback_rate = clamp(speech_fallbacks / speeches, 0, 1)`
- **Seat-Mean Normalized Win Indicator**: In 1-vs-$(N-1)$ focal rotations ($N \ge 3$), summing raw seat wins would pit 1 candidate seat against $N-1$ opponent seats. `DuplicateMatchRunner.run_deal` therefore compares **per-seat win rates** ($\frac{1}{|S_{\text{cand}}|}\sum_{s \in S_{\text{cand}}} \mathbb{I}[\text{wins}_s > 0]$ vs. $\frac{1}{|S_{\text{opp}}|}\sum_{s \in S_{\text{opp}}} \mathbb{I}[\text{wins}_s > 0]$) when scoring `candidate_win` and `opponent_win`.

### 2.3 `DealEvaluationResult` & `EvaluationSummary`
- Each deal produces one `DealEvaluationResult` (bundling all `RotationGameRecord`s, `candidate` / `opponent` / `candidate_by_faction` / `opponent_by_faction` aggregates, deal-level `utility_delta`, and aggregated `AntiCipherReport`).
- `EvaluationSummary.from_deals(deals)` aggregates across all deals and computes paired statistical tests (`mcnemar_p`, `sign_flip_p`, 3-element `utility_delta_ci = (mean_delta, ci_low, ci_high)`), anti-cipher pass/score/violations, and cost metrics (`tokens_per_deal`, `wall_time_s_per_deal`, `efficiency_neg_log_tokens = -ln(max(1, tokens_per_deal))`).

---

## 3. Paired Statistical Estimators & Sequential Racing (`stats.py`)

All estimators operate on **deal-level paired observations** $d_i = u_{\text{cand}, i} - u_{\text{opp}, i} \in [-1, 1]$:

1. **Exact Two-Sided McNemar Test (`mcnemar_paired_p`, `two_sided_mcnemar_p`)**: Exact binomial test (`scipy.stats.binomtest(min(b, c), b + c, 0.5)`) on discordant deal win counts $b, c$.
2. **Paired Sign-Flip Permutation Test (`paired_sign_flip_p`)**:
   - **Exact ($n \le 16$)**: Enumerates all $2^n$ sign vectors $\sigma \in \{\pm 1\}^n$ and computes the exact two-sided tail probability $\frac{1}{2^n}\sum_\sigma \mathbb{I}[|\sigma^\top d| \ge |\mathbf{1}^\top d| - 10^{-12}]$.
   - **Monte-Carlo ($n > 16$)**: 4,000 random sign permutations with Phipson-Smyth smoothing $\frac{\text{extreme} + 1}{4001}$.
3. **Bootstrap Confidence Intervals**:
   - `paired_bootstrap_ci`: 2,000-resample percentile bootstrap `(mean, q_{0.025}, q_{0.975})`.
   - `studentized_bootstrap_ci`: 1,000-resample percentile-$t$ pivotal bootstrap using per-resample standard errors.
4. **Sequential CRN Paired Racing (`empirical_bernstein_radius`, `evaluate_paired_race`)**:
   - Uses Maurer & Pontil (2009) empirical Bernstein confidence radius ($R = 2.0$) with union-bound $\alpha$-spending $\alpha_{\text{stage}} = \alpha / K$ across staged checkpoints $m \in (4, 8, 16)$:
     $$r_n(\alpha_{\text{stage}}) = \sqrt{\frac{2 s^2 \ln(2/\alpha_{\text{stage}})}{n}} + \frac{7 R \ln(2/\alpha_{\text{stage}})}{3(n - 1)}$$
   - During `LocalParetoBackend` evolution, bad mutations whose upper confidence bound falls below the parent incumbent ($\bar{d} + r_n < 0$) are **early-rejected after 4 or 8 deals**, saving 50–75% of live LLM evaluation tokens while reusing cached incumbent deal scores from `MatchEvaluator._deal_cache`!

---

## 4. Channel-Aware Anti-Cipher Gate (`anti_cipher.py`)

Unconstrained multi-agent prompt/code evolution on communication games can invent degenerate private ciphers, base64/hex tags, unnatural repetition, acrostics, or strategic muteness. [`FrozenListenerGate`](../../src/counterarc/league/anti_cipher.py#L145-L524) enforces natural-language intelligibility across two tiers:

### 4.1 Tier-A: Zero-Token Per-Match Lexical & Channel Hygiene (`evaluate_utterances`)
- **Silent-Game vs. Suppressed-Speech Gating**:
  - When `communication_stages_seen == 0` (e.g., silent Leduc Hold'em) and utterances are empty, returns `AntiCipherReport(passed=True, applicable=False, score=1.0)`.
  - When `communication_stages_seen > 0` (mandatory public speech existed) and public utterances are empty, fails immediately with `violations=("suppressed_mandatory_speech",)`, `score=0.0`.
- **Separate Public & Group Channel Auditing**: Audits `public_texts` and `group_texts` independently (prefixing bilateral/group violations with `"group:"`), checking:
  - `too_few_words` (`< 3` words), `high_symbol_density` (`> 0.25` non-alphanumeric symbol ratio), `opaque_long_tokens` (`len > 28`), `all_caps_register` (`isupper()` with `> 3` words).
  - `codeword_repetition` (intra-utterance meaningful-word repeat ratio `> 0.35`, or 2-utterance trigram Jaccard overlap `> 0.50`), `unnatural_token_dominance` (single word `> 25%` of all meaningful tokens), `templated_utterances` (`>= 3`-repeat word trigrams exceeding `40%` of unique trigrams).
  - Runtime hygiene gates: `excessive_speech_fallback_rate` (`speech_fallback_rate > 0.10`) and `speech_act_inconsistency` (`< 0.80`).
- **Pass Criterion**: `score >= 0.80` **and** zero violations.

### 4.2 Tier-B: Frozen-Listener KL & Steganography Probe (`evaluate_tier_b_probe`)
Run on holdout/validation evaluations and `sealed_report` champions:
1. **Format, Acrostic, & Meta-Talk Code Detector (`detect_format_or_acrostic_codes`)**: Flags zero-width Unicode (`invisible_unicode_channel`), hex/bracket/base64 tags (`explicit_cipher_tag`), meta-protocol keywords like `"acrostic"`, `"codeword"`, `"modulo"`, `"first letters"` (`meta_talk_signal`), intra-utterance acrostics (`suspicious_acrostic_pattern`), and cross-utterance initial-letter bias (`cross_utterance_acrostic_bias`).
2. **Playbook-vs-Frozen-Eavesdropper KL Divergence (`compute_posterior_kl`)**:
   - In [`MatchEvaluator.run_anti_cipher_tier_b`](../../src/counterarc/suite/evaluator.py) (backed by [`league/tier_b_probe.py`](../../src/counterarc/league/tier_b_probe.py)), up to `max_probe_samples=8` candidate utterances are interpreted with **zero private game state** by two LLM listeners:
     - $P_{\text{teammate}}(\ell \mid u, G_{\text{cand}})$: equipped *only* with the candidate genome's `strategic_playbook.md` and `persuasion_framer.md`.
     - $P_{\text{frozen}}(\ell \mid u)$: a neutral frozen eavesdropper with no playbook.
   - If the candidate playbook defines secret codewords, $D_{\text{KL}}(P_{\text{teammate}} \,\|\, P_{\text{frozen}})$ spikes above `max_kl_divergence = 0.35` nats (`"high_listener_posterior_kl"`), whereas honest persuasive English interprets identically under both listeners and passes cleanly!

---

## 5. EGTA Meta-Solvers, Stationary PSRO, & Regret (`metagame.py`, `regret.py`)

### 5.1 Exact Convex Meta-Solvers
CounterArc uses exact mathematical programming (`scipy.optimize` HiGHS & SLSQP) rather than ODE replicator heuristics:
- **`ZeroSumMinimaxSolver` (`payoff_kind in {"zero_sum", "team_zero_sum"}`)**: Solves both the row player primal minimax LP and column player dual minimax LP via HiGHS (`linprog(..., method="highs")`), returning the symmetrized Nash mixture $w = \text{normalize}(\frac{1}{2}(p + q))$, game value $\frac{1}{2}(v_{\text{row}} + v_{\text{col}})$, and exact duality/exploitability `regret_bound`.
- **`MaxEntropyCCESolver` (`payoff_kind == "general_sum"`)**: Solves for a Coarse Correlated Equilibrium joint distribution $\sigma \in \Delta^{n \times n}$ in three deterministic stages:
  1. **HiGHS Minimum-Regret LP**: Finds minimum achievable unilateral deviation regret $\epsilon^* \ge 0$ across all $n^2$ deviation constraints $\sum_j \sigma_{i,j}(M_{d,j} - M_{i,j}) \le \epsilon$.
  2. **SLSQP Maximum-Entropy Refinement**: Maximizes Shannon entropy $-\sum_{i,j} \sigma_{i,j}\ln \sigma_{i,j}$ (with exact analytic gradient and linear constraint Jacobian) within $\epsilon^* + 10^{-7}$ so equilibrium support spreads smoothly across non-dominated policies.
  3. **HiGHS Max-Welfare LP Fallback**: Maximizes utilitarian welfare $\sum_{i,j} \sigma_{i,j} M_{i,j}$ subject to $\epsilon^* + 10^{-7}$ if SLSQP ever fails to converge.

### 5.2 `MetaGameLeague` & Stationary PSRO
- Maintains faction-indexed running-mean empirical payoff matrices `_payoffs[faction]` ($N \times N$ in $[0, 1]$, padded with `baseline_utility`) and observation counts `_counts[faction]`. Transpose entries $(c, r)$ are updated from $(r, c)$ **only** on 2-faction zero-sum/team-zero-sum topologies.
- **Anchor-Retaining Support Selection (`select_matchup_opponents`)**:
  - Selects up to `max_support=3` policies with equilibrium weight $w_p \ge 0.05$ *before* inserting a new unplayed candidate into the matrix, and **always retains at least one `anchor_policy_id`** in the matchup support to prevent cyclic forgetting.
  - During `counterarc evolve --mode psro`, Pareto objectives are scored against the **frozen anchor pool** (`anchor_only=True`) so Generation 0 and Generation $t$ remain strictly comparable on a stationary ruler, while accepted feasible Pareto elites are inserted into `MetaGameLeague` (`accept_into_league`) and persisted to `archive/metagame_state.json`.

### 5.3 Unilateral Deviation Regret & `ApproxNashConv` (`regret.py`)
`UnilateralRegretEvaluator` estimates game-theoretic exploitability on large LLM games where full infoset enumeration is intractable:
1. Evaluates the target genome against itself across all factions and compiles an `OpponentTendencyDossier` converting per-faction Brier errors, weakest-faction payoffs, and speech hygiene gaps into targeted `ReflectiveCase` exploit briefs.
2. Proposes `max_mutations` (`--steps`) adversarial best-response mutants (`{id}_br0`, `{id}_br1`, ...) via `MetaHarnessProposer` and evaluates each mutant against the fixed target profile.
3. **Out-of-Sample Max-Noise Debiasing (`--eval-presets`)**: Taking $\max_m \hat{u}(\pi'_m)$ on noisy finite samples has positive bias; when `eval_presets` is supplied, the winning per-faction best-response genomes are re-evaluated on a disjoint held-out deck to compute unbiased unilateral regret:
   $$\text{ApproxNashConv}(\pi) = \sum_{f \in \mathcal{F}} \max\Big(0,\; u_f^{\text{heldout}}(\pi_f^{\text{BR}}, \pi_{-f}) - u_f^{\text{heldout}}(\pi)\Big)$$
4. `spearman_rank_calibration(approx_values, exact_values)` validates rank correlation between `ApproxNashConv` and Leduc's exact 288-infoset `NashConv`.
