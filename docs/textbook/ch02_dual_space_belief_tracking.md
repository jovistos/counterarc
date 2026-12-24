# Chapter 2: Dual-Space Epistemic States and Heterogeneous Bayesian Filtering

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why an agent in an imperfect-information game must maintain *at least two* parallel belief distributions (`public_space` and `focal_space`)—and derive the strict epistemic nesting condition $\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}$ under which subgroup and projected adversary spaces ($P_G$) carry non-redundant information.
> 2. Formulate exact tabular inference over a finite `ConstraintSpace` combining hard cardinality constraints (`SubsetConstraintOp`), binomial count likelihoods (`SubsetCountLikelihoodOp`), latent-state drift (`MarkovTransitionOp`), and **world-conditioned action likelihoods** (including retroactive inference on joint worlds).
> 3. Derive the three-component ($L_0 / L_1 / L_2$) heterogeneous behavioral mixture model, explain quantal-response likelihood synthesis (`QuantalLikelihoodSynthesizer`), trace the five bounded tempering controls of `likelihood_modulator.py`, and explain **credibility-weighted, echo-discounted `RelationalClaimOp` updates** (`_ClaimHistoryLedger`).
> 4. Trace incoming opponent commitment breaches and **cross-channel hypocrisy (`facade_reversal`)** inside `WorldMemoryAdapter`, plus zero-shared-state **`snapshot()` / `fork()`** cloning across both tracker and memory.
> 5. Compute and interpret action Bayes factors, total-variation belief shift, **`preview_utterance` & fragile-role identification risk (`_identification_risk`)**, Beta-Bernoulli approval propensities, prior-capacity-normalized entropy gating, and timeline credence write-back.

*In Chapter 1, we locked each participant inside its own physically isolated `WorldMemoryAdapter` (`canonarc.World.ephemeral()`), ensuring that Seat $i$ receives only the `public`, `group`, and `chain` events it is entitled to perceive. Now we open the hood of Seat $i$'s mind. As typed `epistemic_ops` stream in—a failed task here, a conditional vote, a spoken accusation, or a broken peace pledge there—how should Seat $i$ convert raw events into calibrated probabilities? More subtly: why is keeping a **single** probability distribution over hidden types—the standard textbook reflex in single-agent POMDPs—actually a strategic trap in multi-agent games?*

---

## 2.1 The Fundamental Duality: Private Truth vs. Public Defensibility

Put yourself in the shoes of an informed operative in a hidden-role game—for instance, Merlin in *Avalon*, who learns during Night 0 that Seat 2 and Seat 4 are undercover saboteurs, but will lose the entire game if the saboteurs figure out *who* Merlin is.

Suppose Round 1 begins. Nobody at the table has taken a single suspicious public action yet. Seat 2 proposes a team consisting of `{Seat 0, Seat 2}`. If you maintain only **one** belief distribution—your private posterior given everything you saw at Night 0—then in your mind, $P(\text{Seat 2 is Evil}) = 1.0$. Acting directly on that single belief table, you immediately slam the table and declare: *"Reject this team! Seat 2 cannot be trusted!"*

From a purely single-agent decision perspective, rejecting Seat 2 looks right. From a **multi-agent epistemic** perspective, you have just committed suicide. Why? Because to a neutral observer watching only the public table, Seat 2's prior probability of being Evil on Round 1 is just $2/5 = 0.40$—no higher than anyone else's! Even worse, to the **undercover saboteurs** (who *already know* Seat 2 is their partner!), your unprovoked hostility against a tainted Round-1 team screams that you hold secret night vision!

This example exposes a universal law of strategic interaction under asymmetric information:

> **The Dual-Perspective Principle**: Optimal action in an imperfect-information game requires knowing *both* **what is privately true** (to avoid walking into traps) *and* **what external observers currently believe**—both a neutral public spectator and any informed opposing coalition—to measure how exposed, surprising, or persuasive your own actions and arguments will look.

CounterArc embeds this duality directly into its representation of belief. Every `HeterogeneousBeliefTracker` (`runtime/belief_tracker.py`) maintains **two mandatory parallel exact finite distributions** (plus opt-in subgroup and projected-adversary spaces, Section 2.7) over the identical set of valid joint hidden-state assignments ("worlds") $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$:

1. **The Public Belief Space ($P_{\text{pub}}$)**: Initialized *only* with common-knowledge match parameters (such as the total count of each role, deck card, or stance label) and updated *exclusively* from `scope="public"` observations and public constraints. Think of $P_{\text{pub}}$ as a virtual **"Ideal Bayesian Spectator"** sitting beside the table with no private cards at all.
2. **The Focal Belief Space ($P_{\text{foc}}^{(i)}$)**: Initialized with Seat $i$'s private pins (`chain` and `group` knowledge from `EpistemicSeed.focal_space`) and updated from *both* public and private observations. Think of $P_{\text{foc}}^{(i)}$ as Seat $i$'s **"Private Inner Counsel"**—its best calibrated estimate of reality given everything Seat $i$ has ever seen.

```mermaid
flowchart LR
    PubObs["Public epistemic_ops\n(ActionLikelihoodOp, RelationalClaimOp,\nSubsetConstraintOp, MarkovTransitionOp)"] --> PubSpace["public_space (P_pub)\nVirtual Neutral Spectator:\n'What is publicly defensible?'"]
    PubObs --> FocSpace["focal_space (P_foc)\nPrivate Inner Counsel:\n'What is actually true?'"]
    PrivObs["Private Role/Card Pins,\nGroup Knowledge &\nPrivate epistemic_ops"] --> FocSpace

    PubSpace --> Shift["Public / Adversary Shift &\nFragile-Role Risk (Ch. 3)"]
    PubSpace --> Persuade["Audience Plausibility &\nUtterance Preview (Ch. 4)"]
    FocSpace --> Decision["Private Risk Evaluation &\nCalibrated Posteriors"]
```

> [!NOTE]
> **Exact Tabular Spaces and the `BeliefSpace` Protocol Seam**
> In 2-to-7-player strategic benchmarks, the number of valid hidden-type configurations $|\Omega|$ typically ranges from a few dozen to a few thousand worlds (for example, $60$ role deals in 5-player Avalon, $30$ hole-card pairs in Leduc Hold'em, or $12$ behavioral-style combinations in Decrypto). At this scale, tracking $\log P(\omega)$ **exactly** across every valid world $\omega \in \Omega$ inside `canonarc.tom.ConstraintSpace` takes microseconds in vectorized NumPy, introduces zero Monte Carlo sampling noise, and handles zero-probability logical deductions cleanly without particle depletion. Meanwhile, `EpistemicSeed` and `GroupSpaceSpec` type their space fields against the `canonarc.tom.BeliefSpace` protocol seam so future large-world graphical factor backends (`FactoredConstraintSpace`) can drop in cleanly without breaking Core contracts.

---

## 2.2 Hard Constraints, Binomial Counts, and Markovian Drift

How do $P_{\text{pub}}$ and $P_{\text{foc}}^{(i)}$ evolve as typed `ObservationEvent.epistemic_ops` arrive? `HeterogeneousBeliefTracker.apply_op` dispatches three exact structural operators directly onto `ConstraintSpace`:

### 1. Hard Cardinality Constraints (`SubsetConstraintOp`)
Suppose a 2-player mission team $S = \{\text{Seat 1}, \text{Seat 2}\}$ executes a task and reveals $k = 1$ sabotage card—or a public flop card `KS` is dealt in Leduc Hold'em, proving zero players hold `KS`. Any world $\omega \in \Omega$ violating the rule is **logically impossible**, no matter how charmingly anyone spoke. CounterArc expresses such logical rules via `SubsetConstraintOp` (translated into `canonarc.tom.SubsetCountConstraint`):

$$
c_{\min} \le \left| \{ j \in S : \omega_j \in T \} \right| \le c_{\max}.
$$

- Every world $\omega \in \Omega$ violating the inequality has its log-weight set permanently to $-\infty$ ($P(\omega) = 0$), and dead worlds are pruned (`prune_dead_worlds=True`) while surviving worlds renormalize in log-sum-exp form.
- Public constraints update `public_space`, every matching `group_space`, and `focal_space`; private `chain` constraints update `focal_space` only. Applying a hard constraint also resets the affected space's `_ClaimHistoryLedger` (Section 2.4), because new objective ground truth opens a fresh conversational regime!

### 2. Binomial Subset-Count Likelihoods (`SubsetCountLikelihoodOp`)
When an observed subset count $k$ is produced stochastically at per-target activation rate $q \in [0.01, 0.99]$ (for instance, undercover saboteurs who sabotage a mission with probability $q = 0.75$ and play deep cover otherwise), each world with $c \ge k$ targets receives exact binomial likelihood (and $0$ for $c < k$):

$$
L_{\text{binom}}(k \mid c) = \begin{cases} 0 & \text{if } c < k, \\ \dbinom{c}{k} q^k (1 - q)^{c - k} & \text{if } c \ge k. \end{cases}
$$

Like hard constraints, stochastic count evidence also resets `_ClaimHistoryLedger` on the updated spaces.

### 3. Latent-State Markov Transitions (`MarkovTransitionOp`)
In dynamic general-sum environments such as *Welfare Diplomacy*, hidden types are not fixed at Step 0—a cooperative neighbor can turn exploitative mid-game, or an aggressive rival can pivot toward disarmament. `MarkovTransitionOp` propagates matching belief spaces forward through a per-entity transition kernel or uniform `drift_rate` while optionally preserving logically eliminated states (`preserve_eliminated=True`) and holding pinned stationary entities fixed (`stationary_entities`, `focal_stationary_entities`).

---

## 2.3 Heterogeneous Behavioral Mixture Filtering ($L_0 / L_1 / L_2$), World-Conditioned Likelihoods, QBR, and Breaches

Structural constraints give us mathematical certainty when hard outcomes are revealed. Yet **most of a multi-agent match happens in between hard outcomes**: players propose committees, cast ballots, size bets, transmit clues, and make or break diplomatic promises—actions that *any* hidden type is legally allowed to take.

Drawing on Camerer, Ho, and Chong's (2004) Cognitive Hierarchy framework, `HeterogeneousBeliefTracker` models *each individual actor* $j \in \mathcal{N}$ as an **online adaptive mixture** of three distinct behavioral hypotheses:

| Component | Level | Behavioral Hypothesis ("Who is Actor $j$ being right now?") | Proper Unscaled Likelihood $L_k(a \mid \omega)$ |
| :--- | :---: | :--- | :--- |
| **Uniform Noise** | $L_0$ | Actor $j$ is confused, exploring, or picking uniformly among legal moves $A_{\text{legal}}$. | $L_0(a \mid \omega) = \dfrac{1}{\lvert A_{\text{legal}}\rvert}$ |
| **Public-Consensus Imitation** | $L_1$ | Actor $j$ is following the move expected from the *public* record alone (blending in or uninformed). | $L_1(a \mid \omega) = \max\bigl(\epsilon, \; \bar{L}_{\text{pub}}(\omega_j)\bigr)$ (strictly marginalized over `public_space`, never focal!) |
| **Private-Info Strategic** | $L_2$ | Actor $j$ is acting purposefully on private knowledge and strategic incentives. | $L_2(a \mid \omega) = \max\bigl(\epsilon, \; p_{\text{strat}}(a \mid \omega)\bigr)$ (flat or world-conditioned!) |

### 2.3.1 World-Conditioned Action Likelihoods & Retroactive Joint-World Inference

In classical single-entity likelihood tables, an action's likelihood depends only on the *actor's own label* $\omega_j$: $L_2(a \mid \omega_j)$. Now notice what that misses on Round 1 of *Avalon*!

Suppose `Seat 0` rejects a Round-1 team `{Seat 1, Seat 3}` before any quest has failed. Does rejecting `{Seat 1, Seat 3}` make `Seat 0` look like Merlin? **It depends on whether `{Seat 1, Seat 3}` actually contains a Spy in world $\omega$!**
- In a world $\omega$ where `{Seat 1, Seat 3}` is **tainted** ($c(\omega) \ge 1$ Spy on the team), Merlin rejects strongly ($p \approx 0.90$), whereas an uninformed Servant only rejects mildly.
- In a world $\omega$ where `{Seat 1, Seat 3}` is **clean** ($c(\omega) = 0$ Spies), Merlin almost never rejects ($p \approx 0.22$)!

CounterArc captures this exact joint-world coupling via **world-conditioned `ActionLikelihoodOp`** fields (`condition_entities` $E_{\text{cond}}$, `condition_labels` $L_{\text{cond}}$, `conditioned_label_likelihoods` $M[k, \ell]$):

1. **Per-World Conditioned Lookup (`_conditioned_lookup`)**: For each world $\omega \in \Omega$, Core counts how many conditioned entities hold a target label (clamped to $k_{\max} = \max_k M$):
   $$
   c(\omega) = \text{clip}\!\left(\sum_{e \in E_{\text{cond}}} \mathbb{I}[\omega_e \in L_{\text{cond}}], \; 0, \; k_{\max}\right), \qquad L_2(a \mid \omega) = \max\bigl(\epsilon, \; M[c(\omega), \omega_j]\bigr).
   $$
2. **Zero-Leak Public $L_1$ Marginalization (`_public_conditioned_by_label`)**: To prevent focal secrets from ever leaking into the consensus component $L_1$, Core constructs $L_1$ strictly by marginalizing $M[c(\omega), \omega_j]$ over **`self.public_space`** probabilities $p^{\text{pub}}_\omega$:
   $$
   \bar{L}_{\text{pub}}[\ell] = \max\!\left(\epsilon, \; \frac{\sum_{\omega : \omega_j = \ell} p^{\text{pub}}_\omega \, M[c(\omega), \ell]}{\sum_{\omega : \omega_j = \ell} p^{\text{pub}}_\omega}\right)
   $$
   (falling back to $\text{mean}_k M[k, \ell]$ if a label has zero public support).
3. **Two Profound Strategic Consequences**:
   - **Immediate Adversary Exposure on Round 1**: Because the opposing Spy coalition (`projected:informed_evil`) *already knows* $c(\omega) = 1$ for their own teammate on `{Seat 1, Seat 3}`, rejecting a tainted Round-1 team spikes Merlin's posterior **much more sharply in `projected:informed_evil` than in `public_space`**—letting Merlin *feel* the Assassin's gaze even before the first quest!
   - **Retroactive Inference Across Joint Worlds**: Because `public_space` stores full joint log-weights over $\Omega$, rejecting `{Seat 1, Seat 3}` on Round 1 shifts mass onto worlds where *both* (`Seat 0 = Merlin` **and** `Seat 3 = Spy`). Two turns later, when Quest 1 fails and a hard `SubsetConstraintOp` proves `Seat 3 = Spy`, worlds with `Seat 3 = Good` vanish—and **`Seat 0`'s Merlin posterior jumps retroactively** from that Round-1 vote!

### 2.3.2 Quantal-Response Behavioral Likelihood Synthesis (`QuantalLikelihoodSynthesizer`)

When a plugin knows each hidden type's payoff matrix $u(a, \ell)$ rather than hand-crafted probabilities, CounterArc provides a domain-general **Quantal Best Response (QBR)** utility in `core/qbr.py` (`QuantalLikelihoodSynthesizer`). Given a utility table $u(a, \ell)$ over legal actions $a \in A_{\text{legal}}$ and latent labels $\ell \in \mathcal{L}$ with rationality precision $\lambda \ge 0$ (default $3.0$), a logit quantal-response actor chooses each action with stabilized, floor-protected softmax probability:

$$
p_{\text{QBR}}(a \mid \ell) = \frac{\max\!\bigl(\epsilon, \; \exp(\lambda (u(a, \ell) - u^{\ast}_\ell)) / Z_\ell\bigr)}{\sum_{a' \in A_{\text{legal}}} \max\!\bigl(\epsilon, \; \exp(\lambda (u(a', \ell) - u^{\ast}_\ell)) / Z_\ell\bigr)}, \qquad u^{\ast}_\ell = \max_{a' \in A_{\text{legal}}} u(a', \ell).
$$

### 2.3.3 Incoming Opponent Commitment Breaches and Cross-Channel Hypocrisy (`WorldMemoryAdapter`)

In strategic games with communication, an actor's **actions relative to their own prior promises**—and **contradictions between their private bilateral promises and public speeches**—carry far stronger evidential signal than bare actions alone.

`WorldMemoryAdapter` (`runtime/memory.py`) tracks incoming opponent commitments and hypocrisy automatically in two ways:
1. **Commitment Extraction (`CommitmentParser`)**: Whenever any visible `ObservationEvent` carries `utterance_text` or a `CommitmentObservedOp`, `CommitmentParser` extracts structured `CommitmentRecord`s (and delegates stance extraction to `core.epistemic_ir.extract_relational_stances`) and indexes them per `(actor_id, channel_scope)` in `_active_commitments`.
2. **Action Commitment Breaches (`kind="commitment_breach"`)**: Whenever a later `ActionLikelihoodOp` from a non-focal seat carries typed `commitment_effects`, `WorldMemoryAdapter._check_action_effects` delegates to `canonarc.tom.ContradictionDetector(self.timeline, require_same_predicate=True).detect_commitment_breaches(...)`. If the actor reversed polarity (`affirm` $\leftrightarrow$ `deny`, `include` $\leftrightarrow$ `exclude`) with zero intervening justifying episodes, the prior commitment is retired and an **`OpponentBreachEvent(kind="commitment_breach")`** is emitted.
3. **Cross-Channel Hypocrisy (`kind="facade_reversal"`)**: Whenever a non-focal actor states opposite polarities on the same `(predicate, target_ids)` across *different* channel scopes (for example, pledging peace in a private bilateral `group` room and denouncing the same neighbor at the `public` summit!), `_detect_cross_channel_reversals` invokes `ContradictionDetector.detect_facade_reversals(...)`, retires the earlier pledge, and emits **`OpponentBreachEvent(kind="facade_reversal")`**!
4. **Live Breach Telemetry**: `CounterArcAgent.observe` forwards every breach event to `tracker.record_breach(actor_id)`, updating per-space breach counters inside `_ActionHistoryLedger` so both `likelihood_modulator.py` (`actor_breach_count`, `actor_breach_rate`, `broke_recent_commitment`) and `apply_relational_claim` (Section 2.4) immediately discount treacherous speakers!

### 2.3.4 Core Modulation Invariants and the Five Tempering Controls (`likelihood_modulator.py`)

Three immutable **Core belief-modulation invariants** protect `HeterogeneousBeliefTracker`:
1. **Forced-Action Skipping**: Whenever `len(legal_actions) == 1` (unless `force_likelihood_update=True`), Core skips the likelihood update automatically—a forced move carries zero voluntary choice signal.
2. **Likelihood Floor ($\epsilon = 10^{-3}$) & Strictly Public $L_1$**: Soft behavioral models never assign probability zero to a legal move. Whenever only a single likelihood dictionary is supplied (or `public` and `strategic` maps are identical), Core synthesizes $L_1$ strictly from `public_space` via $L_1(\omega) = 0.5\,\bar{\ell}_{\text{pub}} + 0.5\,L_2(\omega)$.
3. **Core-Owned Normalization + Bounded Evolvable Tempering (`likelihood_modulator.py`)**: Core keeps raw $(L_0, L_1, L_2)$ strictly unscaled for Bayesian model averaging, supplies 32 rolling per-space telemetry features from `_ActionHistoryLedger` (counts, shares, novelty, repeat flags, `actor_reliability`, `table_reliability`, `table_surprise`, `consensus_excess`, `choice_freedom`, `space_entropy`, `is_actor_pinned`, `likelihood_spread`, `likelihood_tv_from_uniform`, P1 breach telemetry, and `domain_context`), captures up to 64 focal modulation records for offline OPE replay (Chapter 7), and clamps the five bounded controls returned by `modulate_observation(payload)`:
   - **`evidence_sharpness` ($\gamma \in [0.0, 4.0]$, default $1.0$)**: Power-tempering exponent on the blended step likelihood.
   - **`strategic_bias` ($\tau \in [0.25, 4.0]$, default $1.0$)**: Multiplicative tilt on the $L_2$ strategic mixture weight before renormalizing.
   - **`noise_blend` ($\eta \in [0.0, 0.95]$, default $0.0$)**: Convex blend toward uniform $L_0$ noise.
   - **`mixture_decay` ($\delta \in [0.0, 0.50]$, default $0.0$)**: Convex pull of the actor's online weights $w_j$ back toward the prior $w^{(0)}$ before updating—re-opening $L_2$ credence rapidly after a betrayal.
   - **`label_multipliers` ($\{m_\ell \in [0.10, 10.0]\}$)**: Optional per-label multiplicative tilt on $L_2$, **mean-normalized by Core** over supported worlds ($\tilde{L}_2(\omega) = \max(\epsilon, L_2(\omega) m_{\omega_j} \cdot \bar{L}_2 / \overline{L_2 m})$) so evolving code cannot distort $L_2$'s average scale relative to $L_0$ and $L_1$.

### 2.3.5 Tempered Marginalized World Update & Online Model Averaging ($w_j$)

Given `mixture_decay` $\delta$, Core forms decayed weights $\bar{w}_{j,k} = (1 - \delta) w_{j,k} + \delta w^{(0)}_k$, applies `strategic_bias` $\tau$ to obtain renormalized tilted weights $(\tilde{w}_{j,0}, \tilde{w}_{j,1}, \tilde{w}_{j,2}) = \frac{(\bar{w}_{j,0}, \; \bar{w}_{j,1}, \; \tau \bar{w}_{j,2})}{\bar{w}_{j,0} + \bar{w}_{j,1} + \tau \bar{w}_{j,2}}$, mixes the three components, blends with uniform noise $\eta$, floors at $\epsilon$, and raises to sharpness $\gamma$:

$$
L_{\text{raw}}(a \mid \omega) = \tilde{w}_{j,0} L_0(a \mid \omega) + \tilde{w}_{j,1} L_1(a \mid \omega) + \tilde{w}_{j,2} \tilde{L}_2(a \mid \omega),
$$

$$
L(a \mid \omega) = \max\!\Bigl(\epsilon, \; (1 - \eta)\,L_{\text{raw}}(a \mid \omega) + \eta\,L_0(a \mid \omega)\Bigr)^{\gamma}, \qquad \log P'(\omega) = \log P(\omega) + \log \max\bigl(\epsilon, L(a \mid \omega)\bigr) - \log Z.
$$

Right *before* updating the world distribution, each space updates its own actor profile $w_j$ by **Bayesian model averaging** against the **pre-update prior** $P(\omega)$ using the **unscaled** components $(L_0, L_1, L_2)$:

$$
E_k(a) = \sum_{\omega \in \Omega} P(\omega) \, L_k(a \mid \omega), \qquad w'_{j,k} = \frac{\bar{w}_{j,k} \, E_k(a)}{\sum_{m=0}^{2} \bar{w}_{j,m} \, E_m(a)}.
$$

> [!WARNING]
> **Subtlety: Why Compute $E_k(a)$ Against the *Prior* $P(\omega)$ Rather Than the Posterior $P'(\omega)$?**
> In sequential Bayesian filtering, marginal model evidence must always be evaluated *out-of-sample* against the distribution *before* conditioning on $a$. Updating $P \to P'$ using $a$ first and then scoring $E_k(a)$ on $P'$ double-counts $a$—artificially inflating confidence in whichever component pulled the posterior hardest (confirmation bias!). Evaluating $E_k(a)$ on the pre-update prior guarantees mathematically sound sequential Bayesian model comparison.

> **Worked Numerical Walkthrough: A 3-Seat Toy World From Night 0 to Round 1**
> Imagine a miniature 3-seat game (`S0`, `S1`, `S2`) with **two Loyalists (`G`) and one Saboteur (`E`)**. There are only $|\Omega| = 3$ possible worlds: $\omega_0 = (\text{E}, \text{G}, \text{G})$, $\omega_1 = (\text{G}, \text{E}, \text{G})$, and $\omega_2 = (\text{G}, \text{G}, \text{E})$.
>
> **Step 0 (Initialization for Focal Agent `S0`, who is Loyal `G`)**:
> - **Public Space ($P_{\text{pub}}$)**: $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3}) \approx (0.333, 0.333, 0.333)$.
> - **Focal Space ($P_{\text{foc}}^{(\text{S0})}$)**: pins $\omega_{\text{S0}} = \text{G} \implies (0.000, 0.500, 0.500)$.
>
> **Step 1 (Soft Observation — `S1` Casts a Suspicious `reject` Vote under Neutral Tempering $\gamma = 1, \tau = 1, \eta = 0, \delta = 0$)**:
> Suppose legal moves are `{approve, reject}` ($L_0 = 0.50$), public consensus expects `approve` ($L_1(\text{reject} \mid \text{G}) = L_1(\text{reject} \mid \text{E}) = 0.10$), while strategic play gives $L_2(\text{reject} \mid \text{G}) = 0.10$ and $L_2(\text{reject} \mid \text{E}) = 0.80$. Initially $w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$.
>
> 1. *Updating `S1`'s behavioral profile $w_{\text{S1}}$ against `S0`'s focal prior $(0, 0.5, 0.5)$*:
>    - $E_0 = 0.50$, $E_1 = 0.10$, $E_2 = 0.5(0.80) + 0.5(0.10) = 0.45$ (sum $= 1.05$).
>    - $w'_{\text{S1}} = (0.50/1.05, \; 0.10/1.05, \; 0.45/1.05) \approx (0.476, \; 0.095, \; 0.429)$.
> 2. *Updating world probabilities using pre-update $w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$*:
>    - If `S1` is `E` ($\omega_1$): $L(\text{reject} \mid \omega_1) = \frac{1}{3}(0.50 + 0.10 + 0.80) \approx 0.467$.
>    - If `S1` is `G` ($\omega_0, \omega_2$): $L(\text{reject} \mid \omega) = \frac{1}{3}(0.50 + 0.10 + 0.10) \approx 0.233$.
>    - **Focal Space**: $P'_{\text{foc}} \propto (0, \; 0.5 \times 0.467, \; 0.5 \times 0.233) \implies \mathbf{(0.000, \; 0.667, \; 0.333)}$.
>    - **Public Space**: $P'_{\text{pub}} \propto (\frac{1}{3} \times 0.233, \; \frac{1}{3} \times 0.467, \; \frac{1}{3} \times 0.233) \implies \mathbf{(0.250, \; 0.500, \; 0.250)}$.
>
> **Step 2 (Hard `SubsetConstraintOp` — Team `{S0, S2}` Reveals $1$ Sabotage Card!)**:
> World $\omega_1$ violates $|\{j \in \{\text{S0}, \text{S2}\} : \omega_j = \text{E}\}| \ge 1$ and is pruned permanently in both spaces:
> - **Public Space**: $P''_{\text{pub}} = \mathbf{(0.500, \; 0.000, \; 0.500)}$.
> - **Focal Space**: $P''_{\text{foc}} = \mathbf{(0.000, \; 0.000, \; 1.000)}$ (`S0` knows with $100\%$ certainty that `S2` is Evil—*and* knows via $P''_{\text{pub}}$ that the table still views `S0` as a $50\%$ suspect!).

![Online L0/L1/L2 Behavioral Simplex Filtering and Dual-Space Epistemic Divergence](figures/ch02_behavioral_simplex.svg)

*Reading Figure 2.1*: Panel **(a)** illustrates how online Bayesian model averaging moves an actor's mixture profile $w_j \in \Delta^2$ outward from the neutral prior $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ toward $L_2$ (blue, sharpening future updates), $L_1$ (teal, discounting consensus echoing), or $L_0$ (amber, muting erratic noise). Panel **(b)** plots the exact marginal trajectories $P_{\text{foc}}^{(\text{S0})}(\text{S2}=\text{Evil})$ versus $P_{\text{pub}}(\text{S2}=\text{Evil})$ from our 3-seat walkthrough above—making the shaded **Exposure Gap** ($0.50$ at Step 2) visually concrete.

---

## 2.4 Speech-to-Belief Updating: Credibility-Weighted & Echo-Discounted `RelationalClaimOp`

Actions are not the only source of evidence at a table—**spoken accusations and vouches** also move beliefs, *provided* we account for three pitfalls of natural-language cheap talk:
1. **Asymmetric speaker honesty**: An informed ally (e.g., Merlin) accusing a target is mild positive evidence that the target holds `target_labels`, whereas an undercover adversary accusing a target is mildly *anti-correlated* with the target's true label, and an uninformed speaker merely echoes what the public already believes!
2. **Repetition and bandwagon echo**: If Seat 1 repeats *"Seat 3 is Evil"* four times—or three seats parrot the exact same accusation—naive Bayesian updating would quadruple-count the same zero-new-evidence claim!
3. **Treacherous speakers**: A speaker with a high commitment-breach rate $r_{\text{breach}}(s)$ should carry correspondingly less verbal credibility.

CounterArc solves all three cleanly inside `HeterogeneousBeliefTracker.apply_relational_claim` (`runtime/belief_tracker.py`, gated by `enable_claim_updates=True` and ablatable via `--disable-claim-updates`):

1. **Joint Speaker $\times$ Target Likelihood (`_relational_claim_likelihoods`)**: Given a `RelationalClaimOp` from `speaker_id` about `target_id` with target label set $L_{\text{target}}$, informed speaker likelihood pairs $(p^+_s, p^-_s)$ for $s \in I$, and uninformed speaker labels $U$:
   - Let $p_{\text{pub}} = P_{\text{pub}}(\text{target} \in L_{\text{target}})$ be anchored **strictly to `public_space`** (so focal secrets never leak into uninformed speakers' likelihoods) and $m(\omega) = \mathbb{I}[\omega_{\text{target}} \in L_{\text{target}}]$.
   - For informed speaker labels $s \in I$: $L_{\text{raw}}(s, 1) = p^+_s$ and $L_{\text{raw}}(s, 0) = p^-_s$.
   - For uninformed speaker labels $s \in U$: the speaker cannot distinguish $m=1$ from $m=0$, so both receive the publicly marginalized baseline:
     $$
     u = \max\!\left(\epsilon, \; p_{\text{pub}} \cdot \frac{1}{|I|}\sum_{j \in I} p^+_j + (1 - p_{\text{pub}}) \cdot \frac{1}{|I|}\sum_{j \in I} p^-_j\right).
     $$
   Notice what this joint likelihood does automatically: in `projected:informed_evil` (where Spies already know $m(\omega)$ for every seat!), a speaker who repeatedly accuses true Spies and vouches for true Loyalists automatically shifts the adversary's posterior onto **informed speaker labels** (e.g., Merlin)!
2. **Self-Repetition, Echo Discounting, and Breach Credibility (`_ClaimHistoryLedger`)**: Each space maintains its own isolated `_ClaimHistoryLedger` counting $k_{\text{self}}$ (prior identical `(speaker, target, polarity)` claims) and $k_{\text{echo}}$ (prior table-wide `(target, polarity)` claims since the last hard constraint). With geometric decay factors $\gamma_{\text{self}} = 0.25$ and $\gamma_{\text{echo}} = 0.50$, and speaker breach rate $r_{\text{breach}}(s) = \text{clamp}(\text{breaches}_s / \max(1, \text{actions}_s), 0, 1)$, the effective log-likelihood exponent is:
   $$
   w = \gamma_{\text{self}}^{k_{\text{self}}} \cdot \gamma_{\text{echo}}^{k_{\text{echo}}} \cdot \bigl(1 - r_{\text{breach}}(\text{speaker})\bigr), \qquad L_{\text{eff}}(\omega) = \max\!\Bigl(\epsilon, \; \exp\bigl(w \ln L_{\text{raw}}(\omega)\bigr)\Bigr).
   $$
   First-time claims by a credible speaker apply full weight ($w = 1$); a speaker's second repeat drops to $w = 0.25 \times 0.50 = 0.125$; a chronic oath-breaker ($r_{\text{breach}} \to 1$) is automatically muted ($w \to 0$)!

---

## 2.5 Online Approval Propensity ($\alpha_j$), Snapshotting (`fork()`), and Diagnostic Signals

### 1. Online Approval Propensity ($\alpha_j$)
To predict whether a proposed team or motion will pass a vote (Chapter 3), CounterArc tracks a Laplace-smoothed **Beta-Bernoulli approval propensity** per actor from `ActionLikelihoodOp.approval` (with $\text{Beta}(1, 1)$ prior):

$$
\alpha_j = \frac{a_0 + s_j}{a_0 + b_0 + s_j + f_j}.
$$

### 2. Zero-Shared-State Snapshotting and Forking (`snapshot()`, `restore()`, `fork()`)
CounterArc supports exact counterfactual previewing (Chapter 4's `preview_utterance`) and exact game-tree prefix caching (Chapter 9's 288-infoset Leduc `NashConv`) through lightweight, zero-shared-state snapshots on **both** runtime state owners:
- **`HeterogeneousBeliefTracker.snapshot()` / `restore()` / `fork()`**: `TrackerSnapshot` copies all `ConstraintSpace`s, `_ManagedGroupSpace`s, actor states, action ledgers, and claim ledgers while sharing only immutable config and `SandboxedSlotRunner`.
- **`WorldMemoryAdapter.snapshot()` / `restore()` / `fork()`**: `MemorySnapshot` captures `timeline_id`, `head_step`, commitments, and ledgers; `fork()` creates a structurally shared copy-on-write branch via `self.timeline.branch(head_step, ...)` on `self.world`, while `restore()` calls `rollback_to(head_step)` (automatically branching on `TimelineBranchConflictError` to preserve child branches).
- **`CounterArcAgent.fork()`**: Combines both forks and rebuilds `coordinator`, `planner`, `persuasion`, `selector`, and `speech` cleanly onto the cloned state.

### 3. Five Core Diagnostic Quantities
`HeterogeneousBeliefTracker` distills its exact log-weight tables into five diagnostic signals consumed across Chapters 3, 4, and 7:

1. **Belief Shift ($\text{TV}$) and Self-Exposure Shift (`self_exposure_shift`)**: Cloning the target space into a scratch copy (`preview_public` / `preview_space`), Core computes average per-entity total-variation distance:
   $$
   \text{TV}(P, Q) = \frac{1}{|\mathcal{N}|} \sum_{i \in \mathcal{N}} \frac{1}{2} \sum_{\ell \in \mathcal{L}} \left| P_i(\ell) - Q_i(\ell) \right| \in [0, 1],
   $$
   and augments it with a non-negative self-role disclosure term over `exposure_labels` $\mathcal{L}_{\text{exp}}$:
   $$
   \Delta_{\text{exp}}(a) = \text{TV}(P_{\text{pub}}, P'_{\text{pub}}) + \sum_{\ell \in \mathcal{L}_{\text{exp}}} \max(0, P_{\text{foc}}(a_{\text{actor}} = \ell)) \cdot \max\!\Bigl(0, \; P'_{\text{pub}}(a_{\text{actor}} = \ell) - P_{\text{pub}}(a_{\text{actor}} = \ell)\Bigr).
   $$
2. **Fragile-Role Identification Risk (`_identification_risk`) & Utterance Preview (`preview_utterance`)**: For any set of fragile hidden labels $L_{\text{frag}}$ (such as `("Merlin",)`), the worst-case expected probability across observer spaces $\mathcal{O}$ (`adversary_observer` group spaces if present, else `("public",)`) that an observer correctly guesses who holds $L_{\text{frag}}$ is:
   $$
   p_{\text{id}} = \text{clamp}\!\left(\max_{S \in \mathcal{O}} \sum_{e \in \mathcal{N}} \max\!\bigl(0, P_{\text{foc}}(e \in L_{\text{frag}})\bigr) \cdot \max\!\bigl(0, P_S(e \in L_{\text{frag}})\bigr), \; 0, \; 1\right).
   $$
   Before speaking (Chapter 4), **`tracker.preview_utterance(claims, fragile_labels, audience_space)`** forks the tracker, applies the candidate's `RelationalClaimOp`s hypothetically (`is_preview=True`), and returns an **`UtterancePreview`** containing `audience_shift`, `audience_alignment_delta` ($\Delta(1 - \text{TV}(P_{\text{foc}}, P_{\text{aud}}))$), `public_plausibility`, `identification_before`, `identification_after`, and `identification_delta`!
3. **Action Bayes Factor (`action_bayes_factor`)**:
   $$
   \text{BF}(a; \mathcal{L}_+, \mathcal{L}_-) = \frac{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_+)}[L(a \mid \omega)]}{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_-)}[L(a \mid \omega)]}.
   $$
4. **Prior-Capacity-Normalized Entropy ($H_{\text{cap}}$)**: Normalized against initial public support $M_0 = \max(2, |\text{supp}(S_{\text{pub}, 0})|)$ (so eliminating worlds reduces $H_{\text{cap}}$ monotonically):
   $$
   H_{\text{cap}}(P) = \text{clamp}\!\left(-\frac{1}{\log M_0} \sum_{\omega \in \Omega : P(\omega) > 0} P(\omega) \log P(\omega), \; 0, \; 1\right),
   $$
   gating `maybe_infer_actor_goals` (`canonarc.tom.infer_actor_goals`) when $H_{\text{cap}}(P_{\text{foc}}) \ge 0.70$.
5. **Timeline Credence Write-Back**: `write_role_credences` commits `focal_space` marginals as `EpistemicUpdate` records at `finish_match`, and `revise_trust_credences` updates dyadic trust edges $(i \to j)$ to match $\alpha_j$.

---

## 2.6 Beyond Duality: Opt-In Subgroup and Adversary Belief Lattices (`--group-spaces`)

What happens when a game introduces an **intermediate coalition or bilateral channel** $G \subset \mathcal{N}$ ($1 < |G| < |\mathcal{N}|$) whose members share common-knowledge `scope="group"` facts while Seat $i$ *additionally* holds `scope="chain"` secrets unseen even by its teammates in $G$—or when Seat $i$ wants to simulate an opposing coalition's beliefs directly?

Three strategic examples illustrate why intermediate spaces arise naturally:
1. **Fragile-Role Adversary Projection (*Avalon*, Chapter 8)**: Informed Spies share `group:informed_evil`, while Merlin registers `projected:informed_evil` (`role="adversary_observer"`)—pinning *only* the Spies visible to Merlin so even under `Mordred` or `Oberon` zero secret cards ever leak into the projection!
2. **Bilateral Diplomatic Channels (*Welfare Diplomacy*, Chapter 9)**: Two sovereign powers communicating over `press:<a>-<b>` share bilateral pledges and channel-scoped beliefs (`channel:<a>_<b>`) distinct from the public `summit` and distinct from private `chain` cabinet directives.
3. **Three-Tier Pragmatic Encryption (*Decrypto*, Chapter 9)**: Eavesdropper Eve sees only public clue history ($\mathcal{I}_{\text{pub}}$); Decryptor Bob shares the four secret `scope="group"` keywords with Alice (`group:encoder|decoder`); Encryptor Alice additionally holds the active round's `scope="chain"` 3-digit code ($\mathcal{I}_{\text{foc}}^{(\text{Alice})}$).

### 2.6.1 The Strict Nesting Criterion and `--group-spaces` Modes

Along the nested information lattice $\mathcal{I}_{\text{pub}} \subseteq \mathcal{I}_G \subseteq \mathcal{I}_{\text{foc}}^{(i)}$, an own-coalition space $P_G$ carries non-redundant information **if and only if strict double inclusion holds** ($\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}$), or when mid-match `scope="group"` observations will split $P_G$ from $P_{\text{pub}}$ (`keep_when_equal=True`). CounterArc formalizes auxiliary spaces via domain-agnostic **`GroupSpaceSpec`** descriptors gated by `group_space_mode` (`--group-spaces {off,own,all}`; CLI default `"all"`, with package defaults `"all"` on Avalon, `"own"` on Welfare Diplomacy, and `"off"` on Decrypto/Leduc):

| `--group-spaces` Mode | Registered Spaces | Update Visibility & Collapse Rule |
| :--- | :--- | :--- |
| **`off`** | `public_space`, `focal_space` | Pure dual-space tracker; zero auxiliary spaces allocated. |
| **`own`** | `+ kind="own"` member spaces ($i \in G$) | Updated on `scope="public"` and `scope="group"` events where $G \subseteq \text{event.group\_members}$ (**never** `scope="chain"`). Pruned automatically if $P_G = P_{\text{pub}}$ or $P_G = P_{\text{foc}}$ unless `keep_when_equal=True`. |
| **`all`** | `+ kind="own"` and `kind="projected"` ($i \notin G'$) | Also registers external/adversary spaces (`role="adversary_observer"`) constructed strictly from Seat $i$'s POV-legal knowledge. |

### 2.6.2 Four Architectural Safeguards Against Multi-Space Pitfalls

1. **Per-Space Isolated Behavioral Weights, Action Ledgers, and Claim Ledgers**: Every `_ManagedGroupSpace` maintains its **own isolated `ActorBeliefState` table $w_j^{(G)}$, `_ActionHistoryLedger`, and `_ClaimHistoryLedger`** (with `observer_id=spec.space_id`), guaranteeing **bit-for-bit identical** $P_G$ tables across all members of $G$ even under arbitrary evolved `likelihood_modulator.py` rules.
2. **POV-Strict Zero-Leak Projections**: Projected adversary spaces pin *only* facts already known in Seat $i$'s own `focal_space` (never peaking at hidden cloaks like `Mordred` or unseen `Oberon` partitions, Chapter 8.2).
3. **Symbolic-Only Consumption (Zero LLM Prompt Bloat)**: `FrontierActionSelector` keeps the LLM prompt strictly dual-table (`public` and `focal`), consuming `group_spaces` inside the symbolic math layers (`SpeculativeSignalingPlanner`, `CrediblePersuasionFramer`, and `preview_utterance`).
4. **Scale-Preserving Convex Exposure Blending**: Adversary-observer exposure is combined via a convex blend $(1 - \beta)\Delta_{\text{pub}} + \beta \max_{G'} \Delta_{G'}$ ($\beta \in [0, 1]$) rather than additive stacking, keeping Core's credal-interval Pareto shield calibrated.

---

## 2.7 Summary

Chapter 2 equipped each isolated agent with a **calibrated, multi-perspective, forkable Bayesian mind**:
- **`public_space` ($P_{\text{pub}}$)**, **`focal_space` ($P_{\text{foc}}^{(i)}$)**, and opt-in **`group_spaces` ($P_G$, `--group-spaces {off,own,all}`)** track spectator, private, coalition, and projected adversary posteriors with isolated per-space mixture weights, action ledgers, and claim ledgers—cloneable in zero-shared-state via `TrackerSnapshot` / `fork()` and `MemorySnapshot` / `fork()`.
- **Hard `SubsetConstraintOp`s**, **binomial `SubsetCountLikelihoodOp`s**, **`MarkovTransitionOp`s**, and **world-conditioned `ActionLikelihoodOp`s** handle exact logic, stochastic counts, latent-state drift, immediate Round-1 adversary exposure, and retroactive inference across joint worlds.
- **Soft $L_0/L_1/L_2$ behavioral mixtures**—fed by **`QuantalLikelihoodSynthesizer`**, **incoming opponent commitment-breach & cross-channel hypocrisy (`facade_reversal`) telemetry**, and five bounded **`likelihood_modulator.py`** controls—plus **credibility-weighted, echo-discounted `RelationalClaimOp` updates** extract calibrated signal from both moves and speech without falling for repetition or betrayal.
- **Approval propensities ($\alpha_j$)**, **self-exposure shifts**, **`preview_utterance` / `_identification_risk`**, **Bayes factors**, and **prior-capacity-normalized entropy** translate raw world probabilities into actionable strategic signals.

Knowing the odds, however, is still passive. Turning epistemic spaces into silent coalition coordination, speculative signaling lookahead with fragile-role survival discounting, and Pareto-shielded action selection is the subject of **Chapter 3**.

---

## Theoretical & Bibliographic Notes

- **Cognitive Hierarchy & Quantal Response Equilibrium**: Dale O. Stahl & Paul W. Wilson (*Games and Economic Behavior*, 1995) and Colin F. Camerer, Teck-Hua Ho, & Juin-Kuan Chong (*"A Cognitive Hierarchy Model of Games"*, *QJE*, 2004) motivated the $L_0/L_1/L_2$ behavioral decomposition; Richard D. McKelvey & Thomas R. Palfrey (*"Quantal Response Equilibria for Normal Form Games"*, *GEB*, 1995) formalized the logit quantal-response model underlying `QuantalLikelihoodSynthesizer`.
- **Cheap Talk, Testimony & Credibility**: Vincent P. Crawford & Joel Sobel (*"Strategic Information Transmission"*, *Econometrica*, 1982) analyzed why cheap talk carries partial, state-dependent signal when sender and receiver preferences misalign—directly motivating CounterArc's speaker-role-conditioned, breach-weighted, echo-discounted `RelationalClaimOp`.
- **Bayesian Evidence & Laplace Smoothing**: Harold Jeffreys (1939) and Robert E. Kass & Adrian E. Raftery (*JASA*, 1995) established Bayes factors; Pierre-Simon Laplace's Rule of Succession corresponds directly to the $\text{Beta}(1, 1)$ posterior predictive approval propensity.

---

## Exercises

1. **Conceptual (Dual-Space Contamination & Public $L_1$ Marginalization)**:
   - *(a)* Suppose a bug caused `observe()` to apply a private Night-0 vision event (`scope="chain"`) to *both* `focal_space` and `public_space`. Walk through what happens when Merlin evaluates `tracker.self_exposure_shift(a)` on Round 1.
   - *(b)* In a world-conditioned `ActionLikelihoodOp`, why must `_public_conditioned_by_label` marginalize $M[c(\omega), \ell]$ over `public_space` rather than `focal_space` when building $L_1$?
2. **Analytical (Retroactive Joint-World Inference)**: Consider two worlds $\omega_A = (\text{Merlin}, \text{Spy})$ and $\omega_B = (\text{Servant}, \text{Spy})$, plus $\omega_C = (\text{Merlin}, \text{Good})$ and $\omega_D = (\text{Servant}, \text{Good})$ with equal prior $0.25$ each. Seat 0 rejects Seat 1's team on Round 1 under conditioned likelihoods $M[\text{tainted}, \text{Merlin}] = 0.90$, $M[\text{clean}, \text{Merlin}] = 0.10$, and $M[\cdot, \text{Servant}] = 0.50$.
   - *(a)* Compute $P(\text{Seat 0} = \text{Merlin})$ immediately after Round 1 (before knowing Seat 1's side).
   - *(b)* Now apply a hard `SubsetConstraintOp` proving Seat 1 is a Spy (eliminating $\omega_C, \omega_D$). Compute the new posterior $P(\text{Seat 0} = \text{Merlin})$ and verify how much it jumped retroactively!
3. **Analytical (Echo Discounting & Breach Credibility)**: Under `apply_relational_claim` ($\gamma_{\text{self}} = 0.25, \gamma_{\text{echo}} = 0.50$), compute the log-likelihood weight $w$ when:
   - *(a)* Credible Seat 1 ($r_{\text{breach}} = 0$) makes a brand-new accusation against Seat 3 ($k_{\text{self}} = 0, k_{\text{echo}} = 0$).
   - *(b)* Seat 1 repeats the exact same accusation on the next turn ($k_{\text{self}} = 1, k_{\text{echo}} = 1$).
   - *(c)* Seat 2 (who broke 1 out of 2 past commitments, $r_{\text{breach}} = 0.5$) echoes Seat 1's accusation ($k_{\text{self}} = 0, k_{\text{echo}} = 2$).
4. **Analytical (Hand Calculation of $\text{TV}$ Shift and `mixture_decay`)**:
   - *(a)* Using the 3-seat walkthrough in Section 2.3, compute $\text{TV}(P_{\text{pub}}, P'_{\text{pub}})$ between $P_{\text{pub}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ and $P'_{\text{pub}} = (0.25, 0.50, 0.25)$.
   - *(b)* Suppose $w_j = (0.05, 0.90, 0.05)$ and `likelihood_modulator.py` returns `mixture_decay = 0.20` with uniform prior $w^{(0)} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ after an opponent breach. Compute $\bar{w}_j$.

---

## Implementation Pointers

- Dual- and multi-space heterogeneous tracker, conditioned likelihoods, `RelationalClaimOp`, `UtterancePreview`, `TrackerSnapshot`, `fork()`: [`src/counterarc/runtime/belief_tracker.py`](../../src/counterarc/runtime/belief_tracker.py)
- Private memory (`World.ephemeral()`), `MemorySnapshot`/`fork()`, `CommitmentParser`, opponent commitment-breach and cross-channel `facade_reversal` detection: [`src/counterarc/runtime/memory.py`](../../src/counterarc/runtime/memory.py)
- Quantal-response behavioral likelihood synthesis (`QuantalLikelihoodSynthesizer`): [`src/counterarc/core/qbr.py`](../../src/counterarc/core/qbr.py)
- Evolvable likelihood modulation slot contract (`likelihood_modulator.py`): [`src/counterarc/core/genome_schema.py`](../../src/counterarc/core/genome_schema.py)
- Belief-filter, modulation-invariant, breach-tracking, QBR, group-space, and epistemic-exposure test suites: [`tests/test_heterogeneous_belief_filter.py`](../../tests/test_heterogeneous_belief_filter.py), [`tests/test_belief_modulation_invariants.py`](../../tests/test_belief_modulation_invariants.py), [`tests/test_opponent_commitment_breaches.py`](../../tests/test_opponent_commitment_breaches.py), [`tests/test_qbr_and_calibration.py`](../../tests/test_qbr_and_calibration.py), [`tests/test_group_belief_spaces.py`](../../tests/test_group_belief_spaces.py), [`tests/test_epistemic_exposure_and_survival.py`](../../tests/test_epistemic_exposure_and_survival.py)

---

**Previous**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation](ch01_foundations_and_architecture.md) | **Next**: [Chapter 3 — Common-Knowledge Coordination, Speculative Signaling, and Action Selection](ch03_coordination_and_signaling.md)
