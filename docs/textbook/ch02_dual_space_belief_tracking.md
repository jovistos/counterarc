# Chapter 2: Dual-Space Epistemic States and Heterogeneous Bayesian Filtering

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why an agent in an imperfect-information game must maintain *at least two* parallel belief distributions (`public_space` and `focal_space`)—and derive the strict epistemic nesting condition $\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}$ under which additional subgroup spaces ($P_G$) carry non-redundant information.
> 2. Formulate exact tabular inference over a finite `ConstraintSpace` combining hard cardinality constraints (`SubsetConstraintOp`), binomial count likelihoods (`SubsetCountLikelihoodOp`), and latent-state drift (`MarkovTransitionOp`).
> 3. Derive the three-component ($L_0 / L_1 / L_2$) heterogeneous behavioral mixture model, explain quantal-response likelihood synthesis (`QuantalLikelihoodSynthesizer`), trace the five bounded tempering controls of `likelihood_modulator.py` (including breach-driven `mixture_decay` and scale-normalized `label_multipliers`), and trace online Bayesian model averaging by hand.
> 4. Trace incoming opponent commitment parsing and breach detection inside `WorldMemoryAdapter` and explain how breach telemetry feeds belief modulation.
> 5. Compute and interpret action Bayes factors, total-variation belief shift, Beta-Bernoulli approval propensities, prior-capacity-normalized entropy gating, and timeline credence write-back.

*In Chapter 1, we locked each participant inside its own physically isolated `WorldMemoryAdapter` (`canonarc.World`), ensuring that Seat $i$ receives only the `public`, `group`, and `chain` events it is entitled to perceive. Now we open the hood of Seat $i$'s mind. As typed `epistemic_ops` stream in—a failed task here, an unexpected rejection ballot or broken peace pledge there—how should Seat $i$ convert raw events into calibrated probabilities? More subtly: why is keeping a **single** probability distribution over hidden types—the standard textbook reflex in single-agent POMDPs—actually a strategic trap in multi-agent games?*

---

## 2.1 The Fundamental Duality: Private Truth vs. Public Defensibility

Put yourself in the shoes of an informed operative in a hidden-role game—for instance, Merlin in *Avalon*, who learns during Night 0 that Seat 2 and Seat 4 are undercover saboteurs, but will lose the entire game if the saboteurs figure out *who* Merlin is.

Suppose Round 1 begins. Nobody at the table has taken a single suspicious public action yet. Seat 2 proposes a team consisting of `{Seat 0, Seat 2}`. If you maintain only **one** belief distribution—your private posterior given everything you saw at Night 0—then in your mind, $P(\text{Seat 2 is Evil}) = 1.0$. Acting directly on that single belief table, you immediately slam the table and declare: *"Reject this team! Seat 2 cannot be trusted!"*

From a purely single-agent decision perspective, rejecting Seat 2 looks right. From a **multi-agent epistemic** perspective, you have just committed suicide. Why? Because to a neutral observer watching only the public table, Seat 2's prior probability of being Evil on Round 1 is just $2/5 = 0.40$—no higher than anyone else's! By attacking Seat 2 with near-certainty when the public record contains zero incriminating evidence against Seat 2, you have broadcast a bright flare announcing that you possess private night vision.

This example exposes a universal law of strategic interaction under asymmetric information:

> **The Dual-Perspective Principle**: Optimal action in an imperfect-information game requires knowing *both* **what is privately true** (to avoid walking into traps) *and* **what a purely public observer currently believes** (to measure how exposed, surprising, or persuasive your own actions and arguments will look to the table).

CounterArc embeds this duality directly into its representation of belief. Every `HeterogeneousBeliefTracker` (`runtime/belief_tracker.py`) maintains **two parallel, exact finite distributions** over the identical set of valid joint hidden-state assignments ("worlds") $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$:

1. **The Public Belief Space ($P_{\text{pub}}$)**: Initialized *only* with common-knowledge match parameters (such as the total count of each role, deck card, or stance label) and updated *exclusively* from `scope="public"` observations and public constraints. Think of $P_{\text{pub}}$ as a virtual **"Ideal Bayesian Spectator"** sitting beside the table with no private cards at all.
2. **The Focal Belief Space ($P_{\text{foc}}^{(i)}$)**: Initialized with Seat $i$'s private pins (`chain` and `group` knowledge from `EpistemicSeed.focal_space`) and updated from *both* public and private observations. Think of $P_{\text{foc}}^{(i)}$ as Seat $i$'s **"Private Inner Counsel"**—its best calibrated estimate of reality given everything Seat $i$ has ever seen.

```mermaid
flowchart LR
    PubObs["Public epistemic_ops\n(ActionLikelihoodOp,\nSubsetConstraintOp,\nMarkovTransitionOp)"] --> PubSpace["public_space (P_pub)\nVirtual Neutral Spectator:\n'What is publicly defensible?'"]
    PubObs --> FocSpace["focal_space (P_foc)\nPrivate Inner Counsel:\n'What is actually true?'"]
    PrivObs["Private Role/Card Pins,\nGroup Knowledge &\nPrivate epistemic_ops"] --> FocSpace

    PubSpace --> Shift["Public Belief Shift &\nSelf-Exposure (Ch. 3)"]
    PubSpace --> Persuade["Audience Plausibility &\nFocal-Audience Divergence (Ch. 4)"]
    FocSpace --> Decision["Private Risk Evaluation &\nCalibrated Posteriors"]
```

> [!NOTE]
> **Why Exact Tabular Spaces Instead of Particle Filters or Neural Embeddings?**
> In 2-to-7-player strategic benchmarks, the number of valid hidden-type configurations $|\Omega|$ typically ranges from a few dozen to a few thousand worlds (for example, $\binom{5}{1}\binom{4}{1}\binom{3}{1} = 60$ role deals in 5-player Avalon, $6 \times 5 = 30$ hole-card pairs in Leduc Hold'em, or $3 \times 2 \times 2 = 12$ behavioral-style combinations in Decrypto). At this scale, tracking $\log P(\omega)$ **exactly** across every valid world $\omega \in \Omega$ inside `canonarc.tom.ConstraintSpace` takes microseconds in vectorized NumPy, introduces zero Monte Carlo sampling noise, and handles zero-probability logical deductions cleanly without particle depletion!

---

## 2.2 Hard Constraints, Binomial Counts, and Markovian Drift

How do $P_{\text{pub}}$ and $P_{\text{foc}}^{(i)}$ evolve as typed `ObservationEvent.epistemic_ops` arrive? Evidence in strategic games arrives in both **structural** and **behavioral** forms. `HeterogeneousBeliefTracker.apply_op` dispatches three exact structural operators directly onto `ConstraintSpace`:

### 1. Hard Cardinality Constraints (`SubsetConstraintOp`)
Suppose a 2-player mission team $S = \{\text{Seat 1}, \text{Seat 2}\}$ executes a task and reveals $k = 1$ sabotage card—or a public flop card `KS` is dealt in Leduc Hold'em, proving zero players hold `KS`. Any world $\omega \in \Omega$ violating the rule is **logically impossible**, no matter how charmingly anyone spoke. CounterArc expresses such logical rules via `SubsetConstraintOp` (translated into `canonarc.tom.SubsetCountConstraint`):

$$
c_{\min} \le \left| \{ j \in S : \omega_j \in T \} \right| \le c_{\max}.
$$

- Every world $\omega \in \Omega$ violating the inequality has its log-weight set permanently to $-\infty$ ($P(\omega) = 0$), and dead worlds are pruned (`prune_dead_worlds=True`) while surviving worlds renormalize in log-sum-exp form.
- Public constraints update `public_space`, every matching `group_space`, and `focal_space`; private `chain` constraints update `focal_space` only.

### 2. Binomial Subset-Count Likelihoods (`SubsetCountLikelihoodOp`)
When an observed subset count $k$ is produced stochastically at per-target activation rate $q \in [0.01, 0.99]$ (rather than deterministically—for instance, undercover saboteurs who sabotage a mission with probability $q = 0.75$ and play deep cover otherwise), each world with $c \ge k$ targets receives exact binomial likelihood (and $0$ for $c < k$):

$$
L_{\text{binom}}(k \mid c) = \begin{cases} 0 & \text{if } c < k, \\ \dbinom{c}{k} q^k (1 - q)^{c - k} & \text{if } c \ge k. \end{cases}
$$

### 3. Latent-State Markov Transitions (`MarkovTransitionOp`)
In dynamic general-sum environments such as *Welfare Diplomacy*, hidden types are not fixed at Step 0—a cooperative neighbor can turn exploitative mid-game, or an aggressive rival can pivot toward disarmament. `MarkovTransitionOp` propagates matching belief spaces forward through a per-entity transition kernel or uniform `drift_rate` while optionally preserving logically eliminated states (`preserve_eliminated=True`) and holding pinned stationary entities fixed (`stationary_entities`, `focal_stationary_entities`).

### Bridging From Structural Rules to Strategic Behavior

Structural constraints give us mathematical certainty when hard outcomes are revealed. Yet **most of a multi-agent match happens in between hard outcomes**: players propose committees, cast ballots, size bets, transmit clues, and make or break diplomatic promises—actions that *any* hidden type is legally allowed to take. How do we extract calibrated probabilities from soft behavior without getting fooled by erratic, imitative, or deceptive players?

---

## 2.3 Heterogeneous Behavioral Mixture Filtering ($L_0 / L_1 / L_2$), QBR, and Opponent Breaches

Imagine watching Seat 3 cast a surprising `reject` vote against a popular team proposal—or watching a neighbor who promised a demilitarized zone suddenly march troops onto your border. What does that action mean?

In a classical textbook Bayesian filter, you must commit to a single fixed likelihood model $P(a \mid \omega_3)$:
- If you assume **everyone is hyper-strategic**, a single clumsy or distracted move from an under-calibrated LLM opponent causes your posterior to swing wildly onto the wrong hypothesis ("posterior collapse on noise").
- If you assume **everyone is very noisy**, your filter becomes sluggish and timid, barely updating even after three devastatingly revealing moves.
- Worse still, many players simply **echo the current public consensus** to look cooperative—treating a crowd-following vote as independent evidence double-counts what the table already believed.

Drawing on Camerer, Ho, and Chong's (2004) Cognitive Hierarchy framework, `HeterogeneousBeliefTracker` models *each individual actor* $j \in \mathcal{N}$ as an **online adaptive mixture** of three distinct behavioral hypotheses:

| Component | Level | Behavioral Hypothesis ("Who is Actor $j$ being right now?") | Proper Unscaled Likelihood $L_k(a \mid \omega_j)$ |
| :--- | :---: | :--- | :--- |
| **Uniform Noise** | $L_0$ | Actor $j$ is confused, exploring, or picking uniformly among legal moves $A_{\text{legal}}$. | $L_0(a \mid \omega_j) = \dfrac{1}{\lvert A_{\text{legal}}\rvert}$ |
| **Public-Consensus Imitation** | $L_1$ | Actor $j$ is following the move expected from the *public* record alone (blending in or uninformed). | $L_1(a \mid \omega_j) = \max\bigl(\epsilon, \; p_{\text{pub}}(a \mid \omega_j)\bigr)$ (or $0.5\,\bar{p}_{\text{strat}} + 0.5\,L_2$ when only one likelihood map is supplied) |
| **Private-Info Strategic** | $L_2$ | Actor $j$ is acting purposefully on private knowledge and strategic incentives. | $L_2(a \mid \omega_j) = \max\bigl(\epsilon, \; p_{\text{strat}}(a \mid \omega_j)\bigr)$ |

### 2.3.1 Quantal-Response Behavioral Likelihood Synthesis (`QuantalLikelihoodSynthesizer`)

Where do clean strategic likelihoods $p_{\text{strat}}(a \mid \ell)$ come from when a plugin knows each hidden type's payoff matrix $u(a, \ell)$ rather than hand-crafted probabilities? CounterArc v2 provides a domain-general **Quantal Best Response (QBR)** utility in `core/qbr.py` (`QuantalLikelihoodSynthesizer`, P2). Given a utility table $u(a, \ell)$ over legal actions $a \in A_{\text{legal}}$ and latent labels $\ell \in \mathcal{L}$, a logit quantal-response agent with rationality precision $\lambda \ge 0$ (default $3.0$) chooses each action with numerically stabilized softmax probability:

$$
p_{\text{QBR}}(a \mid \ell) = \frac{\max\!\bigl(\epsilon, \; \exp(\lambda (u(a, \ell) - u^{\ast}_\ell)) / Z_\ell\bigr)}{\sum_{a' \in A_{\text{legal}}} \max\!\bigl(\epsilon, \; \exp(\lambda (u(a', \ell) - u^{\ast}_\ell)) / Z_\ell\bigr)}, \qquad u^{\ast}_\ell = \max_{a' \in A_{\text{legal}}} u(a', \ell).
$$

Flipping the conditioning on an observed action $a$ yields calibrated, floor-protected strategic label likelihoods ready to attach directly to `ActionLikelihoodOp.strategic_label_likelihoods`—turning any payoff model into a Bayesian observation model automatically!

### 2.3.2 Incoming Opponent Commitment Tracking and Breach Telemetry (P1)

In strategic games with communication, an actor's **actions relative to their own prior promises** carry far stronger evidential signal than the bare action alone: rejecting a team after staying silent is mild evidence, whereas rejecting a team immediately after publicly pledging *"I will support Seat 1"* with no intervening new facts is a glaring tell.

CounterArc v2 tracks incoming opponent commitments automatically inside `WorldMemoryAdapter` (`runtime/memory.py`):
1. Whenever any visible `ObservationEvent` carries `utterance_text` or a `CommitmentObservedOp`, `CommitmentParser` extracts explicit `CommitmentRecord`s (`predicate`, `polarity`, `target_ids`, `step`, `channel_scope`) and indexes them in `_active_commitments`.
2. Whenever a later `ActionLikelihoodOp` from another seat carries typed `commitment_effects` (such as `support`/`deny` on a ballot, `include`/`exclude` on a proposal, or an attack breaking a DMZ pledge), `WorldMemoryAdapter._check_action_effects` checks for polarity reversals (`affirm` $\leftrightarrow$ `deny`, `include` $\leftrightarrow$ `exclude`).
3. Crucially, it queries `canonarc.tom.find_intervening_episode_ids(...)` between the promise step and the action step: if an intervening episode involving the target justified changing course, no breach is recorded; if **no** justifying episode intervened, an **`OpponentBreachEvent`** is emitted!
4. `CounterArcAgent.observe` forwards every newly detected breach to `tracker.record_breach(actor_id)`, updating rolling per-space breach counters inside `_ActionHistoryLedger` so `likelihood_modulator.py` sees three live P1 telemetry features on every observation: `actor_breach_count`, `actor_breach_rate`, and `broke_recent_commitment`.

### 2.3.3 Core Modulation Invariants and the Five Tempering Controls (`likelihood_modulator.py`)

Notice three immutable **Core belief-modulation invariants** built directly into `HeterogeneousBeliefTracker`:
1. **Forced-Action Skipping**: Whenever an actor faces only a single legal move (`len(legal_actions) == 1`, unless `force_likelihood_update=True`), Core skips the likelihood update automatically—a forced move carries zero voluntary choice signal.
2. **The Likelihood Floor ($\epsilon > 0$, default $10^{-3}$) & Distinct $L_1$ Consensus**: Soft behavioral models can never assign probability zero to a legal move, guaranteeing that a single outlier action never deletes the true world. Whenever a plugin supplies only a single likelihood dictionary (or identical `public` and `strategic` maps), Core synthesizes a distinct $L_1$ consensus component by damping $L_2$ halfway toward the space's prior marginal expectation $\bar{p}_{\text{strat}} = \sum_\omega P(\omega) L_2(a \mid \omega_j)$.
3. **Core-Owned Normalization + Bounded Evolvable Tempering (`likelihood_modulator.py`)**: Core keeps raw $(L_0, L_1, L_2)$ strictly unscaled for Bayesian model averaging, supplies rolling per-space telemetry from `_ActionHistoryLedger` (including counts, shares, novelty, repeat flags, `actor_reliability`, `table_reliability`, `table_surprise`, `consensus_excess`, `choice_freedom`, `space_entropy`, `is_actor_pinned`, `likelihood_spread`, `likelihood_tv_from_uniform`, P1 breach telemetry, and `domain_context`), and clamps the five bounded controls returned by `modulate_observation(payload)`:
   - **`evidence_sharpness` ($\gamma \in [0.0, 4.0]$, default $1.0$)**: Power-tempering exponent on the blended step likelihood ($\gamma = 0$ mutes updates on pinned actors; $\gamma > 1$ sharpens decisive tells).
   - **`strategic_bias` ($\tau \in [0.25, 4.0]$, default $1.0$)**: Multiplicative tilt on the $L_2$ strategic mixture weight before renormalizing.
   - **`noise_blend` ($\eta \in [0.0, 0.95]$, default $0.0$)**: Convex blend toward uniform $L_0$ noise for repetitive or low-diagnosticity actions.
   - **`mixture_decay` ($\delta \in [0.0, 0.50]$, default $0.0$)**: Convex pull of the actor's online weights $w_j$ back toward the prior $w^{(0)}$ before updating—crucial when a previously "cooperative" opponent suddenly breaks a commitment and the tracker must rapidly re-open credence in $L_2$!
   - **`label_multipliers` ($\{m_\ell \in [0.10, 10.0]\}$)**: Optional per-label multiplicative tilt on $L_2$, **mean-normalized by Core** over supported worlds ($\tilde{L}_2(\omega) = \max(\epsilon, L_2(\omega) m_{\omega_j} \cdot \bar{L}_2 / \overline{L_2 m})$) so evolving code can emphasize diagnostic labels without distorting the average scale of $L_2$ relative to $L_0$ and $L_1$!

### 2.3.4 Tempered Marginalized World Update & Online Model Averaging ($w_j$)

Given `mixture_decay` $\delta$, Core first forms decayed prior weights:

$$
\bar{w}_{j,k} = (1 - \delta) w_{j,k} + \delta w^{(0)}_k, \qquad k \in \{0, 1, 2\},
$$

then applies `strategic_bias` $\tau$ to obtain renormalized tilted weights $(\tilde{w}_{j,0}, \tilde{w}_{j,1}, \tilde{w}_{j,2}) = \frac{(\bar{w}_{j,0}, \; \bar{w}_{j,1}, \; \tau \bar{w}_{j,2})}{\bar{w}_{j,0} + \bar{w}_{j,1} + \tau \bar{w}_{j,2}}$, mixes the three components (using mean-normalized $\tilde{L}_2$ if `label_multipliers` is provided), blends with uniform noise $\eta$, floors at $\epsilon$, and raises to sharpness $\gamma$:

$$
L_{\text{raw}}(a \mid \omega) = \tilde{w}_{j,0} L_0(a \mid \omega_j) + \tilde{w}_{j,1} L_1(a \mid \omega_j) + \tilde{w}_{j,2} \tilde{L}_2(a \mid \omega_j),
$$

$$
L(a \mid \omega) = \max\!\Bigl(\epsilon, \; (1 - \eta)\,L_{\text{raw}}(a \mid \omega) + \eta\,L_0(a \mid \omega_j)\Bigr)^{\gamma}.
$$

Each space updates its world log-weights by exact Bayes conditioning:

$$
\log P'(\omega) = \log P(\omega) + \log \max\bigl(\epsilon, L(a \mid \omega)\bigr) - \log Z.
$$

Right *before* updating the world distribution with actor $j$'s new action $a$, each space updates its own actor profile $w_j$ by **Bayesian model averaging** against the **pre-update prior** $P(\omega)$ using the **unscaled** components $(L_0, L_1, L_2)$:

$$
E_k(a) = \sum_{\omega \in \Omega} P(\omega) \, L_k(a \mid \omega_j), \qquad w'_{j,k} = \frac{\bar{w}_{j,k} \, E_k(a)}{\sum_{m=0}^{2} \bar{w}_{j,m} \, E_m(a)}.
$$

> [!WARNING]
> **Subtlety: Why Compute $E_k(a)$ Against the *Prior* $P(\omega)$ Rather Than the Posterior $P'(\omega)$?**
> In sequential Bayesian filtering, marginal model evidence must always be evaluated *out-of-sample* against the distribution *before* conditioning on $a$. If you updated $P \to P'$ using $a$ first and then scored $E_k(a)$ on $P'$, you would double-count $a$—artificially inflating confidence in whichever component pulled the posterior hardest (confirmation bias!). Evaluating $E_k(a)$ on the pre-update prior guarantees mathematically sound sequential Bayesian model comparison.

> **Worked Numerical Walkthrough: A 3-Seat Toy World From Night 0 to Round 1**
> Imagine a miniature 3-seat game (`S0`, `S1`, `S2`) with **two Loyalists (`G`) and one Saboteur (`E`)**. There are only $|\Omega| = 3$ possible worlds:
> - $\omega_0 = (\text{E}, \text{G}, \text{G})$ (`S0` is Evil)
> - $\omega_1 = (\text{G}, \text{E}, \text{G})$ (`S1` is Evil)
> - $\omega_2 = (\text{G}, \text{G}, \text{E})$ (`S2` is Evil)
>
> **Step 0 (Initialization for Focal Agent `S0`, who is Loyal `G` with no extra night vision)**:
> - **Public Space ($P_{\text{pub}}$)**: $P_{\text{pub}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3}) \approx (0.333, 0.333, 0.333)$.
> - **Focal Space ($P_{\text{foc}}^{(\text{S0})}$)**: pins $\omega_{\text{S0}} = \text{G}$, setting $\log P_{\text{foc}}(\omega_0) = -\infty \implies P_{\text{foc}}^{(\text{S0})} = (0.000, 0.500, 0.500)$.
>
> **Step 1 (Soft Observation — `S1` Casts a Suspicious `reject` Vote under Neutral Tempering $\gamma = 1, \tau = 1, \eta = 0, \delta = 0$)**:
> Suppose legal moves are `{approve, reject}` ($L_0 = 0.50$), public consensus strongly expects `approve` ($L_1(\text{reject} \mid \text{G}) = L_1(\text{reject} \mid \text{E}) = 0.10$), while strategic play gives $L_2(\text{reject} \mid \text{G}) = 0.10$ and $L_2(\text{reject} \mid \text{E}) = 0.80$. Initially $w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$.
>
> 1. *Updating `S1`'s behavioral profile $w_{\text{S1}}$ against `S0`'s focal prior $(0, 0.5, 0.5)$*:
>    - $E_0 = 0.50$, $E_1 = 0.10$, $E_2 = 0.5(0.80) + 0.5(0.10) = 0.45$ (sum $= 1.05$).
>    - $w'_{\text{S1}} = (0.50/1.05, \; 0.10/1.05, \; 0.45/1.05) \approx (0.476, \; 0.095, \; 0.429)$.
>    `S0` sharply discounts passive crowd-following ($w_{\text{S1},1}$ drops from $33\%$ to $9.5\%$), splitting credence between *"erratic ($L_0$)"* and *"strategically disrupting ($L_2$)."*
> 2. *Updating world probabilities using pre-update $w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$*:
>    - If `S1` is `E` ($\omega_1$): $L(\text{reject} \mid \omega_1) = \frac{1}{3}(0.50 + 0.10 + 0.80) = \frac{1.40}{3} \approx 0.467$.
>    - If `S1` is `G` ($\omega_0, \omega_2$): $L(\text{reject} \mid \omega) = \frac{1}{3}(0.50 + 0.10 + 0.10) = \frac{0.70}{3} \approx 0.233$.
>    - **Focal Space**: $P'_{\text{foc}} \propto (0, \; 0.5 \times 0.467, \; 0.5 \times 0.233) \implies \mathbf{(0.000, \; 0.667, \; 0.333)}$.
>    - **Public Space**: $P'_{\text{pub}} \propto (\frac{1}{3} \times 0.233, \; \frac{1}{3} \times 0.467, \; \frac{1}{3} \times 0.233) \implies \mathbf{(0.250, \; 0.500, \; 0.250)}$.
>
> **Step 2 (Hard `SubsetConstraintOp` — Team `{S0, S2}` Reveals $1$ Sabotage Card!)**:
> World $\omega_1$ (where `S1` is the sole Saboteur) violates $|\{j \in \{\text{S0}, \text{S2}\} : \omega_j = \text{E}\}| \ge 1$ and is pruned permanently in both spaces:
> - **Public Space**: $P''_{\text{pub}} = \mathbf{(0.500, \; 0.000, \; 0.500)}$ (the table sees `S0` and `S2` as 50–50 suspects).
> - **Focal Space**: $P''_{\text{foc}} = \mathbf{(0.000, \; 0.000, \; 1.000)}$ (`S0` knows with $100\%$ certainty that `S2` is Evil—*and* simultaneously knows via $P''_{\text{pub}}$ that the public table still considers `S0` a $50\%$ suspect!).

![Online L0/L1/L2 Behavioral Simplex Filtering and Dual-Space Epistemic Divergence](figures/ch02_behavioral_simplex.svg)

*Reading Figure 2.1*: Panel **(a)** illustrates how online Bayesian model averaging moves an actor's mixture profile $w_j \in \Delta^2$ outward from the neutral prior $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ toward $L_2$ (blue, sharpening future updates), $L_1$ (teal, discounting consensus echoing), or $L_0$ (amber, muting erratic noise). Panel **(b)** plots the exact marginal trajectories $P_{\text{foc}}^{(\text{S0})}(\text{S2}=\text{Evil})$ versus $P_{\text{pub}}(\text{S2}=\text{Evil})$ from our 3-seat walkthrough above—making the shaded **Exposure Gap** ($0.50$ at Step 2) visually concrete.

---

## 2.4 Online Approval Propensity ($\alpha_j$)

Inferring *who holds which hidden card* solves only half of an agent's predictive problem. When an agent proposes a plan requiring a majority vote (Chapter 3), it also needs a calibrated answer to: **"How likely is Seat $j$ to vote 'yes' vs. obstruct?"**

CounterArc tracks an online **Beta-Bernoulli approval propensity** $\alpha_j$ for every actor $j \in \mathcal{N}$ from `ActionLikelihoodOp.approval`:
- **Conjugate Prior**: $\text{Beta}(a_0, b_0)$ (default $a_0 = 1, b_0 = 1$, Laplace's uniform prior giving initial $\alpha_j = 0.50$).
- **Posterior Predictive Mean**: After observing $s_j$ approvals and $f_j$ rejections from actor $j$:

$$
\alpha_j = \frac{a_0 + s_j}{a_0 + b_0 + s_j + f_j}.
$$

Laplace smoothing ensures $\alpha_j$ never collapses to a brittle $0.0$ or $1.0$ after a single early vote. In Chapter 3, these $\alpha_j$ propensities directly weight the probability that a proposed plan survives a table vote.

---

## 2.5 Diagnostic Quantities: Belief Shift, Self-Exposure, Bayes Factors, Entropy, and Timeline Write-Back

`HeterogeneousBeliefTracker` distills its exact log-weight tables into five diagnostic signals consumed across Chapters 3, 4, and 7:

### 1. Belief Shift ($\text{TV}$) and Self-Exposure Shift (`self_exposure_shift`)
Before taking a candidate action $a$, our agent clones `public_space` (or any auxiliary space $G$) into a scratch copy, applies $a$ hypothetically (`preview_public` / `preview_space`), and computes the **average per-entity total-variation distance**:

$$
\text{TV}(P, Q) = \frac{1}{|\mathcal{N}|} \sum_{i \in \mathcal{N}} \frac{1}{2} \sum_{\ell \in \mathcal{L}} \left| P_i(\ell) - Q_i(\ell) \right| \in [0, 1].
$$

For covert actors, `self_exposure_shift` adds a **non-negative self-role disclosure term** measuring how much public probability mass moves *toward* the actor's true `focal_space` labels $\mathcal{L}_{\text{exp}}$ (`ActionLikelihoodOp.exposure_labels`, defaulting to all labels):

$$
\Delta_{\text{exp}}(a) = \text{TV}(P_{\text{pub}}, P'_{\text{pub}}) + \sum_{\ell \in \mathcal{L}_{\text{exp}}} P_{\text{foc}}(a_{\text{actor}} = \ell) \cdot \max\!\Bigl(0, \; P'_{\text{pub}}(a_{\text{actor}} = \ell) - P_{\text{pub}}(a_{\text{actor}} = \ell)\Bigr).
$$

### 2. Action Bayes Factor (Discriminative Evidential Strength)
To separate prior suspicion from what actor $j$'s latest move actually proved between label sets $\mathcal{L}_+$ and $\mathcal{L}_-$, `action_bayes_factor` computes the **posterior-weighted Bayes Factor** under the tempered likelihood $L(a \mid \omega)$:

$$
\text{BF}(a; \mathcal{L}_+, \mathcal{L}_-) = \frac{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_+)}[L(a \mid \omega)]}{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_-)}[L(a \mid \omega)]}.
$$

In our 3-seat walkthrough above, `S1`'s surprise rejection yielded $\text{BF} = 0.467 / 0.233 = 2.0$—doubling the odds on `S1` being Evil.

### 3. Prior-Capacity-Normalized Entropy and Entropy-Gated Theory-of-Mind Inversion
How uncertain is Seat $i$ relative to the initial prior support size $M_0 = \max(2, |\Omega_{\text{pub}, 0}|)$? Rather than normalizing by the *shrinking* surviving support size (which would make a 2-world 50–50 toss look just as "maximally uncertain" as a 60-world prior!), CounterArc computes **prior-capacity-normalized Shannon entropy** (`_capacity_entropy`):

$$
H_{\text{cap}}(P) = \text{clamp}\!\left(-\frac{1}{\log M_0} \sum_{\omega \in \Omega : P(\omega) > 0} P(\omega) \log P(\omega), \; 0, \; 1\right).
$$

Because `H_cap(P)` decreases monotonically as hard constraints eliminate worlds, it provides a clean uncertainty scale for `likelihood_modulator.py` (`space_entropy`), `frontier_policy.py` (`focal_entropy`, `public_entropy`), `discourse_policy.py` (`focal_entropy`, `audience_entropy`), and `maybe_infer_actor_goals`—which invokes LLM-powered Theory-of-Mind goal inversion (`canonarc.tom.infer_actor_goals`) only when $H_{\text{cap}}(P_{\text{foc}}) \ge \tau_H$ (default $0.70$).

### 4. Synchronizing Math Back to Memory (Timeline Write-Back)
Downstream components—such as `EpistemicCritic` (Chapter 7)—inspect the agent's symbolic `canonarc` timeline. `write_role_credences` commits `focal_space` marginals as `EpistemicUpdate` records (called automatically at `finish_match`), and `revise_trust_credences` updates directed dyadic trust edges $(i \to j)$ to match each counterpart's online approval propensity $\alpha_j$ via `revise_edge_credence`.

---

## 2.6 Beyond Duality: Opt-In Subgroup Belief Lattices (`--group-spaces`)

So far we have contrasted the two endpoints of an agent's epistemic world: the **public table** ($\mathcal{I}_{\text{pub}}$, `scope="public"`) and Seat $i$'s **full private mind** ($\mathcal{I}_{\text{foc}}^{(i)}$, combining `public` + `group` + `chain`). What happens when a game introduces an **intermediate coalition or bilateral channel** $G \subset \mathcal{N}$ ($1 < |G| < |\mathcal{N}|$) whose members share common-knowledge `scope="group"` facts while Seat $i$ *additionally* holds `scope="chain"` secrets unseen even by its teammates in $G$?

Three strategic examples illustrate why intermediate spaces arise naturally:
1. **Three-Tier Pragmatic Encryption (*Decrypto*, Chapter 9)**: Eavesdropper Eve sees only public clue history ($\mathcal{I}_{\text{pub}}$); Decryptor Bob shares the four secret `scope="group"` keywords with Alice ($\mathcal{I}_{G_{\text{Team}}}$); Encryptor Alice additionally holds the active round's `scope="chain"` 3-digit code ($\mathcal{I}_{\text{foc}}^{(\text{Alice})}$).
2. **Bilateral Diplomatic Channels (*Welfare Diplomacy*)**: Two sovereign powers communicating over `press:<a>-<b>` share bilateral pledges and channel-scoped beliefs distinct from the public `summit` and distinct from each power's private `chain` cabinet directive.
3. **Multi-Member Coalitions & Projected Adversary Observers (*Avalon*, Chapter 8)**: Informed Evil teammates share `group:informed_evil`, while in 5- and 6-player variants without Mordred or Oberon, Merlin's Night-0 vision logically determines the exact membership of the opposing `projected:informed_evil` coalition $G'$.

### 2.6.1 The Strict Nesting Criterion and Automatic Collapse Pruning

Along the nested information lattice $\mathcal{I}_{\text{pub}} \subseteq \mathcal{I}_G \subseteq \mathcal{I}_{\text{foc}}^{(i)}$, an own-coalition space $P_G$ carries non-redundant information **if and only if strict double inclusion holds** ($\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}$), or when mid-match `scope="group"` observations will split $P_G$ from $P_{\text{pub}}$ (`keep_when_equal=True`). CounterArc formalizes auxiliary spaces via domain-agnostic **`GroupSpaceSpec`** descriptors (`core/epistemic_ir.py`) gated by `group_space_mode` (`--group-spaces {off,own,all}`):

| `--group-spaces` Mode | Registered Spaces | Update Visibility & Collapse Rule |
| :--- | :--- | :--- |
| **`off`** *(default on Avalon, Decrypto, Leduc)* | `public_space`, `focal_space` | Pure dual-space tracker; zero auxiliary spaces allocated. |
| **`own`** *(default on Welfare Diplomacy)* | `+ kind="own"` member spaces ($i \in G$) | Updated on `scope="public"` and `scope="group"` events where $G \subseteq \text{event.group\_members}$ (**never** `scope="chain"`). Automatically pruned if $P_G = P_{\text{pub}}$ or $P_G = P_{\text{foc}}$ unless `keep_when_equal=True`. |
| **`all`** | `+ kind="own"` and `kind="projected"` ($i \notin G'$) | Also registers external/adversary spaces (`role="adversary_observer"`) when Seat $i$'s initial observations logically determine $G'$'s common-knowledge pins. |

### 2.6.2 Four Architectural Safeguards Against Multi-Space Pitfalls

1. **Per-Space Isolated Behavioral Weights ($w_j^{(G)}$) and Action Ledgers**: Because two teammates $i, i' \in G$ hold *different* private `chain` pins in their respective focal spaces ($P_{\text{foc}}^{(i)} \neq P_{\text{foc}}^{(i')}$), reusing focal-conditioned mixture weights inside $P_G$ would cause teammates to diverge over turns, breaking common-knowledge symmetry! Every `_ManagedGroupSpace` therefore maintains its **own isolated `ActorBeliefState` table $w_j^{(G)}$ and `_ActionHistoryLedger`** (with `observer_id=spec.space_id` rather than `focal_id`), guaranteeing **bit-for-bit identical** $P_G$ tables across all members of $G$ even under arbitrary evolved `likelihood_modulator.py` rules.
2. **Exact-Knowledge Gating Under Partial Cloaks**: A `projected` adversary space $P_{G'}$ is emitted *only* when Seat $i$'s Night-0 knowledge determines $G'$'s pins with mathematical certainty (e.g., blocked automatically when unseen `Mordred` or isolated `Oberon` cards exist in the deck, Chapter 8.2).
3. **Symbolic-Only Consumption (Zero LLM Prompt Bloat)**: `FrontierActionSelector` keeps the LLM prompt strictly dual-table (`public` and `focal`), consuming `group_spaces` inside the symbolic math layers (`SpeculativeSignalingPlanner`, `CrediblePersuasionFramer`, and `scope="group"` summaries).
4. **Scale-Preserving Convex Exposure Blending**: As we will see in Chapter 3.2, adversary-observer exposure is combined via a convex blend $(1 - \beta)\Delta_{\text{pub}} + \beta \max_{G'} \Delta_{G'}$ ($\beta \in [0, 1]$) rather than additive stacking, keeping Core's credal-interval Pareto shield calibrated.

---

## 2.7 Summary

Chapter 2 equipped each isolated agent with a **calibrated, multi-perspective Bayesian mind**:
- **`public_space` ($P_{\text{pub}}$)** tracks what an ideal neutral spectator should believe, **`focal_space` ($P_{\text{foc}}^{(i)}$)** tracks private truth, and opt-in **`group_spaces` ($P_G$, `--group-spaces {off,own,all}`)** track intermediate subgroup, channel, or projected adversary posteriors with isolated per-space behavioral weights and action ledgers.
- **Hard `SubsetConstraintOp`s**, **binomial `SubsetCountLikelihoodOp`s**, and **`MarkovTransitionOp`s** handle exact logic, stochastic counts, and latent-state drift across matching visibility scopes.
- **Soft $L_0/L_1/L_2$ behavioral mixtures**—optionally fed by **`QuantalLikelihoodSynthesizer`** (P2) and modulated by **`likelihood_modulator.py`** using five bounded controls plus **P1 opponent commitment-breach telemetry** from `WorldMemoryAdapter`—learn online whether each counterpart is noisy, consensus-imitating, or strategically informed.
- **Approval propensities ($\alpha_j$)**, **total-variation / self-exposure shifts**, **Bayes factors**, **prior-capacity-normalized entropy**, and **timeline write-backs** translate raw world probabilities into actionable strategic signals.

Knowing the odds, however, is still passive. Turning epistemic spaces into silent coalition coordination, speculative signaling lookahead, and Pareto-shielded action selection is the subject of **Chapter 3**.

---

## Theoretical & Bibliographic Notes

- **Cognitive Hierarchy & Quantal Response Equilibrium**: Dale O. Stahl & Paul W. Wilson (*Games and Economic Behavior*, 1995) and Colin F. Camerer, Teck-Hua Ho, & Juin-Kuan Chong (*"A Cognitive Hierarchy Model of Games"*, *QJE*, 2004) motivated the $L_0/L_1/L_2$ behavioral decomposition; Richard D. McKelvey & Thomas R. Palfrey (*"Quantal Response Equilibria for Normal Form Games"*, *GEB*, 1995) formalized the logit quantal-response model underlying `QuantalLikelihoodSynthesizer`.
- **Bayesian Evidence & Bayes Factors**: Harold Jeffreys (*Theory of Probability*, 1939) and Robert E. Kass & Adrian E. Raftery (*"Bayes Factors"*, *JASA*, 1995) established marginal likelihood ratios as the canonical measure of evidential weight.
- **Laplace Smoothing & Beta-Bernoulli Conjugacy**: Pierre-Simon Laplace's Rule of Succession ($\frac{s+1}{n+2}$) corresponds directly to the posterior predictive mean of a $\text{Beta}(1, 1)$ prior under Bernoulli trials.

---

## Exercises

1. **Conceptual (Dual-Space Contamination)**: Suppose a bug caused `observe()` to apply a private Night-0 vision event (`scope="chain"`) to *both* `focal_space` and `public_space`. Walk through what happens when Merlin evaluates how surprising an accusation against a secret saboteur looks via `tracker.self_exposure_shift(a)`. Would Merlin overestimate or underestimate its public exposure, and what fatal tactical mistake would result?
2. **Analytical (Likelihood Floor & Mean-Normalized `label_multipliers`)**:
   - *(a)* In our 3-seat toy world from Section 2.3, suppose $\epsilon = 0$, $p_{\text{strat}}(\text{reject} \mid \text{G}) = p_{\text{pub}}(\text{reject} \mid \text{G}) = 0$, and $w_{\text{S1},0} = 0$. What happens to $\log P_{\text{foc}}(\omega_2)$ after `S1` casts one sloppy `reject` vote, and why can even Step 2's hard quest failure no longer rescue the tracker?
   - *(b)* Explain why Core mean-normalizes `label_multipliers` over supported worlds rather than multiplying $L_2$ by raw factors in $[0.1, 10]$. What would happen to the relative weight of $L_2$ vs. $L_0$ and $L_1$ without mean normalization?
3. **Analytical (Hand Calculation of $\text{TV}$ Shift and `mixture_decay`)**:
   - *(a)* Using the 3-seat walkthrough in Section 2.3, compute the exact average per-entity total-variation shift $\text{TV}(P_{\text{pub}}, P'_{\text{pub}})$ between $P_{\text{pub}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ and $P'_{\text{pub}} = (0.25, 0.50, 0.25)$.
   - *(b)* Suppose an actor's learned weights have settled to $w_j = (0.05, 0.90, 0.05)$ (strong consensus-follower). That actor suddenly breaks an explicit commitment without intervening evidence (`broke_recent_commitment = True`), and `likelihood_modulator.py` returns `mixture_decay = 0.20` with uniform prior $w^{(0)} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$. Compute the decayed weights $\bar{w}_j$ and explain why `mixture_decay` speeds up adaptation to strategic betrayal.
4. **Systems & Game Theory (Why Subgroup Spaces Need Isolated Mixture Weights)**: Suppose Seat 1 (`Assassin`) and Seat 2 (`Mordred`) share an `own` group space $P_G$ (`group:informed_evil`), where $P_G$ assigns $\frac{1}{3}$ to each of `{Assassin, Morgana, Mordred}` across three Evil seats while Seat 1's `focal_space` pins `Seat 1 = Assassin` and Seat 2's `focal_space` pins `Seat 2 = Mordred`. Trace how reusing `focal_space`-updated mixture weights $w_j^{(\text{foc})}$ inside $P_G$ causes Seat 1 and Seat 2 to compute different posteriors $P_G^{(1)} \neq P_G^{(2)}$, and explain how `_ManagedGroupSpace` prevents this divergence.

---

## Implementation Pointers

- Dual- and multi-space heterogeneous tracker (`HeterogeneousBeliefTracker`, `TrackerBeliefView`, `ActionObservation`, `ActorBeliefState`, `belief_shift`): [`src/counterarc/runtime/belief_tracker.py`](../../src/counterarc/runtime/belief_tracker.py)
- Private memory, `CommitmentParser`, and P1 opponent commitment-breach detection (`WorldMemoryAdapter`, `OpponentBreachEvent`): [`src/counterarc/runtime/memory.py`](../../src/counterarc/runtime/memory.py)
- Quantal-response behavioral likelihood synthesis (`QuantalLikelihoodSynthesizer`): [`src/counterarc/core/qbr.py`](../../src/counterarc/core/qbr.py)
- Evolvable likelihood modulation slot contract (`likelihood_modulator.py`): [`src/counterarc/core/genome_schema.py`](../../src/counterarc/core/genome_schema.py)
- Belief-filter, modulation-invariant, breach-tracking, QBR, and group-space test suites: [`tests/test_heterogeneous_belief_filter.py`](../../tests/test_heterogeneous_belief_filter.py), [`tests/test_belief_modulation_invariants.py`](../../tests/test_belief_modulation_invariants.py), [`tests/test_opponent_commitment_breaches.py`](../../tests/test_opponent_commitment_breaches.py), [`tests/test_qbr_and_calibration.py`](../../tests/test_qbr_and_calibration.py), [`tests/test_group_belief_spaces.py`](../../tests/test_group_belief_spaces.py)

---

**Previous**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation](ch01_foundations_and_architecture.md) | **Next**: [Chapter 3 — Common-Knowledge Coordination, Speculative Signaling, and Action Selection](ch03_coordination_and_signaling.md)
