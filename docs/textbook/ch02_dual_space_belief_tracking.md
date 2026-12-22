# Chapter 2: Dual-Space Epistemic States and Heterogeneous Bayesian Filtering

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why an agent in an imperfect-information game must maintain *at least two* parallel belief distributions (`public_space` and `focal_space`)—and derive the strict epistemic nesting condition $\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}$ under which additional subgroup spaces ($P_G$) carry non-redundant information.
> 2. Formulate exact tabular inference over a finite `ConstraintSpace` combining hard cardinality constraints with soft behavioral likelihoods.
> 3. Derive the three-component ($L_0 / L_1 / L_2$) heterogeneous behavioral mixture model, trace its online Bayesian model-averaging update by hand, and explain why each subgroup space requires isolated mixture weights $w_j^{(G)}$ to preserve common-knowledge symmetry.
> 4. Compute and interpret action Bayes factors, total-variation belief shift, and Beta-Bernoulli approval propensities.
> 5. Understand how posteriors and dyadic trust credences are synchronized back into the `canonarc` timeline and why focal entropy gates expensive Theory-of-Mind goal inversion.

*In Chapter 1, we locked each participant inside its own physically isolated `canonarc.World`, ensuring that Seat $i$ receives only the `public`, `group`, and `chain` events it is entitled to perceive. Now we open the hood of Seat $i$'s mind. As observations stream in—a failed task here, an unexpected rejection ballot there—how should Seat $i$ convert raw events into calibrated probabilities? More subtly: why is keeping a **single** probability distribution over hidden types—the standard textbook reflex in single-agent POMDPs—actually a strategic trap in multi-agent games?*

---

## 2.1 The Fundamental Duality: Private Truth vs. Public Defensibility

Put yourself in the shoes of an informed operative in a hidden-role game—for instance, Merlin in *Avalon*, who learns during Night 0 that Seat 2 and Seat 4 are undercover saboteurs, but will lose the entire game if the saboteurs figure out *who* Merlin is.

Suppose Round 1 begins. Nobody at the table has taken a single suspicious public action yet. Seat 2 proposes a team consisting of `{Seat 0, Seat 2}`. If you maintain only **one** belief distribution—your private posterior given everything you saw at Night 0—then in your mind, $P(\text{Seat 2 is Evil}) = 1.0$. Acting directly on that single belief table, you immediately slam the table and declare: *"Reject this team! Seat 2 cannot be trusted!"*

From a purely single-agent decision perspective, rejecting Seat 2 looks right. From a **multi-agent epistemic** perspective, you have just committed suicide. Why? Because to a neutral observer watching only the public table, Seat 2's prior probability of being Evil on Round 1 is just $2/5 = 0.40$—no higher than anyone else's! By attacking Seat 2 with near-certainty when the public record contains zero incriminating evidence against Seat 2, you have broadcast a bright flare announcing that you possess private night vision.

This example exposes a universal law of strategic interaction under asymmetric information:

> **The Dual-Perspective Principle**: Optimal action in an imperfect-information game requires knowing *both* **what is privately true** (to avoid walking into traps) *and* **what a purely public observer currently believes** (to measure how exposed, surprising, or persuasive your own actions and arguments will look to the table).

CounterArc embeds this duality directly into its representation of belief. Every `HeterogeneousBeliefTracker` maintains **two parallel, exact finite distributions** over the identical set of valid joint hidden-state assignments ("worlds") $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$:

1. **The Public Belief Space ($P_{\text{pub}}$)**: Initialized *only* with common-knowledge match parameters (such as the total count of each role or style label) and updated *exclusively* from `scope="public"` observations and public constraints. Think of $P_{\text{pub}}$ as a virtual **"Ideal Bayesian Spectator"** sitting beside the table with no private cards at all.
2. **The Focal Belief Space ($P_{\text{foc}}^{(i)}$)**: Initialized with Seat $i$'s private pins (`chain` and `group` knowledge) and updated from *both* public and private observations. Think of $P_{\text{foc}}^{(i)}$ as Seat $i$'s **"Private Inner Counsel"**—its best calibrated estimate of reality given everything Seat $i$ has ever seen.

```mermaid
flowchart LR
    PubObs["Public Observations\n& Public Constraints"] --> PubSpace["public_space (P_pub)\nVirtual Neutral Spectator:\n'What is publicly defensible?'"]
    PubObs --> FocSpace["focal_space (P_foc)\nPrivate Inner Counsel:\n'What is actually true?'"]
    PrivObs["Private Role Pins,\nGroup Knowledge &\nPrivate Constraints"] --> FocSpace

    PubSpace --> Shift["Public Belief Shift\n(Signaling Exposure, Ch. 3)"]
    PubSpace --> Persuade["Public Plausibility\n(Credible Persuasion, Ch. 4)"]
    FocSpace --> Decision["Private Risk Evaluation &\nCalibrated Posteriors"]
```

> [!NOTE]
> **Why Exact Tabular Spaces Instead of Particle Filters or Neural Embeddings?**
> In 3-to-7-player strategic benchmarks, the number of valid hidden-type configurations $|\Omega|$ typically ranges from a few dozen to a few thousand worlds (for example, $\binom{5}{1}\binom{4}{1}\binom{3}{1} = 60$ role deals in 5-player Avalon, or $3 \times 2 \times 2 = 12$ behavioral-style combinations in Decrypto). At this scale, tracking $\log P(\omega)$ **exactly** across every valid world $\omega \in \Omega$ inside `canonarc.tom.ConstraintSpace` takes microseconds in vectorized NumPy, introduces zero Monte Carlo sampling noise, and handles zero-probability logical deductions cleanly without particle depletion!

---

## 2.2 Hard Constraints and Exact Logical Conditioning

How do $P_{\text{pub}}$ and $P_{\text{foc}}^{(i)}$ evolve as a match unfolds? Evidence in strategic games arrives in two qualitatively different flavors: **hard logical deductions** and **soft behavioral clues**. Treating them identically is a mistake—logic eliminates possibilities forever, whereas behavior merely tilts the odds. Let us start with logic.

Suppose a 2-player mission team $S = \{\text{Seat 1}, \text{Seat 2}\}$ executes a task and reveals $k = 1$ sabotage card. If game rules guarantee that only players holding saboteur labels $T \subset \mathcal{L}$ can submit a sabotage card, then any joint world $\omega \in \Omega$ in which *both* Seat 1 and Seat 2 are loyal operatives is **logically impossible**—no matter how charmingly Seat 1 and Seat 2 spoke five minutes earlier.

CounterArc represents such logical rules via **`SubsetCountConstraint`**:

$$c_{\min} \le \left| \{ j \in S : \omega_j \in T \} \right| \le c_{\max}.$$

**Reading the Constraint**: Here $S \subseteq \mathcal{N}$ is the subset of seats involved in the event, $T \subseteq \mathcal{L}$ is the subset of hidden labels capable of producing the count, and $[c_{\min}, c_{\max}]$ bounds how many seats in $S$ hold labels in $T$ in world $\omega$. Conditioning on a `SubsetCountConstraint` is exact:
- Every world $\omega \in \Omega$ violating the inequality has its log-weight set permanently to $-\infty$ ($P(\omega) = 0$), and the surviving worlds are renormalized in log-sum-exp form.
- If the constraint comes from a **public** event (like a revealed quest result), the tracker applies it to **both** `public_space` and `focal_space`.
- If the constraint comes from a **private** or **group** event (like Percival's private vision that exactly two specific seats hold `{Merlin, Morgana}`), the tracker applies it **only** to `focal_space` (and any matching `group` spaces), leaving `public_space` untouched.

Beyond deterministic hard pruning, `HeterogeneousBeliefTracker` also supports two domain-general structural updates directly on `ConstraintSpace`:
- **Binomial Subset-Count Likelihoods (`apply_subset_likelihood`)**: When an observed subset count $k$ is produced stochastically at per-target rate $q \in (0, 1)$ (rather than deterministically), each world with $c \ge k$ targets receives exact binomial likelihood $\binom{c}{k} q^k (1 - q)^{c - k}$ (and $0$ for $c < k$).
- **Markovian State Transitions (`apply_markov_transition`)**: In dynamic environments where hidden intents or alliances can drift across turns (such as *Welfare Diplomacy*), a per-entity transition kernel or drift rate propagates matching belief spaces forward while optionally preserving eliminated states and holding pinned stationary entities fixed.

### Bridging From Logic to Behavior

Hard constraints give us mathematical certainty when structural outcomes are revealed. Yet **most of a multi-agent match happens in between hard outcomes**: players propose committees, cast approval or rejection ballots, transmit clues, and make tactical choices that *any* role is legally allowed to make. None of those actions logically rules out a world ($\log P(\omega)$ should never become $-\infty$), yet ignoring them leaves an agent deaf to obvious strategic tells. How do we extract calibrated probabilities from soft behavior without getting fooled by erratic or deceptive players?

---

## 2.3 Heterogeneous Behavioral Mixture Filtering ($L_0 / L_1 / L_2$)

Imagine watching Seat 3 cast a surprising `reject` vote against a popular team proposal. What does that vote mean?

In a classical textbook Bayesian filter, you must commit to a single likelihood model $P(a \mid \omega_3)$—typically assuming every opponent plays a fixed rational strategy given their hidden type. Watch how brittle that assumption is:
- If you assume **everyone is hyper-strategic**, then a single clumsy or distracted vote from an under-calibrated LLM opponent causes your posterior to swing wildly onto the wrong hypothesis ("posterior collapse on noise").
- Conversely, if you play it safe and assume **everyone is very noisy**, your filter becomes sluggish and timid, barely updating even when a genuinely sharp opponent makes three devastatingly revealing moves in a row.
- Worse still, many players are neither random nor acting on secret knowledge—they simply **echo the current public consensus** to look cooperative! Treating a consensus-following vote as independent evidence double-counts what the table already believed.

In behavioral game theory, Colin Camerer, Teck-Hua Ho, and Juin-Kuan Chong (2004) showed that real strategic populations are **cognitively heterogeneous**, spanning random actors ($L_0$) and progressively deeper strategic thinkers ($L_1, L_2, \dots$). CounterArc turns this insight into an **online adaptive Bayesian filter**. Rather than guessing one fixed rationality level for the whole table, `HeterogeneousBeliefTracker` models *each individual actor* $j \in \mathcal{N}$ as a mixture of three distinct behavioral hypotheses:

| Component | Level | Behavioral Hypothesis ("Who is Actor $j$ being right now?") | Proper Unscaled Likelihood $L_k(a \mid \omega_j)$ |
| :--- | :---: | :--- | :--- |
| **Uniform Noise** | $L_0$ | Actor $j$ is confused, exploring, or picking uniformly among legal moves $A_{\text{legal}}$. | $L_0(a \mid \omega_j) = \dfrac{1}{|A_{\text{legal}}|}$ |
| **Public-Consensus Imitation** | $L_1$ | Actor $j$ is following the move expected from the *public* record alone (blending in or uninformed). | $L_1(a \mid \omega_j) = \max\bigl(\epsilon, \; p_{\text{pub}}(a \mid \omega_j)\bigr)$ (or $0.5\,\bar{p}_{\text{strat}} + 0.5\,L_2$ when only one likelihood map is supplied) |
| **Private-Info Strategic** | $L_2$ | Actor $j$ is acting purposefully on private role knowledge and strategic incentives. | $L_2(a \mid \omega_j) = \max\bigl(\epsilon, \; p_{\text{strat}}(a \mid \omega_j)\bigr)$ |

Notice three immutable **Core belief-modulation invariants** built directly into `HeterogeneousBeliefTracker`:
1. **Forced-Action Skipping**: Whenever an actor faces only a single legal move (`len(legal_actions) == 1`, unless `force_likelihood_update=True`), Core skips the likelihood update automatically—a forced move carries zero voluntary choice signal and must never distort posteriors or actor weights.
2. **The Likelihood Floor ($\epsilon > 0$, default $10^{-3}$) & Distinct $L_1$ Consensus**: Unlike a hard rule constraint, *no soft behavioral model is ever allowed to assign probability zero to a legal move*, guaranteeing that a single outlier vote never irreversibly deletes the true world. And whenever a plugin supplies only a single likelihood dictionary (or identical `public` and `strategic` maps), Core synthesizes a genuinely distinct $L_1$ consensus component by damping $L_2$ halfway toward the space's prior marginal expectation $\bar{p}_{\text{strat}} = \sum_\omega P(\omega) L_2(a \mid \omega_j)$.
3. **Core-Owned Normalization + Bounded Evolvable Tempering (`likelihood_modulator.py`)**: Rather than letting evolved code rescale raw $L_1/L_2$ components arbitrarily (which could break Bayesian evidence normalization across $L_0/L_1/L_2$), Core keeps $L_0, L_1, L_2$ strictly unscaled for actor-weight updates and delegates **step-level likelihood tempering** to the sandboxed genome slot `likelihood_modulator.py` (`modulate_observation(payload) -> dict`, Chapter 5). Core supplies rich rolling per-space telemetry from an internal `_ActionHistoryLedger` (`actor_action_count`, `actor_action_share`, `is_novel_for_actor`, `table_action_share`, `last_actor_action`, `last_table_action`, `choice_count`, `space_kind`, `is_self_actor`, plus intrinsic diagnosticity `likelihood_spread` and `likelihood_tv_from_uniform` and canonical `domain_context`), and clamps the slot's returned tempering controls to safe finite bounds:
   - **`evidence_sharpness` ($\gamma \in [0.0, 4.0]$, default $1.0$)**: Power-tempering exponent on the blended step likelihood ($\gamma < 1$ damps coerced or consensus moves; $\gamma > 1$ sharpens costly strategic tells; $\gamma = 0$ mutes the step cleanly).
   - **`strategic_bias` ($\tau \in [0.25, 4.0]$, default $1.0$)**: Multiplicative tilt on the $L_2$ strategic mixture weight before renormalizing $(w_{j,0}, w_{j,1}, \tau w_{j,2})$.
   - **`noise_blend` ($\eta \in [0.0, 0.95]$, default $0.0$)**: Convex blend toward uniform $L_0$ noise for low-signal contexts.

### 2.3.1 Tempered Marginalized World Update

For each actor $j$, the tracker maintains an online behavioral profile $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2$ summing to $1$ (initialized neutrally at $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$). Given tempering controls $(\gamma, \tau, \eta)$ from `likelihood_modulator.py`, Core forms the renormalized tilted weights $(\tilde{w}_{j,0}, \tilde{w}_{j,1}, \tilde{w}_{j,2}) = \frac{(w_{j,0}, \; w_{j,1}, \; \tau w_{j,2})}{w_{j,0} + w_{j,1} + \tau w_{j,2}}$, mixes the three proper components, blends with uniform noise $\eta$, floors at $\epsilon$, and raises to sharpness $\gamma$:

$$L_{\text{raw}}(a \mid \omega) = \tilde{w}_{j,0} L_0(a \mid \omega_j) + \tilde{w}_{j,1} L_1(a \mid \omega_j) + \tilde{w}_{j,2} L_2(a \mid \omega_j),$$

$$L(a \mid \omega) = \max\!\Bigl(\epsilon, \; (1 - \eta)\,L_{\text{raw}}(a \mid \omega) + \eta\,L_0(a \mid \omega_j)\Bigr)^{\gamma}.$$

**Reading the Equation**: At Generation 0 ($\gamma = 1, \tau = 1, \eta = 0$), this reduces identically to the standard linear mixture $w_{j,0} L_0 + w_{j,1} L_1 + w_{j,2} L_2$. Look at what happens at the corners of the simplex $\Delta^2$: if actor $j$ has proven totally erratic ($w_j \approx (1, 0, 0)$), then $L(a \mid \omega)$ is *identical* for every world $\omega \in \Omega$—so multiplying by $L(a \mid \omega)$ and renormalizing leaves the world posterior completely unchanged! Actor $j$'s noise is automatically muted. Conversely, as $w_{j,2} \to 1$, the filter trusts the sharp strategic likelihood $L_2(a \mid \omega_j)$ at full strength, while `likelihood_modulator.py` can smoothly damp weak consensus moves ($\gamma < 1, \eta > 0$) or sharpen decisive tells ($\gamma > 1, \tau > 1$) without ever violating probability positivity or Bayesian model-averaging invariants.

Each space updates its world log-weights by exact Bayes conditioning:

$$\log P'(\omega) = \log P(\omega) + \log \max\bigl(\epsilon, L(a \mid \omega)\bigr) - \log Z,$$

where $\log Z = \log \sum_{\omega' \in \Omega} P(\omega') \max(\epsilon, L(a \mid \omega'))$ is the normalizing log-partition constant. (Remember: `focal_space` runs this update on every visible observation; `public_space` runs it *only* when `observation.public == True`.)

### 2.3.2 Online Learning of Each Actor's Behavioral Profile ($w_j$)

How does the agent discover whether Seat 3 is noisy ($L_0$), a crowd-follower ($L_1$), or an informed strategist ($L_2$) during a single short game? Through **Bayesian model averaging**!

Right *before* updating $P_{\text{foc}}(\omega)$ with actor $j$'s new action $a$, the tracker asks each behavioral hypothesis $k \in \{0, 1, 2\}$: *"Given what I privately believed a moment ago ($P_{\text{foc}}$), how well did hypothesis $k$ predict that actor $j$ would play $a$?"* That marginal predictive evidence is:

$$E_k(a) = \sum_{\omega \in \Omega} P_{\text{foc}}(\omega) \, L_k(a \mid \omega_j), \qquad k \in \{0, 1, 2\}.$$

Actor $j$'s behavioral mixture weights then update by Bayes' rule over the three models:

$$w'_{j,k} = \frac{w_{j,k} \, E_k(a)}{\sum_{m=0}^{2} w_{j,m} \, E_m(a)}.$$

> [!WARNING]
> **Subtlety: Why Compute $E_k(a)$ Against the *Prior* $P_{\text{foc}}$ Rather Than the Posterior $P'_{\text{foc}}$?**
> In sequential Bayesian filtering, model evidence (marginal likelihood) must always be evaluated *out-of-sample* against the distribution *before* conditioning on $a$. If you updated $P_{\text{foc}} \to P'_{\text{foc}}$ using $a$ first and then scored $E_k(a)$ on $P'_{\text{foc}}$, you would double-count $a$—artificially inflating confidence in whichever component pulled the posterior hardest (confirmation bias!). Evaluating $E_k(a)$ on the pre-update prior guarantees mathematically sound sequential Bayesian model comparison.

Let us put hard constraints, dual spaces, and $L_0/L_1/L_2$ mixture filtering together in a complete hand-calculable micro-game so every moving piece clicks into place.

> **Worked Numerical Walkthrough: A 3-Seat Toy World From Night 0 to Round 1**
> Imagine a miniature 3-seat game (`S0`, `S1`, `S2`) with **two Loyalists (`G`) and one Saboteur (`E`)**. There are only $|\Omega| = 3$ possible worlds:
> - $\omega_0 = (\text{E}, \text{G}, \text{G})$ (`S0` is Evil)
> - $\omega_1 = (\text{G}, \text{E}, \text{G})$ (`S1` is Evil)
> - $\omega_2 = (\text{G}, \text{G}, \text{E})$ (`S2` is Evil)
>
> **Step 0 (Initialization for Focal Agent `S0`, who is Loyal `G` with no extra night vision)**:
> - **Public Space ($P_{\text{pub}}$)** knows only that one of the three seats is `E`:
>   $$P_{\text{pub}} = \bigl(\tfrac{1}{3}, \; \tfrac{1}{3}, \; \tfrac{1}{3}\bigr) \approx (0.333, \; 0.333, \; 0.333).$$
> - **Focal Space ($P_{\text{foc}}^{(\text{S0})}$)** applies `S0`'s private `chain` pin ($\omega_{\text{S0}} = \text{G}$), setting $\log P_{\text{foc}}(\omega_0) = -\infty$:
>   $$P_{\text{foc}}^{(\text{S0})} = \bigl(0.000, \; 0.500, \; 0.500\bigr).$$
> Notice the immediate epistemic gap: `S0` knows `S0` is Good, so `S1` and `S2` are each $50\%$ suspects privately, even though the public spectator still assigns $33.3\%$ to everyone.
>
> **Step 1 (Soft Observation — `S1` Casts a Suspicious `reject` Vote on a Clean Proposal)**:
> Suppose legal moves are `{approve, reject}` ($L_0 = 0.50$), public consensus strongly expects `approve` regardless of role ($L_1(\text{reject} \mid \text{G}) = L_1(\text{reject} \mid \text{E}) = 0.10$), while under strategic play a Loyalist rarely rejects ($L_2(\text{reject} \mid \text{G}) = 0.10$) whereas a Saboteur disrupts ($L_2(\text{reject} \mid \text{E}) = 0.80$). Initially $w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$.
>
> 1. *First, how does `S0` update `S1`'s behavioral profile $w_{\text{S1}}$?* Against `S0`'s prior $P_{\text{foc}} = (0, 0.5, 0.5)$:
>    - $E_0 = 0.50$ (uniform noise always predicts $0.50$).
>    - $E_1 = 0.5(0.10) + 0.5(0.10) = 0.10$ (consensus imitation poorly explains a surprise rejection!).
>    - $E_2 = \underbrace{0.5(0.80)}_{\omega_1: \text{S1}=\text{E}} + \underbrace{0.5(0.10)}_{\omega_2: \text{S1}=\text{G}} = 0.45$ (strategic play explains it well *if* `S1` is Evil).
>    Normalizing $(E_0, E_1, E_2) = (0.50, 0.10, 0.45)$ (sum $= 1.05$):
>    $$w'_{\text{S1}} = \left(\frac{0.50}{1.05}, \; \frac{0.10}{1.05}, \; \frac{0.45}{1.05}\right) \approx (0.476, \; 0.095, \; 0.429).$$
>    Look how sensible that is: `S0` sharply discounts the idea that `S1` is a passive crowd-follower ($w_{\text{S1},1}$ drops from $33\%$ to $9.5\%$), splitting credence between *"S1 is erratic ($L_0$)"* and *"S1 is strategically disrupting ($L_2$)."*
>
> 2. *Second, how do the world probabilities shift?* Using the pre-update mixture $w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$:
>    - If `S1` is `E` ($\omega_1$): $L(\text{reject} \mid \omega_1) = \frac{1}{3}(0.50 + 0.10 + 0.80) = \frac{1.40}{3} \approx 0.467$.
>    - If `S1` is `G` ($\omega_0, \omega_2$): $L(\text{reject} \mid \omega) = \frac{1}{3}(0.50 + 0.10 + 0.10) = \frac{0.70}{3} \approx 0.233$.
>    Notice that $\omega_1$ is **twice as likely** ($0.467 / 0.233 = 2.0$) to produce this rejection! Updating both spaces:
>    - **Focal Space**: $P'_{\text{foc}} \propto (0, \; 0.5 \times 0.467, \; 0.5 \times 0.233) \implies \mathbf{(0.000, \; 0.667, \; 0.333)}$.
>    - **Public Space**: $P'_{\text{pub}} \propto (\frac{1}{3} \times 0.233, \; \frac{1}{3} \times 0.467, \; \frac{1}{3} \times 0.233) \implies \mathbf{(0.250, \; 0.500, \; 0.250)}$.
>
> **Step 2 (Hard Constraint — Mission Team `{S0, S2}` Runs and Reveals $1$ Sabotage Card!)**:
> Now a public `SubsetCountConstraint` arrives: $1 \le |\{j \in \{\text{S0}, \text{S2}\} : \omega_j = \text{E}\}| \le 1$. World $\omega_1$ (where `S1` is the sole Saboteur) has *zero* Saboteurs on `{S0, S2}`—violating the hard constraint! Setting $\log P(\omega_1) = -\infty$ in *both* spaces instantly recovers from `S1`'s misleading Round 1 vote:
> - **Public Space**: $P''_{\text{pub}} = \mathbf{(0.500, \; 0.000, \; 0.500)}$ (the public spectator knows *either* `S0` or `S2` sabotaged, 50–50).
> - **Focal Space**: $P''_{\text{foc}} = \mathbf{(0.000, \; 0.000, \; 1.000)}$ (`S0` now knows with $100\%$ certainty that `S2` is the Saboteur—*and* simultaneously knows via $P''_{\text{pub}}$ that the public table still considers `S0` a $50\%$ suspect!).

![Online L0/L1/L2 Behavioral Simplex Filtering and Dual-Space Epistemic Divergence](figures/ch02_behavioral_simplex.svg)

*Reading Figure 2.1*: Panel **(a)** illustrates how online Bayesian model averaging moves an actor's mixture profile $w_j \in \Delta^2$ outward from the neutral prior $(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$ toward $L_2$ (blue, sharpening future updates), $L_1$ (teal, discounting consensus echoing), or $L_0$ (amber, muting erratic noise). Panel **(b)** plots the exact marginal trajectories $P_{\text{foc}}^{(\text{S0})}(\text{S2}=\text{Evil})$ versus $P_{\text{pub}}(\text{S2}=\text{Evil})$ from our 3-seat walkthrough above—making the shaded **Exposure Gap** ($0.50$ at Step 2) visually concrete.

---

## 2.4 Online Approval Propensity ($\alpha_j$)

Inferring *who holds which hidden card* solves only half of an agent's predictive problem. When an agent is about to propose a plan that requires a majority vote to pass (Chapter 3), it also needs a quick, calibrated answer to a purely behavioral question: **"How likely is Seat $j$ to vote 'yes' vs. obstruct?"**

Some players vote generously to keep the game moving; others reflexively block proposals they did not author. Rather than hard-coding a $50\%$ coin flip, CounterArc tracks an online **Beta-Bernoulli approval propensity** $\alpha_j$ for every actor $j \in \mathcal{N}$:

- **Conjugate Prior**: $\text{Beta}(a_0, b_0)$ (default $a_0 = 1, b_0 = 1$, Laplace's uniform prior giving an initial neutral expectation $\alpha_j = 0.50$).
- **Posterior Predictive Mean**: After observing $s_j$ approvals and $f_j$ rejections from actor $j$, the exact Bayesian predictive probability that actor $j$ approves the next comparable vote is:

$$\alpha_j = \frac{a_0 + s_j}{a_0 + b_0 + s_j + f_j}.$$

Because $a_0 = b_0 = 1$ adds two "pseudo-observations" (Laplace smoothing), $\alpha_j$ never collapses to a brittle $0.0$ or $1.0$ after a single early ballot (one rejection moves $\alpha_j$ gently from $0.50 \to \frac{1}{3} \approx 0.333$; four straight rejections move it to $\frac{1}{6} \approx 0.167$). In Chapter 3, these $\alpha_j$ propensities directly weight the probability that a proposed plan survives a table vote.

---

## 2.5 Diagnostic Quantities: Belief Shift, Bayes Factors, Entropy, and Timeline Write-Back

A belief tracker is only useful to the rest of an agent's brain if it can answer sharp strategic queries cleanly. `HeterogeneousBeliefTracker` distills its exact log-weight tables into four diagnostic signals used throughout Chapters 3, 4, and 7:

### 1. Public Belief Shift (Total-Variation Exposure)
Before taking a candidate action $a$, our agent wants to ask its virtual spectator (`public_space`): *"If I play $a$ right now, how dramatically will the public table revise its beliefs?"* The tracker clones `public_space` into a throwaway scratch copy, applies $a$ hypothetically (`preview_public`), extracts each seat $i$'s marginal label probabilities before ($P_i$) and after ($Q_i$), and computes the **average per-entity total-variation distance**:

$$\text{TV}(P, Q) = \frac{1}{|\mathcal{N}|} \sum_{i \in \mathcal{N}} \frac{1}{2} \sum_{\ell \in \mathcal{L}} \left| P_i(\ell) - Q_i(\ell) \right| \in [0, 1].$$

**Intuition**: The factor of $\frac{1}{2}$ accounts for probability conservation (any probability mass added to one label $\ell$ must come out of another label $\ell'$). Thus $\text{TV}(P, Q) = 0$ means the action is completely unsurprising to the public table (pure consensus), whereas $\text{TV}(P, Q)$ near $1$ means the action shocks the public posterior across seats—signaling loud and clear that the actor deviated from public expectations.

### 2. Action Bayes Factor (Discriminative Evidential Strength)
When explaining *why* a past move by actor $j$ points toward one hypothesis set $\mathcal{L}_+$ (say, Saboteur) over a rival set $\mathcal{L}_-$ (say, Loyalist), raw posterior probability confuses *prior suspicion* with *what the latest move actually proved*. The tracker separates the two via the **posterior-weighted Bayes Factor**:

$$\text{BF}(a; \mathcal{L}_+, \mathcal{L}_-) = \frac{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_+)}[L(a \mid \omega)]}{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_-)}[L(a \mid \omega)]}.$$

**Reading the Ratio**: Recall from our 3-seat walkthrough above that `S1`'s surprise rejection had likelihood $0.467$ when `S1` was Evil and $0.233$ when `S1` was Good, yielding $\text{BF} = 0.467 / 0.233 = 2.0$—meaning the move itself doubled the odds on `S1` being Evil. When $\text{BF} \approx 1$, a move is evidentially neutral chatter; when $\text{BF} \gg 1$ or $\text{BF} \ll 1$, the move is a genuine smoking gun.

### 3. Normalized Entropy and Entropy-Gated Theory-of-Mind Inversion
How uncertain is Seat $i$ overall right now? Over $M = |\Omega_{\text{valid}}|$ initially valid worlds, the normalized Shannon entropy of distribution $P$ is:

$$H_{\text{norm}}(P) = -\frac{1}{\log M} \sum_{\omega \in \Omega : P(\omega) > 0} P(\omega) \log P(\omega) \in [0, 1].$$

Why normalize to $[0, 1]$? Because `canonarc` offers a rich, LLM-powered Theory-of-Mind routine (`infer_actor_goals`) that infers latent natural-language motives behind ambiguous behavior—but firing an extra LLM query on every turn when the tabular math has *already* nailed down who everyone is ($H_{\text{norm}}(P_{\text{foc}}) = 0.12$) wastes compute and latency. CounterArc therefore **gates goal inversion by focal entropy**, invoking neural goal inference only in genuinely murky mid-game states where $H_{\text{norm}}(P_{\text{foc}}) \ge \tau_H$ (default $\tau_H = 0.70$).

### 4. Synchronizing Math Back to Memory (Timeline Write-Back)
Finally, remember that downstream components—such as `CrediblePersuasionFramer` and `VerificationService` (Chapter 4) or `EpistemicCritic` (Chapter 7)—query the agent's symbolic `canonarc` timeline. If the Bayesian numbers stayed trapped inside a NumPy array, symbolic memory and probabilistic inference would drift apart! After every update, the tracker writes two records back into the agent's private timeline:
- **Marginal Role Credences**: Seat $i$'s latest `focal_space` marginals are committed as `EpistemicUpdate` records.
- **Dyadic Trust Credences**: Each counterpart $j$'s approval propensity $\alpha_j$ updates the timeline's directed trust edge $(i \to j)$ via odds-ratio revision (`revise_edge_credence`), keeping symbolic trust queries and numerical probabilities tightly unified.

---

## 2.6 Beyond Duality: Opt-In Subgroup Belief Lattices (`--group-spaces`)

So far we have contrasted the two endpoints of an agent's epistemic world: the **public table** ($\mathcal{I}_{\text{pub}}$, `scope="public"`) and Seat $i$'s **full private mind** ($\mathcal{I}_{\text{foc}}^{(i)}$, combining `public` + `group` + `chain`). What happens when a game introduces an **intermediate coalition** $G \subset \mathcal{N}$ ($1 < |G| < |\mathcal{N}|$) whose members share common-knowledge `scope="group"` facts while Seat $i$ *additionally* holds `scope="chain"` secrets unseen even by its teammates in $G$?

Three strategic examples illustrate why intermediate spaces arise naturally:
1. **Three-Tier Pragmatic Encryption (*Decrypto*, Chapters 9 & 12)**: Eavesdropper Eve sees only public clue history ($\mathcal{I}_{\text{pub}}$); Decryptor Bob shares the four secret `scope="group"` keywords with Alice ($\mathcal{I}_{G_{\text{Team}}}$); Encryptor Alice additionally holds the active round's `scope="chain"` 3-digit code ($\mathcal{I}_{\text{foc}}^{(\text{Alice})}$). Because Alice's `focal_space` already knows the active code with certainty, Alice cannot gauge how clear or cryptic her clues look *to Bob* from `focal_space` alone—she needs $P_{G_{\text{Team}}}$ alongside $P_{\text{pub}}$!
2. **Multi-Member Undercover Coalitions (*7-Player Avalon with Mordred*, Chapter 8)**: Three Evil teammates share `scope="group"` awareness of *who* belongs to `informed_evil` without common knowledge of *which* teammate holds `Mordred` (invisible to Merlin) vs. `Morgana` vs. `Assassin`, while each Evil seat's private `chain` card pins its own exact role.
3. **Projected Adversary Coalitions ($i \notin G'$)**: In 5- and 6-player *Avalon* (without Mordred or Oberon), Merlin's Night-0 `chain` vision logically determines the exact membership of the opposing `informed_evil` coalition $G'$. The Assassin at the end of the match does *not* judge Merlin from $P_{\text{pub}}$; the Assassin shoots from $P_{G'}$, where all informed Evil seats already have $0\%$ probability of being Merlin!

### 2.6.1 The Strict Nesting Criterion and Automatic Collapse Pruning

Adding extra probability tables indiscriminately would waste work whenever a subgroup carries no independent epistemic state. Observe how clean the collapse conditions are along the nested information lattice $\mathcal{I}_{\text{pub}} \subseteq \mathcal{I}_G \subseteq \mathcal{I}_{\text{foc}}^{(i)}$:
- If coalition $G$ shares no `group` pins or `group` events beyond the public record ($\mathcal{I}_G = \mathcal{I}_{\text{pub}}$), then **$P_G \equiv P_{\text{pub}}$**.
- If Seat $i \in G$ holds no `chain` pins or `chain` events beyond what $G$ shares ($\mathcal{I}_{\text{foc}}^{(i)} = \mathcal{I}_G$), then **$P_G \equiv P_{\text{foc}}^{(i)}$**.

Therefore, an own-coalition space $P_G$ represents a distinct belief state **if and only if strict double inclusion holds** ($\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}$), or when mid-match `scope="group"` observations will split $P_G$ from $P_{\text{pub}}$ on subsequent turns (`keep_when_equal=True`). CounterArc formalizes auxiliary spaces via domain-agnostic **`GroupSpaceSpec`** descriptors gated by `group_space_mode` (`--group-spaces {off,own,all}`, defaulting to `"off"` for bit-for-bit dual-space baseline parity):

| `--group-spaces` Mode | Registered Spaces | Update Visibility & Collapse Rule |
| :--- | :--- | :--- |
| **`off`** *(default)* | `public_space`, `focal_space` | Pure dual-space tracker; zero auxiliary spaces allocated. |
| **`own`** | `+ kind="own"` member spaces ($i \in G$) | Updated on `scope="public"` and `scope="group"` events where $G \subseteq \text{event.group\_members}$ (**never** `scope="chain"`). Automatically skipped if $P_G = P_{\text{pub}}$ or $P_G = P_{\text{foc}}$ unless `keep_when_equal=True`. |
| **`all`** | `+ kind="own"` and `kind="projected"` ($i \notin G'$) | Also registers external/adversary spaces (`role="adversary_observer"`) when Seat $i$'s initial observations logically determine $G'$'s common-knowledge pins. |

### 2.6.2 Four Architectural Safeguards Against Multi-Space Pitfalls

Naively bolting extra `ConstraintSpace` arrays onto an LLM agent introduces four subtle failure modes. CounterArc guards against all four by construction:

1. **Per-Space Isolated Behavioral Weights ($w_j^{(G)}$) and Action Ledgers to Preserve Common Knowledge**:
   Recall from Section 2.3.2 that actor $j$'s online mixture weights $w_j \in \Delta^2$ are updated via marginal evidence $E_k(a)$ against `focal_space`. Because two teammates $i, i' \in G$ hold *different* private `chain` pins in their respective focal spaces ($P_{\text{foc}}^{(i)} \neq P_{\text{foc}}^{(i')}$), their focal-conditioned mixture weights $w_j^{(\text{foc}, i)}$ and $w_j^{(\text{foc}, i')}$ diverge slightly over turns! If $P_G$ reused $w_j^{(\text{foc}, i)}$, teammates would compute slightly different group posteriors—breaking common-knowledge symmetry. Every `_ManagedGroupSpace` therefore maintains its **own isolated `ActorBeliefState` table $w_j^{(G)}$ and `_ActionHistoryLedger`** (keyed by `space_id` rather than `focal_id`), guaranteeing **bit-for-bit identical** $P_G$ tables across all members of $G$ even under arbitrary evolved `likelihood_modulator.py` rules.
2. **Exact-Knowledge Gating Under Partial Cloaks**:
   A `projected` adversary space $P_{G'}$ is registered *only* when Seat $i$'s Night-0 knowledge determines $G'$'s pins with mathematical certainty (e.g., blocked automatically when unseen `Mordred` or isolated `Oberon` cards exist in the deck, Chapter 8.2).
3. **Symbolic-Only Consumption (Zero LLM Prompt Bloat)**:
   Dumping three or four raw posterior matrices into an LLM prompt increases token overhead and invites smaller 12B models to confuse public and private columns (Chapter 10.5). `CounterArcAgent` keeps the LLM prompt strictly dual-table (`public` and `focal`), consuming `group_spaces` inside the symbolic math layers (`SpeculativeSignalingPlanner`, `CrediblePersuasionFramer`, and `scope="group"` clue-margin summaries).
4. **Scale-Preserving Convex Exposure Blending**:
   As we will see in Chapter 3.2, adversary-observer exposure is combined via a convex blend $(1 - \beta)\Delta_{\text{pub}} + \beta \max_{G'} \Delta_{G'}$ ($\beta \in [0, 1]$) rather than additive stacking, keeping Core's credal-interval Pareto shield and `frontier_policy.py` calibrated without over-conservative signal paralysis.

---

## 2.7 Summary

Chapter 2 equipped each isolated agent with a **calibrated, dual- (and opt-in multi-) perspective Bayesian mind**:
- **`public_space` ($P_{\text{pub}}$)** tracks what an ideal neutral spectator should believe from the public record alone, **`focal_space` ($P_{\text{foc}}^{(i)}$)** tracks private truth given all visible knowledge, and opt-in **`group_spaces` ($P_G$, `--group-spaces {off,own,all}`)** track intermediate subgroup or projected adversary posteriors with isolated per-space behavioral weights.
- **Hard `SubsetCountConstraint`s** prune logically impossible worlds to exact zero probability across matching visibility scopes, while **soft $L_0/L_1/L_2$ behavioral mixtures** learn online whether each counterpart is noisy, consensus-imitating, or strategically informed—protected from posterior collapse by a positive likelihood floor $\epsilon$.
- **Approval propensities ($\alpha_j$)**, **total-variation public/group shifts ($\text{TV}$)**, **Bayes factors**, and **timeline write-backs** translate raw world probabilities into actionable strategic signals.

Knowing the odds, however, is still passive. An agent can hold razor-sharp beliefs and still lose if it collides with its own teammate on a simultaneous vote, or blows its cover by picking a greedy move without weighing the public fallout. Turning epistemic spaces into coordinated, forward-looking action is the subject of **Chapter 3**.

---

## Theoretical & Bibliographic Notes

- **Cognitive Hierarchy & Level-$k$ Reasoning**: The $L_0/L_1/L_2$ behavioral decomposition draws on Dale O. Stahl and Paul W. Wilson (*Games and Economic Behavior*, 1995) and Colin F. Camerer, Teck-Hua Ho, and Juin-Kuan Chong (*"A Cognitive Hierarchy Model of Games"*, *Quarterly Journal of Economics*, 2004), adapted here into an online Bayesian model-averaging filter over hidden-state spaces.
- **Bayesian Evidence & Bayes Factors**: Harold Jeffreys (*Theory of Probability*, 1939) and Robert E. Kass and Adrian E. Raftery (*"Bayes Factors"*, *JASA*, 1995) established likelihood ratios integrated over conditional parameter/world spaces as the canonical measure of evidential weight.
- **Laplace Smoothing & Beta-Bernoulli Conjugacy**: Pierre-Simon Laplace's Rule of Succession ($\frac{s+1}{n+2}$) corresponds exactly to the posterior predictive mean of a $\text{Beta}(1, 1)$ prior under Bernoulli trials.

---

## Exercises

1. **Conceptual (Dual-Space Contamination)**: Suppose a bug caused `observe()` to apply a private Night-0 vision event (`scope="chain"`) to *both* `focal_space` and `public_space`. Walk through what happens two chapters ahead when Merlin evaluates how surprising an accusation against a secret saboteur looks via `tracker.public_shift(a)`. Would Merlin overestimate or underestimate its public exposure, and what fatal tactical mistake would result?
2. **Analytical (Likelihood Floor vs. Hard Constraints)**: Consider our 3-seat toy world from Section 2.3. Suppose we mistakenly set $\epsilon = 0$ and our strategic model assigned $p_{\text{strat}}(\text{reject} \mid \text{G}) = 0$ and $p_{\text{pub}}(\text{reject} \mid \text{G}) = 0$, while `S2` (who is genuinely `E`, making `S1` genuinely `G`) happens to have $w_{\text{S1},0} = 0$. Calculate what happens to $\log P_{\text{foc}}(\omega_2)$ after `S1` casts one sloppy `reject` vote, and explain why even the subsequent hard quest failure in Step 2 can no longer rescue the tracker!
3. **Analytical (Hand Calculation of $\text{TV}$ Shift)**: Using the 3-seat walkthrough in Section 2.3, check the public marginal probability of Evil (`E`) for each of the three seats before Step 1 ($P_{\text{pub}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$) and after Step 1 ($P'_{\text{pub}} = (0.25, 0.50, 0.25)$). Since each seat only has two labels (`E` and `G` with $P_i(\text{G}) = 1 - P_i(\text{E})$), compute the exact average per-entity total-variation shift $\text{TV}(P_{\text{pub}}, P'_{\text{pub}})$.
4. **Systems & Game Theory (Why Subgroup Spaces Need Isolated Mixture Weights)**: Suppose Seat 1 (`Assassin`) and Seat 2 (`Mordred`) share an `own` group space $P_G$ (`group:informed_evil`), where $P_G$ assigns $\frac{1}{3}$ to each of `{Assassin, Morgana, Mordred}` across three Evil seats while Seat 1's `focal_space` pins `Seat 1 = Assassin` and Seat 2's `focal_space` pins `Seat 2 = Mordred`. Trace two sequential actions in which reusing `focal_space`-updated mixture weights $w_j^{(\text{foc})}$ inside $P_G$ causes Seat 1 and Seat 2 to compute different posteriors $P_G^{(1)} \neq P_G^{(2)}$, and explain how `_ManagedGroupSpace` prevents this divergence.

---

## Implementation Pointers

- Dual- and multi-space heterogeneous tracker (`GroupSpaceSpec`, `group_space_mode`, `TrackerBeliefView`), $L_0/L_1/L_2$ mixture updates, tempered modulation, Bayes factors, $\text{TV}$ shift, and timeline write-back: [`src/counterarc/runtime/belief_tracker.py`](../../src/counterarc/runtime/belief_tracker.py)
- Evolvable likelihood modulation slot (`likelihood_modulator.py`): [`src/counterarc/runtime/genome.py`](../../src/counterarc/runtime/genome.py)
- Heterogeneous belief-filter, belief-modulation invariant, and subgroup belief-space unit tests: [`tests/test_heterogeneous_belief_filter.py`](../../tests/test_heterogeneous_belief_filter.py), [`tests/test_belief_modulation_invariants.py`](../../tests/test_belief_modulation_invariants.py), [`tests/test_group_belief_spaces.py`](../../tests/test_group_belief_spaces.py)

---

**Previous**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and Hexagonal Isolation](ch01_foundations_and_architecture.md) | **Next**: [Chapter 3 — Common-Knowledge Coordination and Speculative Two-Step Signaling](ch03_coordination_and_signaling.md)
