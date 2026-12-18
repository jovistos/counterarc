# Chapter 2: Dual-Space Epistemic States and Heterogeneous Bayesian Filtering

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain why an agent in an imperfect-information game must maintain *two* exact belief distributions (`public_space` and `focal_space`) rather than one.
> 2. Formulate exact inference over a finite `ConstraintSpace` with hard cardinality constraints and soft action likelihoods.
> 3. Derive the three-component ($L_0 / L_1 / L_2$) heterogeneous behavioral mixture model and its online Bayesian weight update.
> 4. Compute action Bayes factors, total-variation belief shift, and Beta-Bernoulli approval propensities.
> 5. Understand how posteriors and dyadic trust credences are written back into the epistemic timeline and how entropy gates high-cost goal inversion.

---

## 2.1 The Fundamental Duality: Private Truth vs. Public Defensibility

Consider an informed agent in a hidden-role game—such as Merlin, who secretly knows the identities of the evil players, or an evil teammate who knows their coalition. If this agent maintains only a **single** belief distribution reflecting its private knowledge, it faces an immediate strategic dilemma:

- **To make optimal private decisions**, it needs its true posterior over hidden roles, conditioned on *all* private and public evidence.
- **To avoid leaking its secret identity**, it must know what a *public observer*—someone who has seen only the public record—currently believes, and how much a candidate action would shift that public belief.

If an agent acts aggressively on a fact that has probability $1.0$ in its private mind but only probability $0.2$ in the public record, observant opponents immediately deduce that the agent possesses hidden information.

CounterArc resolves this tension by maintaining **two parallel exact finite distributions** over the same space of hidden assignments $\Omega \subseteq \mathcal{L}^{\mathcal{N}}$:

1. **The Public Belief Space ($P_{\text{pub}}$)**: Initialized only with common-knowledge game parameters (e.g., total counts of each role) and updated *exclusively* from public observations and public cardinality constraints. It models the epistemic state of an ideal Bayesian spectator at the table.
2. **The Focal Belief Space ($P_{\text{foc}}^{(i)}$)**: Initialized with seat $i$'s private knowledge (its own role, any private vision pins, or coalition memberships) and updated from *both* public and private observations.

```mermaid
flowchart LR
    PubObs["Public Observations\n& Public Constraints"] --> PubSpace["public_space\n(What is publicly defensible)"]
    PubObs --> FocSpace["focal_space\n(What is privately true)"]
    PrivObs["Private Role Pins,\nGroup Knowledge &\nPrivate Constraints"] --> FocSpace

    PubSpace --> Shift["Public Belief Shift\n(Signaling Exposure)"]
    PubSpace --> Persuade["Public Plausibility\n(Credible Persuasion)"]
    FocSpace --> Decision["Private Inference &\nCalibrated Posteriors"]
```

> [!NOTE]
> **Why Exact Finite Spaces?**
> In 5-to-7-player hidden-role games, the number of valid role permutations $|\Omega|$ is small enough (dozens to a few thousand worlds) that exact tabular inference over $\Omega$ in log-weight space is instantaneous, deterministic, and immune to Monte Carlo sampling variance. CounterArc uses `canonarc.tom.ConstraintSpace` to represent $\log P(\omega)$ directly across all valid worlds $\omega \in \Omega$.

---

## 2.2 Hard Constraints and Exact Conditioning

Before any behavioral modeling occurs, certain public events impose **hard logical constraints** on $\Omega$. For example, if a team $S \subseteq \mathcal{N}$ executes a task and produces $k$ failure cards, and only seats with labels in $T \subset \mathcal{L}$ can produce failures, then every world $\omega \in \Omega$ in which fewer than $k$ members of $S$ hold labels in $T$ is logically impossible.

CounterArc represents such facts as **`SubsetCountConstraint`** objects:
$$c_{\min} \le \left| \{ j \in S : \omega_j \in T \} \right| \le c_{\max}.$$

When a hard constraint is observed:
- Every world $\omega \in \Omega$ violating the inequality has its log-weight set to $-\infty$ (zero probability), and the remaining worlds are renormalized.
- If the constraint is **public** (e.g., a quest outcome), it is applied to *both* `public_space` and `focal_space`.
- If the constraint is **private** (e.g., an asymmetric night-phase check), it is applied *only* to `focal_space`.

Hard constraints eliminate impossible worlds with mathematical certainty. However, most of a game consists of *soft* behavioral evidence: proposals, votes, and discussions that do not strictly rule out any world, yet shift the odds.

---

## 2.3 Heterogeneous Behavioral Mixture Filtering ($L_0 / L_1 / L_2$)

A classic failure of naive Bayesian trackers in multi-agent games is assuming a single homogeneous behavioral model for all opponents (e.g., assuming every player always acts strictly according to their private role). In reality, opponents in LLM and human games are **heterogeneous**:

- Some players act noisily or erratically (bounded rationality).
- Some players imitate the current public consensus to blend in or because they lack private information.
- Some players act strategically using their private knowledge.

If a tracker assumes all players are purely strategic, a single noisy vote can collapse the posterior onto the wrong world. Conversely, if it assumes high noise, it learns too slowly from genuinely informative moves.

CounterArc's `HeterogeneousBeliefTracker` resolves this via **online behavioral marginalization** over a three-component mixture for each actor $j \in \mathcal{N}$:

| Component | Level | Behavioral Hypothesis | Likelihood $L_k(a \mid \omega_j)$ |
| :--- | :---: | :--- | :--- |
| **Uniform Noise** | $L_0$ | Actor $j$ chooses uniformly among legal actions $A_{\text{legal}}$. | $L_0(a \mid \omega_j) = \frac{1}{|A_{\text{legal}}|}$ |
| **Public-Consensus Imitation** | $L_1$ | Actor $j$ follows the action distribution predicted by public information alone. | $L_1(a \mid \omega_j) = \phi_{\text{pub}}(a, \text{ctx}) \cdot \max\bigl(\epsilon, \; p_{\text{pub}}(a \mid \omega_j)\bigr)$ |
| **Private-Information Strategic** | $L_2$ | Actor $j$ acts on private role knowledge and strategic incentives. | $L_2(a \mid \omega_j) = \phi_{\text{strat}}(a, \text{ctx}) \cdot \max\bigl(\epsilon, \; p_{\text{strat}}(a \mid \omega_j)\bigr)$ |

Here:
- $\epsilon > 0$ is a small **likelihood floor** (`likelihood_floor`, default $10^{-3}$) that prevents any single surprising soft observation from permanently zeroing out a valid world.
- $\phi_{\text{pub}}$ and $\phi_{\text{strat}}$ are non-negative context-dependent feature weights produced by the sandboxed evolvable slot `belief_features.py` (Chapter 5), allowing evolution to refine how strongly novel or context-specific actions are weighted.

### 2.3.1 Marginalized World Likelihood

Each actor $j$ carries an online mixture weight vector $w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2$ (initialized from a symmetric Dirichlet-like prior, default $(1/3, 1/3, 1/3)$). Given an observed action $a$ by actor $j$, the marginalized likelihood assigned to each world $\omega \in \Omega$ is:

$$L(a \mid \omega) = w_{j,0} L_0(a \mid \omega_j) + w_{j,1} L_1(a \mid \omega_j) + w_{j,2} L_2(a \mid \omega_j).$$

World log-weights are then updated by Bayes' rule:
$$\log P'(\omega) = \log P(\omega) + \log \max\bigl(\epsilon, L(a \mid \omega)\bigr) - \log Z,$$
where $Z$ is the normalization constant.

### 2.3.2 Online Update of Per-Actor Behavioral Weights

Simultaneously, the tracker learns *which kind of player* actor $j$ is. Using the prior focal distribution $P_{\text{foc}}(\omega)$ *before* incorporating the new observation, the tracker computes the marginal evidence for each behavioral component $k \in \{0, 1, 2\}$:

$$E_k(a) = \sum_{\omega \in \Omega} P_{\text{foc}}(\omega) \, L_k(a \mid \omega_j).$$

Actor $j$'s mixture weights are updated via exact Bayesian model averaging:

$$w'_{j,k} = \frac{w_{j,k} \, E_k(a)}{\sum_{m=0}^{2} w_{j,m} \, E_m(a)}.$$

**Intuition**: If actor $j$ repeatedly makes moves that are strongly predicted by $L_2$ (private-information strategic play) under the focal posterior, $w_{j,2}$ rises toward $1$, making future observations of $j$ highly diagnostic. If actor $j$ acts randomly, $w_{j,0}$ rises, automatically down-weighting $j$'s future noise without manual tuning.

> [!TIP]
> **Worked Example: Down-Weighting a Noisy Actor**
> Suppose actor $j$ has two legal actions (`approve`, `reject`) and prior weights $w_j = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})$. On a turn where both $L_1$ and $L_2$ strongly predict `approve` ($0.90$) under the focal distribution, actor $j$ unexpectedly plays `reject` ($L_0 = 0.50$, $L_1 = 0.10$, $L_2 = 0.10$).
> The component evidences are $E = (0.50, 0.10, 0.10)$. After normalization:
> $$w'_j = \left(\frac{0.50}{0.70}, \frac{0.10}{0.70}, \frac{0.10}{0.70}\right) \approx (0.714, 0.143, 0.143).$$
> The tracker smoothly shifts belief mass toward the $L_0$ noise hypothesis, protecting the world posterior from overreacting to an erratic player.

---

## 2.4 Online Approval Propensity ($\alpha_j$)

In addition to inferring *hidden roles*, an agent planning future proposals must predict **how likely each other seat is to approve or cooperate** with a proposal. CounterArc tracks a per-actor **Beta-Bernoulli approval propensity** $\alpha_j$:

- Prior: $\text{Beta}(a_0, b_0)$ (default $a_0 = 1, b_0 = 1$, giving $\alpha_j = 0.5$).
- After observing $s_j$ approvals and $f_j$ rejections from actor $j$, the posterior predictive probability of approval is:
  $$\alpha_j = \frac{a_0 + s_j}{a_0 + b_0 + s_j + f_j}.$$

As we will see in Chapter 3, these $\alpha_j$ estimates directly weight the outcome branches of the two-step speculative planner.

---

## 2.5 Diagnostic Quantities: Belief Shift, Bayes Factors, and Entropy

The dual-space tracker exposes four mathematically crisp diagnostics consumed by downstream reasoning and evaluation layers:

### 1. Public Belief Shift (Total-Variation Exposure)
To measure how much a hypothetical public action $a$ would alter the table's beliefs, the tracker clones `public_space`, applies $a$ hypothetically (`preview_public`), and computes the **average per-entity total-variation distance** between the marginal distributions before ($P$) and after ($Q$):

$$\text{TV}(P, Q) = \frac{1}{|\mathcal{N}|} \sum_{i \in \mathcal{N}} \frac{1}{2} \sum_{\ell \in \mathcal{L}} \left| P_i(\ell) - Q_i(\ell) \right| \in [0, 1].$$

A large public shift means the action is *highly surprising or informative to the public table*—which can be either a valuable signal or a dangerous exposure of hidden knowledge.

### 2. Action Bayes Factor
To quantify how strongly a single observation $a$ by actor $j$ discriminates between a positive label set $\mathcal{L}_+$ (e.g., Evil) and a negative label set $\mathcal{L}_-$ (e.g., Good), the tracker computes the posterior-weighted likelihood ratio:

$$\text{BF}(a; \mathcal{L}_+, \mathcal{L}_-) = \frac{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_+)}[L(a \mid \omega)]}{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_-)}[L(a \mid \omega)]}.$$

When $\text{BF} \approx 1$, the action is uninformative (e.g., echoing consensus); when $\text{BF} \gg 1$ or $\text{BF} \ll 1$, the action sharply separates the hypotheses.

### 3. Normalized Entropy and Entropy-Gated Goal Inversion
The uncertainty of either space is summarized by its normalized Shannon entropy $H_{\text{norm}}(P) \in [0, 1]$. Running LLM-based Theory-of-Mind goal inversion (`infer_actor_goals` in `canonarc`) on every turn is computationally expensive and unnecessary when the belief state is already sharp. CounterArc therefore **gates goal inversion by focal entropy**: it invokes POV-nested goal inference only when $H_{\text{norm}}(P_{\text{foc}}) \ge \tau_H$ (default $\tau_H = 0.7$).

### 4. Timeline Write-Back (Role & Trust Credences)
Finally, the tracker bridges exact tabular inference back into the agent's symbolic `canonarc` timeline:
- **Role credences**: Marginal posteriors from `focal_space` are committed as `EpistemicUpdate` records on the timeline.
- **Dyadic trust credences**: Each actor's approval propensity $\alpha_j$ is synchronized into the timeline's dyadic trust edges via odds-ratio updating (`revise_edge_credence`), ensuring that retrieval-augmented prompts and verification rules see up-to-date calibrated trust values.

---

## 2.6 Summary

CounterArc's belief layer combines exact combinatorial logic with adaptive behavioral statistics:
- **Two spaces** (`public_space` and `focal_space`) cleanly separate what is publicly defensible from what is privately known.
- **Hard cardinality constraints** prune logically impossible worlds exactly.
- **Online $L_0/L_1/L_2$ mixture filtering** adapts automatically to noisy, imitative, and strategic opponents while protecting against premature posterior collapse.
- **Beta-Bernoulli approval propensities** and **total-variation public shifts** supply the quantitative inputs required by the speculative planner in Chapter 3.

---

## Study Questions

1. Suppose seat $i$ is Merlin and observes a public action that confirms seat 3 is evil. Why does `observe()` update `focal_space` using $P_{\text{foc}}$ while updating `public_space` using $P_{\text{pub}}$, and what would go wrong if `public_space` were updated using private observations?
2. Why is a positive `likelihood_floor` $\epsilon > 0$ essential in soft behavioral updates, whereas hard cardinality constraints legitimately assign probability $0$ ($-\infty$ log-weight)?
3. In the online mixture update $w'_{j,k} \propto w_{j,k} E_k(a)$, why must $E_k(a)$ be computed against the *prior* focal distribution (before applying $a$) rather than the *posterior* distribution?

---

## Implementation Pointers

- Dual-space heterogeneous tracker, mixture updates, Bayes factors, and timeline write-back: [`src/counterarc/runtime/belief_tracker.py`](../../src/counterarc/runtime/belief_tracker.py)
- Evolvable feature extraction slot (`belief_features.py`): [`src/counterarc/runtime/genome.py`](../../src/counterarc/runtime/genome.py)
- Belief-filter unit tests: [`tests/test_heterogeneous_belief_filter.py`](../../tests/test_heterogeneous_belief_filter.py)
