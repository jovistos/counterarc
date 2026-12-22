# Chapter 3: Common-Knowledge Coordination and Speculative Two-Step Signaling

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Formulate the simultaneous symmetry-breaking dilemma for undercover coalitions lacking a private communication channel.
> 2. Explain how `CommonKnowledgeCoordinator` derives collision-free, rotating asymmetric roles from shared `scope="group"` membership and a SHA-256 public-history hash.
> 3. Derive and interpret the two-step speculative signaling equation decomposing unconditional public exposure and approval-weighted continuation value.
> 4. Explain how transactional timeline speculation (`timeline.speculate()`) and intervening-evidence commitment auditing prevent self-inflicted credibility collapse.
> 5. Justify why Core's 3-objective **credal-interval Pareto dominance shield**—parameterized by `frontier_policy.py`—prunes only strictly dominated or catastrophic moves while preserving genuine trade-offs under epistemic uncertainty.

*By the end of Chapter 2, each seat possesses a sharp dual-perspective compass: `focal_space` estimates what is privately true, `public_space` tracks what a neutral spectator currently believes, and $\alpha_v$ tracks how agreeable each voter at the table has been. Now the spotlight turns to Seat $i$ and the environment asks for a **move**. Bridging beliefs to action immediately confronts us with two classic game-theoretic dilemmas—one when allies act **simultaneously** in silence, and another when an actor moves **sequentially** in full view of the table.*

---

## 3.1 The Simultaneous Symmetry-Breaking Problem

Imagine two undercover partners—Seats 1 and 3—who have just managed to get *both* of themselves approved onto a 3-person mission team `{Seat 0, Seat 1, Seat 3}`. To sabotage the mission, the rules require **at least one** `fail` card. Crucially, the mission phase is **simultaneous** (`StageSpec.kind == "simultaneous"`), and after cards are shuffled, the public table sees **how many** `fail` cards were played!

Put yourself inside Seat 1's head—remembering that Seat 3 is running the *exact same rational agent architecture* across the table, with zero private chat allowed between you:

- **Strategy A ("Aggressive Sabotage")**: *"Whenever I am on a mission, play `fail`."* Both Seat 1 and Seat 3 follow Strategy A. Two `fail` cards flip onto the table! In a 5-player game with only two saboteurs in total, a 2-fail outcome on a 3-person team is an absolute disaster: the public table immediately deduces with mathematical certainty (`SubsetCountConstraint`) that at least two members of `{0, 1, 3}` are saboteurs, burning both covers for a quest that only needed *one* failure.
- **Strategy B ("Polite Deferral")**: *"When my partner is also on the mission, play `pass` and let my partner play `fail`."* Both Seat 1 and Seat 3 follow Strategy B. Zero `fail` cards are played! The mission succeeds for free, handing a point to the opposing side.
- **Strategy C ("Independent Coin Flip")**: Suppose each partner independently plays `fail` with probability $p = 0.5$. Even then, $25\%$ of the time *both* fail (catastrophic double exposure) and $25\%$ of the time *neither* fails (wasted mission)—a $50\%$ coordination failure rate!

Game theorists recognize this dilemma as an **anti-coordination game** (structurally identical to Hawk–Dove or the Volunteer's Dilemma): both partners strongly want the asymmetric outcome $(\texttt{fail}, \texttt{pass})$ or $(\texttt{pass}, \texttt{fail})$, yet any symmetric deterministic policy produces $(\texttt{fail}, \texttt{fail})$ or $(\texttt{pass}, \texttt{pass})$, and independent randomization still collides constantly.

How can two physically isolated minds achieve $100\%$ asymmetric coordination with **zero communication**? By exploiting what Robert Aumann (1974) called a **publicly observed correlating signal**—except here, rather than needing external dice, the public history of the match itself serves as a deterministic, rotating focal point!

### 3.1.1 Common-Knowledge Coordination via Public-History Hashing

Recall from Chapter 1 why we insisted on delivering coalition membership via a single `scope="group"` event rather than separate private whispers. Because `group` visibility guarantees common knowledge within coalition $G \subseteq \mathcal{N}$, `CommonKnowledgeCoordinator` can combine **two inputs that are provably byte-for-byte identical inside every coalition member's isolated `World`**:

1. **Active Group Membership ($G$)**: Extracted strictly from `scope="group"` epistemic records on the agent's timeline (`active_groups()`). Every member $m \in G$ derives the exact same sorted tuple $\pi(G) = (g_0, g_1, \dots, g_{|G|-1})$.
2. **Public History Token ($h_{\text{pub}}$)**: Extracted by querying the agent's timeline strictly through `POVSpec.public()`—retrieving only public episode IDs—and hashing them with SHA-256:

$$h_{\text{pub}} = \text{SHA256}\bigl(\text{join}(\text{sorted}(\text{public\_episode\_ids}))\bigr).$$

Why hash *only* the public episode stream rather than the agent's full timeline? Think about what would happen if Seat 1 and Seat 3 hashed their full private timelines: Seat 1's timeline contains Seat 1's private `chain` role-card event (`ep_init_seat_1`), whereas Seat 3's timeline contains `ep_init_seat_3`. Their hashes would diverge completely, reintroducing random collisions! Restricting the hash input to `POVSpec.public()` guarantees that every seat at the table sees the exact same token $h_{\text{pub}}$—while seats *outside* $G$, despite knowing $h_{\text{pub}}$, do not know the secret set $G$!

Concatenating $h_{\text{pub}}$ with the sorted coalition list $\text{sorted}(G)$ produces a pseudorandom rotation index $r \in \{0, \dots, |G|-1\}$:

$$d = \text{SHA256}\bigl(h_{\text{pub}} \,\|\, \text{sorted}(G)\bigr), \qquad r = \text{int}(d_{0:16}, 16) \bmod |G|.$$

From $r$, every member of $G$ independently derives the exact same `CoordinationPlan`:
- **`active_disruptor`** ($g_r$): First in line to take high-profile or sabotage action this step.
- **`designated_primary_actor`** ($g_{(r+1) \bmod |G|}$): Second in line whenever a task requires two coordinated actors.
- **`deep_cover_floater`** (all remaining $m \in G$): Assigned to blend into public consensus and preserve deep cover.

### 3.1.2 Exact Quota Allocation on Simultaneous Tasks

Now watch what happens when a simultaneous task requiring $k$ sabotage actions (`required_failures = k`) includes a subset $T \cap G$ of coalition members:
1. Every member of $G$ sorts the present allies $T \cap G$ according to the current turn's `CoordinationPlan` priority (`active_disruptor` $\to$ `designated_primary_actor` $\to$ remaining ranked members).
2. If $|T \cap G| < k$ (not enough allies on the team to reach the failure threshold $k$ even if all of them sabotaged!), *nobody* wastes cover—unless plugin metadata dictates otherwise, quota logic avoids pointless self-exposure, or allocates up to $\min(k, |T \cap G|)$ as specified. Specifically, `sabotage_assignments` assigns `fail` to the **exact first $\min(k, |T \cap G|)$** allies in priority order, and `pass` to every remaining ally on $T$.

> **Worked Micro-Example: Silent Role Rotation Across Two Rounds**
> Suppose $G = (\texttt{seat\_1}, \texttt{seat\_3})$ ($|G| = 2$) and both seats land on a 1-fail mission ($k = 1$) in Round 2, and again in Round 3:
> - **Round 2**: Twelve public episodes have occurred so far. Both `seat_1` and `seat_3` compute the identical `h_pub = "9a4f..."` and hash `h_pub || "seat_1,seat_3"`, yielding $r = 1 \pmod 2$. Priority order on team: `seat_3` (`active_disruptor`), then `seat_1` (`designated_primary_actor`). Result: **`seat_3` plays `fail`, `seat_1` plays `pass`** $\implies$ clean 1-fail sabotage!
> - **Round 3**: Five new public speeches and votes occur, advancing `h_pub` to `"3c81..."`. Hashing `h_pub || "seat_1,seat_3"` now yields $r = 0 \pmod 2$. Result: **`seat_1` plays `fail`, `seat_3` plays `pass`** $\implies$ clean 1-fail sabotage again, while the active saboteur rotated seamlessly so opponents cannot spot a static "boss vs. follower" pattern!

---

## 3.2 Speculative Two-Step Signaling Appraisal

Silent coordination solves simultaneous tasks within an informed group. What about the rest of the match—when a single actor stands before the table to propose a team, cast an open ballot, or make an accusation?

In a perfect-information game like chess, evaluating a move $a$ means asking one question: *"How good is the board state after $a$?"* In an imperfect-information game, that one-dimensional mindset is dangerously blind, because **every public move does two things at once**:

1. **Today (Unconditional Public Signal)**: The very instant you propose Team `{1, 4}`—*even if the rest of the table immediately votes your proposal down!*—everyone saw you make that proposal. If Team `{1, 4}` looks bizarre under the public record $P_{\text{pub}}$, or blatantly contradicts a promise you made two minutes ago, you pay a permanent credibility and exposure cost right now.
2. **Tomorrow (Conditional Continuation)**: *Depending* on how the rest of the table reacts to your move (e.g., whether enough voters approve your proposed team or reject it), the game branches into different next-step states with very different expected payoffs under your private truth $P_{\text{foc}}$.

CounterArc's `SpeculativeSignalingPlanner` captures both halves explicitly, scoring each legal action candidate $a \in A_{\text{legal}}$ as:

$$V_{\text{total}}(a) = \underbrace{U_{\text{sig}}(a)}_{\text{Unconditional Public Signal}} + \underbrace{V_{\text{cont}}(a)}_{\text{Outcome-Branched Continuation}}.$$

Let us walk through both terms carefully so every piece of the formula feels intuitive.

---

### 3.2.1 Component 1: Unconditional Public Signal, Speculative Branching, and Commitment Auditing

How do we measure the immediate public cost (or signaling value) $U_{\text{sig}}(a)$ of taking move $a$ *before* actually committing to it?

1. **Transactional Timeline Speculation (`timeline.speculate()`)**: First, the planner opens a throwaway transactional branch on the agent's `canonarc` timeline, writes a synthetic public episode representing $a$, and checks via `POVSpec.public()` retrieval that the resulting public memory state is valid. When the `with timeline.speculate():` block exits, all speculative writes evaporate automatically—the agent's real history is never polluted by "what-if" thoughts.
2. **Public Belief Shift ($\Delta_{\text{TV}}(a)$)**: Next, the planner asks `tracker.public_shift(obs(a))` (Section 2.5): *"How far would this move jolt the virtual public spectator's beliefs $P_{\text{pub}}$?"* Recall that $\Delta_{\text{TV}}(a) \in [0, 1]$ is near $0$ for moves consistent with public expectations and large for moves that reveal hidden bias.
3. **Intervening-Evidence Commitment Auditing**: Suppose on Round 1 you told the table, *"I promise to exclude Seat 2."* On Round 2, you consider proposing a team that *includes* Seat 2! Should the planner penalize you for flip-flopping?
   - **It depends on what happened in between!** If Seat 2 did nothing new since Round 1—or worse, nothing exonerated Seat 2—suddenly flipping from `exclude` to `include` makes you look incoherent or compromised.
   - On the other hand, if between Round 1 and Round 2 a hard quest failure on `{Seat 3, Seat 4}` just proved that Seat 2 was innocent all along, changing your mind is *rational*!
   CounterArc checks this formally via `canonarc.tom.find_intervening_episode_ids()`: an action's polarity reversal (`affirm` $\leftrightarrow$ `deny`, `include` $\leftrightarrow$ `exclude`) counts as an unjustified **commitment breach** *if and only if* zero new public episodes involving those target seats occurred after the commitment was recorded.

Combining surprise exposure and unjustified flip-flopping gives the total public exposure $E_{\text{pub}}(a)$ and unconditional signal score $U_{\text{sig}}(a)$:

$$E_{\text{pub}}(a) = \Delta_{\text{eff}}(a) + \lambda_{\text{breach}} \cdot |\text{breaches}(a)|, \qquad U_{\text{sig}}(a) = -\lambda_{\text{exp}} \cdot E_{\text{pub}}(a) + B_{\text{ally}}(a),$$

with defaults $\lambda_{\text{breach}} = 0.25$ and $\lambda_{\text{exp}} = 1.0$ (or using an explicit plugin `signal_value` minus the breach penalty in cooperative signaling stages). Notice how cleanly $\Delta_{\text{eff}}(a)$ and $B_{\text{ally}}(a)$ generalize when opt-in subgroup spaces (`--group-spaces`, Section 2.6) are active:
- **Dual-Space Default (`--group-spaces off`)**: $\Delta_{\text{eff}}(a) = \Delta_{\text{pub}}(a)$ (`tracker.self_exposure_shift`) and $B_{\text{ally}}(a) = 0$.
- **Convex Adversary-Observer Blending (`--group-spaces all`)**: When one or more `role="adversary_observer"` spaces $\mathcal{G}_{\text{adv}}$ are registered (such as an informed seer modeling the opposing coalition's conditioned posterior), the planner evaluates worst-case adversary exposure $\Delta_{\text{adv}}(a) = \max_{G' \in \mathcal{G}_{\text{adv}}} \Delta_{G'}(a)$ and forms the **scale-preserving convex combination** $\Delta_{\text{eff}}(a) = (1 - \beta)\Delta_{\text{pub}}(a) + \beta \Delta_{\text{adv}}(a)$ ($\beta \in [0, 1]$, default $0.5$). Using a convex combination rather than an unnormalized sum preserves the numerical scale of $U_{\text{sig}}(a)$ and keeps Core's credal-interval Pareto shield and `frontier_policy.py` well-calibrated! Meanwhile, when `role="ally_audience"` spaces are active and a candidate requests `ally_signal_bonus_scale` $\gamma > 0$, $B_{\text{ally}}(a) = \gamma \max(0, \; \Delta_{\text{ally}}(a) - \Delta_{\text{pub}}(a))$ rewards actions that communicate more to informed teammates than to the public table. And when a candidate specifies a `signal_belief_target` query (such as a terminal identification shot), Core additionally computes credal lower and upper bounds $[U_{\text{sig,lo}}(a), U_{\text{sig,hi}}(a)]$ around $U_{\text{sig}}(a)$ so uncertain target probabilities are never over-confidently pruned.

---

### 3.2.2 Component 2: Approval-Weighted Continuation and Exact Combinatorial Leaf Scoring

Now let us look one step ahead to $V_{\text{cont}}(a)$: *what happens after move $a$ is played?*

First comes a vital boundary rule—**Terminal Transition Discipline**:

$$a \text{ is terminal} \implies V_{\text{cont}}(a) = 0.$$

Why enforce this explicitly? Consider an end-of-game decisive move (like the Assassin's final shot at Merlin after Good completes three quests). Once that shot is fired, *there is no tomorrow*—nobody gets another discussion round, and preserving cover no longer has future continuation value. Zeroing $V_{\text{cont}}$ on terminal transitions prevents an evolved rollout heuristic from hallucinating phantom future value on the final turn of the match.

For **non-terminal** moves, `ActionCandidate.outcome_branches` lists the possible next-step contingencies $b \in \mathcal{B}(a)$ (for instance, *"Proposal Approved"* vs. *"Proposal Rejected"*). How likely is each contingency $b$? Using each voter $v$'s online Beta-Bernoulli approval propensity $\alpha_v$ learned in Chapter 2, a branch requiring voter pattern $\{(v, y_v)\}$ ($y_v = 1$ for approve, $y_v = 0$ for reject) receives weight:

$$\tilde{w}(b) = p_0(b) \prod_{(v, y_v) \in \text{approvals}(b)} \alpha_v^{y_v} (1 - \alpha_v)^{1 - y_v}, \qquad w(b) = \frac{\tilde{w}(b)}{\sum_{b' \in \mathcal{B}(a)} \tilde{w}(b')}.$$

**Reading the Branch Weights**: If your dream proposal includes three players whose approval propensities $\alpha_v$ are currently $0.80$ and excludes two chronic obstructionists with $\alpha_v = 0.20$, the product $\prod \alpha_v^{y_v}(1-\alpha_v)^{1-y_v}$ automatically boosts the weight of the *"Proposal Approved"* branch. Conversely, proposing a team that alienates agreeable voters shifts probability mass onto the *"Proposal Rejected"* branch!

Next, how good is each branch leaf $b$ if it *is* reached? A plugin can supply static leaf features directly, or attach a domain-general **`belief_eval` query** asking the planner: *"Given my private `focal_space` beliefs right now, what is the probability that subset $E$ contains at least $r$ hidden targets from $T$ who succeed in disrupting the outcome when each target disrupts independently at rate $q$?"*

Before letting the symbols intimidate you, read that question in plain English:
1. First, ask `focal_space`: *"What is the probability that exactly $c$ seats inside subset $E$ hold target labels $T$?"* Call that exact marginal count probability $P_{\text{foc}}(\text{count} = c)$. (Obviously, if $c < r$, fewer than $r$ saboteurs are present, so sabotage is *impossible*!)
2. Second, when $c \ge r$ targets *are* present and each independently plays a sabotage card with probability $q$ (`sabotage_rate`), how likely do at least $r$ of them sabotage? That is just the upper tail of a standard $\text{Binomial}(c, q)$ coin-toss sum: $1 - \sum_{f=0}^{r-1} \binom{c}{f} q^f (1-q)^{c-f}$. (Notice how simple the common deterministic case $q = 1.0$ becomes: when $q = 1$, $(1-q)^{c-f} = 0$ for $f < c$, so the binomial factor collapses to $1$ whenever $c \ge r$!)

Putting steps 1 and 2 together yields the exact failure probability $p_{\text{fail}}$:

$$p_{\text{fail}} = \sum_{c = r}^{|E|} P_{\text{foc}}\!\bigl(|\{j \in E : \omega_j \in T\}| = c\bigr) \cdot \left(1 - \sum_{f=0}^{r-1} \binom{c}{f} q^f (1-q)^{c-f}\right).$$

From $p_{\text{fail}}$, the planner populates the leaf's expected utility $(1 - p_{\text{fail}}) v_{\text{clean}} + p_{\text{fail}} v_{\text{tainted}}$, certainty-scaled confidence $0.85 + 0.15 |1 - 2 p_{\text{fail}}|$, and risk—alongside **credal worst-case and best-case leaves** computed across the minimum and maximum supported target counts $c$ in `focal_space`! Core pre-normalizes all numeric inputs (`value`, `confidence` $\in [0, 1]$, `support` $\in [0, 10]$, `risk` $\in [0, 2]$, `branch_probability` $\in [0, 1]$), short-circuits every terminal branch to `0.0` *before* calling any evolved code, and hands each non-terminal leaf to the sandboxed evolvable slot **`leaf_evaluator.py`** (`score_nonterminal_leaf(payload) -> float`, Chapter 5; Generation-0 default: $S_{\text{leaf}}(b) = \text{value} \cdot \text{confidence} \cdot \text{support} - \text{risk}$, clamped to $[-10, 10]$). Summing across non-terminal contingencies yields the expected continuation value $V_{\text{cont}}(a)$, its shrunk credal interval $[V_{\text{cont,lo}}(a), V_{\text{cont,hi}}(a)]$, and Core-aggregated `expected_risk` and `expected_confidence`:

$$V_{\text{cont}}(a) = \sum_{\substack{b \in \mathcal{B}(a) \\ b \text{ non-terminal}}} w(b) \cdot S_{\text{leaf}}(b).$$

```mermaid
flowchart TD
    Cand["Legal Action Candidate a"] --> Sim["timeline.speculate()\nVerify public trace\n(discarded cleanly)"]
    Cand --> Shift["tracker.public_shift(a)\nTotal-Variation Shift"]
    Cand --> Breach["Commitment-Breach Audit\n(Flip without intervening evidence?)"]
    Shift --> Sig["Unconditional Signal\nU_sig(a) + Credal Bounds"]
    Breach --> Sig

    Cand --> Branches["Outcome Branches B(a)\nWeighted by online alpha_v"]
    Branches --> Scorer["Core Terminal Guard (0 if terminal)\n+ Exact belief_eval Bounds\n+ Sandboxed leaf_evaluator.py"]
    Scorer --> Cont["Continuation Value V_cont(a)\n+ Credal Bounds + Expected Risk"]

    Sig --> Shield["Core Hard Catastrophic Filter\n+ 3D Credal-Interval Pareto Shield\n(parameterized by frontier_policy.py)"]
    Cont --> Shield
    Shield --> Undom["Ranked Undominated Frontier\n(Passed to Reasoning LLM)"]
```

---

## 3.3 Core Credal-Interval Pareto Dominance Shield & `frontier_policy.py`

At this point, every legal move $a$ has an unconditional signal score $U_{\text{sig}}(a)$, a future continuation score $V_{\text{cont}}(a)$ with credal bounds $[V_{\text{cont,lo}}(a), V_{\text{cont,hi}}(a)]$, and an aggregated rollout risk `expected_risk`. Why don't we simply pick $\arg\max_a V_{\text{total}}(a)$ in Python and skip calling the language model altogether?

Think carefully about what a single scalar `argmax` throws away! Suppose you are Merlin on Round 2, comparing three team proposals:

> **Worked Example: Why Scalar `argmax` Fails and Credal Pareto Filtering Succeeds**
> | Candidate Move | Unconditional Signal $U_{\text{sig}}$ (Stealth) | Continuation $V_{\text{cont}}$ (Mission Value) | Scalar Sum $V_{\text{total}}$ | Strategic Meaning |
> | :--- | :---: | :---: | :---: | :--- |
> | **`propose_0_1`** | $-0.42$ *(High exposure!)* | $+0.85$ *(100% clean team)* | $+0.43$ | Privately optimal team, *but* excludes popular Seat 2 with zero public excuse—risks blowing Merlin's cover! |
> | **`propose_0_3`** | $-0.08$ *(Low exposure)* | $+0.55$ *(Moderate risk)* | $+0.47$ | Publicly natural compromise team; preserves Merlin's deep cover while testing Seat 3. |
> | **`propose_2_4`** | $-0.35$ *(High exposure)* | $-0.70$ *(Guaranteed fail!)* | $-1.05$ | **Strictly dominated blunder**: suspicious publicly *and* packed with known saboteurs privately! |

Look at `propose_0_1` versus `propose_0_3`:
- Neither is a blunder! They sit on opposite ends of a genuine **stealth-versus-mission-safety trade-off** that depends on subtle conversational context (is the score tied $2\text{--}2$ where Good *must* pass this mission at all costs, or is Good ahead $2\text{--}0$ where hiding Merlin from the Assassin matters far more?). A fixed linear sum $U_{\text{sig}} + V_{\text{cont}}$ arbitrarily collapses that rich trade-off to one choice.
- Meanwhile, `propose_2_4` is **worse on every single axis** than `propose_0_3` ($-0.35 < -0.08$ on signal *and* $-0.70 < +0.55$ on continuation). Under no rational weighting of stealth and value should `propose_2_4` ever be played!

CounterArc gets the best of both worlds via an **immutable Core 3-objective credal-interval Pareto dominance engine** parameterized by the sandboxed genome slot **`frontier_policy.py`** (`appraise_frontier(payload) -> dict`):

1. **Unconditional Catastrophic Pruning (Hard Core Invariant)**: *Before* `frontier_policy.py` is even called, Core strips every `catastrophic` move—whether flagged statically by the plugin or dynamically via **belief-conditioned catastrophic detection** (`catastrophic_if_zero_target`), which automatically flags $a$ whenever `focal_space` proves with mathematical certainty ($P_{\text{foc}}(\text{target count} = 0) \ge 1 - 10^{-9}$) that the move cannot succeed (for example, assassinating a player proven $0\%$ likely to be Merlin). Only if *every* legal action is catastrophic does Core retain the full list.
2. **Policy Parameterization (`frontier_policy.py`)**: Core passes the surviving non-catastrophic candidates (with their exact signal, exposure, ally bonus, commitment breaches, continuation value and credal bounds, expected risk/confidence, terminal flag, and `focal_entropy`/`public_entropy`) to `appraise_frontier(payload)`, which returns four bounded controls:
   - **`credal_conservatism` ($\kappa \in [0, 1]$, default $1.0$)**: Controls how wide each action's credal uncertainty interval is on `unconditional_signal` and `continuation_value`:
     $$[\ell_\kappa, u_\kappa] = \bigl[p - \kappa(p - \ell), \; p + \kappa(u - p)\bigr].$$
     At $\kappa = 1.0$, Core uses the full credal interval $[\ell, u]$ (never pruning a move whose optimistic bound overlaps a rival's pessimistic bound); at $\kappa = 0.0$, intervals collapse to point estimates $[p, p]$.
   - **`dominance_epsilon` ($\varepsilon \ge 0.0$, default $0.0$)**: Tolerance margin required before declaring strict interval dominance.
   - **`priority_scores` (`dict[str, float]`)**: Ranks surviving frontier actions for the LLM selector and deterministic fallback.
   - **`soft_veto_ids` (`list[str]`)**: Optional tactical vetoes applied *only* if at least one non-vetoed frontier action remains.
3. **Exact 3-Objective Credal-Interval Pareto Dominance (Hard Core Invariant)**: Core evaluates every eligible move across the three intervals $\bigl([\ell_{\text{sig}}, u_{\text{sig}}], \; [\ell_{\text{cont}}, u_{\text{cont}}], \; [s_{\text{safe}}, s_{\text{safe}}]\bigr)$, where the higher-is-better safety dimension is:
   $$s_{\text{safe}}(a) = -\text{expected\_risk}(a) - \mathbb{I}[\text{terminal}(a)].$$
   Move $a$ is eliminated **if and only if** some other non-catastrophic move $a'$ satisfies:
   $$\forall m \in \{1, 2, 3\}, \;\; \ell_m(a') \ge u_m(a) - \varepsilon \quad \text{and} \quad \exists m, \;\; \ell_m(a') > u_m(a) + \varepsilon.$$
   Core unconditionally guarantees a non-empty frontier.

In our table above, `propose_2_4` is cleanly pruned, while **both** `propose_0_1` and `propose_0_3` survive onto the Pareto frontier! The runtime presents all surviving undominated options—ranked by `priority_scores` and annotated with their exact `(total, exposure, continuation)` breakdowns, dual-space posteriors, coordination role, and `strategic_playbook.md`—to the language model to exercise contextual judgment.

![Multi-Objective Action Appraisal and Pareto Dominance Shielding](figures/ch03_pareto_shield.svg)

*Reading Figure 3.1*: Plotting candidate actions in the $(U_{\text{sig}}, V_{\text{cont}})$ plane reveals geometrically why scalar linear weighting is brittle: every green point on the upper-right staircase frontier represents a rational trade-off between **immediate public stealth** (horizontal axis) and **future mission utility** (vertical axis), whereas every gray or red-crossed action inside the shaded region is strictly inferior on *both* axes or provably zero-target catastrophic.

---

## 3.4 Summary

Chapter 3 turned passive beliefs into coordinated, forward-looking decisions:
- **Common-knowledge coordination** hashes the public episode stream alongside `scope="group"` coalition membership to assign rotating, collision-free sabotage quotas on simultaneous tasks without out-of-band communication.
- **Two-step speculative signaling** decomposes every move into its **unconditional public footprint** (total-variation shift on $P_{\text{pub}}$ plus unjustified commitment breaches, checked inside `timeline.speculate()`) and its **approval-weighted continuation value** (using online $\alpha_v$ propensities and exact `focal_space` combinatorics, clamped to $0$ on terminal moves).
- **Core credal-interval Pareto dominance shielding** (parameterized by `frontier_policy.py`) prunes catastrophic and interval-dominated blunders while handing the ranked trade-off frontier to the reasoning LLM.

Choosing the right *action* is half of playing at a table; the other half is **speaking**—convincing skeptical teammates to back your plan without letting a single drop of private truth slip through your words. How CounterArc achieves persuasive yet provably leak-free natural-language speech is the story of **Chapter 4**.

---

## Theoretical & Bibliographic Notes

- **Focal Points & Correlated Coordination**: Thomas C. Schelling (*The Strategy of Conflict*, Harvard University Press, 1960) introduced focal points for tacit coordination, and Robert J. Aumann (*"Subjectivity and Correlation in Randomized Strategies"*, *Journal of Mathematical Economics*, 1974) formalized how shared signals coordinate equilibrium play—realized cryptographically here via SHA-256 over common-knowledge public history.
- **Signaling Games**: Michael Spence (*"Job Market Signaling"*, *QJE*, 1973) and David M. Kreps & Cho In-Koo (*Econometrica*, 1987) showed that in incomplete-information games, actions carry endogenous informational costs/signals captured here by $U_{\text{sig}}(a)$ via total-variation divergence on $P_{\text{pub}}$.
- **Multi-Objective Pareto Filtering**: Vilfredo Pareto's dominance relation (1896) is widely used in multi-criteria decision analysis to eliminate dominated alternatives before invoking high-cost contextual preference models.

---

## Exercises

1. **Conceptual (Private vs. Public Hashing)**: Suppose a newcomer modifies `CommonKnowledgeCoordinator` to hash `timeline.all_episodes()` (the agent's entire private timeline) instead of querying exclusively through `POVSpec.public()`. Construct a concrete 5-player Avalon scenario with an Assassin and a Minion (plus Mordred or distinct private role-deal IDs) and show step-by-step why their computed rotation indices $r_1$ and $r_2$ can disagree, re-creating a double-fail collision.
2. **Analytical (Binomial `belief_eval` Calculation)**: Suppose Seat 0 is considering proposing 3-person team $E = \{0, 1, 2\}$ for a mission that fails if at least $r = 1$ saboteur plays a fail card. Under Seat 0's `focal_space`, the exact probabilities that $E$ contains $c \in \{0, 1, 2\}$ saboteurs are $P_{\text{foc}}(c = 0) = 0.30$, $P_{\text{foc}}(c = 1) = 0.50$, and $P_{\text{foc}}(c = 2) = 0.20$.
   - *(a)* Compute $p_{\text{fail}}$ when saboteurs always sabotage ($q = 1.0$).
   - *(b)* Compute $p_{\text{fail}}$ when saboteurs play "deep cover" half the time ($q = 0.5$).
3. **Analytical (Intervening Evidence & Commitment Auditing)**: At Step 4, Seat 1 states publicly: *"I will exclude Seat 3."* At Step 6, a discussion occurs in which Seat 2 talks only about Seat 4 (`participants = {2, 4}`). At Step 7, Seat 1 considers proposing team `{1, 3}`. Does `find_intervening_episode_ids` excuse Seat 1's reversal from `exclude(3)` to `include(3)`? What if at Step 6, Seat 3 had just succeeded cleanly on a 2-person mission `{1, 3}`?

---

## Implementation Pointers

- Common-knowledge coordination, SHA-256 public-history hashing, and sabotage quota allocation: [`src/counterarc/runtime/coordinator.py`](../../src/counterarc/runtime/coordinator.py)
- Speculative two-step signaling planner, `timeline.speculate()`, commitment auditing, credal-interval Pareto shield, and `leaf_evaluator.py` / `frontier_policy.py` invocation: [`src/counterarc/runtime/speculative_planner.py`](../../src/counterarc/runtime/speculative_planner.py)
- Runtime orchestration in `CounterArcAgent`: [`src/counterarc/runtime/agent.py`](../../src/counterarc/runtime/agent.py)
- Coordination, signaling, and credal-frontier invariant test suites: [`tests/test_runtime_signaling_and_coordination.py`](../../tests/test_runtime_signaling_and_coordination.py), [`tests/test_frontier_planner_invariants.py`](../../tests/test_frontier_planner_invariants.py)

---

**Previous**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md) | **Next**: [Chapter 4 — Credible Persuasion, Epistemic Verification, and Zero-Leak Speech](ch04_credible_persuasion_and_verified_speech.md)
