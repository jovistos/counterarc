# Chapter 3: Common-Knowledge Coordination, Speculative Signaling, and Action Selection

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Formulate the simultaneous symmetry-breaking dilemma for undercover coalitions lacking a private communication channel.
> 2. Explain how `SymmetryCoordinator` intersects public eligible rosters with active `scope="group"` common-knowledge memberships, rotates the coalition ranking via SHA-256 over public history to resolve typed `QuotaCoordinationSpec` and `PartitionCoordinationSpec` directives, and strictly enforces non-catastrophic directives inside `FrontierActionSelector`.
> 3. Derive and interpret the two-step speculative signaling equation decomposing unconditional public/adversary exposure and approval-weighted continuation value across **non-terminal `leaf_evaluator.py` leaves** and **direct `terminal_utility` leaves**.
> 4. Formulate **`FragileRoleSurvivalSpec` epistemic-exposure discounting** and explain how one domain-general equation simultaneously produces **fragile-role camouflage** (Merlin hiding) and **allied decoy cover** (Servant drawing adversary fire).
> 5. Justify why Core's credal-interval Pareto dominance shield—parameterized by the seven bounded controls of `frontier_policy.py`—prunes only strictly dominated or catastrophic (`SubsetZeroGuard`) moves, and trace how `FrontierActionSelector` pairs LLM judgment with a domain-neutral structural fallback and rich `PlannerTurnTrace` capture.

*By the end of Chapter 2, each seat possesses a sharp multi-perspective compass: `focal_space` estimates what is privately true, `public_space` tracks what a neutral spectator currently believes, opt-in `group_spaces` model subgroup or adversary observers, world-conditioned likelihoods capture Round-1 adversary gaze and retroactive inference, and $\alpha_v$ tracks how agreeable each voter at the table has been. Now the spotlight turns to Seat $i$ and the environment asks for a **move**. Bridging beliefs to action immediately confronts us with two classic game-theoretic dilemmas—one when allies act **simultaneously** in silence, and another when an actor moves **sequentially** in full view of the table.*

---

## 3.1 The Simultaneous Symmetry-Breaking Problem

Imagine two undercover partners—Seats 1 and 3—who have just managed to get *both* of themselves approved onto a 3-person mission team `{Seat 0, Seat 1, Seat 3}`. To sabotage the mission, the rules require **at least one** `fail` card. Crucially, the mission phase is **simultaneous** (`StageSpec.kind == "simultaneous"`), and after cards are shuffled, the public table sees **how many** `fail` cards were played!

Put yourself inside Seat 1's head—remembering that Seat 3 is running the *exact same rational agent architecture* across the table, with zero private chat allowed between you:

- **Strategy A ("Aggressive Sabotage")**: *"Whenever I am on a mission, play `fail`."* Both Seat 1 and Seat 3 follow Strategy A. Two `fail` cards flip onto the table! In a 5-player game with only two saboteurs in total, a 2-fail outcome on a 3-person team is a disaster: the public table immediately deduces via `SubsetConstraintOp` that at least two members of `{0, 1, 3}` are saboteurs, burning both covers for a quest that only needed *one* failure.
- **Strategy B ("Polite Deferral")**: *"When my partner is also on the mission, play `pass` and let my partner play `fail`."* Both Seat 1 and Seat 3 follow Strategy B. Zero `fail` cards are played! The mission succeeds for free, handing a point to the opposing side.
- **Strategy C ("Independent Coin Flip")**: Even if each partner independently plays `fail` with probability $p = 0.5$, $25\%$ of the time *both* fail and $25\%$ of the time *neither* fails—a $50\%$ coordination failure rate!

Game theorists recognize this dilemma as an **anti-coordination game** (structurally identical to Hawk–Dove or the Volunteer's Dilemma): both partners strongly want the asymmetric outcome $(\texttt{fail}, \texttt{pass})$ or $(\texttt{pass}, \texttt{fail})$, yet any symmetric deterministic policy collides.

How can two physically isolated minds achieve $100\%$ asymmetric coordination with **zero communication**? By exploiting what Robert Aumann (1974) called a **publicly observed correlating signal**—here, the public history of the match itself serves as a deterministic, rotating focal point!

### 3.1.1 Domain-Neutral Symmetry Coordination via Common-Knowledge Intersection

CounterArc's **`SymmetryCoordinator`** (`runtime/coordinator.py`) achieves completely domain-neutral coordination (zero role labels such as "disruptor" or "saboteur") in three steps:

1. **Active Common-Knowledge Group Discovery (`active_groups()`)**: The coordinator queries `timeline.epistemics.resolve_pov([self_id], at_step=head_step)` and collects every active `scope="group"` membership set $G \subseteq \mathcal{N}$ containing `self_id` with $|G| \ge 2$.
2. **Intersection With the Public Eligible Roster (`coordination_group(eligible_actors)`)**: A plugin supplies only the **publicly eligible actor set** $E$ (for example, the approved quest team) on `ActionCandidate.coordination`. The coordinator intersects $E$ with each active group $G$ (selecting the largest overlap containing `self_id`):
   $$
   C = E \cap G.
   $$
   A coordination directive applies **if and only if** `self_id` $\in C$ and $|C| \ge 2$. Good seats and isolated roles (such as Oberon in 7-player Avalon) hold no `scope="group"` coalition overlapping $E$, so `coordination_group` returns `None`.
3. **SHA-256 Public-History Rotation (`plan()`)**: Every member of $C$ retrieves the canonical public episode IDs strictly through `POVSpec.public()` (excluding speaker-local `ep_speech_*` episodes so every seat hashes the exact same environment-broadcast IDs) and computes:

$$
h_{\text{pub}} = \text{SHA256}\bigl(\text{join}(\text{sorted}(\text{public\_episode\_ids}))\bigr), \qquad d = \text{SHA256}\bigl(h_{\text{pub}} \,\|\, \text{sorted}(C)\bigr),
$$

$$
r = \text{int}(d_{0:16}, 16) \bmod |C|.
$$

Sorting $C$ by public seat order gives `ranked_members` $= (c_0, \dots, c_{|C|-1})$, and cyclic left-rotation by $r$ yields `rotated_members()` $= (c_r, c_{(r+1)\bmod |C|}, \dots, c_{(r-1)\bmod |C|})$.

### 3.1.2 Typed Quota and Partition Directives

From `rotated_members()`, `SymmetryCoordinator.resolve_action` resolves two domain-general coordination primitives (`core/epistemic_ir.py`):

- **`QuotaCoordinationSpec`** (`active_count` $= k$, `eligible_actors`, `active_action`, `passive_action`): The first $\min(k, |C|)$ actors in `rotated_members()` are assigned `active_action`; all remaining members of $C$ are assigned `passive_action` (verified against `legal_action_ids`).
- **`PartitionCoordinationSpec`** (`eligible_actors`, `ordered_actions` $= (a_0, \dots, a_{m-1})$): Actor at position $p$ in `rotated_members()` is assigned `ordered_actions[p % m]`, spreading symmetric teammates across distinct complementary actions.

> **Worked Micro-Example: Silent Quota Rotation Across Two Rounds**
> Suppose $G = (\texttt{seat\_1}, \texttt{seat\_3})$ and both seats land on a 3-seat quest team $E = (\texttt{seat\_0}, \texttt{seat\_1}, \texttt{seat\_3})$ requiring $k = 1$ failure (`QuotaCoordinationSpec(active_count=1, eligible_actors=E, active_action="fail", passive_action="pass")`):
> - **`seat_0`** has no active group overlapping $E$ $\implies$ `coordination_group(E) = None`.
> - **`seat_1` and `seat_3`** both compute $C = E \cap G = (\texttt{seat\_1}, \texttt{seat\_3})$.
> - **Round 2**: Hashing `h_pub || "seat_1,seat_3"` yields $r = 1 \pmod 2$, so `rotated_members()` $= (\texttt{seat\_3}, \texttt{seat\_1})$. Result: **`seat_3` plays `fail`, `seat_1` plays `pass`** $\implies$ exact 1-fail sabotage!
> - **Round 3**: Five new public events advance `h_pub`, shifting the hash to $r = 0 \pmod 2$, so `rotated_members()` $= (\texttt{seat\_1}, \texttt{seat\_3})$. Result: **`seat_1` plays `fail`, `seat_3` plays `pass`** $\implies$ exact 1-fail sabotage again, while the active role rotated seamlessly so opponents cannot spot a static pattern!

---

## 3.2 Speculative Two-Step Signaling Appraisal

Silent coordination solves simultaneous tasks within an informed group. What about the rest of the match—when a single actor stands before the table to propose a team, cast an open ballot, size a bet, or submit diplomatic orders?

Every public move in an imperfect-information game does **two things at once**:
1. **Today (Unconditional Public Signal)**: The instant you propose Team `{1, 4}`—*even if the table votes it down!*—everyone saw you make that proposal. If it shifts public or adversary beliefs awkwardly or contradicts a pledge you made two minutes ago, you pay an immediate exposure and credibility cost.
2. **Tomorrow (Conditional Continuation & Fragile-Role Survival)**: *Depending* on how the table reacts (approved vs. rejected), the game branches into next-step contingencies—each carrying either a non-terminal continuation value, an exact terminal utility, and an optional **fragile-role survival discount** measuring whether the opposing coalition will identify your team's fragile role after seeing this move!

CounterArc's `SpeculativeSignalingPlanner` (`runtime/planner.py`) consumes exclusively the typed lookahead algebra on `ActionCandidate` and scores each legal action $a \in A_{\text{legal}}$ as:

$$
V_{\text{total}}(a) = \underbrace{U_{\text{sig}}(a)}_{\text{Unconditional Public Signal}} + \underbrace{V_{\text{cont}}(a)}_{\text{Survival-Discounted Continuation / Terminal Value}}.
$$

---

### 3.2.1 Component 1: Unconditional Public Signal, Speculative Branching, and Commitment Auditing

1. **Transactional Timeline Speculation (`timeline.speculate()`)**: The planner opens a throwaway transactional branch on the agent's `canonarc` timeline, writes a synthetic public episode representing $a$, and checks via `POVSpec.public()` retrieval that the resulting public memory state is valid. When the `with timeline.speculate():` block exits, all speculative writes vanish automatically.
2. **Public & Adversary Belief Exposure ($\Delta_{\text{eff}}(a)$)**: Using `candidate.signaling_preview` (`ActionLikelihoodOp`, including world-conditioned likelihoods!), the planner calls lightweight single-space previews (`self_exposure_shift` / `space_exposure_shift`, copying only the targeted `ConstraintSpace` rather than deepcopying the tracker):
   - When no `adversary_observer` spaces are registered: $\Delta_{\text{eff}}(a) = \Delta_{\text{pub}}(a)$ and $B_{\text{ally}}(a) = 0$.
   - When `role="adversary_observer"` spaces $\mathcal{G}_{\text{adv}}$ are active (`--group-spaces all`): the planner finds the worst-case adversary exposure $(\beta, \Delta_{\text{adv}}^*) = \arg\max_{G' \in \mathcal{G}_{\text{adv}}} \Delta_{G'}(a)$ and forms the **scale-preserving convex combination** $\Delta_{\text{eff}}(a) = (1 - \beta)\Delta_{\text{pub}}(a) + \beta \Delta_{\text{adv}}^*$.
   - When `role="ally_audience"` spaces are active and `domain_features["ally_signal_bonus_scale"]` $= \gamma > 0$: $B_{\text{ally}}(a) = \gamma \max(0, \; \max_{G \in \mathcal{G}_{\text{ally}}} \Delta_G(a) - \Delta_{\text{pub}}(a))$.
3. **Intervening-Evidence Commitment Auditing**: Using `candidate.commitment_effects` (`CommitmentEffectSpec`), the planner checks the actor's active `CommitmentRecord`s via `active_commitments_provider`. Any polarity reversal (`affirm` $\leftrightarrow$ `deny`, `include` $\leftrightarrow$ `exclude`) counts as an unjustified **commitment breach** *if and only if* `canonarc.tom.find_intervening_episode_ids(...)` finds zero intervening episodes involving the target seats between the prior pledge and the current step.

Combining exposure and unjustified flip-flopping gives $E_{\text{pub}}(a)$ and $U_{\text{sig}}(a)$:

$$
E_{\text{pub}}(a) = \Delta_{\text{eff}}(a) + \lambda_{\text{breach}} \cdot |\text{breaches}(a)|, \qquad U_{\text{sig}}(a) = -\lambda_{\text{exp}} \cdot E_{\text{pub}}(a) + B_{\text{ally}}(a),
$$

with defaults $\lambda_{\text{breach}} = 0.25$ and $\lambda_{\text{exp}} = 1.0$ (or using an explicit `domain_features["signal_value"]` or typed **`signaling_target: SubsetProbabilityTarget`**, for which Core constructs shrunk credal bounds $[U_{\text{sig,lo}}(a), U_{\text{sig,hi}}(a)]$ around $p \cdot \text{scale}$).

---

### 3.2.2 Component 2: Approval-Weighted Continuation, Direct `terminal_utility`, and Typed `LeafSpec` Scoring

For each contingency $b \in \mathcal{B}(a)$ in `candidate.outcome_branches`, voter approval propensities $\alpha_v$ (Chapter 2) weight the branch via:

$$
\tilde{w}(b) = \max(0, p_0(b)) \prod_{(v, y_v) \in \text{approvals}(b)} \bigl(y_v \alpha_v + (1 - y_v)(1 - \alpha_v)\bigr), \qquad w(b) = \frac{\tilde{w}(b)}{\sum_{b' \in \mathcal{B}(a)} \tilde{w}(b')}.
$$

Each branch carries one of three typed **`LeafSpec`** variants (`PointLeafSpec`, `CredalLeafSpec`, or **`SubsetThresholdLeafSpec`**, which computes exact binomial activation probability $p_{\text{fail}} = \sum_{c = r}^{|E|} P_{\text{foc}}(c)\bigl[1 - \sum_{f=0}^{r-1} \binom{c}{f} q^f (1-q)^{c-f}\bigr]$ and worst/best supported credal leaves live against `focal_space`). Core then enforces a crisp separation between **terminal** and **non-terminal** leaves:

1. **Terminal Leaf / Branch Discipline (Bypassing `leaf_evaluator.py`, Reading Exact `terminal_utility`)**:
   Whenever `candidate.terminal`, `branch.terminal`, or `leaf.terminal` is `True`, Core **unconditionally bypasses `leaf_evaluator.py`**—preventing evolved continuation heuristics from inventing phantom future value when a match ends! Instead, Core reads exact **`branch.terminal_utility`** (falling back to `leaf.terminal_utility` across expected/worst/best leaves, clamped to $[-10, 10]$, or `0.0` when unspecified). This lets plugins express authentic end-of-game payoffs directly—for example, `terminal_utility = p_merlin` on Avalon's assassination shot or `terminal_utility = -0.05` on a match-point zero-Spy proposal—while still preventing heuristic distortion.
2. **Non-Terminal Leaves (`leaf_evaluator.py`)**:
   For guaranteed non-terminal leaves, Core pre-computes `support_weight` $= 2 \cdot \text{saturate}(\text{support}, 1.0) = \frac{2s}{s + 1} \in [0, 2)$, passes `expected_info_gain` (reserved seam for active VoI probing) alongside `(value, confidence, support, support_weight, risk, outcome, branch_probability, action_id, focal_id, domain_features)`, and invokes sandboxed **`leaf_evaluator.py`** (`score_nonterminal_leaf(payload) -> float`, clamped to $[-10, 10]$; Gen-0 default: $v (0.35 + 0.65 c) w_{\text{sup}} - r (1.15 - 0.15 c)$). When credal worst/best leaves differ from the expected leaf, Core shrinks the interval $25\%$ toward the expectation:
   $$
   S_{\text{lo}} = 0.25 S_{\text{exp}} + 0.75 \min(S_{\text{worst}}, S_{\text{best}}, S_{\text{exp}}), \qquad S_{\text{hi}} = 0.25 S_{\text{exp}} + 0.75 \max(S_{\text{worst}}, S_{\text{best}}, S_{\text{exp}}).
   $$
   Core captures up to 16 raw `leaf_payloads` per planning turn into `PlannerTurnTrace` for zero-LLM offline OPE replay (Chapter 7).

---

### 3.2.3 Component 3: Epistemic Exposure & Fragile-Role Survival Discounting (`FragileRoleSurvivalSpec`)

Now consider a profound strategic subtlety in asymmetric games with a terminal identification phase (such as Avalon's assassination of Merlin): **winning three quests does not win the match if your team's actions revealed who holds the fragile role!**

Rather than baking game-specific rules into the planner, CounterArc models fragile-role survival cleanly through **`OutcomeBranchSpec.fragile_survival: FragileRoleSurvivalSpec(target_labels, weight, baseline_utility)`** (`core/epistemic_ir.py`):

1. **Post-Action Adversary Identification Risk (`_identification_risk`)**: For candidate action $a$ with `signaling_preview` $\text{obs}(a)$, Core previews the post-action marginal $P_S^{\text{post}}(e \in L_{\text{frag}})$ across every `adversary_observer` group space $S \in \mathcal{O}$ (falling back to `public_space` when no adversary projection is registered) and computes the worst-case expected adversary hit probability under Seat $i$'s own focal truth:
   $$
   p_{\text{id}}(a) = \text{clamp}\!\left(\max_{S \in \mathcal{O}} \sum_{e \in \mathcal{N}} \max\!\bigl(0, P_{\text{foc}}(e \in L_{\text{frag}})\bigr) \cdot \max\!\bigl(0, P_S^{\text{post}}(e \in L_{\text{frag}})\bigr), \; 0, \; 1\right).
   $$
2. **Asymmetric Survival Discount (`_apply_survival_discount`)**: For every branch carrying `fragile_survival`, Core discounts **only positive gains above `baseline_utility` $u_0$** (applied uniformly to expected, lower, and upper values, for both terminal and non-terminal branches):
   $$
   u' = \begin{cases} u_0 + \max\!\Bigl(0, \; 1 - \text{clamp}(w, 0, 1) \cdot \text{clamp}(p_{\text{id}}(a), 0, 1)\Bigr) \cdot (u - u_0) & \text{if } u > u_0, \\ u & \text{if } u \le u_0. \end{cases}
   $$
   *(Why preserve $u \le u_0$? Because if an action already loses the match with $u = -0.5 < 0$, getting identified cannot "help" by shrinking a negative loss toward zero!)*

> **Worked Example: One Equation Produces *Both* Merlin Camouflage and Servant Decoy Cover!**
> Suppose we are at match point in 5-player Avalon (`weight` $w = 0.85$, $u_0 = 0.0$), and a team proposal yields raw continuation $u = +1.00$. Watch how the *exact same* `_identification_risk` formula behaves for two different Good seats:
> - **Case A — Focal Seat IS Merlin (`seat_0`)**: $P_{\text{foc}}(\text{seat\_0} = \text{Merlin}) = 1.0$, so $p_{\text{id}}(a) = P_{\text{adv}}^{\text{post}}(\text{seat\_0} = \text{Merlin})$.
>   - A **"loud"** Round-1 rejection of a tainted team spikes the Spies' posterior on `seat_0` from $0.33 \to 0.65$: discounted continuation drops to $(1 - 0.85 \times 0.65)(1.0) = \mathbf{0.448}$!
>   - A **"quiet"** camouflage move keeps $P_{\text{adv}}^{\text{post}}(\text{seat\_0}) = 0.30$: discounted continuation stays $(1 - 0.85 \times 0.30)(1.0) = \mathbf{0.745}$! **Merlin automatically chooses camouflage.**
> - **Case B — Focal Seat IS a Loyal Servant (`seat_1`)**: `seat_1` knows it is *not* Merlin ($P_{\text{foc}}(\text{seat\_1} = \text{Merlin}) = 0$), and puts $0.50$ each on the other two Good seats `{seat_0, seat_2}`.
>   - Suppose `seat_1` takes a **"loud" decoy action** that makes the Spies suspect *`seat_1`* is Merlin ($P_{\text{adv}}^{\text{post}}(\text{seat\_1}) = 0.60$, pulling mass *off* `seat_0` and `seat_2` down to $0.20$ each!).
>   - Because $P_{\text{foc}}(\text{seat\_1} = \text{Merlin}) = 0$, the cross-product $p_{\text{id}} = 0 \cdot 0.60 + 0.50 \cdot 0.20 + 0.50 \cdot 0.20 = \mathbf{0.20}$ (down from $0.33$)!
>   - Discounted continuation **rises** from $0.720 \to 0.830$! Without a single line of Servant-specific code, **Servants emerge as active decoys drawing the Assassin's fire away from Merlin!**

Summing the survival-discounted branch values gives $V_{\text{cont}}(a)$ (and its credal bounds $[V_{\text{cont,lo}}(a), V_{\text{cont,hi}}(a)]$), while the weighted mean `identification_risk` is exposed in `metadata["domain_features"]["identification_risk"]` and rendered directly inside `FrontierActionSelector`'s frontier prompt (`id_risk=...`).

```mermaid
flowchart TD
    Cand["Typed ActionCandidate a"] --> Sim["timeline.speculate()\nVerify public trace\n(discarded cleanly)"]
    Cand --> Shift["self_exposure_shift(signaling_preview)\n+ Adversary Blend / Ally Bonus"]
    Cand --> Breach["Commitment-Breach Audit\n(commitment_effects vs. active pledges)"]
    Shift --> Sig["Unconditional Signal\nU_sig(a) + Credal Bounds"]
    Breach --> Sig

    Cand --> Branches["OutcomeBranchSpec B(a)\nWeighted by online alpha_v"]
    Branches --> Scorer["Terminal: direct terminal_utility (bypass slot)\nNon-terminal: Point/Credal/SubsetThreshold\n+ Sandboxed leaf_evaluator.py"]
    Scorer --> Surv["FragileRoleSurvivalSpec\nPost-Action _identification_risk\n& Survival Discount (u > u_0)"]
    Surv --> Cont["Continuation Value V_cont(a)\n+ Credal Bounds + Expected Risk"]

    Sig --> Shield["Core Hard Catastrophic Filter (SubsetZeroGuard)\n+ Credal-Interval Pareto Shield\n(7 controls from frontier_policy.py)"]
    Cont --> Shield
    Shield --> Sel["FrontierActionSelector\n(Strict Coordination Override /\nLLM JSON + Structural Fallback)"]
```

---

## 3.3 Core Credal-Interval Pareto Dominance Shield & `frontier_policy.py`

At this point, every legal move $a$ has an unconditional signal interval $[U_{\text{sig,lo}}, U_{\text{sig,hi}}]$, a survival-discounted continuation interval $[V_{\text{cont,lo}}, V_{\text{cont,hi}}]$, and an expected risk. Why not simply pick $\arg\max_a V_{\text{total}}(a)$ in Python?

> **Worked Example: Why Scalar `argmax` Fails and Credal Pareto Filtering Succeeds**
> | Candidate Move | Unconditional Signal $U_{\text{sig}}$ (Stealth) | Continuation $V_{\text{cont}}$ (Mission Value) | Scalar Sum $V_{\text{total}}$ | Strategic Meaning |
> | :--- | :---: | :---: | :---: | :--- |
> | **`propose:0,1`** | $-0.42$ *(High exposure!)* | $+0.85$ *(100% clean team)* | $+0.43$ | Privately optimal team, *but* excludes popular Seat 2 with zero public excuse—risks blowing Merlin's cover! |
> | **`propose:0,3`** | $-0.08$ *(Low exposure)* | $+0.55$ *(Moderate risk)* | $+0.47$ | Publicly natural compromise team; preserves deep cover while testing Seat 3. |
> | **`propose:2,4`** | $-0.35$ *(High exposure)* | $-0.70$ *(Guaranteed fail!)* | $-1.05$ | **Strictly dominated blunder**: suspicious publicly *and* packed with known saboteurs privately! |

CounterArc preserves genuine trade-offs while pruning strictly dominated blunders via an **immutable Core credal-interval Pareto dominance engine** parameterized by **`frontier_policy.py`** (`appraise_frontier(payload) -> dict`):

1. **Unconditional Catastrophic Pruning (Hard Core Invariant)**: *Before* `frontier_policy.py` runs, Core strips every move flagged `candidate.catastrophic=True` **or** triggered by **`candidate.catastrophic_guard: SubsetZeroGuard`** ($P_{\text{foc}}(\text{count}(E, T) = 0) \ge 1 - 10^{-9}$). Only if *every* legal action is catastrophic does Core retain the full list.
2. **Policy Parameterization (`frontier_policy.py`, 7 Bounded Controls)**: Core passes all surviving non-catastrophic candidates (with signal/continuation intervals, `credal_width`, `safety_value`, `expected_risk`, `expected_confidence`, `commitment_breaches`, `terminal_transition`, `domain_features` including `identification_risk`, and prior-capacity-normalized `focal_entropy`/`public_entropy`) to `appraise_frontier(payload)`, which returns:
   - **`credal_conservatism` ($\kappa \in [0, 1]$)**: Scales each credal interval around its point estimate $p$:
     $$
     [\ell_\kappa, u_\kappa] = \bigl[p - \kappa(p - \min(p, \ell)), \; p + \kappa(\max(p, u) - p)\bigr].
     $$
     *(Generation-0 default: $\kappa = \text{lerp}(0.75, 1.0, \text{uncertainty})$, widening protection as entropy rises.)*
   - **`dominance_epsilon` ($\varepsilon \in [0, 10]$)**: Tolerance margin required before declaring strict interval dominance.
   - **`pareto_axes`**: Non-empty subset of `{"signal", "continuation", "safety", "exploration"}` (where `"exploration"` is the reserved additive seam for active Value-of-Information probing; **Core unconditionally forces `"continuation"` $\in$ `pareto_axes`** so evolved code can never drop expected game value!).
   - **`terminal_safety_penalty` ($\lambda_{\text{term}} \in [0, 2]$, default $1.0$)**: Controls the terminal-transition penalty on the safety axis:
     $$
     s_{\text{safe}}(a) = -\text{expected\_risk}(a) - \lambda_{\text{term}} \cdot \mathbb{I}[\text{terminal}(a)].
     $$
   - **`protect_top_priority` (`bool`)**: When `True`, shields the highest-priority survivor from `soft_veto_ids`.
   - **`priority_scores` (`dict[str, float]`)**: Ranks surviving frontier actions (Generation-0 blends point and lower bounds with pessimism $0.25\kappa$).
   - **`soft_veto_ids` (`list[str]`)**: Optional tactical vetoes applied *only* if at least one non-vetoed frontier action remains.
3. **Exact Credal-Interval Pareto Dominance (Hard Core Invariant)**: Across the active `pareto_axes`, move $a$ is eliminated **if and only if** some other non-catastrophic move $a'$ satisfies:
   $$
   \forall m \in \text{pareto\_axes}, \;\; \ell_m(a') \ge u_m(a) - \varepsilon \quad \text{and} \quad \exists m \in \text{pareto\_axes}, \;\; \ell_m(a') > u_m(a) + \varepsilon.
   $$
   Core guarantees a non-empty surviving frontier.

![Multi-Objective Action Appraisal and Pareto Dominance Shielding](figures/ch03_pareto_shield.svg)

*Reading Figure 3.1*: Plotting candidate actions in the $(U_{\text{sig}}, V_{\text{cont}})$ plane shows geometrically why scalar linear weighting is brittle: every green point on the upper-right frontier represents a rational trade-off between **immediate public stealth** and **future mission utility**, whereas every gray or red-crossed action inside the shaded region is strictly inferior or blocked by `SubsetZeroGuard`.

---

## 3.4 Frontier Action Selection, Strict Coordination Enforcement, and Rich Turn Traces (`FrontierActionSelector`)

Once `SpeculativeSignalingPlanner` returns `PlanningResult` and `SymmetryCoordinator` resolves any applicable group directive, **`FrontierActionSelector`** (`runtime/selector.py`) selects a single legal `action_id`:

1. **Strict Coordination Override & Singleton Short-Circuit**:
   - If `SymmetryCoordinator` returns a non-catastrophic `coordination_action`, Core sets `allowed_actions = [coordination_action]`—**strictly enforcing** the correlated quota/partition directive so the LLM cannot break symmetry by second-guessing the hash!
   - Otherwise, `allowed_actions` is the surviving undominated frontier. Whenever `len(allowed_actions) <= 1`, the selector returns immediately with `used_llm=False, fallback_used=False`, saving an unnecessary LLM call!
2. **Dual-Table Prompt Context**: When $\ge 2$ frontier actions remain, the selector renders four concise blocks—POV timeline (`WorldMemoryAdapter`), `public` and `focal` `ConstraintSpace` posteriors, `SymmetryCoordinator` rotation rank/directive, and the priority-ranked undominated frontier (including `id_risk=...` whenever `FragileRoleSurvivalSpec` was evaluated)—followed by `PLAYBOOK:` (`strategic_playbook.md` *only*; never `persuasion_framer.md`).
3. **LLM Selection & Domain-Neutral Structural Fallback**: The model returns strict JSON `{"action_id": "..."}` checked against `allowed_actions`. If the client is an unconfigured offline stub, raises an error, or returns an illegal ID, `FrontierActionSelector._fallback` applies a domain-neutral cascade:
   1. `coordination_action` (if non-catastrophic), else
   2. `TurnContext.preferred_action_id` when on the frontier, else
   3. the highest `(effective_priority, action_id)` surviving undominated action.
4. **Hindsight-Ready `PlannerTurnTrace`**: Every planning turn logs a rich `PlannerTurnTrace` (`runtime/trace.py`) recording `candidates_total`, `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `selected_action_id`, `coordinated_action_id`, `fallback_used`, `used_llm`, `frontier_size`, `selected_risk`, `selected_continuation`, `selected_terminal`, `selected_priority`, up to 16 raw **`leaf_payloads`**, and **`candidate_summaries`** carrying **`belief_eval_specs`** (`signaling_target` and `subset_threshold` metadata)—the exact records that Chapter 7's hindsight omniscient counterfactual critic and zero-LLM offline OPE engine replay without a single extra rollout!

---

## 3.5 Summary

Chapter 3 turned passive beliefs into coordinated, survival-aware, Pareto-shielded decisions:
- **`SymmetryCoordinator`** intersects public eligible rosters with active `scope="group"` common-knowledge memberships, rotates the ranking via SHA-256 over public history, and strictly enforces non-catastrophic `QuotaCoordinationSpec`/`PartitionCoordinationSpec` directives inside `FrontierActionSelector`.
- **`SpeculativeSignalingPlanner`** decomposes every `ActionCandidate` into its **unconditional public/adversary signal** (checked inside `timeline.speculate()` alongside commitment-breach auditing) and its **approval-weighted value**—using direct **`terminal_utility`** on terminal moves (bypassing `leaf_evaluator.py`) and sandboxed `leaf_evaluator.py` on non-terminal `PointLeafSpec`/`CredalLeafSpec`/`SubsetThresholdLeafSpec` leaves, discounted by **`FragileRoleSurvivalSpec`** to yield both **Merlin camouflage** and **Servant decoy cover**.
- **Core's credal-interval Pareto dominance shield** (`SubsetZeroGuard` + seven bounded controls from `frontier_policy.py` with mandatory `continuation` axis and reserved `"exploration"` seam) prunes catastrophic and interval-dominated blunders while logging hindsight-ready `PlannerTurnTrace`s.

Choosing the right *action* is half of playing at a table; the other half is **speaking**—previewing the exact persuasive alignment and identification risk of an utterance before drafting a word, calibrating rhetorical posture, and verifying every draft against leaks. That is the story of **Chapter 4**.

---

## Theoretical & Bibliographic Notes

- **Focal Points & Correlated Coordination**: Thomas C. Schelling (*The Strategy of Conflict*, Harvard University Press, 1960) introduced focal points for tacit coordination, and Robert J. Aumann (*"Subjectivity and Correlation in Randomized Strategies"*, *Journal of Mathematical Economics*, 1974) formalized correlated equilibrium—realized cryptographically here via SHA-256 over common-knowledge public history.
- **Signaling Games & Information Concealment**: Michael Spence (*"Job Market Signaling"*, *QJE*, 1973) and In-Koo Cho & David M. Kreps (*Econometrica*, 1987) showed that actions carry endogenous informational costs; `FragileRoleSurvivalSpec` extends this principle to terminal role-identification survival in asymmetric team games.
- **Credal Sets & Interval Dominance**: Isaac Levi (*The Enterprise of Knowledge*, MIT Press, 1980) and Peter Walley (*Statistical Reasoning with Imprecise Probabilities*, 1991) formalized interval-dominance decision rules under imprecise probabilities—motivating Core's credal-interval Pareto shield.

---

## Exercises

1. **Conceptual (Why Intersect Eligible Actors With `active_groups()`)**: Suppose a plugin passes the full public 3-seat quest team `eligible_actors = ("seat_0", "seat_1", "seat_2")` on `QuotaCoordinationSpec(active_count=1, active_action="fail", passive_action="pass")`, where `seat_0` is Good and `seat_1, seat_2` are informed Evil allies. Trace what breaks if `SymmetryCoordinator` skipped `coordination_group()` and rotated over all 3 seats instead of intersecting with `active_groups()`.
2. **Analytical (Fragile-Role Survival Discounting for Merlin vs. Servant)**: Using `_apply_survival_discount` ($u' = u_0 + \max(0, 1 - w p_{\text{id}})(u - u_0)$ for $u > u_0$) with $w = 0.85, u_0 = 0.0$:
   - *(a)* Suppose Action $A$ has raw continuation $u = +0.80$ and yields $p_{\text{id}} = 0.60$, while Action $B$ has $u = +0.70$ and yields $p_{\text{id}} = 0.20$. Compute $u'(A)$ and $u'(B)$ and determine which action wins.
   - *(b)* Now suppose a blunder action has $u = -0.50 < u_0$ and $p_{\text{id}} = 0.90$. What is $u'$ and why must `_apply_survival_discount` leave values $\le u_0$ untouched?
3. **Analytical (Binomial `SubsetThresholdLeafSpec` Calculation)**: Suppose Seat 0 is evaluating a 3-person team $E = \{0, 1, 2\}$ with `threshold_count` $r = 1$. Under Seat 0's `focal_space`, $P_{\text{foc}}(c = 0) = 0.30$, $P_{\text{foc}}(c = 1) = 0.50$, and $P_{\text{foc}}(c = 2) = 0.20$.
   - *(a)* Compute $p_{\text{fail}}$ when `activation_rate` $q = 1.0$, and when $q = 0.5$.
   - *(b)* What are the minimum and maximum supported conditional failure probabilities used to construct the worst-case and best-case credal leaves when $q = 0.5$?
4. **Analytical (Credal Conservatism & Interval Dominance)**: Consider two non-catastrophic actions on `pareto_axes = ("signal", "continuation")` with $\varepsilon = 0$: Action $A$ has signal $-0.10 \in [-0.20, 0.00]$ and continuation $0.60 \in [0.40, 0.80]$; Action $B$ has signal $-0.05 \in [-0.08, -0.02]$ and continuation $0.70 \in [0.65, 0.75]$. Show that at $\kappa = 0.0$, $B$ strictly dominates $A$, whereas at $\kappa = 1.0$, both survive onto the frontier.

---

## Implementation Pointers

- Domain-neutral common-knowledge coordination (`SymmetryCoordinator`, `CoordinationPlan`): [`src/counterarc/runtime/coordinator.py`](../../src/counterarc/runtime/coordinator.py)
- Speculative two-step signaling planner, `terminal_utility`, `FragileRoleSurvivalSpec` survival discounting, `SubsetThresholdLeafSpec`, and Core credal-interval Pareto shield (`SpeculativeSignalingPlanner`, `PlannedAction`, `PlanningResult`): [`src/counterarc/runtime/planner.py`](../../src/counterarc/runtime/planner.py)
- Frontier action selector, strict coordination override, and deterministic structural fallback (`FrontierActionSelector`, `SelectionResult`): [`src/counterarc/runtime/selector.py`](../../src/counterarc/runtime/selector.py)
- Hindsight-ready online planner traces (`PlannerTurnTrace`): [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- Coordination, signaling, credal-frontier, and fragile-survival test suites: [`tests/test_runtime_signaling_and_coordination.py`](../../tests/test_runtime_signaling_and_coordination.py), [`tests/test_frontier_planner_invariants.py`](../../tests/test_frontier_planner_invariants.py), [`tests/test_epistemic_exposure_and_survival.py`](../../tests/test_epistemic_exposure_and_survival.py)

---

**Previous**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md) | **Next**: [Chapter 4 — Credible Persuasion, Discourse Policy, and Verified Speech](ch04_credible_persuasion_and_verified_speech.md)
