# Chapter 3: Common-Knowledge Coordination, Speculative Signaling, and Action Selection

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Formulate the simultaneous symmetry-breaking dilemma for undercover coalitions lacking a private communication channel.
> 2. Explain how `SymmetryCoordinator` intersects public eligible rosters with active `scope="group"` common-knowledge memberships and rotates the coalition ranking via SHA-256 over public history to resolve typed `QuotaCoordinationSpec` and `PartitionCoordinationSpec` directives.
> 3. Derive and interpret the two-step speculative signaling equation decomposing unconditional public/adversary exposure and approval-weighted continuation value over typed `LeafSpec` branches (`PointLeafSpec`, `CredalLeafSpec`, `SubsetThresholdLeafSpec`).
> 4. Explain how transactional timeline speculation (`timeline.speculate()`) and intervening-evidence commitment auditing prevent self-inflicted credibility collapse.
> 5. Justify why Core's credal-interval Pareto dominance shield—parameterized by the seven bounded controls of `frontier_policy.py`—prunes only strictly dominated or catastrophic (`SubsetZeroGuard`) moves, and trace how `FrontierActionSelector` pairs LLM judgment with a domain-neutral structural fallback.

*By the end of Chapter 2, each seat possesses a sharp multi-perspective compass: `focal_space` estimates what is privately true, `public_space` tracks what a neutral spectator currently believes, opt-in `group_spaces` model subgroup or adversary observers, and $\alpha_v$ tracks how agreeable each voter at the table has been. Now the spotlight turns to Seat $i$ and the environment asks for a **move**. Bridging beliefs to action immediately confronts us with two classic game-theoretic dilemmas—one when allies act **simultaneously** in silence, and another when an actor moves **sequentially** in full view of the table.*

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

Recall from Chapter 1 why we insisted on delivering coalition membership via a single `scope="group"` event rather than separate private whispers, and why plugins must never leak hidden coalition membership on public `ActionCandidate` fields. CounterArc v2's **`SymmetryCoordinator`** (`runtime/coordinator.py`) achieves completely domain-neutral coordination (zero role labels such as "disruptor" or "saboteur") in three steps:

1. **Active Common-Knowledge Group Discovery (`active_groups()`)**: The coordinator queries `timeline.epistemics.resolve_pov([self_id], at_step=head_step)` and collects every active `scope="group"` membership set $G \subseteq \mathcal{N}$ containing `self_id` with $|G| \ge 2$.
2. **Intersection With the Public Eligible Roster (`coordination_group(eligible_actors)`)**: A plugin supplies only the **publicly eligible actor set** $E$ (for example, the approved quest team) on `ActionCandidate.coordination`. The coordinator intersects $E$ with each active group $G$:
   $$
   C = E \cap G.
   $$
   A coordination directive applies **if and only if** `self_id` $\in C$ and $|C| \ge 2$! Notice how cleanly this preserves epistemic honesty:
   - Good seats and isolated roles (such as Oberon in 7-player Avalon) hold no `scope="group"` coalition overlapping $E$, so `coordination_group` returns `None`—they never learn who is covertly allied!
   - When two informed allies land on a 3-seat quest team `{seat_0 (Good), seat_1 (Evil), seat_3 (Evil)}`, both Evil seats compute the exact same overlap $C = \{\texttt{seat\_1}, \texttt{seat\_3}\}$, automatically excluding `seat_0`!
3. **SHA-256 Public-History Rotation (`plan()`)**: Every member of $C$ retrieves the canonical public episode IDs strictly through `POVSpec.public()` (excluding speaker-local `ep_speech_*` episodes so every seat hashes the exact same environment-broadcast IDs) and computes:

$$
h_{\text{pub}} = \text{SHA256}\bigl(\text{join}(\text{sorted}(\text{public\_episode\_ids}))\bigr), \qquad d = \text{SHA256}\bigl(h_{\text{pub}} \,\|\, \text{sorted}(C)\bigr),
$$

$$
r = \text{int}(d_{0:16}, 16) \bmod |C|.
$$

Sorting $C$ by public seat order gives `ranked_members` $= (c_0, \dots, c_{|C|-1})$, and cyclic left-rotation by $r$ yields `rotated_members()` $= (c_r, c_{(r+1)\bmod |C|}, \dots, c_{(r-1)\bmod |C|})$.

### 3.1.2 Typed Quota and Partition Directives

From `rotated_members()`, `SymmetryCoordinator.resolve_action` resolves two completely domain-general coordination primitives (`core/epistemic_ir.py`):

- **`QuotaCoordinationSpec`** (`active_count` $= k$, `eligible_actors`, `active_action`, `passive_action`): The first $\min(k, |C|)$ actors in `rotated_members()` are assigned `active_action`; all remaining members of $C$ are assigned `passive_action` (verified against `legal_action_ids`).
- **`PartitionCoordinationSpec`** (`eligible_actors`, `ordered_actions` $= (a_0, \dots, a_{m-1})$): Actor at position $p$ in `rotated_members()` is assigned `ordered_actions[p % m]`, spreading symmetric teammates across distinct complementary actions (such as covering different targets or provinces simultaneously).

> **Worked Micro-Example: Silent Quota Rotation Across Two Rounds**
> Suppose $G = (\texttt{seat\_1}, \texttt{seat\_3})$ and both seats land on a 3-seat quest team $E = (\texttt{seat\_0}, \texttt{seat\_1}, \texttt{seat\_3})$ requiring $k = 1$ failure (`QuotaCoordinationSpec(active_count=1, eligible_actors=E, active_action="fail", passive_action="pass")`):
> - **`seat_0`** has no active group overlapping $E$ $\implies$ `coordination_group(E) = None` (receives no directive).
> - **`seat_1` and `seat_3`** both compute $C = E \cap G = (\texttt{seat\_1}, \texttt{seat\_3})$.
> - **Round 2**: Hashing `h_pub || "seat_1,seat_3"` yields $r = 1 \pmod 2$, so `rotated_members()` $= (\texttt{seat\_3}, \texttt{seat\_1})$. Result: **`seat_3` plays `fail`, `seat_1` plays `pass`** $\implies$ exact 1-fail sabotage!
> - **Round 3**: Five new public events advance `h_pub`, shifting the hash to $r = 0 \pmod 2$, so `rotated_members()` $= (\texttt{seat\_1}, \texttt{seat\_3})$. Result: **`seat_1` plays `fail`, `seat_3` plays `pass`** $\implies$ exact 1-fail sabotage again, while the active role rotated seamlessly so opponents cannot spot a static pattern!

---

## 3.2 Speculative Two-Step Signaling Appraisal

Silent coordination solves simultaneous tasks within an informed group. What about the rest of the match—when a single actor stands before the table to propose a team, cast an open ballot, size a bet, or submit diplomatic orders?

In a perfect-information game like chess, evaluating a move $a$ means asking one question: *"How good is the board state after $a$?"* In an imperfect-information game, every public move does **two things at once**:

1. **Today (Unconditional Public Signal)**: The very instant you propose Team `{1, 4}`—*even if the rest of the table immediately votes your proposal down!*—everyone saw you make that proposal. If Team `{1, 4}` looks bizarre under the public record $P_{\text{pub}}$, or contradicts a pledge you made two minutes ago, you pay an immediate exposure and credibility cost.
2. **Tomorrow (Conditional Continuation)**: *Depending* on how the table reacts to your move (e.g., whether enough voters approve your proposed team or reject it), the game branches into different next-step states with different expected payoffs under your private truth $P_{\text{foc}}$.

CounterArc's `SpeculativeSignalingPlanner` (`runtime/planner.py`) consumes exclusively the typed lookahead algebra on `ActionCandidate` and scores each legal action $a \in A_{\text{legal}}$ as:

$$
V_{\text{total}}(a) = \underbrace{U_{\text{sig}}(a)}_{\text{Unconditional Public Signal}} + \underbrace{V_{\text{cont}}(a)}_{\text{Outcome-Branched Continuation}}.
$$

---

### 3.2.1 Component 1: Unconditional Public Signal, Speculative Branching, and Commitment Auditing

How do we measure the immediate public cost (or signaling value) $U_{\text{sig}}(a)$ of move $a$ *before* committing to it?

1. **Transactional Timeline Speculation (`timeline.speculate()`)**: The planner opens a throwaway transactional branch on the agent's `canonarc` timeline, writes a synthetic public episode representing $a$, and checks via `POVSpec.public()` retrieval that the resulting public memory state is valid. When the `with timeline.speculate():` block exits, all speculative writes vanish automatically—never polluting real memory.
2. **Public & Adversary Belief Exposure ($\Delta_{\text{eff}}(a)$)**: Using `candidate.signaling_preview` (`ActionLikelihoodOp`), the planner queries `tracker.self_exposure_shift(obs(a))` (Section 2.5) to measure how far $a$ jolts `public_space` and discloses the actor's focal role.
   - When `--group-spaces off` (default): $\Delta_{\text{eff}}(a) = \Delta_{\text{pub}}(a)$ and $B_{\text{ally}}(a) = 0$.
   - When `role="adversary_observer"` spaces $\mathcal{G}_{\text{adv}}$ are active (`--group-spaces all`): the planner evaluates worst-case adversary exposure $\Delta_{\text{adv}}(a) = \max_{G' \in \mathcal{G}_{\text{adv}}} \Delta_{G'}(a)$ and forms the **scale-preserving convex combination** $\Delta_{\text{eff}}(a) = (1 - \beta)\Delta_{\text{pub}}(a) + \beta \Delta_{\text{adv}}(a)$ ($\beta = \text{spec.blend\_weight} \in [0, 1]$).
   - When `role="ally_audience"` spaces are active and `domain_features["ally_signal_bonus_scale"]` $= \gamma > 0$: $B_{\text{ally}}(a) = \gamma \max(0, \; \Delta_{\text{ally}}(a) - \Delta_{\text{pub}}(a))$ rewards moves that inform allies more than the public table.
3. **Intervening-Evidence Commitment Auditing**: Using `candidate.commitment_effects` (`CommitmentEffectSpec`), the planner checks the actor's active `CommitmentRecord`s on the timeline (`_active_commitments`). Any polarity reversal (`affirm` $\leftrightarrow$ `deny`, `include` $\leftrightarrow$ `exclude`) counts as an unjustified **commitment breach** *if and only if* `canonarc.tom.find_intervening_episode_ids(...)` finds zero intervening episodes involving the target seats between the prior pledge and the current step!

Combining exposure and unjustified flip-flopping gives $E_{\text{pub}}(a)$ and $U_{\text{sig}}(a)$:

$$
E_{\text{pub}}(a) = \Delta_{\text{eff}}(a) + \lambda_{\text{breach}} \cdot |\text{breaches}(a)|, \qquad U_{\text{sig}}(a) = -\lambda_{\text{exp}} \cdot E_{\text{pub}}(a) + B_{\text{ally}}(a),
$$

with defaults $\lambda_{\text{breach}} = 0.25$ and $\lambda_{\text{exp}} = 1.0$ (or using an explicit `domain_features["signal_value"]` or typed **`signaling_target: SubsetProbabilityTarget`**, for which Core also constructs shrunk credal bounds $[U_{\text{sig,lo}}(a), U_{\text{sig,hi}}(a)]$ around $p \cdot \text{scale}$ so uncertain target probabilities are never over-confidently pruned).

---

### 3.2.2 Component 2: Approval-Weighted Continuation and Typed `LeafSpec` Scoring

Now let us look one step ahead to $V_{\text{cont}}(a)$. First comes a hard Core boundary invariant—**Terminal Transition Discipline**:

$$
a \text{ is terminal (or branch } b \text{ is terminal)} \implies V_{\text{cont}} = 0.
$$

Zeroing continuation on terminal moves (such as Avalon's final assassination shot or a final poker showdown/fold) prevents evolved heuristics from inventing phantom future value when the match is about to end.

For **non-terminal** moves, `candidate.outcome_branches` lists possible next-step contingencies $b \in \mathcal{B}(a)$. Using each voter $v$'s online Beta-Bernoulli approval propensity $\alpha_v$ (Chapter 2), branch $b$ with voter pattern `branch.approvals` receives normalized weight:

$$
\tilde{w}(b) = p_0(b) \prod_{(v, y_v) \in \text{approvals}(b)} \alpha_v^{y_v} (1 - \alpha_v)^{1 - y_v}, \qquad w(b) = \frac{\tilde{w}(b)}{\sum_{b' \in \mathcal{B}(a)} \tilde{w}(b')}.
$$

Each branch carries one of three typed **`LeafSpec`** variants (`core/epistemic_ir.py`):
1. **`PointLeafSpec`**: Fixed `(value, confidence, support, risk, domain_features)` — exact point estimate (lower = expected = upper).
2. **`CredalLeafSpec`**: Explicit `(expected, lower, upper)` triple of `PointLeafSpec`s representing credal uncertainty.
3. **`SubsetThresholdLeafSpec`**: Domain-neutral combinatorial expectation evaluated live against `tracker.focal_space`! Given subset `entities` $E$, `target_labels` $T$, `threshold_count` $r$, and `activation_rate` $q \in [0, 1]$, Core computes the exact probability $p_{\text{fail}}$ that at least $r$ targets in $E$ activate:

$$
p_{\text{fail}} = \sum_{c = r}^{|E|} P_{\text{foc}}\!\bigl(|\{j \in E : \omega_j \in T\}| = c\bigr) \cdot \left(1 - \sum_{f=0}^{r-1} \binom{c}{f} q^f (1-q)^{c-f}\right).
$$

From $p_{\text{fail}}$, Core builds expected utility $(1 - p_{\text{fail}}) v_{\text{below}} + p_{\text{fail}} v_{\text{above}}$, certainty-scaled confidence $0.85 + 0.15|1 - 2 p_{\text{fail}}|$, and risk, alongside **worst-case and best-case credal leaves** over the minimum and maximum supported counts $c$ in `focal_space`.

Core pre-normalizes every non-terminal leaf—computing `support_weight` $= 2 \cdot \text{saturate}(\text{support}, 1.0) = \frac{2s}{s + 1} \in [0, 2)$—and invokes the sandboxed genome slot **`leaf_evaluator.py`** (`score_nonterminal_leaf(payload) -> float`, clamped to $[-10, 10]$; Generation-0 default: $v \cdot (0.35 + 0.65 c) \cdot w_{\text{sup}} - r \cdot (1.15 - 0.15 c)$). When credal worst/best leaves differ from the expected leaf, Core evaluates all three and shrinks the interval $25\%$ toward the expectation:

$$
S_{\text{lo}} = 0.25 S_{\text{exp}} + 0.75 \min(S_{\text{worst}}, S_{\text{best}}, S_{\text{exp}}), \qquad S_{\text{hi}} = 0.25 S_{\text{exp}} + 0.75 \max(S_{\text{worst}}, S_{\text{best}}, S_{\text{exp}}).
$$

Summing across non-terminal branches gives $V_{\text{cont}}(a)$, its credal bounds $[V_{\text{cont,lo}}(a), V_{\text{cont,hi}}(a)]$, and Core-aggregated `expected_risk` and `expected_confidence`:

$$
V_{\text{cont}}(a) = \sum_{\substack{b \in \mathcal{B}(a) \\ b \text{ non-terminal}}} w(b) \cdot S_{\text{leaf}}(b).
$$

```mermaid
flowchart TD
    Cand["Typed ActionCandidate a"] --> Sim["timeline.speculate()\nVerify public trace\n(discarded cleanly)"]
    Cand --> Shift["self_exposure_shift(signaling_preview)\n+ Adversary Blend / Ally Bonus"]
    Cand --> Breach["Commitment-Breach Audit\n(commitment_effects vs. active pledges)"]
    Shift --> Sig["Unconditional Signal\nU_sig(a) + Credal Bounds"]
    Breach --> Sig

    Cand --> Branches["OutcomeBranchSpec B(a)\nWeighted by online alpha_v"]
    Branches --> Scorer["Core Terminal Guard (0 if terminal)\n+ Point / Credal / SubsetThresholdLeafSpec\n+ Sandboxed leaf_evaluator.py"]
    Scorer --> Cont["Continuation Value V_cont(a)\n+ Credal Bounds + Expected Risk"]

    Sig --> Shield["Core Hard Catastrophic Filter (SubsetZeroGuard)\n+ Credal-Interval Pareto Shield\n(7 controls from frontier_policy.py)"]
    Cont --> Shield
    Shield --> Sel["FrontierActionSelector\n(LLM JSON choice + Structural Fallback)"]
```

---

## 3.3 Core Credal-Interval Pareto Dominance Shield & `frontier_policy.py`

At this point, every legal move $a$ has an unconditional signal interval $[U_{\text{sig,lo}}, U_{\text{sig,hi}}]$, a continuation interval $[V_{\text{cont,lo}}, V_{\text{cont,hi}}]$, and an expected risk. Why not simply pick $\arg\max_a V_{\text{total}}(a)$ in Python?

> **Worked Example: Why Scalar `argmax` Fails and Credal Pareto Filtering Succeeds**
> | Candidate Move | Unconditional Signal $U_{\text{sig}}$ (Stealth) | Continuation $V_{\text{cont}}$ (Mission Value) | Scalar Sum $V_{\text{total}}$ | Strategic Meaning |
> | :--- | :---: | :---: | :---: | :--- |
> | **`propose:0,1`** | $-0.42$ *(High exposure!)* | $+0.85$ *(100% clean team)* | $+0.43$ | Privately optimal team, *but* excludes popular Seat 2 with zero public excuse—risks blowing Merlin's cover! |
> | **`propose:0,3`** | $-0.08$ *(Low exposure)* | $+0.55$ *(Moderate risk)* | $+0.47$ | Publicly natural compromise team; preserves deep cover while testing Seat 3. |
> | **`propose:2,4`** | $-0.35$ *(High exposure)* | $-0.70$ *(Guaranteed fail!)* | $-1.05$ | **Strictly dominated blunder**: suspicious publicly *and* packed with known saboteurs privately! |

`propose:0,1` and `propose:0,3` sit on opposite ends of a genuine **stealth-versus-mission-safety trade-off**, whereas `propose:2,4` is strictly worse on every axis! CounterArc resolves this via an **immutable Core credal-interval Pareto dominance engine** parameterized by **`frontier_policy.py`** (`appraise_frontier(payload) -> dict`):

1. **Unconditional Catastrophic Pruning (Hard Core Invariant)**: *Before* `frontier_policy.py` runs, Core strips every move flagged `candidate.catastrophic=True` **or** triggered by **`candidate.catastrophic_guard: SubsetZeroGuard`**—which marks $a$ catastrophic whenever `focal_space` proves $P_{\text{foc}}(\text{count}(E, T) = 0) \ge 1 - 10^{-9}$ (for example, shooting a player proven $0\%$ likely to be Merlin, or folding in poker when `check` is free). Only if *every* legal action is catastrophic does Core retain the full list.
2. **Policy Parameterization (`frontier_policy.py`, 7 Bounded Controls)**: Core passes all surviving non-catastrophic candidates (with signal/continuation intervals, `credal_width`, `safety_value`, `expected_risk`, `expected_confidence`, `commitment_breaches`, `terminal_transition`, `domain_features`, and prior-capacity-normalized `focal_entropy`/`public_entropy`) to `appraise_frontier(payload)`, which returns:
   - **`credal_conservatism` ($\kappa \in [0, 1]$)**: Scales each credal interval around its point estimate $p$:
     $$
     [\ell_\kappa, u_\kappa] = \bigl[p - \kappa(p - \ell), \; p + \kappa(u - p)\bigr].
     $$
     *(Generation-0 default: $\kappa = \text{lerp}(0.75, 1.0, \text{uncertainty})$, widening protection as entropy rises!)*
   - **`dominance_epsilon` ($\varepsilon \in [0, 10]$)**: Tolerance margin required before declaring strict interval dominance.
   - **`pareto_axes`**: Non-empty subset of `{"signal", "continuation", "safety"}` — **Core unconditionally enforces `"continuation"` $\in$ `pareto_axes`** so evolved code can never drop expected game value!
   - **`terminal_safety_penalty` ($\lambda_{\text{term}} \in [0, 2]$, default $1.0$)**: Controls the terminal-transition penalty on the higher-is-better safety axis:
     $$
     s_{\text{safe}}(a) = -\text{expected\_risk}(a) - \lambda_{\text{term}} \cdot \mathbb{I}[\text{terminal}(a)].
     $$
   - **`protect_top_priority` (`bool`)**: When `True`, protects the highest-priority undominated candidate from being removed by `soft_veto_ids`.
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

## 3.4 Frontier Action Selection and Structural Fallback (`FrontierActionSelector`)

Once `SpeculativeSignalingPlanner` returns `PlanningResult` and `SymmetryCoordinator` resolves any applicable group directive, **`FrontierActionSelector`** (`runtime/selector.py`) turns them into a single legal `action_id`:

1. **Allowed Frontier Construction**: Core restricts the LLM's legal menu to the surviving undominated frontier (plus any non-catastrophic `coordination_action`, so silent group directives are never blocked by myopic single-agent dominance).
2. **Dual-Table Prompt Context**: The selector renders four concise blocks—POV timeline (`WorldMemoryAdapter`), `public` and `focal` `ConstraintSpace` posteriors, `SymmetryCoordinator` rotation rank/directive, and the priority-ranked undominated frontier—followed by `PLAYBOOK:` (`strategic_playbook.md` *only*; never `persuasion_framer.md`, preserving speech-only modality isolation!).
3. **LLM Selection & Domain-Neutral Fallback**: The model returns strict JSON `{"action_id": "..."}` checked against the allowed set. If the client is an unconfigured offline stub, raises an error, or returns an illegal ID, `FrontierActionSelector._fallback` applies a three-tier **domain-neutral structural fallback** (zero environment-specific action names!):
   1. the resolved non-catastrophic `coordination_action` (if any), else
   2. `TurnContext.preferred_action_id` when it lies on the undominated frontier, else
   3. the highest `effective_priority` surviving undominated action.

Every selection turn is logged as a structured `PlannerTurnTrace` (`candidates_total`, `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `selected_action_id`, `fallback_used`, `selected_risk`, `selected_continuation`, `selected_terminal`, `selected_priority`) inside `EpisodeCognitiveTrace` for Chapter 7's post-mortem critic!

---

## 3.5 Summary

Chapter 3 turned passive beliefs into coordinated, forward-looking, Pareto-shielded decisions:
- **`SymmetryCoordinator`** intersects public eligible rosters with active `scope="group"` common-knowledge memberships and rotates the ranking with a SHA-256 hash of public history to resolve typed `QuotaCoordinationSpec` and `PartitionCoordinationSpec` directives without out-of-band communication.
- **`SpeculativeSignalingPlanner`** decomposes every `ActionCandidate` into its **unconditional public/adversary signal** (total-variation & self-exposure shift plus unjustified commitment breaches, checked inside `timeline.speculate()`) and its **approval-weighted continuation value** (over `PointLeafSpec`, `CredalLeafSpec`, and `SubsetThresholdLeafSpec` branches scored by `leaf_evaluator.py`, clamped to $0$ on terminal moves).
- **Core's credal-interval Pareto dominance shield** (`SubsetZeroGuard` + seven bounded controls from `frontier_policy.py` with mandatory `continuation` axis) prunes catastrophic and interval-dominated blunders, and **`FrontierActionSelector`** pairs LLM contextual judgment with a domain-neutral structural fallback.

Choosing the right *action* is half of playing at a table; the other half is **speaking**—calibrating your rhetorical posture to your audience and persuading skeptical listeners without letting a single drop of private truth leak. That is the story of **Chapter 4**.

---

## Theoretical & Bibliographic Notes

- **Focal Points & Correlated Coordination**: Thomas C. Schelling (*The Strategy of Conflict*, Harvard University Press, 1960) introduced focal points for tacit coordination, and Robert J. Aumann (*"Subjectivity and Correlation in Randomized Strategies"*, *Journal of Mathematical Economics*, 1974) formalized correlated equilibrium—realized cryptographically here via SHA-256 over common-knowledge public history.
- **Signaling Games**: Michael Spence (*"Job Market Signaling"*, *QJE*, 1973) and In-Koo Cho & David M. Kreps (*Econometrica*, 1987) showed that in incomplete-information games, actions carry endogenous informational costs captured here by $U_{\text{sig}}(a)$ via total-variation and self-exposure divergence on $P_{\text{pub}}$.
- **Credal Sets & Interval Dominance**: Isaac Levi (*The Enterprise of Knowledge*, MIT Press, 1980) and Peter Walley (*Statistical Reasoning with Imprecise Probabilities*, 1991) formalized interval-dominance decision rules under imprecise probabilities—motivating Core's credal-interval Pareto shield.

---

## Exercises

1. **Conceptual (Why Intersect Eligible Actors With `active_groups()`)**: Suppose a plugin passes the full public 3-seat quest team `eligible_actors = ("seat_0", "seat_1", "seat_2")` on `QuotaCoordinationSpec(active_count=1, active_action="fail", passive_action="pass")`, where `seat_0` is Good and `seat_1, seat_2` are informed Evil allies. Trace what breaks if `SymmetryCoordinator` skipped `coordination_group()` and rotated over all 3 seats instead of intersecting with `active_groups()`—specifically, what happens when the SHA-256 rotation places `seat_0` at index 0?
2. **Analytical (Binomial `SubsetThresholdLeafSpec` Calculation)**: Suppose Seat 0 is evaluating a 3-person team $E = \{0, 1, 2\}$ with `threshold_count` $r = 1$. Under Seat 0's `focal_space`, $P_{\text{foc}}(c = 0) = 0.30$, $P_{\text{foc}}(c = 1) = 0.50$, and $P_{\text{foc}}(c = 2) = 0.20$.
   - *(a)* Compute $p_{\text{fail}}$ when `activation_rate` $q = 1.0$.
   - *(b)* Compute $p_{\text{fail}}$ when $q = 0.5$.
   - *(c)* What are the minimum and maximum supported conditional failure probabilities used to construct the worst-case and best-case credal leaves in `(b)`?
3. **Analytical (Credal Conservatism & Interval Dominance)**: Consider two non-catastrophic actions on `pareto_axes = ("signal", "continuation")` with $\varepsilon = 0$:
   - Action $A$: signal point $-0.10$ with interval $[-0.20, 0.00]$; continuation point $0.60$ with interval $[0.40, 0.80]$.
   - Action $B$: signal point $-0.05$ with interval $[-0.08, -0.02]$; continuation point $0.70$ with interval $[0.65, 0.75]$.
   Show that at $\kappa = 0.0$ (point estimates), $B$ strictly dominates $A$, whereas at $\kappa = 1.0$ (full credal conservatism), *neither* dominates the other so both survive onto the frontier.

---

## Implementation Pointers

- Domain-neutral common-knowledge coordination (`SymmetryCoordinator`, `CoordinationPlan`): [`src/counterarc/runtime/coordinator.py`](../../src/counterarc/runtime/coordinator.py)
- Speculative two-step signaling planner, `timeline.speculate()`, commitment auditing, `SubsetThresholdLeafSpec`, and Core credal-interval Pareto shield (`SpeculativeSignalingPlanner`, `PlannedAction`, `PlanningResult`): [`src/counterarc/runtime/planner.py`](../../src/counterarc/runtime/planner.py)
- Frontier action selector and deterministic structural fallback (`FrontierActionSelector`, `SelectionResult`): [`src/counterarc/runtime/selector.py`](../../src/counterarc/runtime/selector.py)
- Online planner turn traces (`PlannerTurnTrace`): [`src/counterarc/runtime/trace.py`](../../src/counterarc/runtime/trace.py)
- Coordination, signaling, and credal-frontier invariant test suites: [`tests/test_runtime_signaling_and_coordination.py`](../../tests/test_runtime_signaling_and_coordination.py), [`tests/test_frontier_planner_invariants.py`](../../tests/test_frontier_planner_invariants.py)

---

**Previous**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md) | **Next**: [Chapter 4 — Credible Persuasion, Discourse Policy, and Verified Speech](ch04_credible_persuasion_and_verified_speech.md)
