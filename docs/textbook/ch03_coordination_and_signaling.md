# Chapter 3: Common-Knowledge Coordination and Speculative Two-Step Signaling

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Formulate the simultaneous symmetry-breaking problem for coalitions without out-of-band communication.
> 2. Explain how `CommonKnowledgeCoordinator` derives deterministic, collision-free asymmetric roles from shared `scope="group"` knowledge and a public-history hash.
> 3. Derive the two-step speculative signaling appraisal equation decomposing unconditional public exposure and outcome-branched continuation value.
> 4. Explain how speculative timeline branching (`timeline.speculate()`) and commitment-breach auditing work without mutating real history.
> 5. Justify why Pareto dominance shielding prunes only strictly dominated or catastrophic actions rather than collapsing the decision to a single argmax.

---

## 3.1 The Simultaneous Symmetry-Breaking Problem

Suppose two allied agents—say, two informed evil players in a hidden-role game—are both selected onto a mission that requires **exactly one** failure card to sabotage. The mission stage is **simultaneous**: neither ally can observe the other's card before submitting their own, and private side-channel messaging is forbidden.

If both allies run identical rational policies (or identical LLM prompts), symmetry produces a classic coordination failure:
- If the policy says *"sabotage whenever you are on the team,"* **both** play `fail`—producing a **double-fail quest** that wastes cover and immediately exposes both allies to the table.
- If the policy says *"play it safe and let your teammate fail,"* **neither** plays `fail`—handing a free success to the opposing faction.

Game theory recognizes this as a **symmetric anti-coordination game** (akin to Hawk–Dove or volunteer's dilemma). Resolving it without out-of-band communication requires a **publicly computable, common-knowledge symmetry breaker**.

### 3.1.1 Common-Knowledge Coordination via Public-History Hashing

CounterArc's `CommonKnowledgeCoordinator` solves simultaneous coordination using two ingredients that are guaranteed to be **identical** across every member of an informed coalition $G \subseteq \mathcal{N}$:

1. **Active Group Membership ($G$)**: Resolved strictly from `scope="group"` epistemic records in the agent's own timeline (`active_groups()`). Because a `group` event is delivered identically to all $m \in G$, every member of $G$ derives the exact same sorted member list.
2. **Public History Token ($h_{\text{pub}}$)**: Computed by retrieving the ordered episode IDs visible through `POVSpec.public()` and hashing them with SHA-256:
   $$h_{\text{pub}} = \text{SHA256}\bigl(\text{join}(\text{sorted}(\text{public\_episode\_ids}))\bigr).$$
   Because every participant observes the exact same public history, $h_{\text{pub}}$ is common knowledge—and it advances deterministically whenever new public events occur, preventing static, predictable role patterns across rounds.

Given a canonical public seat ordering $\pi(G) = (g_0, g_1, \dots, g_{|G|-1})$, the coordinator computes a deterministic rotation index:

$$d = \text{SHA256}\bigl(h_{\text{pub}} \,\|\, \text{sorted}(G)\bigr), \qquad r = \text{int}(d_{0:16}, 16) \bmod |G|.$$

From this rotation index $r$, every group member independently computes the exact same asymmetric role assignment (`CoordinationPlan`):

- **`active_disruptor`**: $g_r$ — first in priority to execute a disruptive/sabotage action.
- **`designated_primary_actor`**: $g_{(r+1) \bmod |G|}$ — secondary actor when multiple disruptors are required.
- **`deep_cover_floater`**: all remaining members of $G \setminus \{g_r\}$ — instructed to preserve deep cover.

### 3.1.2 Exact Quota Allocation on Simultaneous Tasks

When a simultaneous task requires $k$ failures (`required_failures`) and a subset $T \cap G$ of coalition members is present on the team, every coalition member orders $T \cap G$ by priority (`disruptor` first, then `primary_actor`, then remaining ranked members) and assigns:
- `fail` to the first $\min(k, |T \cap G|)$ members in that priority order;
- `pass` to all remaining coalition members on the team.

> [!IMPORTANT]
> **Zero-Collision Invariant**
> Because every member of $G$ runs the same pure function over the same public history and group set, all members agree on the exact partition of `fail` and `pass` assignments with **zero communication and zero probability of a double-fail collision**, while rotating who takes the disruptor role across turns so opponents cannot infer a fixed hierarchy.

---

## 3.2 Speculative Two-Step Signaling Appraisal

Even when actions are sequential rather than simultaneous, choosing a move in an imperfect-information game requires balancing **two distinct forces**:

1. **Immediate Signaling Effect (Unconditional)**: Regardless of whether a proposal passes or fails, the very act of taking action $a$ is observed publicly and shifts the table's beliefs $P_{\text{pub}}$. If the action is surprising under public information—or contradicts a prior public commitment—it exposes the actor.
2. **Outcome-Branched Continuation Value (Conditional)**: Conditional on how other agents respond (e.g., whether a proposed team is approved or rejected), the match transitions into one of several next-step states, each carrying a future continuation value.

CounterArc's `SpeculativeSignalingPlanner` formalizes every legal action candidate $a \in A_{\text{legal}}$ as the sum of these two explicit components:

$$V_{\text{total}}(a) = \underbrace{U_{\text{sig}}(a)}_{\text{Unconditional Signal}} + \underbrace{V_{\text{cont}}(a)}_{\text{Outcome-Branched Continuation}}.$$

Let us examine each term in detail.

---

### 3.2.1 Component 1: Unconditional Public Signal & Exposure

To evaluate the signaling footprint of action $a$ without corrupting the agent's real memory:

1. **Speculative Timeline Simulation**: The planner opens a transactional speculative branch via `timeline.speculate()`, commits a synthetic public episode representing $a$, and verifies via `POVSpec.public()` retrieval that the public trace is well-formed. When the context manager exits, the speculative branch is discarded cleanly—the real timeline is never mutated.
2. **Public Belief Shift**: The planner queries `tracker.public_shift(obs(a))` (Chapter 2) to measure the total-variation shift $\Delta_{\text{TV}}(a) = \text{TV}(P_{\text{pub}}, P'_{\text{pub}}(a))$ that $a$ would induce in a public observer.
3. **Commitment-Breach Auditing**: The planner inspects the agent's active public commitments on its timeline (e.g., an earlier statement *"I will exclude seat 2"* or *"I trust seat 4"*). If action $a$'s declared `commitment_effects` flip the polarity of an active commitment (`affirm` $\leftrightarrow$ `deny`, `include` $\leftrightarrow$ `exclude`), the planner queries `canonarc.tom.find_intervening_episode_ids()` to check whether **new intervening evidence** involving those targets occurred since the commitment was made.
   - If intervening evidence exists, reversing one's stance is epistemically justified and incurs **no penalty**.
   - If *no* intervening evidence exists, the reversal is an unjustified **commitment breach**, incurring a penalty $\lambda_{\text{breach}} \cdot |\text{breaches}(a)|$ (default $\lambda_{\text{breach}} = 0.25$).

Combining public belief shift and breach penalties yields the total public exposure:
$$E_{\text{pub}}(a) = \Delta_{\text{TV}}(a) + \lambda_{\text{breach}} \cdot |\text{breaches}(a)|,$$
and the unconditional signal score:
$$U_{\text{sig}}(a) = -\lambda_{\text{exp}} \cdot E_{\text{pub}}(a)$$
(or an explicit plugin-supplied `signal_value` minus the breach penalty when positive signaling is desired).

---

### 3.2.2 Component 2: Outcome-Branched Continuation Value

When an action $a$ is **terminal** (e.g., an end-of-game assassination or final decisive move), its continuation value is identically zero:
$$a \text{ is terminal} \implies V_{\text{cont}}(a) = 0.$$
This enforces **terminal transition discipline**: the agent never hallucinates future continuation value for a move that immediately ends the match.

For non-terminal actions with a set of possible outcome branches $\mathcal{B}(a)$, each branch $b \in \mathcal{B}(a)$ specifies a base probability $p_0(b)$ and an optional map of voter approvals $\{(v, y_v)\}$ indicating which seats must approve ($y_v = 1$) or reject ($y_v = 0$) for branch $b$ to occur. Using the tracker's online Beta-Bernoulli approval propensities $\alpha_v$ (Chapter 2), the unnormalized branch weight is:

$$\tilde{w}(b) = p_0(b) \prod_{(v, y_v) \in \text{approvals}(b)} \alpha_v^{y_v} (1 - \alpha_v)^{1 - y_v}, \qquad w(b) = \frac{\tilde{w}(b)}{\sum_{b' \in \mathcal{B}(a)} \tilde{w}(b')}.$$

Each non-terminal branch leaf can either supply static features directly or declare a domain-general **`belief_eval` specification** `(entities, target_labels, required_count, sabotage_rate, clean_value, tainted_value)`. When `belief_eval` is present, the planner evaluates the exact combinatorial failure probability against the agent's `focal_space` before invoking the scorer:

$$p_{\text{fail}} = \sum_{c = r}^{|E|} P_{\text{foc}}\!\bigl(|\{j \in E : \omega_j \in T\}| = c\bigr) \cdot \left(1 - \sum_{f=0}^{r-1} \binom{c}{f} q^f (1-q)^{c-f}\right),$$

where $E$ is the candidate entity subset, $T$ is the target label set, $r$ is `required_count`, and $q$ is `sabotage_rate`. From $p_{\text{fail}}$, the planner populates the leaf's expected value $(1 - p_{\text{fail}}) v_{\text{clean}} + p_{\text{fail}} v_{\text{tainted}}$, confidence $0.5 + 0.5 |1 - 2 p_{\text{fail}}|$, and risk.

Each resolved non-terminal branch leaf is then scored by the sandboxed evolvable slot `rollout_scorer.py` (`score_leaf_state`, default $\text{base} \cdot \text{confidence} \cdot \text{support} - \text{risk}$), giving:

$$V_{\text{cont}}(a) = \sum_{\substack{b \in \mathcal{B}(a) \\ b \text{ non-terminal}}} w(b) \cdot S_{\text{leaf}}(b).$$

```mermaid
flowchart TD
    Cand["Legal Action Candidate a"] --> Sim["timeline.speculate()\nVerify public trace\n(discarded after check)"]
    Cand --> Shift["tracker.public_shift(a)\nTotal-Variation Shift"]
    Cand --> Breach["Commitment-Breach Check\n(No intervening evidence?)"]
    Shift --> Sig["Unconditional Signal\nU_sig(a)"]
    Breach --> Sig

    Cand --> Branches["Outcome Branches B(a)\nWeighted by online alpha_v"]
    Branches --> Scorer["Sandboxed rollout_scorer.py\n(0 if terminal)"]
    Scorer --> Cont["Continuation Value\nV_cont(a)"]

    Sig --> Shield["Sandboxed dominance_shield.py\nPareto Multi-Objective Filter"]
    Cont --> Shield
    Shield --> Undom["All Undominated Actions\n(Passed to Reasoning Model)"]
```

---

## 3.3 Pareto Dominance Shielding: Pruning Without Collapsing

A common design mistake in hybrid neuro-symbolic agents is letting a heuristic planner pick a single `argmax` action and discarding all other options. Doing so prevents the language model from using rich contextual, conversational, or subtle strategic judgment that the numeric scorer cannot fully capture.

CounterArc takes a **Pareto-filtering** approach instead. Each scored action $a$ is represented by a multi-objective vector:
$$\mathbf{v}(a) = \bigl(U_{\text{sig}}(a), \; V_{\text{cont}}(a), \; r_{\text{term}}(a)\bigr),$$
where $r_{\text{term}}(a) = -1$ if $a$ is a terminal transition and $0$ otherwise, plus a boolean `catastrophic` flag.

The sandboxed evolvable slot `dominance_shield.py` (`filter_dominated_actions`) prunes an action $a$ **only if**:
1. $a$ is marked `catastrophic`—either statically by the plugin or dynamically via **belief-conditioned catastrophic detection** (`catastrophic_if_zero_target`), which flags $a$ whenever the agent's `focal_space` proves with certainty ($P_{\text{foc}}(|\{j \in E : \omega_j \in T\}| = 0) \ge 1 - 10^{-9}$) that the action targets a zero-probability subset—**or**
2. There exists another non-catastrophic action $a'$ that **Pareto-dominates** $a$:
   $$\forall m, \; v_m(a') \ge v_m(a) \quad \text{and} \quad \exists m, \; v_m(a') > v_m(a).$$

Every **undominated** action survives the shield and is presented—together with its explicit `(total, exposure, continuation, terminal)` breakdown, the dual-space posteriors, the coordination plan, and the strategic playbook—to the reasoning model for the final choice. Safety fallback invariants guarantee that the shield can never prune the entire legal action set.

---

## 3.4 Summary

Chapter 3 bridges probabilistic beliefs to strategic action:
- **Common-knowledge coordination** breaks simultaneous symmetry deterministically using shared group memberships and a public-history hash, eliminating allied collisions without side channels.
- **Two-step speculative signaling** scores every action by both its unconditional public exposure (including unjustified commitment breaches) and its approval-weighted continuation value, while enforcing zero continuation on terminal transitions.
- **Pareto dominance shielding** eliminates provably dominated and catastrophic blunders while preserving full strategic freedom for the language model over the undominated frontier.

---

## Study Questions

1. Why does `CommonKnowledgeCoordinator` hash the *public* episode stream (`POVSpec.public()`) rather than the agent's full private timeline? What would happen if two allies hashed their private timelines instead?
2. Why does commitment-breach auditing check `find_intervening_episode_ids()` before penalizing a polarity reversal? Give an example where reversing a commitment is rational and should not be penalized.
3. Compare returning the Pareto-undominated set of actions to the LLM versus returning only the single highest-scoring `total_value` action. When is the Pareto set strictly superior?

---

## Implementation Pointers

- Common-knowledge coordination and sabotage quota assignment: [`src/counterarc/runtime/coordinator.py`](../../src/counterarc/runtime/coordinator.py)
- Speculative two-step signaling planner and dominance shield invocation: [`src/counterarc/runtime/speculative_planner.py`](../../src/counterarc/runtime/speculative_planner.py)
- Runtime integration in action selection: [`src/counterarc/runtime/agent.py`](../../src/counterarc/runtime/agent.py)
- Coordination and signaling tests: [`tests/test_runtime_signaling_and_coordination.py`](../../tests/test_runtime_signaling_and_coordination.py)
