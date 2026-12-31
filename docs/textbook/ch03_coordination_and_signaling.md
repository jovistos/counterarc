# Chapter 3: Common-Knowledge Coordination, Speculative Signaling, and Action Selection

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Formulate the simultaneous symmetry-breaking dilemma for silent coalitions**—explaining why deterministic argmax and independent coin-flipping both fail in anti-coordination stages, and tracing how `SymmetryCoordinator` achieves $`100\%`$ collision-free teamwork by intersecting public eligible rosters with `scope="group"` common-knowledge memberships and rotating via SHA-256 over public history.
> 2. **Decompose every public move into today's informational signal and tomorrow's contingent continuation**—combining transactional timeline speculation (`timeline.speculate()`), scale-preserving public/adversary exposure blending ($`\Delta_{\text{eff}}`$), and intervening-evidence commitment auditing (`find_intervening_episode_ids`) with online $`\alpha_v`$-weighted `OutcomeBranchSpec` lookahead.
> 3. **Distinguish terminal payoff discipline from sandboxed non-terminal evaluation and Value of Information**—explaining why game-ending transitions unconditionally bypass `leaf_evaluator.py` in favor of exact `terminal_utility`, how `PointLeafSpec`, `CredalLeafSpec`, and binomial `SubsetThresholdLeafSpec` leaves are scored and credally shrunk, and how exact normalized Shannon mutual information (`expected_info_gain`) prices epistemic exploration across threshold outcomes and opponent-response `observation_op` branches.
> 4. **Derive `FragileRoleSurvivalSpec` epistemic-exposure discounting**—showing algebraically and intuitively how one domain-general cross-product between `focal_space` and post-action `adversary_observer` beliefs simultaneously produces **fragile-role camouflage** (Merlin hiding in the crowd) and **allied decoy cover** (Loyal Servants drawing the Assassin's gaze away from Merlin).
> 5. **Trace how Core's credal-interval Pareto shield and `FrontierActionSelector` bridge symbolic guarantees and LLM judgment**—connecting `SubsetZeroGuard`, the seven bounded controls of `frontier_policy.py`, strict coordination overrides, `"hard"` vs. `"advisory"` frontier enforcement, dual-table credal prompt formatting, two-compartment `private_plan` JSON reasoning, credal tie-set quantal frontier mixing (`quantal_frontier_distribution`, `--frontier-mix-tau`), and hindsight-ready `PlannerTurnTrace` telemetry.

*By the end of Chapter 2, each seat possesses a calibrated, multi-perspective epistemic compass inside its isolated room: `focal_space` estimates what is privately true, `public_space` tracks what an unprivileged spectator can justify from the open record, opt-in `group_spaces` model shared coalition channels and projected enemy observers, world-conditioned likelihoods capture Round-1 adversary gaze and retroactive inference, and $`\alpha_v`$ tracks how agreeable each voter around the table has been. Now the spotlight turns to Seat $`i`$ and the environment demands a **move**. Turning passive beliefs into intelligent action immediately confronts us with two classic game-theoretic dilemmas—one when undercover teammates must act **simultaneously** in total silence, and another when a single actor steps forward **sequentially** knowing every pair of eyes at the table is reverse-engineering why that move was chosen.*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
> Just as Chapter 2 built every Bayesian filter from a concrete tabletop failure mode, Chapter 3 builds CounterArc's decision stack—`SymmetryCoordinator`, `SpeculativeSignalingPlanner`, and `FrontierActionSelector`—by answering **five progressive questions**:
> 1. **Silent Teamwork Without a Radio (Section 3.1)**: When two undercover partners land on the same simultaneous mission with zero private chat, how do they avoid both playing `fail` (blowing both covers) or both playing `pass` (gifting a free point to the opposition)—without a single game-specific role name in the runtime?
> 2. **Two-Step Speculative Lookahead (Section 3.2)**: When you propose a team, cast an open vote, or size a bet, how do you weigh the **immediate cover & credibility cost** you pay the instant your move hits the table against **approval-weighted future payoffs**, **fragile-role survival** (keeping your VIP alive!), and **exact Shannon Value of Information**?
> 3. **Credal Pareto Shielding vs. Brittle Scalar `argmax` (Section 3.3)**: Why does collapsing stealth, mission value, safety, and exploration into a single weighted sum make agents either reckless or cowardly—and how does Core's credal-interval Pareto dominance shield (`frontier_policy.py` + `SubsetZeroGuard`) prune blunders while preserving genuine strategic trade-offs?
> 4. **From Frontier to Final Move (Section 3.4)**: Once the symbolic engine narrows the turn to rational survivors, how does `FrontierActionSelector` integrate contextual LLM judgment (`private_plan` JSON), `"advisory"` overrides for semantic wordplay games, deterministic fallbacks, and exploitability-resistant **credal tie-set quantal mixing** (`--frontier-mix-tau`)?
> 5. **Putting It Together (Section 3.5)**: What does a complete planning cycle look like in motion—first on a high-wire sequential proposal under the Assassin's gaze, and then on a silent simultaneous coalition mission?

---

## 3.1 The Simultaneous Symmetry-Breaking Problem

### Why Symmetric Minds Collide in Silence

Imagine two undercover partners—**Seat 1** and **Seat 3**—who have just pulled off a diplomatic coup: both of them got approved onto a 3-person quest team `{Seat 0, Seat 1, Seat 3}` alongside uninformed Good player Seat 0. Under the rules of the quest, **at least one** `fail` card suffices to sabotage the mission. Crucially, the execution stage is **simultaneous** (`StageSpec.kind == "simultaneous"`), zero private communication is permitted before cards are submitted, and once the submitted cards are shuffled and revealed, the public table sees **the exact count** of `fail` cards played!

Put yourself inside Seat 1's isolated `World.ephemeral()` room—remembering that Seat 3 is sitting in an identical isolated room across the table running the **exact same rational agent architecture and genome**:

> **Tabletop Example (The Double-Sabotage Disaster vs. The Polite-Deferral Whiff)**
> What happens under each natural single-agent policy when Seats 1 and 3 decide independently?
> - **Policy A ("Always Sabotage")**: *"Whenever I am an undercover saboteur on a mission, play `fail`."*
>   Both Seat 1 and Seat 3 follow Policy A. **Two `fail` cards flip onto the table!** In a 5-player match with only two saboteurs in the entire deck, revealing 2 `fail` cards on `{Seat 0, Seat 1, Seat 3}` is catastrophic: every observer's `SubsetConstraintOp` (Chapter 2.2.1) immediately prunes all worlds that do not put *both* saboteurs inside `{0, 1, 3}`, burning two covers for a mission that only required one `fail`!
> - **Policy B ("Defer to Partner")**: *"Whenever my partner is also on the mission, play `pass` so my partner can play `fail` cleanly."*
>   Both Seat 1 and Seat 3 follow Policy B. **Zero `fail` cards are played!** The quest succeeds for free, handing a point straight to the opposing team.
> - **Policy C ("Flip an Independent Coin")**: *"When both of us are on the mission, play `fail` with probability $`p = 0.50`$."*
>   Even with optimal symmetric randomization, $`p^2 = 25\%`$ of the time **both** play `fail` (double exposure!) and $`(1-p)^2 = 25\%`$ of the time **neither** plays `fail` (wasted mission!)—a **$`50\%`$ coordination failure rate**!

We can see the structure at a glance by writing down the coalition's joint payoff matrix for `(Seat 1, Seat 3)`:

```text
                        Seat 3 plays "fail"            Seat 3 plays "pass"
                   ┌──────────────────────────────┬──────────────────────────────┐
Seat 1 plays       │  2 FAILS REVEALED! (-0.80)   │  EXACT 1-FAIL SABOTAGE (+1.0)│
  "fail"           │  Mission fails, BOTH exposed │  Mission fails, cover intact │
                   ├──────────────────────────────┼──────────────────────────────┤
Seat 1 plays       │  EXACT 1-FAIL SABOTAGE (+1.0)│  0 FAILS REVEALED! (-1.00)   │
  "pass"           │  Mission fails, cover intact │  Free point gifted to rivals │
                   └──────────────────────────────┴──────────────────────────────┘
```

Game theorists recognize this matrix as an **anti-coordination game** (structurally isomorphic to Hawk–Dove or the Volunteer's Dilemma). Both teammates wholeheartedly want one of the off-diagonal asymmetric outcomes—$`(\texttt{fail}, \texttt{pass})`$ or $`(\texttt{pass}, \texttt{fail})`$—yet any symmetric policy treats Seat 1 and Seat 3 identically, landing on the disastrous main diagonal:

```python
# ANTI-PATTERN: Symmetric Argmax or Independent Randomization Collides 50%-100% of the Time
def broken_independent_sabotage(my_seat_id, mission_team, known_allies, rng):
    partners_on_team = [s for s in mission_team if s in known_allies]
    if len(partners_on_team) == 1:
        return "fail"  # Easy case: I am the lone saboteur on the team.

    # BUG 1: If both seats run deterministic argmax ("fail" > "pass"), BOTH return "fail"!
    # BUG 2: If both seats flip their own private RNG coin, P(both fail) = 0.25 and
    #        P(neither fails) = 0.25 -> 50% collision rate!
    # BUG 3: Hardcoding "lowest seat index fails" (min(partners_on_team)) works ONCE,
    #        but creates a static tell that opponents exploit across repeated rounds!
    return "fail" if rng.random() < 0.5 else "pass"
```

Notice Bug 3 in that snippet too: even a naive static tie-breaker like *"lowest seat number always plays `fail`"* leaks a predictable behavioral signature across rounds (Seat 1 racks up every dirty mission correlation while Seat 3 looks spotless, or vice versa).

How can two physically isolated minds achieve **$`100\%`$ collision-free asymmetric coordination** *and* rotate active duty unpredictably from round to round with **zero private communication**? By combining two foundational ideas from game theory: **common knowledge** (Chwe, 2001; Fagin et al., 1995) and Robert Aumann's (1974) **correlated equilibrium** via a publicly observed correlating signal—here, a cryptographic hash of the match's public history!

---

### 3.1.1 Domain-Neutral Symmetry Coordination via Common-Knowledge Intersection

CounterArc's **`SymmetryCoordinator`** ([`runtime/coordinator.py`](../../src/counterarc/runtime/coordinator.py)) implements silent symmetry breaking in Layer 2 with **zero domain vocabulary**—not a single string like `"spy"`, `"evil"`, `"saboteur"`, or `"avalon"` exists anywhere in the file. Instead, it relies strictly on the epistemic provenance invariants we established in Chapter 1:

#### Step 1 — Active Common-Knowledge Group Discovery (`active_groups()`)

Recall from Chapter 1.3.5 the sharp epistemic difference between `scope="chain"` (a private whisper to one seat) and `scope="group"` (turning the lights on in a shared room so every member of $G$ knows $G$, and knows that every member of $G$ knows $G$). `SymmetryCoordinator.active_groups()` queries Seat $`i`$'s own private `canonarc` timeline:

$$
\mathcal{G}_{\text{active}}(i) = \Bigl\{ G \subseteq \mathcal{N} \;:\; \text{belief.scope} == \texttt{"group"}, \;\; i \in G, \;\; |G| \ge 2 \Bigr\},
$$

resolved via `timeline.epistemics.resolve_pov([self.self_id], at_step=head_step)` and sorted deterministically by $`(-|G|, \text{sorted}(G))`$.

#### Step 2 — Intersection With the Public Eligible Roster (`coordination_group(eligible_actors)`)

Here is where architectural hygiene shines. When a plugin builds `ActionCandidate`s for a simultaneous stage, the plugin **never** tells the agent *"Coordinate with your secret evil partner Seat 3!"*—passing private coalition rosters on a candidate action would risk leaking omniscient state if misconfigured. Instead, the plugin passes only the **publicly visible eligible actor set** $`E`$ (for example, the 3 seats publicly approved onto the quest team, `eligible_actors=("seat_0", "seat_1", "seat_3")`).

Inside each seat's isolated room, `coordination_group(eligible_actors)` intersects $`E`$ with each $`G \in \mathcal{G}_{\text{active}}(i)`$ and picks the largest overlap containing `self_id` with at least two members:

```math
C = \arg\max_{\substack{G \in \mathcal{G}_{\text{active}}(i) \\ i \in E \cap G, \; |E \cap G| \ge 2}} \bigl(|E \cap G|, \; \text{sorted}(E \cap G)\bigr).
```

Look at what happens automatically for every type of player on `{seat_0, seat_1, seat_3}`:
- **Uninformed Good Seat (`seat_0`)**: Holds **zero** `scope="group"` memberships $`\implies \mathcal{G}_{\text{active}}(\texttt{seat\_0}) = \emptyset \implies`$ `coordination_group(E)` returns **`None`**.
- **Isolated Evil Role (`Oberon` in 7-player *Avalon*)**: Received its Night-0 role card via private `scope="chain"`, *not* `scope="group"`, because Oberon does not know who the other Spies are and they do not know Oberon $`\implies \mathcal{G}_{\text{active}}(\texttt{oberon}) = \emptyset \implies`$ `coordination_group(E)` returns **`None`**.
- **Informed Coalition Partners (`seat_1` and `seat_3`)**: Both received the Night-0 `scope="group"` event with `group_members=("seat_1", "seat_3")`. Both independently compute the **exact same intersection** $`C = E \cap G = (\texttt{seat\_1}, \texttt{seat\_3})`$!

#### Step 3 — SHA-256 Public-History Rotation (`public_history_token()` & `plan()`)

Once every member of $`C`$ agrees on the coalition subset $`C`$, they still need to agree on a **rotating priority order** over $`C`$ at the current moment of the match. Every member of $`C`$ queries its own timeline using **`POVSpec.public()`** (`public_history_token()`), collects all canonical public episode IDs excluding speaker-local speech records (`not episode_id.startswith("ep_speech_")`), and computes two nested SHA-256 digests:

$$
h_{\text{pub}} = \text{SHA256}\Bigl(\texttt{"|"}.\text{join}\bigl(\text{sorted}(\text{public\_episode\_ids})\bigr)\Bigr),
$$

$$
d = \text{SHA256}\Bigl(h_{\text{pub}} \,\|\, \texttt{"|"} \,\|\, \texttt{","}.\text{join}\bigl(\text{sorted}(C)\bigr)\Bigr), \qquad r = \text{int}(d_{0:16}, 16) \bmod |C|.
$$

Sorting $`C`$ by the match's public seat order (`_seat_order`) produces `ranked_members` $`= (c_0, c_1, \dots, c_{|C|-1})`$, and a cyclic left shift by $`r`$ produces `CoordinationPlan.rotated_members()`:

$$
\text{rotated\_members}(C, r) = \bigl(c_r, \; c_{(r+1) \bmod |C|}, \; \dots, \; c_{(r-1) \bmod |C|}\bigr).
$$

> [!NOTE]
> **Why Exclude Speaker-Local `ep_speech_*` IDs From `public_history_token()`?**
> Cryptographic hashes have the **avalanche property**: changing even a single byte of input scrambles $`r = \text{int}(d_{0:16}, 16) \bmod |C|`$ completely. During `VerifiedSpeechPipeline.generate` (Chapter 4), a speaker writes local commitment metadata onto its own timeline under a local `ep_speech_*` episode ID before the environment broadcasts the canonical environment observation event (e.g., `speech_*`, `proposal_*`, `team_vote_*`, `quest_outcome_*`) to all seats. By retrieving strictly through `POVSpec.public()` **and** filtering `not episode_id.startswith("ep_speech_")`, `public_history_token()` guarantees that Seat 1 and Seat 3 hash the **exact same byte-for-byte string** of environment-broadcast public episode IDs on every step of every match!

```mermaid
flowchart TD
    Env["Plugin ActionCandidate\neligible_actors E = ('seat_0', 'seat_1', 'seat_3')\nQuotaCoordinationSpec(active_count=1)"] --> S0["Seat 0 (Uninformed Good)\nactive_groups() = ()\ncoordination_group(E) -> None"]
    Env --> S1["Seat 1 (Coalition G = {1, 3})\nC = E ∩ G = ('seat_1', 'seat_3')"]
    Env --> S3["Seat 3 (Coalition G = {1, 3})\nC = E ∩ G = ('seat_1', 'seat_3')"]

    Pub["Canonical POVSpec.public() IDs\n(excluding local ep_speech_*)"] --> Hash["SHA-256 Digest d = SHA256(h_pub + '|seat_1,seat_3')\nRotation r = int(d[:16], 16) mod 2"]
    S1 --> Hash
    S3 --> Hash

    Hash --> Order["rotated_members() when r = 1:\n('seat_3', 'seat_1')"]
    Order --> Out3["Seat 3 (Position 0 < k=1)\nAssigned active_action = 'fail'"]
    Order --> Out1["Seat 1 (Position 1 >= k=1)\nAssigned passive_action = 'pass'"]
```

---

### 3.1.2 Typed Quota and Partition Directives

Given `order = plan.rotated_members()`, `SymmetryCoordinator.resolve_action` resolves two domain-general coordination primitives from [`core/epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py) (returning `None` if no common-knowledge coalition applies or if the resolved action ID is not in `legal_action_ids`):

1. **`QuotaCoordinationSpec`** (`active_count` $`= k`$, `eligible_actors`, `active_action`, `passive_action`):
   - Used whenever a coalition needs **at most (or exactly) $`k`$ members** to perform an active role while the rest blend in passively (e.g., $`k = 1`$ `fail` on a standard *Avalon* quest, or $`k = 2`$ `fail`s on Quest 4 of a 7+ player match!).
   - The first $`\min(k, |C|)`$ actors in `rotated_members()` receive `active_action`; all remaining members of $C$ receive `passive_action`.
   - Notice what happens gracefully on a 2-fail quest ($`k = 2`$) when two allies land on the team ($`|C| = 2`$): $`\min(2, 2) = 2`$, so *both* allies are assigned `active_action = "fail"`! And if *three* allies land on that 2-fail quest ($`|C| = 3`$), **exactly two** play `fail` and the third plays `pass`!
2. **`PartitionCoordinationSpec`** (`eligible_actors`, `ordered_actions` $`= (a_0, a_1, \dots, a_{m-1})`$):
   - Used whenever symmetric teammates must **fan out across distinct complementary targets** without stepping on each other's toes (for example, dividing patrol sectors, splitting simultaneous support/attack orders across two flanks, or probing disjoint hypotheses).
   - The coalition member at index $`p \in \{0, \dots, |C|-1\}`$ in `rotated_members()` receives `ordered_actions[p % m]`.

Let's trace `QuotaCoordinationSpec` across two consecutive quests to see both collision avoidance and dynamic role rotation in action:

```text
 Coalition G = ("seat_1", "seat_3"), Public Team E = ("seat_0", "seat_1", "seat_3"), Quota k = 1
┌─────────┬──────────────────┬─────────┬────────────────────────┬───────────────┬───────────────┬─────────────────┐
│  Quest  │ Public Episodes  │ r mod 2 │   rotated_members()    │ Seat 1 Action │ Seat 3 Action │ Public Outcome  │
├─────────┼──────────────────┼─────────┼────────────────────────┼───────────────┼───────────────┼─────────────────┤
│ Round 2 │ 14 env episodes  │  r = 1  │ ("seat_3", "seat_1")   │    "pass"     │    "fail"     │ Exact 1 fail!   │
│ Round 3 │ 21 env episodes  │  r = 0  │ ("seat_1", "seat_3")   │    "fail"     │    "pass"     │ Exact 1 fail!   │
└─────────┴──────────────────┴─────────┴────────────────────────┴───────────────┴───────────────┴─────────────────┘
  * Seat 0 has active_groups() = () -> coordination_group(E) = None -> plays standard Good frontier ("pass").
```

And in Python, expressing this on an environment plugin's `ActionCandidate` requires zero knowledge of who the secret teammates actually are:

```python
from counterarc.core.epistemic_ir import ActionCandidate, QuotaCoordinationSpec

# Inside an environment plugin building simultaneous quest-card candidates:
# Note: `quest_team` is 100% PUBLIC information (e.g., ("seat_0", "seat_1", "seat_3")).
# The plugin NEVER passes hidden Spy identities into CoordinationSpec!
quota_spec = QuotaCoordinationSpec(
    active_count=required_fails,       # 1 on normal quests; 2 on 7p+ Quest 4
    eligible_actors=tuple(quest_team), # Publicly approved team E
    active_action="fail",
    passive_action="pass",
)

legal_candidates = [
    ActionCandidate(action_id="pass", label="Play Success card", coordination=quota_spec),
    ActionCandidate(action_id="fail", label="Play Fail card", coordination=quota_spec),
]
```

*(What prevents an over-eager LLM inside `FrontierActionSelector` from ignoring `SymmetryCoordinator` and improvising `"fail"` anyway? As we will see in Section 3.4.1, whenever `SymmetryCoordinator` resolves a non-catastrophic `coordination_action`, `FrontierActionSelector` **strictly enforces** `allowed_actions = [coordination_action]` and short-circuits the LLM call completely!)*

---

## 3.2 Speculative Two-Step Signaling Appraisal

### Every Public Move Sends a Signal Today and Opens Branches Tomorrow

Silent coordination solves simultaneous tasks inside an informed coalition. Now consider the other $`90\%`$ of multi-agent decision-making—when a single player stands in front of the table to **propose a roster**, **cast an open `APPROVE` / `REJECT` ballot**, **raise the pot in poker**, or **submit military orders after bilateral press**.

Why do standard one-step heuristic planners stumble so badly in hidden-information games? Because in a single-agent puzzle, an unaccepted proposal is a no-op: if you suggest a route and the system says "no," nothing in the world changed. **At a table of Bayesian observers, there is no such thing as a free proposal!**

Every public move $`a \in A_{\text{legal}}`$ does **two things at two different points in time**:

1. **Today — The Unconditional Public Signal ($`U_{\text{sig}}(a)`$)**:
   The instant you nominate `{Seat 0, Seat 1}`—*even if the table immediately votes it down 4-to-1!*—every observer at the table just watched you nominate `{Seat 0, Seat 1}`. Everyone updates their `public_space` (and any enemy coalition updates its `adversary_observer` space!) using `a.signaling_preview`. If that nomination suddenly leaks secret Night-0 knowledge or brazenly contradicts a public promise you made thirty seconds ago, **you pay that exposure and credibility cost immediately and unconditionally.**
2. **Tomorrow — The Conditional Continuation & Survival Value ($`V_{\text{cont}}(a)`$)**:
   *Depending* on how the rest of the table responds (e.g., whether enough voters approve your motion, or whether your opponent calls vs. folds), the match transitions into one of several probabilistic branches $`b \in \mathcal{B}(a)`$—each carrying future mission or pot utility, a potential **fragile-role survival discount** if your move helped the enemy pinpoint your team's fragile VIP, and **epistemic Value of Information** if the branch resolves hidden uncertainty for future rounds!

CounterArc's **`SpeculativeSignalingPlanner`** ([`runtime/planner/signaling.py`](../../src/counterarc/runtime/planner/signaling.py)) formalizes this exact decomposition over the typed lookahead algebra on `ActionCandidate`, scoring every legal candidate $`a`$ as:

```math
V_{\text{total}}(a) = \underbrace{U_{\text{sig}}(a)}_{\substack{\text{Today: Unconditional Signal} \\ \text{(Exposure, Pledges, Target Shift)}}} + \underbrace{V_{\text{cont}}(a)}_{\substack{\text{Tomorrow: Approval-Weighted} \\ \text{Survival-Discounted Continuation}}},
```

alongside explicit credal uncertainty intervals $`[U_{\text{sig,lo}}(a), U_{\text{sig,hi}}(a)]`$, $`[V_{\text{cont,lo}}(a), V_{\text{cont,hi}}(a)]`$, expected risk, and exact mutual-information `expected_info_gain`. Let's unpack each of the planner's four components in order.

---

### 3.2.1 Component 1: Unconditional Public Signal, Speculative Branching, and Commitment Auditing

#### 1. Transactional Timeline Speculation (`with timeline.speculate():`)

When `simulate_timeline=True`, `_simulate_public_action` opens a **throwaway transactional branch** on Seat $`i`$'s private `canonarc` timeline (`with self.timeline.speculate() as speculative:`), commits a synthetic `EpisodeInput` and `scope="public"` `EpistemicUpdate` representing action $`a`$, and verifies via `POVSpec.public()` retrieval that the public episode trace remains well-formed. The moment execution leaves the `with` block, `canonarc` rolls back the speculative branch cleanly—leaving **zero residue** in live memory.

#### 2. Public Exposure, Worst-Case Adversary Gaze, and Ally Bonuses

Next, `_observation_for` converts `candidate.signaling_preview` (`ActionLikelihoodOp`—including the **world-conditioned likelihood matrices** from Chapter 2.3.1!) into an `ActionObservation` and measures how much taking $`a`$ shifts observer beliefs about Seat $`i`$'s sensitive labels (`exposure_labels`), copying *only* the single targeted `ConstraintSpace` rather than deep-copying the entire tracker:

- **Pure Dual-Space Mode (no `adversary_observer` group spaces)**:

  $$
  \Delta_{\text{eff}}(a) = \Delta_{\text{pub}}(a) = \texttt{tracker.self\_exposure\_shift}(\text{obs}(a)).
  $$

- **Adversary-Aware Mode (`role="adversary_observer"` spaces $`\mathcal{G}_{\text{adv}}`$ active under `--group-spaces all`)**:
  Recall from Chapter 2.3.1 that on Round 1, a neutral spectator (`public_space`) may see *zero* exposure when Merlin rejects a Spy's proposal ($`\Delta_{\text{pub}} \approx 0`$), whereas the Spies themselves (`projected:informed_evil`) already know their teammate is on that proposal and see a massive spike ($`\Delta_{G'} \gg 0`$)! The planner finds the worst-case adversary space $`(G^*, \beta) = \arg\max_{G' \in \mathcal{G}_{\text{adv}}} \Delta_{G'}(a)`$ (with `blend_weight` $`\beta \in [0, 1]`$) and forms the **scale-preserving convex combination**:

  $$
  \Delta_{\text{eff}}(a) = (1 - \beta)\,\Delta_{\text{pub}}(a) + \beta\,\Delta_{G^*}(a).
  $$

- **Ally-Audience Signaling Bonus (`role="ally_audience"` spaces $`\mathcal{G}_{\text{ally}}`$)**:
  In covert-communication games (such as *Decrypto*, where you want a clue to move your informed teammate's `group_space` *more* than it moves the public interceptor!), whenever `domain_features["ally_signal_bonus_scale"]` $`= \gamma > 0`$, Core rewards positive differential ally shift:

  $$
  B_{\text{ally}}(a) = \gamma \cdot \max\!\Bigl(0, \;\; \max_{G \in \mathcal{G}_{\text{ally}}} \Delta_G(a) - \Delta_{\text{pub}}(a)\Bigr).
  $$

#### 3. Intervening-Evidence Commitment Auditing (`find_intervening_episode_ids`)

What if Seat $`i`$ promised two turns ago *"I trust Seat 2 and will include Seat 2,"* and now considers proposing a team that **excludes** Seat 2? Should an agent be punished every time it changes its mind?

> **Tabletop Example (Justified Pivot vs. Out-of-the-Blue Flip-Flop)**
> Compare two moments where Seat 0 reverses an earlier pledge to include Seat 2:
> - **Scenario A (New Evidence Arrived!)**: At Step 4, Seat 0 pledged `include(seat_2)`. At Step 6, Quest 1 ran with `{Seat 1, Seat 2}` and **failed**! Now at Step 8, Seat 0 proposes `{Seat 0, Seat 3}` (`exclude(seat_2)`). Every human at the table nods: *"Of course Seat 0 dropped Seat 2—Quest 1 just blew up with Seat 2 on it!"* Penalizing Seat 0 here would trap agents inside stale promises forever.
> - **Scenario B (Unprovoked Flip-Flop!)**: At Step 4, Seat 0 pledged `include(seat_2)` during discussion. Zero events involving Seat 2 happened in between—and ten seconds later at Step 5, Seat 0 proposes `{Seat 0, Seat 3}` (`exclude(seat_2)`). Now Seat 0 looks wildly erratic or deceptive!

`_commitment_breaches` captures this distinction cleanly. It retrieves Seat $`i`$'s latest active `CommitmentRecord` per `(predicate, sorted(target_ids))` (so newer statements naturally supersede older ones) and compares them against `candidate.commitment_effects` (`CommitmentEffectSpec`). An opposite polarity (`affirm` $`\leftrightarrow`$ `deny`, `include` $`\leftrightarrow`$ `exclude`) is flagged as a **self-contradiction breach** *if and only if* `canonarc.tom.find_intervening_episode_ids(...)` finds **zero** intervening episodes involving `target_ids` between `record.step` and `step`!

Combining effective exposure and unjustified commitment breaches (`commitment_breach_penalty` $`\lambda_{\text{breach}} = 0.25`$, `exposure_weight` $`\lambda_{\text{exp}} = 1.0`$) produces `public_exposure` $`E_{\text{pub}}(a)`$ and `unconditional_signal` $`U_{\text{sig}}(a)`$ across three typed modes:

1. **Default Exposure & Credibility Mode** (most proposals, votes, and orders):

   $$
   E_{\text{pub}}(a) = \Delta_{\text{eff}}(a) + \lambda_{\text{breach}} \cdot |\text{breaches}(a)|, \qquad U_{\text{sig}}(a) = -\lambda_{\text{exp}} \cdot E_{\text{pub}}(a) + B_{\text{ally}}(a),
   $$

   with point interval $`[U_{\text{sig,lo}}, U_{\text{sig,hi}}] = [U_{\text{sig}}, U_{\text{sig}}]`$.
2. **Explicit Domain Signal Payoff (`domain_features["signal_value"]` $`= v_{\text{sig}}`$)**:
   $`U_{\text{sig}}(a) = v_{\text{sig}} - \lambda_{\text{exp}} \lambda_{\text{breach}} |\text{breaches}(a)| + B_{\text{ally}}(a)`$.
3. **Typed Belief-Target Mode (`candidate.signaling_target: SubsetProbabilityTarget`)**:
   Evaluates $`p = P_{\text{foc}}(\text{count}(E, T) \in [c_{\min}, c_{\max}])`$ directly against `focal_space`, sets expected value $`p \cdot \text{scale}`$, and—whenever $`0 < p < 1`$—constructs shrunk credal bounds $`[0.25(p\cdot\text{scale}) + 0.75\min(0, \text{scale}), \; 0.25(p\cdot\text{scale}) + 0.75\max(0, \text{scale})]`$ before subtracting $`\lambda_{\text{exp}}\lambda_{\text{breach}}|\text{breaches}(a)|`$ and adding $`B_{\text{ally}}(a)`$.

---

### 3.2.2 Component 2: Approval-Weighted Continuation, Direct `terminal_utility`, and Typed `LeafSpec` Scoring

#### Forecasting Table Reactions With Online Approval Propensities ($`\alpha_v`$)

Now we step forward to **tomorrow**: what happens *after* action $`a`$ is submitted? An `ActionCandidate` lists its next-step contingencies in `outcome_branches: tuple[OutcomeBranchSpec, ...]`. Each branch $`b \in \mathcal{B}(a)`$ carries a base prior probability $`p_0(b)`$ (`branch.probability`) and an optional voter dictionary `branch.approvals: dict[SeatId, bool]` specifying which voters approve (`True`) or reject (`False`) on that branch.

Using the online Laplace-smoothed Beta-Bernoulli approval propensities $`\alpha_v = \frac{1 + s_v}{2 + s_v + f_v}`$ learned in Chapter 2.5.2, `_branch_weights` weights and normalizes the branches:

$$
\tilde{w}(b) = \max\bigl(0, \, p_0(b)\bigr) \prod_{(v, \, y_v) \in \text{approvals}(b)} \Bigl(y_v \alpha_v + (1 - y_v)(1 - \alpha_v)\Bigr), \qquad w(b) = \frac{\tilde{w}(b)}{\sum_{b' \in \mathcal{B}(a)} \tilde{w}(b')},
$$

falling back smoothly to uniform weights $`1 / |\mathcal{B}(a)|`$ if $`\sum_{b'} \tilde{w}(b') \le 0`$.

*(Why does $`\alpha_v`$ weighting matter strategically? If the table is currently deadlocked full of chronic obstructionists with $`\alpha_v \approx 0.20`$, a proposal's `rejected` branch carries much higher weight $`w(\text{rejected})`$ than its `approved` branch—automatically discouraging the proposer from burning huge unconditional exposure $`U_{\text{sig}}(a)`$ on a dream roster that has almost zero chance of passing!)*

#### Three Typed `LeafSpec` Variants (`PointLeafSpec`, `CredalLeafSpec`, `SubsetThresholdLeafSpec`)

Each branch $`b`$ describes its outcome through one of three typed **`LeafSpec`** records (`_resolve_belief_leaf_bounds`):

1. **`PointLeafSpec(value, confidence, support, risk, terminal, terminal_utility, domain_features)`**: A sharp outcome leaf whose expected, lower, and upper leaf dicts coincide.
2. **`CredalLeafSpec(expected, lower, upper)`**: Carries explicit expected, worst-case (`lower`), and best-case (`upper`) `PointLeafSpec` bounds when structural uncertainty spans a range of outcomes.
3. **`SubsetThresholdLeafSpec(entities, target_labels, threshold_count, activation_rate, below_threshold_value, above_threshold_value, risk_scale, support, domain_features)`**:
   Computes **exact binomial failure/activation expectations and credal bounds live against `focal_space`**! Let $`E`$ be `entities`, $`T`$ be `target_labels`, $`r \ge 1`$ be `threshold_count`, and $`q \in [0, 1]`$ be `activation_rate` (the per-saboteur probability of playing an active card). For each count $`c \in \{0, \dots, |E|\}`$ with positive focal support $`P_{\text{foc}}(\text{count}(E, T) = c) > 10^{-12}`$, the conditional probability that at least $`r`$ active events trigger is:

   ```math
   q_c = \begin{cases} 0 & \text{if } c < r, \\[4pt] 1 - \displaystyle\sum_{f=0}^{r-1} \binom{c}{f} q^f (1 - q)^{c - f} & \text{if } c \ge r, \end{cases} \qquad p_{\text{fail}} = \sum_{c=0}^{|E|} P_{\text{foc}}(c)\, q_c.
   ```

   For any failure probability $`f \in [0, 1]`$, `build_leaf(f)` constructs a `PointLeafSpec` with expected payoff $`(1 - f)v_{\text{below}} + f v_{\text{above}}`$, peaked certainty `confidence` $`= 0.85 + 0.15|1 - 2f| \in [0.85, 1.0]`$, and `risk` $`= \text{risk\_scale} \cdot f`$ (when $`v_{\text{below}} \ge v_{\text{above}}`$, or $`\text{risk\_scale} \cdot (1 - f)`$ when $`v_{\text{above}} > v_{\text{below}}`$). Better still, taking $`f_{\min} = \min_{c : P_{\text{foc}}(c) > 0} q_c`$ and $`f_{\max} = \max_{c : P_{\text{foc}}(c) > 0} q_c`$ gives **automatic worst-case and best-case credal leaves**—so a team whose focal composition is still uncertain naturally exhibits a wide credal interval, whereas a team whose members are $`100\%`$ pinned in `focal_space` collapses to a zero-width point!

#### Terminal Payoff Discipline vs. Sandboxed `leaf_evaluator.py`

Once `(expected_leaf, worst_leaf, best_leaf)` are resolved on branch $b$, Core enforces one of CounterArc's most important anti-reward-hacking boundaries:

1. **Terminal Moves & Branches Bypass `leaf_evaluator.py` Unconditionally**:
   Whenever `candidate.terminal`, `branch.terminal`, or `leaf.terminal` is `True`, Core **never invokes `leaf_evaluator.py`**. Why? Because `leaf_evaluator.py` is an *evolvable heuristic continuation estimator* designed to price unfinished mid-game positions; letting a mutated heuristic invent $`+8.0`$ of imaginary "future continuation value" after the match is already over would let evolved genomes hallucinate away losses! Instead, Core reads exact **`branch.terminal_utility`** (falling back to `leaf.terminal_utility` across expected/worst/best leaves, clamped to $`[-10, 10]`$, or `0.0` when omitted). Plugins can therefore attach authentic end-of-game payoffs directly—such as `terminal_utility = p_merlin` on the Assassin's shot in *Avalon*, or `terminal_utility = -0.05` on a match-point 5th-hammer team containing zero Spies—with zero heuristic distortion.
2. **Non-Terminal Leaves Run Inside Sandboxed `leaf_evaluator.py`**:
   For guaranteed non-terminal leaves, Core pre-computes `support_weight` $`= 2 \cdot \text{saturate}(\text{support}, 1.0) = \frac{2s}{1 + s} \in [0, 2)`$ and invokes **`leaf_evaluator.py`** (`score_nonterminal_leaf(payload) -> float`, validated finite non-bool and clamped to $`[-10, 10]`$). Here is the exact Generation-0 seed from [`runtime/schema.py`](../../src/counterarc/runtime/schema.py):

```python
# Generation-0 `leaf_evaluator.py` slot (executed inside SandboxedSlotRunner)
PARAMS = {
    "conf_base": 0.35,
    "conf_slope": 0.65,
    "risk_base": 1.15,
    "risk_conf_relief": 0.15,
}

def score_nonterminal_leaf(payload):
    value = payload["value"]
    conf = payload["confidence"]          # Clamped to [0.0, 1.0] by Core
    sup_w = payload["support_weight"]     # 2 * support / (1 + support) in [0, 2)
    risk = payload["risk"]                # Clamped to [0.0, 2.0] by Core
    conf_factor = PARAMS["conf_base"] + PARAMS["conf_slope"] * conf
    risk_penalty = risk * (PARAMS["risk_base"] - PARAMS["risk_conf_relief"] * conf)
    return value * conf_factor * sup_w - risk_penalty
```

When `worst_leaf` or `best_leaf` differs from `expected_leaf`, Core scores all three through `score_nonterminal_leaf` and shrinks the raw extrema $`25\%`$ toward the expectation so single extreme worlds do not paralyze decision-making:

$$
S_{\text{lo}}(b) = 0.25\,S_{\text{exp}}(b) + 0.75\,\min\bigl(S_{\text{worst}}(b), S_{\text{best}}(b), S_{\text{exp}}(b)\bigr),
$$

$$
S_{\text{hi}}(b) = 0.25\,S_{\text{exp}}(b) + 0.75\,\max\bigl(S_{\text{worst}}(b), S_{\text{best}}(b), S_{\text{exp}}(b)\bigr).
$$

Up to 16 raw non-terminal `leaf_payloads` per `evaluate()` call are cached on `planner.last_leaf_payloads` and saved into `PlannerTurnTrace` so Chapter 7's offline policy evaluation (OPE) engine can re-score candidate `leaf_evaluator.py` mutations across historical matches with **zero LLM calls**!

---

### 3.2.3 Component 3: Epistemic Exposure & Fragile-Role Survival Discounting (`FragileRoleSurvivalSpec`)

#### Winning the Battle While Losing the War: The Terminal Identification Dilemma

Suppose you are playing Good in *Avalon* and your proposal passes Quest 3, bringing Good to 3 successful quests. Did Good win? **Not yet!** The match immediately enters a terminal identification phase where the Assassin shoots one Good seat—and if the Assassin hits **Merlin**, Evil steals the entire match! The same structure appears in any covert-VIP escort, counter-intelligence, or hidden-commander game: **accumulating tactical mission points is worthless if the moves you used to win those points painted a bullseye on your team's fragile role.**

Instead of writing *Avalon*-specific rules in Layer 2, CounterArc captures this entire class of strategic incentives with one 3-field declaration on `OutcomeBranchSpec`: **`fragile_survival: FragileRoleSurvivalSpec(target_labels, weight, baseline_utility)`**.

1. **Post-Action Adversary Identification Risk (`_identification_risk`)**:
   For candidate action $`a`$ with `signaling_preview` $`\text{obs}(a)`$ and fragile role set $`L_{\text{frag}} = \texttt{target\_labels}`$, Core previews the post-action marginal probability $`P_S^{\text{post}}(e \in L_{\text{frag}})`$ across every registered `role="adversary_observer"` group space $`S \in \mathcal{O}`$ via `tracker.preview_space(sid, observation)` (falling back cleanly to `tracker.preview_public(observation)` when no adversary observer space is active). It then computes the **worst-case expected probability that the adversary would correctly hit the true holder of $`L_{\text{frag}}`$ under Seat $`i`$'s own `focal_space`**:

   $$
   p_{\text{id}}(a) = \text{clamp}\!\left(\max_{S \in \mathcal{O}} \sum_{e \in \mathcal{N}} \max\!\bigl(0, \, P_{\text{foc}}(e \in L_{\text{frag}})\bigr) \cdot \max\!\bigl(0, \, P_S^{\text{post}}(e \in L_{\text{frag}})\bigr), \;\; 0, \;\; 1\right).
   $$

2. **Asymmetric Surplus Discounting (`_apply_survival_discount`)**:
   Given baseline utility $`u_0 = \texttt{baseline\_utility}`$ and survival weight $`w = \text{clamp}(\texttt{weight}, 0, 1)`$, Core discounts **only positive gains above $`u_0`$** (applied identically to expected, lower, and upper branch utilities across both terminal and non-terminal branches):

   ```math
   u' = \begin{cases} u_0 + \max\!\Bigl(0, \; 1 - w \cdot p_{\text{id}}(a)\Bigr) \cdot (u - u_0) & \text{if } u > u_0, \\[6pt] u & \text{if } u \le u_0. \end{cases}
   ```

   *(Pause and check the boundary $`u \le u_0`$: why must losses at or below $`u_0`$ never be multiplied by $`(1 - w p_{\text{id}})`$? Because if $`u_0 = 0`$ and a blunder already loses the match with $`u = -0.60`$, multiplying $`-0.60`$ by $`(1 - 0.85 \times 0.90) = 0.235`$ would shrink the loss to $`-0.141`$—perversely making a losing move look **better** the more badly it exposes Merlin! Discounting strictly the positive surplus $`u - u_0 > 0`$ preserves monotonicity.)*

> [!TIP]
> **Aha! Moment — How One Equation Produces *Both* Merlin Camouflage AND Servant Decoy Cover**
> Look closely at the inner cross-product $`\sum_{e \in \mathcal{N}} P_{\text{foc}}(e \in L_{\text{frag}}) \cdot P_{\text{adv}}^{\text{post}}(e \in L_{\text{frag}})`$. Nowhere does the planner check `if my_role == "Merlin": hide() elif my_role == "Servant": bluff_as_merlin()`. Yet watch what happens automatically at match point in 5-player *Avalon* (3 Good seats `{seat_0, seat_1, seat_2}`, $`w = 0.85`$, $`u_0 = 0.0`$, raw quest-win utility $`u = +1.00`$):
>
> - **When Seat 0 IS Merlin**: Seat 0 privately knows $`P_{\text{foc}}(\texttt{seat\_0} = \text{Merlin}) = \mathbf{1.0}`$ (and $`0`$ for everyone else). So the sum collapses to a single term: $`p_{\text{id}}(a) = P_{\text{adv}}^{\text{post}}(\texttt{seat\_0} = \text{Merlin})`$.
>   - A **"loud" move** (e.g., laser-rejecting an unexposed Spy on thin public grounds) spikes the Spies' posterior on `seat_0` from $`0.33 \to 0.65`$: survival-discounted utility drops to $`(1 - 0.85 \times 0.65)(1.00) = \mathbf{0.448}`$!
>   - A **"quiet" camouflage move** keeps $`P_{\text{adv}}^{\text{post}}(\texttt{seat\_0}) = 0.30`$: discounted utility stays $`(1 - 0.85 \times 0.30)(1.00) = \mathbf{0.745}`$! **Merlin naturally camouflages.**
>
> - **When Seat 1 IS a Loyal Servant**: Seat 1 privately knows **it is NOT Merlin** ($`P_{\text{foc}}(\texttt{seat\_1} = \text{Merlin}) = \mathbf{0.0}`$!), and splits focal probability $`0.50 / 0.50`$ across the other two Good seats `{seat_0, seat_2}`.
>   - Prior to acting, the Spies split $`1/3`$ across `{seat_0, seat_1, seat_2}`, so $`p_{\text{id}} = 0 \cdot \frac{1}{3} + 0.5 \cdot \frac{1}{3} + 0.5 \cdot \frac{1}{3} = \mathbf{0.333}`$ ($`u' = 0.717`$).
>   - Now suppose Seat 1 takes a **bold, sharp anti-Spy stance** that makes the Spies suspect *Seat 1* is Merlin—pulling $`P_{\text{adv}}^{\text{post}}(\texttt{seat\_1})`$ **up** to $`0.60`$, which by conservation of probability pulls $`P_{\text{adv}}^{\text{post}}(\texttt{seat\_0})`$ and $`P_{\text{adv}}^{\text{post}}(\texttt{seat\_2})`$ **down** to $`0.20`$ each!
>   - Recompute the exact same cross-product from Seat 1's perspective:
>
>     $$
>     p_{\text{id}}(a_{\text{decoy}}) = \underbrace{0.00 \times 0.60}_{\texttt{seat\_1}\text{ (decoy!)}} + \underbrace{0.50 \times 0.20}_{\texttt{seat\_0}} + \underbrace{0.50 \times 0.20}_{\texttt{seat\_2}} = \mathbf{0.200} \quad (\text{down from } 0.333\text{!}).
>     $$
>
>   - Seat 1's survival-discounted continuation **jumps upward** from $`0.717 \to (1 - 0.85 \times 0.20)(1.00) = \mathbf{0.830}`$! Because Seat 1 knows any bullet fired at Seat 1 is a **guaranteed miss**, drawing adversary suspicion onto itself mathematically shields the true Merlin!

Across all weighted branches carrying `fragile_survival`, Core also records the branch-weighted mean `identification_risk` in `PlannedAction.metadata["identification_risk"]` (and `domain_features["identification_risk"]`) and renders it directly inside `FrontierActionSelector`'s prompt as `id_risk=...`!

---

### 3.2.4 Component 4: Exact Mutual-Information Value of Information (`expected_info_gain`)

#### Probing Hidden State Before High-Stakes Rounds Arrive

Not every great early-game move wins points immediately. In *Avalon*, putting an untested seat onto a small 2-person Round-1 quest can cleanly bisect the space of hidden worlds before the perilous 3- and 4-person quests arrive. In *Leduc Hold'em*, opening with a Round-0 `raise` forces your opponent to `fold`, `call`, or `reraise`—revealing sharp information about their private card before the expensive Round-1 betting street!

How much is that future clarity worth? Rather than relying on hand-tuned "curiosity bonuses," `SpeculativeSignalingPlanner._expected_info_gain` computes **exact prior-capacity-normalized Shannon mutual information** $`I(\Omega; Y \mid a) / \log M_0 \in [0, 1]`$ (where $`\log M_0 = \max(\ln 2, \text{tracker.\_initial\_log\_capacity})`$) whenever `candidate` is non-terminal and `focal_entropy` $`> 10^{-9}`$, accumulating information gain from **two** domain-general sources:

1. **Threshold-Outcome Branches (`SubsetThresholdLeafSpec`)**:
   On any non-terminal branch $`b`$ with weight $`w(b) > 0`$ carrying a `SubsetThresholdLeafSpec`, observing whether the threshold triggers ($`Y \in \{0, 1\}`$, e.g., mission succeeds vs. fails) reveals information about the hidden target count $`C = \text{count}(E, T) \in \{0, \dots, |E|\}`$. Using the exact conditional activation probabilities $`q_c`$ from Section 3.2.2 and marginal $`\bar{q} = \sum_c P_{\text{foc}}(c)\,q_c`$, the normalized binary mutual information is:

   $$
   I_{\text{thresh}}(b) = \text{clamp}\!\left(\frac{H_2(\bar{q}) - \sum_{c=0}^{|E|} P_{\text{foc}}(c)\, H_2(q_c)}{\log M_0}, \;\; 0, \;\; 1\right), \qquad H_2(p) = -p\ln p - (1 - p)\ln(1 - p),
   $$

   contributing $`\sum_b w(b)\,I_{\text{thresh}}(b)`$ across branches. *(Notice: if a team's composition is already $`100\%`$ known in `focal_space`, only one $`c`$ has $`P_{\text{foc}}(c) = 1`$, so $`H_2(\bar{q}) - H_2(q_c) = 0`$—zero false curiosity for testing seats you already know!)*

2. **Opponent-Response Branches (`OutcomeBranchSpec.observation_op`)**:
   Whenever $`\ge 2`$ branches attach an `observation_op: ActionLikelihoodOp` describing distinct observable opponent reactions $`b \in \{1, \dots, B\}`$ (for example, `opponent_folds` vs. `opponent_calls` vs. `opponent_raises`), Core extracts each branch's strategic $`L_2(\text{obs}_b \mid \omega)`$ column across all worlds $`\omega \in \Omega`$ (`shape (W, B)`), row-normalizes across the $`B`$ response branches so $`p(b \mid \omega) = \frac{L_2(b \mid \omega)}{\sum_{b'} L_2(b' \mid \omega)}`$, computes the marginal response distribution $`\bar{p}(b) = \sum_{\omega \in \Omega} P_{\text{foc}}(\omega)\,p(b \mid \omega)`$, and evaluates exact world-level mutual information:

   $$
   I_{\text{resp}}(a) = \text{clamp}\!\left(\frac{H(\bar{p}) - \sum_{\omega \in \Omega} P_{\text{foc}}(\omega)\, H\bigl(p(\cdot \mid \omega)\bigr)}{\log M_0}, \;\; 0, \;\; 1\right).
   $$

Clamping the sum to $[0, 1]$ yields `PlannedAction.expected_info_gain`, which integrates into three places automatically:
- **Entropy-Gated Priority Bonus (`voi_weight = 0.04`)**: Core adds `voi_weight * focal_entropy * expected_info_gain` to `priority_score` (and inside `_apply_shield` whenever `frontier_policy.py` does not explicitly reference `"expected_info_gain"` so VoI is never double-counted)—meaning exploration is prized early when `focal_entropy` is high and **automatically decays to zero** as hidden identities become certain!
- **Active `"exploration"` Pareto Axis**: Exposed on `frontier_candidate()["expected_info_gain"]` so `frontier_policy.py` can protect high-information probes from premature pruning.
- **Prompt Visibility**: Rendered as `vo_info=...` inside `FrontierActionSelector`'s candidate summary whenever `expected_info_gain > 0`.

```mermaid
flowchart TD
    Cand["Typed ActionCandidate a"] --> Sim["Transactional timeline.speculate() check"]
    Cand --> Exp["self_exposure_shift + Adversary Convex Blend + Ally Bonus"]
    Cand --> Aud["Intervening-Evidence Breach Audit (find_intervening_episode_ids)"]
    Exp --> Usig["Today: Unconditional Signal U_sig(a) + Credal Bounds"]
    Aud --> Usig

    Cand --> Br["OutcomeBranchSpec B(a) weighted by voter propensities alpha_v"]
    Br --> Term["Terminal? Bypass slot -> exact branch/leaf terminal_utility"]
    Br --> NonTerm["Non-Terminal? Point / Credal / SubsetThresholdLeafSpec -> leaf_evaluator.py"]
    Br --> VoI["Exact Shannon VoI expected_info_gain (SubsetThreshold + observation_op)"]
    Term --> Surv["FragileRoleSurvivalSpec: Post-Action p_id(a) & Surplus Discount (u > u_0)"]
    NonTerm --> Surv
    Surv --> Vcont["Tomorrow: Continuation V_cont(a) + Credal Bounds + Expected Risk"]

    Usig --> Shield["Core SubsetZeroGuard + Credal-Interval Pareto Shield (frontier_policy.py)"]
    Vcont --> Shield
    VoI --> Shield
```

---

## 3.3 Core Credal-Interval Pareto Dominance Shield & `frontier_policy.py`

### Why Scalar `argmax` Destroys Genuine Strategic Trade-Offs

At this stage of `SpeculativeSignalingPlanner.evaluate`, every candidate move $`a \in A_{\text{legal}}`$ carries a multi-dimensional profile: an unconditional signal interval $`[U_{\text{sig,lo}}, U_{\text{sig,hi}}]`$, a survival-discounted continuation interval $`[V_{\text{cont,lo}}, V_{\text{cont,hi}}]`$, a safety score $`s_{\text{safe}}(a)`$, and an epistemic exploration score `expected_info_gain`.

Why not just pick `argmax_a V_total(a)` in Python and skip the frontier altogether? Let's put three 2-seat Quest-1 team proposals side by side from Seat 0's perspective (say, a Servant or a 7p-Mordred Merlin still uncertain about Seat 3):

| Candidate Move | Signal $`U_{\text{sig}}`$ (Stealth) | Continuation $`V_{\text{cont}}`$ (Mission) | Scalar Sum $`V_{\text{total}}`$ | Strategic Reality at the Table |
| :--- | :---: | :---: | :---: | :--- |
| **`propose:0,1`** | $`-0.42 \in [-0.42, -0.42]`$ | $`+0.85 \in [+0.80, +0.90]`$ | **$`+0.43`$** | **High-mission, high-exposure**: Cleanest private team, *but* excludes popular Seat 2 with weak public cover. Worth it on a must-win turn; risky early! |
| **`propose:0,3`** | $`-0.08 \in [-0.08, -0.08]`$ | $`+0.55 \in [+0.38, +0.72]`$ | **$`+0.47`$** | **High-stealth compromise probe**: Publicly natural roster that preserves deep cover while testing uncertain Seat 3 (`vo_info = 0.21`). |
| **`propose:2,4`** | $`-0.35 \in [-0.35, -0.35]`$ | $`-0.70 \in [-0.75, -0.65]`$ | **$`-1.05`$** | **Strictly dominated blunder**: Suspicious publicly *and* packed with known saboteurs privately! |

Look at what happens under the two naive extremes:
- **Pure Scalar `argmax` (No LLM)**: Blindly picks `propose:0,3` ($`+0.47 > +0.43`$) even if the conversational context in the transcript just handed Seat 0 a golden verbal excuse from Seat 1 that makes `propose:0,1` socially natural! Worse, when two options have overlapping credal intervals ($`[+0.38, +0.72]`$ vs. $`[+0.80, +0.90]`$), a $`0.04`$ difference in point estimates is well inside epistemic uncertainty.
- **Unfiltered Prompt Dumping (No Symbolic Shield)**: Hands *all* legal proposals—including `propose:2,4` and twenty other combinatorially dominated teams—straight to the LLM, inviting prompt distraction and unforced blunders under long-context pressure.

CounterArc gets the best of both worlds through a **three-stage symbolic filter**: hard catastrophic pruning, bounded parameterization via `frontier_policy.py`, and Core's immutable **credal-interval Pareto dominance shield**.

---

### 3.3.1 Hard Catastrophic Pruning (`catastrophic` & `SubsetZeroGuard`)

*Before* `frontier_policy.py` is even called, Core unconditionally strips any move that violates a hard domain or epistemic safety invariant:

1. **Static Flag (`candidate.catastrophic == True`)**: Marks structurally suicidal options identified by the environment rules.
2. **Dynamic Belief Guard (`candidate.catastrophic_guard: SubsetZeroGuard(entities, target_labels)`)**:
   Evaluated live against Seat $`i`$'s private `focal_space` via `_is_belief_catastrophic`:

   $$
   P_{\text{foc}}\bigl(\text{count}(\text{entities}, \, \text{target\_labels}) = 0\bigr) \ge 1 - 10^{-9}.
   $$

   For example, when the Assassin chooses whom to shoot at the end of *Avalon*, each `target:seat_k` candidate carries `SubsetZeroGuard(entities=(seat_k,), target_labels=("Merlin",))`. Any seat that is **provably $`0\%`$ Merlin** in the Assassin's `focal_space` (such as fellow Spies!) is stripped before `frontier_policy.py` or the LLM ever sees it! Only if *every* legal action is flagged catastrophic does Core retain the full list so the agent never crashes without a legal move.

---

### 3.3.2 The Seven Bounded Controls of `frontier_policy.py`

All surviving non-catastrophic candidates are packaged via `PlannedAction.frontier_candidate()` alongside `focal_id`, `focal_entropy`, and `public_entropy` and passed to sandboxed **`frontier_policy.py`** (`appraise_frontier(payload) -> dict`). Here is the Generation-0 seed from [`runtime/schema.py`](../../src/counterarc/runtime/schema.py):

```python
# Generation-0 `frontier_policy.py` slot (executed inside SandboxedSlotRunner)
PARAMS = {
    "conservatism_low": 0.75,
    "conservatism_high": 1.0,
    "pessimism_scale": 0.25,
    "dominance_epsilon": 0.0,
    "terminal_safety_penalty": 1.0,
}

def appraise_frontier(payload):
    actions = payload["actions"]
    uncertainty = clamp(0.5 * (payload["focal_entropy"] + payload["public_entropy"]), 0.0, 1.0)
    conservatism = lerp(PARAMS["conservatism_low"], PARAMS["conservatism_high"], uncertainty)
    pessimism = PARAMS["pessimism_scale"] * conservatism
    scores = {}
    for action in actions:
        sig = lerp(action["unconditional_signal"], action["signal_lower"], pessimism)
        cont = lerp(action["continuation_value"], action["continuation_lower"], pessimism)
        scores[action["action_id"]] = sig + cont
    return {
        "credal_conservatism": conservatism,
        "dominance_epsilon": PARAMS["dominance_epsilon"],
        "pareto_axes": ["signal", "continuation", "safety"],
        "terminal_safety_penalty": PARAMS["terminal_safety_penalty"],
        "protect_top_priority": False,
        "priority_scores": scores,
        "soft_veto_ids": [],
    }
```

Core sanitizes and clamps all **seven bounded return controls** before executing dominance:

| Control Key | Allowed Domain / Bounds | Role Inside Core's `_apply_shield` |
| :--- | :--- | :--- |
| **`credal_conservatism`** ($`\kappa`$) | $`[0.0, \; 1.0]`$ | Scales credal interval half-widths around point estimate $`p`$: $`[\ell_\kappa, u_\kappa] = [p - \kappa(p - \ell), \; p + \kappa(u - p)]`$. At $`\kappa = 0`$, intervals collapse to points; at $`\kappa = 1`$, full credal intervals protect uncertain candidates. |
| **`dominance_epsilon`** ($`\varepsilon`$) | $`[0.0, \; 10.0]`$ | Extra slack margin required before declaring one move strictly dominated by another. |
| **`pareto_axes`** | Subset of `{"signal", "continuation", "safety", "exploration"}` | Active multi-objective axes. **Core unconditionally executes `selected_axes.add("continuation")`** so expected game payoff can never be switched off! |
| **`terminal_safety_penalty`** ($`\lambda_{\text{term}}`$) | $`[0.0, \; 2.0]`$ | Sets the safety-axis coordinate $`s_{\text{safe}}(a) = -\text{expected\_risk}(a) - \lambda_{\text{term}}\,\mathbb{I}[\text{terminal}(a)]`$. |
| **`protect_top_priority`** | `bool` | When `True`, removes the highest-priority undominated survivor from `soft_veto_ids`. |
| **`priority_scores`** | `dict[str, float]` | Orders surviving frontier candidates (and anchors fallback + quantal tie-set mixing). Core adds `voi_weight * focal_entropy * expected_info_gain` automatically if `"expected_info_gain"` is absent from the slot source. |
| **`soft_veto_ids`** | `list[str]` | Tactical vetoes applied *after* Pareto filtering—and **only if** at least one non-vetoed survivor remains! |

---

### 3.3.3 Exact Credal-Interval Pareto Dominance

For each non-catastrophic action $a$, Core forms its $`\kappa`$-scaled coordinate tuple across the active `pareto_axes`:
- `"signal"` $`\mapsto [\ell_{\text{sig},\kappa}(a), \, u_{\text{sig},\kappa}(a)]`$,
- `"continuation"` $`\mapsto [\ell_{\text{cont},\kappa}(a), \, u_{\text{cont},\kappa}(a)]`$,
- `"safety"` $`\mapsto [s_{\text{safe}}(a), \, s_{\text{safe}}(a)]`$,
- `"exploration"` $`\mapsto [\text{expected\_info\_gain}(a), \, \text{expected\_info\_gain}(a)]`$.

Following Isaac Levi's (1980) and Peter Walley's (1991) interval-dominance principle under imprecise probabilities, Core eliminates candidate $`a`$ **if and only if** there exists another non-catastrophic candidate $`a'`$ whose **lower bound beats $`a`$'s upper bound**:

$$
\forall m \in \text{pareto\_axes}, \;\; \ell_{m,\kappa}(a') \ge u_{m,\kappa}(a) - \varepsilon \qquad \text{and} \qquad \exists m \in \text{pareto\_axes}, \;\; \ell_{m,\kappa}(a') > u_{m,\kappa}(a) + \varepsilon.
$$

Look visually at why comparing $`a'`$'s **lower bound** $`\ell(a')`$ against $`a`$'s **upper bound** $`u(a)`$ is so much safer than comparing midpoints:

```text
  Continuation Utility Axis (at conservatism κ = 1.0, ε = 0):

  Action A' (Proven Solid):          |═══════●═══════|           [0.65, 0.85], point = 0.75
  Action A  (Uncertain Probe):   |═════════●═════════|           [0.45, 0.70], point = 0.575
  Action B  (Clear Blunder):  |════●════|                        [0.20, 0.40], point = 0.30
                              ───────┼───────┼───────┼───────►
                                    0.40    0.65    0.85

  • Does A' interval-dominate B?  YES!  l(A') = 0.65 > u(B) = 0.40  --> B is PRUNED.
  • Does A' interval-dominate A?   NO!  l(A') = 0.65 < u(A) = 0.70  --> A SURVIVES onto the frontier!
    (Under plausible worlds in A's credal set, A reaches 0.70 > 0.65; at κ = 0.0, midpoint 0.75 > 0.575 prunes A.)
```

![Multi-Objective Action Appraisal and Pareto Dominance Shielding](figures/ch03_pareto_shield.svg)

*Reading Figure 3.1*: Plotting candidate actions' midpoint coordinates in the $`(U_{\text{sig}}, V_{\text{cont}})`$ plane makes the Pareto frontier concrete. Every green point along the upper-right boundary represents an **undominated strategic trade-off**—from bold high-continuation/higher-exposure plays to stealthy cover-preserving plays—while gray points inside the shaded interior have their entire $`\kappa`$-scaled credal uncertainty box strictly below and to the left of at least one frontier survivor, and red-crossed points are stripped unconditionally by `SubsetZeroGuard` before dominance even runs.

> [!WARNING]
> **Subtlety — Why Core Forces `"continuation"` Into `pareto_axes` and Guards `soft_veto_ids` Against Empty Frontiers**
> Imagine what an unconstrained evolutionary mutator (Chapter 7) might accidentally discover if `frontier_policy.py` had unchecked authority over pruning:
> 1. If a mutation set `pareto_axes = ["signal"]` (dropping `"continuation"`), an action that **loses the game immediately** ($`V_{\text{cont}} = -1.0`$) with zero public exposure ($`U_{\text{sig}} = 0.0`$) would strictly dominate a match-winning play ($`V_{\text{cont}} = +0.95`$) that reveals a tiny $`0.02`$ shift in public beliefs! Forcing `"continuation"` $`\in \text{pareto\_axes}`$ inside Core guarantees that no move with higher continuation upper bound can ever be pruned solely for costing exposure.
> 2. Similarly, if a buggy mutation put *every* action ID into `soft_veto_ids`, naive set subtraction would leave an empty legal set and crash the turn. Checking `if after_veto: undominated = after_veto` guarantees a **non-empty surviving frontier on $`100\%`$ of turns**.

---

## 3.4 Frontier Action Selection, Advisory Mode, Quantal Frontier Mixing, and Rich Turn Traces (`FrontierActionSelector`)

### Bridging Symbolic Frontiers and Contextual LLM Judgment

Once `SpeculativeSignalingPlanner.evaluate` returns `PlanningResult` and `SymmetryCoordinator` checks for any applicable group directive, **`FrontierActionSelector.select`** ([`runtime/selector.py`](../../src/counterarc/runtime/selector.py)) turns the surviving frontier into a concrete legal `action_id` and a probability distribution `action_distribution` through three clean gates.

---

### 3.4.1 Gate 1: Strict Coordination Override, Advisory Mode (`frontier_enforcement="advisory"`), and Singleton Short-Circuit

First, `FrontierActionSelector` determines the exact selectable set `allowed_actions`:

1. **Priority 1 — Strict Non-Catastrophic Coordination Override**:
   If `SymmetryCoordinator` resolved a `coordination_action` that is non-catastrophic (`resolved not in catastrophic_ids`), Core sets:

   $$
   \texttt{allowed\_ids} = [\texttt{coordination\_action}].
   $$

   Why strict enforcement rather than merely "suggesting" the hash assignment in the LLM prompt? Because in simultaneous anti-coordination (Section 3.1), $`100\%`$ reliability requires *both* partners to trust that the other partner will obey the rotation! If an LLM decided to "be creative" even $`15\%`$ of the time, symmetric teammates would immediately start colliding again.
2. **Priority 2 — Advisory Frontier Enforcement (`frontier_enforcement == "advisory"`)**:
   Some stages have large combinatorial action spaces where **deep multi-hop LLM semantic reasoning can legitimately spot connections invisible to a fast surface embedding prior**. The canonical example is *Decrypto*'s 24-permutation code-guessing stage (Chapter 9): an embedding likelihood model gives a helpful surface prior over the $`4 \times 3 \times 2 = 24`$ three-digit codes, *but* a human-style multi-hop pun (*"Wait—'mercury' meant the thermometer element, not the planet!"*) might point to a code ranked 11th by surface cosine similarity!
   Whenever any non-catastrophic candidate declares `frontier_enforcement="advisory"`, Core keeps **all non-catastrophic legal actions** in `allowed_ids`, renders the top-8 priority candidates *plus* all Pareto survivors under an explicit `"Advisory heuristic planner ranking"` header, and disables quantal post-mixing so the LLM's semantic deduction stands untouched.
3. **Priority 3 — Hard Pareto Frontier (`frontier_enforcement == "hard"`, Default)**:
   In strategic deduction, poker, and diplomacy stages, `allowed_ids` is strictly the surviving undominated Pareto frontier `planning.candidates`.
4. **Zero-LLM Singleton Short-Circuit (`len(allowed_actions) <= 1`)**:
   Whenever Gate 1 leaves **at most one** selectable action—whether from a forced single-move turn, a strict `SymmetryCoordinator` assignment, or a Pareto frontier where one move strictly interval-dominated every alternative—`FrontierActionSelector` **returns immediately** with `used_llm=False, fallback_used=False`, spending **zero LLM tokens and zero network latency**!

---

### 3.4.2 Gate 2: Dual-Table Credal Prompt Rendering, `strategic_playbook.md`, and Two-Compartment `private_plan` JSON

When $`\ge 2`$ allowed actions remain, `FrontierActionSelector` builds a compact, strictly leak-free prompt combining **five structured blocks** (plus any stage stimulus and actor-entitled `TurnContext.actor_stimulus` from `ActorStimulusEnv`):

1. **POV-Filtered Timeline (`WorldMemoryAdapter` + `format_episodes`)**: Up to 64 active turn-state episodes visible to Seat $`i`$ (with `supersedes_kind` compression from Chapter 2.3.3).
2. **Dual `public` and `focal` `ConstraintSpace` Marginals**: Top-4 label probabilities per entity alongside normalized entropies—deliberately **omitting `group_spaces`** so subgroup lattices never bloat the prompt!
3. **Symmetry Coordination Status**: Coalition rank order and rotation index (or `- no eligible common-knowledge group`).
4. **Ranked Frontier With Explicit Credal Intervals**: Formats `signal` and `continuation` via `_format_interval` (`p [lo, hi]` whenever `hi - lo > 1e-4`), plus `id_risk=...` and `vo_info=...` whenever present.
5. **Genome `PLAYBOOK` (`strategic_playbook.md` *only*)**: Injects `strategic_playbook.md` while keeping `persuasion_framer.md` physically isolated to the speech pipeline (Chapter 4).

Here is what the planner block actually looks like inside the prompt handed to the action model on Seat 0's Round-2 proposal turn:

```text
Speculative signaling planner (ranked highest priority first):
Undominated actions: propose:0,3, propose:0,1
Pruned dominated/catastrophic actions: propose:2,4, propose:1,4, propose:3,4
- propose:0,3: priority=0.436, total=0.470, exposure=0.080, signal=-0.080, continuation=0.550 [0.380, 0.720], risk=0.110, id_risk=0.295, vo_info=0.210, terminal=False
- propose:0,1: priority=0.418, total=0.430, exposure=0.420, signal=-0.420, continuation=0.850 [0.800, 0.900], risk=0.020, id_risk=0.540, terminal=False
```

#### Two-Compartment `private_plan` Reasoning & Domain-Neutral Structural Fallback

Rather than asking for a bare action token—or letting free-form chain-of-thought spill into public channels—`_call_action_model` requests strict two-compartment JSON at `temperature=0.0` (stripping any `<think>...</think>` blocks first):

```json
{
  "private_plan": "Seat 2's public credibility is still intact, so excluding both 2 and 3 via propose:0,1 spikes id_risk to 0.540. Proposing 0,3 keeps exposure low (0.080) while testing seat_3 (vo_info=0.210).",
  "action_id": "propose:0,3"
}
```

- **`private_plan` stays $`100\%`$ internal**: It is stored on `SelectionResult.private_plan`, `PlannerTurnTrace.private_plan`, and `TurnDecision.reasoning` for post-match auditability and Chapter 7 critic inspection, and is **never** transmitted to any opponent or environment event!
- **Deterministic Structural Fallback (`_fallback`)**: If the LLM client is running in offline stub mode (`--provider stub` / `LLMClient(provider="stub")`), times out, or outputs an action outside `allowed_ids`, `_fallback` never guesses domain strings like `"pass"` or `"fold"`. Instead, it cascades structurally:
  1. Non-catastrophic `coordination_action` (if in `allowed_ids`), else
  2. `TurnContext.preferred_action_id` (if in `allowed_ids` and on the surviving frontier), else
  3. The surviving frontier candidate maximizing `(plan.effective_priority, plan.action_id)`.

---

### 3.4.3 Gate 3: Credal Tie-Set Quantal Frontier Mixing (`quantal_frontier_distribution`, `--frontier-mix-tau`)

Why would we ever want *anything* after the LLM or fallback picks `base_action`? Think about **two-player zero-sum imperfect-information games** like *Leduc Hold'em* (Chapters 9 & 13). In poker, if you hold a medium-strength hand or a missed draw and two actions (`call` vs. `raise`, or `check` vs. `bet`) sit inside an overlapping credal tie, **any $`100\%`$ deterministic policy is exploitable**: a best-response adversary (`NashConv` oracle) notices that you *always* `check` your weak hands and *always* `bet` your strong hands, and punishes you mercilessly!

At the same time, naive softmax mixing over *all* actions is terrible: if holding the nuts (`King` paired on the board!) gives `raise` a credal lower bound of $`+1.80`$ while `fold` has $`-1.00`$, sprinkling even $`5\%`$ probability onto `fold` throws away equity!

CounterArc solves both sides of this tension with **`quantal_frontier_distribution`** ([`core/qbr.py`](../../src/counterarc/core/qbr.py)), activated whenever `frontier_mix_tau` ($`\tau > 0`$, CLI `--frontier-mix-tau`) is set on a hard-frontier, non-coordinated turn with $`\ge 2`$ surviving frontier actions:

1. **Strict Credal Tie-Set Restriction ($`T`$)**:
   For each surviving frontier action $`i`$ with priority $`p_i = \text{effective\_priority}(i)`$ and combined credal interval $`[\ell_i, u_i] = [U_{\text{sig,lo}}(i) + V_{\text{cont,lo}}(i), \; U_{\text{sig,hi}}(i) + V_{\text{cont,hi}}(i)]`$, let $`p^{\ast} = \max_j p_j`$ be the top priority, $`l^{\ast} = \max_j \ell_j`$ be the best guaranteed lower bound, and $`h_i = \frac{1}{2}\max(0, u_i - \ell_i)`$ be action $`i`$'s credal half-width. Defining the width-adapted tolerance $`\tau_{\text{eff}, i} = \min\!\bigl(2\tau, \; \max(\tau, \, 0.5\, h_i)\bigr)`$, action $`i`$ enters the **credal tie-set $`T`$** if and only if its upper bound overlaps the best lower bound *and* its priority sits within $`\tau_{\text{eff}, i}`$ of the leader:

   $$
   T = \Bigl\{ i \in A_{\text{frontier}} \;:\; u_i \ge l^{\ast} - 10^{-6} \quad \text{and} \quad p^{\ast} - p_i \le \tau_{\text{eff}, i} \Bigr\}.
   $$

   **Immediate consequence**: Whenever one action strictly dominates all rivals ($`u_j < l^{\ast} - 10^{-6}`$ for all $`j \ne i^{\ast}`$, so $`|T| = 1`$) or $`\tau \le 0`$, `quantal_frontier_distribution` returns a **deterministic 1-hot distribution `{best: 1.0}`** with **zero randomization**!

2. **LLM-Anchored Boltzmann Mixing & Reproducible Sampling (`|T| >= 2`)**:
   When two or more actions genuinely tie inside $T$, Core computes Boltzmann weights over $`i \in T`$ with inverse temperature $`\beta = 1 / \max(\tau, 10^{-3})`$ and a soft `anchor_tilt` $= 0.35$ favoring the LLM's chosen `anchor_id` (with probability floor $`\min(1/|T|, 10^{-3})`$ before final normalization):

   $$
   P(i) \propto \exp\!\Bigl(\beta\,(p_i - p^{\ast}) + 0.35 \cdot \mathbb{I}[i == \texttt{anchor\_id}]\Bigr), \qquad i \in T.
   $$

   To keep match replays $`100\%`$ deterministic and reproducible across test runs, `_mix_sample` draws the executed `chosen_action` via inverse-CDF sampling from a stateless cryptographic uniform variate $`u \in [0, 1)`$ derived from `SHA256(f"{mix_seed}:{focal_id}:{step}:{history_token}")[:8]`, while exporting the **exact analytical mixed distribution** `action_distribution` onto `SelectionResult`, `PlannerTurnTrace`, and `TurnDecision.metadata["action_distribution"]`!

```python
from counterarc.core.qbr import quantal_frontier_distribution

# Case 1: Clear Winner (Paired King in Leduc Hold'em) -> Collapses to 1-hot!
dist_clear = quantal_frontier_distribution(
    priorities={"raise": 1.95, "call": 0.80},
    bounds={"raise": (1.80, 2.10), "call": (0.70, 0.90)},  # u(call)=0.90 < l*(raise)=1.80!
    tau=0.25,
    anchor_id="raise",
)
assert dist_clear == {"raise": 1.0}  # |T| == 1 -> ZERO probability wasted on inferior play!

# Case 2: Genuine Credal Tie (Medium hand facing a bet) -> Smooth unexploitable mix!
dist_tie = quantal_frontier_distribution(
    priorities={"call": 0.42, "raise": 0.36},
    bounds={"call": (0.20, 0.64), "raise": (0.12, 0.60)},  # u(raise)=0.60 >= l*(call)=0.20
    tau=0.25,
    anchor_id="call",  # LLM leans toward 'call' (+0.35 logit tilt), while keeping bluff 'raise' alive
)
# -> {'call': ~0.643, 'raise': ~0.357}
```

---

### 3.4.4 Hindsight-Ready `PlannerTurnTrace` Telemetry

Every time `CounterArcAgent.decide` finishes an action stage, `_record_planner_turn` ([`runtime/agent.py`](../../src/counterarc/runtime/agent.py)) logs an immutable **`PlannerTurnTrace`** ([`core/trace.py`](../../src/counterarc/core/trace.py)) capturing:
- **Funnel counts & IDs**: `candidates_total`, `catastrophic_ids`, `dominated_ids`, `surviving_ids`, `frontier_size`, `selected_action_id`, `coordinated_action_id`, `used_llm`, and `fallback_used`.
- **Selected move telemetry**: `selected_risk`, `selected_continuation`, `selected_terminal`, `selected_priority`, `private_plan`, and `action_distribution`.
- **Zero-LLM Offline Replay Payloads**: Up to 16 raw `leaf_payloads` from `leaf_evaluator.py`, plus full `candidate_summaries` augmented with **`belief_eval_specs`** (`signaling_target` and `subset_threshold` structural descriptors)—allowing Chapter 7's omniscient hindsight critic to evaluate *what each candidate would have scored under the true hidden deal* and allowing the offline OPE gate to replay mutated Python slots across thousands of historical turns in milliseconds!

```mermaid
sequenceDiagram
    participant Ag as "CounterArcAgent.decide"
    participant Co as "SymmetryCoordinator"
    participant Pl as "SpeculativeSignalingPlanner"
    participant Sl as "FrontierActionSelector"
    participant LLM as "Action LLM (JSON)"

    Ag->>Sl: "select(stage, legal_actions, context)"
    Sl->>Co: "public_history_token() via POVSpec.public()"
    Sl->>Pl: "evaluate(legal_actions, step, history_token)"
    Pl-->>Sl: "PlanningResult (undominated, catastrophic_action_ids; last_leaf_payloads on planner)"
    Sl->>Co: "resolve_action(spec) on active_groups() ∩ eligible_actors"
    alt "Non-catastrophic coordination_action OR <= 1 survivor"
        Sl-->>Ag: "Short-circuit SelectionResult (used_llm=False)"
    else ">= 2 allowed actions (Hard Frontier or Advisory Mode)"
        Sl->>LLM: "Timeline + public/focal posteriors + credal frontier + PLAYBOOK"
        LLM-->>Sl: "{\"private_plan\": \"...\", \"action_id\": \"...\"}"
        Sl->>Sl: "Validate in allowed_ids (or _fallback) + quantal_frontier_distribution"
        Sl-->>Ag: "SelectionResult (action_id, private_plan, action_distribution)"
    end
    Ag->>Ag: "Record PlannerTurnTrace (candidate_summaries + belief_eval_specs)"
```

> [!IMPORTANT]
> **Six Coordination, Lookahead & Action-Selection Invariants (Enforced Across `coordinator.py`, `planner/signaling.py`, `selector.py` & `core/qbr.py`)**
> 1. **Zero-Leak Common-Knowledge Intersection**: `SymmetryCoordinator` activates *only* on `C = eligible_actors ∩ G` where $`G`$ is an active `scope="group"` membership already on Seat $`i`$'s timeline with $`|C| \ge 2`$—uninformed Good players and isolated `scope="chain"` roles (like Oberon) automatically receive `None`, and speaker-local `ep_speech_*` episodes are excluded from `public_history_token()` so coalition hashes never desynchronize.
> 2. **Strict Non-Catastrophic Coordination Enforcement**: Whenever `SymmetryCoordinator` resolves a non-catastrophic action, `FrontierActionSelector` locks `allowed_ids = [coordination_action]` and bypasses the LLM—preventing stochastic model drift from re-introducing allied collisions.
> 3. **Terminal Payoff Discipline**: Any move, branch, or leaf marked `terminal=True` unconditionally bypasses `leaf_evaluator.py` and reads exact `terminal_utility` (clamped to $`[-10, 10]`$, or `0.0`), preventing evolved continuation heuristics from inventing phantom value after a match ends.
> 4. **Monotone Surplus Survival Discounting**: `FragileRoleSurvivalSpec` discounts *only* positive branch gains $`u > u_0`$ by $`\max(0, 1 - w p_{\text{id}}(a))`$, preserving losses $`u \le u_0`$ while producing both fragile-role camouflage and teammate decoy cover from one domain-general cross-product.
> 5. **Mandatory `"continuation"` Axis & Non-Empty Frontier Guarantee**: Core strips `catastrophic` / `SubsetZeroGuard` actions before calling `frontier_policy.py`, unconditionally forces `"continuation"` into `pareto_axes`, applies exact credal-interval Pareto dominance, and ignores `soft_veto_ids` if they would empty the surviving set.
> 6. **Tie-Set-Bounded Quantal Mixing & Internal-Only `private_plan`**: `quantal_frontier_distribution` collapses to an exact 1-hot `{best: 1.0}` whenever one move strictly credal-dominates all others ($`|T| = 1`$), mixes strictly inside genuine credal ties ($`|T| \ge 2`$), and keeps `private_plan` strictly inside private agent traces.

---

## 3.5 Putting It All Together: Tracing One Complete Action-Selection Cycle

To feel how smoothly every piece of Chapter 3 clicks together in live play, let's trace **two contrasting turns** from the exact same 5-player hidden-role match (`seat_0` = Merlin, `seat_1` = Servant, `seat_2` = Spy/Assassin, `seat_3` = Spy/Minion, `seat_4` = Servant):

### Scene 1 — Sequential Proposal Under the Assassin's Gaze (`seat_0` = Merlin, Step 8)

It is Round 2, Proposal 1 (`StageSpec.kind == "sequential"`), and `seat_0` must propose a 3-person quest team from $`\binom{5}{3} = 10`$ legal combinations:

1. **Catastrophic & Dominance Pruning (`SpeculativeSignalingPlanner`)**:
   - In `seat_0`'s `focal_space`, `seat_2` and `seat_3` are pinned as Spies ($`P_{\text{foc}} = 1.0`$). Any proposal containing `seat_2` or `seat_3` (9 of the 10 teams!) evaluates `SubsetThresholdLeafSpec` with high binomial failure probability $`p_{\text{fail}} \ge 0.75`$, giving negative or weak continuation $`V_{\text{cont}}`$. (Because `seat_0` already pins both Spies with certainty in `focal_space`, `expected_info_gain` is `0.0`—Merlin needs no diagnostic probe here; only uncertain Good seats like Servants gain positive `vo_info`!)
   - What about the one $`100\%`$ clean team, **`propose:0,1,4`**? Its raw mission continuation is high ($`+0.88`$), *but* `seat_3` played `pass` smoothly on Round 1 and currently enjoys high public trust in `public_space`! In `projected:informed_evil` (`role="adversary_observer"`), excluding *both* `seat_2` and `seat_3` without public evidence against `seat_3` spikes `p_id(propose:0,1,4)` from $`0.33 \to 0.62`$!
   - `FragileRoleSurvivalSpec` discounts `propose:0,1,4`'s continuation surplus by $`(1 - 0.35 \times 0.62)`$ (mid-game weight `w = 0.35` at 1 Good success, rising to `0.85` at match point), while also adding convex adversary exposure $`\Delta_{\text{eff}}`$ into $`U_{\text{sig}}(\texttt{propose:0,1,4})`$.
   - Meanwhile, **`propose:0,1,3`** (including unexposed `seat_3` while excluding publicly suspect `seat_2`, who broke a pledge on Round 1!) has tiny public/adversary exposure ($`U_{\text{sig}} = -0.06`$), zero self-commitment breach (because `seat_2` participated in a Round-1 intervening episode!), and moderate `id_risk = 0.28`.
   - Core's credal-interval Pareto shield prunes the 8 strictly dominated teams—such as `propose:1,2,3` (two Spies *and* high exposure)—leaving a crisp **2-action Pareto frontier**: `["propose:0,1,3", "propose:0,1,4"]`.
2. **Contextual Selection (`FrontierActionSelector`)**:
   - Because `SymmetryCoordinator` returns `None` (no `coordination` spec on sequential proposals) and `len(allowed_actions) == 2`, `FrontierActionSelector` renders the dual `public`/`focal` tables and the 2-item credal frontier (with `id_risk`), calls the action model once, receives `{"private_plan": "Score is 1-0 Good; preserving Merlin cover outweighs forcing a clean sweep early...", "action_id": "propose:0,1,3"}`, and records the full `PlannerTurnTrace` (including `belief_eval_specs` for all 10 teams!).

### Scene 2 — Silent Simultaneous Sabotage (`seat_2` & `seat_3` = Spies, Step 15)

Suppose a few steps later, Proposal 3—team `{seat_0, seat_2, seat_3}`—is approved onto a 1-fail quest! Now `seat_0`, `seat_2`, and `seat_3` enter the simultaneous quest-card stage (`StageSpec.kind == "simultaneous"`):

1. **Inside `seat_0` (Merlin)**:
   - Legal action is `["pass"]` (`len == 1`). `FrontierActionSelector` short-circuits immediately (`used_llm=False`) and returns `"pass"`.
2. **Inside `seat_2` (Assassin) and `seat_3` (Minion) — Physically Isolated Rooms**:
   - Both receive `[ActionCandidate("pass", coordination=QuotaCoordinationSpec(active_count=1, eligible_actors=("seat_0", "seat_2", "seat_3"), active_action="fail", passive_action="pass")), ActionCandidate("fail", ...)]`.
   - Inside *both* rooms, `SymmetryCoordinator.active_groups()` finds `frozenset({"seat_2", "seat_3"})` from Night 0's `scope="group"` event, intersects it with `("seat_0", "seat_2", "seat_3")` to obtain $`C = (\texttt{seat\_2}, \texttt{seat\_3})`$, hashes the 19 canonical `POVSpec.public()` episode IDs (ignoring any local `ep_speech_*` records), and computes $`r = 1 \pmod 2 \implies \text{rotated\_members}() = (\texttt{seat\_3}, \texttt{seat\_2})`$.
   - `seat_3` resolves `coordination_action = "fail"`; `seat_2` resolves `coordination_action = "pass"`.
   - Inside *both* rooms, `FrontierActionSelector` enforces `allowed_ids = [coordination_action]`, sees `len(allowed_actions) == 1`, and returns **at zero LLM cost** (`used_llm=False`).
   - **Result on the table**: Exactly **one** `fail` card flips over! The quest fails, `seat_0` cannot prove to the public which of `{seat_2, seat_3}` threw the `fail` card, and not a single secret message or hardcoded role rule was used!

---

## 3.6 Summary

Chapter 3 transformed passive multi-space probability tables into **coordinated, lookahead-driven, survival-aware, Pareto-shielded decisions**:

- **Domain-Neutral Silent Coordination (Section 3.1)**: `SymmetryCoordinator` discovers active `scope="group"` common-knowledge coalitions on the seat's timeline, intersects them with the public `eligible_actors` roster ($`C = E \cap G`$), rotates the coalition ranking deterministically via SHA-256 over canonical `POVSpec.public()` episode IDs (excluding speaker-local `ep_speech_*` entries), and resolves collision-free `QuotaCoordinationSpec` and `PartitionCoordinationSpec` assignments strictly enforced by `FrontierActionSelector`.
- **Two-Step Speculative Lookahead (Section 3.2)**: `SpeculativeSignalingPlanner` scores every `ActionCandidate` across today's **unconditional public/adversary signal** (`timeline.speculate()`, scale-preserving convex adversary exposure $`\Delta_{\text{eff}}`$, ally audience bonus $`B_{\text{ally}}`$, and intervening-evidence commitment auditing via `find_intervening_episode_ids`) and tomorrow's **$`\alpha_v`$-weighted continuation**—enforcing strict **terminal payoff discipline** (`terminal_utility` bypassing `leaf_evaluator.py`) alongside sandboxed `leaf_evaluator.py` scoring over `PointLeafSpec`, `CredalLeafSpec`, and live binomial `SubsetThresholdLeafSpec` leaves.
- **Fragile-Role Camouflage, Decoy Cover & Exact VoI (Sections 3.2.3–3.2.4)**: `FragileRoleSurvivalSpec` discounts positive branch surpluses by worst-case post-action adversary identification risk $`p_{\text{id}}(a)`$—causing fragile VIPs (Merlin) to camouflage and non-fragile allies (Servants) to draw adversary fire as decoys from a single equation—while `_expected_info_gain` computes exact normalized Shannon mutual information across both `SubsetThresholdLeafSpec` and opponent-response `observation_op` branches.
- **Credal Pareto Shielding & Frontier Selection (Sections 3.3–3.4)**: Core strips `catastrophic` and `SubsetZeroGuard` actions unconditionally and applies exact credal-interval Pareto dominance parameterized by the seven bounded controls of `frontier_policy.py` (with mandatory `"continuation"` axis), before `FrontierActionSelector` applies strict coordination overrides, `"hard"` vs. `"advisory"` frontier enforcement, dual-table credal prompt formatting, two-compartment `private_plan` JSON reasoning, **credal tie-set quantal frontier mixing** (`quantal_frontier_distribution`, `--frontier-mix-tau`), and hindsight-ready `PlannerTurnTrace` logging.

Choosing the right *move* is half of playing at a table of other minds; the other half is **speaking**—previewing how candidate claims will shift allies vs. enemies before drafting a word, adapting rhetorical posture to channel scope and audience skepticism (`discourse_policy.py`), and passing every syllable through a four-pillar verification gate so private secrets never leak. That is the story of **Chapter 4**.

---

## Theoretical & Bibliographic Notes

- **Focal Points, Common Knowledge & Correlated Equilibrium**: Thomas C. Schelling (*The Strategy of Conflict*, Harvard University Press, 1960) showed that silent partners coordinate via salient focal points; Robert J. Aumann (*"Subjectivity and Correlation in Randomized Strategies"*, *Journal of Mathematical Economics*, 1974; *"Agreeing to Disagree"*, *Annals of Statistics*, 1976) and Michael Suk-Young Chwe (*Rational Ritual: Culture, Coordination, and Common Knowledge*, Princeton University Press, 2001) proved that correlated strategies require common knowledge of the correlating signal—operationalized cryptographically here via `scope="group"` intersection and SHA-256 over `POVSpec.public()` episode IDs.
- **Costly Signaling, Covert Concealment & Decoy Equilibria**: Michael Spence (*"Job Market Signaling"*, *Quarterly Journal of Economics*, 1973) and In-Koo Cho & David M. Kreps (*"Signaling Games and Stable Equilibria"*, *Quarterly Journal of Economics*, 1987) demonstrated that observable actions carry endogenous informational costs because observers invert the actor's strategy. `FragileRoleSurvivalSpec` extends signaling theory to asymmetric team games with terminal VIP identification, capturing both self-concealment (camouflage) and teammate signal-jamming (decoy cover) via the bilinear cross-product $`\langle P_{\text{foc}}, P_{\text{adv}}^{\text{post}} \rangle`$.
- **Mutual-Information Value of Information (VoI)**: Dennis V. Lindley (*"On a Measure of the Information Provided by an Experiment"*, *Annals of Mathematical Statistics*, 1956) and Howard Raiffa & Robert Schlaifer (*Applied Statistical Decision Theory*, Harvard Business School, 1961) established Shannon mutual information $`I(\Omega; Y \mid a) = H(Y \mid a) - \mathbb{E}_\Omega[H(Y \mid \Omega, a)]`$ as the canonical measure of experimental information gain—computed analytically in `_expected_info_gain` over finite `ConstraintSpace` worlds without rollout sampling.
- **Credal Sets & Interval Pareto Dominance**: Isaac Levi (*The Enterprise of Knowledge*, MIT Press, 1980) and Peter Walley (*Statistical Reasoning with Imprecise Probabilities*, Chapman & Hall, 1991) formalized decision-making when beliefs span a convex credal set rather than a sharp point probability, showing that interval dominance ($`\ell(a') > u(a)`$) eliminates sure blunders while deferring incomparable uncertain choices to contextual judgment.
- **Quantal Response & Unexploitable Tie-Set Mixing**: Richard D. McKelvey and Thomas R. Palfrey (*"Quantal Response Equilibria for Extensive Form Games"*, *Experimental Economics*, 1998) motivated logit smoothing over payoff differences; `quantal_frontier_distribution` restricts Boltzmann mixing strictly to the overlapping credal tie-set $`T`$ so mixed play lowers zero-sum exploitability (`NashConv`) without ever assigning positive mass to strictly interval-dominated blunders.

---

## Exercises

1. **Conceptual (Common-Knowledge Intersection & Hash Desynchronization)**:
   - *(a)* Suppose an environment plugin passes the full public 3-seat quest team `eligible_actors = ("seat_0", "seat_1", "seat_2")` on `QuotaCoordinationSpec(active_count=1, active_action="fail", passive_action="pass")`, where `seat_0` is an uninformed Good player and `seat_1, seat_2` are informed Evil allies. Trace step by step what would break if `SymmetryCoordinator` skipped `coordination_group()` and rotated directly over `eligible_actors` instead of intersecting with `active_groups()`.
   - *(b)* In 7-player *Avalon*, **Oberon** is on the Evil team (and wants quests to fail!) *but* received Night-0 role assignment via private `scope="chain"` rather than `scope="group"` with the other Spies. What does `SymmetryCoordinator.coordination_group(eligible_actors)` return for Oberon, and why would allowing Oberon into $`C`$ violate Layer 1's anti-omniscience invariant?
   - *(c)* Explain why `public_history_token()` explicitly filters out `episode_id.startswith("ep_speech_")` even after querying `POVSpec.public()`.
2. **Analytical (Fragile-Role Survival Discounting — Camouflage vs. Decoy Cover)**:
   Using `_identification_risk` and `_apply_survival_discount` ($`u' = u_0 + \max(0, 1 - w p_{\text{id}})(u - u_0)`$ for $`u > u_0`$, and $`u' = u`$ for $`u \le u_0`$) with $`w = 0.85`$ and $`u_0 = 0.0`$:
   - *(a)* **Merlin's Choice**: Suppose Merlin (`seat_0`) compares Action $`A`$ (raw continuation $`u = +0.80`$, post-action adversary posterior $`P_{\text{adv}}^{\text{post}}(\texttt{seat\_0} = \text{Merlin}) = 0.60`$) against Action $`B`$ ($`u = +0.70`$, $`P_{\text{adv}}^{\text{post}}(\texttt{seat\_0} = \text{Merlin}) = 0.20`$). Compute $`p_{\text{id}}`$ and $`u'`$ for both actions and determine which move wins.
   - *(b)* **Servant's Decoy Choice**: Suppose Loyal Servant `seat_1` has focal Merlin marginals $`P_{\text{foc}}(\texttt{seat\_0}) = 0.60, P_{\text{foc}}(\texttt{seat\_1}) = 0.00, P_{\text{foc}}(\texttt{seat\_2}) = 0.40`$. Compare Quiet Action $`Q`$ (which leaves $`P_{\text{adv}}^{\text{post}} = (0.45, 0.25, 0.30)`$ across `(seat_0, seat_1, seat_2)`) against Decoy Action $`D`$ (which draws adversary suspicion onto `seat_1`: $`P_{\text{adv}}^{\text{post}} = (0.20, 0.65, 0.15)`$), assuming both have raw continuation $`u = +0.75`$. Compute $`p_{\text{id}}(Q)`$, $`p_{\text{id}}(D)`$, $`u'(Q)`$, and $`u'(D)`$.
   - *(c)* **Boundary Check**: Suppose a desperate blunder has raw continuation $`u = -0.50 < u_0`$ and $`p_{\text{id}} = 0.90`$. What is $`u'`$, and what strategic bug would appear if the formula $`(1 - w p_{\text{id}}) u`$ were applied blindly to negative numbers?
3. **Analytical (Binomial `SubsetThresholdLeafSpec` & Mutual-Information VoI)**:
   Suppose Seat 0 evaluates a 3-person team $`E = \{0, 1, 2\}`$ with `threshold_count` $`r = 1`$, `below_threshold_value = 1.0`, `above_threshold_value = -1.0`, and initial world capacity $`M_0 = 10`$ ($`\log M_0 = \ln 10 \approx 2.3026`$). Under Seat 0's `focal_space`, $`P_{\text{foc}}(c = 0) = 0.30`$, $`P_{\text{foc}}(c = 1) = 0.50`$, and $`P_{\text{foc}}(c = 2) = 0.20`$.
   - *(a)* Compute the conditional failure probabilities $`(q_0, q_1, q_2)`$ and marginal failure probability $`p_{\text{fail}} = \bar{q}`$ when `activation_rate` $`q = 1.0`$, and when $`q = 0.5`$.
   - *(b)* For $`q = 0.5`$, what are the minimum and maximum supported conditional failure probabilities $`(f_{\min}, f_{\max})`$ used to construct `best_leaf` and `worst_leaf`?
   - *(c)* Compute the exact normalized binary mutual information $`I_{\text{thresh}}`$ for $`q = 1.0`$ vs. $`q = 0.5`$, and explain intuitively why noisy sabotage ($`q = 0.5`$) yields strictly lower information gain than deterministic sabotage ($`q = 1.0`$).
4. **Analytical (Credal Conservatism, Interval Dominance & Tie-Set Quantal Mixing)**:
   Consider two non-catastrophic actions on `pareto_axes = ("signal", "continuation")` with $`\varepsilon = 0`$:
   - **Action $`A`$**: signal $`-0.10 \in [-0.20, 0.00]`$, continuation $`0.60 \in [0.40, 0.80]`$ (priority $`p_A = 0.50`$, combined bounds $`[\ell_A, u_A] = [0.20, 0.80]`$).
   - **Action $`B`$**: signal $`-0.05 \in [-0.08, -0.02]`$, continuation $`0.70 \in [0.65, 0.75]`$ (priority $`p_B = 0.65`$, combined bounds $`[\ell_B, u_B] = [0.57, 0.73]`$).
   - *(a)* Prove that at `credal_conservatism` $`\kappa = 0.0`$, Action $`B`$ strictly dominates Action $`A`$, whereas at $`\kappa = 1.0`$, **both** $`A`$ and $`B`$ survive onto the Pareto frontier.
   - *(b)* At $`\kappa = 1.0`$, suppose `FrontierActionSelector` runs with `frontier_mix_tau` $`\tau = 0.20`$ and the LLM picks `anchor_id = "B"`. Verify whether Action $`A`$ enters the credal tie-set $`T`$ in `quantal_frontier_distribution` (remembering $`\tau_{\text{eff}, A} = \min(2\tau, \max(\tau, 0.5 \cdot \frac{u_A - \ell_A}{2}))`$), and compute the resulting mixed probabilities $`(P(A), P(B))`$. What happens if $`\ell_B`$ shifts upward to $`0.85`$?
5. **Design (Authoring Typed Lookahead Candidates for a New Poker / Inspection Game)**:
   Imagine building a plugin for a **2-player customs-inspection bluffing game**: Smuggler S privately holds either `contraband` or `legal_cargo` ($`M_0 = 2`$ worlds, uniform prior $`0.5 / 0.5`$ for Inspector I). On Stage 1, Inspector I can either `wave_through` (game ends immediately: $`+0.2`$ if legal, $`-0.4`$ if contraband) or `interrogate` (non-terminal probe costing $`-0.05`$: if S holds `contraband`, S responds `sweat` w.p. $`0.80`$ and `calm` w.p. $`0.20`$; if S holds `legal_cargo`, S responds `sweat` w.p. $`0.10`$ and `calm` w.p. $`0.90`$, leading to Stage 2 where I chooses `seize` vs. `release`).
   - *(a)* Construct the typed `ActionCandidate` for `wave_through` (using `terminal=True` and `terminal_utility` / `SubsetProbabilityTarget` appropriately so `leaf_evaluator.py` is bypassed) and for `interrogate` (using two `OutcomeBranchSpec` branches with `observation_op: ActionLikelihoodOp`).
   - *(b)* Compute the exact normalized Shannon mutual information `expected_info_gain` that `SpeculativeSignalingPlanner._expected_info_gain` assigns to `interrogate` at Step 1!

---

## Implementation Pointers

- Domain-neutral common-knowledge coordination and SHA-256 public-history rotation (`SymmetryCoordinator`, `CoordinationPlan`): [`src/counterarc/runtime/coordinator.py`](../../src/counterarc/runtime/coordinator.py)
- Speculative two-step signaling planner, transactional `timeline.speculate()`, commitment-breach auditing, `terminal_utility` discipline, `SubsetThresholdLeafSpec`, `FragileRoleSurvivalSpec` survival discounting, exact mutual-information `expected_info_gain`, and Core credal-interval Pareto shield (`SpeculativeSignalingPlanner`, `PlannedAction`, `PlanningResult`): [`src/counterarc/runtime/planner/signaling.py`](../../src/counterarc/runtime/planner/signaling.py), [`src/counterarc/runtime/planner/leaves.py`](../../src/counterarc/runtime/planner/leaves.py), [`src/counterarc/core/pareto.py`](../../src/counterarc/core/pareto.py)
- Typed lookahead, coordination, survival, and catastrophic-guard IR (`ActionCandidate`, `OutcomeBranchSpec`, `PointLeafSpec`, `CredalLeafSpec`, `SubsetThresholdLeafSpec`, `FragileRoleSurvivalSpec`, `SubsetZeroGuard`, `SubsetProbabilityTarget`, `QuotaCoordinationSpec`, `PartitionCoordinationSpec`): [`src/counterarc/core/epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py)
- Declarative `leaf_evaluator.py`, `frontier_policy.py`, and `strategic_playbook.md` genome slot contracts & `GEN0` seeds (`LEAF_EVALUATOR_PY`, `FRONTIER_POLICY_PY`, `STRATEGIC_PLAYBOOK_MD`): [`src/counterarc/runtime/schema.py`](../../src/counterarc/runtime/schema.py)
- Credal tie-set quantal frontier mixing (`quantal_frontier_distribution`): [`src/counterarc/core/qbr.py`](../../src/counterarc/core/qbr.py)
- Frontier action selector, strict coordination override, advisory frontier enforcement, credal-interval prompt formatting, two-compartment `private_plan`, quantal mixing, and deterministic structural fallback (`FrontierActionSelector`, `SelectionResult`): [`src/counterarc/runtime/selector.py`](../../src/counterarc/runtime/selector.py)
- Seat-level decision orchestration and hindsight-ready planner traces (`CounterArcAgent.decide`, `PlannerTurnTrace`): [`src/counterarc/runtime/agent.py`](../../src/counterarc/runtime/agent.py), [`src/counterarc/core/trace.py`](../../src/counterarc/core/trace.py)
- Coordination, signaling, credal-frontier, fragile-survival, VoI, advisory-mode, and quantal-mixing test suites: [`tests/runtime/test_coordinator.py`](../../tests/runtime/test_coordinator.py), [`tests/runtime/test_planner_and_selector.py`](../../tests/runtime/test_planner_and_selector.py), [`tests/core/test_pareto_and_bayesian.py`](../../tests/core/test_pareto_and_bayesian.py), [`tests/core/test_calibration_and_qbr.py`](../../tests/core/test_calibration_and_qbr.py)

---

**Previous**: [Chapter 2 — Dual-Space Epistemic States and Heterogeneous Bayesian Filtering](ch02_dual_space_belief_tracking.md) | **Next**: [Chapter 4 — Credible Persuasion, Discourse Policy, and Verified Speech](ch04_credible_persuasion_and_verified_speech.md)
