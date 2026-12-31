# Chapter 2: Dual-Space Epistemic States and Heterogeneous Bayesian Filtering

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. **Explain why a single belief distribution is a strategic trap in hidden-information games**—contrasting `public_space` ($`P_{\text{pub}}`$, the virtual neutral spectator) against `focal_space` ($`P_{\text{foc}}^{(i)}`$, private inner counsel), and deriving the strict epistemic nesting criterion $`\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}`$ under which subgroup and projected adversary spaces ($`P_G`$) carry non-redundant information.
> 2. **Formulate exact tabular inference over a finite `ConstraintSpace`**—combining hard logical world pruning (`SubsetConstraintOp`), stochastic binomial counts (`SubsetCountLikelihoodOp`), dynamic latent-state drift (`MarkovTransitionOp`), and **world-conditioned action likelihoods** that unlock both Round-1 adversary gaze and retroactive inference across joint worlds.
> 3. **Derive the adaptive three-component ($`L_0 / L_1 / L_2`$) behavioral mixture filter**—tracing why real opponents must be modeled as a blend of random noise ($`L_0`$), public-consensus crowd-blending ($`L_1`$, marginalized strictly over `public_space`), and private-information strategy ($`L_2`$), alongside **`QuantalLikelihoodSynthesizer`**, **scale-invariant prior-predictive observation surprisal** across 36 telemetry features, and the five bounded tempering controls of `likelihood_modulator.py`.
> 4. **Trace how cheap-talk accusations, broken promises, and two-faced diplomacy become calibrated math**—connecting `WorldMemoryAdapter`'s commitment-breach (`commitment_breach`), cross-channel hypocrisy (`facade_reversal`), and active turn-state (`supersedes_kind`) bookkeeping to credibility-weighted, novelty-attenuated, echo-discounted **`RelationalClaimOp`** updates (`_ClaimHistoryLedger`).
> 5. **Compute the diagnostic signals and zero-LLM counterfactual previews that drive downstream planning and speech**—including total-variation belief shift, `self_exposure_shift`, fragile-role `_identification_risk`, zero-shared-state **`snapshot()` / `fork()`** cloning, **`preview_utterance` (`UtterancePreview`)**, **`appraise_speech_ops` (`SpeechEpistemicAppraisal`)**, action Bayes factors, Beta-Bernoulli approval propensities ($`\alpha_j`$), prior-capacity-normalized entropy ($`H_{\text{cap}}`$), and timeline credence write-back.

*In Chapter 1, we locked each player inside a physically isolated room (`WorldMemoryAdapter` wrapping `canonarc.World.ephemeral()`), guaranteeing that Seat $`i`$ receives only the `public`, `group`, and `chain` observations it is legally entitled to perceive. Now we step inside Seat $`i`$'s room and open the hood of its belief engine. As typed `epistemic_ops` stream through the mail slot—a failed mission here, a suspicious ballot, a vehement accusation, or a broken diplomatic peace pledge there—how does Seat $`i`$ turn raw events into calibrated probabilities? And why is keeping **just one** probability table—the reflex taught in almost every single-agent robotics and POMDP textbook—actually a fatal mistake the moment other minds are watching you back?*

> [!TIP]
> **A Bird's-Eye Map Before We Dive In**
> Chapter 2 contains the probabilistic heart of CounterArc, so we will build every equation from a concrete tabletop intuition before writing down the math or Python. The chapter answers **seven progressive questions**:
> 1. **The Dual-Perspective Principle (Section 2.1)**: Why must an agent keep separate probability tables for *"what I privately know is true"* (`focal_space`) versus *"what an ignorant spectator can justify from the public record"* (`public_space`)?
> 2. **Structural Evidence (Section 2.2)**: How do hard logical eliminations (`SubsetConstraintOp`), noisy sabotage counts (`SubsetCountLikelihoodOp`), and drifting diplomatic stances (`MarkovTransitionOp`) reshape our table of possible worlds?
> 3. **Reading Behavior & Betrayals (Section 2.3)**: How do we reverse-engineer hidden roles from everyday votes and bets—separating confused moves ($`L_0`$), crowd-blending ($`L_1`$), and informed strategy ($`L_2`$), tracking joint-world couplings, catching two-faced oath-breakers (`WorldMemoryAdapter`), and tempering evidence safely (`likelihood_modulator.py`)?
> 4. **Reading Cheap Talk Without Gullibility (Section 2.4)**: How do spoken accusations and vouches (`RelationalClaimOp`) shift beliefs over *both* the target and the speaker without falling for loudmouth repetition or bandwagon echo chambers?
> 5. **Forking Minds & Actionable Signals (Section 2.5)**: How does an agent clone its entire belief tracker in microseconds (`fork()`) to preview how a speech draft will move allies vs. tip off enemies—at **zero LLM cost**?
> 6. **Subgroup & Adversary Lattices (Section 2.6)**: When a game includes covert teams or private two-way diplomatic rooms (`--group-spaces`), how do we track coalition and enemy minds without prompt bloat or secret leaks?
> 7. **Putting It Together (Section 2.7)**: What does one complete cycle of betrayal detection, Bayesian filtering, and zero-LLM speech appraisal look like step by step?

---

## 2.1 The Fundamental Duality: Private Truth vs. Public Defensibility

### Why One Probability Table Is Enough for a Robot—and Fatal at a Card Table

Imagine programming a Mars rover navigating in a dust storm—a classic **single-agent Partially Observable Markov Decision Process (POMDP)**. The rover does not know its exact $`(x, y)`$ position on the crater floor, so it maintains **one** probability distribution $`P(\text{state} \mid \text{all sensors so far})`$. Whenever its wheel odometer or camera sees a rock, it updates that single distribution and picks the safest path. Why would the rover ever keep a second, *less informed* probability distribution that deliberately throws away its own private radar readings? It wouldn't! Rocks do not watch the rover steer and try to deduce what its radar saw.

Now sit down at a table of other minds—and watch how quickly the single-distribution habit blows up.

> **Tabletop Example (The Single-Table Suicide on Round 1)**
> Put yourself in the shoes of **Seat 0**, playing **Merlin** in a 5-player hidden-role match (*Avalon*). During Night 0, you receive a private `scope="chain"` vision revealing that **Seat 2** and **Seat 4** are the undercover Spies. Remember the catch: even if your team passes three missions, **the Spies still win the entire match if their Assassin correctly guesses which Good player is Merlin at the end.**
>
> Round 1 begins. Zero missions have run; nobody has cast a single suspicious vote. Seat 2 is the first leader and proposes sending `{Seat 0, Seat 2}` on Quest 1.
> - **What happens if you keep only ONE probability table (`single_posterior`)?**
>   In your private table, $`P(\text{Seat 2 is a Spy}) = \mathbf{1.00}`$. Looking only at that number, `{Seat 0, Seat 2}` looks radioactive, and accusing Seat 2 looks completely factual. So you slam your fist on the table: *"Vote REJECT! Seat 2 is compromised—do not let Seat 2 anywhere near Quest 1!"*
> - **How that outburst looks to two different observers watching you**:
>   1. *To an uninformed teammate (Seat 1 or Seat 3)*: On Turn 1 of Round 1, every stranger at the table has the exact same prior probability of being a Spy ($`2/4 = 50\%`$ from their seat, or $`2/5 = 40\%`$ table-wide). Your unbacked certainty looks erratic rather than persuasive.
>   2. *To Seat 4 (the undercover Assassin, who **already knows** Seat 2 is a Spy!)*: Seat 4 knows zero public clues exist against Seat 2 yet. Watching you laser-target Seat 2 on Turn 1 is a searchlight pointing straight at your forehead: **"Seat 0 saw us during Night 0—Seat 0 is Merlin!"**

Notice why a single probability table cannot even *measure* that blunder:

```python
# ANTI-PATTERN: A Single-Distribution Belief Tracker Cannot Measure Self-Exposure
def naive_single_space_exposure(my_posterior, action):
    # Suppose my_posterior ALREADY absorbed my Night-0 secret:
    #   my_posterior["seat_0"]["Merlin"] == 1.0
    #   my_posterior["seat_2"]["Spy"]    == 1.0
    after = hypothetically_apply(my_posterior, action)

    # BUG: Because my_posterior ALREADY pins seat_0 = Merlin with P = 1.0,
    # after["seat_0"]["Merlin"] - my_posterior["seat_0"]["Merlin"] == 1.0 - 1.0 == 0.0!
    # The agent thinks blurting out secret knowledge reveals ZERO information!
    return after["seat_0"]["Merlin"] - my_posterior["seat_0"]["Merlin"]
```

If your only belief distribution already knows your secret ($`P = 1.0`$), conditioning it on a reckless public move changes $`1.0 \to 1.0`$—**reporting zero exposure right as you burn your cover!**

This exposes a foundational law of multi-agent cognition under asymmetric information:

> **The Dual-Perspective Principle**: Acting and speaking intelligently in an imperfect-information game requires tracking *at least two* probability distributions in parallel:
> 1. **What is privately true**—so you do not walk into traps or trust covert enemies, and
> 2. **What external observers currently believe** (both a neutral public spectator and any informed opposing coalition)—so you can measure how surprising, revealing, or persuasive your own moves and arguments will look from *their* eyes.

---

### Parallel Worlds Inside `HeterogeneousBeliefTracker`: `public_space` vs. `focal_space`

CounterArc bakes this duality directly into Layer 2's belief engine, **`HeterogeneousBeliefTracker`** ([`runtime/tom/tracker.py`](../../src/counterarc/runtime/tom/tracker.py)). Every tracker maintains **two mandatory parallel exact finite distributions**—plus optional coalition and projected-adversary spaces $`P_G`$ when `--group-spaces` is enabled (Section 2.6)—defined over the **exact same universe of valid joint hidden-state assignments ("worlds")** $`\Omega \subseteq \mathcal{L}^{\mathcal{N}}`$:

1. **The Public Belief Space (`public_space`, $`P_{\text{pub}}`$) — *"The Virtual Neutral Spectator"***:
   - Initialized *only* with common-knowledge match rules (e.g., *"Among the 5 seats sit 1 Merlin, 2 Servants, 1 Assassin, and 1 Minion"*, or *"2 cards were dealt from a 6-card deck"*).
   - Updated **exclusively** from `scope="public"` observations and public constraints.
   - Answers the question: *"What can an ideal Bayesian spectator sitting beside the table—holding zero private cards—prove or infer from the public record right now?"*
2. **The Focal Belief Space (`focal_space`, $`P_{\text{foc}}^{(i)}`$) — *"Seat $`i`$'s Private Inner Counsel"***:
   - Initialized with Seat $`i`$'s private pins (`chain` and `group` knowledge from `EpistemicSeed.focal_space`, such as Seat $`i`$'s own card/role and any Night-0 vision).
   - Updated from **every** observation visible to Seat $`i`$ (`public`, matching `group`, and private `chain`).
   - Answers the question: *"Given everything I have seen behind my screen AND on the public table, what is actually true?"*

#### Visualizing Joint Worlds Side by Side

What is a "world" $`\omega \in \Omega`$ in code? Inside `canonarc.tom.ConstraintSpace`, $`\Omega`$ is stored as an integer matrix `label_matrix` of shape `(W, N)`—one row per valid deal $`\omega`$, one column per entity $`j \in \mathcal{N}`$—paired with a vector of unnormalized log-probabilities `log_weights` of length `W`.

Let's look inside a tiny 3-seat deduction deal (`S0`, `S1`, `S2`) with **1 Informed Loyalist (`M`), 1 Uninformed Loyalist (`S`), and 1 Saboteur (`E`)** ($`|\Omega| = 3! = 6`$ valid worlds) right after Step 0, when `S0` privately draws `M` and sees that `S2` is `E`:

```text
World ID   Joint Deal (S0, S1, S2)   public_space P_pub(ω)   focal_space P_foc^(S0)(ω)
────────   ───────────────────────   ─────────────────────   ─────────────────────────
  ω_0          ( M,  S,  E )                0.167                     1.000   <-- True world!
  ω_1          ( M,  E,  S )                0.167                     0.000   (pruned: S2 != E)
  ω_2          ( S,  M,  E )                0.167                     0.000   (pruned: S0 != M)
  ω_3          ( S,  E,  M )                0.167                     0.000   (pruned)
  ω_4          ( E,  M,  S )                0.167                     0.000   (pruned)
  ω_5          ( E,  S,  M )                0.167                     0.000   (pruned)
──────────────────────────────────   ─────────────────────   ─────────────────────────
Marginal P(S2 = E):                         0.333                     1.000
Marginal P(S0 = M):                         0.333                     1.000
```

Look how much strategic clarity pops out of comparing those two columns:
- **`focal_space`** tells `S0`: *"Do not let `S2` onto the decisive mission (`P_foc(S2 = E) = 1.000`)."*
- **`public_space`** simultaneously warns `S0`: *"Hold on! To the rest of the table, `P_pub(S2 = E)` is still only `0.333`, and `P_pub(S0 = M)` is only `0.333`. Any move that only makes sense when `S2 = E` will yank `P_pub` toward row `ω_0` and `ω_2`—exposing `S0`!"*

```mermaid
flowchart LR
    PubObs["Public epistemic_ops\n(scope = 'public')"] --> PubSpace["public_space (P_pub)\nVirtual Neutral Spectator:\n'What is publicly defensible?'"]
    PubObs --> GrpSpace["group_spaces (P_G, opt-in)\nCoalition or Projected Adversary:\n'What does subgroup G believe?'"]
    PubObs --> FocSpace["focal_space (P_foc)\nPrivate Inner Counsel:\n'What is actually true?'"]

    GrpObs["Coalition epistemic_ops\n(scope = 'group', G ⊆ members)"] --> GrpSpace
    GrpObs --> FocSpace

    PrivObs["Private Role/Card Pins &\nscope = 'chain' epistemic_ops"] --> FocSpace

    PubSpace --> Shift["Public / Adversary Exposure &\nFragile-Role Risk (Ch. 3)"]
    GrpSpace --> Shift
    PubSpace --> Persuade["Audience Plausibility &\nZero-LLM Speech Preview (Ch. 4)"]
    GrpSpace --> Persuade
    FocSpace --> Decision["Expected Continuation Payoff &\nAnti-Hindsight Calibration (Ch. 1 & 3)"]
```

> [!NOTE]
> **Why Exact Tabular World Spaces Beat Monte Carlo Particle Filters Here (Plus the `BeliefSpace` Seam)**
> In robotics POMDPs with continuous coordinates, beliefs must be approximated with thousands of random particles—which notoriously suffer from **particle depletion** whenever a surprise hard constraint wipes out $`99.9\%`$ of sampled worlds.
>
> In 2-to-7-player strategic benchmarks, by contrast, the number of valid hidden configurations $`|\Omega|`$ typically spans a few dozen to a few thousand discrete worlds:
> - **5-player Avalon**: $`\binom{5}{1}\binom{4}{2}\binom{2}{1} = \mathbf{60}`$ joint role deals; **6-player Avalon**: $`\mathbf{360}`$ deals.
> - **Leduc Hold'em**: $`6 \times 5 = \mathbf{30}`$ ordered hole-card pairs (dropping to $`20`$ once the flop card appears).
> - **Decrypto**: $`\mathbf{12}`$ clue-style combinations; **Welfare Diplomacy**: $`3^3 = \mathbf{27}`$ to $`3^4 = \mathbf{81}`$ joint latent posture combinations.
>
> At $`|\Omega| \le 10^4`$, updating $`\log P(\omega)`$ **exactly** across every world in vectorized NumPy inside `canonarc.tom.ConstraintSpace` finishes in **microseconds**, introduces **zero sampling variance**, captures **exact joint correlations between seats** (essential for retroactive inference in Section 2.3.1!), and prunes $`P(\omega) = 0`$ worlds cleanly without ever starving. At the same time, `EpistemicSeed` and `GroupSpaceSpec` type their space fields against the abstract `canonarc.tom.BeliefSpace` protocol seam so factored graphical backends (`FactoredConstraintSpace`) can plug into future massive-$`|\Omega|`$ games without changing a single Layer 1 port signature.

---

## 2.2 Structural Evidence: Hard Constraints, Binomial Counts, and Markovian Drift

Before we tackle subtle behavioral tells or deceptive speeches, let's see how `HeterogeneousBeliefTracker.apply_op` handles the **three structural `BeliefUpdateOp`s** where game rules or dynamics constrain hidden states directly.

### 2.2.1 Hard Cardinality Constraints (`SubsetConstraintOp`) — *"Impossible Worlds Die Forever"*

Some events leave zero room for debate or spin:
- In *Leduc Hold'em*, the public community card flips face-up as **`King of Spades` (`KS`)**. Because the deck holds only one `KS`, **zero** players can be holding `KS` in their private hand.
- In *Avalon*, a 2-player team $`S = \{\text{Seat 1}, \text{Seat 2}\}`$ returns from a mission with **$`k = 1`$ sabotage card**. Because Loyalists can never play a sabotage card, **at least one** member of $`\{\text{Seat 1}, \text{Seat 2}\}`$ *must* hold an Evil label!

Plugins express every such logical deduction using one universal schema, **`SubsetConstraintOp(entities=S, target_labels=T, min_count=c_min, max_count=c_max)`**, enforcing:

$$
c_{\min} \le \left| \{ j \in S : \omega_j \in T \} \right| \le c_{\max}.
$$

When `tracker.apply_constraint(...)` executes:
1. **Permanent Log-Space Elimination**: Every world $`\omega \in \Omega`$ whose label count falls outside $`[c_{\min}, c_{\max}]`$ has its log-weight set permanently to $`-\infty`$ ($`P(\omega) = 0`$). Dead rows are physically compacted out of `ConstraintSpace` (`prune_dead_worlds=True`), and surviving worlds renormalize cleanly via log-sum-exp subtraction.
2. **Strict Scope Routing**:
   - If `event_scope == "public"`, the constraint prunes `public_space`, every registered `group_space`, and `focal_space`.
   - If `event_scope == "group"`, it prunes only group spaces whose `members` are a subset of `event_group`, plus `focal_space` (`public_space` stays untouched!).
   - If `event_scope == "chain"`, it prunes `focal_space` alone.
3. **Refreshing Table Echo Budgets (`decay_table_counts`)**: Whenever new hard evidence lands on a space, `claim_ledger.decay_table_counts(factor=0.5)` halves table-wide echo counts $`\lfloor 0.5 \, k_{\text{echo}} \rfloor`$ (while preserving per-speaker saturation $`k_{\text{self}}`$), allowing the table to re-discuss suspects in light of genuinely new facts without letting a single spammer reset their own repetition penalty!

---

### 2.2.2 Binomial Subset-Count Likelihoods (`SubsetCountLikelihoodOp`) — *"Counting Strategic Sabotage"*

Now pause and notice a crucial strategic nuance about that failed mission $`S = \{\text{Seat 1}, \text{Seat 2}\}`$!
- **Hard logic (`SubsetConstraintOp`)** tells us: *"A world with $`c = 0`$ Spies on $`S`$ is impossible ($`P = 0`$)."*
- **Wait—what about comparing a world with $`c = 1`$ Spy on $`S`$ against a world with $`c = 2`$ Spies on $`S`$?**
  Suppose only **one** `FAIL` card appeared ($`k = 1`$), and undercover Spies sabotage missions at an activation rate of $`q = 0.75`$ (playing `PASS` $`25\%`$ of the time to hide or avoid double-sabotage!).
  - If $c = 1$ Spy sat on the team, getting $k = 1$ `FAIL` happens with probability $0.75$.
  - If $`c = 2`$ Spies sat on the team and acted independently at rate $`q = 0.75`$, getting *exactly one* `FAIL` (one `FAIL`, one `PASS`) happens with binomial probability $`\binom{2}{1}(0.75)^1(0.25)^1 = \mathbf{0.375}`$—half as likely as $`c = 1`$!

**`SubsetCountLikelihoodOp(entities=S, target_labels=T, observed_count=k, event_rate=q)`** (`q` clamped to $`[0.01, 0.99]`$) captures this exact stochastic count evidence across every world $`\omega`$ containing $`c(\omega) = |\{j \in S : \omega_j \in T\}|`$ target labels:

```math
L_{\text{binom}}(k \mid c) = \begin{cases} 0 & \text{if } c < k, \\ \dbinom{c}{k} q^k (1 - q)^{c - k} & \text{if } c \ge k. \end{cases}
```

Just like hard constraints, `apply_subset_likelihood` routes strictly by `scope` (`public`, matching `group`, `focal`) and decays table echo counts (`decay_table_counts()`) on every updated space.

---

### 2.2.3 Latent-State Markov Transitions (`MarkovTransitionOp`) — *"When Hidden Types Drift Over Time"*

In card and hidden-role games (*Leduc Hold'em*, *Avalon*), secret deals are frozen at Step 0: a player dealt a `Queen` or `Assassin` stays a `Queen` or `Assassin` until the match ends.

In **long-horizon general-sum negotiation** (*Welfare Diplomacy*, Chapter 14), hidden types are **not frozen**: an initially `"cooperative"` neighbor can turn `"defensive"` or `"exploitative"` mid-year as borders shift, or a belligerent rival can pivot back toward détente! If your belief tracker assumed fixed Step-0 types forever, one peaceful Spring in 1901 would lock $`P(\text{neighbor} = \text{cooperative}) \to 0.999`$, blinding you to a Fall 1903 stab.

**`MarkovTransitionOp`** propagates every matching belief space forward between turns using either a shared transition matrix $`T[\ell \to \ell']`$, per-entity transition matrices `entity_transitions`, or a uniform `drift_rate` $`\rho \in [0, 1]`$, while enforcing two safety switches:
- **`preserve_eliminated: bool = True`**: Logically eliminated states ($`P = 0`$) stay eliminated rather than leaking probability mass back into impossible worlds.
- **`stationary_entities` & `focal_stationary_entities`**: Keeps fixed-identity entities (or Seat $`i`$'s own pinned focal posture) stationary while allowing uncertain peers to drift.

---

## 2.3 Heterogeneous Behavioral Mixture Filtering ($`L_0 / L_1 / L_2`$), World-Conditioned Likelihoods, QBR, and Breaches

### Why Naive Bayes Overfitters Get Fooled at Real Tables

Hard constraints give us clean deductions when cards flip or missions explode. Yet **$`80\%`$ of strategic play happens in between hard outcomes**: players propose rosters, cast `approve`/`reject` ballots, check or bet chips, give word clues, and exchange diplomatic pledges—moves that *every* hidden role is legally allowed to make.

Suppose we tried to filter those actions using a textbook single-model Bayes update: *"According to our strategic model $`p_{\text{strat}}(a \mid \ell)`$, a Spy votes `APPROVE` on this team with probability $`0.20`$ and a Loyalist votes `APPROVE` with probability $`0.80`$."*

At a table populated by heterogeneous agents—rule bots, LLMs, evolving genomes, or humans—that naive single-hypothesis filter fails for **two opposite reasons**:
1. **The Erratic / Confused Player ($`L_0`$)**: What if Seat 3 is just noisy, exploring, or confused? Under a rigid strategic filter, three random coin-flip votes can drive $`P(\text{Seat 3} = \text{Spy}) \to 0.99`$, hallucinating a mastermind conspiracy out of pure noise!
2. **The Crowd-Blender / Consensus Follower ($`L_1`$)**: What if Seat 2 (a clever Spy, or an uninformed villager following the room) simply votes whichever way looks normal from the **public** record? As we saw in Chapter 1's Failure Mode 3, equating *"Seat 2 voted with the public consensus"* with *"Seat 2 is Good"* makes an agent hopelessly gullible toward camouflaged adversaries!

### The Three-Hypothesis Behavioral Mixture ($`L_0 / L_1 / L_2`$)

Inspired by Camerer, Ho, and Chong's (2004) **Cognitive Hierarchy** theory in behavioral game theory, `HeterogeneousBeliefTracker` refuses to assume every opponent acts from one fixed playbook. Instead, **each belief space** maintains an online per-actor probability vector $`w_j = (w_{j,0}, w_{j,1}, w_{j,2}) \in \Delta^2`$ (initialized by default from `mixture_prior = (1.0, 1.0, 1.0)` $`\implies (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})`$) over **three distinct behavioral hypotheses** for Actor $`j`$:

| Mixture Component | Cognitive Level | Plain-English Hypothesis ("How is Actor $`j`$ choosing moves?") | Proper Unscaled World Likelihood $`L_k(a \mid \omega)`$ |
| :--- | :---: | :--- | :--- |
| **Uniform Noise** | **$`L_0`$** | *"Actor $`j`$ is picking uniformly at random (or exploring blindly) among the legal moves $`A_{\text{legal}}`$."* | $`L_0(a \mid \omega) = \dfrac{1}{\lvert A_{\text{legal}}\rvert}`$ |
| **Public-Consensus Imitation** | **$`L_1`$** | *"Actor $`j`$ is blending into the crowd—acting on what the **public** record alone makes normal."* | $`L_1(a \mid \omega) = \max\bigl(\epsilon, \; \bar{L}_{\text{pub}}(\omega_j)\bigr)`$ *(computed **strictly from `public_space`**, never `focal_space`!)* |
| **Private-Info Strategic** | **$`L_2`$** | *"Actor $`j`$ is acting purposefully on private secrets and role-specific incentives."* | $`L_2(a \mid \omega) = \max\bigl(\epsilon, \; p_{\text{strat}}(a \mid \omega)\bigr)`$ *(flat per-label or **world-conditioned**!)* |

Think about how naturally this 3-way mixture behaves over the course of a match:
- If **Seat 3** plays erratically against every strategic pattern, $`L_0`$ predicts Seat 3's moves better than $`L_1`$ or $`L_2`$, so $`w_{\text{Seat 3}, 0}`$ climbs toward $`1`$—**automatically muting Seat 3's noisy votes** instead of hallucinating wild posteriors!
- If **Seat 1** rubber-stamps obvious public consensus moves, $`L_1`$ explains Seat 1 just as well as $`L_2`$, preventing the tracker from giving free "Good" halos to passive crowd-followers.
- If **Seat 0** makes sharp, asymmetric moves that keep aligning with hidden ground truth, $`w_{\text{Seat 0}, 2}`$ climbs—**amplifying** what observers learn from Seat 0's future votes (which is also why an undercover Merlin must occasionally camouflage!).

---

### 2.3.1 World-Conditioned Action Likelihoods & Retroactive Joint-World Inference

Look closely at the third row of the table above: we wrote $`p_{\text{strat}}(a \mid \omega)`$ as a function of the **entire joint world $`\omega`$**, not merely Actor $`j`$'s own label $`\omega_j`$. Let's pause to appreciate why that single generalization is one of the most important modeling upgrades in CounterArc.

#### Why Flat Per-Label Likelihoods Go Blind on Round 1

Suppose it is **Round 1** of *Avalon*. Zero quests have run. Seat 1 proposes team $`S = \{\text{Seat 1}, \text{Seat 3}\}`$, and **Seat 0 votes `REJECT`**.
Ask yourself: *"How likely is Merlin to vote `REJECT` on $`\{\text{Seat 1}, \text{Seat 3}\}`$?"*

If you try to write down a **flat** single-entity dictionary `{"Merlin": ???, "Servant": 0.45, "Assassin": 0.40, "Minion": 0.40}`, **you get stuck immediately!** Merlin does not reject teams at one fixed rate—Merlin rejects **tainted** teams (teams containing at least one Spy) at a very high rate ($`p \approx 0.90`$), and rejects **clean** teams (zero Spies) at a very low rate ($`p \approx 0.22`$)! Without conditioning on *who else is sitting on team $`S`$ in world $`\omega`$*, a flat likelihood table averages those two cases together ($`\approx 0.50`$) and treats Merlin's Round-1 vote as completely uninformative!

#### How `ActionLikelihoodOp` Conditions on Joint Worlds

CounterArc expresses this joint-world coupling cleanly with three optional fields on **`ActionLikelihoodOp`** (`core/epistemic_ir.py`):
- **`condition_entities`** ($`E_{\text{cond}}`$): Whose hidden labels affect the meaning of this action? (Here, the proposed team `("seat_1", "seat_3")`).
- **`condition_labels`** ($`L_{\text{cond}}`$): Which hidden labels on those entities trigger the conditioning count? (Here, `("Assassin", "Minion")`).
- **`conditioned_label_likelihoods`** ($`M[k, \ell]`$): A 2D lookup table mapping `(count k of condition_labels on condition_entities) -> {actor_label: likelihood}`:

```python
# World-Conditioned ActionLikelihoodOp: Seat 0 rejects proposed team (seat_1, seat_3)
ActionLikelihoodOp(
    actor_id="seat_0",
    action="reject",
    legal_actions=("approve", "reject"),
    condition_entities=("seat_1", "seat_3"),
    condition_labels=("Assassin", "Minion"),
    conditioned_label_likelihoods={
        # k = 0 Spies on (seat_1, seat_3): clean team! Merlin rarely rejects; Spies reject to stall
        0: {"Merlin": 0.22, "Servant": 0.42, "Assassin": 0.68, "Minion": 0.68},
        # k >= 1 Spy on (seat_1, seat_3): tainted team! Merlin rejects strongly!
        1: {"Merlin": 0.90, "Servant": 0.42, "Assassin": 0.28, "Minion": 0.28},
    },
    approval=False,
    exposure_labels=("Merlin",),
)
```

Inside `HeterogeneousBeliefTracker._conditioned_lookup` and `_public_conditioned_by_label`:

1. **Exact Per-World Lookup for $`L_2`$ (`_conditioned_lookup`)**: Across all $`W`$ worlds in parallel, NumPy counts how many entities in $`E_{\text{cond}}`$ carry a label in $`L_{\text{cond}}`$ (clamped to $`k_{\max} = \max_k M`$) and indexes directly into $`M`$:

   $$
   c(\omega) = \text{clip}\!\left(\sum_{e \in E_{\text{cond}}} \mathbb{I}[\omega_e \in L_{\text{cond}}], \; 0, \; k_{\max}\right), \qquad L_2(a \mid \omega) = \max\bigl(\epsilon, \; M[c(\omega), \omega_j]\bigr).
   $$

2. **Zero-Leak Public Marginalization for $`L_1`$ (`_public_conditioned_by_label`)**: How should we define the crowd-blending component $`L_1`$ when $`M`$ depends on $`c(\omega)`$? Notice the trap: if we marginalized $`M[c(\omega), \ell]`$ using `focal_space` probabilities, Seat 0's private Night-0 secret would leak into $`L_1`$! Instead, Core marginalizes $`M[c(\omega), \ell]`$ **strictly over `self.public_space` world probabilities** $`p^{\text{pub}}_\omega`$:

   $$
   \bar{L}_{\text{pub}}[\ell] = \max\!\left(\epsilon, \; \frac{\sum_{\omega : \omega_j = \ell} p^{\text{pub}}_\omega \, M[c(\omega), \ell]}{\sum_{\omega : \omega_j = \ell} p^{\text{pub}}_\omega}\right)
   $$

   (falling back to $`\max(\epsilon, \text{mean}_k M[k, \ell])`$ if label $`\ell`$ has zero public support).

> [!TIP]
> **Aha! Moment — How One World-Conditioned Vote Creates *Both* Round-1 Adversary Gaze *and* Retroactive Public Memory**
> Watch the two extraordinary phenomena that emerge automatically from that 10-line conditioned table—with zero game-specific `if` statements in `runtime/`:
>
> 1. **Immediate Round-1 Adversary Exposure (`projected:informed_evil` vs. `public_space`)**:
>    Suppose `seat_3` actually *is* a Spy.
>    - In **`public_space`**, nobody knows whether `{seat_1, seat_3}` is clean ($`k=0`$) or tainted ($`k=1`$). Both kinds of worlds still exist, so `seat_0`'s `REJECT` vote barely nudges `P_pub(seat_0 = Merlin)`!
>    - In **`projected:informed_evil`** (the Spies' shared belief space!), **every surviving world already has `seat_3 = Spy` ($`c(\omega) \ge 1`$)!** In $`100\%`$ of the Spies' worlds, `seat_0` just rejected a known tainted team ($`M[1, \text{Merlin}] = 0.90`$ vs. $`M[1, \text{Servant}] = 0.42`$). `P_evil(seat_0 = Merlin)` spikes **immediately on Round 1**—allowing Merlin's planner (Chapter 3) to *feel* the Assassin's suspicion even while the neutral public is still completely in the dark!
>
> 2. **Retroactive Inference ("Delayed Lightbulb Moments") in `public_space`**:
>    Even inside `public_space`, `seat_0`'s Round-1 `REJECT` quietly planted a joint correlation in `log_weights`: worlds where **(`seat_0 = Merlin` AND `seat_3 = Spy`)** got multiplied by $`0.90`$, while worlds where **(`seat_0 = Merlin` AND `{seat_1, seat_3}` clean)** got multiplied by $`0.22`$.
>    Two rounds later, suppose `seat_3` goes on Quest 2, the quest fails, and a hard `SubsetConstraintOp` proves **`seat_3` is a Spy**! The moment the clean-`seat_3` worlds are pruned to $`0`$, the remaining joint mass renormalizes—and **`P_pub(seat_0 = Merlin)` jumps retroactively** from a vote `seat_0` cast two rounds earlier, just like a human detective suddenly saying: *"Wait—Seat 0 tried to warn us about Seat 3 back on Round 1!"*

---

### 2.3.2 Quantal-Response Behavioral Likelihood Synthesis (`QuantalLikelihoodSynthesizer`)

Where do action likelihood numbers come from when a game has continuous payoffs (such as chip EV in *Leduc Hold'em* or supply-center utilities in *Welfare Diplomacy*) rather than hand-written role probabilities?

Layer 1 provides a domain-general **Quantal Best Response (QBR)** engine in [`core/qbr.py`](../../src/counterarc/core/qbr.py), **`QuantalLikelihoodSynthesizer`** (grounded in McKelvey & Palfrey's 1995 Quantal Response Equilibrium). Instead of assuming opponents play the single highest-EV move $`100\%`$ of the time (which crashes Bayes' rule the first time someone makes a $`0.01`$-BB suboptimal bet), a logit quantal-response actor with rationality precision $`\lambda \ge 0`$ (default `precision = 3.0`) chooses moves smoothly in proportion to $`\exp(\lambda \, u(a, \ell))`$, stabilized by subtracting peak utility $`u^{\ast}_\ell = \max_{a' \in A_{\text{legal}}} u(a', \ell)`$ and clamping at `floor` $`\epsilon = 10^{-3}`$:

$$
p_{\text{QBR}}(a \mid \ell) = \frac{\max\!\bigl(\epsilon, \; \exp(\lambda (u(a, \ell) - u^{\ast}_\ell)) / Z_\ell\bigr)}{\sum_{a' \in A_{\text{legal}}} \max\!\bigl(\epsilon, \; \exp(\lambda (u(a', \ell) - u^{\ast}_\ell)) / Z_\ell\bigr)}, \qquad Z_\ell = \sum_{a'' \in A_{\text{legal}}} \exp\bigl(\lambda (u(a'', \ell) - u^{\ast}_\ell)\bigr).
$$

- When $`\lambda \to 0`$, every label plays uniformly ($`1 / |A_{\text{legal}}|`$).
- As $`\lambda`$ increases, higher-payoff actions dominate while every legal action retains probability at least $`\sim \epsilon`$, ready to drop straight into `ActionLikelihoodOp.strategic_label_likelihoods`.

---

### 2.3.3 Incoming Opponent Commitment Breaches, Cross-Channel Hypocrisy, and Active Turn State (`WorldMemoryAdapter`)

Bare actions tell you *what* a player did; comparing an action (or private whisper) against **what that player explicitly promised earlier** tells you **whether they are acting in bad faith**.

Inside [`runtime/memory/adapter.py`](../../src/counterarc/runtime/memory/adapter.py), each seat's private **`WorldMemoryAdapter`** continuously audits every non-focal player for **two kinds of behavioral contradiction**, while also keeping active per-round secrets cleanly separated from historical dialogue:

#### 1. Indexing Spoken & Structured Commitments (`CommitmentParser`)
Whenever a visible `ObservationEvent` arrives carrying prose `utterance_text` or a `CommitmentObservedOp`, `CommitmentParser.extract` (alongside its `extract_stances` wrapper over Layer 1's negation-aware `extract_relational_stances` parser from Chapter 1.3.5) extracts deterministic `CommitmentRecord` rows (`predicate`, `polarity`, `target_ids`, `step`) and indexes them in `_active_commitments[(actor_id, channel_scope)]`.

#### 2. Catching Broken Promises (`kind="commitment_breach"`)
Whenever a later `ActionLikelihoodOp` from another seat carries typed `commitment_effects` (for instance, voting `APPROVE` on a team containing `seat_3`, or marching an army into a demilitarized province), `WorldMemoryAdapter._check_action_effects` invokes `canonarc.tom.ContradictionDetector(self.timeline, require_same_predicate=True).detect_commitment_breaches(...)`:
- If the actor reversed polarity (`affirm` $`\leftrightarrow`$ `deny`, or `include` $`\leftrightarrow`$ `exclude`) on the same predicate and target **with zero intervening justifying episodes** in that actor's POV, `WorldMemoryAdapter` retires the broken pledge and emits an **`OpponentBreachEvent(kind="commitment_breach")`**.
- *Why check for intervening justifying episodes?* Changing your mind *after* new public evidence proves your ally was a saboteur is rational updating, **not** treachery! Breaking your word when *nothing* new happened in between is a genuine breach.

#### 3. Catching Two-Faced Cross-Channel Hypocrisy (`kind="facade_reversal"`)

> **Tabletop Example (The Two-Faced Diplomat)**
> In Spring 1901 of *Welfare Diplomacy*, **France** opens a private bilateral press room `press:FRANCE-GERMANY` (`scope="group"`, visible only to France and Germany) and pledges: *"I will support Germany along Burgundy."*
> Two minutes later, at the open 4-power `summit` (`scope="public"`), France announces to everyone: *"We must oppose Germany and reject German expansion!"*
>
> To Italy or Austria (who only heard the public summit), France just gave a normal speech. **To Germany (whose `WorldMemoryAdapter` holds *both* the private `group` room and the `public` summit!)**, France was just caught speaking out of both sides of its mouth!

Whenever an opponent utters opposite polarities on the same `(predicate, target_ids)` across *different* channel scopes (`group` vs. `public`, or two different `group` channels), `_detect_cross_channel_reversals` calls `ContradictionDetector.detect_facade_reversals(...)`, retires the earlier commitment, and emits **`OpponentBreachEvent(kind="facade_reversal")`**.

`CounterArcAgent.observe` forwards **both** `commitment_breach` and `facade_reversal` events immediately to `tracker.record_breach(actor_id)`—incrementing per-space breach ledgers so `likelihood_modulator.py` sharpens $`L_2`$ scrutiny on that actor's moves *and* `apply_relational_claim` (Section 2.4) discounts their future speeches!

#### 4. Preventing Stale Secret Clutter (`supersedes_kind` in `format_episodes`)
What happens in a multi-round signaling game like *Decrypto*, where Round 1 deals private code `3-1-4`, Round 2 deals `2-4-1`, and Round 3 deals `1-3-2`? In a naive chronological log, all three `"secret_code"` lines sit in the prompt history, tempting an LLM to accidentally encode Round 2's old digits on Round 3!

Whenever an `ObservationEvent` sets **`supersedes_kind`** (e.g., `supersedes_kind="secret_code"`), `WorldMemoryAdapter` tags the episode metadata, and `format_episodes()` promotes **only the single latest episode** of each superseded kind into a dedicated header while keeping older historical rounds out of the active secret slot:

```text
Recent canonarc timeline:
Active turn state (latest superseding observations):
- step 14 [secret_code] Round 3 private code for Encryptor: (1, 3, 2)
- step 0  [team_codebook] Group keywords: 1=ANCHOR, 2=GLACIER, 3=VIOLIN, 4=COMET
- step 6  [clue_revealed] Round 1 clues ('harbor', 'iceberg', 'cello') -> code (3, 1, 4)
- step 12 [clue_revealed] Round 2 clues ('frost', 'orbit', 'bow') -> code (2, 4, 1)
```

---

### 2.3.4 Core Modulation Invariants, Scale-Invariant Surprisal, and `likelihood_modulator.py`

How can CounterArc allow an evolutionary optimizer (Chapters 5 & 7) to improve *how* an agent tempers noisy vs. surprising behavioral clues **without** letting mutated code break Bayes' rule, divide by zero, or leak focal secrets into `public_space`?

By splitting responsibilities cleanly across the **Core / Genome seam**: Layer 2 (`HeterogeneousBeliefTracker`) owns probability normalization, scope isolation, and 36-feature telemetry extraction, while the sandboxed genome slot **`likelihood_modulator.py`** (`runtime/schema.py`) returns **five bounded numerical knobs** clamped by Core.

#### Three Hard Core Modulation Invariants
1. **Forced-Action Skipping (`_should_skip_update`)**: Whenever an actor had only one legal choice (`len(legal_actions) == 1` and `not force_likelihood_update`), Core skips the likelihood update automatically. Being forced to click `"pass"` when `"pass"` is the only legal button reveals zero information!
2. **Strict Likelihood Floor ($`\epsilon = 10^{-3}`$) & Purely Public $`L_1`$ Synthesis**: Soft behavioral components are floored at $`\epsilon = 10^{-3}`$ so one unexpected vote can never assign $`P(\omega) = 0`$ (only hard `SubsetConstraintOp`s may eliminate worlds!). When an op supplies only one flat likelihood map (or identical `public` and `strategic` maps), Core synthesizes a distinct $`L_1`$ strictly from `self.public_space` via $`L_1(\omega) = 0.5\,\bar{\ell}_{\text{pub}} + 0.5\,L_2(\omega)`$.
3. **Scale-Invariant Prior-Predictive Observation Surprisal (36 Per-Space Telemetry Features)**:
   Before calling `modulate_observation(payload)` on a given space (`public`, `focal`, or `group`), Core builds a 36-key dictionary from that space's *own* isolated `_ActionHistoryLedger` and marginals.
   - *Why Turn-1 Empirical Surprise Used to Be Blind*: Early table-frequency metrics measured surprise as $`\frac{1}{|A_{\text{legal}}|} - \text{table\_action\_share}`$. On Turn 1 (`table_total == 0`), there is no table history yet, so empirical surprise was identically $`0.0`$—even if an opponent made a jaw-droppingly weird Round-1 bluff!
   - *How Scale-Invariant Prior-Predictive Surprisal Fixes Turn 1*: Core computes the actor's expected action likelihood under the space's current marginal prior, $`\bar{\ell}_{\text{prior}} = \sum_\ell P(\omega_j = \ell) L(a \mid \ell)`$, and divides by the peak label likelihood $`\ell_{\max} = \max_\ell L(a \mid \ell)`$ to obtain:

     $$
     \text{prior\_plausibility} = \text{clamp}\!\left(\frac{\bar{\ell}_{\text{prior}}}{\ell_{\max}}, \; 0, \; 1\right), \qquad \text{prior\_surprise} = 1 - \text{prior\_plausibility} \in [0, 1].
     $$

     Notice that multiplying every likelihood in $`L(a \mid \ell)`$ by $`10`$ (or $`0.1`$) cancels out completely in $`\bar{\ell}_{\text{prior}} / \ell_{\max}`$ (**scale invariance!**). As match history accumulates ($`t_{\text{rel}} = \text{saturate}(\text{table\_total}, 6.0) \in [0, 1]`$), Core smoothly blends prior surprise with empirical table rarity (alongside `actor_frequency_excess` $`= \text{actor\_action\_share} - \text{expected\_rate}`$):

     $$
     \text{table\_surprise} = \text{clamp}\!\Bigl((1 - 0.5\,t_{\text{rel}})\cdot \text{prior\_surprise} + (0.5\,t_{\text{rel}})\cdot \bigl(\tfrac{1}{|A_{\text{legal}}|} - \text{table\_action\_share}\bigr), \; -1, \; 1\Bigr).
     $$

#### Inside the `GEN0` Seed of `likelihood_modulator.py` and Its Five Bounded Controls

Let's look at the actual `GEN0` Python slot in [`runtime/schema.py`](../../src/counterarc/runtime/schema.py) so you can see how concise and readable an evolvable cognitive heuristic is:

```python
# Actual GEN0 seed of genome slot "likelihood_modulator.py" (PARAMS dict omitted for brevity)
def modulate_observation(payload):
    # Already 100% logically pinned in this space? Skip unnecessary sharpening.
    if payload["is_actor_pinned"]:
        return {"evidence_sharpness": 0.0, "strategic_bias": 1.0, "noise_blend": 0.0}

    rel   = payload["actor_reliability"]
    t_rel = payload["table_reliability"]
    diag  = clamp(max(payload["likelihood_spread"], payload["likelihood_tv_from_uniform"]), 0.0, 1.0)
    surprise = payload["table_surprise"] * t_rel
    habit    = max(0.0, payload["consensus_excess"]) * rel
    echo     = PARAMS["echo_penalty"] if (payload["is_repeat_actor"] or payload["is_repeat_table"]) else 0.0
    breach_boost = (
        PARAMS["breach_boost_flag"]
        if payload["broke_recent_commitment"]
        else PARAMS["breach_boost_rate"] * payload["actor_breach_rate"]
    )

    sharpness = clamp(PARAMS["sharp_base"] + PARAMS["sharp_diag"] * diag
                      + PARAMS["sharp_surprise"] * surprise + breach_boost
                      - PARAMS["sharp_habit"] * habit - echo, 0.25, 4.0)
    bias  = clamp(PARAMS["bias_base"] + PARAMS["bias_surprise"] * surprise
                  + PARAMS["bias_breach"] * breach_boost - PARAMS["bias_habit"] * habit, 0.25, 4.0)
    noise = clamp(PARAMS["noise_rel"] * (1.0 - rel) + PARAMS["noise_diag"] * (1.0 - diag)
                  + PARAMS["noise_echo"] * echo, 0.0, 0.95)
    return {
        "evidence_sharpness": sharpness,
        "strategic_bias": bias,
        "noise_blend": noise,
        "mixture_decay": clamp(PARAMS["decay_breach"] * breach_boost, 0.0, 0.50),
    }
```

Whatever dictionary `modulate_observation` returns, Core validates and clamps **five bounded controls** (and records up to 64 focal modulation payloads in `tracker.modulation_records` for zero-LLM offline replay in Chapter 7):

| Control Key | Core Clamp Bounds & Default | Plain-English Effect on the Step Update |
| :--- | :---: | :--- |
| **`evidence_sharpness` ($`\gamma`$)** | $`[0.0, 4.0]`$, default $`1.0`$ | Power-tempering exponent $`L(a \mid \omega)^\gamma`$: $`\gamma > 1`$ sharpens diagnostic surprises; $`\gamma < 1`$ dampens repetitive habits. |
| **`strategic_bias` ($`\tau`$)** | $`[0.25, 4.0]`$, default $`1.0`$ | Tilts the actor's $`L_2`$ strategic weight ($`\tau w_{j,2}`$) relative to $`L_0`$ and $`L_1`$ for this step. |
| **`noise_blend` ($`\eta`$)** | $`[0.0, 0.95]`$, default $`0.0`$ | Mixes $`(1 - \eta) L_{\text{raw}} + \eta L_0`$ toward uniform random noise when sample reliability or diagnosticity is tiny. |
| **`mixture_decay` ($`\delta`$)** | $`[0.0, 0.50]`$, default $`0.0`$ | Pulls $`w_j`$ back toward the uniform prior $`w^{(0)}`$ before updating—crucial when a formerly "polite consensus" player suddenly betrays a commitment! |
| **`label_multipliers` ($`\{m_\ell\}`$)** | $`[0.10, 10.0]`$, default $`\{\}`$ | Optional per-label tilt on $`L_2`$, **mean-normalized by Core** over supported worlds ($`\tilde{L}_2(\omega) = \max(\epsilon, L_2(\omega)m_{\omega_j}\cdot \bar{L}_2 / \overline{L_2 m})`$) so a slot cannot inflate $`L_2`$'s overall scale against $`L_0`$ and $`L_1`$. |

---

### 2.3.5 Tempered World Update, Online Model Averaging ($`w_j`$), and Full 3-Seat Walkthrough

Let's put the five equations of one `ActionObservation` update together in exact execution order inside a belief space:

1. **Prior Pull on Actor Mixture Weights (`_prior_weights`)**:

   $$
   \bar{w}_{j,k} = (1 - \delta) w_{j,k} + \delta w^{(0)}_k \qquad (k \in \{0, 1, 2\}).
   $$

2. **Online Bayesian Model Averaging of Actor Profile $`w_j`$ Against the *Pre-Update* Prior $`P(\omega)`$**:
   Using the **unscaled** raw components $`(L_0, L_1, L_2)`$:

   $$
   E_k(a) = \sum_{\omega \in \Omega} P(\omega) \, L_k(a \mid \omega), \qquad w'_{j,k} = \frac{\bar{w}_{j,k} \, E_k(a)}{\sum_{m=0}^{2} \bar{w}_{j,m} \, E_m(a)}.
   $$

3. **Tempered Step Likelihood & Log-Space World Posterior Update (`_tempered_mixture`)**:
   Tilting $`\bar{w}_j`$ by `strategic_bias` $`\tau`$ gives $`(\tilde{w}_{j,0}, \tilde{w}_{j,1}, \tilde{w}_{j,2}) = \frac{(\bar{w}_{j,0}, \; \bar{w}_{j,1}, \; \tau \bar{w}_{j,2})}{\bar{w}_{j,0} + \bar{w}_{j,1} + \tau \bar{w}_{j,2}}`$, yielding:

   $$
   L_{\text{raw}}(a \mid \omega) = \tilde{w}_{j,0} L_0(a \mid \omega) + \tilde{w}_{j,1} L_1(a \mid \omega) + \tilde{w}_{j,2} \tilde{L}_2(a \mid \omega),
   $$

   $$
   L(a \mid \omega) = \max\!\Bigl(\epsilon, \; (1 - \eta)\,L_{\text{raw}}(a \mid \omega) + \eta\,L_0(a \mid \omega)\Bigr)^{\gamma}, \qquad \log P'(\omega) = \log P(\omega) + \log \max\bigl(\epsilon, L(a \mid \omega)\bigr) - \log Z.
   $$

```mermaid
flowchart LR
    Mem["WorldMemoryAdapter\n(Breach & Facade-Reversal\nContradictionDetector)"] -->|"record_breach(actor)"| Led["_ActionHistoryLedger\n(Per-Space Isolated Counts\n& Breach Rates)"]
    Op["ActionLikelihoodOp\n(Flat or World-Conditioned)"] --> Pay["36-Feature Telemetry\n(Scale-Invariant Prior\n& Table Surprisal)"]
    Led --> Pay
    Pay --> Slot["likelihood_modulator.py\n(Clamped γ, τ, η, δ, m_ℓ)"]
    Op --> Raw["Unscaled (L_0, L_1, L_2)\n(L_1 Strictly from public_space)"]
    Raw --> BMA["Prior-Evaluated BMA\nUpdates Actor Profile w_j"]
    Raw --> Temp["Tempered World Likelihood L(a|ω)\nUpdates log P(ω) -> log P'(ω)"]
    Slot --> BMA
    Slot --> Temp
```

> [!WARNING]
> **Subtlety — Why Must Model Evidence $`E_k(a)`$ Be Scored on the *Prior* $`P(\omega)`$ Before Updating to $`P'(\omega)`$?**
> Look closely at `HeterogeneousBeliefTracker.observe()`: it snapshots `prior_focal = self.focal_space.copy()` *before* applying `focal_likelihoods`, and passes `prior_focal` into `_update_actor_state_from_space`. Why?
>
> In sequential Bayesian model comparison, each hypothesis $`L_k`$ must be graded on how well it **predicted** the new action $`a`$ *out-of-sample*. If you updated world probabilities $`P \to P'`$ using $`a`$ **first** and then evaluated $`E_k(a)`$ on $`P'`$, you would be **double-counting the same action $`a`$**—shifting probability onto worlds favored by $`L_2`$ and then congratulating $`L_2`$ because those worlds now have high probability! Scoring $`E_k(a)`$ strictly on the pre-update prior $`P(\omega)`$ eliminates confirmation bias by construction.

#### Worked Numerical Walkthrough: Hand-Tracing 3 Worlds Across `public_space` and `focal_space`

Let's verify every single number by hand on a 3-seat miniature game (`S0`, `S1`, `S2`) with **two Loyalists (`G`) and one Saboteur (`E`)**—so there are only $`|\Omega| = 3`$ possible worlds:
- $`\omega_0 = (\text{E}, \text{G}, \text{G})`$ — `S0` is the Saboteur,
- $`\omega_1 = (\text{G}, \text{E}, \text{G})`$ — `S1` is the Saboteur,
- $`\omega_2 = (\text{G}, \text{G}, \text{E})`$ — `S2` is the Saboteur.

**Step 0 — Initialization for Focal Agent `S0` (who privately knows `S0 = G`, but has NO night vision)**:
- **Public Space ($`P_{\text{pub}}`$)**: All 3 deals equally likely $`\implies (\frac{1}{3}, \frac{1}{3}, \frac{1}{3}) \approx \mathbf{(0.333, \; 0.333, \; 0.333)}`$.
- **Focal Space ($`P_{\text{foc}}^{(\text{S0})}`$)**: Pins $`\omega_{\text{S0}} = \text{G}`$ (pruning $`\omega_0`$) $`\implies \mathbf{(0.000, \; 0.500, \; 0.500)}`$.

**Step 1 — Soft Behavioral Clue (`S1` Casts an Unexpected `reject` Vote under Neutral Tempering $`\gamma = 1, \tau = 1, \eta = 0, \delta = 0`$)**:
Suppose legal moves are `{approve, reject}` ($`L_0 = 0.50`$), public consensus strongly expects `approve` ($`L_1(\text{reject} \mid \text{G}) = L_1(\text{reject} \mid \text{E}) = 0.10`$), while informed strategic play gives $`L_2(\text{reject} \mid \text{G}) = 0.10`$ and $`L_2(\text{reject} \mid \text{E}) = 0.80`$. Initially `S1`'s behavioral weights are $`w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})`$.

1. *Updating `S1`'s behavioral profile $`w_{\text{S1}}`$ against `S0`'s pre-update focal prior $`(0, 0.5, 0.5)`$*:
   - $`E_0(\text{reject}) = 0.50`$,
   - $`E_1(\text{reject}) = 0.10`$ *(consensus imitation hates this move!)*,
   - $`E_2(\text{reject}) = 0.5(0.80) + 0.5(0.10) = 0.45`$.
   - Total evidence $`= 0.50 + 0.10 + 0.45 = 1.05 \implies w'_{\text{S1}} = (\frac{0.50}{1.05}, \frac{0.10}{1.05}, \frac{0.45}{1.05}) \approx \mathbf{(0.476, \; 0.095, \; 0.429)}`$. Notice how one anti-consensus vote slashed the "crowd-follower" hypothesis $`w_{\text{S1}, 1}`$ from $`33.3\%`$ down to $`9.5\%`$!
2. *Updating world probabilities using pre-update $`w_{\text{S1}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})`$*:
   - In world $`\omega_1`$ (`S1 = E`): $`L(\text{reject} \mid \omega_1) = \frac{1}{3}(0.50 + 0.10 + 0.80) = \frac{1.40}{3} \approx 0.467`$.
   - In worlds $`\omega_0, \omega_2`$ (`S1 = G`): $`L(\text{reject} \mid \omega) = \frac{1}{3}(0.50 + 0.10 + 0.10) = \frac{0.70}{3} \approx 0.233`$ *(exact $`2:1`$ likelihood ratio!)*.
   - **Focal Space**: $`P'_{\text{foc}} \propto (0, \; 0.5 \times 0.467, \; 0.5 \times 0.233) \implies \mathbf{(0.000, \; 0.667, \; 0.333)}`$.
   - **Public Space**: $`P'_{\text{pub}} \propto (\frac{1}{3} \times 0.233, \; \frac{1}{3} \times 0.467, \; \frac{1}{3} \times 0.233) \implies \mathbf{(0.250, \; 0.500, \; 0.250)}`$.

**Step 2 — Hard `SubsetConstraintOp` (Mission Team `{S0, S2}` Reveals $`1`$ Sabotage Card!)**:
World $`\omega_1 = (\text{G}, \text{E}, \text{G})`$ has **zero** Saboteurs on `{S0, S2}`—violating `min_count = 1`! Even though `S1` looked suspicious on Step 1 ($`66.7\%`$), hard logic kills $`\omega_1`$ instantly in *both* spaces:
- **Public Space**: $`P''_{\text{pub}} = \mathbf{(0.500, \; 0.000, \; 0.500)}`$ *(the public knows `S1` is innocent, and splits suspicion $`50/50`$ between `S0` and `S2`!)*.
- **Focal Space**: $`P''_{\text{foc}} = \mathbf{(0.000, \; 0.000, \; 1.000)}`$ *(`S0` now knows with $`100\%`$ mathematical certainty that `S2` is the Saboteur—**and** sees from $`P''_{\text{pub}}`$ that the neutral spectator still views `S0` as a $`50\%`$ suspect, meaning `S0` must persuade `S1` carefully in Chapter 4 rather than assuming `S1` already trusts `S0`!)*.

![Online L0/L1/L2 Behavioral Simplex Filtering and Dual-Space Epistemic Divergence](figures/ch02_behavioral_simplex.svg)

*Reading Figure 2.1*: Panel **(a)** traces how online Bayesian model averaging migrates an opponent's behavioral mixture $`w_j \in \Delta^2`$ away from the $`(\frac{1}{3}, \frac{1}{3}, \frac{1}{3})`$ centroid toward strategic $`L_2`$ (blue, sharpening informative moves), consensus $`L_1`$ (teal, discounting crowd-echoing), or erratic $`L_0`$ (amber, muting random noise). Panel **(b)** plots `S0`'s focal posterior $`P_{\text{foc}}^{(\text{S0})}(\text{S2}=\text{Evil})`$ against the public spectator posterior $`P_{\text{pub}}(\text{S2}=\text{Evil})`$ across Steps 0–2 above—highlighting the shaded **$`0.50`$ Exposure / Persuasion Gap** that only a dual-space mind can see.

---

## 2.4 Speech-to-Belief Updating: Credibility-Weighted & Echo-Discounted `RelationalClaimOp`

### Four Traps When Turning Natural-Language Talk Into Probabilities

Votes and bets carry real game costs; talk is often free ("cheap talk"). If we want agents to update their beliefs when players **accuse** or **vouch for** one another in discussion (`RelationalClaimOp`, enabled by default and ablatable via `--disable-claim-updates`), we must avoid **four classic failure modes**:

1. **Believing Every Accusation at Face Value**: Who is speaking matters just as much as who is accused! An informed ally (Merlin) accusing `seat_3` is positive evidence that `seat_3` is a Spy; a Spy accusing `seat_3` is often *deflection* onto an innocent villager; and an uninformed Servant accusing `seat_3` has zero secret knowledge beyond the public table!
2. **The Loudmouth & Bandwagon Echo Trap**:
   > **Tabletop Example (The Four-Turn Filibuster)**
   > Suppose `seat_2` says `"I distrust seat_0!"` on Round 1, repeats `"I distrust seat_0!"` twice more, and `seat_4` chimes in `"Yeah, I distrust seat_0 too!"` Neither speaker presented a shred of new evidence. A naive Bayes filter multiplying a $`1.5\times`$ likelihood ratio four times in a row boosts odds by $`1.5^4 = \mathbf{5.06\times}`$—letting coordinated liars manufacture certainty out of hot air!
3. **Rewarding Known Liars**: If `seat_2` already broke two explicit commitments (`r_breach = 0.67`), `seat_2`'s verbal accusations should carry dramatically less weight than an honest player's.
4. **Over-Updating on Old News**: Once `public_space` already knows `seat_3` is $`95\%`$ likely to be a Spy after two failed missions, shouting *"Seat 3 is a Spy!"* is repeating the obvious—it should neither pile on fake extra certainty nor falsely expose an innocent speaker as psychic!

---

### How `apply_relational_claim` Solves All Four Traps Simultaneously

Let's trace `HeterogeneousBeliefTracker.apply_relational_claim` (`runtime/tom/tracker.py`) step by step:

#### Step 1: Joint Speaker $`\times`$ Target Likelihoods Anchored Strictly to `public_space`
Given a **`RelationalClaimOp`** where `speaker_id` makes a claim (`accuse`, `vouch`, `include`, `exclude`) about `target_id` regarding `target_labels` $`L_{\text{target}}`$, the plugin supplies:
- `informed_likelihoods` (or `online_informed_likelihoods` during live listener updates): pairs $`(p^+_s, p^-_s)`$ for each informed speaker role $`s \in I`$, giving the likelihood of making this claim when `target_id` **does** ($`m(\omega) = 1`$) vs. **does not** ($`m(\omega) = 0`$) hold a label in $`L_{\text{target}}`$.
- `uninformed_speaker_labels` ($`U`$): roles with **no private vision** of `target_id` (e.g., `("Servant",)`).

For any world $`\omega \in \Omega`$ with speaker label $`s = \omega_{\text{speaker}}`$ and target indicator $`m(\omega) = \mathbb{I}[\omega_{\text{target}} \in L_{\text{target}}]`$:
- **If the speaker is informed ($`s \in I`$)**:

  ```math
  L_{\text{raw}}(\omega) = \begin{cases} \max(\epsilon, p^+_s) & \text{if } m(\omega) = 1, \\ \max(\epsilon, p^-_s) & \text{if } m(\omega) = 0. \end{cases}
  ```

- **If the speaker is uninformed ($`s \in U`$)**: Because an uninformed speaker *cannot tell* $`m(\omega) = 1`$ apart from $`m(\omega) = 0`$, their likelihood must be **identical** across $`m = 1`$ and $`m = 0`$ (so uninformed cheap talk never hallucinates private evidence!). Core anchors that baseline strictly to the **public** target probability $`p_{\text{pub}} = P_{\text{pub}}(\omega_{\text{target}} \in L_{\text{target}})`$ over truth-aligned informed pairs $`I_+ = \{j \in I : p^+_j > p^-_j\}`$ (or $`I`$ if $`I_+`$ is empty):

  $$
  u = \max\!\left(\epsilon, \; p_{\text{pub}} \cdot \frac{1}{|I_+|} \sum_{j \in I_+} p^+_j + (1 - p_{\text{pub}}) \cdot \frac{1}{|I_+|} \sum_{j \in I_+} p^-_j\right), \qquad L_{\text{raw}}(s \in U, m \in \{0, 1\}) = u.
  $$

Look at the two properties built into that single formula for $u$:
- **When $`p_{\text{pub}} = 1.0`$ (target is already publicly exposed!)**: $`u = \bar{p}^+`$, matching the informed speaker rate! Accusing an *already publicly proven* Spy produces **zero** likelihood gap between Merlin and a regular Servant—so Merlin can safely attack publicly exposed Spies without burning cover!
- **When $`p_{\text{pub}}`$ is low (unbacked Round-1 accusation!)**: Inside `projected:informed_evil` (where Spies already know $`m(\omega) = 1`$), $`L_{\text{raw}}(\text{Merlin}, 1) = p^+_{\text{Merlin}} \gg u = L_{\text{raw}}(\text{Servant}, 1)`$—immediately raising the Spies' posterior that **the speaker is Merlin!**

#### Step 2: Geometric Self-Repeat, Table-Echo, Breach, and Public-Novelty Discounting
Each belief space maintains its own `_ClaimHistoryLedger` tracking:
- $`k_{\text{self}}`$: how many times **this exact speaker** already made `(speaker_id, target_id, polarity)`, and
- $`k_{\text{echo}}`$: how many times **anyone at the table** already made `(target_id, polarity)` (halved via `decay_table_counts(0.5)` whenever hard evidence arrives).

Combining self-repetition decay $`\gamma_{\text{self}} = 0.25`$, table-echo decay $`\gamma_{\text{echo}} = 0.50`$, speaker commitment-breach rate $`r_{\text{breach}}(\text{speaker}) \in [0, 1]`$, and public novelty $`\nu = \text{clamp}(1 - p_{\text{pub}}, 0.10, 1.0)`$ ($`\nu = 1.0`$ during hypothetical `is_preview=True` simulation), Core computes one tempered log-space weight $`w \in [0, 1]`$:

$$
w = \gamma_{\text{self}}^{k_{\text{self}}} \cdot \gamma_{\text{echo}}^{k_{\text{echo}}} \cdot \bigl(1 - r_{\text{breach}}(\text{speaker})\bigr) \cdot \nu, \qquad L_{\text{eff}}(\omega) = \max\!\Bigl(\epsilon, \; \exp\bigl(w \ln L_{\text{raw}}(\omega)\bigr)\Bigr).
$$

Watch how cleanly $`w`$ shuts down filibusters and liars (taking $`\nu = 1.0`$, e.g., in hypothetical preview or when $`p_{\text{pub}} = 0`$):
- **1st fresh claim by an honest speaker** ($`k_{\text{self}} = 0, k_{\text{echo}} = 0, r_{\text{breach}} = 0`$): $`w = 1.000`$ (full evidential weight).
- **Same speaker repeats it next turn** ($`k_{\text{self}} = 1, k_{\text{echo}} = 1`$): $`w = 0.25^1 \times 0.50^1 = \mathbf{0.125}`$ ($`87.5\%`$ discounted!).
- **Same speaker repeats it a 3rd time** ($`k_{\text{self}} = 2, k_{\text{echo}} = 2`$): $`w = 0.25^2 \times 0.50^2 = \mathbf{0.0156}`$ (virtually silent!).
- **Chronic oath-breaker chimes in** ($`r_{\text{breach}} = 1.0`$): $`w = \mathbf{0.000}`$ (completely muted!).

---

## 2.5 Forkable Minds, Counterfactual Speech Appraisal, and Strategic Diagnostics

Keeping calibrated belief spaces is only worthwhile if other faculties of the agent's mind—its planner (Chapter 3), persuasion framer, and speech verifier (Chapter 4)—can **ask counterfactual `"What if?"` questions** against those spaces rapidly without corrupting live match state or spending extra LLM calls.

### 2.5.1 Zero-Shared-State Snapshotting and Forking (`snapshot()`, `restore()`, `fork()`)

CounterArc makes an entire agent's mind **instantly forkable** in pure Python and copy-on-write memory across *both* state-owning Layer 2 modules:

1. **`HeterogeneousBeliefTracker.snapshot()` / `restore()` / `fork()`**:
   `TrackerSnapshot` deep-copies `public_space`, `focal_space`, every `_ManagedGroupSpace` (including its per-space actor states, action ledger, and claim ledger), `recent_breach_actors`, and `modulation_records`, sharing only immutable scalar config and `SandboxedSlotRunner`. Calling `forked = tracker.fork()` produces a completely independent tracker in microseconds: any hypothetical votes or speeches applied to `forked` have **zero side effects** on `tracker`.
2. **`WorldMemoryAdapter.snapshot()` / `restore()` / `fork()`**:
   `MemorySnapshot` records `timeline_id`, `head_step`, commitments, behaviors, and active commitment buckets. Calling `memory.fork()` creates a structurally shared copy-on-write timeline branch via `self.timeline.branch(head_step, ...)` on `self.world`, while `restore()` rolls back cleanly via `rollback_to(head_step)` (automatically branching on `TimelineBranchConflictError` so child branches remain intact).
3. **`CounterArcAgent.fork()`**:
   Combines `memory.fork()` and `tracker.fork()` and re-wires `coordinator`, `planner`, `persuasion`, `selector`, and `speech` onto the cloned state—powering exact game-tree prefix caching in Chapter 13's 288-infoset Leduc `NashConv` oracle!

---

### 2.5.2 Online Approval Propensity ($`\alpha_j`$)

Whenever an `ActionLikelihoodOp` records a binary vote or proposal reaction (`approval=True` or `approval=False`), the tracker increments Actor $`j`$'s approval successes $`s_j`$ or failures $`f_j`$ and updates a Laplace-smoothed **Beta-Bernoulli approval propensity** (with default `approval_prior` $`(a_0, b_0) = (1.0, 1.0)`$):

$$
\alpha_j = \frac{a_0 + s_j}{a_0 + b_0 + s_j + f_j} \in (0, 1).
$$

Starting at neutral $`\alpha_j = 0.50`$, a player who approves 3 motions in a row rises smoothly to $`\frac{1 + 3}{2 + 3} = 0.80`$, while an obstructionist who rejects 3 in a row drops to $`\frac{1 + 0}{2 + 3} = 0.20`$—giving Chapter 3's planner a calibrated vote-passage forecast for every candidate proposal!

---

### 2.5.3 Five Core Diagnostic Signals & Zero-LLM Speech Previews (`preview_utterance`, `appraise_speech_ops`)

Let's tour the five diagnostic readouts `HeterogeneousBeliefTracker` computes for downstream planning, speech framing, and Best-of-$N$ speech reranking:

#### 1. Belief Shift ($`\text{TV}`$) and Self-Exposure Shift (`self_exposure_shift` & `space_exposure_shift`)
How "loud" or "suspicious" would taking public action $`a`$ look to an observer space (`public_space` or an adversary group space $`S`$)? Cloning the observer space via `preview_public` / `preview_space`, Core measures average per-entity **Total Variation ($`\text{TV}`$) distance** between before-marginals $`P`$ and after-marginals $`Q`$:

$$
\text{TV}(P, Q) = \frac{1}{|\mathcal{N}|} \sum_{i \in \mathcal{N}} \frac{1}{2} \sum_{\ell \in \mathcal{L}} \left| P_i(\ell) - Q_i(\ell) \right| \in [0, 1],
$$

and adds a directional **self-role disclosure penalty** whenever the move pushes the observer's probability of the actor's *actual focal roles* (restricted to `exposure_labels` $`\mathcal{L}_{\text{exp}}`$ when specified, e.g., `("Merlin",)`):

$$
\Delta_{\text{exp}}^{(S)}(a) = \text{TV}(P_S, P'_S) + \sum_{\ell \in \mathcal{L}_{\text{exp}}} \max\!\bigl(0, P_{\text{foc}}(a_{\text{actor}} = \ell)\bigr) \cdot \max\!\Bigl(0, \; P'_S(a_{\text{actor}} = \ell) - P_S(a_{\text{actor}} = \ell)\Bigr).
$$

Notice the asymmetry of $`\max(0, P'_S - P_S)`$: a move that **increases** the Assassin's belief that you are Merlin adds positive exposure cost, whereas a move that **camouflages** you ($`P'_S < P_S`$) adds $`0`$ disclosure penalty!

#### 2. Fragile-Role Identification Risk (`_identification_risk`) & Two Zero-LLM Speech Previews
For any fragile hidden role set $`L_{\text{frag}}`$ (such as `("Merlin",)`), what is the probability right now that an opposing coalition correctly identifies who holds $`L_{\text{frag}}`$? Taking the worst case across observer spaces $`\mathcal{O}`$ (`role="adversary_observer"` spaces if registered, otherwise `("public",)`), normalized by expected focal count $`D = \max\bigl(1, \sum_{e \in \mathcal{N}} P_{\text{foc}}(e \in L_{\text{frag}})\bigr)`$:

$$
p_{\text{id}} = \text{clamp}\!\left(\max_{S \in \mathcal{O}} \frac{1}{D} \sum_{e \in \mathcal{N}} \max\!\bigl(0, P_{\text{foc}}(e \in L_{\text{frag}})\bigr) \cdot \max\!\bigl(0, P_S(e \in L_{\text{frag}})\bigr), \; 0, \; 1\right).
$$

Before uttering a single word aloud in Chapter 4, the agent forks its tracker (`forked = self.fork()`) to run **two zero-LLM mental simulations**:

- **`tracker.preview_utterance(claims, fragile_labels=..., audience_space=...) -> UtterancePreview`** *(Used *before* drafting to pick what to argue for)*:
  Applies candidate `RelationalClaimOp`s hypothetically (`is_preview=True`) and measures:
  - `audience_shift`: overall $`\text{TV}`$ movement on `audience_space`,
  - `audience_alignment_delta`: average target probability shift $`P'_{\text{aud}}(\text{target} \in L_{\text{target}}) - P_{\text{aud}}(\text{target} \in L_{\text{target}})`$,
  - `public_plausibility`: how plausible those claims already look in `public_space` (penalizing out-of-nowhere Round-1 leaps!), and
  - `identification_before`, `identification_after`, and **`identification_delta`** $`= p_{\text{id}}^{\text{after}} - p_{\text{id}}^{\text{before}}`$.
- **`tracker.appraise_speech_ops(ops, audience_space=..., fragile_labels=...) -> SpeechEpistemicAppraisal`** *(Used *after* drafting $`N`$ candidate speeches to pick the safest, clearest draft at **zero extra LLM cost**)*:
  When an environment implements `SpeechPreviewEnv.preview_speech_ops` (Chapter 1.3.1), it translates a candidate English draft directly into the exact `ActionLikelihoodOp`s (e.g., *Decrypto* clue-codeword likelihoods!) and `RelationalClaimOp`s (e.g., *Avalon* accusations/vouches!) that `env.apply()` would broadcast. `appraise_speech_ops` simulates them on a forked tracker and returns **`SpeechEpistemicAppraisal(ally_alignment, adversary_exposure, public_shift, identification_delta)`**:
  - In *Decrypto*, a cryptic clue that shifts `ally_audience` (`group:encoder|decoder`) strongly while moving `public_space` (the eavesdropping Interceptor!) almost zero scores high `ally_alignment = max(0, ally_shift - pub_shift)` and low `adversary_exposure`!
  - In *Avalon*, a draft that accidentally attacks an unexposed Spy spikes `identification_delta > 0`, letting `VerifiedSpeechPipeline` discard it in favor of a publicly grounded draft!

```python
# Zero-LLM hypothetical appraisal of two candidate speech drafts on a forked tracker
ops_reckless = env.preview_speech_ops("seat_0", stage, "Reject seat_2! I do not trust seat_2 at all.")
ops_grounded = env.preview_speech_ops("seat_0", stage, "Let's test seat_0 and seat_1 first to gather data.")

reckless_score = tracker.appraise_speech_ops(ops_reckless, fragile_labels=("Merlin",))
grounded_score = tracker.appraise_speech_ops(ops_grounded, fragile_labels=("Merlin",))
# reckless_score.identification_delta > 0 (flags Assassin exposure!)
# Live tracker.public_space and tracker.focal_space remain 100% untouched!
```

```mermaid
sequenceDiagram
    participant Pipe as VerifiedSpeechPipeline (Ch. 4)
    participant Env as SpeechPreviewEnv (Plugin)
    participant Trk as Live HeterogeneousBeliefTracker
    participant Fork as Forked Scratch Tracker (fork())

    Pipe->>Env: preview_speech_ops(actor_id, stage, draft_text)
    Env-->>Pipe: tuple[BeliefUpdateOp, ...] (ActionLikelihoodOp / RelationalClaimOp)
    Pipe->>Trk: appraise_speech_ops(ops, audience_space, fragile_labels)
    Trk->>Fork: self.fork() (microsecond deep-copy of spaces & ledgers)
    Fork->>Fork: Simulate ActionLikelihoodOps (ally_shift vs. pub_shift & adv_exposure)
    Fork->>Fork: preview_utterance(claim_ops) -> alignment_delta & identification_delta
    Fork-->>Trk: SpeechEpistemicAppraisal(ally_alignment, adversary_exposure, ...)
    Note over Trk,Fork: Scratch fork is discarded; live spaces suffer zero mutation!
    Trk-->>Pipe: SpeechEpistemicAppraisal (ranks Best-of-N drafts at 0 LLM tokens)
```

#### 3. Action Bayes Factor (`action_bayes_factor`)
Measures the exact posterior-weighted likelihood ratio of an observed move $`a`$ between two competing label hypotheses $`\mathcal{L}_+`$ vs. $`\mathcal{L}_-`$ (for instance, *"Spy"* vs. *"Resistance"*, or *"Holding King"* vs. *"Bluffing with Jack"*):

$$
\text{BF}(a; \mathcal{L}_+, \mathcal{L}_-) = \frac{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_+)}[L(a \mid \omega)]}{\mathbb{E}_{\omega \sim P(\cdot \mid \omega_j \in \mathcal{L}_-)}[L(a \mid \omega)]}.
$$

#### 4. Prior-Capacity-Normalized Entropy ($`H_{\text{cap}}`$)
Standard Shannon entropy normalized by *current* support size can paradoxically jump *upward* when a hard constraint prunes a low-probability world (because 2 equal worlds have maximum 2-world entropy $`1.0`$, just like 60 equal worlds have maximum 60-world entropy $`1.0`$!). CounterArc normalizes entropy against the **fixed initial public log-capacity** $`\log M_0 = \log \max(2, |\text{supp}(S_{\text{pub}, 0})|)`$:

$$
H_{\text{cap}}(P) = \text{clamp}\!\left(-\frac{1}{\log M_0} \sum_{\omega \in \Omega : P(\omega) > 0} P(\omega) \log P(\omega), \; 0, \; 1\right).
$$

As impossible worlds die and beliefs sharpen, $`H_{\text{cap}}`$ shrinks monotonically from $`1.0 \to 0.0`$—gating optional high-uncertainty dialogue goal inversion (`maybe_infer_actor_goals` via `canonarc.tom.infer_actor_goals`) only when $`H_{\text{cap}}(P_{\text{foc}}) \ge 0.70`$.

#### 5. End-of-Match Timeline Credence Write-Back (`write_role_credences`, `revise_trust_credences`)
When an episode finishes, `write_role_credences` commits `focal_space` marginals into `WorldMemoryAdapter.timeline` as canonical `EpistemicUpdate` records, and `revise_trust_credences` aligns dyadic trust edges $`(i \to j)`$ with each peer's empirical approval propensity $`\alpha_j`$.

---

## 2.6 Beyond Duality: Opt-In Subgroup and Adversary Belief Lattices (`--group-spaces`)

### When Two Spaces Are Not Quite Enough

For a 2-player heads-up poker hand (*Leduc Hold'em*), **two** belief spaces (`public_space` and `focal_space`) capture the entire epistemic universe: there is only what *both* players see on the board ($`\mathcal{I}_{\text{pub}}`$) and what *you* additionally hold in your hand ($`\mathcal{I}_{\text{foc}}^{(i)}`$).

Now consider what happens in 3-to-7-player games when an **intermediate coalition or private bilateral room** $`G \subset \mathcal{N}`$ ($`1 < |G| < |\mathcal{N}|`$) sits strictly *between* the public table and one player's private mind—or when you need to simulate an **informed enemy team's** mind directly:

| Game Domain | Intermediate Space `space_id` (`kind`, `role`) | Why It Differs From Both `public_space` and `focal_space` |
| :--- | :--- | :--- |
| **Avalon** *(Ch. 8)* | `projected:informed_evil` (`kind="projected"`, `role="adversary_observer"`) | Registered by **Merlin**: pins *only* the visible Spies known to Merlin (`Mordred` stays unpinned; under `7p_oberon`, Merlin sees `Oberon` and pins all visible Spies to `evil_labels` without peeking at which Spy is `Oberon`, whereas `Oberon` is excluded from the Spies' own `group:informed_evil`). Models what the **Assassin's team** currently thinks about who Merlin is—which is far sharper than `public_space`! |
| **Avalon** *(Ch. 8)* | `group:informed_evil` (`kind="own"`, `role="ally_audience"`) | Registered by informed Spies when `Oberon` or extra `chain` signals create a gap between shared Spy night vision and one Spy's private focal pins. |
| **Welfare Diplomacy** *(Ch. 9 & 14)* | `channel:FRANCE_GERMANY` (`kind="own"`, `role="channel"`, `keep_when_equal=True`) | Starts equal to `public_space` at Turn 0, then diverges as France and Germany exchange private bilateral `press:FRANCE-GERMANY` (`scope="group"`) pledges and claims unseen by Austria or Italy! |
| **Decrypto** *(Ch. 9)* | `group:encoder\|decoder` (`kind="own"`, `role="ally_audience"`) | When registered on Encryptor Alice: Interceptor Eve sees only public clues ($`\mathcal{I}_{\text{pub}}`$); teammate Bob shares the 4 secret codewords ($`P_G`$); Alice *also* holds this round's `scope="chain"` 3-digit code ($`\mathcal{I}_{\text{foc}}^{(\text{Alice})}`$)! |

---

### 2.6.1 The Strict Nesting Criterion and `--group-spaces {off,own,all}`

Mathematically, along Seat $`i`$'s nested information chain $`\mathcal{I}_{\text{pub}} \subseteq \mathcal{I}_G \subseteq \mathcal{I}_{\text{foc}}^{(i)}`$, an own-coalition space $`P_G`$ carries genuinely new information **if and only if strict double inclusion holds**:

$$
\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(i)}
$$

(or `keep_when_equal=True` is set because mid-match `scope="group"` messages on a private channel will split $`P_G`$ away from $`P_{\text{pub}}`$ on later turns!). If $`P_G = P_{\text{pub}}`$ or $`P_G = P_{\text{foc}}^{(i)}`$ permanently, allocating and updating a third table would just burn CPU to compute the exact same numbers twice—so `register_group_space` detects equality via `_distributions_equal` and skips redundant spaces automatically!

Plugins declare auxiliary spaces via domain-agnostic **`GroupSpaceSpec`** descriptors (`space_id`, `space`, `members`, `kind`, `role`, `blend_weight`, `keep_when_equal`), controlled from the CLI by `--group-spaces {off,own,all}` (CLI default `"all"`; per-package defaults `"all"` on *Avalon*, `"own"` on *Welfare Diplomacy*, and `"off"` on *Decrypto* / *Leduc Hold'em*):

| `--group-spaces` Mode | Active Belief Spaces | Visibility Routing & Auto-Pruning Rules |
| :--- | :--- | :--- |
| **`off`** | `public_space`, `focal_space` | Pure 2-space tracker; zero `_ManagedGroupSpace` containers allocated. |
| **`own`** | `+ kind="own"` spaces ($`i \in G`$) | Updated on `scope="public"` and `scope="group"` events where $`G \subseteq \text{event.group\_members}`$ (**never** `scope="chain"`!). Auto-pruned at registration if equal to `public_space` or `focal_space` unless `keep_when_equal=True`. |
| **`all`** | `+ kind="own"` and `kind="projected"` ($`i \notin G'`$) | Also tracks external/adversary observer spaces (`role="adversary_observer"`), built strictly from facts Seat $`i`$ already knows in `focal_space`. |

---

### 2.6.2 Six Architectural Safeguards (Why Multi-Space Tracking Never Leaks or Bloats Prompts)

> [!IMPORTANT]
> **Six Belief-Tracking & Anti-Leak Invariants (Enforced by Construction Across `runtime/tom/` & `runtime/memory/`)**
> 1. **Per-Space Isolated Mixtures & Ledgers (`_ManagedGroupSpace`)**: Every space (`public`, `focal`, and each `group_space`) owns its **own separate `ActorBeliefState` table $`w_j`$, `_ActionHistoryLedger`, and `_ClaimHistoryLedger`** (with `observer_id=spec.space_id`). Consequently, two teammates in coalition $`G`$ running the same genome maintain **bit-for-bit identical** $`P_G`$ distributions throughout the match—zero private `focal_space` counts can ever contaminate a shared group or public ledger!
> 2. **Strictly Public $`L_1`$ & Uninformed-Speaker Anchors**: Both `_public_conditioned_by_label` (Section 2.3.1) and `_relational_claim_likelihoods` (Section 2.4) compute public-consensus expectations **exclusively from `self.public_space`**, ensuring private pins never leak backward into observer likelihoods.
> 3. **POV-Strict Zero-Leak Adversary Projections**: A `kind="projected"` space may pin *only* facts already entitled to Seat $`i`$'s own `focal_space` (for example, Merlin's `projected:informed_evil` never peeks at a cloaked `Mordred` or an isolated `Oberon`; Chapter 8).
> 4. **Prior-Evaluated Model Averaging & Mean-Normalized Multipliers**: Actor mixture weights $`w_j`$ are always scored against the pre-update prior $`P(\omega)`$ on unscaled $`(L_0, L_1, L_2)`$, and `label_multipliers` are mean-normalized over supported worlds so sandboxed heuristics cannot corrupt BMA accounting.
> 5. **Symbolic-Only Group-Space Consumption (Zero LLM Prompt Bloat)**: `FrontierActionSelector` (Chapter 3) passes *only* the compact `public` and `focal` marginal summaries into the LLM prompt—consuming `group_spaces` purely inside the fast symbolic math layers (`SpeculativeSignalingPlanner`, `CrediblePersuasionFramer`, `preview_utterance`, and `appraise_speech_ops`).
> 6. **Scale-Preserving Convex Exposure Blending**: When combining public exposure $`\Delta_{\text{pub}}`$ with adversary-observer exposure $`\Delta_{G'}`$ (`blend_weight` $`\beta \in [0, 1]`$), Core forms the **convex combination** $`(1 - \beta)\Delta_{\text{pub}} + \beta \max_{G'} \Delta_{G'}`$ rather than adding them together—keeping exposure on the exact same $`[0, 2]`$ scale regardless of whether `--group-spaces` is `off`, `own`, or `all`!

---

## 2.7 Putting It All Together: Tracing One Complete Belief & Speech-Preview Cycle

Before moving on to Chapter 3's coordination and lookahead planner, let's watch **all of Chapter 2's pieces work together in sequence** inside **Seat 0's mind** across two mid-game events and an upcoming speech turn:

1. **Event A — Catching a Cross-Channel Hypocrite (`WorldMemoryAdapter` $`\to`$ `record_breach`)**:
   - Earlier in private channel `press:0-2` (`scope="group"`), `seat_2` promised: *"I will support seat_0."* `WorldMemoryAdapter` indexed that `CommitmentRecord` under `("seat_2", "press:0-2")`.
   - Now at the open table (`scope="public"`), `seat_2` announces: *"We must oppose seat_0!"*
   - Inside `seat_0`'s `WorldMemoryAdapter`, `_detect_cross_channel_reversals` catches the opposite polarities (`affirm` vs. `deny` on `support` toward `seat_0`) across `press:0-2` and `public`, emits **`OpponentBreachEvent(actor_id="seat_2", kind="facade_reversal")`**, and `CounterArcAgent.observe` calls `tracker.record_breach("seat_2")`.
   - Immediately, `seat_2`'s `RelationalClaimOp` accusation against `seat_0` is discounted by `(1 - breach_rate)`!

2. **Event B — Filtering `seat_2`'s Suspicious Vote (`ActionLikelihoodOp` + `likelihood_modulator.py`)**:
   - Moments later, `seat_2` casts a public `REJECT` vote on a clean roster `{seat_0, seat_1}`, arriving as a world-conditioned `ActionLikelihoodOp` (whose `commitment_effects` also breach an earlier `approve` pledge if one was open; even without a same-event breach, `seat_2`'s persistent `actor_breach_rate` from Event A carries over after Event A's one-step `_recent_breach_actors` flag clears).
   - Inside the 36-feature modulation payload passed to `likelihood_modulator.py`, `actor_breach_rate > 0` (plus `broke_recent_commitment = True` whenever the vote's own `commitment_effects` trigger a same-event breach) pairs with high `prior_surprise`.
   - `modulate_observation` returns boosted `evidence_sharpness` $`\gamma > 1`$, boosted `strategic_bias` $`\tau > 1`$, and positive `mixture_decay` $`\delta > 0`$—pulling `seat_2`'s behavioral weights $`w_{\text{seat\_2}}`$ out of passive $`L_1`$ crowd-blending, scoring BMA on the pre-update prior, and sharply shifting `focal_space` (and `public_space`) onto worlds where `seat_2` holds an adversarial role!

3. **Event C — Zero-LLM Counterfactual Speech Preview Before `seat_0` Replies (`fork()` $`\to`$ `appraise_speech_ops`)**:
   - Now it is `seat_0`'s turn to speak publicly (and suppose `seat_0` also holds a fragile VIP role).
   - `VerifiedSpeechPipeline` (Chapter 4) drafts $N = 3$ candidate responses and hands each draft to `TurnContext.speech_preview_fn` (`SpeechPreviewEnv.preview_speech_ops`), getting back the exact `RelationalClaimOp`s each draft would emit.
   - Calling `tracker.appraise_speech_ops(ops, fragile_labels=...)` forks `tracker` in microseconds (`self.fork()`), simulates how each draft moves `audience_space` vs. `projected:informed_evil`, and discovers that **Draft 1** over-reaches beyond `public_space` (`identification_delta = +0.14`), whereas **Draft 2** cites `seat_2`'s public vote and moves `public_space` cleanly toward the truth with `identification_delta = +0.01`—selecting Draft 2 at **zero extra LLM tokens** while leaving the live tracker completely untouched until `drive_match` applies the real turn!

---

## 2.8 Summary

Chapter 2 opened Seat $`i`$'s isolated room and built a **calibrated, multi-perspective, forkable Bayesian mind**:

- **Dual-Space Epistemics (Section 2.1)**: Tracking `public_space` ($`P_{\text{pub}}`$, what an ignorant spectator can justify) alongside `focal_space` ($`P_{\text{foc}}^{(i)}`$, private truth) over exact tabular joint worlds (`canonarc.tom.ConstraintSpace`) solves the single-posterior blindness trap in microseconds with zero Monte Carlo sampling noise.
- **Exact Structural Operators (Section 2.2)**: `SubsetConstraintOp` prunes logically impossible worlds ($`P = 0`$), `SubsetCountLikelihoodOp` scores noisy sabotage counts via exact binomial likelihoods (both decaying table-wide echo counts via `decay_table_counts`), and `MarkovTransitionOp` tracks drifting hidden postures over multi-year negotiations.
- **Heterogeneous $`L_0/L_1/L_2`$ Behavioral Filtering & Breach Memory (Section 2.3)**: Online per-actor behavioral mixtures separate random noise ($`L_0`$), strictly public crowd-blending ($`L_1`$), and informed strategy ($`L_2`$)—powered by **world-conditioned likelihoods** (unlocking Round-1 adversary exposure and retroactive joint-world inference), **`QuantalLikelihoodSynthesizer`**, `WorldMemoryAdapter`'s **`commitment_breach`**, **`facade_reversal`**, and **`supersedes_kind`** active-state formatting, **scale-invariant prior-predictive surprisal** across 36 telemetry features, and five bounded **`likelihood_modulator.py`** controls.
- **Credibility-Weighted, Echo-Discounted Speech Updates (Section 2.4)**: `RelationalClaimOp` updates joint speaker $`\times`$ target beliefs while geometric self-repeat ($`\gamma_{\text{self}} = 0.25`$), table-echo ($`\gamma_{\text{echo}} = 0.50`$), breach-credibility ($`1 - r_{\text{breach}}`$), and public-novelty ($`\nu`$) attenuation shut down filibusters and chronic oath-breakers.
- **Forkable Previews & Subgroup Lattices (Sections 2.5–2.6)**: Zero-shared-state `snapshot()` / `fork()` cloning enables zero-LLM `preview_utterance` and `appraise_speech_ops` (`SpeechEpistemicAppraisal`), while opt-in `GroupSpaceSpec` lattices (`--group-spaces {off,own,all}`) model coalition channels and projected enemy observers with zero prompt bloat and zero secret leakage.

Knowing the exact odds—and knowing what every observer around the table currently believes—is still **passive observation**. How does an agent turn those multi-space probabilities into **silent simultaneous teamwork**, **two-step signaling lookahead with fragile-role survival discounting**, and **Pareto-shielded action selection**? That is the subject of **Chapter 3**.

---

## Theoretical & Bibliographic Notes

- **Cognitive Hierarchy & Level-$`k`$ Reasoning**: Dale O. Stahl and Paul W. Wilson (*"On Players' Models of Other Players: Theory and Experimental Evidence"*, *Games and Economic Behavior*, 1995) and Colin F. Camerer, Teck-Hua Ho, and Juin-Kuan Chong (*"A Cognitive Hierarchy Model of Games"*, *Quarterly Journal of Economics*, 2004) showed empirically and theoretically that strategic populations consist of heterogeneous reasoning levels—directly inspiring CounterArc's online per-actor $`L_0`$ (uniform noise), $`L_1`$ (public-consensus imitation), and $`L_2`$ (private-information strategic) mixture filter.
- **Quantal Response Equilibrium (QBR / QRE)**: Richard D. McKelvey and Thomas R. Palfrey (*"Quantal Response Equilibria for Normal Form Games"*, *Games and Economic Behavior*, 1995; *"Quantal Response Equilibria for Extensive Form Games"*, *Experimental Economics*, 1998) replaced brittle argmax best responses with smooth logit choice probabilities over expected payoffs—formalized as a reusable Layer 1 primitive in `QuantalLikelihoodSynthesizer` (`core/qbr.py`).
- **Strategic Cheap Talk, Credibility & Correlated Testimony**: Vincent P. Crawford and Joel Sobel (*"Strategic Information Transmission"*, *Econometrica*, 1982) proved that costless speech carries partial, incentive-bounded information; CounterArc operationalizes state- and speaker-role-dependent cheap talk via joint speaker $`\times`$ target `RelationalClaimOp` matrices tempered by empirical breach rates and geometric echo discounting.
- **Bayesian Model Averaging, Bayes Factors & Laplace Smoothing**: Harold Jeffreys (*Theory of Probability*, Oxford University Press, 1939) and Robert E. Kass & Adrian E. Raftery (*"Bayes Factors"*, *JASA*, 1995) formalized marginal model evidence $`E_k(a) = \sum_\omega P(\omega) L_k(a \mid \omega)`$ and likelihood-ratio Bayes factors, while Pierre-Simon Laplace's Rule of Succession corresponds directly to the $`\text{Beta}(1, 1)`$ posterior predictive approval propensity $`\alpha_j = (1 + s_j)/(2 + s_j + f_j)`$.
- **Theory of Mind & Multi-Observer Epistemic Lattices**: Higher-order belief tracking over public, subgroup, and projected adversary spaces operationalizes finite-world Kripke/Harsanyi epistemic partitions (Fagin, Halpern, Moses & Vardi, *Reasoning About Knowledge*, MIT Press, 1995) in exact vectorized log-space.

---

## Exercises

1. **Conceptual (Dual-Space Contamination & Public $`L_1`$ Marginalization)**:
   - *(a)* Suppose a well-meaning contributor simplified `HeterogeneousBeliefTracker.observe()` so that Step-0 private `scope="chain"` constraints were applied to *both* `focal_space` and `public_space`. Trace step by step what `tracker.self_exposure_shift(action)` and `tracker.preview_utterance(claims, fragile_labels=("Merlin",))` would return on Round 1 when Merlin considers openly attacking a hidden Spy—and why that bug re-creates Flat-Transcript Failure Mode 1 from Chapter 1.
   - *(b)* In a world-conditioned `ActionLikelihoodOp`, why must `_public_conditioned_by_label` marginalize $`M[c(\omega), \ell]`$ strictly over `self.public_space` world weights rather than `self.focal_space` world weights when constructing the $`L_1`$ consensus component?
2. **Analytical (Retroactive Joint-World Inference by Hand)**:
   Consider four equally likely joint worlds ($`P(\omega) = 0.25`$ each) over `(Seat 0, Seat 1)`:
   - $`\omega_A = (\text{Merlin}, \text{Spy})`$, $`\omega_B = (\text{Servant}, \text{Spy})`$, $`\omega_C = (\text{Merlin}, \text{Good})`$, and $`\omega_D = (\text{Servant}, \text{Good})`$.
   On Round 1, Seat 0 votes `REJECT` on a team containing Seat 1 under pure $`L_2`$ world-conditioned likelihoods $`M[\text{tainted} \; (c=1), \text{Merlin}] = 0.90`$, $`M[\text{clean} \; (c=0), \text{Merlin}] = 0.10`$, and $`M[c \in \{0, 1\}, \text{Servant}] = 0.50`$.
   - *(a)* Compute the updated posterior probabilities of all four worlds $`(\omega_A, \omega_B, \omega_C, \omega_D)`$ and the marginal probability $`P(\text{Seat 0} = \text{Merlin})`$ immediately after Round 1 (before anyone knows Seat 1's true alignment!).
   - *(b)* Compute what an **informed adversary** (`projected:informed_evil`, whose prior already pruned $`\omega_C`$ and $`\omega_D`$ to $`0`$, starting at $`P(\omega_A) = P(\omega_B) = 0.50`$) believes $`P_{\text{evil}}(\text{Seat 0} = \text{Merlin})`$ is immediately after that exact same Round-1 vote!
   - *(c)* Two turns later, Quest 1 fails and a public `SubsetConstraintOp` proves `Seat 1 = Spy` (eliminating $`\omega_C`$ and $`\omega_D`$ in `public_space`). Renormalize your Round-1 `public_space` weights from part *(a)* and verify how much $`P_{\text{pub}}(\text{Seat 0} = \text{Merlin})`$ jumps **retroactively**!
3. **Analytical (Echo Discounting, Breach Credibility & Public Novelty)**:
   Under `apply_relational_claim` ($`\gamma_{\text{self}} = 0.25`$, $`\gamma_{\text{echo}} = 0.50`$), suppose `public_space` currently assigns $`p_{\text{pub}} = P_{\text{pub}}(\text{Seat 3 is Spy}) = 0.40`$ (so online novelty is $`\nu = \text{clamp}(1 - 0.40, 0.10, 1.0) = 0.60`$). Compute the effective log-likelihood exponent $`w`$ when:
   - *(a)* Honest Seat 1 ($`r_{\text{breach}} = 0`$) makes the first accusation at the table against Seat 3 ($`k_{\text{self}} = 0, k_{\text{echo}} = 0`$).
   - *(b)* Seat 1 repeats the exact same accusation on the very next turn ($`k_{\text{self}} = 1, k_{\text{echo}} = 1`$).
   - *(c)* Two-faced Seat 2 (who triggered one `facade_reversal` across 2 observed actions, $`r_{\text{breach}} = 0.50`$) jumps on the bandwagon with a third accusation against Seat 3 ($`k_{\text{self}} = 0, k_{\text{echo}} = 2`$).
4. **Analytical (Total-Variation Shift & `mixture_decay` After a Betrayal)**:
   - *(a)* Using the 3-seat walkthrough in Section 2.3.5, compute the average per-entity total-variation shift $`\text{TV}(P_{\text{pub}}, P'_{\text{pub}})`$ between Step-0 $`P_{\text{pub}} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})`$ and Step-1 $`P'_{\text{pub}} = (0.25, 0.50, 0.25)`$ (remembering to compute the marginal `(G, E)` distribution of each seat `S0`, `S1`, `S2` before averaging!).
   - *(b)* Suppose an undercover opponent spent three quiet turns blending into public consensus so their mixture profile settled at $`w_j = (0.05, 0.90, 0.05)`$, and then abruptly betrayed a bilateral promise, causing `likelihood_modulator.py` to return `mixture_decay = 0.20` (with uniform prior $`w^{(0)} = (\frac{1}{3}, \frac{1}{3}, \frac{1}{3})`$). Compute the decayed pre-update vector $`\bar{w}_j`$ and explain why `mixture_decay` helps $`L_2`$ recover rapidly after a sudden stab.
5. **Design (Modeling a New Domain's Belief Spaces & Conditioned Clues)**:
   Imagine building a plugin for a **4-player undercover courier game**: Players A and B are Police Inspectors who met at HQ (`scope="group"`), Player C is an Undercover Detective whose identity is known *only* to Police Chief A (`scope="chain"` to A; Inspector B does *not* know whether C or D is the Undercover Detective!), and Player D is the Smuggler (who knows only their own role).
   - *(a)* For **Police Chief A**, write down the information sets $`\mathcal{I}_{\text{pub}}`$, $`\mathcal{I}_{\{\text{A},\text{B}\}}`$, and $`\mathcal{I}_{\text{foc}}^{(\text{A})}`$. Does `group:A_B` satisfy the strict nesting criterion $`\mathcal{I}_{\text{pub}} \subsetneq \mathcal{I}_G \subsetneq \mathcal{I}_{\text{foc}}^{(\text{A})}`$ for Chief A? What about for **Inspector B**?
   - *(b)* Design a world-conditioned `ActionLikelihoodOp` for when Undercover Detective C chooses whether to `inspect` or `wave_through` a shipment carried by a 2-player convoy, such that Chief A can measure how much inspecting a smuggled shipment exposes C to Smuggler D!

---

## Implementation Pointers

- Exact dual- and multi-space heterogeneous Bayesian tracker (`HeterogeneousBeliefTracker`, `TrackerBeliefView`, `TrackerSnapshot`, `ActionObservation`, `ActorBeliefState`, `UtterancePreview`, `SpeechEpistemicAppraisal`, `belief_shift`): [`src/counterarc/runtime/tom/tracker.py`](../../src/counterarc/runtime/tom/tracker.py), [`src/counterarc/runtime/tom/speech_appraiser.py`](../../src/counterarc/runtime/tom/speech_appraiser.py)
- Per-seat isolated `canonarc.World` memory, `supersedes_kind` active turn-state formatter, `CommitmentParser`, and `ContradictionDetector` breach / `facade_reversal` tracking (`WorldMemoryAdapter`, `MemorySnapshot`, `OpponentBreachEvent`, `format_episodes`): [`src/counterarc/runtime/memory/adapter.py`](../../src/counterarc/runtime/memory/adapter.py), [`src/counterarc/runtime/memory/commitments.py`](../../src/counterarc/runtime/memory/commitments.py)
- Typed belief-update IR, group-space descriptors, and read-only belief view protocol (`BeliefUpdateOp`, `ActionLikelihoodOp`, `SubsetConstraintOp`, `SubsetCountLikelihoodOp`, `MarkovTransitionOp`, `CommitmentObservedOp`, `RelationalClaimOp`, `GroupSpaceSpec`, `EpistemicSeed`, `BeliefView`): [`src/counterarc/core/epistemic_ir.py`](../../src/counterarc/core/epistemic_ir.py)
- Quantal-response behavioral likelihood synthesis (`QuantalLikelihoodSynthesizer`): [`src/counterarc/core/qbr.py`](../../src/counterarc/core/qbr.py)
- Declarative `likelihood_modulator.py` genome slot schema & `GEN0` seed (`LIKELIHOOD_MODULATOR_PY`, `DEFAULT_COGNITIVE_SCHEMA`): [`src/counterarc/runtime/schema.py`](../../src/counterarc/runtime/schema.py)
- Belief-filter, modulation-invariant, breach-tracking, QBR, group-space, and speech-appraisal test suites: [`tests/runtime/test_belief_tracker.py`](../../tests/runtime/test_belief_tracker.py), [`tests/runtime/test_memory_and_commitments.py`](../../tests/runtime/test_memory_and_commitments.py), [`tests/runtime/test_speech_appraiser.py`](../../tests/runtime/test_speech_appraiser.py), [`tests/core/test_calibration_and_qbr.py`](../../tests/core/test_calibration_and_qbr.py), [`tests/core/test_pareto_and_bayesian.py`](../../tests/core/test_pareto_and_bayesian.py)

---

**Previous**: [Chapter 1 — Foundations of Epistemic Multi-Agent Systems and 5-Layer Isolation](ch01_foundations_and_architecture.md) | **Next**: [Chapter 3 — Common-Knowledge Coordination, Speculative Signaling, and Action Selection](ch03_coordination_and_signaling.md)
