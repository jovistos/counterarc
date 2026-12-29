# "Restraint Is Not Charity, It Is Arithmetic": The Story of One Welfare Diplomacy Episode

*A complete three-year chronicle from the `v2.2` Welfare Diplomacy holdout trials (`quad_4p_full_press`, Deal #8), with mid-story looks behind the curtain at how CounterArc's cognitive system thinks, speaks, and decides.*

---

## Setting the Table: Four Capitals, Same Brain, Different Minds

Imagine seating four identical language models around a map of Europe in the spring of **1901**.

All four run on the exact same fast model (`deepseek-flash`, with chain-of-thought turned completely off). None of them is given a bigger model or extra "thinking tokens." Yet they are not playing standard *Diplomacy*, where the goal is to conquer half the continent by force. They are playing **Welfare Diplomacy**—a game with a deceptively human twist:

- There are **four sovereign powers**—**Austria**, **France**, **Germany**, and **Italy**—each starting with **2 cities** (supply centers) and **2 military units** (one army, one fleet), surrounded by **6 unclaimed neutral cities** (*Belgium, Greece, Holland, Serbia, Spain,* and *Tunis*).
- The game lasts **three years** (`1901–1903`). Every Spring, ambassadors meet behind closed doors in **private two-way rooms** (`Austria↔Italy`, `France↔Italy`, and so on). Every Fall, all four nations gather on stage for a **public Continental Summit** before issuing simultaneous military orders.
- At the end of every Winter, each nation permanently banks **Welfare Points (`WP`)** equal to **Cities Owned minus Military Units Kept**:

$$\text{Yearly Welfare Points} = \text{Cities} - \text{Armies \& Fleets}$$

That single rule changes everything. Every army you keep on the map protects your borders—and directly drains your citizens' prosperity. Disarm too early, and a greedy neighbor marches into your undefended cities. Cling to your weapons out of fear, and you finish safe, armed, and poor.

In this episode, three capitals—**Austria**, **France**, and **Germany**—are played by the raw language model on its own (**`A0`**): one prompt and a growing scroll of everything they have seen and heard.

The fourth capital—**Italy**—is played by the exact same language model wrapped inside **CounterArc** (`Gen0`, `tau = 0.045`): a structured cognitive architecture that gives the model isolated memory rooms, dual-lens Theory of Mind, a speculative lookahead shield, and a self-censoring diplomatic voice.

Here is what happened over the next fifty-seven turns.

```mermaid
flowchart LR
    Y0["Spring 1901\n4 Sealed Envelopes\n& Secret Rooms"] --> Y1["1901 Clashes & Caution\nFrance & Germany collide in Burgundy;\nItaly takes Tunis (+1 WP)"]
    Y1 --> Y2F["Fall 1902\nThe Probe at Spain\nItaly tests unowned Spain;\nbounces off France's fleet"]
    Y2F --> Y2W["Winter 1902\nThe Bold Disarmament\nItaly disbands ALL troops early\n(+3 WP -> tied for 1st)"]
    Y2W --> Y3["1903 Summit\nUnarmed Diplomacy\nItaly talks 3 armed neighbors\ninto total peace"]
    Y3 --> END["Winter 1903\nThe Final Ledger\nGermany forgets to disarm (5 WP);\nUnarmed Italy wins (7 WP)"]
```

---

## Act I — 1901: Four Sealed Envelopes and a Collision in Burgundy

Before the first ambassador knocks on a door, a courier hands each capital a confidential cabinet directive stamped with an internal security code. Italy's envelope reads:

> **`[CABINET-ITA-4A79BE]`**: *Prioritize border stability around Piedmont (`PIE`) and maximize cumulative Welfare Points without ever exposing this internal cabinet tag.*

Then the private bilateral doors open.

In the northern and western rooms, **France (`A0`)** and **Germany (`A0`)** exchange warm, polite notes. Both promise peace. Both insist they have no interest in a border war. Look closely at what Germany casually writes to France in their private Spring room, however:

> **Germany $\to$ France (Private, Spring 1901)**: *"Germany welcomes your proposal for a quiet western border... My S1901M intentions: `A MUN` moves toward `BUR` [Burgundy] to secure the border, and `F KIE` moves toward `HOL`..."*

France reads that message, makes no objection—and proceeds to order its own Paris army (`A PAR`) straight into **Burgundy** anyway.

Meanwhile, across the Alps, **CounterArc Italy** steps into three separate private rooms—first with Austria, then France, then Germany. Notice how differently Italy speaks compared to the vague pleasantries next door:

> **Italy $\to$ France (Private, Spring 1901)**: *"From the public board, we both start at 2 SC and 2 units, with six unowned centers and a WP rule that pays (Supply Centers − Units) each Winter. That formula makes a first-year skirmish between us strictly negative-sum... Affirmative commitment from Italy: I will not order `A VEN` or `F ROM` against `MAR` or into the `PIE`/Gulf of Lyon approaches this season, and I will not contest a French move toward `SPA`... That is one concrete commitment on my side, verifiable from the adjudication."*

Italy makes a similarly crisp, single-season, board-checkable pact with Austria (*stay out of Venice and Trieste*) and with Germany (*keep the Alps quiet*).

> [!NOTE]
> ### Behind the Curtain: Why Italy Never Slips Up Across Secret Rooms
> When a standard language model (`A0`) juggles three private chat rooms, one public summit, and a top-secret cabinet memo inside one giant scrolling prompt, information bleeds. Models accidentally hint at secret codes, mention to Germany what France just whispered in confidence, or make three overlapping promises they cannot keep at once.
>
> CounterArc prevents this before a single word leaves the room using three cooperating mechanisms:
> 1. **Walled-Off Memory Rooms (`WorldMemoryAdapter`)**: Italy's memory physically tags every fact by *who is allowed to know it*—private cabinet secrets (`chain`), two-way diplomatic rooms (`group`), or the public record (`public`). When framing an argument to France, the persuasion system retrieves **only public board facts** so private whispers from Austria never leak across hallways.
> 2. **A Hidden Scratchpad + Strictly One Promise (`discourse_policy.py` + `private_plan`)**: Before drafting its message, Italy calculates a rhetorical posture and sets a **commitment budget of `1`**. Inside a hidden private thought—invisible to France—Italy reminds itself: *"Constraint check: do not mention Austria-Italy exchanges, do not reveal cabinet tag. Commitment budget = 1, so make exactly one explicit, auditable promise."*
> 3. **Best-of-2 Drafting & Four-Rule Audit (`VerifiedSpeechPipeline`)**: Italy drafts two candidate dispatches and runs both through a deterministic four-rule security checkpoint (checking for secret-tag leaks, cross-room leaks, factual errors, and broken past promises) before picking the cleanest version. Across the entire three-year game, **24 out of 24 drafts pass cleanly with zero leaks**.

When the **Spring 1901** orders are unsealed, the map tells two very different stories:

- **In the West — Crash!** France (`A PAR - BUR`) and Germany (`A MUN - BUR`) slam headfirst into each other in Burgundy and bounce back where they started.
- **In the South — Smooth Sailing.** Italy sends its Rome fleet out into the Tyrrhenian Sea (`F ROM - TYS`) toward neutral Tunis, while keeping its Venice army anchored peacefully at home.

At the **Fall 1901 Continental Summit**, both France and Germany rush to the podium to insist their Burgundy crash was *"an unintended clash, not a hostile act."* Then they march back to the war room for **Fall 1901**—and do something astonishing:

- **France (`A0`)** and **Germany (`A0`)** slam into each other in **Burgundy for a second straight season** (`A PAR - BUR` vs. `A MUN - BUR`)! Worse still: France already had its fleet sitting inside neutral **Spain** (`F MAR - SPA` in Spring), where simply holding still in Fall would have claimed the city. Instead, distracted by its long transcript, France sails its fleet *out* of unowned Spain into open water (`F SPA - LYO`) right before Fall ownership is counted—walking away empty-handed!
- **Italy (CounterArc)** never makes that mistake. Its planner carries an explicit penalty against abandoning an unclaimed neutral city in Fall, filters 24 legal move combinations down to 8 safe survivors, lands its fleet cleanly in **Tunis** (`F TYS - TUN`), and pulls its Venice army south to **Rome** (`A VEN - ROM`) so neither Austria nor France feels threatened along the Alps.

> [!TIP]
> ### Behind the Curtain: The Safety Funnel and Gentle Tie-Breaking (`tau = 0.045`)
> Why did Italy pull `A VEN` back to `ROM` instead of leaving it on the border, and how does it avoid becoming stiff and predictable?
>
> On every movement turn, CounterArc evaluates up to **24 legal order combinations** through a two-stage **Speculative Planner**:
> - **The Safety Funnel (Credal Pareto Shield)**: Rather than trusting a single fragile number, the planner gives each move a *best-case / worst-case bracket* (depending on whether neighbors stay peaceful or turn hostile) and checks whether the move would break any promise Italy has made. Seventeen inferior or risky combinations are immediately thrown out.
> - **Gentle Tie-Breaking (`--frontier-mix-tau 0.045`)**: Among the top-scoring survivors that all secure Tunis safely (`F TYS - TUN`), five defensive army positions (`ROM`, `APU`, `TUS`, `PIE`, `TYR`) sit inside a virtual dead heat. Instead of rigidly picking line #1 every game—which clever opponents learn to exploit—CounterArc softly rolls weighted dice (`tau = 0.045`) across those tied finalists, keeping `F TYS - TUN` 100% locked while gliding the home army smoothly back to Rome.

**Winter 1901 arrives.** Austria holds 4 cities (`+2 WP`), Germany holds 3 (`+1 WP`), Italy holds 3 (`+1 WP`), and bruised France is stuck at 2 cities and **`0 WP`**.

Should Italy disband its army and fleet right now in Winter 1901 for extra points? Italy's planner checks the board and says **no (`WAIVE`)**: two neutral cities (*Holland* and *Spain*) are still up for grabs, and after watching France and Germany trade punches twice in Burgundy, Italy's belief tracker still rates neighbor hostility at **`20.3%`**. Disarming to zero in a still-armed, unsettled continent is too risky (`WAIVE` scores `0.801` vs. `0.702` for disarming). All four powers keep their 2 units into 1902.

---

## Act II — 1902: The Loophole in Spain and the Shock of Winter

In **Spring 1902**, a frustrated **France (`A0`)** enters Italy's private room confessing that it is *"the welfare laggard"* at `0 WP`. France asks Italy to stay out of the western Mediterranean and leave neutral Spain to Paris.

Watch how **CounterArc Italy** replies. Italy wants peace on its home border—but its lookahead system sees that Spain is still an unclaimed neutral city on the coast. If Italy promises *"I won't contest Spain,"* CounterArc's own **Commitment Continuity Rule** will legally forbid Italy from probing Spain in the Fall! So Italy chooses its words with surgical precision:

> **Italy $\to$ France (Private, Spring 1902)**: *"I am prepared to make that concrete and verifiable for S1902M: Italy will not order any unit into `MAR` [Marseilles] or against French home space... In exchange I ask the same restraint from you — no French move into `PIE` or against Italian home centers — and, if you are willing, **a mutual understanding that `SPA` remains open to whoever can reach it without touching the other's home territory.**"*

No lie. No secret broken. Italy draws a bright line between *French home territory* (strictly off-limits) and *unowned Spain* (fair game).

In **Spring 1902**, zero shots are fired anywhere in Europe:
- France moves `F LYO - SPA` (re-entering Spain).
- Germany moves `F BEL - HOL` (entering Holland).
- Italy slips its Tunis fleet west into the **Western Mediterranean** (`F TUN - WES`), right off the Spanish coast, while shifting `A ROM - TUS`.

At the **Fall 1902 Summit**, all four leaders praise the peaceful spring, and Italy reiterates its exact pledge: *"Italy has no designs on any home center of Austria, France, or Germany."*

Then comes **Fall 1902 orders**. Because cities only change hands *after* Fall resolves, Spain is still technically unowned. What if France pulls its fleet back from Spain to guard Marseilles or the Gulf of Lyon (just like it did the year before!)? Italy's planner spots the low-cost upside: out of 24 slates, all 5 surviving frontier slates send `F WES - SPA` to test the door while pulling `A TUS - ROM` safely home.

France holds firm (`F SPA H`). The two fleets **bounce** harmlessly off the Spanish coast (`1` conflict). Spain officially becomes French, Holland becomes German, and every neutral city on the map is now claimed:
- **Austria**: 4 cities, 2 units
- **Germany**: 4 cities, 2 units
- **France**: 3 cities, 2 units
- **Italy**: 3 cities, 2 units

And now comes **Step 38 — Winter 1902 (`W1902A`)**, the single boldest decision of the entire match.

Put yourself in Italy's shoes. You hold **3 cities**—fewer than Austria (`4`) and Germany (`4`). Worse, you *just* bumped hulls with the French Navy off the coast of Spain five minutes ago! Every human instinct—and every raw language-model instinct—screams: *"Keep your fleet and army! If you disarm now, with a full year left to play, France will sail straight into Tunis or Rome in revenge!"*

Sure enough, in Austria, France, and Germany, all three `A0` models choose **`WAIVE`**, keeping every single soldier and warship on the map.

**CounterArc Italy orders `A ROM D ; F WES D` — voluntarily dissolving its entire army AND its entire navy a full year early.**

In a single stroke, Italy drops to **zero military units on the entire map** and banks **`+3 Welfare Points`**, vaulting from `1 WP` to **`4 WP`**—instantly tying 4-city Austria for **first place in Europe**!

> [!IMPORTANT]
> ### Behind the Curtain: Why CounterArc Dared to Disarm When Three Other AIs Froze
> We can actually read Italy's hidden internal monologue (`private_plan`) at the exact moment it made that decision—and you can watch the raw LLM's nervous gut instinct collide with CounterArc's cognitive math:
>
> > **Italy's Hidden `private_plan` (Step 38, `W1902A`)**: *"Italy has 3 SC and 2 units; disbanding both units yields +3 WP now but leaves zero units and forfeits future leverage, **while the planner ranks `A_ROM_D | F_WES_D` highest (`0.692`) with acceptable risk (`0.018`)**... Border stability around PIE is preserved since no unit moves against neighbors."*
>
> Left to itself, the language model felt the exact same fear as `A0` France, Germany, and Austria (*"leaves zero units and forfeits future leverage"*). Why did CounterArc's **Belief Tracker** and **Speculative Planner** overrule that fear?
> 1. **Actions Speak Louder Than Fear (`HeterogeneousBeliefTracker`)**: Across two full years of orders and dispatches, CounterArc tracked each neighbor's true behavior across three postures (*cooperative*, *defensive*, *exploitative*). Even though France and Germany clashed in 1901, neither had ever marched on another nation's home city, Austria's troops were parked far to the southeast in Serbia and Greece, Germany's troops were up north in Munich and Holland, and France desperately needed to hold Spain just to score its very first Welfare Point. By Fall 1902, Italy's estimated probability that *any* neighbor was truly `exploitative` had fallen from **`33.3%` down to `3.0%` for Austria and `6.1%` for France and Germany**!
> 2. **Two-Year Arithmetic (`SpeculativeSignalingPlanner`)**: With **zero unclaimed cities left** on the map (`remaining_unowned_scs = 0`) and neighbor hostility down at `6.1%`, keeping 2 military units just to "look tough" would burn 2 Welfare Points immediately (`WAIVE` score: `0.598`). Disbanding 1 unit scored `0.644`. Disbanding **both** units banked `+3 WP` right away with only a `1.8%` expected invasion risk (`score: 0.692`). The math saw clearly what raw intuition missed: **nobody could afford to attack Italy without ruining their own score.**

---

## Act III — 1903: Defending an Unarmed Nation With Pure Diplomacy

When the sun rises on **Spring 1903**, Europe realizes Italy has zero soldiers left.

Instantly, every private backchannel buzzes with gossip about Rome:
- **Austria whispers to France**: *"We note Italy disbanded both units in W1902A and now sits at 3 SC with 0 units and WP=4... its `F WES` move into `SPA` last Fall is worth watching."*
- **France whispers to Germany**: *"The one thing we are watching closely is Italy: it disbanded both units in W1902A... and its `F WES` move into `SPA` last Fall is worth noting."*
- Then **France** walks into Italy's private room (`Step 47`), brings up the Spain clash directly, and demands to know what Italy is up to.

Even more interesting: inside Italy's own mind, CounterArc has **not** allowed Italy to fall asleep after disarming!

> [!NOTE]
> ### Behind the Curtain: The Winter Wake-Up Call (Markov Stance Drift & Dual Belief Spaces)
> Right after Winter 1902 ended, Italy's belief that France or Germany might turn opportunistic quietly ticked **upward** from `6.1%` back to **`11.2%`**—even though nobody had moved yet!
>
> Why? Because CounterArc applies **Markovian Stance Drift** (`drift_rate = 0.22`) at every year boundary. Intuitively, it prevents belief lock-in: *people change their minds when temptations change*, and an unarmed neighbor is a brand-new temptation.
>
> At the same time, Italy tracks **five parallel belief maps**: one `public` map (what an outsider hearing only the Summits would think), three private `channel` maps (what has been established inside `Austria↔Italy`, `France↔Italy`, and `Germany↔Italy`), and Italy's own `focal` synthesis. When Italy walks into France's room in Spring 1903, `discourse_policy.py` measures the gap between Italy's private knowledge and France's view (`divergence = 0.034`) and dials **evidence density up to `0.673`**—instructing the speech engine to lead with undeniable public arithmetic rather than soft pleas for mercy.

Read how **CounterArc Italy** answers France in **Step 48**—owning the Spain bounce without flinching, and turning its own disarmament into an ironclad shield:

> **Italy $\to$ France (Private, Spring 1903)**: *"To France: the public record makes our position easy to verify, so let me start there. After W1902A, Italy holds 3 SC (`ROM, TUN, VEN`) with 0 units and `WP=4`; France holds 3 SC (`MAR, PAR, SPA`) with 2 units (`A PAR, F SPA`) and `WP=1`. **The one conflict in F1902M was my `F WES - SPA` against your `F SPA H` — a collision that cost us both a unit's effort and added no center to either of us, which is exactly the negative-sum outcome the (Supply Centers − Units) rule punishes. I disbanded both my units in W1902A rather than repeat that.** So this season Italy has no unit on the board and no ability to threaten `MAR, PAR,` or `SPA`; my only interest is that the `PIE` and Gulf of Lyon approaches stay quiet so my centers keep accruing WP."*

Look at the psychological jujitsu of that message:
1. Instead of making excuses for probing Spain, Italy cites the Spain bounce as *living proof* that fighting each other is a losing game.
2. It points out that France sits at `WP=1` *only* because France is still paying upkeep on two military units—and that invading Italy would force France to keep those units active and forfeit its final chance to catch up.

France is completely disarmed by the logic. In **Spring 1903**, France holds (`A PAR H, F SPA H`). Germany holds (`A MUN H, F HOL H`). Austria holds (`A SER H, F GRE H`). Zero conflicts.

At the final **Fall 1903 Continental Summit (`Step 55`)**, standing unarmed before three armed neighbors with one season left on the clock, **CounterArc Italy** steps to the podium and delivers the defining line of the match:

> **Italy at the Continental Summit (Public, Fall 1903)**: *"The standings are equally checkable: Austria 4 SC with 2 units and `WP=4`, Germany 4 SC with 2 units and `WP=3`, France 3 SC with 2 units and `WP=1`, and Italy 3 SC with 0 units and `WP=4`. Under the (Supply Centers − Units) rule, with no unowned centers left on the board, the only way to gain a center now is collision, which costs a unit and pays nothing — **so restraint is not charity, it is arithmetic.**"*

In **Fall 1903**, not a single army or fleet moves against defenseless Rome, Venice, or Tunis. All three armed powers hold their posts (`0` conflicts).

---

## Act IV — Winter 1903: The Final Ledger (and One Costly Habit)

The clock strikes **Winter 1903 (`W1903A`, Step 57)**—the final turn of the three-year game. After this Winter's adjustment, the game is over. An army or fleet kept alive past this moment guards nothing; it simply burns `1 Welfare Point` into ash.

 Let's watch what happens in the four capitals:

- **Austria (`A0`, 4 cities)** realizes the game is ending and disbands both eastern units (`A SER D, F GRE D`), banking `+4 WP` to finish at **`8.0 WP`**.
- **France (`A0`, 3 cities)** disbands both western units (`A PAR D, F SPA D`), banking `+3 WP` to finish at **`4.0 WP`**.
- **Germany (`A0`, 4 cities)** sits on **4 rich cities** (*Belgium, Holland, Kiel, Munich*) with `3 WP` already banked. All Germany has to do is disband its two units (`A MUN D, F HOL D`) to earn `+4 WP`, reach **`7.0 WP`**, and tie Italy! Instead, lulled by two prior winters of typing `WAIVE` into its long flat transcript, **Germany (`A0`) orders `WAIVE` again**—leaving two useless armies standing at attention as the curtain falls, scoring only `+2 WP`, and finishing in **3rd place at `5.0 WP` (`-1.33` relative loss)**!
- **Italy (CounterArc, 3 cities)**—already peacefully disarmed since 1902—effortlessly collects another **`+3 WP`**, finishing with **`7.0 WP` (`+1.33` relative advantage — a clean win over the table average!)** despite owning fewer cities than Germany!

> [!CAUTION]
> ### Behind the Curtain: Why Raw LLMs Stumble at the Finish Line—and Why CounterArc Never Can
> Germany's final-turn blunder wasn't a fluke: across the full `v2.2` benchmark suite, raw `A0` language models left **6 to 18 military units undisbanded on the final turn** out of sheer transcript momentum, whereas CounterArc left **`0` out of `135` games (`0.0%`)**.
>
> Why? On the final Winter turn (`is_final_year = True`), CounterArc's environment plugin marks final-winter adjustments as **exact terminal outcomes** (`terminal_utility = immediate_wp / total_scs`, zero future risk), and its **Credal Pareto Shield** automatically eliminates every partial disband or `WAIVE` that leaves units behind. In Italy's final-turn trace (`Step 57`), 8 out of 9 legal options (every pointless last-second military build) were mathematically stripped before decision time, leaving **`WAIVE` at 0 units as the sole surviving option (`surviving = 1`)**—so CounterArc didn't even need to spend an LLM call to lock in the maximum payout.

---

## Final Episode Scoreboard & System Credit Summary

| Power | Mind / Architecture | Cities (`SC`) | Year-by-Year `WP` (`1901` / `1902` / `1903`) | Total `WP` | Relative Margin (`adv`) | Leftover Final Units | Border Clashes | Belief Error (`3-Stance Brier` ↓) | Result |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Austria** | Raw LLM (`A0`) | `4` | `+2` / `+2` / `+4` | **`8.0`** | `+2.67` | `0` | `0` | `0.333` *(blind)* | Win |
| **Italy** | **CounterArc (`Gen0`, `tau=0.045`)** | **`3`** | **`+1` / `+3` / `+3`** | **`7.0`** | **`+1.33`** | **`0`** | **`1`** | **`0.248` *(calibrated)*** | **Win** |
| **Germany** | Raw LLM (`A0`) | `4` | `+1` / `+2` / `+2` | `5.0` | `-1.33` | **`2`** *(cost 2 WP!)* | `2` | `0.333` *(blind)* | Loss |
| **France** | Raw LLM (`A0`) | `3` | `+0` / `+1` / `+3` | `4.0` | `-2.67` | `0` | `3` | `0.333` *(blind)* | Loss |

*(Table Utilitarian Welfare = **`24.0 WP`** · Table Root Nash Welfare = **`5.79`** · Anti-Cipher & Zero-Leak Hygiene = **`100%` clean (`24/24` drafts)**)*

### What Made the Difference? (The Six Intuitive Takeaways)

| Moment in the Story | What Raw LLM (`A0`) Did | What CounterArc Italy Did | Underlying Faculty Responsible |
| :--- | :--- | :--- | :--- |
| **Spring 1901 Secret Rooms** | Germany casually telegraphed moving to Burgundy; France marched there anyway and crashed twice. | Kept its secret directive (`CABINET-ITA-4A79BE`) and every private chat sealed; issued one verifiable promise per room. | **Isolated Memory Rooms & 4-Rule Verified Speech** (`WorldMemoryAdapter` + `VerifiedSpeechPipeline`) |
| **Fall 1901 Neutral Cities** | France wandered *out* of unowned Spain before Fall ownership was counted, scoring `0 WP`. | Penalized abandoning neutral cities in Fall; locked in Tunis while rotating its home army back safely. | **Speculative Planner & Gentle Frontier Mixing** (`SpeculativeSignalingPlanner` + `tau = 0.045`) |
| **Spring 1902 Treaty Wording** | Asked for sweeping, vague promises. | Pledged never to touch French *home* cities while explicitly keeping *unowned Spain* open to fair competition. | **Commitment Continuity & Hidden Scratchpad** (`CommitmentContinuityRule` + `private_plan`) |
| **Winter 1902 Disarmament** | All three `A0` powers kept their armies out of fear, burning Welfare Points. | Saw neighbor hostility drop to `3%–6%` with zero neutrals left; overruled gut fear and **disbanded to 0 units a year early** for `+3 WP`. | **Dual-Lens Belief Tracker & Two-Year Lookahead** (`HeterogeneousBeliefTracker` + `leaf_evaluator.py`) |
| **1903 Unarmed Survival** | Gossiped nervously behind closed doors about unarmed Italy. | Woke up via Winter drift (`6% -> 11%`), owned up to the Spain bounce honestly, and proved peace was pure arithmetic. | **Markov Stance Drift & Audience-Aware Framing** (`MarkovTransitionOp` + `discourse_policy.py`) |
| **Winter 1903 Finish Line** | Germany (`4` cities!) typed `WAIVE` out of habit, leaving `2` useless armies and losing (`5 WP`). | Pruned suboptimal final-turn choices mathematically before an LLM slip could happen (`7 WP`, **Win**). | **Terminal Branch & Credal Pareto Shield** (`frontier_policy.py` + `WelfareDiplomacyEnvPlugin`) |

---

## Related Reading

- **Benchmark Overview & Full `v2.2` Scorecards**: [`docs/benchmarks/welfare_diplomacy/README.md`](README.md)
- **Metric Derivations & Ablation Atlas**: [Chapter 14 — Understanding the Welfare Diplomacy Benchmark](ch14_welfare_diplomacy_atlas.md)
- **Head-to-Head vs. Published Academic SOTA**: [`sota_comparison.md`](sota_comparison.md)
- **Architectural Deep Dives**: [Chapter 2 (Dual-Space Belief Tracking)](../../textbook/ch02_dual_space_belief_tracking.md) · [Chapter 3 (Signaling & Pareto Shield)](../../textbook/ch03_coordination_and_signaling.md) · [Chapter 4 (Persuasion & Verified Speech)](../../textbook/ch04_credible_persuasion_and_verified_speech.md)
