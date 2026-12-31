# Environment Plugins — Architecture & Authoring Guide

All environment-specific rules, vocabularies, baseline bots, text sanitizers, and scenario splits live exclusively inside Layer 5 plugins under `src/counterarc/plugins/` (or external Python packages advertising the `counterarc.plugins` entry point).

The four first-party plugins span orthogonal axes of multi-agent game theory:

| Plugin | Payoff Kind | Seats & Factions | Channels & Scopes | Hidden-State & Lookahead Signature |
|---|---|---|---|---|
| [**Avalon**](avalon.md) | `team_zero_sum` | 5–7 seats; `("resistance", "spies")` | Sequential `public` discussion | Role permutations (`ConstraintSpace`), asymmetric night vision, world-conditioned vote/proposal `ActionLikelihoodOp`s, anonymous quest constraints & binomial counts, `QuotaCoordinationSpec`, Merlin `FragileRoleSurvivalSpec`. |
| [**Decrypto**](decrypto.md) | `team_zero_sum` | 3 seats (`encoder`, `decoder`, `interceptor`); `("encryptor", "interceptor")` | Public `clue_broadcast` (`discourse_mode="signaling"`) + group keyword setup | 12-world factored style `ConstraintSpace` + analytical $O(24)$ code posteriors, neural/lexical cosine similarity, `CredalLeafSpec` code guesses, `frontier_enforcement="advisory"`. |
| [**Leduc Hold'em**](leduc.md) | `zero_sum` (`bb`) | 2 seats; `("player_0", "player_1")` | Silent by default; optional `public` `table_talk` | 30-world hole-card `ConstraintSpace` + flop `SubsetConstraintOp` card removal, exact POV equity & Bayesian raise-response EV, free-fold catastrophe guard, exact 288-infoset CFR+ & prefix-forking `NashConv`. |
| [**Welfare Diplomacy**](welfare-diplomacy.md) | `general_sum` (`welfare_points`) | 3–4 sovereign powers (`triad_3p`, `quad_4p`); 1 power = 1 faction | Bilateral `press:<a>-<b>` (`scope="group"`, `role="channel"`) + `public` `summit` | $3^N$ dynamic stance `ConstraintSpace` + year-end `MarkovTransitionOp` drift, `CommitmentEffectSpec` betrayal tracking, voluntary Winter disband `WP` vs. invasion risk trade-off. |

---

## 1. The Standard Modular Plugin Layout

Every built-in plugin under `src/counterarc/plugins/<env>/` follows an identical modular separation of concerns:

```text
src/counterarc/plugins/<env>/
├── __init__.py       # Clean public package exports
├── engine.py         # Vendored, instance-isolated game rules state machine + private RNG (adjudicator/maps/game in WD)
├── env.py            # EpisodeEnv v2 state-machine & stage driver (strict POV boundary)
├── epistemics.py     # Seed ConstraintSpaces & typed BeliefUpdateOp builders
├── appraisal.py      # POV-strict ActionCandidate, OutcomeBranchSpec, & GoalOption builders
├── naive.py          # Domain rule-based anchor (paired with core/anchors.py a0, shallow, random)
├── presets.py        # PresetDeckSpec variant tables, CRN seed preservation, disjoint train/val/holdout decks
├── sanitizer.py      # FACT_PREDICATES + SentenceFilteringSanitizer DraftSanitizer
└── package.py        # Exports PACKAGE: EnvironmentPackage (objectives, diagnostics, opponent specs)
```

> [!IMPORTANT]
> **Import Isolation Rule**: Modules inside `plugins/<env>/` may import **only** from `counterarc.core` and their own `counterarc.plugins.<env>` package—with the single exception of `package.py`, which also imports `EnvironmentPackage` / `OpponentSpec` / `DiagnosticRule` from `counterarc.suite.package`. Plugins **never** import `counterarc.runtime`, `counterarc.league`, `counterarc.critic`, `counterarc.archive`, `counterarc.optimizers`, or sibling plugins.

---

## 2. Six Zero-Leak Design Rules for Plugin Authors

When wrapping an upstream multi-agent simulator into CounterArc v2, enforce these six invariants:

1. **Instance-Isolated State & Private RNG (`engine.py`)**:
   - Never use module-level globals, class-level mutable dicts, or global `random` / `np.random` calls. Every engine instance must own its own mutable board state and seeded `np.random.Generator` / `random.Random` so `ParallelMatchExecutor` runs concurrent matches without cross-talk.
2. **Seed-Only Plugin `ConstraintSpace`s (`env.py` & `epistemics.py`)**:
   - `epistemic_seed(seat_id)` returns initial `public_space`, seat-pinned `focal_space`, and `group_spaces` (`ConstraintSpace` copies). Do **not** mutate agent belief spaces inside the plugin during gameplay; instead emit `ObservationEvent(..., epistemic_ops=(...))` from `apply(decisions)` so each seat's `HeterogeneousBeliefTracker` updates its own isolated copies.
3. **Strictly POV-Scoped `legal_actions(actor_id, stage, *, belief_view=None)`**:
   - `ActionLikelihoodOp.public_label_likelihoods` on `signaling_preview` must depend **strictly on public game state** (never on `actor_id`'s private card/role or unrevealed ground truth).
   - Continuation leaf values (`OutcomeBranchSpec`) may consult `belief_view.marginals("focal")` (falling back to the initial `_focal_spaces[actor_id]`) and facts `actor_id` is legitimately entitled to know—**never** unrevealed opponent hands, secret keywords of another team, or hidden roles.
4. **Common Random Numbers (CRN) & Disjoint Splits (`presets.py`)**:
   - `build_split_decks(seed=0)` must partition canonical deals, role permutations, or word pools into **strictly non-overlapping** `train`, `val`, and `holdout` slices.
   - Preserve `preset["seed"]` across duplicate-deal seat rotations so paired differences cancel out deal luck.
5. **Two-Entry Deterministic `DraftSanitizer` (`sanitizer.py`)**:
   - Implement both `sanitize_unconditional(draft_text) -> str` (fast regex/inflection scrub of private secrets, called both pre-verification and inside `plugin.apply()`) and `__call__(ctx, draft_text, scorecard) -> str` (removes sentences overlapping `scorecard.issues` error spans and falls back to a safe in-character line if empty).
6. **Whole-Team Learner Delegation (`package.py`)**:
   - Register `"counterarc"` opponents by delegating to `context.participant_factory(env, seat_id, context)` rather than importing `CounterArcAgent` inside `package.py`.

---

## 3. Step-by-Step: Adding a New Environment Plugin

You can add a 5th environment either in-tree (`src/counterarc/plugins/<my_env>/` + `_BUILTIN_ENVS` in [`suite/registry.py`](../../src/counterarc/suite/registry.py)) or as an independent external Python package without modifying CounterArc at all!

### Step 1: Implement `EpisodeEnv` (`env.py`, `epistemics.py`, `appraisal.py`)
See [`tests/conftest.py` (`ToyEnv`)](../../tests/conftest.py#L33-L253) for a minimal 200-line working reference implementation:
- Return a frozen `GameTopology` from `topology()`.
- Return `EpistemicSeed(public_space=..., focal_space=..., group_spaces=..., fact_predicates=FACT_PREDICATES)` from `epistemic_seed(seat_id)`.
- Emit `ObservationEvent`s with explicit `scope` (`"public"`, `"group"`, `"chain"`), `utterance_text` on speech events, and typed `epistemic_ops`.
- Return `Mapping[SeatId, SeatOutcome]` from `seat_outcomes()` with normalized utilities via `self.topology().normalize_utility(raw_u)`.

### Step 2: Build Baseline Anchors (`naive.py` + `core/anchors.py`)
Subclass `BaseParticipantMixin` from `counterarc.core.ports` for your domain rule bot (`naive.py`) and wire universal anchors from [`core/anchors.py`](../../src/counterarc/core/anchors.py):
- `"naive"`: A domain heuristic / rule anchor (`default_opponent="naive"`).
- `"a0"`: `FlatTranscriptLLMParticipant` (`requires_llm=True`) using `context.client` so you can measure architectural gains over raw prompting with the exact same model.
- `"shallow"` & `"random"`: `ShallowParticipant` and `RandomParticipant`.
- `"counterarc"`: Delegating to `context.participant_factory(env, seat, context)`.

### Step 3: Export `PACKAGE: EnvironmentPackage` (`package.py`)
```python
from counterarc.suite.package import EnvironmentPackage, OpponentSpec

PACKAGE = EnvironmentPackage(
    name="my_env",
    description="Concise summary of the game topology and epistemic challenge.",
    domain_brief="Detailed brief of objectives and domain_features keys for MetaHarnessProposer.",
    env_factory=lambda preset, seed: MyEnvPlugin(preset, seed=seed),
    load_presets=load_presets,
    default_presets=default_presets,
    opponents=OPPONENT_SPECS,
    default_opponent="naive",
    psro_anchor_opponents=("naive",),
    extract_objectives=extract_objectives,
    diagnostic_rules=DIAGNOSTIC_RULES,
    supports_communication=lambda presets: any(p.get("talk", True) for p in presets),
    default_group_space_mode="all",
)
```

### Step 4: Register via Entry Point (External) or `_BUILTIN_ENVS` (In-Tree)
For an external package, declare in its `pyproject.toml`:
```toml
[project.entry-points."counterarc.plugins"]
my_env = "my_package.package:PACKAGE"
```
Once installed (`pip install -e .`), `PluginRegistry` discovers `my_env` automatically across all CLI commands (`counterarc crossplay --env my_env`, `counterarc evolve --env my_env`, etc.)!

### Step 5: Write Zero-Leak Contract Tests
Follow `tests/plugins/<env>/test_epistemics_and_zero_leak.py` and `tests/plugins/<env>/test_smoke.py` to assert:
1. `isinstance(env, EpisodeEnv)` passes without `getattr`.
2. `public_label_likelihoods` on `legal_actions` are invariant to swapping private hidden states that share the same public history.
3. Disjoint `train`, `val`, and `holdout` decks have zero deal/seed overlap.
4. `DraftSanitizer` strips every private secret and `error` scorecard span deterministically.
