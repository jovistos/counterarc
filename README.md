<p align="center">
  <img src="docs/assets/counterarc-logo.jpg" alt="CounterArc" width="520" />
</p>

# CounterArc

CounterArc is a domain-general multi-agent reasoning harness built above the
public `canonarc` world-state engine. The first environment plugin targets a
social-deduction rules engine; the core runtime, league, critic, archive, and
optimizer layers contain no game-specific vocabulary.

## Implemented layers

- **Core runtime (`counterarc.runtime`)** — per-seat private `canonarc.World`
  timelines, dual `ConstraintSpace` belief tracking (`public_space` +
  `focal_space`) with opt-in subgroup and projected adversary belief lattices
  (`GroupSpaceSpec`, `--group-spaces {off,own,all}`), group-scope coordination,
  speculative two-step signaling appraisal, credible persuasion, and verified
  public speech with a deterministic sanitizer fallback.
- **Environment port (`counterarc.core`)** — universal sequential/simultaneous
  stage types, `MultiAgentEnvPlugin` / `AgentParticipant` protocols, match
  driver, and AST/sandbox execution for evolved pure-function slots.
- **Avalon plugin (`counterarc.plugins.avalon`)** — vendored instance-isolated
  rules engine (adapted from `jonathanmli/Avalon-LLM`), deterministic
  train/validation/holdout decks, baseline anchors (`A0` flat transcript,
  rule-based opponents), public-POV zero-leak verification, a deterministic
  draft sanitizer, and the `AvalonEnvPlugin` stage adapter.
- **Decrypto plugin (`counterarc.plugins.decrypto`)** — vendored official
  `facebookresearch/decrypto` Python engine and 680-word keyword bank
  (Lupu, Willi & Foerster, 2025), disjoint train/val/holdout keyword splits,
  Hungarian-assignment (`naive`) and flat-transcript (`A0`) anchors, zero-leak
  keyword/code draft sanitization, POV-strict Interceptor invariance, and the
  `DecryptoEnvPlugin` + `DecryptoBenchmark` bridge.
- **Leduc Poker plugin (`counterarc.plugins.leduc`)** — vendored pure-Python
  `datamllab/rlcard` Leduc Hold'em engine (`rlcard/games/leducholdem/`, MIT),
  disjoint 240-deal train/val/holdout splits, exact combinatorics pot-odds
  (`naive`) and RLCard V1 / flat-transcript (`A0`) anchors, dual
  `ConstraintSpace` Bayesian card removal, optional sanitized `table_talk`
  channel, and the `LeducEnvPlugin` + `LeducBenchmark` bridge.
- **Welfare Mini-Diplomacy plugin (`counterarc.plugins.welfare_diplomacy`)** —
  3-power (`triad_3p`) and 4-power (`quad_4p`) general-sum Welfare Diplomacy
  combining the vendored pure-Python DATC adjudicator from `taparkins/pydip`
  (MIT) with Welfare Points (`WP += |centers| - |units|`), voluntary Winter
  disbanding, Root Nash Social Welfare, and baseline policies
  (`smart_disband`, `exploiter`, `instant_disband`) from
  `mukobi/welfare-diplomacy` and `hannaherlebach/welfare_diplomacy_baselines`
  (Apache-2.0), ongoing pairwise bilateral `group` channels
  (`GroupSpaceSpec(..., role="channel")`), Markovian latent-stance drift
  (`ConstraintSpace.apply_markov_transition`), cross-channel zero-leak
  sanitization, and 1-vs-`(N-1)` focal-seat duplicate rotation.
- **League (`counterarc.league`)** — PSRO policy pool with exact SciPy LP
  Meta-Nash mixtures, paired duplicate match execution, strictly seat-scoped
  metrics, exact two-sided McNemar tests, frozen-listener anti-cipher gate, and
  bounded best-response exploitability (`ApproxNashConv`).
- **Critic and Meta-Harness archive (`counterarc.critic`, `counterarc.archive`)**
  — `trace_gap_trajectory()` post-mortems, verification/contradiction/calibration
  cases, optional dense RLVR JSONL export, immutable candidate directories, and
  an archive-grounded reflective proposer.
- **Evolution (`counterarc.optimizers`)** — zero-dependency `EvolutionBackend`
  port, local Pareto backend, and a single isolated GEPA adapter file. Upstream
  `gepa` is optional; all core tests and the local backend run offline.

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/python -m pytest
.venv/bin/ruff check src tests
.venv/bin/mypy src/counterarc
```

### CLI

```bash
counterarc crossplay --env avalon --opponent naive \
  --presets train --genome gen0

counterarc crossplay --env decrypto --opponent naive \
  --presets train --genome gen0

counterarc crossplay --env decrypto --opponent naive \
  --presets holdout --genome gen0 --group-spaces own

counterarc crossplay --env leduc --opponent naive \
  --presets train --genome gen0

counterarc crossplay --env welfare_diplomacy --opponent exploiter \
  --presets triad_3p --genome gen0 --group-spaces own

counterarc evolve --env avalon --backend local --mode crossplay \
  --opponent naive --presets train --generations 3 --run-id exp1

counterarc evolve --env decrypto --backend local --mode crossplay \
  --opponent naive --presets train --generations 3 --run-id exp_decrypto

counterarc evolve --env leduc --backend local --mode crossplay \
  --opponent naive --presets train --generations 3 --run-id exp_leduc

counterarc evolve --env welfare_diplomacy --backend local --mode psro \
  --opponent mixed --presets train --generations 3 --group-spaces own \
  --run-id exp_wdip

counterarc evolve --env avalon --backend gepa --mode psro \
  --presets train --generations 3      # requires: pip install -e '.[gepa]'

counterarc exploit --env avalon --target runs/exp1/champion.json --steps 4
counterarc inspect-archive --run runs/exp1
```

The default `stub` provider is deterministic and is used for smoke tests; use
`--provider gemini|deepseek|openai|lmstudio` for live model validation.

## Environment plugin contract

A plugin provides `reset`, `current_stage`, `participants`, `legal_actions`,
`apply`, `is_terminal`, and `seat_metrics` through the universal protocols in
`counterarc.core`. Optional hooks used by the league are `seat_factions()`,
`winner_side()`, `initial_observations()`, and `sanitizer_for(actor, stage)`.
All domain vocabulary stays behind that boundary.

## GEPA upgrade isolation

`gepa` is imported in exactly one module:
`src/counterarc/optimizers/gepa_backend.py`. It implements the three hooks
upstream expects (`evaluate`, `make_reflective_dataset`, `propose_new_texts`)
and delegates proposals to `MetaHarnessProposer`, so optimization uses GEPA's
Pareto engine without forking the updater. Architecture tests enforce that no
other source file imports `gepa`, and the adapter contract test can run against
either an installed wheel or a local shim.

## Upstream Environment Attributions

- **Avalon (`counterarc.plugins.avalon`)**: Game state machine and rule-based
  baseline agents adapted from
  [jonathanmli/Avalon-LLM](https://github.com/jonathanmli/Avalon-LLM) by
  Jonathan Light, Min Cai, Sheng Shen, and Ziniu Hu (*"AvalonBench: Evaluating
  LLMs Playing the Game of Avalon"*, arXiv:2310.05036; and Light et al.,
  *"Strategist: Self-improvement of LLM Decision Making via Bi-Level Tree
  Search"*, ICLR 2025, arXiv:2408.10635).
- **Decrypto (`counterarc.plugins.decrypto`)**: Simulation engine, wordlist,
  and baseline/prompt conventions reused from
  [facebookresearch/decrypto](https://github.com/facebookresearch/decrypto)
  (Copyright Meta Platforms, Inc. and affiliates, CC-BY-NC 4.0) by Andrei Lupu,
  Timon Willi, and Jakob Nicolaus Foerster (*"The Decrypto Benchmark for
  Multi-Agent Reasoning and Theory of Mind"*, FAIR / University of Oxford,
  arXiv:2506.20664).
- **Leduc Poker (`counterarc.plugins.leduc`)**: Pure-Python Leduc Hold'em
  engine (`rlcard/games/leducholdem/`, `Card`, `LimitHoldemRound`, `rank2int`)
  and rule-based baseline conventions reused from
  [datamllab/rlcard](https://github.com/datamllab/rlcard)
  (commit `d7d0a957baf4cc7225a50522adb0164bf130a9d0`, Copyright (c) 2019 DATA Lab
  at Texas A&M University, MIT License) by Daochen Zha, Kwei-Herng Lai, Yuanpu
  Cao, Songyi Huang, Ruzhe Wei, Junyu Guo, and Xia Hu (*"RLCard: A Toolkit for
  Reinforcement Learning in Card Games"*, arXiv:1910.04376); game formulation
  from Southey et al. (*"Bayes' Bluff: Opponent Modelling in Poker"*, UAI 2005).
- **Welfare Mini-Diplomacy (`counterarc.plugins.welfare_diplomacy`)**:
  Pure-Python DATC Diplomacy adjudicator and Standard Europe map graph adapted
  from [taparkins/pydip](https://github.com/taparkins/pydip) (commit
  `6144170e619af44d20f4eec69a2a5730553d56e3`, Copyright 2017 Aric Parkinson, MIT
  License, implementing Lucas Kruijswijk's *DipMath* adjudication algorithm);
  Welfare Diplomacy voluntary disbanding, cumulative Welfare Points, Root Nash
  Social Welfare, and baseline policies (`SmartDisbandPolicy`,
  `InstantDisbandPolicy`, `ExploiterPolicy`) adapted from
  [mukobi/welfare-diplomacy](https://github.com/mukobi/welfare-diplomacy)
  (commit `60520aaa4661e4c95abfd30ce6483990bb127567`) and
  [hannaherlebach/welfare_diplomacy_baselines](https://github.com/hannaherlebach/welfare_diplomacy_baselines)
  (commit `6657a1ad485166dada1dba3cb09492869e69fb07`, Apache-2.0 License) by
  Gabriel Mukobi, Hannah Erlebach, Niklas Lauffer, Lewis Hammond, Alan Chan, and
  Jesse Clifton (*"Welfare Diplomacy: Benchmarking Language Model Cooperation"*,
  NeurIPS 2023, arXiv:2310.08901).
