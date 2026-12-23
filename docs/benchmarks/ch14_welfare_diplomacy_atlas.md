# Chapter 14: Understanding the Welfare Diplomacy Benchmark — General-Sum PSRO, Bilateral Hypocrisy, and v2 Atlas

> **Chapter Objectives**
> After reading this chapter, you should be able to:
> 1. Explain how *Welfare Diplomacy* extends CounterArc's benchmark suite from zero-sum games (`avalon`, `decrypto`, `leduc`) into **general-sum $N \ge 3$ strategic diplomacy** with bilateral private channels and summit broadcasts.
> 2. Understand why **stationary PSRO payoff tensors** must not overwrite opposite-faction matrix entries from non-matching opponent seats during `MetaGameLeague.record_evaluation`.
> 3. Trace how **two-tier anti-cipher auditing** (public + bilateral `group` channel Tier A, frozen-listener KL/acrostic/meta-talk Tier B) and CanonArc `ContradictionDetector` catch bilateral-vs-summit hypocrisy and fallback speech before publication.

---

## 14.1 General-Sum Diplomacy & Epistemic Architecture

Unlike the zero-sum pillars in Chapters 11–13, *Welfare Diplomacy* (`src/counterarc/plugins/welfare_diplomacy/`) is a general-sum multi-power negotiation game:

- **Mixed Channels**: Combines public summit announcements (`scope="public"`) with private bilateral negotiations (`scope="group"`).
- **Hypocrisy & Breach Detection**: `WorldMemoryAdapter.ingest_event` wires CanonArc's `ContradictionDetector.detect_commitment_breaches` and `detect_facade_reversals`, surfacing bilateral-vs-summit reversals directly inside each seat's belief updates and critic post-mortems.
- **Stationary $N \ge 3$ League Tensor Fix (`counterarc 0.2.0`)**: In general-sum games, `MetaGameLeague.record_evaluation` updates **only** `(row=focal, col=opponent)` for the faction actually played by `focal_policy_id` (`update_transpose=False` whenever `payoff_kind not in {"zero_sum", "team_zero_sum"}`). The opposing cell `(opponent, focal)` is populated exclusively when `opponent` is actually evaluated as focal in that faction.

---

## 14.2 Clean v2 (`schema_version: 2`, `sealed_report`) Baseline Record

Legacy pre-v2 Welfare Diplomacy artifacts are quarantined under `runs/legacy_v1/`.

| Env | Genome | Hash | Opp | Provider | Split | Deals | U_norm | Delta [95% CI] | p (SF / McN) | Anti-Cipher |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | --- | --- | :---: |
| `welfare_diplomacy` | `gen0-counterarc` | `b0435c9c04a4` | `naive` | `stub` | `sealed_report` | 4 | 0.258 | `+0.076 [+0.076, +0.076]` | `0.1250 / 1.0000` | FAIL *(stub fallback/repeat)* |

Artifact: [`runs/v2_atlas/wd_gen0_holdout_naive.json`](../../runs/v2_atlas/wd_gen0_holdout_naive.json).

> [!NOTE]
> The offline `--provider stub` baseline is intentionally **rejected** by Gate 5 (`anti_cipher.passed == False`: `excessive_speech_fallback_rate`, `codeword_repetition`) in `counterarc build-report`. Run with a live LLM provider to generate production Tier-A/Tier-B-passing tables.

---

## 14.3 Reproducing Live v2 Runs

```bash
# Paired sealed-report cross-play against naive anchor
counterarc crossplay --env welfare_diplomacy --opponent naive --genome gen0 \
  --presets holdout --split sealed_report --group-spaces own \
  --provider openai --model <model> --concurrency 4 \
  --output runs/v2_live/wd_gen0_holdout_naive.json

# Stationary PSRO evolution with Tier-B survivor screening & -log(tokens) cost axis
counterarc evolve --env welfare_diplomacy --mode psro --genome gen0 \
  --presets train --val-presets val --report-presets holdout \
  --generations 4 --children-per-gen 2 --cost-objective \
  --provider openai --model <model> --concurrency 4 \
  --runs-dir runs/v2_live --run-id wd_psro_v2

# Enforce all 6 report integrity gates and emit Markdown tables
counterarc build-report runs/v2_live/*.json --output-md runs/v2_live/report.md
```

---

## Implementation & Artifact Pointers

- Welfare Diplomacy plugin & declarative package: [`src/counterarc/plugins/welfare_diplomacy/plugin.py`](../../src/counterarc/plugins/welfare_diplomacy/plugin.py), [`src/counterarc/plugins/welfare_diplomacy/package.py`](../../src/counterarc/plugins/welfare_diplomacy/package.py)
- General-sum league tensor solver & anti-cipher gates: [`src/counterarc/league/metagame.py`](../../src/counterarc/league/metagame.py), [`src/counterarc/league/anti_cipher.py`](../../src/counterarc/league/anti_cipher.py)
- Automated 6-gate report pipeline: [`src/counterarc/suite/report.py`](../../src/counterarc/suite/report.py), [`scripts/generate_benchmark_tables.py`](../../scripts/generate_benchmark_tables.py)

---

**Previous**: [Chapter 13 — Understanding the Leduc Hold'em Benchmark: An Intuitive Guide to Poker EV, Exact Nash Oracles, and Final Results](ch13_leduc_benchmark_atlas_and_metrics.md) | **Back to Start**: [Preface & Overview](../textbook/README.md)
