# Installation, LLM Providers, & Reproducibility Guide

This guide covers environment setup, multi-provider LLM and neural embedder configuration, decoupled proposer/player model routing, and CounterArc's bit-identical concurrency and reproducibility guarantees.

---

## 1. Installation & Dependencies

CounterArc requires **Python `>= 3.11`** and installs in editable mode via `setuptools`:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'

# Optional: install GEPA backend support (`--backend gepa`)
.venv/bin/pip install -e '.[dev,gepa]'
```

### Runtime & Optional Dependencies ([`pyproject.toml`](../../pyproject.toml))

| Category | Packages | Purpose |
|---|---|---|
| **Core Runtime** | `canonarc>=0.4.0`, `pydantic>=2.0`, `numpy>=1.26`, `scipy>=1.12` | Epistemic world timelines & verification (`canonarc`), frozen IR validation (`pydantic`), exact `ConstraintSpace` vectorization & Sep-CMA-ES (`numpy`), HiGHS LP / SLSQP CCE / Hungarian / binomial tests (`scipy`). |
| **Optional (`gepa`)** | `gepa>=0.1,<0.2` | Enables `--backend gepa` (`GepaEvolutionBackend`); isolated strictly to `src/counterarc/optimizers/gepa_backend.py`. |
| **Development (`dev`)** | `pytest>=8.0`, `pytest-xdist>=3.6`, `ruff>=0.4`, `mypy>=1.10` | Parallel unit/contract testing, linting/formatting (`line-length = 110`), and static type checking. |

---

## 2. LLM Provider Matrix & `.env` Configuration

[`LLMClient`](../../src/counterarc/core/llm.py#L121-L343) supports five providers (plus convenient aliases). Live providers load credentials automatically from a local `.env` file (git-ignored) or process environment variables via `canonarc.extractors.OpenAICompatibleExtractor`:

| `--provider` | Aliases | Environment Variables Read | Default Endpoint / Behavior |
|---|---|---|---|
| **`stub`** *(default)* | `offline`, `deterministic` | None (zero network I/O) | Deterministic JSON responder (`model="stub-json"`). Used for CI, offline smoke tests, silent Leduc CFR+/NashConv runs, and Rung-0 validation. |
| **`openai`** | — | `OPENAI_API_KEY`, optional `OPENAI_BASE_URL` | `https://api.openai.com/v1` (default model `gpt-4o-mini` if `--model` omitted). |
| **`deepseek`** | — | `DEEPSEEK_API_KEY`, optional `DEEPSEEK_BASE_URL` | Delegated via `OpenAICompatibleExtractor.from_deepseek(...)`. |
| **`gemini`** | `google` | `GEMINI_API_KEY` (or `GOOGLE_API_KEY`), optional `GEMINI_BASE_URL` | Delegated via `OpenAICompatibleExtractor.from_gemini(...)` (OpenAI-compatible Gemini endpoint). |
| **`lmstudio`** | `lm-studio` | Optional `LMSTUDIO_BASE_URL`, `LMSTUDIO_API_KEY` | Local server (`http://localhost:1234/v1`, default key `"lm-studio"`). |

### 2.1 Decoupling Player vs. Proposer Models
During `counterarc evolve` and `counterarc exploit`, seat gameplay makes many low-latency turn decisions while genome mutation (`MetaHarnessProposer`) makes occasional high-leverage code/prompt synthesis calls. You can run a fast/local model for gameplay and a frontier reasoning model for genome mutation:

```bash
counterarc evolve \
  --env avalon \
  --mode psro \
  --provider lmstudio --model qwen2.5-14b-instruct \
  --proposer-provider openai --proposer-model gpt-5 \
  --proposer-reasoning-effort high \
  --proposer-max-tokens 16384 \
  --presets train --val-presets val --report-presets holdout \
  --generations 4 --children-per-gen 3 --tune-params \
  --concurrency 4 --run-id avalon_hybrid_psro
```

- Notice `--proposer-timeout` defaults automatically to `240.0s` (vs. `120.0s` for player calls) and `--proposer-max-tokens` defaults to `max(16384, player_max_tokens)` so full 6-slot JSON replacements are never truncated mid-function.

### 2.2 Neural Embedder Configuration (`--embedder-model`)
Plugins implementing `EmbedderAwareEnv` (such as **Decrypto**) and `canonarc` world plugins accept a thread-safe [`CachedEmbedder`](../../src/counterarc/core/llm.py#L352-L422) (`max_cache_size=8192`) built from `--embedder-model`:
- **Offline n-gram default**: Omit `--embedder-model` (or pass `none` / `offline` / `ngram`). Decrypto automatically uses deterministic character 2/3-gram + prefix/substring `lexical_similarity`.
- **LM Studio / Local OpenAI-compatible**: `--embedder-model lmstudio:text-embedding-nomic-embed-text-v1.5` (reads `LMSTUDIO_BASE_URL`, default `http://localhost:1234/v1`).
- **OpenAI**: `--embedder-model openai:text-embedding-3-small` (reads `OPENAI_API_KEY`, `OPENAI_BASE_URL`).
- **Ollama**: `--embedder-model ollama:nomic-embed-text` (reads `OLLAMA_BASE_URL`, default `http://localhost:11434`).

*(Note: When `--embedder-model` has no prefix, `cli.py` defaults the embedder provider to `lmstudio` if `--provider lmstudio`, and `openai` otherwise.)*

---

## 3. Reproducibility, Seeding, & Concurrency Guarantees

CounterArc is engineered so that multi-threading and caching **never alter random draws or trajectory order**:

1. **Order-Independent Hierarchical Seeds**:
   - **Split Deck Seed**: `package.load_presets(deck, count, seed)` shuffles canonical permutations/words deterministically from `--seed`.
   - **Deal Seed**: `deal_seed = base_seed * 100_003 + deal_index * 997` (depends only on `deal_index`, never on which worker thread picks up the deal).
   - **Rotation Seed**: `rotation_seed = deal_seed + rotation_index * 7919`.
   - **Engine RNG**: Every `engine.py` instance owns an isolated `np.random.Generator` / `RandomState` seeded from `preset["seed"]` (preserving Common Random Numbers across duplicate rotations).
   - **Quantal Tie-Set Sampling (`--frontier-mix-tau`)**: `FrontierActionSelector._mix_sample` hashes `SHA-256(f"{mix_seed}:{focal_id}:{step}:{public_history_token}")`—zero global RNG state!
   - **Python Genome Sandbox**: `random` and `time` are excluded from `ALLOWED_MODULES`, so `.py` genome slots are pure deterministic functions of their input dict.
2. **Bit-Identical Concurrency (`--concurrency 1` vs. `--concurrency N`)**:
   - `ParallelMatchExecutor.run` submits deals in index order and collects `[future.result() for future in futures]` in exact input order, while each worker binds a `contextvars`-isolated `InferenceSession` and `ComputeBudget`.
   - Consequently, any offline `--provider stub` (or `temperature=0.0` deterministic endpoint) evaluation produces **bit-identical** deal outcomes, post-mortems, and Pareto frontiers at `--concurrency 1` and `--concurrency 8`.
3. **Provenance Splits & Report Hygiene**:
   - Never tune or select genomes on `holdout` / `report` / `full_240` decks. Use `--presets train --val-presets val --report-presets holdout` so candidate selection occurs on `val` (`split="select"`) while `holdout` is touched **exactly once** for the final champion (`split="sealed_report"`), satisfying Gate 2 of `counterarc build-report`.
