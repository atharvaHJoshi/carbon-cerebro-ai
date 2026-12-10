# Green Model Advisor (GMA)

> An intelligent, carbon-aware LLM inference middleware that decides **how much computation a prompt actually needs** before running it — then measures the savings against an unoptimized baseline.

This document is a detailed, implementation-level walkthrough of the project. It explains **what problem we are solving, why it matters, how the system is built, how each module works (with codebase references), and how this maps to real industry use**. It is written so the design, AIML/GenAI, backend/SDE, and system-thinking decisions are all visible in one place.

---

## 1. What this project is

**One-line summary**

Green Model Advisor is a FastAPI + React middleware platform that sits between an AI application and LLM backends, optimizes the request (prune/compress/route/plan), executes it on the chosen backend, and reports measured quality/cost/latency/energy/carbon deltas versus a baseline.

**What it does (end-to-end)**

1. Accepts a prompt (and optional conversation history).
2. Analyzes the prompt (intent, domain, complexity, reasoning/context needs).
3. Reduces unnecessary work (token pruning, context compression).
4. Selects an execution configuration (LoRA adapter, layer/early-exit plan, model).
5. Routes using multi-objective scoring (quality, carbon, energy, cost, latency, resource).
6. Executes on a backend (real tiny transformer, simulator, or optional remote API).
7. Estimates/measures energy + carbon + cost + latency + quality.
8. Compares with an unoptimized baseline and persists analytics.
9. Shows the result and explanation in a React dashboard.

**What makes it different from “just calling an LLM API”**

- It treats inference as a **systems optimization problem**, not only a model call.
- It makes the “green” claim **measurable** (delta vs baseline), not aspirational.
- It exposes **explainable decisions** (why this model/config was selected).
- It supports **pluggable backends** (real local model / simulator / remote).
- It includes a **from-scratch numpy transformer** to demonstrate real model internals.

---

## 2. The real problem we are solving

### 2.1 The core industry problem

Most LLM applications use a fixed, oversized inference path:

- every prompt goes to the same large model,
- full prompt + full chat history is sent,
- full model depth is executed,
- no carbon/energy/cost-aware decision is made per request,
- no measurement of “was this much compute actually needed?”.

This creates four practical issues:

1. **Wasted compute** – simple prompts consume heavy-model resources.
2. **Higher cost** – token and model costs scale with unnecessary input/output/compute.
3. **Higher latency** – larger models and longer contexts slow responses.
4. **Higher environmental impact** – energy and carbon increase with avoidable computation.

### 2.2 Why this is hard

You cannot just “use a smaller model always” because quality drops on complex tasks. The real challenge is:

> **Minimize computation while preserving acceptable response quality for *this specific request*.**

That requires per-request decisions based on prompt characteristics, constraints, and trade-offs.

### 2.3 The main issues our system addresses

| Main issue | Why it happens | How GMA solves it |
|---|---|---|
| Over-computation for easy prompts | Static model/config for all requests | Prompt intelligence + multi-objective routing + strategy autoswitch |
| Long prompts waste tokens | Users include filler/redundant text | Dynamic token pruning (RQ1) |
| Long chat history inflates context | Full history resent every turn | Context compression with relevance + MMR redundancy removal (RQ2) |
| Wrong specialization for domain | One generic config used everywhere | Adaptive LoRA adapter selection with confidence fallback (RQ3) |
| Full depth used when not needed | No early-exit planning | Layer-wise execution planning / early exit (RQ4) |
| “Green AI” claims are vague | No baseline comparison | Baseline counterfactual + measured delta metrics |
| Decisions are opaque | No reasoning trail | Explainability payload (decision path, reasons, scores) |
| Hard to evaluate impact | No stored metrics | SQLite persistence + analytics endpoints + dashboard |

---

## 3. What we focus on (project focus)

This project is intentionally focused on **inference-time optimization middleware** (system layer), not training a frontier LLM.

### Primary focus

- **Sustainable inference orchestration**: choose the minimum useful compute.
- **Measured impact**: tokens/latency/energy/carbon/cost/quality deltas.
- **Explainable decision-making**: transparent routing and optimization reasons.
- **Production-style backend engineering**: clean API contracts, modular services, persistence, tests.
- **Practical GenAI system design**: model-agnostic optimization layer that can sit in front of real models.

### What we are NOT claiming

- We are not claiming a new SOTA foundation model.
- We are not claiming exact real-world carbon for every provider without telemetry.
- We are not claiming the simulator is a real LLM’s semantic brain.
- We *do* claim a working optimization/routing/measurement framework, and a real from-scratch local transformer (`tinygpt`) for actual execution/demonstration.

---

## 4. High-level solution (how our system solves the problem)

GMA solves the problem with a **“measure -> optimize -> route -> execute -> compare”** pipeline.

### Core idea

For each request, compute an execution plan that is “good enough” in quality but cheaper in compute:

- shrink input (prune + compress),
- pick specialization (adapter),
- pick depth (early exit/layer plan),
- pick model/config by weighted objectives,
- run it,
- compare with baseline.

### Why this works

- LLM cost/latency/energy correlate strongly with tokens and model size/depth.
- Not all prompts require maximum-capability inference.
- A policy layer can make per-request trade-offs better than a static default.

---

## 5. Architecture (end-to-end)

```text
                User / AI App / React Dashboard
                               │
                               ▼
                    FastAPI API (app/api/*)
                               │
                               ▼
             services/orchestrator.run_generate()   ← pipeline brain
                               │
     ┌──────────┬──────────┬──────────┬──────────┬──────────┐
     ▼          ▼          ▼          ▼          ▼          ▼
 analysis    pruning    context     lora     early_exit   router
 (intent/    (RQ1 token  (RQ2 hist.  (RQ3     (RQ4 layer  (multi-
 domain/     trimming)   compress)   adapter) plan)       objective)
     └──────────┴──────────┴──────────┴──────────┴──────────┘
                               │
                               ▼
                    Backend execution (pluggable)
                 ┌──────────────┼──────────────┐
                 ▼              ▼              ▼
          tinygpt (real)   simulator      remote (optional)
          numpy GPT        deterministic  OpenAI/vLLM-style API
                               │
                               ▼
             carbon/energy/cost/quality measurement + baseline delta
                               │
                               ▼
                   SQLite persistence + analytics + dashboard
```

### Design principles

- **Modular**: each optimization is an independent module (`app/core/*`).
- **Explainable**: decisions return structured reasons.
- **Measurable**: every optimized run is compared to a baseline.
- **Swappable backends**: orchestration does not depend on one model provider.
- **Testable**: core logic is pure/deterministic and covered by pytest.
- **Offline-friendly**: core demo works locally (simulator + tinygpt + sqlite).

---

## 6. Codebase map (implementation layout)

```text
app/
  main.py                     # FastAPI bootstrap, CORS, startup, serves dashboard
  config.py                   # all tunables (weights, grid factors, budgets, thresholds)
  schemas.py                  # Pydantic request contracts
  database.py                 # SQLAlchemy models + session + persistence
  tokenizer.py                # token counting (tiktoken + fallback)

  api/
    router_main.py            # mounts all route modules
    routes_generate.py        # /api/generate, /api/generate/baseline, /api/estimate
    routes_models.py          # /api/models, /api/adapters, /api/regions, /api/catalog
    routes_benchmark.py       # /api/benchmark/run
    routes_analytics.py       # /api/analytics/*
    routes_health.py          # /health

  core/                       # optimization + intelligence engines
    analysis.py               # prompt intelligence (intent/domain/complexity/features)
    pruning.py                # RQ1 dynamic token pruning
    context.py                # RQ2 context compression (MMR + relevance)
    lora.py                   # RQ3 adapter selection
    early_exit.py             # RQ4 layer planning / confidence curves
    router.py                 # multi-objective scoring + explanation
    carbon.py                 # energy/carbon estimation model
    embeddings.py             # offline deterministic hashed embeddings
    evaluation.py             # quality/ROUGE-like/heuristic evaluation

  backends/
    base.py                   # backend interface + normalized result
    tinygpt.py                # real from-scratch numpy transformer
    tinygpt_backend.py        # backend adapter for tinygpt
    simulator.py              # deterministic simulated backend
    remote.py                 # optional remote model API backend

  services/
    orchestrator.py           # full pipeline (the brain)
    baseline.py               # unoptimized baseline execution
    benchmark.py              # scenario benchmarking harness
    analytics.py              # aggregate metrics/timeseries/records

frontend/                     # React + Vite dashboard (autoswitch UI)
  src/App.jsx                 # UI + local autoswitch logic + API integration
  src/api.js                  # API client
  src/styles.css              # responsive UI styling
  vite.config.js              # dev proxy + build to app/static
```

---

## 7. How we built it (build process)

This is the practical build sequence we followed. It also explains the engineering reasoning behind each step.

### Step 1 — Defined the problem and measurable success criteria
Before coding, we fixed the core question:

- *Can we reduce inference computation/carbon while keeping acceptable quality?*

Success criteria (measurable):
- token reduction %
- latency reduction %
- energy reduction %
- carbon reduction %
- cost reduction %
- quality retained (or bounded drop)
- explainable decision for every request

This shaped the whole system: every feature must produce observable metrics.

### Step 2 — Designed modular architecture (core vs backend vs services vs API)
We split the codebase by responsibility:

- `app/core/` = pure optimization/ML logic (testable, reusable)
- `app/backends/` = model execution adapters (swappable)
- `app/services/` = orchestration/business flow
- `app/api/` = HTTP contracts
- `app/database.py` = persistence
- `frontend/` = user-facing dashboard

Reason: this avoids “ML logic trapped inside route handlers” and makes the system interview/demo friendly and production-like.

### Step 3 — Implemented configuration and contracts first
- `app/config.py` defines tunables (grid intensities, pruning budgets, routing weights, thresholds, model profiles).
- `app/schemas.py` defines request contracts (`GenerateRequest`, `BaselineRequest`, etc.).

Reason: stable contracts make API, UI, and tests align early.

### Step 4 — Built prompt intelligence (the decision input)
Implemented `app/core/analysis.py` to extract:
- intent
- domain scores
- complexity
- required context
- reasoning requirement

Reason: routing/optimization without request understanding is blind.

### Step 5 — Built optimization modules (RQ1–RQ4)
Implemented each as an independent engine:
- `pruning.py` (RQ1)
- `context.py` (RQ2)
- `lora.py` (RQ3)
- `early_exit.py` (RQ4)

Reason: each research question becomes a testable unit with clear I/O.

### Step 6 — Built carbon/energy model and router
- `core/carbon.py` estimates energy/carbon from token usage, model profile, latency, grid intensity.
- `core/router.py` scores candidate plans with multi-objective weights and constraints.

Reason: sustainability-aware decisions need a common scoring layer.

### Step 7 — Added backend abstraction + 3 backends
- `backends/base.py` defines a uniform interface.
- `simulator.py` gives deterministic offline execution.
- `tinygpt.py` + `tinygpt_backend.py` provide a real local transformer.
- `remote.py` supports optional real API/vLLM-style models.

Reason: demonstrates both systems design (abstraction) and ML depth (real model path).

### Step 8 — Built orchestrator (the pipeline brain)
`services/orchestrator.py` wires everything in order:
analyze -> prune -> compress -> select adapter -> plan layers -> route -> execute -> measure -> evaluate -> persist -> return explanation + delta.

Reason: this is the product core; the API should be thin.

### Step 9 — Added baseline + benchmark + analytics
- `baseline.py` runs unoptimized counterfactual.
- `benchmark.py` runs scenario batches.
- `analytics.py` aggregates savings/quality/latency.

Reason: “green improvement” only has meaning against baseline.

### Step 10 — Exposed REST API
`app/api/*` exposes generate, baseline, catalog, benchmark, analytics, health endpoints.

### Step 11 — Built React dashboard and autoswitch UI
`frontend/src/App.jsx` provides:
- prompt input
- mode selection (Auto/Eco/Balanced/Quality/Manual)
- local prompt analysis + autoswitch recommendation
- result/metrics/explanation visualization
- baseline-vs-optimized comparison
- cumulative analytics

### Step 12 — Integrated frontend + backend efficiently
- Vite builds to `app/static`
- FastAPI serves UI at `/dashboard/` (same origin as API)
- Vite dev server proxies `/api` to FastAPI for local dev
- `VITE_API_BASE` supports split deployment if needed

### Step 13 — Tested and validated
- pytest suite for API/core/orchestrator/backends
- manual API checks (`/health`, `/api/generate`, dashboard serving)

---

## 8. End-to-end request lifecycle (detailed)

### 8.1 API entry

`POST /api/generate` (`app/api/routes_generate.py`) receives a `GenerateRequest` and calls:

```python
out = run_generate(req, db=db)
out["comparison"]["delta"] = compute_delta(out["result"]["structured_metrics"], out["comparison"]["baseline"])
return out
```

This keeps the route thin and puts business logic in the orchestrator.

### 8.2 Orchestrator pipeline (`app/services/orchestrator.py`)

`run_generate()` performs these steps:

1. **Prompt intelligence**
   - Uses `analyze_conversation()` if history exists, else `analyze_prompt()`.
   - Produces structured signals (`intent`, `top_domain`, `complexity`, `required_context`, etc.).

2. **Token pruning (RQ1)**
   - `prune_prompt(req.prompt)` returns `optimized_prompt`, removed spans, retention/compression.
   - Skipped when `use_pruning=false`.

3. **Context compression (RQ2)**
   - `compress_context(req.history, query=optimized_prompt)` keeps relevant non-redundant messages within budget.
   - Skipped when no history or disabled.

4. **Adapter selection (RQ3)**
   - `select_adapter(optimized_prompt)` ranks LoRA adapters by domain/semantic/keyword signals.
   - Falls back to base model when confidence is below floor.
   - User can force adapter via request.

5. **Layer planning (RQ4)**
   - `plan_layers(pi, total_layers, strategy=req.strategy)` computes how much depth to run.
   - Uses complexity-aware fidelity curve and confidence threshold.

6. **Routing (multi-objective)**
   - `route(...)` evaluates candidate model/configs.
   - Scores by quality/carbon/energy/cost/latency/resource using weights and constraints.
   - Returns selected candidate + runner-up + explanation.

7. **Execution**
   - Picks backend via `_backend_for(selected_model, req.use_early_exit)`.
   - Builds execution input (compressed context + optimized prompt).
   - Runs backend.

8. **Measurement**
   - Estimates carbon/energy with `energy_for_tokens_constants()` + `estimate_carbon()`.
   - Computes cost using per-model token cost map.
   - Applies adapter overhead when relevant.

9. **Quality evaluation**
   - If reference answer exists: evaluate against reference (`evaluate_response`).
   - Else: use modeled quality from routing/layer plan (and still compute evaluation metadata).

10. **Persist + respond**
    - Saves `RequestRecord` (if enabled).
    - Returns prompt intelligence, optimization details, plan, decision, result metrics, baseline comparison, explanation.

### 8.3 Baseline comparison

The optimized result is compared to a baseline (unoptimized path / counterfactual). The API returns deltas like:
- token reduction %
- latency change %
- energy change %
- carbon change %
- cost change %

This is the evidence behind “greener”.

---

## 9. Detailed module-by-module implementation (AIML + GenAI + systems)

This section explains the actual logic implemented in code.

### 9.1 Prompt Intelligence — `app/core/analysis.py` (AIML feature engineering + intent/domain inference)

**Purpose:** convert raw prompt text into machine-usable decision signals.

**How it works (code-level):**
- Tokenizes/normalizes text and computes lexical features in `_features()`:
  - word/unique counts, rare-word ratio
  - code indicators (regex for code tokens/patterns)
  - math symbol count
  - question marks / sentence count
  - average word length, uppercase ratio, numeric density
- Detects intent in `detect_intent()` using weighted pattern/keyword cues (`INTENT_PATTERNS`, `_INTENT_WEIGHT`).
- Scores domain by lexicon overlap across `DOMAIN_KEYWORDS` (software, finance, medical, legal, math, science, etc.).
- Computes complexity (0..1) from features + intent + domain + reasoning cues and maps to level (`low/medium/high`).
- Estimates `required_context` and `reasoning_required`.
- Returns a structured `PromptIntelligence` dataclass (`to_dict()` for API/UI).

**Why this matters:** this is the “perception” layer of the system. Pruning, context budget, adapter routing, layer depth, and model routing all depend on it.

**AIML concepts demonstrated:** feature engineering, heuristic NLP classification, rule-based scoring, explainable signal extraction.

### 9.2 Dynamic Token Pruning — `app/core/pruning.py` (RQ1)

**Purpose:** remove low-value tokens from the prompt before inference to reduce input tokens/cost/energy.

**How it works:**
- Splits prompt into chunks (`split_word_chunks`).
- Scores each chunk with `_importance()` using:
  - stopword/common-word penalties
  - positional signal (instruction tail gets weight)
  - cue/action-word boosts (`explain`, `summarize`, `code`, etc.)
  - rare token boost
  - entity/number preservation
  - code identifier preservation (snake_case/camelCase/code tokens)
  - punctuation/whitespace penalty
- Protects important spans:
  - explicit protected substrings (if provided)
  - instruction-like lines (`task:`, `system`, `user`, etc.)
- Applies removal budget (`MAX_PRUNE_RATIO`) and keep-floor (`MIN_PRUNE_KEEP`).
- Reconstructs pruned prompt and returns metrics (`PruneResult`): original/pruned tokens, retention, compression ratio, removed spans, reasons.

**Safety guard:** if prompt is too short (< 8 chunks), pruning is skipped.

**Why this matters:** input tokens directly affect prefill cost/latency/energy. Pruning gives immediate savings before model execution.

**AIML/GenAI relevance:** prompt optimization / context efficiency for LLM inference.

### 9.3 Intelligent Context Compression — `app/core/context.py` (RQ2)

**Purpose:** keep only the most relevant conversation history for the current query.

**How it works:**
- Converts history into `Message` objects.
- Embeds query and each message using offline embeddings (`cached_embed`, `embed_many`).
- Computes relevance (cosine similarity to query).
- Uses **MMR (Maximal Marginal Relevance)** (`mmr_scores`) to balance:
  - relevance to query
  - diversity / non-redundancy among selected messages
- Selects messages under token budget (`DEFAULT_CONTEXT_BUDGET`) and top-k limit.
- Trims sentences (if needed) to fit budget.
- Falls back to an extractive summary when budget is too tight.
- Returns `ContextResult` with kept/dropped messages, relevance scores, retention, reasons.

**Why this matters:** chat apps resend history repeatedly; context compression reduces prompt size while preserving important information.

**AIML concepts demonstrated:** embeddings, cosine similarity, MMR ranking, extractive summarization fallback.

### 9.4 Offline Embeddings — `app/core/embeddings.py` (supporting NLP component)

**Purpose:** provide deterministic, local semantic vectors with no external model download.

**How it works (design):**
- Hashing-based character/token n-gram style embedding (lightweight semantic approximation).
- LRU-cached embedding for repeated strings (`cached_embed`).
- Cosine similarity utilities used by context compression and adapter selection.

**Why this matters:**
- keeps system offline and reproducible
- fast enough for request-time decisions
- avoids dependency on external embedding APIs for the core pipeline

**Engineering trade-off:** not as semantically rich as transformer embeddings, but deterministic and cheap (good for routing/compression heuristics).

### 9.5 Adaptive LoRA Adapter Selection — `app/core/lora.py` (RQ3)

**Purpose:** choose a domain-specialized adapter (or fallback to base) for better quality/cost trade-off.

**How it works:**
- Maintains `ADAPTER_CATALOG` (code, finance, medical, legal, math, science, general, etc.) with:
  - domain
  - keywords
  - prototype description (`proto`)
- For a query, computes blended score per adapter:
  - domain belief score (from analysis)
  - semantic similarity (query embedding vs adapter prototype embedding)
  - keyword overlap
  - small base reward for general fallback behavior
- Ranks candidates, computes confidence/margin.
- Applies confidence floor (`LORA_MIN_CONFIDENCE`):
  - below floor -> fallback to base model (no adapter)
  - above floor -> select top adapter
- Returns `LoRADecision` with candidates, scores, reasons.

**Why this matters:** domain adaptation can improve response quality without always using a bigger model.

**GenAI/PEFT relevance:** LoRA/adapter routing, domain specialization, confidence-based fallback.

### 9.6 Layer-wise Computation Optimization — `app/core/early_exit.py` (RQ4)

**Purpose:** avoid running full model depth when a simpler prompt can be answered earlier.

**How it works:**
- `plan_layers()` takes prompt intelligence + total layers + strategy (`full/auto/minimal`).
- Uses a complexity-aware fidelity curve (`_fidelity_curve`) to estimate quality retention vs depth.
- Simulates confidence growth across layers and picks exit layer when threshold is reached (`EARLY_EXIT_CONFIDENCE`).
- Supports:
  - `full`: run all layers
  - `auto`: early exit when confidence is sufficient
  - `minimal`: aggressive floor
- Returns `LayerPlan` (layers to run/saved, expected quality factor, time saved, reasons).

**Real-model integration:** for `tinygpt`, the backend can actually execute with early exit; `note_measured_exit()` updates the plan with measured values.

**Why this matters:** depth is compute. Skipping unnecessary layers saves time/energy.

**AIML/LLM systems relevance:** adaptive computation, early-exit inference, quality-compute trade-off.

### 9.7 Multi-objective Router + Explainability — `app/core/router.py`

**Purpose:** choose the best execution configuration under quality/carbon/energy/cost/latency/resource trade-offs.

**How it works:**
- Builds candidate plans (`candidates_for_request`) across model options.
- For each candidate computes:
  - estimated quality (capability * task fit * complexity penalty * layer ratio * adapter effect)
  - energy/carbon estimate (via carbon engine)
  - latency estimate (prefill + decode + overhead)
  - cost estimate
  - resource score
- Applies constraints (`_constraint_filter`): min quality, max carbon, max latency, max cost, excluded models.
- Normalizes metrics and computes weighted score (`_normalise` + weighted sum).
- Selects best candidate and runner-up.
- Builds explanation (`build_explanation`) including:
  - reasons
  - decision path (analysis -> pruning -> context -> adapter -> layer -> carbon -> decision)
  - constraints/weights
  - alternatives

**Why this matters:** this is the decision policy engine. It makes the system “intelligent” and auditable.

**SDE/backend relevance:** policy-driven routing, configurable weights, deterministic scoring, explainable outputs.

### 9.8 Carbon & Energy Estimation — `app/core/carbon.py`

**Purpose:** convert execution plan/token usage into energy and carbon estimates.

**How it works (implementation concept):**
- Maintains model energy profiles (`ModelEnergyProfile`) and per-model constants (in/out token energy, power, TPS etc.).
- Estimates energy for prefill + decode tokens and scales by layer usage (`layers_ratio`) where applicable.
- Converts energy to carbon using grid intensity (region-specific kgCO2/kWh from config).
- Returns structured estimate (energy_kwh, carbon_kg, grid region/intensity, method).

**Why this matters:** enables carbon-aware routing and measurable sustainability reporting.

**Important honesty note:** this is an estimation model (calibrated/constants + runtime factors), not a universal ground-truth meter for all providers. That’s why the project emphasizes *relative delta vs baseline* and transparent assumptions.

### 9.9 Evaluation — `app/core/evaluation.py`

**Purpose:** score response quality and provide evaluation metadata.

**How it works:**
- Supports reference-based evaluation when a reference answer is provided.
- Includes heuristic/overlap style metrics (token overlap / ROUGE-like behavior) and response-quality scoring.
- Returns latency/token-aware evaluation payload used in result and analytics.

**Why this matters:** optimization is only useful if quality is preserved. This closes the loop.

### 9.10 Backends (execution layer) — `app/backends/*`

#### `base.py` (abstraction)
Defines a common backend interface and normalized result structure (text, tokens in/out, latency, depth used, measured metadata).

**Why this matters:** orchestrator stays model-agnostic (clean architecture / dependency inversion).

#### `tinygpt.py` + `tinygpt_backend.py` (real local transformer)
- A small GPT-style transformer implemented from scratch in numpy (training/inference logic in codebase).
- Supports real local generation and early-exit behavior.
- This proves the project is not only “API orchestration”; it includes model-internal understanding.

**AIML depth shown:** transformer inference flow, tokenization/generation loop, layer-wise execution, early exit.

#### `simulator.py` (deterministic simulator)
- Produces deterministic outputs/metrics for model configs.
- Useful for reproducible demos, tests, and pipeline validation without external API dependency.

#### `remote.py` (optional real LLM API)
- Adapter for remote model calls (OpenAI/vLLM-style pattern).
- Lets the same optimization pipeline run against real hosted models when configured.

**Backend design benefit:** same request pipeline, different execution providers.

### 9.11 Orchestration service — `app/services/orchestrator.py` (system brain)

**Purpose:** central coordinator for the full decision + execution + measurement pipeline.

**Key implementation details:**
- Maintains baseline model and layer reference constants.
- Chooses backend based on model (`_backend_for`).
- Builds execution prompt from optimized prompt + compressed history (`build_execution_prompt`).
- Computes measured metrics bundle:
  - tokens in/out/original/saved/reduction ratio
  - latency, depth used
  - energy/carbon/cost
  - grid region/intensity
  - quality score
- Persists request record to DB (`RequestRecord`).
- Returns a rich response payload:
  - `prompt_intelligence`
  - `optimizations`
  - `execution_plan`
  - `decision`
  - `result`
  - `comparison` (baseline + delta)
  - `explanation`

**Why this matters:** this is the “agentic orchestrator” / workflow engine of the product.

### 9.12 Baseline and Benchmark services

#### `services/baseline.py`
Runs the same request without optimizations (full input/context/depth, default baseline model path) and stores/measures metrics.

**Purpose:** fair counterfactual for impact measurement.

#### `services/benchmark.py`
Runs batch scenarios and aggregates improvements across multiple prompts/use cases.

**Purpose:** demonstrates consistent savings, not one cherry-picked example.

### 9.13 Analytics service — `app/services/analytics.py`

**Purpose:** aggregate and expose system-level impact.

Provides:
- summary totals/averages (tokens saved, energy saved, carbon saved, avg latency/quality)
- timeseries metrics
- recent requests
- benchmark run summaries

**Why this matters:** turns the project into an observable platform, not just a one-off script.

### 9.14 Persistence layer — `app/database.py`

**Purpose:** store request-level and benchmark-level records for auditability and analytics.

**Stores (conceptually):**
- prompt/model/adapter
- prune/context/layer ratios
- tokens/latency/energy/carbon/cost/quality
- grid region
- response/explanation/metrics JSON

**Why this matters:** supports reproducibility, dashboards, and feedback/continuous improvement.

### 9.15 API layer — `app/api/*`

**Purpose:** clean REST interface for UI and integrations.

Main endpoints:
- `POST /api/generate` – optimized run + baseline comparison
- `POST /api/generate/baseline` – baseline only
- `POST /api/estimate` – legacy carbon estimate
- `GET /api/models`, `/api/adapters`, `/api/regions`, `/api/catalog`
- `GET /api/analytics/summary`, `/timeseries`, `/requests`, `/benchmarks`
- `POST /api/benchmark/run`
- `GET /health`

**SDE practices shown:** schema validation, modular routers, thin controllers, service delegation, consistent JSON responses.

### 9.16 Frontend (React) — `frontend/src/App.jsx`

**Purpose:** interactive demo and control panel for the middleware.

**What the UI does:**
- collects prompt and options (mode, region, model, max tokens)
- performs local prompt analysis for instant feedback (`analyzePromptLocally`)
- computes autoswitch config (`pickAutoConfig` / `configForMode`)
- calls backend (`/api/generate`, `/api/generate/baseline`, `/api/models`, `/api/regions`, `/api/analytics/summary`)
- renders:
  - response
  - metrics cards (carbon, energy, latency, tokens)
  - optimized-vs-baseline comparison
  - explanation/reasons/decision path
  - cumulative analytics

**Autoswitching logic (frontend):**
- estimates complexity/intent from prompt text
- chooses mode config:
  - Eco for short/simple prompts (carbon-heavy weights, lower max tokens)
  - Balanced for medium prompts
  - Quality for complex/code/reasoning prompts
- in Auto mode, backend still makes final routing decision (source of truth), while UI steers with weights/strategy/constraints

This is a practical example of **human-in-the-loop + policy-assisted GenAI orchestration UX**.

---

## 10. Autoswitching (how it works in this project)

You asked for autoswitching logic specifically. There are two layers:

### 10.1 Frontend autoswitch (UX/policy assist)

In `frontend/src/App.jsx`:

- `analyzePromptLocally(prompt)` computes a lightweight local signal:
  - word/char count
  - code-like / reasoning-like / creative / short-fact flags
  - complexity score and level (`low/medium/high`)
- `pickAutoConfig(signal, models)` chooses a config:
  - **Eco**: low complexity/short prompt -> `strategy=minimal`, carbon/energy-heavy weights, smaller max tokens
  - **Balanced**: medium complexity -> mixed weights
  - **Quality**: high complexity/code/reasoning -> `strategy=full`, quality-heavy weights, larger max tokens
- UI displays the selected plan and reason ("Autoswitch active" card).
- User can override with Manual mode.

This gives immediate feedback and controllability.

### 10.2 Backend routing (actual decision engine)

Even when UI suggests a mode, the backend (`core/router.py` + `services/orchestrator.py`) makes the final decision using:
- prompt intelligence
- pruning/context/layer results
- model profiles
- energy/carbon estimates
- constraints and weighted objectives

This separation is important:
- frontend autoswitch = fast user guidance
- backend router = authoritative optimization decision

---

## 11. How frontend and backend are integrated (efficiently)

### 11.1 Production integration (recommended)

- React is built by Vite into `app/static/`.
- FastAPI mounts static assets at `/dashboard/` (`app/main.py`).
- Browser `GET /` redirects to `/dashboard/` (HTML clients), while JSON clients still receive API info.
- React calls API using same-origin relative paths (`frontend/src/api.js`, base `''`).

**Why efficient:**
- one origin => no CORS preflight in normal use
- no extra proxy hop
- single deployable service for demo/internal tool

### 11.2 Development integration

- FastAPI runs on `localhost:8000`.
- Vite dev server runs separately and proxies `/api`, `/health`, `/openapi.json` to FastAPI (`frontend/vite.config.js`).

**Why efficient for dev:**
- hot reload for UI
- backend remains source of truth
- no CORS complexity for browser

### 11.3 Optional split deployment

- Set `VITE_API_BASE` to point frontend to another backend origin.
- FastAPI CORS middleware is enabled for this case.

---

## 12. API (quick reference)

### Core endpoints

- `POST /api/generate` — optimized inference + baseline delta + explanation
- `POST /api/generate/baseline` — unoptimized baseline run
- `POST /api/estimate` — legacy carbon estimate
- `GET /api/models` — model catalog
- `GET /api/adapters` — LoRA adapter catalog
- `GET /api/regions` — grid regions/intensities
- `GET /api/catalog` — router overview
- `POST /api/benchmark/run` — benchmark scenarios
- `GET /api/analytics/summary` — aggregate savings
- `GET /api/analytics/timeseries` — chart data
- `GET /api/analytics/requests` — request history
- `GET /health` — health check
- `GET /docs` — Swagger UI

### Example request (`/api/generate`)

```json
{
  "prompt": "Explain how caching can reduce energy use in an LLM application.",
  "max_tokens": 160,
  "use_pruning": true,
  "use_context_compression": true,
  "use_early_exit": true,
  "use_lora": true,
  "strategy": "auto",
  "region": "IND",
  "weights": {"quality": 0.35, "carbon": 0.25, "energy": 0.1, "cost": 0.1, "latency": 0.1, "resource": 0.1},
  "constraints": {"min_quality": 0.6},
  "save_record": true
}
```

### Example response shape (simplified)

```json
{
  "prompt_intelligence": {"intent": "...", "top_domain": "...", "complexity": 0.42},
  "optimizations": {"token_pruning": {"...": "..."}, "context_compression": {"...": "..."}, "layer_optimization": {"...": "..."}},
  "execution_plan": {"model": "llama-3-8b", "adapter": "lora-general", "layers_to_run": 20},
  "decision": {"selected": {"model": "..."}, "explanation": {"reasons": ["..."], "decision_path": ["..."]}},
  "result": {"response": "...", "structured_metrics": {"carbon_g": 0.12, "energy_kwh": 0.0001, "latency_ms": 420, "quality_score": 0.82}},
  "comparison": {"baseline": {"...": "..."}, "delta": {"carbon_change_pct": -28.5, "token_reduction_pct": 22.1}}
}
```

---

## 13. How this helps in real industries (practical use cases)

This tool is useful wherever LLM usage is high-volume, cost-sensitive, latency-sensitive, or sustainability-sensitive.

### 13.1 Customer support copilots (B2C/B2B SaaS)
**Problem:** huge volume of repetitive/simple queries sent to expensive models.
**How GMA helps:**
- routes simple FAQs to cheaper/smaller configs
- compresses long chat histories
- keeps high-quality models for complex/escalation cases
**Impact:** lower cost per ticket, faster responses, reduced energy/carbon.

### 13.2 Enterprise internal knowledge assistants
**Problem:** employees ask mixed-difficulty questions; context windows grow large.
**How GMA helps:**
- context compression for long threads/docs chats
- domain adapter routing (legal/finance/software)
- auditable decision logs
**Impact:** cost control + governance + consistent performance.

### 13.3 Software engineering assistants / DevOps copilots
**Problem:** code prompts vary from trivial to deep debugging.
**How GMA helps:**
- detects code intent/domain
- uses code adapter / higher-quality route only when needed
- tracks latency and token savings
**Impact:** better cost-performance for developer tooling.

### 13.4 EdTech tutoring assistants
**Problem:** many short questions, occasional complex reasoning.
**How GMA helps:**
- autoswitch to eco mode for short factual prompts
- escalate to quality mode for reasoning/explanations
**Impact:** scalable tutoring with lower infra cost.

### 13.5 Regulated industries (finance/health/legal) with AI gateways
**Problem:** need explainability, policy controls, and cost governance.
**How GMA helps:**
- explicit routing constraints (min quality, max latency/cost/carbon)
- explainable decision path
- request-level audit records
**Impact:** safer and more transparent LLM operations.

### 13.6 Platform teams / AI gateways (multi-tenant GenAI platform)
**Problem:** multiple teams use LLMs inefficiently with no central optimization.
**How GMA helps:**
- centralized inference policy layer
- per-request optimization and analytics
- model/backend abstraction
**Impact:** FinOps + GreenOps for GenAI.

---

## 14. Why this project is strong (skills demonstrated)

### 14.1 AIML / ML systems
- feature engineering and prompt classification (`analysis.py`)
- embedding-based relevance and MMR (`embeddings.py`, `context.py`)
- heuristic scoring/ranking policies (`router.py`, `lora.py`)
- adaptive computation / early exit (`early_exit.py`, `tinygpt.py`)
- evaluation mindset (quality vs savings trade-off)

### 14.2 GenAI / LLM engineering
- prompt optimization (pruning)
- context window management (compression)
- LoRA adapter routing (PEFT-aware design)
- model selection/routing across capabilities
- explainable GenAI inference decisions

### 14.3 Agentic AI / orchestration thinking
- orchestrator pipeline acts as an autonomous decision workflow:
  analyze -> plan -> route -> execute -> evaluate -> log
- policy-based decisions with constraints and fallback behavior
- observable traces (decision reasons, metrics, records)

### 14.4 Backend / SDE / platform engineering
- FastAPI service design with clean routers/schemas
- modular architecture and separation of concerns
- SQLAlchemy persistence and analytics queries
- backend abstraction and pluggable execution providers
- test coverage (pytest) and reproducible local setup
- frontend-backend integration (same-origin prod, proxied dev)

---

## 15. How to run the project

### 15.1 Backend + built dashboard (single process)

```bash
cd /home/aathi/Documents/CODING_PROJECTS/green-model-advisor
./venv/bin/python run.py
```

Open:
- `http://localhost:8000/` (dashboard)
- `http://localhost:8000/docs` (Swagger)
- `http://localhost:8000/health` (health)

### 15.2 Frontend dev mode (hot reload)

Terminal 1:
```bash
cd /home/aathi/Documents/CODING_PROJECTS/green-model-advisor
./venv/bin/python run.py
```

Terminal 2:
```bash
cd /home/aathi/Documents/CODING_PROJECTS/green-model-advisor/frontend
npm install
npm run dev
```

Vite proxies `/api`/`/health` to `localhost:8000`.

### 15.3 Rebuild frontend for FastAPI serving

```bash
cd /home/aathi/Documents/CODING_PROJECTS/green-model-advisor/frontend
npm run build
```

Build output goes to `app/static/` (served by FastAPI).

---

## 16. Testing

Run API tests:

```bash
cd /home/aathi/Documents/CODING_PROJECTS/green-model-advisor
./venv/bin/python -m pytest -q tests/test_api.py
```

Run broader suite (project includes tests for analysis/routing/backends/orchestrator etc.):

```bash
./venv/bin/python -m pytest -q
```

---

## 17. Limitations and honest engineering notes

- **Carbon/energy are estimated** using configured model/grid assumptions unless real telemetry is integrated; the system is most reliable for **relative comparisons**.
- **Simulator backend is deterministic**, not a semantic LLM; it is for reproducible pipeline testing.
- **Quality scoring without reference** uses modeled/heuristic signals; reference-based evaluation is stronger when available.
- **Embeddings are lightweight/local** (fast, offline) but not as rich as large embedding models.
- **Adapter/layer effects** are partly policy-modeled in non-tinygpt paths; tinygpt demonstrates real local execution behavior.

These trade-offs were chosen to make the system explainable, testable, and runnable locally.

---

## 18. Future improvements (production roadmap)

- Real telemetry integration (GPU power, runtime meters, provider usage APIs)
- Real embedding model / reranker for context compression
- Real LoRA adapter loading on vLLM/TGI backends
- Streaming responses + per-request tracing IDs
- Auth/RBAC and tenant-level budgets/policies
- Prometheus/Grafana observability
- A/B experiments and online policy learning from feedback
- Cost/carbon budgets per team/project with enforcement

---

## 19. One-paragraph interview pitch (use this)

I built Green Model Advisor, a carbon-aware LLM inference middleware that reduces unnecessary compute without blindly sacrificing quality. Instead of sending every prompt to the same large model with full context, the system analyzes prompt intent/domain/complexity, prunes low-value tokens, compresses conversation history using relevance + MMR, selects a domain LoRA adapter, plans transformer depth (early exit), and routes the request using a multi-objective score across quality, latency, cost, energy, and carbon. It then executes on a pluggable backend (including a from-scratch numpy tiny GPT I implemented) and compares results against an unoptimized baseline, storing explainable metrics in a FastAPI + SQLite backend with a React dashboard. This demonstrates AIML/GenAI optimization, agentic workflow orchestration, and production-style backend/SDE system design.

---

## 20. Key files to mention in interviews

- `app/services/orchestrator.py` — end-to-end decision pipeline
- `app/core/analysis.py` — prompt intelligence
- `app/core/pruning.py` — token pruning (RQ1)
- `app/core/context.py` — context compression (RQ2)
- `app/core/lora.py` — adapter routing (RQ3)
- `app/core/early_exit.py` — layer planning / early exit (RQ4)
- `app/core/router.py` — multi-objective routing + explanation
- `app/core/carbon.py` — energy/carbon estimation
- `app/backends/tinygpt.py` — real from-scratch transformer
- `app/api/routes_generate.py` — API entrypoint
- `frontend/src/App.jsx` — autoswitch UI and metrics visualization

---

## 21. Feature list (detailed, implementation-mapped)

| Feature | What it does | Where implemented | Why it matters |
|---|---|---|---|
| Prompt intelligence | Extracts intent, domain, complexity, reasoning/context signals | `app/core/analysis.py` | Drives all downstream optimization decisions |
| Dynamic token pruning (RQ1) | Removes low-value tokens while protecting important spans | `app/core/pruning.py` | Cuts input tokens/cost/energy before inference |
| Context compression (RQ2) | Selects relevant, non-redundant history using embeddings + MMR | `app/core/context.py`, `app/core/embeddings.py` | Shrinks long chat context without losing key info |
| Adaptive LoRA selection (RQ3) | Ranks domain adapters with confidence fallback to base | `app/core/lora.py` | Improves domain quality without always using bigger models |
| Layer-wise early-exit planning (RQ4) | Plans/limits depth based on complexity/confidence | `app/core/early_exit.py`, `app/backends/tinygpt.py` | Reduces unnecessary compute |
| Multi-objective routing | Scores candidates on quality/carbon/energy/cost/latency/resource | `app/core/router.py` | Makes per-request trade-offs explicit and tunable |
| Explainable decisions | Returns reasons, decision path, scores, alternatives | `app/core/router.py`, `orchestrator.py` | Auditability and trust |
| Carbon/energy estimation | Converts token/model/runtime/grid into energy+CO2 estimates | `app/core/carbon.py`, `app/config.py` | Enables sustainability-aware routing and reporting |
| Baseline counterfactual | Runs unoptimized path for comparison | `app/services/baseline.py` | Proves savings with measured deltas |
| Benchmark harness | Runs scenario batches and aggregates impact | `app/services/benchmark.py` | Repeatable evaluation |
| Analytics & persistence | Stores runs and exposes summary/timeseries/history | `app/database.py`, `app/services/analytics.py`, `app/api/routes_analytics.py` | Observability and continuous improvement |
| Pluggable backends | Same pipeline across tinygpt/simulator/remote | `app/backends/*` | Production-friendly model abstraction |
| Real from-scratch transformer | Local numpy GPT with generation/early exit | `app/backends/tinygpt.py` | Demonstrates ML/model-internals depth |
| REST API | Typed endpoints for generate/catalog/analytics/benchmark | `app/api/*`, `app/schemas.py` | Integration-ready backend |
| React dashboard + autoswitch | UI for prompt run, config autoswitch, metrics, explanations | `frontend/src/App.jsx`, `frontend/src/api.js` | Usable demo and operator view |
| Same-origin deployment | FastAPI serves built UI + API | `app/main.py`, `frontend/vite.config.js` | Simple, efficient integration |
