# Agentic TPC-DS Dashboard

Natural-language query in, self-healing dashboard out. Built on DuckDB +
TPC-DS, with an OpenAI-based orchestrator that plans the dashboard and
recovers from failures, and a local Ollama model that filters the semantic
model per visual.

This repo is currently at **Phase 5: Streamlit UI**. The full pipeline
-- deterministic core, Ollama semantic filter, OpenAI SQL generation, and
the orchestrator -- is built, tested, and now has a working front end.
Two known issues remain open (see "Known open issues" below) and will be
addressed in a future pass rather than blocking the UI from being usable.

## Project layout

```
config/
  settings.py            Central typed config, loaded from .env
  semantic_schema.yaml    Full TPC-DS semantic model (tables, metrics, joins)
src/
  clients/
    openai_client.py      Wrapper around the OpenAI SDK
    ollama_client.py       Wrapper around the local Ollama server
    common.py              Shared response type + safe JSON parsing
    exceptions.py           LLM call/parse error types
  schema/
    loader.py               Loads + sanity-checks the semantic schema
  schema/
    catalog.py               Compact catalog (for prompts) + schema index (for validation)
    validator.py             Strips hallucinated table/column/metric names from LLM output
    joins.py                 Deterministic join-path resolution over the relationships graph
  db/
    setup_tpcds.py           Generates TPC-DS data into DuckDB
    executor.py               Guarded query execution (read-only, SELECT-only, capped, timed out)
    profiler.py                Classifies result columns, determines allowed chart types
  orchestrator/
    models.py                 Shared dataclasses: DashboardPlan, VisualResult, DashboardResult, etc.
    planner.py                 Dashboard planning call - decides KPIs, Row 2/3 charts, validates row counts
    pipeline.py                 Chains Phase 1-3 for one visual into a VisualResult
    finalizer.py                 Picks final chart specs (validated) + writes the insight narrative
    refiner.py                    Routes a follow-up message to one existing visual, rewrites its instruction
    telemetry.py                 Append-only JSONL run logger
    orchestrator.py              Ties it all together: plan -> dispatch under circuit breaker -> finalize -> fallback
  formatting.py              Shared number abbreviation (1,234,567 -> "1.2M") - used by orchestrator and ui
  agents/
    semantic_filter.py       Ollama per-visual filter agent with structural + semantic repair retries
    sql_generation.py         OpenAI SQL agent, retries against real DuckDB execution errors
  ui/
    app.py                     Streamlit app: Row 0/1/2/3 layout, sample queries, diagnostics panel
    charts.py                   Deterministic chart-spec -> Plotly figure builder, one function per chart_type
scripts/
  verify_setup.py           Confirms the whole environment is wired up
  test_phase1.py             End-to-end demo of the deterministic core, no LLM involved
  test_phase2.py             Runs the semantic filter agent against real Ollama + chains into join resolution
  test_phase3.py             Full chain: instruction -> Ollama filter -> join resolve -> OpenAI SQL -> real execution
  test_phase4.py             Full dashboard-level question through the real orchestrator end to end
tests/
  test_semantic_filter.py   Retry-loop unit tests using a scripted fake client (no real Ollama needed)
  test_sql_agent.py          Retry-loop unit tests using scripted fake client + executor (no real OpenAI/DuckDB needed)
  test_planner.py             Plan structure/business-rule validation + retry loop tests
  test_finalizer.py            KPI extraction, chart validation, finalize retry loop tests
  test_orchestrator.py         Circuit breaker, deterministic fallback, and refine() control-flow tests
  test_refiner.py               Refinement router structural validation + retry loop tests
  test_charts.py                Chart builder data-transformation tests (stubbed plotly, real pandas)
  test_formatting.py             Number abbreviation tests, including the year-safety heuristic
data/                        Generated DuckDB file lives here (gitignored)
logs/                        Telemetry JSONL log lives here (gitignored)
```

## Setup

**1. Create a virtual environment and install dependencies**

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Configure environment variables**

```bash
cp .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY`. The default model names
(`gpt-5.4-mini`) are a starting point -- `scripts/verify_setup.py` will
tell you if they don't match what's actually available to your account.

**3. Pull the Ollama model**

```bash
ollama pull qwen2.5-coder:7b-instruct-q4_K_M
```

If you use a different model, update `OLLAMA_MODEL` in `.env` to match.

**4. Generate TPC-DS data**

```bash
python -m src.db.setup_tpcds
```

Scale factor 1 (~1GB) is the default and is set via `TPCDS_SCALE_FACTOR`
in `.env`. This step downloads DuckDB's `tpcds` extension on first run.

**5. Verify everything is wired up**

```bash
python scripts/verify_setup.py
```

This checks: `.env` is complete, the semantic schema loads and parses,
the DuckDB file has TPC-DS tables, Ollama is reachable with the configured
model pulled, and the OpenAI API key is valid with the configured models
available. Fix anything marked `[FAIL]` before moving on -- `[WARN]` items
are worth a look but won't block you.

## Budget note

Set a hard spend cap in your OpenAI dashboard (Settings -> Limits) before
running anything that calls OpenAI. See project chat history for
per-query cost estimates.

## Phase 1: deterministic core

No LLM calls anywhere in this phase -- everything here is pure Python,
tested against the real schema and (once you've run
`python -m src.db.setup_tpcds`) the real DuckDB data.

```bash
python scripts/test_phase1.py
```

This simulates what a validated, Ollama-filtered instruction for one
visual would look like (hardcoded, since the Ollama agent is Phase 2),
then runs it all the way through: schema validation strips any
hallucinated names, the join resolver finds the path between the required
tables, the guarded executor runs the resulting SQL against your real
TPC-DS data, and the profiler classifies the result and reports which
chart types are actually valid for it.

What to look for in the output: the join resolver should find
`STORE_SALES -> DATE_DIM` via `STORE_SALES_TO_DATE_DIM`, the query should
execute and return monthly rows, and the profile should report
`has_time_series: True` with `line` and `bar` in the Row 2 allowed chart
types.

## Next: Phase 2

The Ollama-based per-visual semantic filter agent -- takes one visual's
natural-language instruction (from the orchestrator, once it exists) plus
the compact catalog built here, and returns which tables/columns/metrics
are relevant. Its raw output feeds straight into `validate_filtered_schema`
from this phase.

## Phase 2: Ollama semantic filter agent

`src/agents/semantic_filter.py` owns the full retry loop for one visual's
filtering call: a structurally broken response (bad JSON shape) gets a
repair prompt explaining the expected shape; a response with hallucinated
names gets a repair prompt listing exactly which names don't exist and
pointing back at the catalog. Both retry paths are capped by
`MAX_RETRIES_PER_TASK` in `.env`. Connectivity failures (Ollama
unreachable) are never retried here -- that's already handled inside
`OllamaClient`, and retrying a dead connection at this layer would just
waste time.

**Verify the retry logic without spending any real Ollama calls:**

```bash
python -m tests.test_semantic_filter
```

This runs the agent against a scripted fake client that simulates
hallucination, malformed JSON, and exhausted retries, confirming the
repair loop behaves correctly in each case.

**Then verify against your real local model:**

```bash
python scripts/test_phase2.py
```

This sends five realistic per-visual instructions (a simple trend, a
top-N ranking, a multi-table breakdown, a small-cardinality grouping, and
a geo breakdown) through the real Ollama model, prints what it resolved
to and how many attempts it took, and chains a successful multi-table
result straight into the Phase 1 join resolver to confirm the two phases
compose correctly. Worth checking: how many instructions succeed on the
first attempt vs. needed a repair retry -- a high retry rate here is a
signal to tighten the system prompt before building Phase 3 on top of it.

## Next: Phase 3

The OpenAI-based SQL generation agent -- takes one visual's instruction
plus its validated, filtered sub-schema and resolved join plan from
Phases 1-2, and produces the SQL for that visual, with a retry loop
against real DuckDB errors from the guarded executor.

## Phase 3: OpenAI SQL generation agent

`src/agents/sql_generation.py` interleaves generation and execution: it
doesn't just validate the model's response structurally, it actually runs
the SQL through the Phase 1 guarded executor, and on failure feeds the
*real* DuckDB error text back into a repair prompt -- more informative
than a generic "that was wrong" retry, since the model sees exactly what
DuckDB objected to. This is also where ambiguous joins get resolved: when
the Phase 1 join resolver found multiple candidate relationships (e.g.
CATALOG_SALES's sold-date vs. ship-date path to DATE_DIM), both options
are shown to the model and it picks based on the instruction's meaning --
the one piece of this pipeline that genuinely needs semantic judgment
rather than a graph lookup.

**Verify the retry logic without spending any real OpenAI or DuckDB calls:**

```bash
python -m tests.test_sql_agent
```

Covers: first-try success, recovering from a real (scripted) DuckDB
execution error, recovering from malformed JSON, recovering from a
response missing the `sql` field, exhausting retries gracefully, a
connectivity failure short-circuiting without wasting a DuckDB call, and
confirming an ambiguous join renders both options in the prompt text.

**Then verify the full chain against your real services:**

```bash
python scripts/test_phase3.py
```

This runs each test instruction all the way through: Ollama semantic
filter (Phase 2) -> join resolution (Phase 1) -> OpenAI SQL generation,
executed against your real TPC-DS data (Phase 3). Worth checking: whether
any instruction needed a Phase 3 retry, and if so, what DuckDB error
triggered it -- a recurring error pattern here is a signal to tighten the
SQL agent's system prompt (e.g. being more explicit about aggregation
syntax) before building the orchestrator on top of it.

**A real bug found and fixed at this stage, worth knowing about:** a
"last N years" trend query returned 0 rows because the model anchored
the filter to `(SELECT MAX(D_YEAR) FROM DATE_DIM)` -- but TPC-DS's
`date_dim` is generated with a much wider calendar span than any fact
table's actual data (it has to cover every possible transaction/ship/
return date across all fact tables, often extending decades past where
real sales data stops). `MAX(date_dim.D_YEAR) - 2` landed in a year range
where `STORE_SALES` has zero rows. DuckDB had nothing to error on, so
this wasn't caught by the execution-error retry path. Fixed two ways:
a system prompt rule telling the model to anchor relative date filters
to the fact table's actual range (via a join), not `DATE_DIM` alone; and
a safety net -- a 0-row *success* is now treated as retriable (up to
`MAX_RETRIES_PER_TASK`), since an empty chart is a failure from the
dashboard's perspective even though DuckDB has no complaint about it. If
a result is still empty after exhausting retries, it's accepted (an
empty state beats a crashed pipeline) but flagged via
`SQLGenerationOutcome.empty_result` for the caller to handle.

## Next: Phase 4

The orchestrator itself -- the OpenAI-based planning call that turns a
user's dashboard-level question into 6-8 per-visual instructions, dispatches
each one through the Phase 1-3 chain tested here, and owns the
retry/fallback decisions when a visual can't be recovered even after its
own local retries are exhausted.

## Phase 4: orchestrator

`src/orchestrator/` ties every prior phase together:

- **`planner.py`** -- one OpenAI call that turns the user's question into
  a fixed-shape plan: 2-4 KPIs, exactly 2 Row 2 charts, exactly 2 Row 3
  charts, each with a focused, self-contained instruction. Validation
  here checks business rules, not just JSON shape -- a plan with the
  wrong number of KPIs gets the same repair-retry treatment as malformed
  JSON.
- **`pipeline.py`** -- runs one visual through Phase 2 (Ollama filter) ->
  Phase 1 (join resolution) -> Phase 3 (OpenAI SQL), translating any
  failure into a `VisualResult` rather than raising.
- **`finalizer.py`** -- one OpenAI call, after all visuals have data,
  that picks each chart's exact type/axes (validated against
  `allowed_chart_types` and the real column names -- never trusted
  blindly) and writes the insight narrative grounded in the actual
  numbers.
- **`orchestrator.py`** -- sequences all of the above under a circuit
  breaker (`MAX_LLM_CALLS_PER_RUN`, `PIPELINE_TIMEOUT_SECONDS`) and
  degrades at every failure point instead of crashing:
  - planning fails after retries -> a `DashboardResult` carrying just an error message, not an exception
  - one visual fails -> marked `failed`, the rest of the dashboard still renders
  - budget runs out mid-dispatch -> remaining visuals marked `skipped_budget`, already-completed ones still get finalized
  - finalize itself fails after retries -> a deterministic fallback builds the simplest valid dashboard directly from raw data (first allowed chart type, first real columns), no LLM-written narrative, rather than returning nothing
- **`telemetry.py`** -- every run appends one JSON line to
  `logs/telemetry.jsonl` regardless of outcome (call counts, per-visual
  attempts/status, elapsed time) -- queryable later with
  `SELECT * FROM read_json_auto('logs/telemetry.jsonl')` in DuckDB.

**Verify the control-flow logic without spending any real API calls:**

```bash
python -m tests.test_planner       # plan structure/business-rule validation + retry recovery
python -m tests.test_finalizer     # KPI extraction, chart validation against real data, retry recovery
python -m tests.test_orchestrator  # circuit breaker actually stops dispatch at the right visual; deterministic fallback produces a valid dashboard
```

**Then verify the full chain against your real services:**

```bash
python scripts/test_phase4.py
```

## Phase 5: Streamlit UI

```bash
streamlit run src/ui/app.py
```

`src/ui/app.py` renders the fixed layout end to end: a text input plus
three sample-query buttons, then Row 0 (insight), Row 1 (KPI cards via
`st.metric`), Row 2 and Row 3 (Plotly charts via `st.plotly_chart`), and
a collapsed "Run diagnostics" panel showing per-visual status, attempt
counts, and the actual generated SQL for every visual -- the same
visibility `test_phase4.py` uses for debugging, now available without
leaving the app.

`src/ui/charts.py` is the deterministic chart-spec-to-Plotly renderer:
one typed builder function per `chart_type`, matching the constrained
menu the rest of the pipeline already validates against. The LLM never
writes plotting code -- it only ever produces a validated
`(chart_type, x, y, color_by)` spec, and this module's only job is
turning that into pixels. Rendering follows the same self-healing
principle as everything upstream: `build_figure` never returns a broken
figure -- it raises `ChartBuildError` for anything it can't handle
(missing `color_by` on a heatmap/sankey, an empty dataframe, an unknown
chart type), and `app.py` catches that per-tile, falling back to a plain
`st.dataframe` table for that one chart rather than crashing the whole
page.

**Verify the chart builder's data-transformation logic without needing
plotly installed:**

```bash
python -m tests.test_charts
```

## Deploying to Streamlit Community Cloud (with local Ollama via tunnel)

This keeps the free local-GPU semantic-filtering step (Phase 2) running
on your own machine while the app itself is publicly hosted. Two real
constraints to plan around before starting: Community Cloud has **no
GPU** and only guarantees **~1GB RAM total**, and it cannot reach your
machine directly -- Ollama has to be exposed to the internet through a
tunnel.

### 1. Expose local Ollama through a tunnel

**ngrok (what this project's setup below assumes):**

```bash
# one-time: sign up free at ngrok.com, then authenticate the CLI
ngrok config add-authtoken <your-authtoken-from-the-ngrok-dashboard>
```

Claim a free static domain from the ngrok dashboard's "Domains" page
(e.g. `your-name-123.ngrok-free.app`) -- without this, the URL changes
every time you restart the tunnel, which means updating your Streamlit
secret every time too. With Ollama already running (`ollama serve`),
start the tunnel pointed at Ollama's port:

```bash
ngrok http 11434 --domain=your-name-123.ngrok-free.app
```

The `Forwarding` line in the output (`https://your-name-123.ngrok-free.app
-> http://localhost:11434`) is your `OLLAMA_HOST` value. Verify it's
actually working before deploying:

```bash
curl https://your-name-123.ngrok-free.app/api/tags
```

This should return JSON listing your pulled Ollama models. If it hangs
or errors, confirm both `ollama serve` and the `ngrok http` command are
still running in their own terminal windows -- both have to stay open
the whole time the deployed app might be used.

**If `curl` (or `verify_setup.py`) returns a 403, not a timeout, this is
almost certainly Ollama's Host-header validation, not a real
connectivity problem.** Ollama rejects requests whose `Host` header
isn't `localhost`/`127.0.0.1`/`0.0.0.0` (a DNS-rebinding protection) --
ngrok forwards your tunnel domain as the `Host` header by default, which
Ollama doesn't recognize. `OLLAMA_ORIGINS` does NOT fix this (that's for
browser CORS `Origin` headers; our client is Python, not a browser, and
never sends one). The actual fix, using the `ollama.yaml` traffic policy
already included in this repo:

```bash
ngrok http 11434 --url=https://your-name-123.ngrok-free.app --traffic-policy-file ollama.yaml
```

This rewrites the Host header to `localhost` before it reaches Ollama.
`ollama.yaml` also has commented-out basic-auth config in the same file
if you want that too -- but note `OllamaClient` doesn't send auth
credentials on its own requests yet, so enabling it would also lock out
the deployed app until that's added.

**Either way, Ollama has zero built-in authentication** -- anyone with
the tunnel URL can send it requests. For anything beyond quick personal
testing, add access control:

```bash
ngrok http 11434 --domain=your-name-123.ngrok-free.app --basic-auth "someuser:somepassword"
```

### 2. Keep your machine's Ollama server running

The tunnel only works while both `ollama serve` (or the Ollama app) and
the tunnel process are running on your machine. If either stops, the
deployed app's semantic-filter step will fail with a connectivity error
until you restart them -- this is a real operational tradeoff of this
approach, not a bug to fix.

### 3. Push this project to a GitHub repo

Community Cloud deploys from GitHub. Standard flow: `git init`, commit
everything **except** `.env`, `data/*.duckdb`, and `logs/*` (all already
gitignored), push to a new repo.

### 4. Deploy on share.streamlit.io

1. Sign in with GitHub at [share.streamlit.io](https://share.streamlit.io), click "New app"
2. Point it at your repo, branch, and set the entrypoint to `src/ui/app.py`
3. Before deploying, open "Advanced settings" and paste your secrets --
   copy `.streamlit/secrets.toml.example` in this repo, fill in real
   values, and paste the whole thing in. Top-level keys there become
   environment variables, which is what `config/settings.py` reads --
   same variable names as `.env.example`, just TOML syntax. Critically,
   set `OLLAMA_HOST` to your tunnel URL from step 1, not `localhost`.
4. Deploy. First load will show a "generating TPC-DS data" spinner
   (one-time, from step 3's auto-generation) before the app is usable.
