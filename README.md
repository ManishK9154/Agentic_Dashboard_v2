<<<<<<< HEAD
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

**A real bug found and fixed at this stage:** a Row 3 heatmap picked
`c_customer_id` as an axis on essentially ungrouped, per-customer data --
technically a real column passing a real chart type, but visually a wall
of near-unique cells. The tempting fix (exclude any `*_id`/`*_sk`-named
column from ever being an axis) was deliberately rejected -- it would
have broken an already-validated *good* chart from Phase 3 testing
("top 10 items by catalog sales revenue" legitimately uses `I_ITEM_ID` as
a bar chart's x-axis, because that query is already `LIMIT 10`'d). The
column name was never the problem; the actual number of distinct values
behind the chosen axis was. Fixed with `MAX_AXIS_CARDINALITY` in
`finalizer.py` -- a per-chart-type cardinality ceiling checked against
the real data's cardinality for whichever specific column got chosen, not
its name. A prompt-level rule was added too, as reinforcement, but the
deterministic check is what actually prevents this from reaching the
render layer. Guarded by two tests: one confirming a 200-distinct-value
heatmap axis is rejected, one confirming the legitimate 10-row ranking is
NOT rejected (a regression guard, since that's exactly the case a
name-based fix would have broken).

**A second, more subtle bug was found from a real orchestrator run
immediately after that fix shipped:** the first cardinality check applied
the same cap to every axis of a chart type uniformly. That silently broke
box plots -- a box plot's y axis is *supposed* to hold a continuous
measure with thousands of distinct values (that's the entire point of a
box plot; it shows the spread of a distribution), so capping it at 30
made every real box plot request unsatisfiable. Two real dashboard runs
hit this: one got stuck retrying `box(x=store_id, y=gross_profit)` three
times against an unmeetable constraint and fell back to a narrative-less
dashboard; the second likely hit the same wall and gave up by omitting
the chart entirely. Fixed by making the cap **axis-role-aware**
(`CARDINALITY_CAPPED_AXES`) instead of chart-type-blanket: only the
grouping axis of each chart type is capped (x for bar/pie/box/sunburst,
both x and y for heatmap/sankey where both axes are genuinely categorical
groupings); continuous value axes like a box plot's y are exempt
entirely. Guarded by two more tests: a box plot with 4,804 distinct
values on y is now correctly accepted, while the same chart with a
500-distinct-value grouping column on x is still correctly rejected.

**A third bug, same category, found from the very next real run:** even
after making the cap axis-role-aware, a heatmap with `x=month_seq` (61
distinct months) and `color_by=total_store_sales_revenue` (a continuous
measure) still got rejected. Two more role assumptions were wrong: (1)
`month_seq` is an *ordered* time axis -- a 61-column calendar-style
heatmap is a completely standard, readable pattern, unlike 61 unordered
categories, so datetime-role columns are now exempt from cardinality
capping entirely, on any axis, for any chart type; (2) a heatmap's
`color_by` is supposed to be the continuous value mapped to color
intensity (that's the entire point of a heatmap), not a legend category,
so it was removed from the capped-axis list for both `heatmap` and
`choropleth` (same intensity-mapping role). Guarded by a test combining
both: a 61-value time axis on `x` and a continuous `color_by` on the same
heatmap, both now correctly accepted.

This category of bug (assuming an axis's role from its position rather
than what the chart type actually uses it for) took three real runs to
fully shake out. If a future chart type or axis combination surfaces a
similar false rejection, the fix belongs in `CARDINALITY_CAPPED_AXES` and
the datetime-exemption in `_validate_chart_choice`, not in a new
name-pattern rule -- name-based reasoning is what caused the first
version of this bug.

**Then verify the full chain against your real services:**

```bash
python scripts/test_phase4.py
```

Runs two dashboard-level questions all the way through planning, every
visual's Phase 1-3 pipeline, and finalization. Worth checking: whether
every planned visual actually got real data (watch the diagnostics line
for `failed`/`empty`/`skipped` counts), whether picked chart types make
sense for what each visual is showing, and whether the insight text is
actually grounded in the KPI values printed above it rather than sounding
generic.

Also bumped `PIPELINE_TIMEOUT_SECONDS` from 60 to 90 in `.env.example` --
your real 8-visual run took 60.51s, right at the original default. The
circuit breaker only checks budget *before* dispatching the next visual
(never kills one mid-flight), so it finished fine, but 90s gives more
realistic headroom for a full dashboard.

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

Covers: correct argument passing per chart type, heatmap pivoting
(including a degenerate single-row case that shouldn't crash), sankey
node-index construction, and clean `ChartBuildError`s (not raw
exceptions) for every failure mode -- missing `color_by`, empty data,
unknown `chart_type`, an explicitly `unavailable` chart.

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

**Cloudflare Tunnel (alternative -- also free, similar tradeoffs):**

```bash
# install (macOS: brew install cloudflared; Windows/Linux: see https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
cloudflared tunnel --url http://localhost:11434
```

Quick tunnels like this print a random `https://<name>.trycloudflare.com`
URL that changes on every restart -- for a stable one, create a named
tunnel tied to a domain you control (see Cloudflare's docs).

**Either way, Ollama has zero built-in authentication** -- anyone with
the tunnel URL can send it requests. For anything beyond quick personal
testing, add access control:

```bash
ngrok http 11434 --domain=your-name-123.ngrok-free.app --basic-auth "someuser:somepassword"
```

`cloudflared` supports the equivalent via Cloudflare Access policies
(free tier includes basic email/identity-based rules). Note: as of this
writing, `OllamaClient` does not send basic-auth credentials on its
requests -- if you turn this on, the deployed app's calls to Ollama will
also get rejected until that's wired in. Ask if you want that added;
it's a small change (an `Authorization` header on the client's requests,
sourced from a new secret) but isn't in place by default.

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

**Don't commit the generated `.duckdb` file.** At scale factor 1 it's
likely several hundred MB to ~1GB -- too large for a normal git repo and
would blow past Community Cloud's RAM guarantee once loaded alongside
everything else. `app.py` now generates it automatically on first boot
if it's missing (see `src/ui/app.py`'s `load_orchestrator`), so this
isn't something you need to handle manually -- just make sure
`TPCDS_SCALE_FACTOR` is set much lower for cloud than the local-dev
default of 1 (start with `0.1`) via the secrets below, or the first
visitor's cold-start generation could itself exceed the RAM limit.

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

### Notes on this approach

- This is the middle ground between "run locally" and "drop Ollama and
  run OpenAI for everything" -- it keeps your GPU doing real work, but
  the deployed app now depends on your machine being on and reachable
  whenever anyone uses it. If that's not acceptable for how this will be
  used, dropping Ollama in favor of an all-OpenAI configuration is a
  smaller, more reliable change (the `OllamaClient`/`OpenAIClient`
  interface is already shared, so this is close to a one-line swap in
  wherever `Orchestrator(...)` is constructed).
- If the deployed app starts throwing Ollama connectivity errors, check
  in this order: is `ollama serve` still running locally, is the `ngrok
  http` (or `cloudflared`) process still running, and -- if you skipped
  claiming a static domain and are running a quick/unnamed tunnel -- has
  the URL changed since you last set `OLLAMA_HOST` (quick tunnels without
  a reserved domain get a new random URL every restart; a static domain,
  as set up in step 1 above, avoids this entirely).

## Number abbreviation (1,234,567 -> "1.2M")

`src/formatting.py` is a small, shared, deterministic utility (not left
to the LLM to get consistently right) applied in three places:

- **KPI cards** (`app.py`): `format_kpi_value` combines currency/percent/
  number formatting with abbreviation -- `$4.7B`, `139M`, `55.2%`
  (percent is never abbreviated, it's already a small number).
- **Chart axes** (`charts.py`): Plotly's native SI tickformat (`~s`) on
  every numeric axis and colorbar. One honest caveat: this uses SI
  notation (`k`/`M`/`G`/`T`, where `G` = billion) rather than a custom
  `B` suffix -- building fully custom tick labels would mean manually
  replicating Plotly's automatic tick-placement algorithm, not worth it
  for a single letter's difference. So chart gridlines show `G` for
  billion while KPI cards and the insight text show `B` for the same
  magnitude -- a minor, deliberate inconsistency, not an oversight.
- **Insight narrative** (`finalizer.py`): the LLM writes free-form prose
  with numbers embedded in sentences, so blind abbreviation is riskier
  here than the other two -- naively abbreviating every number could
  turn "in 2001" into "in 2.0K". `abbreviate_numbers_in_text` only
  targets comma-grouped numbers (`4,736,735,182.53` -> `4.7B`), since a
  year, an id, or any other non-metric figure is never written with a
  thousands separator. Verified with a test specifically confirming a
  bare year survives untouched.

```bash
python -m tests.test_formatting
```

## Follow-up refinement (not a chatbot, but not fully one-shot either)

The main flow is still single-shot: each new question in the top box
produces a brand new dashboard from scratch, no memory of anything
before it. But once a dashboard exists, a separate "Refine this
dashboard" box lets you modify ONE existing chart or KPI without
regenerating everything else.

**How it works:** `src/orchestrator/refiner.py` routes your follow-up
message to exactly one existing visual (matched by id, using the current
dashboard's visual list as context) and rewrites that visual's
instruction to incorporate the change. That rewritten instruction then
re-enters the *exact same* Phase 1-3 pipeline used for the original
dashboard -- refinement isn't a different code path, it's regenerating
one visual, triggered from a different starting point. Every other
visual's `VisualResult` is passed through completely untouched (verified
by a test that checks object identity, not just equal values). Finalize
then re-runs across all visuals so the chart specs and insight narrative
stay consistent with the change, rather than describing a chart that's
since been swapped out.

**The escape hatch, same principle as everywhere else in this project:**
if the router can't confidently match your message to one specific
visual (it's vague, unrelated, or seems to want multiple things changed
at once), it says so explicitly instead of guessing -- the dashboard
stays exactly as it was, and the UI shows why rather than silently doing
nothing or breaking something.

**A state-management detail worth knowing:** the cached `Orchestrator`
instance (`@st.cache_resource`) is shared across every user of the app,
not per-browser-session, so it cannot hold conversation state itself.
`DashboardResult` was extended with `plan` and `visual_results` fields
specifically so a stateless `Orchestrator.refine()` call can be handed
everything it needs each time, with the actual state living in
`st.session_state` (per-session, correct for this) instead.

**Known scope limits for v1:** refinement can only change an *existing*
visual's instruction -- it can't add a new chart, remove one, or move a
visual to a different row. Asking for a specific chart type (e.g. "show
this as a pie chart") is passed through as a hint in the rewritten
instruction, but finalize still picks the chart type from what's allowed
for the resulting data shape, so it's a nudge, not a guarantee.

```bash
python -m tests.test_refiner
```

Covers: structural validation (a match must include a real instruction;
a "no match" must include a reason), retry recovery from a hallucinated
visual id (with the repair prompt confirmed to name the bad id), and
confirming a confident "no match" is treated as a *successful* outcome
carrying a reason -- not an error -- since declining to guess is the
correct behavior, not a failure.

## Known open issues (deferred, not forgotten)


Two issues were visible in the last `test_phase4.py` run before this
phase and were deliberately deferred to keep momentum on the UI:

1. A chart's finalize step choosing a `chart_type` outside its own
   `allowed_chart_types` list and exhausting all 3 repair retries on the
   same wrong choice (`row3_1`, query 1: repeatedly picked `bar` when
   only `box`/`heatmap`/`sunburst`/`sankey` were allowed).
2. Phase 2 returning an empty `dimensions` selection for a chart that
   genuinely needs a breakdown column, leaving Phase 3 to invent column
   names that don't exist on the joined table (`row3_1`, query 2:
   `C_INCOME_BAND`/`C_HOUSEHOLD_COMPOSITION` don't exist on `CUSTOMER` --
   those concepts live on `HOUSEHOLD_DEMOGRAPHICS`/`INCOME_BAND`).

Both are now easier to catch than before, since `test_phase4.py` and the
new diagnostics panel surface the actual SQL and Phase 2 selection for
every visual -- worth revisiting with that visibility once there's a
concrete new run to diagnose from.

## "Budget exhausted" was never about OpenAI credits -- a stale local .env

If you see `skipped_budget` and you have plenty of OpenAI credit left,
this is not a cost issue -- it's an internal safety limit
(`MAX_LLM_CALLS_PER_RUN` / `PIPELINE_TIMEOUT_SECONDS`) that exists to
prevent a genuinely runaway run, independent of your account balance.

**Root cause, confirmed by arithmetic, not just inspection:** `.env` is
gitignored and personal, so when `PIPELINE_TIMEOUT_SECONDS`'s
recommended default was raised from 60 to 90 a few rounds back, that
change only updated `.env.example` -- it never propagated to an
already-created `.env`. A live run with a stale 60s timeout, combined
with one visual needing a full 3-attempt SQL retry (which alone can take
20-40s), silently skipped a later visual well before any real cost or
time constraint was actually hit.

**Fixed three ways:**
1. The skip message now reports exactly which condition fired and the
   real numbers (`"LLM call budget exhausted: 19 calls used, limit is
   MAX_LLM_CALLS_PER_RUN=25"` or `"Time budget exhausted: 61.2s elapsed,
   limit is PIPELINE_TIMEOUT_SECONDS=60"`) instead of the ambiguous "LLM
   call or time budget exhausted" that made this take real
   reverse-engineering to diagnose.
2. Raised both defaults substantially, grounded in real observed data
   across many test runs, not guessed at: `PIPELINE_TIMEOUT_SECONDS`
   60->90->**180**, `MAX_LLM_CALLS_PER_RUN` 25->**60**. Real full 8-visual
   runs have consistently taken 45-75s, and a single failing visual's
   retries alone can add 20-40s -- the old caps left very little margin.
   Since each individual agent call is already independently capped by
   `MAX_RETRIES_PER_TASK` (no call site can loop forever on its own), this
   global budget's only remaining job is guarding against a genuinely
   pathological run, not routine operation -- it doesn't need to be tight.
3. `verify_setup.py` now warns if your live `.env` has either value below
   the current recommended minimum, so this exact kind of silent
   config drift gets caught proactively next time, not reverse-engineered
   from a confusing error after the fact.

**Action needed on your end:** update your local `.env` file to match
the new `.env.example` values (`MAX_LLM_CALLS_PER_RUN=60`,
`PIPELINE_TIMEOUT_SECONDS=180`) -- this project's `.env.example` will
keep evolving as real data comes in, and `.env` itself never auto-updates.

## Two earlier fixes confirmed working, three new findings, one flagged
## as needing a different strategy

**Confirmed working in production.** Query 1 produced a complete
narrative for the first time in several rounds -- the auto-exclusion fix
correctly handled a chart with no viable column (zero collapse, zero
wasted retries), and the month-grain fix produced genuine monthly
aggregation. Worth noting how the grain fix actually worked: Phase 2 only
validated `D_DATE_ID` as available, but Phase 3 used `D_MONTH_SEQ`
anyway -- Phase 3 isn't hard-sandboxed to Phase 2's exact column list, it
also draws on its own real schema knowledge, with the guarded executor as
the real safety net rather than prompt scoping alone. Worth knowing as an
architectural characteristic, not something to tighten, since tightening
it might undo this exact win.

**Fixed -- revenue/profit confusion, now confirmed systemic rather than
occasional.** 3 of 4 non-KPI visuals in a single run mislabeled profit as
revenue, despite the synonym fix two rounds ago (`SS_NET_PAID` had
"revenue" as a synonym; `SS_NET_PROFIT` was still selected anyway). This
also produced a materially wrong headline number, not just a mislabeled
chart: one return-rate KPI mixed `CS_NET_PROFIT` (catalog profit) with
`WS_NET_PAID` (web revenue) in the same ratio, computing an impossible
123% return rate. Synonyms alone weren't sufficient -- added a blunt,
explicit disambiguation rule directly in the semantic filter's system
prompt (and reinforced at the planning level, where the ambiguous wording
originates): revenue means `*_NET_PAID`, profit means `*_NET_PROFIT`,
they are never interchangeable, named explicitly as a commonly-confused
pair rather than left to synonym matching alone.

**Fixed -- a fabricated 0% growth KPI, and a deeper gap it exposed.** A
period-over-period KPI's generated SQL had `curr` and `prev` as
byte-for-byte identical subqueries -- no period filtering existed
anywhere, so it computed `(X-X)/X = 0` always, and the narrative
presented that fabricated zero as a real finding ("growth is flat"). Root
cause: this system has no concept of a selected time period anywhere in
the pipeline -- no date-range parameter exists at all, so no
period-comparison KPI can be answered correctly, but nothing stopped one
from being planned. Made worse by Phase 2 selecting `TIME_DIM`
(time-of-day: hour/minute/second) instead of `DATE_DIM` (calendar dates)
-- likely triggered by the word "period" lexically matching "time".
Fixed two ways: the planner is now told not to design period-over-period
comparison KPIs at all, since the system genuinely cannot compute them
(a real feature gap, not a prompt failure -- the honest fix is "don't
attempt it," not "attempt it better"); and the semantic filter now has an
explicit rule distinguishing `TIME_DIM` from `DATE_DIM`.

**Fixed -- confirmed with full evidence this time, not guessed at.**
`kpi_3`'s `phase 2 selected` output showed `metrics: {}` -- Ollama tried
`WR_ORDER_NUMBER`/`CR_ORDER_NUMBER` (raw dimension columns) as metric
names, despite `WR_RETURN_COUNT`/`CR_RETURN_COUNT` existing in the
catalog with matching synonyms. This confirms the diagnostic visibility
added last round did its job: this is Phase 2 reaching for the column
that *feeds* a count instead of the pre-built count metric, not a Phase 3
compliance issue. Added an explicit rule: never put a raw dimension
column in the metrics section, and for count-style instructions, look
specifically for a metric already wrapped in `count(...)`.

**Not fixed -- flagged as needing a different strategy, not a fifth
prompt attempt.** The UNION ALL fan-out issue (Finding B, two rounds
running) is still present in `kpi_2` -- the same 4-way fan-out join
chain survived a second round of strengthened prompt examples. This is
the fourth documented occurrence. Given the cardinality problem needed
actual deterministic code before it was reliably solved (prompting alone
plateaued there too), the fan-out problem has likely reached the same
point: worth considering a deterministic post-hoc check on generated SQL
(e.g. detecting a fact table joined to another fact table via a shared
dimension column, and rejecting/retrying with a concrete error) rather
than a fifth attempt at prompt wording. Not implemented this round --
noting it clearly as the next real decision point rather than patching
around it again.

Also fixed the confusing `test_phase4.py` display for auto-excluded
visuals (was showing `-- None (x=None, y=None, color_by=None)`, now shows
`UNAVAILABLE (no valid chart type/column for this data)`) -- this was
working correctly, just displayed unclearly.

## A mixed run: one query fully clean, three more findings from the other

Query 2 fully succeeded this time -- real narrative, correct
currency/percent formatting, no fallback. But reading the actual SQL
(both queries) surfaced three more things worth being honest about.

**Fixed -- a chart type can be "allowed" in the abstract while having no
real viable column.** `row2_1` hit the exact same finalize-collapse as
two rounds ago, and the earlier "auto-exclude" fix didn't catch it:
`allowed_chart_types(row2)` returned `['bar']` here (one categorical
column + one numeric column is a technically valid bar-chart *shape*),
so the empty-list check didn't fire. But the only categorical column was
`D_DATE_ID`, a daily business key with 1,823 distinct values -- no real
column could ever satisfy `bar`'s cardinality cap. `bar` was a valid
*type*; nothing made it a valid *chart* for this data. Added
`_any_chart_type_viable`, which checks not just whether the data shape
fits a chart type, but whether at least one real column could actually
fill that type's grouping axis within its cardinality cap. Used in both
the prompt-context rendering and the response validator, so the two
stay consistent -- same principle as the earlier fix, extended to cover
this harder case. Guarded by a test reproducing the exact 1,823-value
scenario.

**Strengthened, with direct evidence of exactly how it keeps failing --
the UNION ALL fix still breaks once a branch needs its own dimension
join.** `row3_1`'s web branch didn't even use its own date column -- it
joined `WEB_RETURNS` to `CATALOG_RETURNS` via `CUSTOMER` just to reach
`cr.CR_RETURNED_DATE_SK`, instead of using `wr.WR_RETURNED_DATE_SK`
directly. `kpi_2`'s ratio calculation showed the same root confusion: a
4-way join chain fanning out through shared `customer_sk` on both sides.
Both share a pattern -- the model gets the *first* branch right, then
reaches for an alias from the wrong branch when the *second* branch also
needs a dimension join, instead of building that branch fresh. The
previous worked example only covered a bare `SUM` case. Added two more
concrete before/after examples directly in the SQL generation prompt:
one showing a UNION ALL where each branch also needs its own date join
(the exact `row3_1` failure), one showing a cross-channel ratio computed
from two independent per-channel subqueries rather than one fanned-out
join chain (the exact `kpi_2` failure). Not yet verified against a new
run -- this is now the third attempt at this specific problem, so I'd
treat the next run's evidence here skeptically rather than assume it's
solved.

**Not fixed -- flagged for more diagnostic visibility instead of a blind
patch.** Two KPIs (`kpi_3` in query 2, `kpi_4` in query 1) ignored the
count-style metrics added a few rounds back (`WR_RETURN_COUNT`,
`CR_RETURN_COUNT`, `SS_ORDER_COUNT`) and improvised instead --
`COUNT(DISTINCT CR_RETURNED_DATE_SK)` undercounts (it counts distinct
*days*, not distinct orders), and a 6-column tuple `DISTINCT` as an
order-uniqueness proxy is fragile even where roughly plausible. Whether
this is Phase 2 failing to select the metric (a synonym-matching gap,
same category as the revenue/profit fix) or Phase 3 selecting-but-
ignoring it can't be told from final SQL alone. Added the missing
visibility instead of guessing: `telemetry.py` now captures Phase 2's
full validated table/dimension/metric selection per visual, and
`test_phase4.py` prints it alongside the SQL. The next run should show
directly whether the count metrics were ever offered to the SQL agent in
the first place.

## Five more findings, from a run with full SQL visibility across two queries

**Fixed -- a validator contradiction that forced unfixable retry loops.**
`_render_visual_context` already tells the model a chart is UNAVAILABLE
when its data has no valid chart type at all (e.g. one bare numeric
column, zero categorical columns -- nothing in either row's chart menu
fits that shape). But `_to_dashboard_result` never checked for this
before demanding a response entry -- so the model correctly followed the
"exclude it" instruction, and validation then punished that exact
correct behavior as an omission error, forcing 3 retries against a
constraint that could never be satisfied. Fixed by excluding such charts
deterministically, before the model's response is even read -- the same
principle as the `unavailable` escape hatch, but automatic rather than
relying on the model to notice and comply. Guarded by a test confirming
this succeeds in one attempt with the model saying nothing about the
excluded chart at all.

**Fixed -- KPI queries with intermediate columns picked the wrong value.**
A "Catalog Return Rate" KPI's SQL selected three columns (sales amount,
returned amount, and the rate) -- reasonable for the SQL agent to show
its work, but `extract_kpi_value` grabbed the *first* numeric column
(the dollar amount), not the intended rate, so the KPI card displayed a
331-million-dollar figure under a "Rate" label. Fixed with a new
retriable condition in `sql_generation.py`: a KPI result (`is_kpi=True`,
now threaded through from `VisualSpec.kind`) with more than one column
triggers a repair prompt asking for exactly one, the same pattern as the
empty-result retry. A prompt rule was added too, and `extract_kpi_value`'s
fallback now prefers the *last* numeric column over the first as a
defense-in-depth backstop, matching the observed pattern that a final
computed ratio is typically the last thing selected. Two tests: one
confirming the retry fires and includes the real column list in the
repair prompt, one confirming a legitimate multi-column *chart* result
(`is_kpi=False`) is never affected.

**Fixed -- a schema ambiguity, confirmed as the real root cause of an
earlier dismissed finding.** The very first "suspicious near-identical
revenue/profit" anomaly, dismissed two rounds ago as non-reproducing, was
wrong to dismiss -- it reproduced again in a harder-to-spot form (profit
mislabeled as revenue in two Row 2 charts, rather than two identical KPI
values). Root cause: neither `SS_NET_PAID`/`CS_NET_PAID`/`WS_NET_PAID`
nor the `NET_PROFIT` metrics had "revenue" or "profit"/"margin" in their
synonym lists, so nothing in the schema anchored those specific words to
the correct column. Added `revenue`/`sales revenue`/`net sales
revenue`/`net revenue` to all three `NET_PAID` metrics, and
`profit`/`gross profit`/`margin`/`gross margin` to all three `NET_PROFIT`
metrics -- `CATALOG_SALES`'s `CS_NET_PROFIT` had no synonyms field at all
before this fix.

**Strengthened, not fully solved -- the UNION ALL fan-out fix works
reliably on simple cases, less so on complex ones.** Two of five
multi-fact-table queries in this run were genuinely clean (each `UNION
ALL` half queried its own fact table independently). The other three
still showed remnants of the old fan-out anti-pattern in more complex,
3+ table scenarios -- the abstract rule wasn't concrete enough to survive
added complexity. Added a worked before/after example directly in the SQL
generation prompt (the exact fan-out query from an earlier finding vs.
the correct standalone-per-half version) rather than relying on the
abstract rule alone. Not verified against a new run yet -- worth checking
specifically on complex (3+ table) multi-channel instructions next time.

**Not fixed -- a genuine structural gap, worth naming rather than
patching around.** One query produced `JOIN CATALOG_SALES cs ON 1 = 0`
-- an always-false join guaranteeing zero rows on that half of a `UNION
ALL`. `WEB_RETURNS` has no direct path to `PROMOTION` (promotion info
only exists on the sales side, reachable via `WS_PROMO_SK`), and Phase 2
never selected `WEB_SALES` as a bridge table since the instruction was
framed entirely around returns. The model produced a self-defeating
workaround instead of correctly bridging through `WEB_SALES` or
admitting the data wasn't reachable. Fixing this properly means teaching
Phase 1/2 to recognize when a needed dimension is only reachable through
an intermediate fact table not yet in scope -- a real extension to the
join-resolution architecture, not a prompt tweak. Left as a known
limitation rather than rushed.

## Three more findings, from the run with full SQL visibility

**The earlier "suspicious near-identical revenue/profit" anomaly did not
reproduce.** This run computed them as properly distinct values with the
correct column (`SUM(SS_NET_PROFIT)`). Logged as a known residual risk --
SQL that executes successfully but computes the wrong thing can't be
fully caught by execution-based guardrails alone -- rather than chased
further, since there was nothing concrete left to fix.

**A real, reproducible SQL correctness bug: the SQL agent ignored an
explicit aggregation grain.** An instruction said "aggregated at the
month level"; the generated SQL grouped by `D_DATE_ID` (a daily business
key, 1,823 distinct values) instead of a month-level column. The
cardinality validator correctly rejected the resulting unreadable axis --
but finalize can only pick among columns that already exist in an
already-executed result, so it retried an unfixable constraint 3 times
and took the *entire* dashboard's narrative down with it, even though the
other 7 visuals were fine. Fixed two ways: (1) an explicit grain-matching
rule added to the SQL generation prompt (`sql_generation.py`) -- match
the exact requested grain, never a finer one; (2) more importantly, a
structural fix in `finalizer.py` -- the model can now explicitly mark a
single chart `"unavailable": true` when no valid spec exists for it,
instead of the whole finalize call failing when just one visual is
unfixable. One bad visual now degrades to one placeholder, not zero
working charts.

**A more serious bug: joining two independent fact tables produces
silently wrong totals.** An instruction asking for "web and catalog
[returns] combined" produced `FROM CATALOG_RETURNS cr JOIN CUSTOMER c ...
JOIN WEB_RETURNS wr ...` -- joining two fact tables together through a
shared customer. For any customer with more than one return in each
channel, this is a classic join fan-out: matching rows multiply against
each other, silently inflating the total. The correct pattern for
"channel A and channel B combined" is `UNION ALL` (query each fact table
independently, then stack) -- never a join through a shared dimension.
The same anti-pattern leaked into a `UNION ALL` query too, where the
"web" half bizarrely still routed through `CATALOG_RETURNS` and `CUSTOMER`
to reach `WEB_RETURNS`. Fixed with an explicit rule in the SQL generation
prompt: multiple fact tables in scope + an instruction asking to combine
across them means `UNION ALL`, and a fact table should only ever be
joined to its own dimension tables, never to another fact table.

This is exactly why `telemetry.py` now captures real SQL per visual --
none of these three findings were diagnosable from KPI/chart values
alone, and two of them (grain mismatch, join fan-out) produce output that
looks completely plausible unless you read the actual query.

## Two more real findings, from the run after all three axis-cardinality
## fixes above

Both dashboards fully finalized this time (no more chart-validation
failures), confirming those fixes hold across different queries. Two new,
different issues surfaced:

**A schema gap, not a code bug -- fixed.** A KPI instruction along the
lines of "number of returned orders" caused Ollama to hallucinate
`WR_ORDER_NUMBER`/`CR_ORDER_NUMBER` as *metrics* and get correctly
rejected by validation -- but the visual then had nothing valid to fall
back to, since the semantic schema's metrics blocks only ever defined
`sum`/`avg` measures. There was no way to answer any "count of X" style
question at all. Added `COUNT(DISTINCT ...)` metrics to all 6 fact/return
tables (`SS_ORDER_COUNT`, `CS_ORDER_COUNT`, `WS_ORDER_COUNT`,
`SR_RETURN_COUNT`, `CR_RETURN_COUNT`, `WR_RETURN_COUNT`), mirroring the
same pattern established earlier for the `sum`/`avg` metrics -- same
formatting, same synonym-based matching for Ollama's benefit.

**A suspicious value, not yet diagnosed -- diagnostics added, needs your
next run to confirm.** One dashboard reported "Store Sales Revenue" and
"Gross Profit" as 4,736,735,182.53 and 4,736,735,132.03 -- a relative
difference of about 1 in 100 million. That's not two real business
metrics landing close together; it's almost certainly the same
underlying SUM computed for both, meaning the SQL agent likely picked the
wrong column for one of them. This is exactly the failure mode Phase 3's
guardrails (does it execute, is it non-empty) cannot catch, since DuckDB
has no way to know `SUM` of the wrong column is wrong -- a technically
valid, semantically incorrect query. Rather than guess at a fix without
evidence, added visibility instead: `telemetry.py` now captures the
actual generated SQL (and source instruction) per visual, and
`scripts/test_phase4.py` prints both for every visual, not just failures.
Next run should show exactly what "Gross Profit" computed and why.
=======
# Agentic_Dashboard_v2
Agentic Dashboard built on TCP-DS data
>>>>>>> 74ded11ae541c289ab234605630a5531c54eec22
