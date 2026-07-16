"""
Run this after setting up .env, pulling the Ollama model, and generating
TPC-DS data, to confirm every piece of the environment actually works
before writing any pipeline logic on top of it.

    python scripts/verify_setup.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings
from src.schema.loader import load_semantic_schema, summarize_schema, SchemaLoadError
from src.clients.exceptions import LLMCallError


PASS = "[ OK ]"
FAIL = "[FAIL]"
WARN = "[WARN]"


def check_env_file() -> bool:
    print("\n-- .env configuration --")
    problems = settings.validate_for_runtime()
    if problems:
        for p in problems:
            print(f"{FAIL} {p}")
        return False
    print(f"{PASS} Required settings present")

    # Circuit breaker values have been raised over the course of this
    # project as real run data came in (a single failing visual can
    # legitimately need 20-40s of retries, and an 8-visual dashboard with
    # a couple of retries needs more than 25 total LLM calls). .env is
    # gitignored/personal, so updates to .env.example's defaults never
    # propagate to an already-created .env -- this catches that drift
    # instead of silently skipping visuals for no visible reason.
    recommended_min_timeout = 180
    recommended_min_calls = 60
    if settings.pipeline_timeout_seconds < recommended_min_timeout:
        print(f"{WARN} PIPELINE_TIMEOUT_SECONDS is {settings.pipeline_timeout_seconds}, "
              f"below the recommended minimum of {recommended_min_timeout}. A low value here "
              f"causes visuals to be silently skipped ('skipped_budget') well before you run out "
              f"of real OpenAI credits -- update .env to match .env.example's current default.")
    if settings.max_llm_calls_per_run < recommended_min_calls:
        print(f"{WARN} MAX_LLM_CALLS_PER_RUN is {settings.max_llm_calls_per_run}, "
              f"below the recommended minimum of {recommended_min_calls}. Same effect as an old "
              f"timeout -- update .env to match .env.example's current default.")
    return True


def check_semantic_schema() -> bool:
    print("\n-- Semantic schema --")
    try:
        schema = load_semantic_schema(settings.semantic_schema_full_path)
    except SchemaLoadError as e:
        print(f"{FAIL} {e}")
        return False
    print(f"{PASS} Loaded from {settings.semantic_schema_full_path}")
    for line in summarize_schema(schema).splitlines():
        print(f"       {line}")
    return True


def check_duckdb() -> bool:
    print("\n-- DuckDB / TPC-DS data --")
    if not settings.duckdb_full_path.exists():
        print(f"{FAIL} No database found at {settings.duckdb_full_path}")
        print(f"       Run: python -m src.db.setup_tpcds")
        return False

    import duckdb
    con = duckdb.connect(str(settings.duckdb_full_path), read_only=True)
    try:
        tables = con.sql("""
            SELECT table_name FROM information_schema.tables
            WHERE table_schema = 'main'
        """).fetchall()
    finally:
        con.close()

    if not tables:
        print(f"{FAIL} Database exists but has no tables. Run: python -m src.db.setup_tpcds")
        return False

    print(f"{PASS} {len(tables)} tables found in {settings.duckdb_full_path}")
    return True


def check_ollama() -> bool:
    print("\n-- Ollama (local) --")
    try:
        from src.clients.ollama_client import OllamaClient
        client = OllamaClient()
        models = client.list_local_models()
    except LLMCallError as e:
        print(f"{FAIL} {e}")
        return False
    except Exception as e:
        print(f"{FAIL} Unexpected error reaching Ollama: {e}")
        return False

    print(f"{PASS} Reachable at {settings.ollama_host}, {len(models)} model(s) pulled")
    if settings.ollama_model in models:
        print(f"{PASS} Configured model '{settings.ollama_model}' is pulled")
    else:
        print(f"{WARN} Configured model '{settings.ollama_model}' not found locally.")
        print(f"       Pulled models: {models}")
        print(f"       Run: ollama pull {settings.ollama_model}")
        return False
    return True


def check_openai() -> bool:
    print("\n-- OpenAI --")
    try:
        from src.clients.openai_client import OpenAIClient
        client = OpenAIClient()
        models = client.list_models()
    except LLMCallError as e:
        print(f"{FAIL} {e}")
        return False
    except Exception as e:
        print(f"{FAIL} Unexpected error reaching OpenAI: {e}")
        return False

    print(f"{PASS} API key valid, {len(models)} models visible to this account")

    for label, configured in (
        ("orchestrator", settings.openai_model_orchestrator),
        ("sql", settings.openai_model_sql),
    ):
        if configured in models:
            print(f"{PASS} Configured {label} model '{configured}' is available")
        else:
            print(f"{WARN} Configured {label} model '{configured}' was not found in "
                  f"your account's model list. Double-check the exact name in .env "
                  f"-- model naming changes over time.")
    return True


def main() -> None:
    print("Verifying agentic dashboard environment...")
    results = {
        ".env": check_env_file(),
        "semantic schema": check_semantic_schema(),
        "duckdb": check_duckdb(),
        "ollama": check_ollama(),
        "openai": check_openai(),
    }

    print("\n== Summary ==")
    for name, ok in results.items():
        print(f"{PASS if ok else FAIL} {name}")

    if all(results.values()):
        print("\nEnvironment is ready for Phase 1 (deterministic core).")
        sys.exit(0)
    else:
        print("\nFix the FAIL items above before moving on.")
        sys.exit(1)


if __name__ == "__main__":
    main()
