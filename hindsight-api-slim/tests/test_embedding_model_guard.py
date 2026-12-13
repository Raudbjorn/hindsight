"""Startup refuses vectors from another embedding model, not only another dimension.

Two models of the same size write vectors of the same shape from unrelated spaces. Without a
recorded model the dimension check passes, the server starts, and every recall compares the
query with noise while still returning rows -- the failure is silent. ``hindsight-admin reembed``
records the model on ``memory_units.embedding`` (its comment); ``_check_embedding_model`` compares
that record with the configured model at startup.
"""

import logging

import pytest
from sqlalchemy import create_engine, text

from hindsight_api import migrations
from hindsight_api.migrations import _check_embedding_model

MODEL_A = "openai:voyage-3.5:1024"
MODEL_B = "openai:voyage-code-4:1024"


@pytest.fixture
def engine(fresh_db_url):
    eng = create_engine(fresh_db_url)
    with eng.begin() as conn:
        # fresh_db_url is one database per module: start every test from a new table.
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        conn.execute(text("DROP TABLE IF EXISTS public.memory_units"))
        conn.execute(text("CREATE TABLE public.memory_units (id int PRIMARY KEY, embedding vector(3))"))
    yield eng
    eng.dispose()


def _recorded(engine) -> str | None:
    with engine.connect() as conn:
        return conn.execute(text("SELECT col_description('public.memory_units'::regclass, 2)")).scalar()


def _record(engine, model: str) -> None:
    with engine.begin() as conn:
        conn.execute(text("COMMENT ON COLUMN public.memory_units.embedding IS :m"), {"m": model})


def _store_a_vector(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO public.memory_units VALUES (1, '[1,0,0]')"))


def _check(engine, model: str) -> None:
    with engine.connect() as conn:
        _check_embedding_model(conn, "public", "memory_units", model)


def test_empty_column_records_the_configured_model(engine):
    _check(engine, MODEL_B)
    # The id holds colons: recorded verbatim, not mangled into bind markers.
    assert _recorded(engine) == MODEL_B
    _check(engine, MODEL_B)  # idempotent


def test_empty_column_with_an_old_record_takes_the_new_one(engine):
    """An empty table is resized freely on a dimension change; its record follows the model."""
    _record(engine, MODEL_A)
    _check(engine, MODEL_B)
    assert _recorded(engine) == MODEL_B


def test_populated_column_under_the_same_model_starts(engine):
    _record(engine, MODEL_B)
    _store_a_vector(engine)
    _check(engine, MODEL_B)


def test_populated_column_under_another_model_refuses_to_start(engine):
    _record(engine, MODEL_A)
    _store_a_vector(engine)
    with pytest.raises(RuntimeError) as refused:
        _check(engine, MODEL_B)
    message = str(refused.value)
    assert MODEL_A in message and MODEL_B in message
    assert "hindsight-admin reembed" in message
    # The way out when the vectors really are the configured model's (same model, new provider name).
    assert f"COMMENT ON COLUMN public.memory_units.embedding IS '{MODEL_B}'" in message
    assert _recorded(engine) == MODEL_A  # nothing rewritten on the way out


def test_a_role_that_cannot_record_the_model_still_starts(engine, fresh_db_url, caplog):
    """COMMENT needs ownership; a server role that is not the owner (migrations run by another role
    via migration_database_url) must still boot, with a warning."""
    import uuid

    from sqlalchemy import make_url

    role = f"hs_app_{uuid.uuid4().hex[:8]}"
    with engine.begin() as conn:
        conn.execute(text(f"CREATE ROLE {role} LOGIN PASSWORD 'pw'"))
        conn.execute(text(f"GRANT SELECT ON public.memory_units TO {role}"))
    app_engine = create_engine(make_url(fresh_db_url).set(username=role, password="pw"))
    try:
        with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
            with app_engine.connect() as conn:
                _check_embedding_model(conn, "public", "memory_units", MODEL_B)
        assert "Could not record embedding model" in caplog.text
        assert _recorded(engine) is None
    finally:
        app_engine.dispose()
        with engine.begin() as conn:
            conn.execute(text(f"REVOKE ALL ON public.memory_units FROM {role}"))
            conn.execute(text(f"DROP ROLE {role}"))


def test_populated_column_without_a_record_warns_and_starts(engine, caplog):
    """Every deployment from before the check: refusing would stop them all, so only warn."""
    _store_a_vector(engine)
    with caplog.at_level(logging.WARNING, logger=migrations.logger.name):
        _check(engine, MODEL_B)
    assert "no recorded embedding model" in caplog.text
    assert _recorded(engine) is None  # unknown stays unknown: no guess is recorded


def test_migration_passes_the_model_through(monkeypatch):
    seen = {}

    def fake_ensure(database_url, required_dimension, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(migrations, "run_migrations", lambda *a, **k: None)
    monkeypatch.setattr(migrations, "ensure_embedding_dimension", fake_ensure)
    migrations._migrate_one_schema_pg(
        "postgresql://unused",
        "public",
        migration_database_url=None,
        embedding_dimension=1024,
        vector_extension="pgvector",
        text_search_extension="native",
        pg_search_tokenizer=None,
        ensure_extensions=False,
        embedding_model=MODEL_B,
    )
    assert seen["embedding_model"] == MODEL_B
