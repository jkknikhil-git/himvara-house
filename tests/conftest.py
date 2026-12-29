"""Tests run against a real Postgres: mocks cannot show a race condition."""
import os
import uuid

import psycopg
import pytest

from app import db
from app.config import settings


@pytest.fixture(scope="session", autouse=True)
def database(tmp_path_factory):
    settings.chroma_dir = str(tmp_path_factory.mktemp("chroma"))
    base = os.environ.get("TEST_DATABASE_URL") or settings.database_url
    server = None
    if not base:
        import pgserver
        import tempfile
        server = pgserver.get_server(tempfile.mkdtemp(prefix="hotel-test-"))
        base = server.get_uri()
    # A throwaway database, so tests never touch real bookings.
    name = f"test_{uuid.uuid4().hex[:8]}"
    with psycopg.connect(base, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
    parts = psycopg.conninfo.conninfo_to_dict(base)
    parts["dbname"] = name
    db.init_pool(psycopg.conninfo.make_conninfo(**parts), max_size=40)
    db.migrate()
    db.seed(with_demo_stays=False)
    yield
    db.close_pool()
    with psycopg.connect(base, autocommit=True) as admin:
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
    if server:
        server.cleanup()


@pytest.fixture(autouse=True)
def clean():
    with db.pool().connection() as conn:
        conn.execute("TRUNCATE reservations, chat_messages")
    yield
