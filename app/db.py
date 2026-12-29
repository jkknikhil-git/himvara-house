"""Connection pool, schema creation and seed data."""
import json
from datetime import datetime, timedelta
from pathlib import Path

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import HOTEL_TZ, ROOT, settings

_pool: ConnectionPool | None = None


def init_pool(url: str | None = None, max_size: int = 10) -> ConnectionPool:
    global _pool
    url = url or settings.database_url
    if not url:
        raise RuntimeError("DATABASE_URL is not set. See README, 'Run it locally'.")
    _pool = ConnectionPool(
        url,
        min_size=1,
        max_size=max_size,
        # Neon suspends idle databases, so test a connection before handing it out.
        check=ConnectionPool.check_connection,
        # Poolers such as PgBouncer do not support server-side prepared statements.
        kwargs={"row_factory": dict_row, "prepare_threshold": None},
        open=True,
    )
    return _pool


def pool() -> ConnectionPool:
    return _pool or init_pool()


def close_pool() -> None:
    global _pool
    if _pool:
        _pool.close()
        _pool = None


def migrate() -> None:
    with pool().connection() as conn:
        # Two app instances starting together must not race on CREATE TABLE.
        conn.execute("SELECT pg_advisory_xact_lock(7001)")
        conn.execute((Path(__file__).parent / "schema.sql").read_text(encoding="utf-8"))


def seed(with_demo_stays: bool = True) -> None:
    """Insert the hotel's rooms once. Demo stays make the live grid look lived in."""
    data = json.loads((ROOT / "data" / "inventory.json").read_text(encoding="utf-8"))
    with pool().connection() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(7002)")
        if conn.execute("SELECT 1 FROM rooms LIMIT 1").fetchone():
            return
        for t in data["room_types"]:
            conn.execute(
                """INSERT INTO room_types VALUES (%(id)s, %(slug)s, %(name)s, %(max_guests)s,
                   %(weekday_rate)s, %(weekend_rate)s, %(summary)s)""", t)
            for number in t["rooms"]:
                conn.execute("INSERT INTO rooms (id, number, room_type_id) VALUES (%s, %s, %s)",
                             (int(number), number, t["id"]))
        if with_demo_stays:
            today = datetime.now(HOTEL_TZ).date()
            for s in data["demo_stays"]:
                start = today + timedelta(days=s["starts_in"])
                conn.execute(
                    """INSERT INTO reservations (room_id, stay, status, session_id)
                       VALUES (%s, daterange(%s, %s), %s, 'seed')""",
                    (s["room"], start, start + timedelta(days=s["nights"]), s["status"]))
