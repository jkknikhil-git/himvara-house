"""Local Postgres with pgvector, no Docker or install needed. Leave it running; Ctrl+C stops it.

    python scripts/dev_db.py [data_dir]
"""
import sys
import time
from pathlib import Path

import pgserver

data = Path(sys.argv[1] if len(sys.argv) > 1 else ".pgdata").resolve()
data.parent.mkdir(parents=True, exist_ok=True)
server = pgserver.get_server(data)
print(f"DATABASE_URL={server.get_uri()}", flush=True)
try:
    while True:
        time.sleep(3600)
except KeyboardInterrupt:
    server.cleanup()
