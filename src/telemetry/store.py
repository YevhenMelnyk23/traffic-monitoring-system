import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

from src.common import RUNTIME


class EventStore:
    def __init__(self, path=RUNTIME / "events.sqlite"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    uuid TEXT PRIMARY KEY, occurred REAL NOT NULL, payload TEXT NOT NULL,
                    sent INTEGER NOT NULL DEFAULT 0, mirrored REAL NOT NULL DEFAULT 0);
                CREATE INDEX IF NOT EXISTS outbox ON events(sent, mirrored, occurred);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=4)

    def put(self, events):
        with closing(self.connect()) as db, db:
            db.executemany(
                "INSERT OR IGNORE INTO events(uuid,occurred,payload) VALUES(?,?,?)",
                [
                    (
                        e["uuid"],
                        e["occurred"],
                        json.dumps(e, ensure_ascii=False, sort_keys=True),
                    )
                    for e in events
                ],
            )

    def pending(self, mirror=False, limit=100):
        clause = (
            "AND mirrored < ? ORDER BY mirrored, occurred"
            if mirror
            else "ORDER BY occurred"
        )
        args = (time.time() - 60, limit) if mirror else (limit,)
        with closing(self.connect()) as db:
            return [
                r[0]
                for r in db.execute(
                    f"SELECT payload FROM events WHERE sent=0 {clause} LIMIT ?", args
                )
            ]

    def mark(self, ids, sent=False):
        if sent:
            sql = "UPDATE events SET sent=1 WHERE uuid=?"
            params = [(i,) for i in ids]
        else:
            now = time.time()
            sql = "UPDATE events SET mirrored=? WHERE uuid=?"
            params = [(now, i) for i in ids]
        with closing(self.connect()) as db, db:
            db.executemany(sql, params)

    def recent(self, limit=40):
        with closing(self.connect()) as db:
            return [
                {**json.loads(p), "sent": bool(sent)}
                for p, sent in db.execute(
                    "SELECT payload,sent FROM events ORDER BY occurred DESC LIMIT ?",
                    (limit,),
                )
            ]
