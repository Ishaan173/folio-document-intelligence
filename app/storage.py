"""Small local store. Maintain one transaction per operation on both drivers."""
from contextlib import contextmanager
from pathlib import Path
import json
import sqlite3
import uuid
from urllib.parse import urlsplit


def key():
    return uuid.uuid4().hex


class Store:
    def __init__(self, target):
        self.target = str(target)
        self.postgres = self.target.startswith(("postgres://", "postgresql://"))
        if self.postgres:
            parts = urlsplit(self.target)
            if parts.hostname not in {"127.0.0.1", "localhost", "::1"} or parts.query:
                raise ValueError("Use a loopback PostgreSQL URL without query parameters.")
        if not self.postgres:
            if "://" in self.target:
                raise ValueError("Use a PostgreSQL URL or a local SQLite path")
            Path(self.target).parent.mkdir(parents=True, exist_ok=True)
        binary = "BYTEA" if self.postgres else "BLOB"
        with self.connect() as run:
            run(f"""CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY, name TEXT NOT NULL, original {binary} NOT NULL,
                created DOUBLE PRECISION NOT NULL, warnings TEXT NOT NULL)""")
            run("""CREATE TABLE IF NOT EXISTS pages (
                doc TEXT REFERENCES documents(id) ON DELETE CASCADE,
                num INTEGER NOT NULL, body TEXT NOT NULL, method TEXT NOT NULL,
                PRIMARY KEY(doc,num))""")
            run("""CREATE TABLE IF NOT EXISTS turns (
                id TEXT PRIMARY KEY, thread TEXT NOT NULL, created DOUBLE PRECISION NOT NULL,
                payload TEXT NOT NULL)""")
            run("""CREATE TABLE IF NOT EXISTS scopes (
                turn TEXT REFERENCES turns(id) ON DELETE CASCADE,
                doc TEXT REFERENCES documents(id) ON DELETE CASCADE,
                PRIMARY KEY(turn,doc))""")

    @contextmanager
    def connect(self):
        if self.postgres:
            import psycopg
            from psycopg.rows import dict_row
            db = psycopg.connect(self.target, row_factory=dict_row)
        else:
            db = sqlite3.connect(self.target, timeout=15)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")

        def run(sql, params=()):
            return db.execute(sql.replace("?", "%s") if self.postgres else sql, params)
        try:
            yield run
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def save(self, records):
        import time
        ids = []
        with self.connect() as run:
            for name, raw, pages, warnings in records:
                doc = key()
                ids.append(doc)
                run("INSERT INTO documents VALUES (?,?,?,?,?)",
                    (doc, name, raw, time.time(), json.dumps(warnings)))
                for num, (body, method) in enumerate(pages, 1):
                    run("INSERT INTO pages VALUES (?,?,?,?)", (doc, num, body, method))
        return ids

    def library(self):
        with self.connect() as run:
            rows = run("""SELECT d.id,d.name,d.created,d.warnings,COUNT(p.num) AS pages,
                       SUM(CASE WHEN method='ocr' THEN 1 ELSE 0 END) AS ocr
                       FROM documents d JOIN pages p ON p.doc=d.id
                       GROUP BY d.id,d.name,d.created,d.warnings ORDER BY d.created DESC""")
            return [dict(dict(r), warnings=json.loads(r["warnings"])) for r in rows]

    def read(self, ids):
        with self.connect() as run:
            result = []
            for doc in ids:
                pages = run("""SELECT p.doc,d.name,p.num,p.body,p.method FROM pages p
                               JOIN documents d ON p.doc=d.id WHERE p.doc=? ORDER BY p.num""", (doc,)).fetchall()
                if not pages:
                    raise KeyError(doc)
                result.extend(dict(p) for p in pages)
            return result

    def source(self, doc, page):
        with self.connect() as run:
            return run("""SELECT d.name,d.original,p.body,p.method FROM pages p
                       JOIN documents d ON p.doc=d.id WHERE p.doc=? AND p.num=?""",
                       (doc, page)).fetchone()

    def forget(self, doc):
        with self.connect() as run:
            run("DELETE FROM turns WHERE id IN (SELECT turn FROM scopes WHERE doc=?)", (doc,))
            run("DELETE FROM documents WHERE id=?", (doc,))

    def remember(self, turn):
        with self.connect() as run:
            run("INSERT INTO turns VALUES (?,?,?,?)",
                (turn["id"], turn["thread"], turn["created"], json.dumps(turn)))
            for doc in turn["documents"]:
                run("INSERT INTO scopes VALUES (?,?)", (turn["id"], doc))

    def history(self, thread=None):
        with self.connect() as run:
            if thread:
                rows = run("SELECT payload FROM turns WHERE thread=? ORDER BY created", (thread,))
            else:
                rows = run("SELECT payload FROM turns ORDER BY created DESC")
            return [json.loads(r["payload"]) for r in rows]

    def clear(self, thread):
        with self.connect() as run:
            run("DELETE FROM turns WHERE thread=?", (thread,))
