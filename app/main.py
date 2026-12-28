"""Loopback-only document workspace. Run from the repository root."""
import os
from functools import lru_cache
from pathlib import Path
from threading import RLock
import time
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .documents import extract, preview, examples, tesseract
from .engine import respond, VectorStore
from .storage import Store, key

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
MAX_BYTES = 15 * 1024**2
MAX_FILES = 8


class Prompt(BaseModel):
    documents: list[str] = Field(min_length=1, max_length=MAX_FILES)
    mode: Literal["ask", "compare", "summary", "practice"] = "ask"
    question: str = Field(default="", max_length=1000)
    thread: str | None = Field(None, pattern="^[a-f0-9]{32}$")
    count: int = Field(default=4, ge=1, le=8)


def create_app(target=None, *, allow_react=True):
    app = FastAPI(title="Folio", docs_url=None, redoc_url=None)
    db = Store(target or os.getenv("FOLIO_DATABASE_URL") or ROOT / "data/folio.sqlite3")
    mutation = RLock()
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
    vendor = {"react.js": ROOT / "node_modules/react/umd/react.production.min.js",
              "react-dom.js": ROOT / "node_modules/react-dom/umd/react-dom.production.min.js"}
    react = allow_react and all(p.is_file() for p in vendor.values())

    @app.middleware("http")
    async def guard(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return Response("Local requests only", status_code=403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return Response("Local requests only", status_code=403)
        if request.method == "POST":
            size = request.headers.get("content-length", "")
            if not size.isdigit() or int(size) > 50 * 1024**2:
                return Response("Request too large or missing length", status_code=413)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        return response

    @lru_cache(maxsize=2)
    def index(ids):
        pages = db.read(ids)
        if sum(len(p["body"]) for p in pages) > 1600000:
            raise ValueError("Select fewer files. Maximum 1.6 million characters per query.")
        return VectorStore(pages), {p["doc"]: p["name"] for p in pages}

    @app.get("/api/state")
    def state():
        threads = {}
        for item in db.history():
            t = item["thread"]
            if t not in threads:
                threads[t] = {"id": t, "created": item["created"], "size": 0}
            threads[t]["size"] += 1
            threads[t]["title"] = item["question"] or {
                "summary": "Document summary", "practice": "Practice questions",
                "compare": "Document comparison"}.get(item["mode"], "New chat")
        return {"documents": db.library(), "threads": list(threads.values()),
                "ocr": bool(tesseract()), "model": os.getenv("FOLIO_OLLAMA_MODEL") or "Offline extractive",
                "retriever": os.getenv("FOLIO_RETRIEVER", "tfidf"),
                "storage": "PostgreSQL" if db.postgres else "SQLite", "react": react}

    def ingest(files, force=False):
        records = []
        for name, raw in files:
            if not 0 < len(raw) <= MAX_BYTES:
                raise HTTPException(413, f"{name} is empty or over 15 MB.")
            try:
                pages, warnings = extract(name, raw, force)
            except ValueError as exc:
                raise HTTPException(422, f"{name}: {exc}") from exc
            except (RuntimeError, OSError) as exc:
                raise HTTPException(422, f"Cannot parse {name}.") from exc
            records.append((name, raw, pages, warnings))
        with mutation:
            return {"ids": db.save(records)}

    @app.post("/api/upload")
    def upload(files: list[UploadFile] = File(...), force_ocr: bool = Form(False)):
        if len(files) > MAX_FILES:
            raise HTTPException(422, "Maximum 8 files per upload.")
        return ingest([(Path((f.filename or "").replace("\\", "/")).name[:200],
                        f.file.read(MAX_BYTES + 1)) for f in files], force_ocr)

    @app.post("/api/examples")
    def demo():
        return ingest(examples())

    @app.get("/api/pages/{doc}/{num}")
    def source(doc: str, num: int, image: bool = False):
        page = db.source(doc, num)
        if page is None:
            raise HTTPException(404, "Page not found.")
        is_pdf = page["name"].lower().endswith(".pdf")
        if image and is_pdf:
            return Response(preview(page["original"], num), media_type="image/png")
        return {"name": page["name"], "body": page["body"], "method": page["method"],
                "pdf": is_pdf, "page": num}

    @app.post("/api/query")
    def query(q: Prompt):
        ids = tuple(dict.fromkeys(q.documents))
        question = q.question.strip()
        if q.mode == "ask" and not question:
            raise HTTPException(422, "Type a question first.")
        if q.mode == "compare" and len(ids) < 2:
            raise HTTPException(422, "Select two or more documents.")
        try:
            vector_store, docs = index(ids)
            result = respond(vector_store, docs, q.mode, question, q.count)
        except KeyError:
            raise HTTPException(404, "One of the documents no longer exists.") from None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        turn = {**result, "id": key(), "thread": q.thread or key(), "documents": ids,
                "question": question, "mode": q.mode, "created": time.time()}
        with mutation:
            if not set(ids).issubset({r["id"] for r in db.library()}):
                raise HTTPException(409, "The selection changed. Try again.")
            db.remember(turn)
        return turn

    @app.get("/api/history/{thread}")
    def history(thread: str):
        return db.history(thread)

    @app.delete("/api/history/{thread}")
    def clear(thread: str):
        db.clear(thread)
        return {"ok": True}

    @app.delete("/api/documents/{doc}")
    def forget(doc: str):
        with mutation:
            db.forget(doc)
            index.cache_clear()
        return {"ok": True}

    @app.get("/vendor/{file}")
    def js(file: str):
        if react and file in vendor:
            return FileResponse(vendor[file], media_type="application/javascript")
        raise HTTPException(404)

    @app.get("/")
    def home():
        return FileResponse(WEB / "index.html")

    app.mount("/web", StaticFiles(directory=WEB), name="web")
    return app
