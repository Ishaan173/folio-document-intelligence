import sys
import importlib.util
import os

if __name__ == "__main__":
    required = {"fastapi": "fastapi", "uvicorn": "uvicorn", "multipart": "python-multipart",
                "pymupdf": "PyMuPDF", "sklearn": "scikit-learn", "numpy": "numpy"}
    if os.getenv("FOLIO_DATABASE_URL", "").startswith(("postgres://", "postgresql://")):
        required["psycopg"] = "psycopg"
    missing = [pkg for mod, pkg in required.items() if not importlib.util.find_spec(mod)]
    if missing:
        sys.exit("Missing prerequisites: " + ", ".join(missing) + ". See README.md.")
    from app.ocr import tesseract
    print("OCR executable:", tesseract() or "missing (set TESSERACT_CMD)")
    retriever = os.getenv("FOLIO_RETRIEVER", "tfidf").lower()
    if retriever not in {"tfidf", "faiss"}:
        sys.exit("FOLIO_RETRIEVER must be tfidf or faiss.")
    print("Requested retrieval:", retriever)
    if retriever == "faiss":
        from app.retrieval import faiss_module
        from app.local_ai import BackendError
        try:
            print("FAISS:", faiss_module().__version__, "encoder:",
                  os.getenv("FOLIO_EMBED_MODEL") or "feature hashing")
        except BackendError as exc:
            print(str(exc), "The app will fall back to TF-IDF.")
    elif os.getenv("FOLIO_EMBED_MODEL"):
        print("FOLIO_EMBED_MODEL is ignored when retrieval is tfidf.")
    print("Ask generator:", os.getenv("FOLIO_OLLAMA_MODEL") or "offline extractive")
    if os.getenv("FOLIO_OLLAMA_MODEL") or os.getenv("FOLIO_EMBED_MODEL"):
        print("Model names are configuration only. This check does not contact Ollama.")
    if "--check" in sys.argv:
        from app.main import create_app
        print("Core Python dependencies available.")
    else:
        import uvicorn
        from app.main import create_app
        uvicorn.run(create_app(), host="127.0.0.1", port=8765)
