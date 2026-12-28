"""Start a temporary loopback server for the JavaScript adapter test."""
from pathlib import Path
import os
import sys
import socket
import subprocess
import tempfile
import threading
import time

import uvicorn

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from app.main import create_app


def main():
    os.environ.update(FOLIO_RETRIEVER="tfidf", FOLIO_OLLAMA_MODEL="", FOLIO_EMBED_MODEL="")
    with tempfile.TemporaryDirectory() as tmp, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        app = create_app(Path(tmp) / "test.sqlite3", allow_react=False)
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        worker = threading.Thread(target=server.run, kwargs={"sockets":[sock]}, daemon=True)
        worker.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            subprocess.run(["node", "tests/ui_smoke.mjs"], cwd=root, check=True, timeout=45,
                           env={**os.environ,"FOLIO_TEST_URL":f"http://127.0.0.1:{port}"})
        finally:
            server.should_exit = True
            worker.join(5)


if __name__ == "__main__":
    main()
