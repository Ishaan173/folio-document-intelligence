"""Run with python -m unittest discover -v or pytest."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pymupdf as pdf
from fastapi.testclient import TestClient

from app.documents import tesseract
from app.local_ai import BackendError, validate
from app.main import create_app


def make_pdf(*pages):
    with pdf.open() as d:
        for body in pages:
            p = d.new_page()
            if body:
                p.insert_text((44, 90), body, fontsize=16)
        return d.tobytes()


def make_scan(body="Orchid laboratory opens on Monday."):
    with pdf.open(stream=make_pdf(body), filetype="pdf") as text:
        raw = text[0].get_pixmap(matrix=pdf.Matrix(3, 3)).tobytes("png")
    with pdf.open() as d:
        p = d.new_page()
        p.insert_image(p.rect, stream=raw)
        assert not p.get_text()
        return d.tobytes()


class Workspace(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, {"FOLIO_OLLAMA_MODEL": "", "FOLIO_RETRIEVER": "tfidf", "FOLIO_EMBED_MODEL": ""})
        env.start()
        self.addCleanup(env.stop)
        self.path = Path(temp.name) / "test.sqlite3"
        self.client = TestClient(create_app(self.path))
        self.addCleanup(self.client.close)

    def upload(self, *files):
        r = self.client.post("/api/upload", files=[("files", (name, data)) for name, data in files])
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()["ids"]

    def ask(self, ids, q="", mode="ask", **params):
        r = self.client.post("/api/query", json={"documents": ids, "question": q, "mode": mode, **params})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def samples(self):
        return self.client.post("/api/examples").json()["ids"]

    def test_multi_upload_physical_page_and_selection(self):
        ids = self.upload(("a.pdf", make_pdf("Sunlight is abundant.", "", "Wind turbines generate electricity.")),
                          ("b.txt", b"Wind turbines are expensive."))
        result = self.ask(ids[:1], "What do wind turbines generate?")
        r = result["groups"][0]["items"][0]
        self.assertEqual((r["page"], r["doc"], r["name"]), (3, ids[0], "a.pdf"))
        url = f"/api/pages/{ids[0]}/3"
        self.assertIn(r["quote"], self.client.get(url).json()["body"])
        self.assertTrue(self.client.get(url+"?image=true").content.startswith(b"\x89PNG"))
        self.assertEqual(self.client.get(url[:-1]+"4").status_code, 404)

    def test_sample_comparison(self):
        turn = self.ask(self.samples(), "When is the report deadline?", "compare")
        a,b = [g["items"][0] for g in turn["groups"]]
        self.assertEqual([a["page"],b["page"]],[2,2])
        self.assertIn("12 October", a["quote"])
        self.assertIn("18 March", b["quote"])
        self.assertIn("different", turn["intro"])

    def test_due_date_and_no_headers(self):
        ids = self.samples()[:1]
        turn = self.ask(ids, "What is the due date?")
        self.assertIn("October", turn["groups"][0]["items"][0]["quote"])
        summary = self.ask(ids, mode="summary")
        for item in summary["groups"][0]["items"]:
            self.assertNotIn("SAMPLE BRIEF", item["quote"])

    def test_partial_comparison(self):
        ids = self.upload(("a.txt", b"Tuition is free."), ("b.txt", b"Classes start in September."))
        out = self.ask(ids, "tuition", "compare")
        self.assertIn("Partial",out["intro"])
        self.assertFalse(out["groups"][1]["items"])

    def test_no_answer(self):
        ids = self.samples()
        for q in ["What is the capital of Norway?", "What is the report price?", "What is it?", "What is the report extension deadline?"]:
            answer = self.ask(ids, q)
            self.assertFalse(answer["available"], q)
            self.assertFalse(answer["groups"])

    def test_summary_and_questions(self):
        ids = self.samples()
        for mode in ["summary","practice"]:
            out = self.ask(ids, mode=mode, count=3)
            self.assertEqual(len(out["groups"]), 2)
            for g in out["groups"]:
                self.assertEqual(len(g["items"]), 3)
                for item in g["items"]:
                    self.assertTrue(item["page"] in [1,2])
                    if mode=="practice":
                        self.assertIn("_____",item["prompt"])
                        self.assertIn(item["answer"],item["quote"])

    def test_persist_history_and_delete(self):
        ids = self.samples()
        first = self.ask(ids, "deadline")
        thread = first["thread"]
        self.ask(ids[:1], "grade", thread=thread)
        url = "/api/history/"+thread
        with TestClient(create_app(self.path)) as client:
            self.assertEqual(len(client.get(url).json()),2)
            self.assertEqual(client.get("/api/state").json()["threads"][0]["size"], 2)
            client.delete("/api/documents/"+ids[1])
            self.assertEqual(len(client.get(url).json()),1)
            self.assertEqual(client.get(f"/api/pages/{ids[1]}/1").status_code,404)
            client.delete(url)
            self.assertEqual(client.get(url).json(),[])

    def test_text_pages_and_same_name(self):
        ids = self.upload(("a.txt",b"Title\fThe bridge is pink."),("a.txt",b"Buses run hourly."))
        result=self.ask(ids, "bridge")
        self.assertEqual(len(result["groups"]),1)
        self.assertEqual(result["groups"][0]["items"][0]["page"],2)
        self.assertNotEqual(*ids)

    def test_batch_is_atomic(self):
        r=self.client.post("/api/upload",files=[("files",("ok.txt",b"good")),("files",("bad.pdf",b"invalid"))])
        self.assertEqual(r.status_code,422)
        self.assertEqual(self.client.get("/api/state").json()["documents"],[])

    def test_validation_and_origin(self):
        ids=self.samples()
        for body in [{"documents":[]},{"documents":ids[:1],"mode":"compare"},
                     {"documents":ids,"question":"   "},{"documents":ids,"count":20}]:
            self.assertEqual(self.client.post("/api/query",json=body).status_code,422)
        self.assertEqual(self.client.get("/api/state",headers={"origin":"https://example.com"}).status_code,403)
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertEqual(self.client.get("/web/app.js").status_code,200)

    @unittest.skipUnless(tesseract(), "Tesseract not installed")
    def test_image_only_ocr(self):
        ids=self.upload(("image.pdf",make_scan()))
        item=self.ask(ids,"Orchid laboratory")["groups"][0]["items"][0]
        self.assertEqual(item["method"],"ocr")
        self.assertIn("Monday",item["quote"])

    @patch("app.documents.tesseract", return_value=None)
    def test_ocr_unavailable(self, _):
        r=self.client.post("/api/upload",files={"files":("scan.pdf",make_scan())})
        self.assertEqual(r.status_code,422)
        self.assertIn("Tesseract",r.text)

    @patch("app.engine.generate", side_effect=BackendError("unavailable"))
    def test_reader_fallback(self, reader):
        with patch.dict(os.environ,{"FOLIO_OLLAMA_MODEL":"test"}):
            result=self.ask(self.samples()[:1],"deadline")
        self.assertTrue(result["note"])
        self.assertTrue(result["available"])

    def test_reject_unverified_generated_span(self):
        with self.assertRaisesRegex(BackendError, "Citation quote"):
            validate({"claims":[{"text":"Invented", "sources":[{"id":0, "quote":"invented"}]}]},
                     [{"quote":"The date is 2 June."}])

    @unittest.skipUnless(tesseract(), "Tesseract not installed")
    def test_natural_question_on_real_ocr(self):
        ids = self.upload(("syllabus.pdf", make_scan("UNIT 4: Rainwater harvesting and flood mapping.")))
        out = self.ask(ids, "Can you list the main topics covered in Unit IV?")
        item = out["groups"][0]["items"][0]
        self.assertEqual((item["method"], item["page"]), ("ocr", 1))
        self.assertIn("rainwater", item["quote"].lower())
        self.assertFalse(self.ask(ids, "What are the fees in Unit 4?")["available"])
