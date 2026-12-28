"""Unit tests, explicit simulations, and conditional native/live integration tests."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from app.main import create_app
from app.engine import VectorStore, ask
from app.local_ai import validate, BackendError, embeddings
from app.ocr import tesseract
from benchmark.run import load, evaluate


def page(doc, number, text, method="text"):
    return dict(doc=doc, name=doc+".pdf", num=number, body=text, method=method)


PAGES = [page("a", 1, "The kiln uses compressed air."),
         page("b", 2, "The final report deadline is 18 March."),
         page("a", 3, "The final report deadline is 12 October.")]
SCOPE = {"a":"a.pdf", "b":"b.pdf"}


class NaturalQuestions(unittest.TestCase):
    def setUp(self):
        self.index = VectorStore([
            page("notes", 2, "Unit III: Fourier series, probability, and matrix algebra.", "ocr"),
            page("notes", 5, "UNIT - IV\n\nRainwater harvesting, smart meters and flood mapping.", "ocr"),
            page("notes", 6, "Exam fees, grading and attendance are posted at the office.", "ocr")
        ], "tfidf")

    def test_ocr_unit_paraphrases_and_exact_phrase(self):
        for q in ["What are the main topics covered in Unit 4?",
                  "Can you please list the key topics included in Unit IV of the uploaded syllabus?",
                  "What does unit four cover?", "Explain the contents of Unit 04 in simple words.",
                  "Show me the topics in unit number 4 from my notes.",
                  "What topics are in the 4th unit?", "rainwater harvesting", "unit-iv smart meters"]:
            with self.subTest(q=q):
                hits = self.index.rank("notes",q)
                self.assertEqual([h["page"] for h in hits],[5])
                self.assertIn("Rainwater",hits[0]["quote"])
                self.assertEqual(hits[0]["method"],"ocr")

    def test_reject_missing_unit_and_unknown_attribute(self):
        for q in ["What does unit 9 cover?", "What are the exam fees for Unit IV?",
                  "What topics about probability are in unit IV?", "Unit 4 quantum cryptography",
                  "Explain the topics on flood mapping in Unit 3", "What is the deadline for unit 4?",
                  "Unit IV smart meter installation price", "What is included?"]:
            with self.subTest(q=q):
                self.assertEqual(self.index.rank("notes",q),[])

    def test_two_subjects_need_both(self):
        index = VectorStore(PAGES,"tfidf")
        self.assertEqual(len(index.rank("a","kiln and report deadline")),2)
        self.assertEqual(index.rank("a","kiln and report penalties"),[])

    def test_scope_and_empty(self):
        self.assertEqual(VectorStore(PAGES,"tfidf").search(["b"],"kiln")[0],[])
        self.assertEqual(VectorStore([],"tfidf").search(["a"],"kiln")[0],[])


class FakeIP:
    """NumPy test double. This does not exercise the FAISS binary."""
    def __init__(self,d):
        self.d=d
        self.db=np.zeros((0,d),dtype=np.float32)

    @property
    def ntotal(self):
        return len(self.db)

    def add(self,x):
        assert x.dtype == np.float32 and x.flags.c_contiguous
        self.db=np.vstack([self.db,x])

    def search(self,x,k):
        scores=x @ self.db.T
        ids=np.argsort(-scores,axis=1)[:,:k]
        return np.take_along_axis(scores,ids,axis=1),ids


class SimulatedFaiss(unittest.TestCase):
    @patch("app.retrieval.faiss_module")
    def test_hash_shards_and_page_mapping(self,module):
        module.return_value.IndexFlatIP=FakeIP
        index=VectorStore(PAGES,"faiss","",strict=True)
        self.assertEqual(index.search(["a"],"report deadline")[0][0]["page"],3)
        self.assertEqual(index.search(["b"],"report deadline")[0][0]["page"],2)
        self.assertEqual(index.search(["b"],"kiln")[0],[])

    @patch("app.retrieval.faiss_module")
    @patch("app.local_ai.request")
    def test_semantic_without_lexical_overlap(self,request,module):
        module.return_value.IndexFlatIP=FakeIP
        request.side_effect=[{"embeddings":[[0,2],[3,0]]},{"embeddings":[[1,1]]},
                             {"embeddings":[[8,0]]},{"embeddings":[[-1,0]]}]
        index=VectorStore(PAGES,"faiss","fake",strict=True)
        rows,backend,_=index.search(SCOPE,"When is submission?")
        self.assertEqual(backend,"faiss-ollama")
        self.assertEqual(rows[0]["page"],3)
        self.assertEqual(index.search(SCOPE,"unrelated")[0],[])

    @patch("app.retrieval.faiss_module")
    @patch("app.local_ai.request")
    def test_query_failure_is_visible_and_strict(self,request,module):
        module.return_value.IndexFlatIP=FakeIP
        request.side_effect=[{"embeddings":[[1,0]]},BackendError("query failed"),BackendError("query failed")]
        index=VectorStore(PAGES[:1],"faiss","fake")
        out=ask(index,{"a":"a.pdf"},"kiln",model="")
        self.assertEqual(out["retriever"],"tfidf")
        self.assertIn("fallback",out["note"])
        index.strict=True
        with self.assertRaises(BackendError):
            ask(index,{"a":"a.pdf"},"kiln",model="",strict=True)

    @patch("app.retrieval.faiss_module",side_effect=BackendError("missing binary"))
    def test_fallback_and_strict_error(self,_):
        index=VectorStore(PAGES,"faiss","")
        result=ask(index,SCOPE,"deadline",model="")
        self.assertIn("fallback",result["note"])
        self.assertEqual(result["retriever"],"tfidf")
        with self.assertRaises(BackendError):
            VectorStore(PAGES,"faiss","",strict=True)

    @patch("app.local_ai.request",return_value={"embeddings":[[0,0]]})
    def test_bad_vectors(self,_):
        with self.assertRaises(BackendError):
            embeddings(["abc"],"stub")


class MockedGeneration(unittest.TestCase):
    @patch.dict(os.environ,{"FOLIO_RETRIEVER":"tfidf","FOLIO_OLLAMA_MODEL":"fake"})
    @patch("app.local_ai.request")
    def test_claim_citations_survive_history(self,request):
        def reply(endpoint,payload):
            self.assertEqual(endpoint,"generate")
            items=json.loads(payload["prompt"])["evidence"]
            self.assertEqual(len(items),2)
            sources=[{"id":r["id"],"quote":r["text"]} for r in items]
            return {"response":json.dumps({"claims":[{"text":"Deadlines differ: 12 October and 18 March.",
                                                     "sources":sources}]})}
        request.side_effect=reply
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app(Path(tmp)/"a.db")) as c:
            ids=c.post("/api/examples").json()["ids"]
            turn=c.post("/api/query",json={"documents":ids,"question":"report deadline"}).json()
            self.assertEqual(turn["generator"],"ollama")
            claim=turn["claims"][0]
            self.assertEqual({(r["doc"],r["page"]) for r in claim["citations"]},{(i,2) for i in ids})
            self.assertEqual(turn,c.get("/api/history/"+turn["thread"]).json()[0])

    @patch("app.local_ai.request")
    def test_invalid_response_visible_fallback(self,request):
        request.return_value={"response":"not JSON"}
        index=VectorStore(PAGES,"tfidf")
        out=ask(index,SCOPE,"deadline",model="fake")
        self.assertEqual(out["generator"],"extractive-fallback")
        self.assertTrue(out["groups"] and out["note"])
        with self.assertRaises(BackendError):
            ask(index,SCOPE,"deadline",model="fake",strict=True)

    @patch("app.local_ai.request",return_value={"response":'{"claims":[]}'})
    def test_abstention_and_no_call_without_hits(self,request):
        index=VectorStore(PAGES,"tfidf")
        for q in ("deadline","penguin"):
            out=ask(index,SCOPE,q,model="fake")
            self.assertFalse(out["available"])
            self.assertFalse(out["groups"])
        request.assert_called_once()

    def test_reject_wrong_id_blank_quote_forged_page_or_number(self):
        rows=[{"quote":"The deadline is 18 March."}]
        for idx,quote,text in [(True,rows[0]["quote"],"test"),(-1,"18 March","test"),
                               (1,"18 March","test"),(0,"","test"),(0,"18 March","19 March"),
                               (0,"18 March","see p. 8"),(0,"October 31","test")]:
            with self.assertRaises(BackendError):
                validate({"claims":[{"text":text,"sources":[{"id":idx,"quote":quote}]}]},rows)


class OcrDiscovery(unittest.TestCase):
    @patch("app.ocr.sys.platform","win32")
    def test_windows_per_user_simulation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{"LOCALAPPDATA":tmp,
                  "TESSERACT_CMD":""}), patch("app.ocr.shutil.which",return_value=None):
            target=Path(tmp)/"Programs"/"Tesseract-OCR"/"tesseract.exe"
            target.parent.mkdir(parents=True)
            target.touch()
            before=os.environ.get("PATH")
            self.assertEqual(tesseract(),str(target))
            self.assertEqual(before,os.environ.get("PATH"))

    @patch.dict(os.environ,{"TESSERACT_CMD":'"custom path"'})
    @patch("app.ocr.shutil.which",return_value="resolved")
    def test_explicit_overrides(self,which):
        self.assertEqual(tesseract(),"resolved")
        which.assert_called_once_with("custom path")


class BenchmarkChecks(unittest.TestCase):
    def test_correct_phrase_wrong_page_and_rank(self):
        _,questions,_=load()
        q=questions[0]
        g=q["gold"][0]
        row=dict(doc=g["file"],page=2,quote=g["evidence"])
        out=dict(claims=[],groups=[{"items":[row]}],available=True)
        score=evaluate(q,out,[row,dict(row,page=1)])
        self.assertTrue(score["answer_correct"])
        self.assertFalse(score["citation_correct"])
        self.assertEqual(score["reciprocal_rank_at_5"],.5)

    def test_no_scoring_display_quotes_as_generated_answers(self):
        _,questions,_=load()
        q=questions[0]
        g=q["gold"][0]
        row=dict(doc=g["file"],page=1,quote=g["evidence"])
        out=dict(claims=[dict(text="Unknown",citations=[row])],available=True)
        self.assertFalse(evaluate(q,out,[row])["answer_correct"])


class RealIntegrations(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("faiss"),"faiss-cpu missing")
    def test_native_faiss_hash(self):
        index=VectorStore(PAGES,"faiss","",strict=True)
        hits,backend,_=index.search(["a"],"report deadline")
        self.assertEqual(backend,"faiss-hash")
        self.assertEqual(hits[0]["page"],3)

    @unittest.skipUnless(os.getenv("FOLIO_LIVE_TESTS")=="1" and os.getenv("FOLIO_OLLAMA_MODEL"),
                         "opt in with FOLIO_LIVE_TESTS=1 and FOLIO_OLLAMA_MODEL")
    def test_real_ollama_generation(self):
        result=ask(VectorStore(PAGES,"tfidf"),{"a":"a.pdf"},"What is the report deadline?",strict=True)
        self.assertEqual(result["generator"],"ollama")
        self.assertEqual(result["claims"][0]["citations"][0]["page"],3)

    @unittest.skipUnless(os.getenv("FOLIO_LIVE_TESTS")=="1" and os.getenv("FOLIO_EMBED_MODEL")
                         and importlib.util.find_spec("faiss"),"opt in with FAISS and a local embedding tag")
    def test_native_faiss_ollama_embeddings(self):
        index=VectorStore(PAGES,"faiss",strict=True)
        hits,backend,_=index.search(["b"],"The final report deadline is 18 March.")
        self.assertEqual((backend,hits[0]["page"]),("faiss-ollama",2))
