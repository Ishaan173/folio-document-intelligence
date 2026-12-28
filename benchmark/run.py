"""Strict, offline Folio evaluation. Run with python -m benchmark.run."""
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import statistics
from time import perf_counter

import pymupdf

from app.documents import extract
from app.engine import VectorStore, ask
from app.local_ai import BackendError

FIXTURES = Path(__file__).parent / "fixtures"


def load():
    raw = [(FIXTURES / f"{name}.json").read_bytes() for name in ("documents", "questions")]
    docs, questions = map(json.loads, raw)
    if (len(questions) != 100 or len({q["id"] for q in questions}) != 100 or
            len({q["question"] for q in questions}) != 100 or
            Counter(q["kind"] for q in questions) != {"single":80, "paired":8, "absent":12}):
        raise ValueError("Invalid question set")
    for q in questions:
        if len(q["gold"]) != {"single":1, "paired":2, "absent":0}[q["kind"]]:
            raise ValueError(q["id"])
        for g in q["gold"]:
            if (g["page"] < 1 or g["evidence"] not in docs[g["file"]][g["page"]-1]
                    or g["answer"] not in g["evidence"]):
                raise ValueError(q["id"])
    return docs, questions, hashlib.sha256(b"\n".join(raw)).hexdigest()


def pdf_pages(docs):
    for file, contents in docs.items():
        with pymupdf.open() as doc:
            for facts in contents:
                page = doc.new_page()
                for n, line in enumerate(facts):
                    page.insert_text((50, 80+n*50), line, fontsize=11)
            extracted, warnings = extract(file, doc.tobytes())
        if warnings or len(extracted) != len(contents):
            raise ValueError(f"Extraction failed for {file}")
        for number, (text, method) in enumerate(extracted, 1):
            if any(f not in text for f in contents[number-1]):
                raise ValueError("Evidence missing after PDF extraction")
            yield dict(doc=file, name=file, num=number, body=text, method=method)


def words(s):
    return re.findall(r"\w+|%", s.casefold())


def contains(body, answer):
    tokens, phrase = words(body), words(answer)
    return any(tokens[n:n+len(phrase)] == phrase for n in range(len(tokens)))


def matches(row, g):
    return (row["doc"] == g["file"] and row["page"] == g["page"]
            and row["quote"] in g["evidence"] and contains(row["quote"],g["answer"]))


def evaluate(q, out, hits):
    gold = q["gold"]
    if out["claims"]:
        answers = [(c["text"], c["citations"]) for c in out["claims"]]
    else:
        answers = [(r["quote"], [r]) for g in out["groups"] for r in g["items"]]
    refs = [r for _, citations in answers for r in citations]
    result = dict(answer_correct=not answers and not out["available"], cited=len(refs),
                  valid_citations=sum(any(matches(r,g) for g in gold) for r in refs))
    if not gold:
        return result
    correct = all(any(contains(text,g["answer"]) for text,_ in answers) for g in gold)
    support = all(any(contains(text,g["answer"]) and any(matches(r,g) for r in citations)
                      for text,citations in answers) for g in gold)
    ranks = [next((i for i,r in enumerate(hits,1) if matches(r,g)),None) for g in gold]
    found = [rank for rank in ranks if rank is not None]
    result.update(answer_correct=correct,
                  citation_correct=support and len(refs)==result["valid_citations"],
                  hit_at_1=1 in found, recall_at_5=len(found)/len(gold),
                  reciprocal_rank_at_5=1/min(found) if found else 0)
    return result


def aggregate(rows):
    positives = [r for r in rows if r["kind"]!="absent"]
    negatives = [r for r in rows if r["kind"]=="absent"]
    def avg(group, metric):
        return statistics.mean(int(r[metric]) if isinstance(r[metric],bool) else r[metric] for r in group)
    def latency(metric):
        values = sorted(r[metric] for r in rows)
        return {"mean":statistics.mean(values), "median":statistics.median(values),
                "p95":values[math.ceil(.95*len(values))-1]}
    total = sum(r["cited"] for r in rows)
    return {"n":len(rows), "answer_correctness":avg(rows,"answer_correct"),
            "answerable_correctness":avg(positives,"answer_correct"),
            "abstention_accuracy":avg(negatives,"answer_correct"),
            "citation_accuracy":avg(positives,"citation_correct"),
            "citation_precision":sum(r["valid_citations"] for r in rows)/total if total else None,
            "recall_at_5":avg(positives,"recall_at_5"), "hit_at_1":avg(positives,"hit_at_1"),
            "mrr_at_5":avg(positives,"reciprocal_rank_at_5"),
            "response_ms":latency("response_ms"), "retrieval_ms":latency("retrieval_ms"),
            "generation_paths":dict(Counter(r["generator"] for r in rows)),
            "correct_by_kind":{k:avg([r for r in rows if r["kind"]==k],"answer_correct")
                               for k in ("single","paired","absent")}}


def run(backend, embedding="", model=""):
    if embedding and backend != "faiss":
        raise ValueError("An embedding tag requires --retriever faiss.")
    docs, questions, digest = load()
    pages = list(pdf_pages(docs))
    scope = {name:name for name in docs}
    started = perf_counter()
    index = VectorStore(pages, backend=backend, embedding=embedding, strict=True)
    build_ms = (perf_counter()-started)*1000
    rows = []
    expected = "tfidf" if backend=="tfidf" else ("faiss-ollama" if embedding else "faiss-hash")
    for q in questions:
        trace = {}
        t = perf_counter()
        result = ask(index, scope, q["question"], model=model, strict=True, trace=trace)
        elapsed = (perf_counter()-t)*1000
        if result["retriever"] != expected or result["note"]:
            raise BackendError("Unexpected backend switch")
        scores = evaluate(q,result,trace["hits"])
        rows.append({**q, **scores, **trace, **result, "response_ms":elapsed})
    if model and not any(r["generator"].startswith("ollama") for r in rows):
        raise BackendError("No generator calls. Cannot report a model run.")
    versions = {}
    for package in ("numpy","scikit-learn","PyMuPDF","faiss-cpu"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"fixture_sha256":digest,"retriever":expected,"embedding":embedding or None,
            "model":model or None,"semantic_min_cosine":index.threshold,
            "python":platform.python_version(),"platform":platform.system(),"versions":versions,
            "index_ms":build_ms,"summary":aggregate(rows),"cases":rows}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever",choices=("tfidf","faiss"),default="tfidf")
    parser.add_argument("--embedding",default="",help="Existing local Ollama embedding tag")
    parser.add_argument("--model",default="",help="Existing local Ollama generation tag")
    parser.add_argument("--output",type=Path,help="New JSON path. Existing files are never replaced.")
    args=parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a fresh output path.")
    try:
        report=run(args.retriever,args.embedding,args.model)
    except (BackendError,ValueError) as exc:
        parser.exit(2,f"Benchmark aborted without scores: {exc}\n")
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open("x",encoding="utf-8") as f:
            json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in report.items() if k!="cases"},indent=2))


if __name__=="__main__":
    main()
