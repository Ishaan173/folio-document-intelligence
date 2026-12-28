"""Page-local evidence, optional FAISS retrieval and grounded responses."""
from time import perf_counter
import os
import re
from .local_ai import BackendError, generate
from .retrieval import FaissStore

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS

STOP = (set(ENGLISH_STOP_WORDS) - {"name", "system", "amount", "interest", "bill", "detail", "due", "show", "fire", "call", "find"}) | set(
    "tell explain describe state according document documents text page pages does did please "
    "file files answer question say says briefly compare comparison difference differences "
    "discuss mention mentioned information mean defines define defined give list".split())
ALIASES = {
    "accepted": "accept", "carries": "carry",
    "fares": "fare", "lasts": "last", "recorded": "record",
    "departs": "depart", "terminates": "terminate", "runs": "run",
    "began": "begin", "lasted": "last", "closed": "close", "opens": "open",
    "stops": "stop", "uses": "use", "fees": "fee", "leaves": "leave",
    "covers": "cover", "closes": "close", "serves": "serve",
    "due": "deadline", "deadlines": "deadline", "cost": "price", "costs": "price",
    "dates": "date", "length": "wordcount", "words": "wordcount", "word": "wordcount",
    "percentage": "percent", "worth": "grade", "weight": "grade", "weighting": "grade",
    "requirement": "require", "requires": "require", "required": "require"
}
MISSING = "I couldn't find enough evidence in the selected documents."


UNIT_NUMBERS = {name: str(i) for sequence in (
    "i ii iii iv v vi vii viii ix x xi xii", "one two three four five six seven eight nine ten eleven twelve"
) for i, name in enumerate(sequence.split(), 1)}
UNIT = re.compile(r"\bunit\s*(?:(?:number|no)\.?\s*)?[-:#–—.]*\s*(\d{1,3}|"+'|'.join(UNIT_NUMBERS)+r")\b", re.I)
FILLER = set("main important various different overview briefly relevant covered covering listed "
             "include included includes contain contains containing taught discussed following "
             "present related regarding based specifically available provided given uploaded "
             "kindly describe highlight summarize summarise outline details detail".split())
SCOPE_WORDS = set("topic subject chapter syllabus content section concept lesson learn study".split())


def normalized_units(text):
    text = re.sub(r"\b(\d{1,3})(?:st|nd|rd|th)\s+unit\b", r"unit \1", text, flags=re.I)
    return UNIT.sub(lambda m: " unitcode" + UNIT_NUMBERS.get(
        m[1].lower(), m[1].lstrip("0") or "0") + " ", text)


def terms_for_question(question):
    clean = re.sub(r"\bin (?:easy|simple|plain|your own) (?:words|language|english)\b", "", question, flags=re.I)
    # Keep subject words, requested attributes, numbers and the exact unit identifier.
    clean = re.sub(r"\bkey (?=topics?|points?|concepts?)", "", clean, flags=re.I)
    words = set(tokens(clean))
    units = {w for w in words if w.startswith("unitcode")}
    if units:
        words -= {"show", "find", "point", "contain", "note", "pdf", "unit", "coursework"}
        words -= SCOPE_WORDS | {"cover", "syllabu", "explanation", "teach", "learnt", "learned"}
    if "deadline" in words:
        words.discard("date")
    return words - FILLER


def lexical_match(terms, words, vocab):
    # Unknown content terms are evidence against answering. Only nonessential
    # phrasing may disappear. Never let ubiquitous words hide an absent detail.
    if not terms:
        return False
    missing = terms - words
    if not missing:
        return True
    if any(any(ch.isdigit() for ch in w) for w in missing):
        return False
    if missing - vocab:
        return False
    return len(terms) >= 5 and len(missing) == 1 and missing <= {
        "student", "course", "class", "project", "team", "handbook"}


def tokens(text):
    text = normalized_units(text)
    text = re.sub(r"\bdue date(s)?\b", "deadline", text, flags=re.I)
    terms = []
    for word in re.findall(r"[^\W_]+", text.lower().replace("%", " percent "), re.UNICODE):
        if word in STOP or (len(word) == 1 and not word.isnumeric()):
            continue
        if word in ALIASES:
            word = ALIASES[word]
        elif len(word) > 4 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            word = word[:-1]
        terms.append(word)
    return terms


def segments(text):
    # Never join across page boundaries. Preserve whitespace-normalized evidence verbatim.
    text = re.sub(r"(?im)^(unit[ \t]*[-:–—.]*[ \t]*(?:[ivx]+|\d+)[:.]?)[ \t]*\n+",
                  r"\1 ", text)
    for block in re.split(r'\n\s*\n|(?<=[.!?])\s+|\n(?=[•*-] )', text):
        block = " ".join(block.split())
        while len(block) > 600:
            pos = block.rfind(" ", 0, 600)
            pos = pos if pos > 200 else 600
            yield block[:pos]
            block = block[pos:].strip()
        if block:
            yield block


def is_sentence(text):
    return len(text.split()) >= 3 and (text.endswith((".", "!", "?")) or
           (len(text) > 38 and not text.isupper()))


class VectorStore:
    def __init__(self, pages, backend=None, embedding=None, strict=False):
        self.requested = backend or os.getenv("FOLIO_RETRIEVER", "tfidf").lower()
        if self.requested not in {"tfidf", "faiss"}:
            raise ValueError("Choose tfidf or faiss for FOLIO_RETRIEVER.")
        self.embedding = os.getenv("FOLIO_EMBED_MODEL", "") if embedding is None else embedding
        self.strict = strict
        self.dense = None
        self.warning = ""
        self.threshold = float(os.getenv("FOLIO_MIN_COSINE", "0.50"))
        if not 0 <= self.threshold <= 1:
            raise ValueError("FOLIO_MIN_COSINE must be in [0,1].")
        self.rows, self.terms = [], []
        for p in pages:
            for phrase in segments(p["body"]):
                words = tokens(phrase)
                if not words:
                    continue
                self.rows.append({"doc": p["doc"], "name": p["name"], "page": p["num"],
                                  "quote": phrase, "method": p["method"]})
                self.terms.append(set(words))
                if len(self.rows) > 50000:
                    raise ValueError("Too many passages. Select fewer documents.")
        if self.requested == "faiss":
            try:
                self.dense = FaissStore(self.rows, tokens, self.embedding)
            except (BackendError, RuntimeError, ImportError, OSError) as exc:
                if strict:
                    raise BackendError(str(exc)) from exc
                self.warning = f"{exc} Using TF-IDF fallback."
        if not self.rows:
            return
        self.vectorizer = TfidfVectorizer(analyzer=tokens, sublinear_tf=True, dtype=np.float32)
        self.matrix = self.vectorizer.fit_transform([r["quote"] for r in self.rows])
        self.vocab = {}
        for row, terms in zip(self.rows, self.terms):
            self.vocab.setdefault(row["doc"], set()).update(terms)

    def search(self, docs, question, k=5):
        """Return ranked, admitted evidence before generation plus the actual backend."""
        docs = set(docs)
        terms = terms_for_question(question)
        units = {w for w in terms if w.startswith("unitcode")}
        backend = "tfidf"
        warning = self.warning
        pairs = None
        if self.dense:
            try:
                pairs = self.dense.search(question, docs, max(k * 8, 32))
                backend = "faiss-ollama" if self.embedding else "faiss-hash"
            except (BackendError, RuntimeError, OSError) as exc:
                if self.strict:
                    raise BackendError(str(exc)) from exc
                warning = f"{exc} Using TF-IDF fallback."
        if pairs is None and self.rows and terms:
            scores = (self.matrix @ self.vectorizer.transform([question]).T).toarray().ravel()
            pairs = [(float(score), i) for i, score in enumerate(scores)
                     if self.rows[i]["doc"] in docs and score > 0]
        # When two independent subjects are joined by "and", require a result
        # for both. This never relaxes the unit constraint or semantic threshold.
        parts = [terms_for_question(s) for s in re.split(r"\band\b", question, flags=re.I)]
        coordinated = (len(parts) == 2 and all(parts) and not units
                       and backend != "faiss-ollama" and len(terms) >= 3)
        candidates = [[], []]
        admitted = []
        for score, i in pairs or []:
            row = self.rows[i]
            if units and (not terms.issubset(self.terms[i]) or
                          (terms == units and not self.terms[i] - units)):
                continue
            if backend == "faiss-ollama":
                if not terms or score < self.threshold:
                    continue
            else:
                if not terms or (score < .08 and not units):
                    continue
                score += len(terms & self.terms[i]) / len(terms) * .35
                if coordinated:
                    for j, part in enumerate(parts):
                        if part <= self.terms[i]:
                            candidates[j].append((score, i))
                if not lexical_match(terms, self.terms[i], self.vocab[row["doc"]]):
                    continue
            admitted.append((score, i))
        if not admitted and coordinated and all(candidates):
            for choices in candidates:
                admitted.append(max(choices, key=lambda item: (item[0], -item[1])))
        admitted.sort(key=lambda x: (-x[0], x[1]))
        hits = [dict(self.rows[i]) for _, i in admitted[:k]]
        return hits, backend, warning

    def rank(self, doc, question="", count=3):
        if question:
            return self.search([doc], question, count)[0]
        indices = [i for i, r in enumerate(self.rows) if r["doc"] == doc]
        if not indices:
            return []
        # Rank within each file. Prefer complete sentences over headings or footers.
        regular = [i for i in indices if is_sentence(self.rows[i]["quote"])]
        if regular:
            indices = regular
        centroid = np.asarray(self.matrix[indices].mean(axis=0)).ravel()
        scores = self.matrix @ centroid
        ordered = sorted(indices, key=lambda i: -scores[i])
        chosen = []
        for i in ordered:
            if scores[i] <= 0:
                break
            if any(len(self.terms[i] & self.terms[j]) / len(self.terms[i] | self.terms[j]) > .80
                   for j in chosen):
                continue
            chosen.append(i)
            if len(chosen) == count:
                break
        chosen.sort()
        return [dict(self.rows[i]) for i in chosen]


def quiz(rows):
    """Use a recoverable phrase or value from the source as the answer key."""
    used = set()
    for r in rows:
        text = r["quote"]
        if not is_sentence(text) and len(text.split()) < 4:
            continue
        candidates = re.findall(r'\b(?:one|two|six|ten)\b|\b\d[\d,]*(?:\.\d+)?(?:%| [A-Z][a-z]+)?|\b[\w-]{4,}\b', text)
        candidates = [c for c in candidates if (c.lower() not in STOP or c.lower() in "one two three four five six seven eight nine ten".split()) and c.lower() not in used]
        if len(text.split()) < 3 or not candidates:
            continue
        numbers = set("one two three four five six seven eight nine ten".split())
        answer = max(candidates, key=lambda c: (c[0].isdigit() or c.lower() in numbers, len(c)))
        used.add(answer.lower())
        prompt = re.sub(r'(?<!\w)' + re.escape(answer) + r'(?!\w)', '_____', text, flags=re.I)
        yield dict(r, prompt=prompt, answer=answer)


def ask(index, documents, question, *, model=None, strict=False, trace=None):
    model = os.getenv("FOLIO_OLLAMA_MODEL", "") if model is None else model
    start = perf_counter()
    hits, backend, note = index.search(documents, question, 5)
    if trace is not None:
        trace.update(hits=hits, retrieval_ms=(perf_counter()-start)*1000)
    claims, groups = [], []
    method = "extractive" if not model else "no-evidence"
    if hits and model:
        try:
            claims = generate(question, hits, model)
            method = "ollama" if claims else "ollama-abstained"
        except BackendError as exc:
            if strict:
                raise
            method = "extractive-fallback"
            note = (note + " " + str(exc) + " Showing offline passages.").strip()
    if method.startswith("extractive"):
        for doc, name in documents.items():
            items = [r for r in hits if r["doc"] == doc]
            if items:
                groups.append({"doc": doc, "name": name, "items": items})
    available = bool(claims or groups)
    intro = "Cited answer" if claims else "Offline extractive passages"
    return {"available": available, "intro": intro if available else MISSING,
            "groups": groups, "claims": claims, "note": note, "retriever": backend,
            "generator": method, "model": model if method.startswith("ollama") else ""}


def respond(index, documents, mode, question, count=4):
    if mode == "ask":
        return ask(index, documents, question)
    groups = []
    backend, note = "tfidf-summary", ""
    for doc, name in documents.items():
        prompt = question if mode in ("compare", "practice") else ""
        limit = {"practice": 24, "summary": count, "compare": 3}[mode]
        if prompt:
            hits, backend, warning = index.search([doc], prompt, limit)
            note = warning or note
        else:
            hits = index.rank(doc, count=limit)
        if mode == "practice":
            hits = list(quiz(hits))[:count]
        if hits or mode == "compare":
            groups.append({"doc": doc, "name": name, "items": hits})
    available = any(g["items"] for g in groups)
    intro = {"ask": "Relevant passages", "compare": "Side-by-side comparison",
             "summary": "Key points", "practice": "Fill in the blanks"}[mode]
    if mode == "compare" and available:
        if not all(g["items"] for g in groups):
            intro = "Partial comparison. Some sources do not cover this topic."
        else:
            common = set.intersection(*[{r["quote"] for r in g["items"]} for g in groups])
            values = [set(re.findall(r'\b(?:one|two|six|ten)\b|\b\d[\d,]*(?:\.\d+)?%?', ' '.join(
                r['quote'] for r in g['items']))) for g in groups]
            if all(values) and any(v != values[0] for v in values):
                intro = "The selected passages contain different figures. Compare their context below."
            if common:
                intro += f" {len(common)} identical passage(s) across all sources."
            for g in groups:
                for r in g["items"]:
                    r["shared"] = r["quote"] in common
    return {"available": available, "intro": intro if available else MISSING,
            "groups": groups, "note": note, "retriever": backend, "generator": "extractive"}
