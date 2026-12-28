"""FAISS exact search. Passage IDs are local to each immutable document shard."""
import importlib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from .local_ai import embeddings, BackendError


def faiss_module():
    try:
        return importlib.import_module("faiss")
    except (ImportError, OSError, RuntimeError) as exc:
        raise BackendError("FAISS unavailable. Check faiss-cpu and NumPy compatibility.") from exc


class FaissStore:
    def __init__(self, rows, analyzer, model=""):
        faiss = faiss_module()
        self.model = model
        self.encoder = HashingVectorizer(analyzer=analyzer, n_features=1024,
                                         dtype=np.float32, norm="l2", alternate_sign=True)
        self.shards = {}
        self.mapping = {}
        for i, row in enumerate(rows):
            self.mapping.setdefault(row["doc"], []).append(i)
        allocated = 0
        for doc, ids in self.mapping.items():
            for start in range(0, len(ids), 32):
                batch = [rows[i]["quote"] for i in ids[start:start+32]]
                vectors = self.encode(batch)
                allocated += vectors.nbytes
                if allocated > 256 * 1024**2:
                    raise BackendError("FAISS index exceeds 256 MiB. Select fewer documents.")
                if doc not in self.shards:
                    self.shards[doc] = faiss.IndexFlatIP(vectors.shape[1])
                if self.shards[doc].d != vectors.shape[1]:
                    raise BackendError("Embedding dimension changed.")
                self.shards[doc].add(vectors)

    def encode(self, texts):
        if self.model:
            return embeddings(texts, self.model)
        return np.ascontiguousarray(self.encoder.transform(texts).toarray(), dtype=np.float32)

    def search(self, question, docs, k):
        q = self.encode([question])
        pairs = []
        for doc in docs:
            shard = self.shards.get(doc)
            if shard is None:
                continue
            if q.shape[1] != shard.d:
                raise BackendError("Query embedding dimension mismatch.")
            scores, indices = shard.search(q, min(k, shard.ntotal))
            for score, i in zip(scores[0], indices[0]):
                if 0 <= i < len(self.mapping[doc]):
                    pairs.append((float(score), self.mapping[doc][i]))
        return sorted(pairs, key=lambda pair: (-pair[0], pair[1]))[:k]
