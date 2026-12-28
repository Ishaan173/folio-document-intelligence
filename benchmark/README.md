# Folio development benchmark v1

Run from the repository root with `python -m benchmark.run`. Add `--output benchmark/runs/my-run.json` for every prediction, evidence row, timing and label. The output path must be new. The default is always TF-IDF and extractive generation. Use explicit `--retriever faiss`, `--embedding TAG` and/or `--model TAG` flags for alternatives. Environment model and retrieval settings do not select the benchmark stack. The semantic threshold comes from `FOLIO_MIN_COSINE` and is recorded. For comparisons use the same fixtures, versions and threshold. Record your local model tags and model digests separately if tags may change.

## Materials and protocol

- [documents.json](fixtures/documents.json) contains four fictional documents with five pages each and four sentences per page. The runner renders all 20 pages in memory as PDF text, calls Folio's actual PDF extractor, and checks every sentence after extraction. The corpus covers transit, a library, ecology and a studio. There is no user content or OCR in these fixtures. Unit tests cover OCR separately.
- [questions.json](fixtures/questions.json) provides 100 distinct questions in fixed order. Q001–Q080 have one labeled fact each, Q081–Q088 require two facts, and Q089–Q100 are intentionally absent. Every gold fact specifies its answer phrase, full evidence sentence, file and one-based page. Absent questions have empty gold lists. The runner verifies the labels against the corpus and records a SHA-256 of the two fixture files joined by a single newline.
- This is a synthetic development set used while improving the retriever. It is neither blind nor representative of real university PDFs. No test queries are used to fit the vectorizer. All queries search all four documents. Ground truth is used only to validate fixtures and score results. There is no model-based judge.
- The driver times one index construction and then 100 sequential calls to `app.engine.ask` on the same index. Every case records ranked evidence before generation, the resulting answer and its citations. Backend errors abort the run without publishing scores. A no-evidence case skips generation. A model's valid abstention counts as an unanswered case. See `generation_paths` for actual usage.
- For semantic retrieval, batch indexing time includes local embeddings. The first generation may include model startup. No warm-up or artificial latency adjustment is applied. The runner does not measure database operations, network between browser and app, PDF ingest, OCR, queueing or UI rendering. Per-request latency includes any configured loopback model calls. Scores are fractions in [0,1].

## Metrics

| Field | Exact definition |
| --- | --- |
| answer_correctness | Fraction of 100 cases passing a deterministic answer-phrase test. All required phrases must appear as contiguous case-insensitive word/number tokens in answer text. Percent signs are retained. Extractive mode scores returned passage text. Generated mode scores claim text only, excluding supporting quotes. Absent cases require no answers and an unavailable state. |
| answerable_correctness / abstention_accuracy | The same check separately on 88 answerable and 12 absent cases. |
| citation_accuracy | Fraction of the 88 answerable cases for which each gold fact has a matching answer and citation together, and all emitted citations match gold evidence. An abstention scores zero on an answerable case. A citation matches only when its file ID and physical page match and its quote is a verbatim substring of the gold sentence containing the answer phrase. |
| citation_precision | Matching citations divided by all emitted citations, including those on absent cases. Null when none are emitted. |
| recall_at_5 | For each answerable question, fraction of gold evidence facts found in the top five admitted passages before generation, averaged over 88 questions. Uses the same evidence matching rule. |
| hit_at_1 / mrr_at_5 | Fraction with any correct evidence at rank one, and mean reciprocal rank of the first correct passage in the top five. Missing evidence contributes zero. Both use the 88 answerable cases. |
| response_ms / retrieval_ms | Mean, median, and nearest-rank p95 across all 100 engine requests, in milliseconds using a monotonic performance clock. Retrieval timing includes query encoding, ranking and evidence filtering. |
| index_ms | Index construction time, separate from the query timings. |

The phrase test can credit an answer containing an irrelevant or contradictory statement alongside the right phrase. It can reject a correct paraphrase or a formatted number. The citation metric is deliberately strict about extra sources. Review failures and successes in the case JSON before drawing conclusions.

## Measured baseline

[results/tfidf.json](results/tfidf.json) contains a real Linux CPU run. Of 100 questions, 85 passed the answer check, including 11 of 12 absent questions. Of 88 answerable questions, 72 passed the citation check. Mean evidence recall@5 was 84.09% and MRR@5 was 0.8352. Median engine response was 0.429 ms and p95 was 1.707 ms. These timings are for a tiny in-memory corpus and no LLM. The unanswered identity question Q091 is an example of a false positive where a passage mentions the driver without naming them.

No FAISS, Ollama embedding, or generated-answer benchmark was run for this package. The simulated tests do not supply benchmark scores.
