# Tender & Bid Intelligence Assistant

A question-answering system for public procurement documents. It answers
questions about a tender using the rule that is **currently valid**, and shows
exactly which file, page and clause the answer came from.

## The problem

A tender is not one document. It is a main document plus clarifications and
corrigenda (official change notices) that alter specific clauses. A normal
chatbot reading all the files can quote a rule that a later notice already
replaced. This project tackles that directly and measures how often it happens.

## What it handles

- Text PDFs and scanned PDFs (OCR)
- Excel sheets (e.g. Bills of Quantities) and Word files
- Tables, kept readable so numbers stay attached to their headings
- English-language documents

## Approach

| Stage | Technique |
| --- | --- |
| Ingestion | File-type routing, OCR, table-aware extraction, metadata (tender ID, document type, date, clause number, what it supersedes) |
| Retrieval | Baseline vector search, then hybrid search (dense + BM25) in Qdrant, metadata filtering for valid rules, reranking, query rewriting |
| Generation | Answers grounded only in retrieved text, with sources; "not found" when the documents do not say |
| Evaluation | A hand-labeled golden question set, scored with retrieval and answer metrics |

## Evaluation

Evaluation is built first, not added at the end.

- Golden set: hand-written questions with answers and evidence (file, page, clause)
- Question types: simple lookup, changed by a corrigendum, table/Excel, multi-clause reasoning, unanswerable
- Retrieval metrics: Hit Rate@K, Recall@K, Precision@K, MRR, NDCG
- Answer metrics: faithfulness, answer relevance, answer correctness
- Project-specific: stale-answer rate (did it use a replaced rule?) and numeric exact-match
- System: latency and token usage per question

## Results

_Results will be added after experiments are run. All numbers in this
section come from real runs recorded in `experiments/log.md`._

| System version | Hit Rate@K | MRR | Stale-answer rate | Faithfulness |
| --- | --- | --- | --- | --- |
| Baseline | – | – | – | – |
| + Hybrid search | – | – | – | – |
| + Metadata filter | – | – | – | – |
| + Reranking | – | – | – | – |

## Tech stack

Python, Qdrant, FastAPI, Streamlit, Tesseract OCR. Retrieval and evaluation
run locally. Answer generation uses a hosted LLM API.

## Project status

In progress. Currently: building the golden dataset.

## Data

Tender documents are collected from publicly available sources and are not
included in this repository. The `golden/` folder contains the questions and
annotations only.

## Limitations

- English only; no drawings, site maps or handwritten notes
- Small corpus (around 10 tenders), so results are indicative, not general
- Decision support only. It is not legal advice or a bid decision.