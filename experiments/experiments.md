# InvestIQ Evaluation Log

## Baseline Top-K=5 (Dense BGE-small + Ollama llama3.1:8b) — 2026-12-07 21:51

### Configuration
- **Collection:** `mf_baseline`
- **Embeddings:** `BAAI/bge-small-en-v1.5`
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `5` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.5333 | 0.4556 | 0.1289 | 0.2704 | 0.2962 |
| `factual` | 15 | 0.5333 | 0.4333 | 0.1333 | 0.3289 | 0.3158 |
| `reasoning` | 15 | 0.6667 | 0.5667 | 0.1600 | 0.3356 | 0.3765 |
| `multi-hop` | 5 | 0.4000 | 0.3000 | 0.0800 | 0.1000 | 0.1389 |
| `numeric` | 10 | 0.4000 | 0.4000 | 0.1000 | 0.1700 | 0.2248 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.4800 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.2750 |
| Avg Latency (ms) | 26651.0 |
| Avg Prompt Tokens | 1417.0 |
| Avg Completion Tokens | 74.7 |

---

## Baseline Top-K=10 (Dense BGE-small + Ollama llama3.1:8b) — 2026-12-07 22:38

### Configuration
- **Collection:** `mf_baseline`
- **Embeddings:** `BAAI/bge-small-en-v1.5`
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `10` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.5333 | 0.4778 | 0.0756 | 0.2704 | 0.3046 |
| `factual` | 15 | 0.5333 | 0.5000 | 0.1000 | 0.3289 | 0.3410 |
| `reasoning` | 15 | 0.6667 | 0.5667 | 0.0800 | 0.3356 | 0.3765 |
| `multi-hop` | 5 | 0.4000 | 0.3000 | 0.0400 | 0.1000 | 0.1389 |
| `numeric` | 10 | 0.4000 | 0.4000 | 0.0500 | 0.1700 | 0.2248 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.5200 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.2750 |
| Avg Latency (ms) | 26350.1 |
| Avg Prompt Tokens | 2752.5 |
| Avg Completion Tokens | 88.9 |

---

## Baseline Top-K=5 + RAGAS (Groq openai/gpt-oss-120b) — 2026-12-08 09:15

### Configuration
- **Collection:** `mf_baseline`
- **Embeddings:** `BAAI/bge-small-en-v1.5`
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `5` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.5333 | 0.4556 | 0.1289 | 0.2704 | 0.2962 |
| `factual` | 15 | 0.5333 | 0.4333 | 0.1333 | 0.3289 | 0.3158 |
| `reasoning` | 15 | 0.6667 | 0.5667 | 0.1600 | 0.3356 | 0.3765 |
| `multi-hop` | 5 | 0.4000 | 0.3000 | 0.0800 | 0.1000 | 0.1389 |
| `numeric` | 10 | 0.4000 | 0.4000 | 0.1000 | 0.1700 | 0.2248 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.4800 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.2750 |
| Avg Latency (ms) | 16298.3 |
| Avg Prompt Tokens | 1417.0 |
| Avg Completion Tokens | 74.7 |

### RAGAS Generation Metrics (Judge: `Groq / openai/gpt-oss-120b`)
| Metric | Score |
| --- | ---: |
| Faithfulness | 0.3819 |
| Answer Relevancy | 0.3518 |
| Answer Correctness | 0.3624 |

---

## Baseline Top-K=10 + RAGAS (Groq openai/gpt-oss-120b) — 2026-12-08 11:48

### Configuration
- **Collection:** `mf_baseline`
- **Embeddings:** `BAAI/bge-small-en-v1.5`
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `10` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.5333 | 0.4778 | 0.0756 | 0.2704 | 0.3046 |
| `factual` | 15 | 0.5333 | 0.5000 | 0.1000 | 0.3289 | 0.3410 |
| `reasoning` | 15 | 0.6667 | 0.5667 | 0.0800 | 0.3356 | 0.3765 |
| `multi-hop` | 5 | 0.4000 | 0.3000 | 0.0400 | 0.1000 | 0.1389 |
| `numeric` | 10 | 0.4000 | 0.4000 | 0.0500 | 0.1700 | 0.2248 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.5200 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.2750 |
| Avg Latency (ms) | 29892.0 |
| Avg Prompt Tokens | 2752.5 |
| Avg Completion Tokens | 89.0 |

### RAGAS Generation Metrics (Judge: `Groq / openai/gpt-oss-120b`)
| Metric | Score |
| --- | ---: |
| Faithfulness | 1.0 |
| Answer Relevancy | 0.6993 |
| Answer Correctness | 0.9673 |

---

## Hybrid RRF (Dense + BM25, prefetch=20, top_k=10) + RAGAS — 2026-12-08 16:51

### Configuration
- **Mode:** `hybrid` | **Collection:** `mf_hybrid`
- **Embeddings:** `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` (RRF prefetch=20)
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `10` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.6667 | 0.5815 | 0.1067 | 0.4171 | 0.4320 |
| `factual` | 15 | 0.6667 | 0.6000 | 0.1200 | 0.5300 | 0.5160 |
| `reasoning` | 15 | 0.7333 | 0.6333 | 0.1133 | 0.3951 | 0.4296 |
| `multi-hop` | 5 | 0.8000 | 0.5333 | 0.1200 | 0.2867 | 0.2877 |
| `numeric` | 10 | 0.5000 | 0.5000 | 0.0700 | 0.3458 | 0.3815 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.5400 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.2000 |
| Avg Latency (ms) | 29434.4 |
| Avg Prompt Tokens | 3007.4 |
| Avg Completion Tokens | 88.0 |

### RAGAS Generation Metrics (Judge: `Groq / openai/gpt-oss-120b`)
| Metric | Score |
| --- | ---: |
| Faithfulness | 1.0 |
| Answer Relevancy | 0.6606 |
| Answer Correctness | 0.959 |
