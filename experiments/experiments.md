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

---

## Hybrid RRF Retrieval Only (prefetch=20, top_k=20) — 2026-12-08 19:16

### Configuration
- **Mode:** `hybrid` | **Collection:** `mf_hybrid`
- **Embeddings:** `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` (RRF prefetch=20)
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `20` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.7778 | 0.7148 | 0.0733 | 0.4242 | 0.4761 |
| `factual` | 15 | 0.7333 | 0.7000 | 0.0767 | 0.5394 | 0.5462 |
| `reasoning` | 15 | 0.9333 | 0.8667 | 0.0900 | 0.3997 | 0.5118 |
| `multi-hop` | 5 | 0.8000 | 0.5333 | 0.0700 | 0.2889 | 0.2901 |
| `numeric` | 10 | 0.6000 | 0.6000 | 0.0450 | 0.3560 | 0.4104 |

---

## Hybrid RRF + Cross-Encoder (Xenova/ms-marco-MiniLM-L-6-v2, prefetch=20, cand=20 -> top_k=5) — 2026-12-08 20:00

### Configuration
- **Mode:** `hybrid_rerank` | **Collection:** `mf_hybrid`
- **Embeddings:** `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` (RRF prefetch=20)
- **Reranker:** `Xenova/ms-marco-MiniLM-L-6-v2` (candidate_k=20 -> top_k=5)
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `5` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.5778 | 0.4778 | 0.1556 | 0.3874 | 0.3719 |
| `factual` | 15 | 0.6667 | 0.5333 | 0.2133 | 0.6000 | 0.5280 |
| `reasoning` | 15 | 0.8000 | 0.6667 | 0.2000 | 0.4522 | 0.4508 |
| `multi-hop` | 5 | 0.4000 | 0.3000 | 0.0800 | 0.0900 | 0.1336 |
| `numeric` | 10 | 0.2000 | 0.2000 | 0.0400 | 0.1200 | 0.1387 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.4800 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.1500 |
| Avg Latency (ms) | 21566.7 |
| Avg Prompt Tokens | 1669.4 |
| Avg Completion Tokens | 72.8 |

### RAGAS Generation Metrics (Judge: `Groq / openai/gpt-oss-120b`)
| Metric | Score |
| --- | ---: |
| Faithfulness | 1.0 |
| Answer Relevancy | 0.6487 |
| Answer Correctness | 0.9467 |

---

## Hybrid RRF + Cross-Encoder (BAAI/bge-reranker-v2-m3, prefetch=50, cand=50 -> top_k=10) — 2026-12-08 21:52

### Configuration
- **Mode:** `hybrid_rerank` | **Collection:** `mf_hybrid`
- **Embeddings:** `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` (RRF prefetch=50)
- **Reranker:** `BAAI/bge-reranker-v2-m3` (candidate_k=50 -> top_k=10)
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `10` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.7111 | 0.6593 | 0.1222 | 0.4538 | 0.4988 |
| `factual` | 15 | 0.7333 | 0.7000 | 0.1333 | 0.5578 | 0.5794 |
| `reasoning` | 15 | 0.8667 | 0.8333 | 0.1600 | 0.5378 | 0.6304 |
| `multi-hop` | 5 | 0.8000 | 0.5333 | 0.1000 | 0.3186 | 0.3067 |
| `numeric` | 10 | 0.4000 | 0.4000 | 0.0600 | 0.2393 | 0.2764 |

### Generation & System Metrics
| Metric | Value |
| --- | ---: |
| Answerability / Refusal Accuracy (overall) | 0.6200 |
| Hallucination Refusal Accuracy (`hallucination`) | 1.0 |
| Numeric Exact Match (`numeric`) | 0.2750 |
| Avg Latency (ms) | 101976.7 |
| Avg Prompt Tokens | 3308.9 |
| Avg Completion Tokens | 108.9 |

### RAGAS Generation Metrics (Judge: `Groq / openai/gpt-oss-120b`)
| Metric | Score |
| --- | ---: |
| Faithfulness | 1.0 |
| Answer Relevancy | 0.6993 |
| Answer Correctness | 0.9673 |

---

## Hybrid RRF Retrieval Only (prefetch=50, top_k=20) — 2026-12-08 22:03

### Configuration
- **Mode:** `hybrid` | **Collection:** `mf_hybrid`
- **Embeddings:** `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` (RRF prefetch=20)
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `50` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.8000 | 0.7370 | 0.0338 | 0.4295 | 0.4855 |
| `factual` | 15 | 0.8000 | 0.7333 | 0.0360 | 0.5749 | 0.5780 |
| `reasoning` | 15 | 0.9333 | 0.9000 | 0.0427 | 0.3964 | 0.5185 |
| `multi-hop` | 5 | 0.8000 | 0.5333 | 0.0280 | 0.2600 | 0.2771 |
| `numeric` | 10 | 0.6000 | 0.6000 | 0.0200 | 0.3458 | 0.4016 |

---

## Hybrid RRF Retrieval Only (prefetch=50, top_k=20) — 2026-12-08 22:05

### Configuration
- **Mode:** `hybrid` | **Collection:** `mf_hybrid`
- **Embeddings:** `BAAI/bge-small-en-v1.5` + `Qdrant/bm25` (RRF prefetch=50)
- **Generator LLM:** `llama3.1:8b`
- **Chunking:** `CHUNK_SIZE=256` tokens, `CHUNK_OVERLAP=50` tokens
- **Top-K:** `20` | **Golden Questions:** `50`

### Retrieval Metrics (Manual, Answerable Questions)
| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall** | 45 | 0.7778 | 0.7148 | 0.0744 | 0.4178 | 0.4724 |
| `factual` | 15 | 0.7333 | 0.7000 | 0.0767 | 0.5407 | 0.5484 |
| `reasoning` | 15 | 0.9333 | 0.8667 | 0.0933 | 0.4176 | 0.5249 |
| `multi-hop` | 5 | 0.8000 | 0.5333 | 0.0700 | 0.2700 | 0.2812 |
| `numeric` | 10 | 0.6000 | 0.6000 | 0.0450 | 0.3076 | 0.3753 |
