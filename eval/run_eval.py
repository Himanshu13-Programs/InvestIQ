import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.common.config import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION,
    EMBED_MODEL,
    HYBRID_COLLECTION,
    HYBRID_PREFETCH_LIMIT,
    HYBRID_TOP_K,
    LLM_MODEL,
    RERANK_CANDIDATES,
    RERANK_MODEL,
    RERANK_TOP_N,
    ROOT,
    SPARSE_MODEL,
)
from src.generate.generator import answer_question  # noqa: E402
from src.retrieve.retriever import retrieve, retrieve_and_rerank, retrieve_hybrid  # noqa: E402
from eval.generation_metrics import evaluate_with_ragas, score_deterministic_generation  # noqa: E402
from eval.retrieval_metrics import aggregate_retrieval_metrics, score_retrieval_item  # noqa: E402

DEFAULT_GOLDEN = ROOT / "data" / "golden" / "golden_dataset_v1.json"
DEFAULT_OUT = ROOT / "experiments" / "baseline_eval.json"
DEFAULT_MD = ROOT / "experiments" / "experiments.md"


def load_golden(path: Path) -> list[dict]:
    """Load golden dataset from JSON array or JSONL."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def format_markdown_section(summary: dict, run_label: str = "Baseline (Dense BGE-small + Ollama llama3.1:8b)") -> str:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    ret = summary["retrieval_overall"]
    lines = [
        f"## {run_label} — {ts}",
        "",
        "### Configuration",
        f"- **Mode:** `{summary.get('mode', 'dense')}` | **Collection:** `{summary['collection']}`",
        f"- **Embeddings:** `{EMBED_MODEL}`"
        + (
            f" + `{SPARSE_MODEL}` (RRF prefetch={summary.get('prefetch_limit')})"
            if summary.get("mode") in ("hybrid", "hybrid_rerank")
            else ""
        ),
        *(
            [f"- **Reranker:** `{summary.get('rerank_model')}` (candidate_k={summary.get('candidate_k')} -> top_k={summary['top_k']})"]
            if summary.get("mode") == "hybrid_rerank"
            else []
        ),
        f"- **Generator LLM:** `{summary.get('generator_model', LLM_MODEL)}`",
        f"- **Chunking:** `CHUNK_SIZE={CHUNK_SIZE}` tokens, `CHUNK_OVERLAP={CHUNK_OVERLAP}` tokens",
        f"- **Top-K:** `{summary['top_k']}` | **Golden Questions:** `{summary['total_questions']}`",
        "",
        "### Retrieval Metrics (Manual, Answerable Questions)",
        "| Scope | Count | Hit Rate@K | Recall@K | Precision@K | MRR | NDCG@K |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Overall** | {ret['count']} | {ret['hit_rate']:.4f} | {ret['recall']:.4f} | {ret['precision']:.4f} | {ret['mrr']:.4f} | {ret['ndcg']:.4f} |",
    ]
    for q_type, m in summary.get("retrieval_by_type", {}).items():
        lines.append(
            f"| `{q_type}` | {m['count']} | {m['hit_rate']:.4f} | {m['recall']:.4f} | {m['precision']:.4f} | {m['mrr']:.4f} | {m['ndcg']:.4f} |"
        )

    gen_det = summary.get("generation_deterministic")
    if gen_det:
        num_str = f"{gen_det['numeric_exact_match']:.4f}" if gen_det.get("numeric_exact_match") is not None else "N/A"
        lines.extend([
            "",
            "### Generation & System Metrics",
            "| Metric | Value |",
            "| --- | ---: |",
            f"| Answerability / Refusal Accuracy (overall) | {gen_det['refusal_accuracy']:.4f} |",
            f"| Hallucination Refusal Accuracy (`hallucination`) | {gen_det.get('hallucination_refusal_accuracy', 'N/A')} |",
            f"| Numeric Exact Match (`numeric`) | {num_str} |",
            f"| Avg Latency (ms) | {gen_det['avg_latency_ms']} |",
            f"| Avg Prompt Tokens | {gen_det['avg_prompt_tokens']} |",
            f"| Avg Completion Tokens | {gen_det['avg_completion_tokens']} |",
        ])

    ragas_info = summary.get("generation_ragas")
    if ragas_info:
        r_sum = ragas_info.get("summary", {})
        lines.extend([
            "",
            f"### RAGAS Generation Metrics (Judge: `Groq / {ragas_info.get('judge_model')}`)",
            "| Metric | Score |",
            "| --- | ---: |",
            f"| Faithfulness | {r_sum.get('faithfulness', 'N/A')} |",
            f"| Answer Relevancy | {r_sum.get('answer_relevancy', 'N/A')} |",
            f"| Answer Correctness | {r_sum.get('answer_correctness', 'N/A')} |",
        ])

    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    golden_path: Path = DEFAULT_GOLDEN,
    output_path: Path = DEFAULT_OUT,
    md_path: Path = DEFAULT_MD,
    top_k: int = 5,
    mode: str = "dense",
    prefetch_limit: int = HYBRID_PREFETCH_LIMIT,
    candidate_k: int = RERANK_CANDIDATES,
    rerank_model: str = RERANK_MODEL,
    collection_name: str | None = None,
    retrieval_only: bool = False,
    use_ragas: bool = False,
    model: str = LLM_MODEL,
    judge_model: str | None = None,
    run_label: str = "Baseline (Dense BGE-small + Ollama llama3.1:8b)",
) -> dict:
    rows = load_golden(golden_path)
    if not rows:
        raise ValueError(f"Golden dataset is empty: {golden_path}")

    target_collection = collection_name or (
        HYBRID_COLLECTION if mode in ("hybrid", "hybrid_rerank") else COLLECTION
    )
    retrieval_scores: list[dict[str, float]] = []
    by_type_retrieval: dict[str, list[dict[str, float]]] = defaultdict(list)
    gen_records: list[dict] = []
    per_question: list[dict] = []

    for idx, row in enumerate(rows, start=1):
        q = row["question"]
        q_type = row.get("type", "unknown")
        answerable = bool(row.get("answerable", True))

        if retrieval_only:
            if mode == "hybrid_rerank":
                hits = retrieve_and_rerank(
                    query=q,
                    top_k=top_k,
                    candidate_k=candidate_k,
                    prefetch_limit=prefetch_limit,
                    collection_name=target_collection,
                    rerank_model=rerank_model,
                )
            elif mode == "hybrid":
                hits = retrieve_hybrid(
                    query=q,
                    top_k=top_k,
                    prefetch_limit=prefetch_limit,
                    collection_name=target_collection,
                )
            else:
                hits = retrieve(query=q, top_k=top_k, collection_name=target_collection)
            gen_info = None
        else:
            rag = answer_question(
                question=q,
                top_k=top_k,
                collection_name=target_collection,
                model=model,
                mode=mode,
                prefetch_limit=prefetch_limit,
                candidate_k=candidate_k,
                rerank_model=rerank_model,
            )
            hits = rag.retrieved
            det = score_deterministic_generation(rag.answer, rag.answerable, row)
            gen_info = {
                "answer": rag.answer,
                "predicted_answerable": rag.answerable,
                "citations": [c.model_dump() for c in rag.citations],
                "latency_ms": rag.latency_ms,
                "prompt_tokens": rag.prompt_tokens,
                "completion_tokens": rag.completion_tokens,
                **det,
            }
            if answerable:
                gen_records.append(
                    {
                        "id": row.get("id"),
                        "question": q,
                        "answer": rag.answer,
                        "contexts": [h.get("text", "") for h in hits],
                        "reference_answer": row.get("reference_answer", ""),
                    }
                )

        ret_score = score_retrieval_item(hits, row, k=top_k) if answerable else None
        if ret_score is not None:
            retrieval_scores.append(ret_score)
            by_type_retrieval[q_type].append(ret_score)

        per_question.append(
            {
                "id": row.get("id"),
                "type": q_type,
                "answerable": answerable,
                "question": q,
                "retrieval": ret_score,
                "generation": gen_info,
            }
        )
        print(f"Evaluated {idx}/{len(rows)}: {row.get('id')} ({q_type})", flush=True)

    summary: dict = {
        "mode": mode,
        "collection": target_collection,
        "prefetch_limit": prefetch_limit if mode in ("hybrid", "hybrid_rerank") else None,
        "candidate_k": candidate_k if mode == "hybrid_rerank" else None,
        "rerank_model": rerank_model if mode == "hybrid_rerank" else None,
        "generator_model": model,
        "top_k": top_k,
        "total_questions": len(rows),
        "retrieval_overall": aggregate_retrieval_metrics(retrieval_scores),
        "retrieval_by_type": {
            t: aggregate_retrieval_metrics(items) for t, items in by_type_retrieval.items()
        },
    }

    if not retrieval_only:
        gen_items = [x["generation"] for x in per_question if x["generation"] is not None]
        halluc_items = [
            x["generation"]["refusal_match"]
            for x in per_question
            if not x["answerable"] and x["generation"] is not None
        ]
        num_items = [x["numeric_exact_match"] for x in gen_items if x["numeric_exact_match"] is not None]
        summary["generation_deterministic"] = {
            "refusal_accuracy": round(sum(x["refusal_match"] for x in gen_items) / len(gen_items), 4),
            "hallucination_refusal_accuracy": round(sum(halluc_items) / len(halluc_items), 4) if halluc_items else None,
            "numeric_exact_match": round(sum(num_items) / len(num_items), 4) if num_items else None,
            "avg_latency_ms": round(sum(x["latency_ms"] for x in gen_items) / len(gen_items), 1),
            "avg_prompt_tokens": round(sum(x["prompt_tokens"] for x in gen_items) / len(gen_items), 1),
            "avg_completion_tokens": round(sum(x["completion_tokens"] for x in gen_items) / len(gen_items), 1),
        }
        if use_ragas and gen_records:
            summary["generation_ragas"] = evaluate_with_ragas(gen_records, judge_model=judge_model)

    report = {"summary": summary, "results": per_question}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_section = format_markdown_section(summary, run_label=run_label)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    if md_path.exists() and md_path.read_text(encoding="utf-8").strip():
        existing = md_path.read_text(encoding="utf-8").rstrip()
        md_path.write_text(existing + "\n\n---\n\n" + md_section, encoding="utf-8")
    else:
        md_path.write_text("# InvestIQ Evaluation Log\n\n" + md_section, encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate InvestIQ retrieval and generation.")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--mode", choices=("dense", "hybrid", "hybrid_rerank"), default="dense")
    parser.add_argument("-k", "--top-k", type=int, default=None)
    parser.add_argument("--candidate-k", type=int, default=RERANK_CANDIDATES)
    parser.add_argument("--prefetch-limit", type=int, default=HYBRID_PREFETCH_LIMIT)
    parser.add_argument("--rerank-model", default=RERANK_MODEL)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--ragas", action="store_true")
    parser.add_argument("--model", default=LLM_MODEL)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--label", default=None)
    args = parser.parse_args()

    if args.top_k is not None:
        top_k = args.top_k
    elif args.mode == "hybrid_rerank":
        top_k = RERANK_TOP_N
    elif args.mode == "hybrid":
        top_k = HYBRID_TOP_K
    else:
        top_k = 5

    if args.label:
        label = args.label
    elif args.mode == "hybrid_rerank":
        label = (
            f"Hybrid RRF + Cross-Encoder ({args.rerank_model}, "
            f"prefetch={args.prefetch_limit}, cand={args.candidate_k} -> top_k={top_k})"
        )
    elif args.mode == "hybrid":
        label = f"Hybrid RRF (Dense + BM25, prefetch={args.prefetch_limit}, top_k={top_k})"
    else:
        label = f"Baseline (Dense BGE-small, top_k={top_k})"

    report = run_evaluation(
        golden_path=args.golden,
        output_path=args.out,
        md_path=args.md,
        top_k=top_k,
        mode=args.mode,
        prefetch_limit=args.prefetch_limit,
        candidate_k=args.candidate_k,
        rerank_model=args.rerank_model,
        retrieval_only=args.retrieval_only,
        use_ragas=args.ragas,
        model=args.model,
        judge_model=args.judge_model,
        run_label=label,
    )
    print(json.dumps(report["summary"], indent=2))
    print(f"\nSaved JSON report to {args.out} and Markdown log to {args.md}")


if __name__ == "__main__":
    main()
