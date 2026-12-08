import asyncio
import re

from src.common.config import get_groq_config
from src.index.embedder import embed_passages, embed_query

GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
_NUM_RE = re.compile(r"-?\d+(?:,\d+)*(?:\.\d+)?")


def _extract_numbers(text: str) -> list[str]:
    return [m.replace(",", "") for m in _NUM_RE.findall(text or "")]


def score_deterministic_generation(
    answer: str,
    predicted_answerable: bool,
    row: dict,
) -> dict[str, float | bool | None]:
    """Compute dependency-free generation checks: refusal accuracy and numeric match."""
    expected_answerable = bool(row.get("answerable", True))
    refusal_match = predicted_answerable == expected_answerable

    numeric_match: float | None = None
    if row.get("type") == "numeric" and expected_answerable:
        ref_nums = _extract_numbers(row.get("reference_answer", ""))
        ans_nums = set(_extract_numbers(answer))
        if ref_nums:
            matched = sum(1 for n in ref_nums if n in ans_nums)
            numeric_match = round(matched / len(ref_nums), 4)

    return {
        "refusal_match": 1.0 if refusal_match else 0.0,
        "numeric_exact_match": numeric_match,
    }


def build_groq_ragas_llm(judge_model: str | None = None):
    """Build a Ragas InstructorLLM backed by AsyncOpenAI pointed at Groq."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    groq_key, default_groq_model = get_groq_config()
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env or environment.")

    model_name = judge_model or default_groq_model
    client = AsyncOpenAI(api_key=groq_key, base_url=GROQ_OPENAI_BASE_URL)
    llm = llm_factory(model_name, provider="openai", client=client, max_tokens=2048)
    return llm, model_name


def evaluate_with_ragas(records: list[dict], judge_model: str | None = None) -> dict:
    """Run RAGAS v0.4+ metrics using AsyncOpenAI pointed at Groq's OpenAI-compatible API."""
    try:
        from ragas.embeddings.base import BaseRagasEmbedding
        from ragas.metrics.collections import (
            AnswerCorrectness,
            AnswerRelevancy,
            Faithfulness,
        )
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS evaluation requires `ragas` and `openai` installed. "
            "Install with: pip install ragas openai"
        ) from exc

    class _FastEmbedRagas(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs) -> list[float]:
            return embed_query(text)

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return await asyncio.to_thread(embed_query, text)

        def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
            return embed_passages(texts)

    llm, model_name = build_groq_ragas_llm(judge_model=judge_model)
    embeddings = _FastEmbedRagas()

    faith_metric = Faithfulness(llm=llm)
    rel_metric = AnswerRelevancy(llm=llm, embeddings=embeddings)
    corr_metric = AnswerCorrectness(llm=llm, embeddings=embeddings)

    async def _score_one(r: dict) -> dict:
        f_res = await faith_metric.ascore(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
        )
        r_res = await rel_metric.ascore(
            user_input=r["question"],
            response=r["answer"],
        )
        c_res = await corr_metric.ascore(
            user_input=r["question"],
            response=r["answer"],
            reference=r.get("reference_answer", ""),
        )
        return {
            "id": r.get("id"),
            "faithfulness": float(f_res.value),
            "answer_relevancy": float(r_res.value),
            "answer_correctness": float(c_res.value),
        }

    async def _score_all() -> list[dict]:
        rows_out: list[dict] = []
        for idx, r in enumerate(records, start=1):
            for attempt in range(4):
                try:
                    scored = await _score_one(r)
                    rows_out.append(scored)
                    break
                except Exception as exc:
                    if attempt == 3:
                        rows_out.append(
                            {
                                "id": r.get("id"),
                                "faithfulness": None,
                                "answer_relevancy": None,
                                "answer_correctness": None,
                                "error": str(exc),
                            }
                        )
                    else:
                        await asyncio.sleep(2 ** (attempt + 1))
            print(f"RAGAS judged {idx}/{len(records)}: {r.get('id')}", flush=True)
        return rows_out

    scores = asyncio.run(_score_all())
    summary = {}
    for k in ("faithfulness", "answer_relevancy", "answer_correctness"):
        vals = [s[k] for s in scores if s.get(k) is not None]
        if vals:
            summary[k] = round(sum(vals) / len(vals), 4)
    return {"judge_model": model_name, "summary": summary, "scores": scores}
