import math
from typing import Iterable


def _norm(value: str | None) -> str:
    return " ".join((value or "").strip().lower().split())


def _gold_keys(row: dict) -> set[tuple[str, str]]:
    """Build normalized (source_file, location) keys from a golden dataset row.

    Supports either:
    - gold_locations: ["page 25", ...] paired with source_docs (or single source_doc)
    - gold_locations entries formatted as "filename::location"
    - gold_chunk_ids: ["chunk_id_1", ...] (handled separately)
    """
    source_docs = row.get("source_docs")
    if source_docs is None:
        single = row.get("source_doc")
        source_docs = [single] if single else []
    norm_docs = [_norm(d) for d in source_docs if _norm(d)]

    keys: set[tuple[str, str]] = set()
    for loc in row.get("gold_locations", []) or []:
        if "::" in loc:
            doc_part, loc_part = loc.split("::", 1)
            keys.add((_norm(doc_part), _norm(loc_part)))
        elif norm_docs:
            for d in norm_docs:
                keys.add((d, _norm(loc)))
        else:
            keys.add(("", _norm(loc)))
    return keys


def _matched_gold_key(hit: dict, gold_keys: set[tuple[str, str]], gold_chunk_ids: set[str]) -> str | None:
    """Return a canonical gold identifier if `hit` matches any gold evidence."""
    cid = _norm(hit.get("chunk_id"))
    if cid and cid in gold_chunk_ids:
        return f"chunk:{cid}"

    hit_doc = _norm(hit.get("source_file"))
    hit_loc = _norm(hit.get("location"))
    if (hit_doc, hit_loc) in gold_keys:
        return f"loc:{hit_doc}::{hit_loc}"
    if ("", hit_loc) in gold_keys:
        return f"loc::{hit_loc}"
    return None


def score_retrieval_item(retrieved: list[dict], row: dict, k: int) -> dict[str, float]:
    """Compute Hit@K, Recall@K, Precision@K, MRR, and NDCG@K for one golden question."""
    top = retrieved[:k]
    gold_keys = _gold_keys(row)
    gold_chunk_ids = {_norm(c) for c in (row.get("gold_chunk_ids") or []) if _norm(c)}

    # Note: when multiple source_docs are paired with multiple gold_locations without "::",
    # count unique locations if source_docs has >1 doc unless "::" was specified.
    raw_locs = row.get("gold_locations", []) or []
    n_gold = len(gold_chunk_ids) if gold_chunk_ids else len({_norm(x) for x in raw_locs if _norm(x)})
    if n_gold == 0 or k <= 0:
        return {
            "hit_rate": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "mrr": 0.0,
            "ndcg": 0.0,
        }

    relevant_flags: list[int] = []
    seen_gold: set[str] = set()
    first_rank: int | None = None
    dcg = 0.0

    for rank, hit in enumerate(top, start=1):
        match_id = _matched_gold_key(hit, gold_keys, gold_chunk_ids)
        if match_id is not None:
            relevant_flags.append(1)
            if first_rank is None:
                first_rank = rank
            if match_id not in seen_gold:
                seen_gold.add(match_id)
                dcg += 1.0 / math.log2(rank + 1)
        else:
            relevant_flags.append(0)

    ideal_hits = min(n_gold, k)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))

    return {
        "hit_rate": 1.0 if first_rank is not None else 0.0,
        "recall": min(len(seen_gold) / n_gold, 1.0),
        "precision": sum(relevant_flags) / k,
        "mrr": (1.0 / first_rank) if first_rank is not None else 0.0,
        "ndcg": (dcg / idcg) if idcg > 0 else 0.0,
    }


def aggregate_retrieval_metrics(per_item_scores: Iterable[dict[str, float]]) -> dict[str, float]:
    """Average retrieval metrics across evaluated answerable items."""
    items = list(per_item_scores)
    if not items:
        return {"count": 0, "hit_rate": 0.0, "recall": 0.0, "precision": 0.0, "mrr": 0.0, "ndcg": 0.0}
    keys = ("hit_rate", "recall", "precision", "mrr", "ndcg")
    out: dict[str, float] = {"count": len(items)}
    for key in keys:
        out[key] = round(sum(item[key] for item in items) / len(items), 4)
    return out
