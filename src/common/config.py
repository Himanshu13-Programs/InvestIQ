import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
QDRANT_PATH = ROOT / "qdrant_data"
TOKENIZER_DIR = ROOT / "data" / "tokenizer" / "bge-small-en-v1.5"
FASTEMBED_CACHE_DIR = ROOT / "data" / "fastembed_cache"

COLLECTION = "mf_baseline"
HYBRID_COLLECTION = "mf_hybrid"

LLM_MODEL = "llama3.1:8b"
GROQ_JUDGE_MODEL = "openai/gpt-oss-120b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
HYBRID_PREFETCH_LIMIT = 50
HYBRID_TOP_K = 10
RERANK_CANDIDATES = 50
RERANK_TOP_N = 10


def load_env(env_path: Path = ROOT / ".env") -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing vars."""
    if not env_path.exists():
        return
    raw_bytes = env_path.read_bytes()
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw_bytes.decode("utf-16")
    else:
        text = raw_bytes.decode("utf-8-sig")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


def get_qdrant_config() -> tuple[str | None, str | None]:
    """Return (endpoint, api_key) from environment / .env."""
    load_env()
    endpoint = os.getenv("QDRANT_ENDPOINT")
    api_key = os.getenv("QDRANT_API_KEY")
    return endpoint, api_key


def get_ollama_url() -> str:
    """Return the local/configured Ollama base URL."""
    load_env()
    return os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")


def get_groq_config() -> tuple[str | None, str]:
    """Return (api_key, judge_model) from environment / .env."""
    load_env()
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_JUDGE_MODEL", GROQ_JUDGE_MODEL)
    return api_key, model


MANIFEST = {
    "sid---sbi-large-midcap-fund.pdf": {
        "fund": "SBI Large & Midcap Fund",
        "doc_type": "SID",
        "as_on_date": "2025-10-31",
    },
    "SBI-Large-Midcap-Fund-Factsheet-October-2026.pdf": {
        "fund": "SBI Large & Midcap Fund",
        "doc_type": "factsheet",
        "as_on_date": "2026-10-30",
    },
    "SBI-LARGE-MIDCAP-FUND-MONTHLY-PORTFOLIO---OCTOBER-2026.xlsx": {
        "fund": "SBI Large & Midcap Fund",
        "doc_type": "portfolio",
        "as_on_date": "2026-10-31",
    },
    "sid---sbi-credit-risk-fund.pdf": {
        "fund": "SBI Credit Risk Fund",
        "doc_type": "SID",
        "as_on_date": "2026-11-30",
    },
    "SBI-Credit-Risk-Fund-Factsheet-October-2026.pdf": {
        "fund": "SBI Credit Risk Fund",
        "doc_type": "factsheet",
        "as_on_date": "2026-10-30",
    },
    "SBI-CREDIT-RISK-FUND-MONTHLY-PORTFOLIO---OCTOBER-2026.xlsx": {
        "fund": "SBI Credit Risk Fund",
        "doc_type": "portfolio",
        "as_on_date": "2026-10-31",
    },
    "SID_HDFC Housing Opportunities Fund dated November 25, 2026_1.pdf": {
        "fund": "HDFC Housing Opportunities Fund",
        "doc_type": "SID",
        "as_on_date": "2026-11-25",
    },
    "Monthly HDFC Housing Opportunities Fund - 31 October 2026.xlsx": {
        "fund": "HDFC Housing Opportunities Fund",
        "doc_type": "portfolio",
        "as_on_date": "2026-10-31",
    },
    "SID_HDFC Retirement Fund dated November 25, 2026_0.pdf": {
        "fund": "HDFC Retirement Fund",
        "doc_type": "SID",
        "as_on_date": "2026-11-25",
    },
    "Monthly HDFC Retirement Fund - Hybrid-Equity Plan - 31 October 2026.xlsx": {
        "fund": "HDFC Retirement Fund",
        "doc_type": "portfolio",
        "as_on_date": "2026-10-31",
    },
    "HDFC MF Factsheet - 31st Oct 2026.pdf": {
        "fund": "HDFC Mutual Fund",
        "doc_type": "factsheet",
        "as_on_date": "2026-10-31",
    },
}

CHUNK_SIZE = 256    # tokens (matched to EMBED_MODEL)
CHUNK_OVERLAP = 50  # tokens
