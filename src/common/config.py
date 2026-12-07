import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
QDRANT_PATH = ROOT / "qdrant_data"
TOKENIZER_DIR = ROOT / "data" / "tokenizer" / "bge-small-en-v1.5"
FASTEMBED_CACHE_DIR = ROOT / "data" / "fastembed_cache"

COLLECTION = "mf_baseline"

LLM_MODEL = "llama3.1:8b"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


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
}

CHUNK_SIZE = 256    # tokens (matched to EMBED_MODEL)
CHUNK_OVERLAP = 50  # tokens
