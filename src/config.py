"""Shared configuration."""
from pathlib import Path

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "hotpotqa"
INDEX_DIR = DATA_DIR / "indices"

EMBED_MODEL = "BAAI/bge-large-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-large"
LLM_MODEL = "deepseek-chat"
LLM_BASE_URL = "https://api.deepseek.com"

TOP_K = 20
DEVICE = "cuda"
