"""Runtime configuration, read from environment variables (and an optional .env file).

Secrets are never hard-coded: OPENROUTER_API_KEY must come from the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    openrouter_api_key: str | None
    llm_base_url: str
    llm_model: str
    judge_model: str
    embed_model: str
    data_path: Path
    chroma_path: Path
    hierarchy_path: Path
    log_path: Path

    @classmethod
    def from_env(cls) -> Settings:
        def path(name: str, default: str) -> Path:
            return Path(os.getenv(name, str(PROJECT_ROOT / default)))

        return cls(
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
            llm_base_url=os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1"),
            llm_model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
            # The judge should differ from the generator to avoid self-evaluation bias.
            judge_model=os.getenv("JUDGE_MODEL", "anthropic/claude-sonnet-4.5"),
            embed_model=os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
            data_path=path("DATA_PATH", "data/dataset.csv"),
            chroma_path=path("CHROMA_PATH", "data/chroma_db"),
            hierarchy_path=path("HIERARCHY_PATH", "assets/genre_hierarchy.csv"),
            log_path=path("LOG_PATH", "logs/queries.jsonl"),
        )
