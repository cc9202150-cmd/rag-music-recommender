"""Wire the recommender together from Settings (used by the app and the evaluator)."""

from __future__ import annotations

from .clustering import GenreHierarchy
from .config import Settings
from .index import get_collections, read_genre_list, sentence_transformer_embedder
from .llm import OpenRouterChat, TokenTracker
from .pipeline import Recommender
from .retriever import Retriever


def load_retriever(settings: Settings) -> Retriever:
    import chromadb

    if not settings.chroma_path.exists():
        raise FileNotFoundError(
            f"No vector store at {settings.chroma_path}. Build it first: python -m music_rag.index"
        )
    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    embed = sentence_transformer_embedder(settings.embed_model)
    return Retriever(get_collections(client), embed, read_genre_list(settings.chroma_path))


def build_recommender(settings: Settings, model: str | None = None, tracker: TokenTracker | None = None,
                      retriever: Retriever | None = None) -> Recommender:
    llm = OpenRouterChat(model or settings.llm_model, settings.openrouter_api_key, settings.llm_base_url,
                         tracker)
    return Recommender(
        llm=llm,
        retriever=retriever or load_retriever(settings),
        hierarchy=GenreHierarchy.load(settings.hierarchy_path),
        log_path=settings.log_path,
    )
