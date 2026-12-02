"""Vector retrieval over the ChromaDB collections, with metadata pre-filtering and hybrid fusion."""

from __future__ import annotations

import difflib
from collections.abc import Iterable, Mapping

from .features import target_vector
from .index import EmbedFn

Song = dict  # metadata dict stored in ChromaDB

FILTER_TO_FIELD = {
    "tempo": "tempo", "energy": "energy", "danceability": "danceability", "valence": "valence",
    "acousticness": "acousticness", "instrumentalness": "instrumentalness", "speechiness": "speechiness",
}


def build_where(genres: Iterable[str] | None = None, filters: Mapping[str, float] | None = None) -> dict | None:
    """Translate a genre list and range filters into a Chroma `where` clause.

    Filtering inside the vector search (pre-filtering) guarantees the top-n results all satisfy
    the constraints. The notebook post-filtered 30 candidates instead, often ended with < 5 hits,
    and then silently fell back to the unfiltered list.
    """
    clauses: list[dict] = []
    genres = [g for g in (genres or []) if g]
    if len(genres) == 1:
        clauses.append({"track_genre": genres[0]})
    elif genres:
        clauses.append({"track_genre": {"$in": list(genres)}})
    for key, value in (filters or {}).items():
        if value is None:  # note: 0 is a valid bound, so test for None rather than truthiness
            continue
        name, _, bound = key.rpartition("_")
        if name in FILTER_TO_FIELD and bound in ("min", "max"):
            clauses.append({FILTER_TO_FIELD[name]: {"$gte" if bound == "min" else "$lte": float(value)}})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def passes_filters(song: Mapping, filters: Mapping[str, float]) -> bool:
    """Pure-Python equivalent of build_where's numeric part (used for checks and tests)."""
    for key, value in filters.items():
        if value is None:
            continue
        name, _, bound = key.rpartition("_")
        field = FILTER_TO_FIELD.get(name)
        if field is None:
            continue
        if bound == "min" and song[field] < value:
            return False
        if bound == "max" and song[field] > value:
            return False
    return True


def reciprocal_rank_fusion(*ranked_lists: list[Song], k: int = 60) -> list[Song]:
    """Merge several ranked result lists (RRF, Cormack et al. 2009)."""
    scores: dict[str, float] = {}
    songs: dict[str, Song] = {}
    for ranked in ranked_lists:
        for rank, song in enumerate(ranked):
            key = song["track_id"]
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            songs.setdefault(key, song)
    return [songs[key] for key in sorted(scores, key=scores.get, reverse=True)]


class Retriever:
    def __init__(self, collections: Mapping, embed: EmbedFn, genre_names: Iterable[str]):
        self.collections = collections
        self.embed = embed
        self.genre_names = sorted(set(genre_names))
        self._genre_vectors = embed(self.genre_names) if self.genre_names else []

    # --- genre name resolution -------------------------------------------------------------
    def resolve_genre(self, name: str | None) -> str | None:
        """Map a free-form genre name ('Japanese pop', 'hiphop') to a dataset genre."""
        if not name:
            return None
        name = name.lower().strip()
        if name in self.genre_names:
            return name
        close = difflib.get_close_matches(name, self.genre_names, n=1, cutoff=0.85)
        if close:
            return close[0]
        import numpy as np

        q = np.asarray(self.embed([name])[0])
        mat = np.asarray(self._genre_vectors)
        sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q) + 1e-9)
        best = int(sims.argmax())
        return self.genre_names[best] if sims[best] >= 0.6 else None

    # --- searches -----------------------------------------------------------------------------
    def _query(self, collection: str, vector: list[float], n: int, where: dict | None) -> list[Song]:
        col = self.collections[collection]
        n = min(n, col.count())
        if n == 0:
            return []
        res = col.query(query_embeddings=[vector], n_results=n, where=where)
        return list(res["metadatas"][0])

    def text_search(self, collection: str, text: str, n: int = 50, where: dict | None = None) -> list[Song]:
        return self._query(collection, self.embed([text])[0], n, where)

    def numeric_search(self, filters: Mapping[str, float], n: int = 50, where: dict | None = None) -> list[Song]:
        return self._query("numeric", target_vector(filters), n, where)

    def hybrid_search(self, text: str, filters: Mapping[str, float], n: int = 50,
                      where: dict | None = None) -> list[Song]:
        """Semantic text match fused with audio-feature similarity."""
        return reciprocal_rank_fusion(
            self.text_search("combined", text, n, where),
            self.numeric_search(filters, n, where),
        )[:n]
