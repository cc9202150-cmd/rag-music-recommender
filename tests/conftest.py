"""Offline fixtures: a synthetic track table, a deterministic fake embedder and a scripted fake LLM.

No network, no API key and no sentence-transformers download are needed to run the tests.
"""

from __future__ import annotations

import hashlib
import json
import random

import chromadb
import numpy as np
import pandas as pd
import pytest

from music_rag.index import build_index
from music_rag.retriever import Retriever

GENRES = ["jazz", "rock", "j-pop", "classical", "edm", "acoustic", "hard-rock"]
ARTISTS = ["Taylor Swift", "Miles Davis", "Utada Hikaru", "Bach Ensemble", "DJ Pulse", "Quiet Folk", "Rock Band"]


def fake_embed(texts):
    """Bag-of-words hashed into 64 dims: texts sharing words get similar vectors."""
    out = []
    for text in texts:
        v = np.zeros(64)
        for tok in str(text).lower().replace(":", " ").split():
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        out.append((v / n if n else v + 1e-3).tolist())
    return out


def make_tracks(n_per_genre: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    profile = {  # (energy, acousticness, instrumentalness, tempo)
        "jazz": (0.35, 0.7, 0.4, 100), "rock": (0.8, 0.1, 0.05, 130), "j-pop": (0.7, 0.2, 0.0, 125),
        "classical": (0.15, 0.95, 0.9, 80), "edm": (0.9, 0.02, 0.6, 128), "acoustic": (0.3, 0.85, 0.02, 95),
        "hard-rock": (0.88, 0.05, 0.03, 140),
    }
    rows = []
    for gi, genre in enumerate(GENRES):
        e, a, ins, tempo = profile[genre]
        for i in range(n_per_genre):
            jitter = lambda x, s=0.12: min(max(x + rng.uniform(-s, s), 0.0), 1.0)  # noqa: E731
            rows.append({
                "track_id": f"{genre}-{i}", "artists": ARTISTS[gi] if i % 3 else f"{genre.title()} Artist {i}",
                "track_name": f"{genre} song {i}", "album_name": f"{genre} album", "track_genre": genre,
                "popularity": rng.randint(0, 100), "danceability": jitter(0.5), "energy": jitter(e),
                "valence": jitter(0.5, 0.4), "tempo": tempo + rng.uniform(-25, 25), "acousticness": jitter(a),
                "speechiness": jitter(0.05, 0.04), "instrumentalness": jitter(ins), "liveness": jitter(0.2),
                "loudness": -20 + 15 * e,
            })
    # one exact duplicate (same title/artist, different genre) like the real dataset
    dup = dict(rows[1], track_id="dup-1", track_genre="acoustic")
    rows.append(dup)
    return pd.DataFrame(rows)


class FakeLLM:
    """Returns scripted replies: JSON for intent/judge prompts, plain text for explanations."""

    model = "fake/model"

    def __init__(self, intent: dict | None = None, judge: dict | None = None):
        self.intent = intent or {"intent": "mood", "search_text": "music", "genre": None, "filters": {}}
        self.judge = judge or {"scores": {d: 8 for d in (
            "query_relevance", "semantic_understanding", "genre_match", "mood_match",
            "diversity", "ranking", "overall_satisfaction")}, "best": 1, "worst": 0, "comment": "ok"}
        self.prompts: list[tuple[str, str]] = []

    def complete(self, prompt, *, max_tokens=800, category="recommend"):
        self.prompts.append((category, prompt))
        if category == "intent":
            return "```json\n" + json.dumps(self.intent) + "\n```"
        if category == "judge":
            return json.dumps(self.judge)
        return "這些歌曲符合你的需求。"


@pytest.fixture(scope="session")
def tracks() -> pd.DataFrame:
    return make_tracks()


@pytest.fixture(scope="session")
def retriever(tracks) -> Retriever:
    client = chromadb.EphemeralClient()
    for c in client.list_collections():
        client.delete_collection(c if isinstance(c, str) else c.name)
    collections = build_index(tracks, client, fake_embed, batch_size=64, verbose=False)
    return Retriever(collections, fake_embed, tracks["track_genre"].unique())
