"""End-to-end recommendation: intent -> retrieval -> dedupe/diversify -> LLM explanation."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .clustering import GenreHierarchy
from .intent import Intent, analyze_intent
from .llm import ChatModel
from .retriever import Retriever, Song, build_where

EXPLAIN_PROMPT = """User request: 「{query}」

Retrieved songs:
{songs}

In Traditional Chinese, explain in 2-3 sentences why these songs fit the request, then list them
as "1. Title - Artist". Only mention songs from the list above."""


@dataclass
class Recommendation:
    query: str
    intent: Intent
    songs: list[Song]
    explanation: str
    strategy: str
    relaxed_filters: bool = False
    expanded_genres: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)


def song_key(song: Song) -> tuple[str, str]:
    return song["track_name"].strip().lower(), song["artists"].strip().lower()


def dedupe(songs: list[Song]) -> list[Song]:
    """Drop duplicate (title, artist) pairs; the dataset lists one song once per genre/album."""
    seen: set[tuple[str, str]] = set()
    out = []
    for s in songs:
        key = song_key(s)
        if key not in seen:
            seen.add(key)
            out.append(s)
    return out


def diversify(songs: list[Song], k: int, max_per_artist: int = 2) -> list[Song]:
    """Keep rank order but cap tracks per artist; backfill if the cap leaves fewer than k."""
    counts: Counter[str] = Counter()
    picked, overflow = [], []
    for s in songs:
        if counts[s["artists"]] < max_per_artist:
            picked.append(s)
            counts[s["artists"]] += 1
        else:
            overflow.append(s)
        if len(picked) == k:
            return picked
    return (picked + overflow)[:k]


class Recommender:
    def __init__(self, llm: ChatModel, retriever: Retriever, hierarchy: GenreHierarchy | None = None,
                 log_path: str | Path | None = None, k: int = 10, pool: int = 50, expand_level: str = "L3"):
        self.llm = llm
        self.retriever = retriever
        self.hierarchy = hierarchy
        self.log_path = Path(log_path) if log_path else None
        self.k = k
        self.pool = pool
        self.expand_level = expand_level
        self.sessions: dict[str, list[dict]] = {}

    # ------------------------------------------------------------------------------------------
    def _retrieve(self, intent: Intent, genres: list[str], filters: dict) -> tuple[list[Song], str]:
        r, n, text = self.retriever, self.pool, intent.search_text
        where = build_where(genres, filters)
        if intent.intent == "artist":
            return r.text_search("artist", text, n, build_where(genres)), "artist-embedding"
        if intent.intent == "track":
            return r.text_search("track", text, n, build_where(genres)), "track-embedding"
        if intent.intent == "numeric" and filters:
            return r.numeric_search(filters, n, where), "numeric-vector"
        if intent.intent in ("mood", "activity", "numeric") and filters:
            return r.hybrid_search(text, filters, n, where), "hybrid-rrf(text+numeric)"
        return r.text_search("combined", text, n, where), "combined-embedding"

    def recommend(self, query: str, session_id: str = "default") -> Recommendation:
        history = self.sessions.setdefault(session_id, [])
        timings: dict[str, float] = {}

        t0 = time.perf_counter()
        intent = analyze_intent(self.llm, query, history)
        timings["intent_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        genre = self.retriever.resolve_genre(intent.genre)
        genres = [genre] if genre else []
        candidates, strategy = self._retrieve(intent, genres, intent.filters)

        relaxed = False
        if len(dedupe(candidates)) < self.k and intent.filters:
            # constraints too tight: keep the genre, drop the numeric bounds, rank by similarity instead
            relaxed = True
            candidates = dedupe(candidates) + self._retrieve(intent, genres, {})[0]

        expanded: list[str] = []
        if genre and self.hierarchy and len(dedupe(candidates)) < self.k:
            # genre too small: broaden to acoustically similar sibling genres from the hierarchy
            expanded = self.hierarchy.siblings(genre, self.expand_level)[:3]
            if expanded:
                more, _ = self._retrieve(intent, expanded, {} if relaxed else intent.filters)
                candidates = candidates + more

        already = {tuple(x) for turn in history for x in turn["song_keys"]}
        unique = dedupe(candidates)
        fresh = [s for s in unique if song_key(s) not in already]
        pool = fresh if len(fresh) >= self.k else fresh + [s for s in unique if song_key(s) in already]
        per_artist = self.k if intent.intent == "artist" else 2
        songs = diversify(pool, self.k, max_per_artist=per_artist)
        timings["retrieval_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        explanation = self._explain(query, songs) if songs else "找不到符合條件的歌曲，請換個說法試試。"
        timings["generation_s"] = time.perf_counter() - t0
        timings = {k: round(v, 3) for k, v in timings.items()}

        history.append({
            "user": query,
            "genre": songs[0]["track_genre"] if songs else "",
            "songs": ", ".join(s["track_name"] for s in songs[:5]),
            "song_keys": [list(song_key(s)) for s in songs],
        })
        rec = Recommendation(query, intent, songs, explanation, strategy, relaxed, expanded, timings)
        self._log(rec, session_id)
        return rec

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # ------------------------------------------------------------------------------------------
    def _explain(self, query: str, songs: list[Song]) -> str:
        lines = "\n".join(
            f"{i}. {s['track_name']} - {s['artists']} (genre: {s['track_genre']}, energy {s['energy']:.2f}, "
            f"valence {s['valence']:.2f}, {s['tempo']:.0f} BPM)"
            for i, s in enumerate(songs, 1)
        )
        return self.llm.complete(EXPLAIN_PROMPT.format(query=query, songs=lines), max_tokens=700,
                                 category="generate")

    def _log(self, rec: Recommendation, session_id: str) -> None:
        if not self.log_path:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "session": session_id,
            "model": getattr(self.llm, "model", "?"),
            "query": rec.query,
            "intent": asdict(rec.intent),
            "strategy": rec.strategy,
            "relaxed_filters": rec.relaxed_filters,
            "expanded_genres": rec.expanded_genres,
            "songs": [f"{s['track_name']} - {s['artists']}" for s in rec.songs],
            "timings": rec.timings,
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
