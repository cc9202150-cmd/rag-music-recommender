"""LLM-based query understanding: intent, English search text, genre and numeric constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm import ChatModel, complete_json

INTENTS = ("artist", "track", "genre", "mood", "activity", "numeric")

FILTER_KEYS = (
    "tempo_min", "tempo_max", "energy_min", "energy_max", "danceability_min", "danceability_max",
    "valence_min", "valence_max", "acousticness_min", "acousticness_max",
    "instrumentalness_min", "instrumentalness_max", "speechiness_min", "speechiness_max",
)

PROMPT = """You are the query parser of a music recommender built on the Spotify Tracks dataset
(114 genres such as pop, rock, jazz, j-pop, k-pop, classical, edm, acoustic, ambient, sleep, study).
{history}
User message: 「{query}」

Return ONLY a JSON object:
{{
  "intent": one of {intents},
  "search_text": "English keywords for semantic search (artist / song title / genre / mood words)",
  "genre": "exact dataset genre name if the user clearly asks for one, else null",
  "filters": {{ any of {filter_keys} -> number (0-1 for audio features, BPM for tempo) }}
}}

Rules:
- Japanese pop = j-pop, Korean pop = k-pop, Mandarin pop = mandopop, Cantonese pop = cantopop.
- mood = feelings (relaxing, sad, happy); activity = situations (workout, focus, party, sleep, walk).
- For mood/activity, translate the situation into audio-feature filters
  (e.g. workout -> energy_min 0.7, tempo_min 120; focus -> instrumentalness_min 0.5, speechiness_max 0.1).
- If the user says "similar", "more", or "another", reuse the genre/style of the previous turn.
- Only include filters you are confident about; omit the rest."""


@dataclass
class Intent:
    intent: str
    search_text: str
    genre: str | None = None
    filters: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any], fallback_text: str) -> Intent:
        intent = str(data.get("intent") or "mood").lower()
        if intent not in INTENTS:
            intent = "mood"
        raw_filters = data.get("filters") or data.get("numeric_filters") or {}
        filters: dict[str, float] = {}
        for key, value in raw_filters.items():
            if key in FILTER_KEYS and value is not None:
                try:
                    filters[key] = float(value)
                except (TypeError, ValueError):
                    continue
        genre = data.get("genre") or data.get("genre_filter")
        return cls(
            intent=intent,
            search_text=str(data.get("search_text") or fallback_text),
            genre=str(genre).lower().strip() if genre else None,
            filters=filters,
        )


def analyze_intent(llm: ChatModel, query: str, history: list[dict] | None = None) -> Intent:
    history_text = ""
    if history:
        lines = [f"- user: {h['user']} | genre: {h.get('genre', '')} | songs: {h.get('songs', '')}"
                 for h in history[-3:]]
        history_text = "Previous turns:\n" + "\n".join(lines) + "\n"
    prompt = PROMPT.format(
        history=history_text, query=query, intents="/".join(INTENTS), filter_keys=", ".join(FILTER_KEYS)
    )
    data = complete_json(llm, prompt, max_tokens=400, category="intent")
    return Intent.from_dict(data, fallback_text=query)
