"""Audio-feature definitions and the numeric vector used by the `numeric` collection."""

from __future__ import annotations

from collections.abc import Mapping

# The 9 Spotify audio features used for genre clustering.
CLUSTER_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence", "tempo",
]

# Order of dimensions in the numeric embedding. Every dimension is scaled to ~[0, 1].
NUMERIC_DIMS = [
    "danceability", "energy", "valence", "tempo", "acousticness",
    "speechiness", "instrumentalness", "liveness", "loudness", "popularity",
]

# Neutral value (in raw units) used for dimensions the user did not constrain.
NEUTRAL = {
    "danceability": 0.55, "energy": 0.6, "valence": 0.45, "tempo": 120.0,
    "acousticness": 0.3, "speechiness": 0.08, "instrumentalness": 0.15,
    "liveness": 0.2, "loudness": -8.0, "popularity": 35.0,
}

# Metadata stored with every track in ChromaDB.
METADATA_COLUMNS = [
    "track_id", "artists", "track_name", "album_name", "track_genre", "popularity",
    "danceability", "energy", "valence", "tempo", "acousticness", "speechiness",
    "instrumentalness", "liveness", "loudness",
]


def scale(name: str, value: float) -> float:
    """Scale one raw feature value into ~[0, 1]."""
    if name == "tempo":
        return min(max(value / 200.0, 0.0), 1.5)
    if name == "loudness":
        return min(max((value + 60.0) / 60.0, 0.0), 1.0)
    if name == "popularity":
        return value / 100.0
    return float(value)


def numeric_vector(row: Mapping[str, float]) -> list[float]:
    """Numeric embedding for one track (dataset row or metadata dict)."""
    return [scale(name, float(row[name])) for name in NUMERIC_DIMS]


def target_vector(filters: Mapping[str, float | None]) -> list[float]:
    """Build a query vector from range filters such as {"energy_min": 0.7, "tempo_max": 140}.

    Each constrained feature is set to the midpoint of its requested range (or the bound
    itself when only one side is given); unconstrained features fall back to NEUTRAL.
    """
    raw = dict(NEUTRAL)
    for name in NUMERIC_DIMS:
        lo, hi = filters.get(f"{name}_min"), filters.get(f"{name}_max")
        if lo is not None and hi is not None:
            raw[name] = (lo + hi) / 2
        elif lo is not None:  # aim a little above a lower bound
            raw[name] = lo + 20.0 if name == "tempo" else (lo + 1.0) / 2
        elif hi is not None:  # aim a little below an upper bound
            raw[name] = max(hi - 20.0, 40.0) if name == "tempo" else hi / 2
    return [scale(name, raw[name]) for name in NUMERIC_DIMS]
