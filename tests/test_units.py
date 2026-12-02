import pytest

from music_rag.evaluate import rule_metrics
from music_rag.features import NUMERIC_DIMS, numeric_vector, target_vector
from music_rag.intent import Intent
from music_rag.llm import extract_json
from music_rag.pipeline import dedupe, diversify
from music_rag.retriever import build_where, passes_filters, reciprocal_rank_fusion


# --- JSON extraction ------------------------------------------------------------------------------
@pytest.mark.parametrize("text", [
    '{"a": 1}',
    '```json\n{"a": 1}\n```',
    'Sure! Here you go: {"a": 1} hope it helps',
    '{"a": 1,}',
])
def test_extract_json_variants(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_garbage():
    assert extract_json("no json here") is None
    assert extract_json("") is None


# --- intent parsing -------------------------------------------------------------------------------
def test_intent_from_dict_normalises_and_keeps_zero():
    it = Intent.from_dict({"intent": "Activity", "search_text": "focus", "genre": " Jazz ",
                           "filters": {"speechiness_max": 0, "energy_min": "0.3", "bogus": 1, "tempo_min": None}},
                          fallback_text="q")
    assert it.intent == "activity"
    assert it.genre == "jazz"
    assert it.filters == {"speechiness_max": 0.0, "energy_min": 0.3}


def test_intent_unknown_falls_back_to_mood_and_accepts_legacy_keys():
    it = Intent.from_dict({"intent": "weird", "numeric_filters": {"tempo_min": 140}, "genre_filter": "rock"}, "q")
    assert it.intent == "mood" and it.search_text == "q"
    assert it.filters == {"tempo_min": 140.0} and it.genre == "rock"


# --- filters --------------------------------------------------------------------------------------
def test_build_where_zero_bound_is_not_dropped():
    # regression: the notebook used `if filters.get(...)`, so a bound of 0 was ignored
    where = build_where(None, {"speechiness_max": 0.0})
    assert where == {"speechiness": {"$lte": 0.0}}


def test_build_where_combines_genre_and_ranges():
    where = build_where(["jazz", "blues"], {"energy_min": 0.2, "tempo_max": 120})
    assert where == {"$and": [{"track_genre": {"$in": ["jazz", "blues"]}},
                              {"energy": {"$gte": 0.2}}, {"tempo": {"$lte": 120.0}}]}
    assert build_where(None, {}) is None


def test_passes_filters():
    song = {"energy": 0.0, "tempo": 150}
    assert passes_filters(song, {"energy_max": 0.0, "tempo_min": 140})
    assert not passes_filters(song, {"energy_min": 0.1})


# --- numeric vectors ------------------------------------------------------------------------------
def test_numeric_vector_scaled():
    row = {d: 0.5 for d in NUMERIC_DIMS} | {"tempo": 200, "loudness": 0, "popularity": 100}
    v = numeric_vector(row)
    assert len(v) == len(NUMERIC_DIMS)
    assert all(0.0 <= x <= 1.5 for x in v)


def test_target_vector_uses_midpoint():
    v = dict(zip(NUMERIC_DIMS, target_vector({"energy_min": 0.6, "energy_max": 1.0, "tempo_min": 140}), strict=False))
    assert v["energy"] == pytest.approx(0.8)
    assert v["tempo"] == pytest.approx(160 / 200)


# --- ranking helpers ------------------------------------------------------------------------------
def _s(i, artist="A", name=None):
    return {"track_id": str(i), "track_name": name or f"t{i}", "artists": artist}


def test_rrf_rewards_agreement():
    a = [_s(1), _s(2), _s(3)]
    b = [_s(3), _s(4)]
    fused = [s["track_id"] for s in reciprocal_rank_fusion(a, b)]
    assert fused[0] == "3"
    assert set(fused) == {"1", "2", "3", "4"}


def test_dedupe_case_insensitive():
    songs = [_s(1, "X", "Song"), _s(2, "x", "song "), _s(3, "Y", "Song")]
    assert [s["track_id"] for s in dedupe(songs)] == ["1", "3"]


def test_diversify_caps_artist_then_backfills():
    songs = [_s(i, "A") for i in range(5)] + [_s(9, "B")]
    picked = diversify(songs, k=3, max_per_artist=2)
    assert [s["track_id"] for s in picked] == ["0", "1", "9"]
    assert len(diversify(songs[:5], k=4, max_per_artist=2)) == 4  # backfill when one artist only


# --- evaluation metrics ---------------------------------------------------------------------------
def _song(**kw):
    base = {"track_name": "t", "artists": "A", "track_genre": "jazz", "energy": 0.5, "valence": 0.5,
            "tempo": 120, "danceability": 0.5, "acousticness": 0.5, "instrumentalness": 0.0,
            "speechiness": 0.05}
    return base | kw


def test_rule_metrics_checks_every_feature():
    # regression: the notebook ignored acousticness / instrumentalness / speechiness
    songs = [_song(track_name=f"t{i}", instrumentalness=0.0) for i in range(4)]
    m = rule_metrics(songs, {"instrumentalness": [0.5, 1.0]})
    assert m["constraint_match"] == 0.0
    assert m["precision@3"] == 0.0


def test_rule_metrics_divides_by_actual_count():
    songs = [_song(track_name=f"t{i}", energy=0.9) for i in range(4)]
    m = rule_metrics(songs, {"energy": [0.8, 1.0]})
    assert m["constraint_match"] == 1.0  # 4/4, not 4/10


def test_rule_metrics_without_expectations_has_no_magic_score():
    m = rule_metrics([_song()], {})
    assert "constraint_match" not in m


def test_hierarchy_siblings_closest_first():
    import pandas as pd

    from music_rag.clustering import GenreHierarchy

    # 'near' shares L1 and L2 with 'a'; 'far' shares only L1; 'other' is in another L1 cluster
    table = pd.DataFrame({"L1": [1, 1, 1, 2], "L2": [1, 2, 1, 3], "L3": [1, 2, 3, 4]},
                         index=pd.Index(["a", "far", "near", "other"], name="track_genre"))
    h = GenreHierarchy(table)
    assert h.siblings("a", "L1") == ["near", "far"]
    assert h.siblings("missing", "L1") == []
