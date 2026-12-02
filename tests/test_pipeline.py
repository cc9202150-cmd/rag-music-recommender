"""Integration tests: real ChromaDB (in-memory) + fake embedder + scripted LLM."""

import json

from conftest import FakeLLM

from music_rag.clustering import GenreHierarchy, cluster_genres, evaluate_clustering
from music_rag.evaluate import run_benchmark
from music_rag.pipeline import Recommender, song_key


def test_index_has_all_tracks(retriever, tracks):
    for col in retriever.collections.values():
        assert col.count() == len(tracks)


def test_resolve_genre(retriever):
    assert retriever.resolve_genre("Jazz") == "jazz"
    assert retriever.resolve_genre("jpop") == "j-pop"  # fuzzy string match
    assert retriever.resolve_genre(None) is None


def test_genre_query_is_prefiltered(retriever):
    llm = FakeLLM({"intent": "genre", "search_text": "jazz music", "genre": "jazz", "filters": {}})
    rec = Recommender(llm, retriever).recommend("我想聽爵士樂")
    assert len(rec.songs) == 10
    assert all(s["track_genre"] == "jazz" for s in rec.songs)


def test_numeric_intent_uses_numeric_collection_and_respects_bounds(retriever):
    # regression: the notebook never queried the numeric collection
    llm = FakeLLM({"intent": "numeric", "search_text": "fast", "filters": {"tempo_min": 130, "energy_min": 0.7}})
    rec = Recommender(llm, retriever).recommend("BPM 130 以上的高能量歌")
    assert rec.strategy == "numeric-vector"
    assert not rec.relaxed_filters
    assert all(s["tempo"] >= 130 and s["energy"] >= 0.7 for s in rec.songs)


def test_mood_query_uses_hybrid_and_zero_bound(retriever):
    llm = FakeLLM({"intent": "activity", "search_text": "calm focus instrumental",
                   "filters": {"energy_max": 0.45, "instrumentalness_min": 0.5}})
    rec = Recommender(llm, retriever).recommend("專注工作的背景音樂")
    assert rec.strategy.startswith("hybrid")
    assert all(s["energy"] <= 0.45 and s["instrumentalness"] >= 0.5 for s in rec.songs)


def test_impossible_filters_are_relaxed_not_silently_ignored(retriever):
    llm = FakeLLM({"intent": "numeric", "search_text": "x", "filters": {"tempo_min": 999}})
    rec = Recommender(llm, retriever).recommend("BPM 999")
    assert rec.relaxed_filters is True
    assert len(rec.songs) == 10


def test_results_are_deduplicated_and_artist_capped(retriever):
    llm = FakeLLM({"intent": "mood", "search_text": "rock song", "filters": {}})
    rec = Recommender(llm, retriever).recommend("rock")
    keys = [song_key(s) for s in rec.songs]
    assert len(keys) == len(set(keys))
    artists = [s["artists"] for s in rec.songs]
    assert max(artists.count(a) for a in set(artists)) <= 2


def test_follow_up_turn_avoids_repeats(retriever):
    llm = FakeLLM({"intent": "genre", "search_text": "jazz", "genre": "jazz", "filters": {}})
    r = Recommender(llm, retriever)
    first = {song_key(s) for s in r.recommend("爵士樂", "s1").songs}
    second = {song_key(s) for s in r.recommend("再來一些", "s1").songs}
    assert not first & second
    assert "Previous turns" in llm.prompts[-2][1]  # history passed to the intent prompt


def test_genre_expansion_uses_hierarchy(retriever, tracks):
    hierarchy = GenreHierarchy(cluster_genres(tracks, {"L1": 3}).hierarchy)
    # only 30 jazz tracks exist, so asking for 40 must broaden to acoustically similar genres
    llm = FakeLLM({"intent": "genre", "search_text": "jazz", "genre": "jazz", "filters": {}})
    r = Recommender(llm, retriever, hierarchy=hierarchy, k=40, expand_level="L1")
    rec = r.recommend("jazz")
    assert rec.expanded_genres  # broadened to sibling genres
    assert {s["track_genre"] for s in rec.songs} - {"jazz"}


def test_log_written(retriever, tmp_path):
    log = tmp_path / "q.jsonl"
    Recommender(FakeLLM(), retriever, log_path=log).recommend("anything")
    entry = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert entry["query"] == "anything" and len(entry["songs"]) == 10


def test_clustering_levels(tracks):
    # the synthetic set has only 7 genres, so use coarser levels than the real 5/10/20/35/50
    result = cluster_genres(tracks, {"L1": 2, "L2": 3, "L3": 5})
    h = result.hierarchy
    assert list(h.columns) == ["L1", "L2", "L3"]
    assert h["L1"].nunique() <= h["L2"].nunique() <= h["L3"].nunique()
    # nested: every L3 cluster sits inside exactly one L1 cluster
    assert (h.groupby("L3")["L1"].nunique() == 1).all()
    metrics = evaluate_clustering(result)
    assert -1 <= metrics["cophenetic_correlation"] <= 1
    assert set(metrics["levels"]) == {"L1", "L2", "L3"}


def test_benchmark_runner_end_to_end(retriever):
    llm = FakeLLM({"intent": "genre", "search_text": "jazz", "genre": "jazz", "filters": {}})
    cases = [{"id": "g", "category": "genre", "query": "jazz", "expected": {"genre_contains": ["jazz"]}}]
    report = run_benchmark(Recommender(llm, retriever), FakeLLM(), cases)
    s = report["summary"]
    assert s["n_ok"] == 1 and s["constraint_match"] == 1.0 and s["judge_score"] == 0.8


def test_benchmark_records_llm_failure(retriever):
    class Broken(FakeLLM):
        def complete(self, prompt, **kw):
            from music_rag.llm import LLMError
            raise LLMError("model not found")

    report = run_benchmark(Recommender(Broken(), retriever), FakeLLM(),
                           [{"id": "x", "category": "edge", "query": "q", "expected": {}}])
    assert report["results"][0]["error"] == "model not found"
    assert report["summary"]["n_ok"] == 0
