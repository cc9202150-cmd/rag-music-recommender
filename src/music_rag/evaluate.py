"""Offline evaluation: rule-based constraint metrics + an independent LLM judge.

    # run the benchmark for one or more generator models (judge is a *different* model)
    python -m music_rag.evaluate run --models openai/gpt-4o-mini x-ai/grok-4.1-fast --out results/v2

    # render a markdown comparison table from result folders
    python -m music_rag.evaluate summarize results/baseline_v1 results/v2

Fixes vs. the notebook evaluator:
  * the judge model is configurable and defaults to a model different from the generator
    (the notebook let each model grade its own recommendations);
  * every expected feature is checked (acousticness / speechiness / instrumentalness were ignored);
  * ratios divide by the number of songs actually returned, not a hard-coded 10;
  * cases without constraints are excluded from rule metrics instead of scoring a magic 0.7;
  * a failed LLM call is recorded as an error, never silently replaced by default scores.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from importlib import resources
from pathlib import Path

from .llm import ChatModel, LLMError, OpenRouterChat, TokenTracker, complete_json

JUDGE_DIMENSIONS = ("query_relevance", "semantic_understanding", "genre_match", "mood_match",
                    "diversity", "ranking", "overall_satisfaction")

JUDGE_PROMPT = """You are grading a music recommender. Score each dimension 0-10.

User query: 「{query}」
Expected characteristics (may be empty): {expected}

Recommended songs (Spotify audio features, 0-1 unless noted):
{songs}

Dimensions: {dims}
Return ONLY JSON:
{{"scores": {{<dimension>: <0-10>, ...}}, "best": <song number>, "worst": <song number or 0>,
  "comment": "<one sentence in Traditional Chinese>"}}"""


def load_cases() -> list[dict]:
    return json.loads(resources.files("music_rag").joinpath("eval_cases.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# rule-based metrics
# ---------------------------------------------------------------------------------------------
def _satisfies(song: dict, feature: str, spec) -> bool:
    if feature == "artist_match":
        return spec.lower() in song["artists"].lower()
    if feature == "genre_contains":
        return any(g.lower() in song["track_genre"].lower() for g in spec)
    lo, hi = spec
    return lo <= song[feature] <= hi


def rule_metrics(songs: list[dict], expected: dict) -> dict:
    n = len(songs)
    if n == 0:
        return {"n": 0}
    artists = [s["artists"] for s in songs]
    keys = [(s["track_name"].lower(), s["artists"].lower()) for s in songs]
    out = {
        "n": n,
        "duplicates": n - len(set(keys)),
        "artist_diversity": round(len(set(artists)) / n, 3),
        "genre_diversity": round(len({s["track_genre"] for s in songs}) / n, 3),
    }
    if not expected:
        return out  # nothing to check against
    per_feature = {}
    for feature, spec in expected.items():
        hits = sum(_satisfies(s, feature, spec) for s in songs)
        # for artist queries, 3+ matching tracks counts as fully satisfied (an artist may have few tracks)
        per_feature[feature] = min(hits / 3, 1.0) if feature == "artist_match" else hits / n
    out["constraint_match"] = round(statistics.mean(per_feature.values()), 3)
    out["per_feature"] = {k: round(v, 3) for k, v in per_feature.items()}
    all_ok = [all(_satisfies(s, f, spec) for f, spec in expected.items()) for s in songs]
    out["precision@3"] = round(sum(all_ok[:3]) / min(3, n), 3)
    out["precision@5"] = round(sum(all_ok[:5]) / min(5, n), 3)
    out["precision@10"] = round(sum(all_ok[:10]) / min(10, n), 3)
    return out


# ---------------------------------------------------------------------------------------------
# LLM judge
# ---------------------------------------------------------------------------------------------
def judge(llm: ChatModel, query: str, expected: dict, songs: list[dict]) -> dict:
    lines = "\n".join(
        f"{i}. {s['track_name']} - {s['artists']} | genre {s['track_genre']} | energy {s['energy']:.2f} "
        f"valence {s['valence']:.2f} dance {s['danceability']:.2f} acoustic {s['acousticness']:.2f} "
        f"instrumental {s['instrumentalness']:.2f} | {s['tempo']:.0f} BPM"
        for i, s in enumerate(songs, 1)
    )
    data = complete_json(llm, JUDGE_PROMPT.format(
        query=query, expected=json.dumps(expected, ensure_ascii=False), songs=lines,
        dims=", ".join(JUDGE_DIMENSIONS)), max_tokens=600, category="judge")
    scores = data.get("scores") or {}
    missing = [d for d in JUDGE_DIMENSIONS if d not in scores]
    if missing:
        raise LLMError(f"judge reply missing dimensions {missing}")
    data["score"] = round(statistics.mean(float(scores[d]) for d in JUDGE_DIMENSIONS) / 10, 3)
    return data


# ---------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------
def run_benchmark(recommender, judge_llm: ChatModel, cases: list[dict], pause_s: float = 0.0) -> dict:
    results = []
    for case in cases:
        recommender.reset("eval")
        row = {"id": case["id"], "category": case["category"], "query": case["query"]}
        t0 = time.perf_counter()
        try:
            rec = recommender.recommend(case["query"], session_id="eval")
            row.update({
                "intent": rec.intent.intent, "strategy": rec.strategy,
                "relaxed_filters": rec.relaxed_filters, "expanded_genres": rec.expanded_genres,
                "latency_s": round(time.perf_counter() - t0, 2), "timings": rec.timings,
                "songs": [{k: s[k] for k in ("track_name", "artists", "track_genre", "energy", "valence",
                                             "tempo", "danceability", "acousticness", "instrumentalness",
                                             "speechiness")} for s in rec.songs],
            })
            row["rules"] = rule_metrics(rec.songs, case["expected"])
            row["judge"] = judge(judge_llm, case["query"], case["expected"], rec.songs)
        except LLMError as exc:
            row["error"] = str(exc)
        results.append(row)
        status = row.get("error") or (
            f"rules={row['rules'].get('constraint_match', '-')} judge={row['judge']['score']}")
        print(f"  [{case['id']:<12}] {status}", flush=True)
        time.sleep(pause_s)
    return {"results": results, "summary": summarize_results(results)}


def summarize_results(results: list[dict]) -> dict:
    ok = [r for r in results if "error" not in r]
    def mean(values):
        values = [v for v in values if v is not None]
        return round(statistics.mean(values), 3) if values else None

    by_cat: dict[str, list[dict]] = {}
    for r in ok:
        by_cat.setdefault(r["category"], []).append(r)
    return {
        "n_cases": len(results),
        "n_ok": len(ok),
        "constraint_match": mean(r["rules"].get("constraint_match") for r in ok),
        "precision@5": mean(r["rules"].get("precision@5") for r in ok),
        "artist_diversity": mean(r["rules"].get("artist_diversity") for r in ok),
        "judge_score": mean(r["judge"]["score"] for r in ok),
        "latency_s_mean": mean(r["latency_s"] for r in ok),
        "latency_s_p50": round(statistics.median(r["latency_s"] for r in ok), 2) if ok else None,
        "by_category": {c: {"judge": mean(r["judge"]["score"] for r in rs),
                            "constraint_match": mean(r["rules"].get("constraint_match") for r in rs)}
                        for c, rs in by_cat.items()},
    }


# ---------------------------------------------------------------------------------------------
# summary table across result folders
# ---------------------------------------------------------------------------------------------
def _row_from_file(path: Path) -> dict | None:
    d = json.loads(path.read_text(encoding="utf-8"))
    if "statistics" in d:  # notebook (baseline_v1) format
        s = d["statistics"]
        cats = {k: v["avg_overall"] for k, v in s.get("category_stats", {}).items()}
        return {"model": d["model"], "judge": "self", "score": s["avg_overall_score"],
                "llm": s["avg_llm_score"], "rules": s["avg_traditional_score"],
                "latency": s["avg_recommend_time"], "mood": cats.get("mood_queries"),
                "activity": cats.get("activity_queries")}
    if "summary" in d:
        s = d["summary"]
        cats = s["by_category"]
        return {"model": d["model"], "judge": d["judge_model"], "score": None, "llm": s["judge_score"],
                "rules": s["constraint_match"], "latency": s["latency_s_mean"],
                "mood": (cats.get("mood") or {}).get("judge"),
                "activity": (cats.get("activity") or {}).get("judge")}
    return None


def summarize_dirs(dirs: list[str]) -> str:
    fmt = lambda v: "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = []
    for folder in dirs:
        rows = [r for p in sorted(Path(folder).glob("*.json")) if (r := _row_from_file(p))]
        rows.sort(key=lambda r: -(r["llm"] or 0))
        lines += [f"\n### {folder}\n",
                  "| Generator | Judge | Judge score | Rule score | Mood | Activity | Latency (s) |",
                  "|---|---|---|---|---|---|---|"]
        lines += [f"| {r['model']} | {r['judge']} | {fmt(r['llm'])} | {fmt(r['rules'])} | {fmt(r['mood'])} | "
                  f"{fmt(r['activity'])} | {fmt(r['latency'])} |" for r in rows]
    return "\n".join(lines)


def main() -> None:
    from .config import Settings
    from .runtime import build_recommender, load_retriever

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run")
    run.add_argument("--models", nargs="+", default=None)
    run.add_argument("--judge", default=None)
    run.add_argument("--out", default="results/v2")
    run.add_argument("--pause", type=float, default=1.0)
    summ = sub.add_parser("summarize")
    summ.add_argument("dirs", nargs="+")
    args = parser.parse_args()

    if args.cmd == "summarize":
        print(summarize_dirs(args.dirs))
        return

    settings = Settings.from_env()
    judge_model = args.judge or settings.judge_model
    retriever = load_retriever(settings)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for model in args.models or [settings.llm_model]:
        if model == judge_model:
            print(f"! warning: {model} is also the judge; scores will be biased")
        tracker = TokenTracker()
        recommender = build_recommender(settings, model=model, tracker=tracker, retriever=retriever)
        judge_llm = OpenRouterChat(judge_model, settings.openrouter_api_key, settings.llm_base_url, tracker)
        print(f"\n== generator {model} | judge {judge_model}")
        report = run_benchmark(recommender, judge_llm, load_cases(), args.pause)
        report.update({"model": model, "judge_model": judge_model,
                       "run_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "usage": tracker.summary()})
        path = out / f"{model.replace('/', '_')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
