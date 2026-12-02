"""Build the ChromaDB vector store from the Spotify Tracks CSV.

Collections (one row per track, ids shared across collections):
  artist    - embedding of the artist string               (cosine)
  track     - embedding of the track title                 (cosine)
  combined  - embedding of "ARTIST: .. TRACK: .. GENRE: .." (cosine)
  numeric   - 10-d scaled audio-feature vector             (L2)

Changes vs. the notebook: the per-track `genre` text collection was dropped (114k embeddings
of only 114 distinct strings); genre is now an exact metadata filter. The numeric collection
uses L2 instead of cosine, because cosine on non-negative feature vectors mostly compares
proportions and ignores magnitude (a quiet and a loud track can look identical).

Usage:
    python -m music_rag.index --csv data/dataset.csv --out data/chroma_db [--limit 5000]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from .config import Settings
from .features import METADATA_COLUMNS, numeric_vector

EmbedFn = Callable[[Sequence[str]], list[list[float]]]

TEXT_COLLECTIONS = ("artist", "track", "combined")
GENRES_FILE = "genres.json"
COLLECTION_SPACES = {"artist": "cosine", "track": "cosine", "combined": "cosine", "numeric": "l2"}


def load_tracks(csv_path: str | Path, limit: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    df = df.dropna(subset=["track_name", "artists"]).reset_index(drop=True)
    for col in ("artists", "track_name", "album_name", "track_genre"):
        df[col] = df[col].fillna("").astype(str)
    if limit:
        # stratified sample so every genre is still represented
        df = (df.groupby("track_genre", group_keys=False)
                .apply(lambda g: g.head(max(1, limit // df["track_genre"].nunique())))
                .reset_index(drop=True))
    return df


def sentence_transformer_embedder(model_name: str) -> EmbedFn:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    return lambda texts: model.encode(list(texts), batch_size=256, show_progress_bar=False).tolist()


def get_collections(client, create: bool = False) -> dict:
    if create:
        return {name: client.get_or_create_collection(name=name, metadata={"hnsw:space": space})
                for name, space in COLLECTION_SPACES.items()}
    return {name: client.get_collection(name=name) for name in COLLECTION_SPACES}


def build_index(df: pd.DataFrame, client, embed: EmbedFn, batch_size: int = 1000, verbose: bool = True) -> dict:
    """Embed every track and upsert it into the four collections."""
    collections = get_collections(client, create=True)
    start = time.perf_counter()
    for i in range(0, len(df), batch_size):
        batch = df.iloc[i:i + batch_size]
        ids = [str(idx) for idx in batch.index]
        texts = {
            "artist": batch["artists"].tolist(),
            "track": batch["track_name"].tolist(),
            "combined": [f"ARTIST: {a} TRACK: {t} GENRE: {g}"
                         for a, t, g in zip(batch["artists"], batch["track_name"], batch["track_genre"], strict=False)],
        }
        metadatas = batch[METADATA_COLUMNS].to_dict("records")
        for name in TEXT_COLLECTIONS:
            collections[name].upsert(ids=ids, embeddings=embed(texts[name]),
                                     metadatas=metadatas, documents=texts[name])
        collections["numeric"].upsert(ids=ids, embeddings=[numeric_vector(m) for m in metadatas],
                                      metadatas=metadatas)
        if verbose:
            done = min(i + batch_size, len(df))
            print(f"  {done:>7,}/{len(df):,} tracks  ({time.perf_counter() - start:,.0f}s)", flush=True)
    return collections


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=str(settings.data_path))
    parser.add_argument("--out", default=str(settings.chroma_path))
    parser.add_argument("--limit", type=int, default=None, help="stratified sample size for a quick build")
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    import chromadb

    df = load_tracks(args.csv, args.limit)
    print(f"Indexing {len(df):,} tracks, {df['track_genre'].nunique()} genres -> {args.out}")
    client = chromadb.PersistentClient(path=args.out)
    build_index(df, client, sentence_transformer_embedder(settings.embed_model), args.batch_size)
    write_genre_list(df, args.out)
    print("Done.")


def write_genre_list(df: pd.DataFrame, index_dir: str | Path) -> None:
    """Persist the distinct genre names next to the index (used for genre-name resolution)."""
    import json

    path = Path(index_dir) / GENRES_FILE
    path.write_text(json.dumps(sorted(df["track_genre"].unique().tolist()), ensure_ascii=False), encoding="utf-8")


def read_genre_list(index_dir: str | Path) -> list[str]:
    import json

    return json.loads((Path(index_dir) / GENRES_FILE).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
