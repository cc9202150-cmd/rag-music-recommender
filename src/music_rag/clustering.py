"""Hierarchical (Ward) clustering of the 114 genres by their mean audio features.

The resulting 5-level hierarchy (5/10/20/35/50 clusters) is used by the recommender to
broaden a genre query to acoustically similar sibling genres when one genre alone does
not yield enough distinct tracks.

Usage:
    python -m music_rag.clustering --csv data/dataset.csv --out data/genre_hierarchy.csv [--plots docs/img]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .features import CLUSTER_FEATURES

LEVELS = {"L1": 5, "L2": 10, "L3": 20, "L4": 35, "L5": 50}


@dataclass
class ClusteringResult:
    genre_features: pd.DataFrame  # index = genre, columns = features (+ L1..L5)
    linkage_matrix: np.ndarray
    scaled: np.ndarray
    levels: dict[str, int]

    @property
    def hierarchy(self) -> pd.DataFrame:
        return self.genre_features[list(self.levels)]


def cluster_genres(df: pd.DataFrame, levels: dict[str, int] = LEVELS) -> ClusteringResult:
    genre_features = df.groupby("track_genre")[CLUSTER_FEATURES].mean()
    scaled = StandardScaler().fit_transform(genre_features)
    Z = linkage(scaled, method="ward")
    for level, k in levels.items():
        genre_features[level] = fcluster(Z, t=k, criterion="maxclust")
    return ClusteringResult(genre_features, Z, scaled, dict(levels))


def evaluate_clustering(result: ClusteringResult) -> dict:
    """Cophenetic correlation plus silhouette / Calinski-Harabasz / Davies-Bouldin per level."""
    coph, _ = cophenet(result.linkage_matrix, pdist(result.scaled))
    levels = {}
    for level in result.levels:
        labels = result.genre_features[level].to_numpy()
        levels[level] = {
            "n_clusters": int(len(set(labels))),
            "silhouette": round(float(silhouette_score(result.scaled, labels)), 4),
            "calinski_harabasz": round(float(calinski_harabasz_score(result.scaled, labels)), 2),
            "davies_bouldin": round(float(davies_bouldin_score(result.scaled, labels)), 4),
        }
    return {"cophenetic_correlation": round(float(coph), 4), "levels": levels}


class GenreHierarchy:
    """Lookup of acoustically similar genres from the saved hierarchy CSV."""

    def __init__(self, hierarchy: pd.DataFrame):
        self.table = hierarchy

    @classmethod
    def load(cls, path: str | Path) -> GenreHierarchy | None:
        path = Path(path)
        if not path.exists():
            return None
        return cls(pd.read_csv(path, index_col=0))

    def siblings(self, genre: str, level: str = "L3") -> list[str]:
        """Other genres in the same cluster at `level`, closest first.

        Closeness = how many finer levels (below `level`) the two genres still share, so a genre
        in the same L5 micro-cluster ranks before one that only shares the L3 cluster.
        """
        if genre not in self.table.index:
            return []
        row = self.table.loc[genre]
        same = self.table[self.table[level] == row[level]].drop(index=genre)
        finer = list(self.table.columns[list(self.table.columns).index(level) + 1:])
        shared = (same[finer] == row[finer]).sum(axis=1) if finer else pd.Series(0, index=same.index)
        return shared.sort_values(ascending=False, kind="stable").index.tolist()


def save_plots(result: ClusteringResult, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import dendrogram

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(26, 10))
    dendrogram(result.linkage_matrix, labels=result.genre_features.index.tolist(),
               leaf_rotation=90, leaf_font_size=7, color_threshold=8, ax=ax)
    ax.set_title("Ward hierarchical clustering of 114 Spotify genres (9 mean audio features)")
    ax.set_ylabel("Ward distance")
    fig.tight_layout()
    fig.savefig(out_dir / "dendrogram.png", dpi=150)
    plt.close(fig)


def main() -> None:
    from .config import Settings

    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=str(settings.data_path))
    parser.add_argument("--out", default=str(settings.hierarchy_path))
    parser.add_argument("--plots", default=None, help="directory for the dendrogram PNG")
    args = parser.parse_args()

    result = cluster_genres(pd.read_csv(args.csv))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.hierarchy.sort_values(list(result.levels)).to_csv(args.out)
    metrics = evaluate_clustering(result)
    print(f"Saved hierarchy for {len(result.genre_features)} genres -> {args.out}")
    print(f"Cophenetic correlation: {metrics['cophenetic_correlation']}")
    for level, m in metrics["levels"].items():
        print(f"  {level} ({m['n_clusters']:>2} clusters): silhouette={m['silhouette']:.3f} "
              f"CH={m['calinski_harabasz']:.1f} DB={m['davies_bouldin']:.3f}")
    if args.plots:
        save_plots(result, Path(args.plots))


if __name__ == "__main__":
    main()
