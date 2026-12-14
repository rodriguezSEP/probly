"""kNN distance as a simple reference: run on exactly the same splits as run.py and write one CSV.

No model is fitted. The score of a row is its mean distance to the k nearest training rows,
after scaling every feature with the training data. Far from the training data = more uncertain.

Run:  uv run python scripts/knn.py
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd
from pfn_uq.config import CONFIG
from pfn_uq.data import DATASETS
from pfn_uq.metrics import auroc
from pfn_uq.scenarios import Split, all_splits
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:
    import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
K = 10
COLUMNS = ["model", "task", "dataset", "test", "level", "seed", "auroc_knn", "mean_knn"]


def knn_distance(split: Split) -> np.ndarray:
    """Mean distance of every evaluation row to its K nearest training rows (scaled features)."""
    scaler = StandardScaler().fit(split.x_train)
    neighbors = NearestNeighbors(n_neighbors=K).fit(scaler.transform(split.x_train))
    distances, _ = neighbors.kneighbors(scaler.transform(split.x_eval))
    return distances.mean(axis=1)


def main() -> None:
    rows = []
    for task, datasets in DATASETS.items():
        for name, make in datasets.items():
            for seed in CONFIG["seeds"]:
                ds = make(seed)
                for split in all_splits(ds, seed):
                    score = knn_distance(split)
                    rows.append(
                        {
                            "model": "knn",
                            "task": task,
                            "dataset": name,
                            "test": split.test,
                            "level": split.level,
                            "seed": seed,
                            "auroc_knn": auroc(score, split.is_positive),
                            "mean_knn": float(score.mean()),
                        }
                    )
                print(f"{task:14s} {name:10s} seed {seed} done")
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "knn.csv"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
