"""Run phase 1 and phase 2 for one model and task and write one CSV.

Full run:   uv run python scripts/run.py --model tabicl --task regression
Trial run:  uv run python scripts/run.py --model tabicl --task regression --datasets synthetic --seeds 0 --tests ood
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import entropy

from pfn_uq.config import CONFIG, RESULT_COLUMNS
from pfn_uq.data import DATASETS, Dataset
from pfn_uq.ensemble import classification_uncertainty, fit_bootstrap_ensemble, regression_uncertainty
from pfn_uq.metrics import auroc, coverage, rank_correlation
from pfn_uq.models import MODELS, make_model, predict_classification, predict_regression
from pfn_uq.scenarios import Split, all_splits

RESULTS = Path(__file__).resolve().parents[1] / "results"
NAN = float("nan")


def phase_1(model: str, task: str, split: Split, classes: np.ndarray) -> tuple[dict, float]:
    """Single model, total uncertainty only."""
    fitted = make_model(model, task).fit(split.x_train, split.y_train)
    if task == "regression":
        p = predict_regression(model, fitted, split.x_eval)
        return {"total": p["var"]}, coverage(split.y_eval, p["q_low"], p["q_high"])
    probs = predict_classification(fitted, split.x_eval, classes)
    return {"total": entropy(probs, axis=1)}, NAN


def phase_2(model: str, task: str, split: Split, classes: np.ndarray, seed: int) -> tuple[dict, float]:
    """Bootstrap ensemble, total / aleatoric / epistemic uncertainty."""
    members = fit_bootstrap_ensemble(model, task, split.x_train, split.y_train, seed)
    if task == "regression":
        u = regression_uncertainty(model, members, split.x_eval)
        return u, coverage(split.y_eval, u["q_low"], u["q_high"])
    return classification_uncertainty(members, split.x_eval, classes), NAN


def make_row(model: str, ds: Dataset, split: Split, seed: int, phase: int, u: dict, cov: float) -> dict:
    """One CSV row; values that do not exist in a phase are NaN."""
    positive = split.is_positive
    row = {"model": model, "dataset": ds.name, "test": split.test, "level": split.level, "seed": seed, "phase": phase}
    for kind in ("epistemic", "aleatoric", "total"):
        values = u.get(kind)
        row[f"auroc_{kind}"] = NAN if values is None else auroc(values, positive)
        row[f"mean_{kind}"] = NAN if values is None else float(np.mean(values))
    row["coverage"] = cov
    has_both = "epistemic" in u and "aleatoric" in u
    row["corr_epi_alea"] = rank_correlation(u["epistemic"], u["aleatoric"]) if has_both else NAN
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--task", required=True, choices=list(DATASETS))
    parser.add_argument("--datasets", nargs="*", help="trial run: only these datasets")
    parser.add_argument("--seeds", nargs="*", type=int, help="trial run: only these seeds")
    parser.add_argument("--tests", nargs="*", help="trial run: only these tests (noise, gap, ood, data_size)")
    args = parser.parse_args()

    trial = bool(args.datasets or args.seeds or args.tests)
    suffix = "_trial" if trial else ""
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"{args.model}_{args.task}{suffix}.csv"
    rows: list[dict] = []

    for name, make in DATASETS[args.task].items():
        if args.datasets and name not in args.datasets:
            continue
        for seed in args.seeds or CONFIG["seeds"]:
            ds = make(seed)
            classes = np.unique(ds.y) if args.task == "classification" else np.array([])
            for split in all_splits(ds, seed):
                if args.tests and split.test not in args.tests:
                    continue
                start = time.perf_counter()
                u1, cov1 = phase_1(args.model, args.task, split, classes)
                u2, cov2 = phase_2(args.model, args.task, split, classes, seed)
                rows.append(make_row(args.model, ds, split, seed, 1, u1, cov1))
                rows.append(make_row(args.model, ds, split, seed, 2, u2, cov2))
                pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(out, index=False)
                took = time.perf_counter() - start
                print(f"{name:10s} seed {seed} {split.test:9s} level {split.level:<6} done in {took:5.1f}s")

    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
