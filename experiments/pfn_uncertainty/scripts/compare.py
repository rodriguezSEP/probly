"""Combine the four result CSVs and compare the models."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIGURES = RESULTS / "figures"
FILES = ["tabicl_regression", "tabpfn_regression", "tabicl_classification", "tabpfn_classification"]
METRICS = ["auroc_epistemic", "auroc_aleatoric", "auroc_total", "mean_epistemic", "mean_aleatoric", "corr_epi_alea"]

# one panel per task and dataset: (task, dataset, title)
PANELS = [
    ("regression", "synthetic", "Regression · synthetisch"),
    ("regression", "wine", "Regression · Wein"),
    ("classification", "synthetic", "Klassifikation · synthetisch"),
    ("classification", "covertype", "Klassifikation · Covertype"),
]
MODELS = {"tabicl": "TabICL", "tabpfn": "TabPFN"}
# one bar per uncertainty: (column, label, color, x offset)
BARS = [
    ("auroc_epistemic", "epistemisch", "#1f5fa8", -0.27),
    ("auroc_aleatoric", "aleatorisch", "#e07b17", 0.0),
]
KNN_BAR = ("auroc_knn", "kNN-Abstand (Referenz)", "#7d8a96", 0.27)

pd.set_option("display.width", 200)


def load() -> pd.DataFrame:
    """Read all four CSVs into one table and add the task column."""
    frames = []
    for name in FILES:
        df = pd.read_csv(RESULTS / f"{name}.csv")
        df["task"] = name.split("_")[1]
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Phase 2 only, mean over the three seeds."""
    p2 = df[df["phase"] == 2]
    keys = ["task", "dataset", "test", "level", "model"]
    return p2.groupby(keys, dropna=False)[METRICS].mean().reset_index()


def load_knn() -> pd.DataFrame:
    """Read the kNN reference from scripts/knn.py, mean over the three seeds."""
    knn = pd.read_csv(RESULTS / "knn.csv")
    keys = ["task", "dataset", "test", "level"]
    return knn.groupby(keys, dropna=False)["auroc_knn"].mean().reset_index()


def summarize_phases(df: pd.DataFrame) -> pd.DataFrame:
    """Both phases, total uncertainty only, mean over the three seeds and the noise levels."""
    keys = ["task", "dataset", "test", "model", "phase"]
    return df.groupby(keys)["auroc_total"].mean().reset_index()


def plot_gap_ood(s: pd.DataFrame, knn: pd.DataFrame, model: str) -> None:
    """Figure 1: AUROC of epistemic and aleatoric uncertainty for gap and OOD, with kNN as reference."""
    tests = ["gap", "ood"]
    width = 0.26
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    for ax, (task, dataset, title) in zip(axes, PANELS, strict=True):
        part = s[(s["task"] == task) & (s["dataset"] == dataset) & (s["model"] == model)]
        ref = knn[(knn["task"] == task) & (knn["dataset"] == dataset)]
        for column, label, color, offset in [*BARS, KNN_BAR]:
            source = ref if column == "auroc_knn" else part
            values = [source[source["test"] == t][column].iloc[0] for t in tests]
            x = [j + offset for j in range(len(tests))]
            bars = ax.bar(x, values, width, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="Zufall (0,5)", zorder=0)
        ax.set_xticks(range(len(tests)), labels=["Lücke", "OOD"])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("AUROC (Phase 2, Mittel über 3 Seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(f"{MODELS[model]}: Erkennen die Unsicherheiten Lücke und OOD?", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"1_gap_ood_{model}.png", dpi=200)
    plt.close(fig)


def plot_noise(s: pd.DataFrame, model: str) -> None:
    """Figure 2: AUROC over the noise levels (the noisy half should get higher aleatoric uncertainty)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    for ax, (task, dataset, title) in zip(axes, PANELS, strict=True):
        part = s[(s["task"] == task) & (s["dataset"] == dataset) & (s["model"] == model) & (s["test"] == "noise")]
        part = part.sort_values("level")
        levels = part["level"].tolist()
        x = range(len(levels))
        for column, label, color, _ in BARS:
            ax.plot(x, part[column], marker="o", color=color, linewidth=2, label=label)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="Zufall (0,5)")
        if task == "classification":
            names = [f"{level:.0%}" for level in levels]
            ax.set_xlabel("vertauschte Labels")
        else:
            names = [f"{level:g} σ" for level in levels]  # noqa: RUF001
            ax.set_xlabel("Rauschen (× Standardabweichung von y)")  # noqa: RUF001
        ax.set_xticks(x, labels=names)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("AUROC (Phase 2, Mittel über 3 Seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{MODELS[model]}: Steigt die Unsicherheit dort, wo Rauschen ist?", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"2_noise_{model}.png", dpi=200)
    plt.close(fig)


def plot_data_size(s: pd.DataFrame, model: str) -> None:
    """Figure 3: mean uncertainty over the training size, relative to 100 points."""
    lines = [("mean_epistemic", "epistemisch", "#1f5fa8"), ("mean_aleatoric", "aleatorisch", "#e07b17")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    for ax, (task, dataset, title) in zip(axes, PANELS, strict=True):
        part = s[(s["task"] == task) & (s["dataset"] == dataset) & (s["model"] == model) & (s["test"] == "data_size")]
        part = part.sort_values("level")
        sizes = part["level"].astype(int).tolist()
        x = range(len(sizes))
        for column, label, color in lines:
            relative = part[column] / part[column].iloc[0]
            ax.plot(x, relative, marker="o", color=color, linewidth=2, label=label)
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=1, label="Stand bei 100 Punkten")
        ax.set_xticks(x, labels=[str(n) for n in sizes])
        ax.set_xlabel("Trainingspunkte")
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.3)
    axes[0].set_ylabel("Mittlere Unsicherheit (100 Punkte = 1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{MODELS[model]}: Sinkt die Unsicherheit mit mehr Trainingsdaten?", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"3_data_size_{model}.png", dpi=200)
    plt.close(fig)


def plot_correlation(s: pd.DataFrame, model: str) -> None:
    """Figure 4: rank correlation between epistemic and aleatoric uncertainty (near 1 = not separated)."""
    tests = [("noise", "Rauschen"), ("gap", "Lücke"), ("ood", "OOD"), ("data_size", "Datenmenge")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    for ax, (task, dataset, title) in zip(axes, PANELS, strict=True):
        part = s[(s["task"] == task) & (s["dataset"] == dataset) & (s["model"] == model)]
        # noise and data size have four levels each: take their mean
        values = [part[part["test"] == t]["corr_epi_alea"].mean() for t, _ in tests]
        bars = ax.bar(range(len(tests)), values, 0.6, color="#5b4b8a")
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.axhline(1.0, color="grey", linestyle="--", linewidth=1, zorder=0)
        ax.set_xticks(range(len(tests)), labels=[name for _, name in tests])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("Spearman-Korrelation epistemisch–aleatorisch")  # noqa: RUF001
    fig.text(0.5, 0.02, "Nahe 1 heißt: Beide Unsicherheiten steigen gemeinsam, sie werden nicht getrennt.", ha="center")
    fig.suptitle(f"{MODELS[model]}: Trennt das Ensemble die beiden Unsicherheiten?", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"4_correlation_{model}.png", dpi=200)
    plt.close(fig)


def plot_phases(p: pd.DataFrame, model: str) -> None:
    """Figure 5: total uncertainty of one model (phase 1) against the ensemble (phase 2)."""
    tests = [("gap", "Lücke"), ("ood", "OOD"), ("noise", "Rauschen")]
    phases = [(1, "Phase 1: ein PFN", "#a7b0ba", -0.17), (2, "Phase 2: Ensemble aus 10", "#5b4b8a", 0.17)]
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), sharey=True)
    for ax, (task, dataset, title) in zip(axes, PANELS, strict=True):
        part = p[(p["task"] == task) & (p["dataset"] == dataset) & (p["model"] == model)]
        for phase, label, color, offset in phases:
            values = [part[(part["test"] == t) & (part["phase"] == phase)]["auroc_total"].iloc[0] for t, _ in tests]
            x = [j + offset for j in range(len(tests))]
            bars = ax.bar(x, values, 0.32, label=label, color=color)
            ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)
        ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="Zufall (0,5)", zorder=0)
        ax.set_xticks(range(len(tests)), labels=[name for _, name in tests])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.12)
    axes[0].set_ylabel("AUROC Gesamt-Unsicherheit (Mittel über 3 Seeds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle(f"{MODELS[model]}: Erkennt das Ensemble unsichere Bereiche besser als ein einzelnes PFN?", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"5_phases_{model}.png", dpi=200)
    plt.close(fig)


def main() -> None:
    df = load()
    s = summarize(df)
    p = summarize_phases(df)
    knn = load_knn()
    for model in MODELS:
        plot_gap_ood(s, knn, model)
        plot_noise(s, model)
        plot_data_size(s, model)
        plot_correlation(s, model)
        plot_phases(p, model)
    print(f"saved figures to {FIGURES}")


if __name__ == "__main__":
    main()
