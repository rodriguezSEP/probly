"""Fixed settings shared by everyone. Never change them on a personal branch."""

from __future__ import annotations

from types import MappingProxyType

CONFIG = MappingProxyType(
    {
        # data sizes
        "n_train": 1000,
        "n_test": 1000,
        "n_ood": 1000,
        "seeds": (0, 1, 2),
        # test levels
        "noise_levels_reg": (0.0, 0.1, 0.3, 0.5),  # times std(y)
        "noise_levels_clf": (0.0, 0.1, 0.2, 0.3),  # share of flipped labels
        "gap_quantiles": (0.4, 0.6),
        "train_sizes": (100, 250, 500, 1000),
        # models
        "n_estimators": 1,  # no internal ensembling in TabICL / TabPFN
        "member_random_state": 0,  # same for all ensemble members
        "tabpfn_version": "V3",
        "device": "cpu",  # same hardware for everyone (a Mac would otherwise use MPS)
        # phase 2: bootstrap ensemble
        "n_members": 10,
        "bootstrap_frac": 1.0,  # each member draws n_train rows with replacement
        # metrics
        "coverage_quantiles": (0.1, 0.9),
    }
)

RESULT_COLUMNS = (
    "model",
    "dataset",
    "test",
    "level",
    "seed",
    "phase",
    "auroc_epistemic",
    "auroc_aleatoric",
    "auroc_total",
    "mean_epistemic",
    "mean_aleatoric",
    "mean_total",
    "coverage",
    "corr_epi_alea",
)
