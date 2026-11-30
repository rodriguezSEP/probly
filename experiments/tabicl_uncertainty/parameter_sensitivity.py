# -*- coding: utf-8 -*-
"""Investigate the sensitivity of TabICL uncertainty estimates
to model and training-context parameters.
"""

results_df.groupby(
    "n_estimators"
)[["mean_aleatoric", "mean_epistemic"]].mean()

results_df.groupby(
    "temperature"
)[["mean_aleatoric", "mean_epistemic"]].mean()

results_df.groupby(
    "train_fraction"
)[["mean_aleatoric", "mean_epistemic"]].mean()

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# =====================================================
# CONFIG
# =====================================================

SEEDS = [42, 43, 44, 45, 46]

N_ESTIMATORS = [1, 3, 5, 10]
TEMPERATURES = [0.5, 0.9, 1.5]
AVERAGE_LOGITS_VALUES = [True, False]
TRAIN_FRACTIONS = [0.25, 0.50, 1.00]

# =====================================================
# UNCERTAINTY DECOMPOSITION
# =====================================================

def compute_uncertainties(member_probas):
    """
    member_probas shape:
    (n_members, n_samples, n_classes)
    """

    mean_proba = np.mean(member_probas, axis=0)

    predictive_entropy = -np.sum(
        mean_proba * np.log(mean_proba + 1e-12),
        axis=1,
    )

    expected_entropy = -np.mean(
        np.sum(
            member_probas * np.log(member_probas + 1e-12),
            axis=2,
        ),
        axis=0,
    )

    epistemic = predictive_entropy - expected_entropy
    aleatoric = expected_entropy

    return aleatoric, epistemic


# =====================================================
# RUN SINGLE EXPERIMENT
# =====================================================

def run_experiment(
    X_train,
    y_train,
    X_test,
    n_estimators,
    softmax_temperature,
    average_logits,
):
    member_probas = []

    for seed in SEEDS:

        model = TabICLClassifier(
            n_estimators=n_estimators,
            softmax_temperature=softmax_temperature,
            average_logits=average_logits,
            random_state=seed,
            device="cpu",
        )

        model.fit(X_train, y_train)

        member_probas.append(
            model.predict_proba(X_test)
        )

    member_probas = np.asarray(member_probas)

    aleatoric, epistemic = compute_uncertainties(
        member_probas
    )

    return {
        "mean_aleatoric": np.mean(aleatoric),
        "max_aleatoric": np.max(aleatoric),
        "mean_epistemic": np.mean(epistemic),
        "max_epistemic": np.max(epistemic),
    }


# =====================================================
# MAIN LOOP
# =====================================================

results = []

for train_fraction in TRAIN_FRACTIONS:

    print("\n" + "=" * 60)
    print(f"Training Fraction = {train_fraction}")
    print("=" * 60)

    if train_fraction < 1.0:

        X_sub, _, y_sub, _ = train_test_split(
            X_train,
            y_train,
            train_size=train_fraction,
            random_state=42,
            stratify=y_train,
        )

    else:
        X_sub = X_train
        y_sub = y_train

    for n_estimators in N_ESTIMATORS:

        for temperature in TEMPERATURES:

            for average_logits in AVERAGE_LOGITS_VALUES:

                print(
                    f"Running: "
                    f"n_estimators={n_estimators}, "
                    f"temp={temperature}, "
                    f"average_logits={average_logits}"
                )

                metrics = run_experiment(
                    X_sub,
                    y_sub,
                    X_test,
                    n_estimators=n_estimators,
                    softmax_temperature=temperature,
                    average_logits=average_logits,
                )

                results.append({
                    "train_fraction": train_fraction,
                    "n_estimators": n_estimators,
                    "temperature": temperature,
                    "average_logits": average_logits,
                    **metrics,
                })

# =====================================================
# RESULTS
# =====================================================

results_df = pd.DataFrame(results)

print("\n\nFINAL RESULTS")
print(results_df)

# =====================================================
# SORT BY EPISTEMIC
# =====================================================

print("\n\nTOP EPISTEMIC SETTINGS")
print(
    results_df.sort_values(
        "mean_epistemic",
        ascending=False,
    ).head(10)
)

# =====================================================
# SORT BY ALEATORIC
# =====================================================

print("\n\nTOP ALEATORIC SETTINGS")
print(
    results_df.sort_values(
        "mean_aleatoric",
        ascending=False,
    ).head(10)
)

member_probas = np.array(member_probas)

mean_proba = member_probas.mean(axis=0)

predictive_entropy = -np.sum(
    mean_proba * np.log(mean_proba + 1e-12),
    axis=1
)

expected_entropy = -np.mean(
    np.sum(
        member_probas * np.log(member_probas + 1e-12),
        axis=2
    ),
    axis=0
)

epistemic = predictive_entropy - expected_entropy
aleatoric = expected_entropy

print("Mean aleatoric :", aleatoric.mean())
print("Mean epistemic :", epistemic.mean())
print("Max aleatoric  :", aleatoric.max())
print("Max epistemic  :", epistemic.max())

seeds = [42, 43, 44, 45, 46]

tabicl_ensemble = [
    TabICLClassifier(
        n_estimators=5,
        device="cpu",
        random_state=seed,
    )
    for seed in seeds
]

for i, member in enumerate(tabicl_ensemble):
    print(f"Fitting member {i} with seed {seeds[i]}...")
    member.fit(X_train, y_train)

member_probas = []

for i, member in enumerate(tabicl_ensemble):
    proba = member.predict_proba(X_test)
    member_probas.append(proba)
    print(f"Member {i}: {proba.shape}")

for i in range(1, len(member_probas)):
    difference = np.abs(member_probas[0] - member_probas[i])

    print(
        f"Member 0 vs Member {i}: "
        f"mean abs difference = {difference.mean():.8f}, "
        f"max abs difference = {difference.max():.8f}"
    )

import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from tabicl import TabICLClassifier

!pip install tabicl probly
