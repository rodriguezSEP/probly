# -*- coding: utf-8 -*-
"""
Investigate the stability and sources of TabICL uncertainty.

# TabICL Uncertainty Stability Tests

This notebook investigates the sources and stability of aleatoric and
epistemic uncertainty in TabICL using an ensemble of independently
seeded TabICL models.

The experiments focus on:

1. Random-seed diversity
2. Ensemble size
3. Training-context permutation
4. Bootstrap training contexts
5. Covariate shift in the test data

The objective is to understand how changes in the predictive ensemble
and its context affect the resulting uncertainty decomposition.
"""

# Commented out IPython magic to ensure Python compatibility.
# ==========================================================================
# Install required package
# ==========================================================================

# %pip install -q tabicl

# ==========================================================================
# Import Required Libraries
#
# NumPy     : Numerical operations and array handling
# Pandas    : Data manipulation and tabular reporting
# Scikit-learn:
#   - make_classification : Generate a synthetic classification dataset
#   - train_test_split    : Create train/test splits
# TabICL:
#   - TabICLClassifier    : TabICL model used for uncertainty experiments
# ==========================================================================

import numpy as np
import pandas as pd

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from tabicl import TabICLClassifier

# Random seed used for generating the synthetic dataset and
# transformations that are not part of the TabICL ensemble itself.

DATASET_RANDOM_STATE = 42

# Random seeds used to create independent TabICL ensemble members.
ENSEMBLE_SEEDS = [42, 43, 44, 45, 46]

# Number of internal TabICL estimators.
# A small value is deliberately used to keep the experiments manageable.
TABICL_N_ESTIMATORS = 5

# TabICL configuration kept fixed throughout the notebook.
SOFTMAX_TEMPERATURE = 0.9
AVERAGE_LOGITS = True

# Device used for the experiments.
DEVICE = "cpu"

# Generate a three-class synthetic classification problem.
# The same dataset will be used throughout the notebook so that
# individual experiments differ only in the factor being investigated.

X, y = make_classification(
    n_samples=300,
    n_features=10,
    n_informative=5,
    n_redundant=0,
    n_classes=3,
    random_state=DATASET_RANDOM_STATE,
)

# Keep the test set fixed across all experiments.
# This allows uncertainty values to be compared under controlled conditions.

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=DATASET_RANDOM_STATE,
    stratify=y,
)

print("Dataset configuration")
print("-" * 40)
print(f"Total samples      : {len(X)}")
print(f"Training samples   : {len(X_train)}")
print(f"Test samples       : {len(X_test)}")
print(f"Number of features : {X.shape[1]}")
print(f"Number of classes  : {len(np.unique(y))}")

def compute_uncertainties(member_probabilities):
    """
    Compute predictive, aleatoric, and epistemic uncertainty
    from ensemble probability predictions.

    Parameters
    ----------
    member_probabilities : np.ndarray
        Array with shape:
        (n_members, n_samples, n_classes)

    Returns
    -------
    dict
        Dictionary containing per-sample uncertainty values.
    """

    # Average predictive distribution across all ensemble members.
    mean_probability = np.mean(member_probabilities, axis=0)

    # Total predictive uncertainty measured using the entropy
    # of the ensemble-averaged probability distribution.
    predictive_entropy = -np.sum(
        mean_probability * np.log(mean_probability + 1e-12),
        axis=1,
    )

    # Average entropy of individual ensemble member predictions.
    expected_entropy = -np.mean(
        np.sum(
            member_probabilities
            * np.log(member_probabilities + 1e-12),
            axis=2,
        ),
        axis=0,
    )

    # Aleatoric uncertainty is estimated by the expected
    # predictive entropy across ensemble members.
    aleatoric_uncertainty = expected_entropy

    # Epistemic uncertainty is estimated as the disagreement
    # between the ensemble members, represented by the difference
    # between predictive entropy and expected entropy.
    epistemic_uncertainty = (
        predictive_entropy - expected_entropy
    )

    return {
        "predictive": predictive_entropy,
        "aleatoric": aleatoric_uncertainty,
        "epistemic": epistemic_uncertainty,
    }

def summarize_uncertainty(uncertainties):
    """
    Summarize per-sample uncertainty values.

    Returns
    -------
    pd.DataFrame
        Mean and maximum uncertainty for each component.
    """

    return pd.DataFrame({
        "uncertainty": [
            "Aleatoric",
            "Epistemic",
            "Predictive",
        ],
        "mean": [
            np.mean(uncertainties["aleatoric"]),
            np.mean(uncertainties["epistemic"]),
            np.mean(uncertainties["predictive"]),
        ],
        "maximum": [
            np.max(uncertainties["aleatoric"]),
            np.max(uncertainties["epistemic"]),
            np.max(uncertainties["predictive"]),
        ],
    })

def fit_tabicl_ensemble(
    X_context,
    y_context,
    X_test,
    seeds,
    n_estimators=TABICL_N_ESTIMATORS,
):
    """
    Fit independently seeded TabICL models and obtain their
    predictive probability distributions.

    Each ensemble member uses the same training context and
    configuration but a different random seed.
    """

    member_probabilities = []

    print(
        f"Fitting {len(seeds)} TabICL ensemble members "
        f"with {n_estimators} internal estimators..."
    )

    for member_index, seed in enumerate(seeds, start=1):

        print(
            f"  Member {member_index}/{len(seeds)} "
            f"(random_state={seed})"
        )

        model = TabICLClassifier(
            n_estimators=n_estimators,
            softmax_temperature=SOFTMAX_TEMPERATURE,
            average_logits=AVERAGE_LOGITS,
            random_state=seed,
            device=DEVICE,
        )

        model.fit(X_context, y_context)

        probabilities = model.predict_proba(X_test)
        member_probabilities.append(probabilities)

    return np.asarray(member_probabilities)

# Fit the reference five-member ensemble.

baseline_member_probabilities = fit_tabicl_ensemble(
    X_train,
    y_train,
    X_test,
    ENSEMBLE_SEEDS,
)

print()
print("Predictive distribution shape:")
print(baseline_member_probabilities.shape)

# Compare each ensemble member against the first member.

print("\nPairwise predictive differences")
print("-" * 60)

for member_index in range(1, len(baseline_member_probabilities)):

    difference = np.abs(
        baseline_member_probabilities[0]
        - baseline_member_probabilities[member_index]
    )

    print(
        f"Member 1 vs Member {member_index + 1}: "
        f"mean absolute difference = {difference.mean():.8f}, "
        f"maximum absolute difference = {difference.max():.8f}"
    )

"""## Experiment 1 — Random-Seed Diversity

Five TabICL models are fitted using identical training data and
identical model settings, while varying only the random seed.

This experiment establishes whether random initialization/stochasticity
within TabICL produces meaningful disagreement between predictive
distributions.
"""

baseline_uncertainties = compute_uncertainties(
    baseline_member_probabilities
)

baseline_summary = summarize_uncertainty(
    baseline_uncertainties
)

print("Baseline uncertainty")
print("-" * 40)
display(baseline_summary)

"""## Experiment 2 — Ensemble Size

The internal TabICL configuration is kept fixed.

Only the number of independently seeded ensemble members is changed:

- 2 members
- 5 members
- 10 members
- 20 members

The purpose is to determine how the estimated epistemic uncertainty
changes as the number of ensemble members increases.
"""

ensemble_sizes = [2, 5, 10, 20]

ensemble_size_results = []

for ensemble_size in ensemble_sizes:

    print("\n" + "=" * 60)
    print(f"Ensemble size: {ensemble_size}")
    print("=" * 60)

    seeds = list(range(42, 42 + ensemble_size))

    member_probabilities = fit_tabicl_ensemble(
        X_train,
        y_train,
        X_test,
        seeds,
    )

    uncertainties = compute_uncertainties(
        member_probabilities
    )

    ensemble_size_results.append({
        "ensemble_size": ensemble_size,
        "mean_aleatoric": np.mean(
            uncertainties["aleatoric"]
        ),
        "mean_epistemic": np.mean(
            uncertainties["epistemic"]
        ),
        "max_aleatoric": np.max(
            uncertainties["aleatoric"]
        ),
        "max_epistemic": np.max(
            uncertainties["epistemic"]
        ),
    })

ensemble_size_results = pd.DataFrame(
    ensemble_size_results
)

print("\nEnsemble-size results")
display(ensemble_size_results)

"""## Experiment 3 — Training-Context Permutation

The training dataset is unchanged in terms of observations and labels.
Only the order of the examples presented as the TabICL context is changed.

Three different context permutations are evaluated.

This tests whether the predictive uncertainty is sensitive to the
ordering of the context examples.
"""

context_permutation_results = []

for permutation_seed in [101, 202, 303]:

    permutation = np.random.default_rng(
        permutation_seed
    ).permutation(len(X_train))

    X_permuted = X_train[permutation]
    y_permuted = y_train[permutation]

    print("\n" + "=" * 60)
    print(
        f"Context permutation seed: {permutation_seed}"
    )
    print("=" * 60)

    member_probabilities = fit_tabicl_ensemble(
        X_permuted,
        y_permuted,
        X_test,
        ENSEMBLE_SEEDS,
    )

    uncertainties = compute_uncertainties(
        member_probabilities
    )

    context_permutation_results.append({
        "permutation_seed": permutation_seed,
        "mean_aleatoric": np.mean(
            uncertainties["aleatoric"]
        ),
        "mean_epistemic": np.mean(
            uncertainties["epistemic"]
        ),
        "max_aleatoric": np.max(
            uncertainties["aleatoric"]
        ),
        "max_epistemic": np.max(
            uncertainties["epistemic"]
        ),
    })

context_permutation_results = pd.DataFrame(
    context_permutation_results
)

print("\nContext-permutation results")
display(context_permutation_results)

"""## Experiment 4 — Bootstrap Training Contexts

Each ensemble member receives a bootstrap sample of the training set.

The bootstrap sample contains the same number of training observations
as the original training set, but observations are sampled with
replacement.

This introduces variation in the context supplied to each TabICL
predictor and provides a second source of ensemble diversity in addition
to the random seed.
"""

bootstrap_results = []

for bootstrap_seed in ENSEMBLE_SEEDS:

    rng = np.random.default_rng(bootstrap_seed)

    bootstrap_indices = rng.choice(
        len(X_train),
        size=len(X_train),
        replace=True,
    )

    X_bootstrap = X_train[bootstrap_indices]
    y_bootstrap = y_train[bootstrap_indices]

    print(
        f"Fitting bootstrap ensemble member "
        f"with seed {bootstrap_seed}..."
    )

    model = TabICLClassifier(
        n_estimators=TABICL_N_ESTIMATORS,
        softmax_temperature=SOFTMAX_TEMPERATURE,
        average_logits=AVERAGE_LOGITS,
        random_state=bootstrap_seed,
        device=DEVICE,
    )

    model.fit(X_bootstrap, y_bootstrap)

    probabilities = model.predict_proba(X_test)

    bootstrap_results.append(probabilities)

bootstrap_member_probabilities = np.asarray(
    bootstrap_results
)

bootstrap_uncertainties = compute_uncertainties(
    bootstrap_member_probabilities
)

bootstrap_summary = summarize_uncertainty(
    bootstrap_uncertainties
)

print("\nBootstrap-context uncertainty")
display(bootstrap_summary)

"""## Experiment 5 — Covariate Shift

The TabICL models are trained on the original training distribution.

The test features are progressively shifted away from the training
distribution by adding a constant offset to one feature.

The models are not retrained.

The purpose is to investigate how the uncertainty estimates respond
as the test observations are progressively shifted away from the
training distribution.
"""

# Define increasing levels of feature shift.

SHIFT_LEVELS = [0.0, 0.5, 1.0, 2.0]

covariate_shift_results = []

for shift in SHIFT_LEVELS:

    # Modify only the first feature of the test set.
    X_shifted = X_test.copy()
    X_shifted[:, 0] += shift

    print("\n" + "=" * 60)
    print(f"Test feature shift: {shift}")
    print("=" * 60)

    member_probabilities = fit_tabicl_ensemble(
        X_train,
        y_train,
        X_shifted,
        ENSEMBLE_SEEDS,
    )

    uncertainties = compute_uncertainties(
        member_probabilities
    )

    covariate_shift_results.append({
        "feature_shift": shift,
        "mean_aleatoric": np.mean(
            uncertainties["aleatoric"]
        ),
        "mean_epistemic": np.mean(
            uncertainties["epistemic"]
        ),
        "max_aleatoric": np.max(
            uncertainties["aleatoric"]
        ),
        "max_epistemic": np.max(
            uncertainties["epistemic"]
        ),
    })

covariate_shift_results = pd.DataFrame(
    covariate_shift_results
)

print("\nCovariate-shift results")
display(covariate_shift_results)

"""## Combined Results

The following table summarizes the main results from the controlled
experiments. The random-seed diversity experiment is treated as the
baseline reference.
"""

# Build a compact summary of the main uncertainty results.

summary_rows = []

# Add ensemble-size results.
for _, row in ensemble_size_results.iterrows():
    summary_rows.append({
        "experiment": "Ensemble size",
        "setting": row["ensemble_size"],
        "mean_aleatoric": row["mean_aleatoric"],
        "mean_epistemic": row["mean_epistemic"],
        "max_aleatoric": row["max_aleatoric"],
        "max_epistemic": row["max_epistemic"],
    })

# Add context-permutation results.
for _, row in context_permutation_results.iterrows():
    summary_rows.append({
        "experiment": "Context permutation",
        "setting": row["permutation_seed"],
        "mean_aleatoric": row["mean_aleatoric"],
        "mean_epistemic": row["mean_epistemic"],
        "max_aleatoric": row["max_aleatoric"],
        "max_epistemic": row["max_epistemic"],
    })

# Extract the relevant values from the bootstrap summary.
summary_rows.append({
    "experiment": "Bootstrap training contexts",
    "setting": "All members",
    "mean_aleatoric": bootstrap_summary.loc[
        bootstrap_summary["uncertainty"] == "Aleatoric", "mean"
    ].iloc[0],
    "mean_epistemic": bootstrap_summary.loc[
        bootstrap_summary["uncertainty"] == "Epistemic", "mean"
    ].iloc[0],
    "max_aleatoric": bootstrap_summary.loc[
        bootstrap_summary["uncertainty"] == "Aleatoric", "maximum"
    ].iloc[0],
    "max_epistemic": bootstrap_summary.loc[
        bootstrap_summary["uncertainty"] == "Epistemic", "maximum"
    ].iloc[0],
})

# Add covariate-shift results.
for _, row in covariate_shift_results.iterrows():
    summary_rows.append({
        "experiment": "Covariate shift",
        "setting": row["feature_shift"],
        "mean_aleatoric": row["mean_aleatoric"],
        "mean_epistemic": row["mean_epistemic"],
        "max_aleatoric": row["max_aleatoric"],
        "max_epistemic": row["max_epistemic"],
    })

summary_results = pd.DataFrame(summary_rows)

print("Combined experiment summary")

display(summary_results)

"""## Final Observations

- **Random seed:** Different random seeds produced slightly different predictions, giving a small amount of epistemic uncertainty.

- **Ensemble size:** Increasing the ensemble size from 2 to 20 changed the results only slightly. The epistemic uncertainty increased from 2 to 5 members and then remained relatively stable.

- **Context permutation:** Changing the order of the training data produced identical uncertainty values for all three permutations. This suggests that the results are stable to the ordering of the training context in this experiment.

- **Bootstrap training contexts:** Bootstrap sampling produced a much larger epistemic uncertainty (0.0535) compared with the standard ensemble (0.0012). It also increased the aleatoric uncertainty from about 0.41 to 0.61. This suggests that changing the training context through resampling has a much stronger effect on the ensemble predictions than simply changing the random seed.

- **Covariate shift:** Shifting one test feature gradually increased the mean aleatoric uncertainty from 0.4110 to 0.4177. The change in epistemic uncertainty was small, increasing from 0.00119 to 0.00128. This experiment therefore shows only a small uncertainty response to the synthetic feature shift.

### Overall

The results suggest that **bootstrap changes to the training context have the strongest effect on uncertainty**, while changing the random seed, ensemble size, or training-data order has a much smaller effect. The covariate-shift experiment produced only a small change in uncertainty under the tested conditions.
"""
