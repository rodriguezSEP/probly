# TabICL Uncertainty Experiments

This directory contains experiments investigating uncertainty
estimation and stability in TabICL.

## Experiments

### Parameter Sensitivity

`parameter_sensitivity.py`

Investigates how TabICL uncertainty estimates change with:

- Number of internal estimators
- Softmax temperature
- Logit averaging
- Training-context size

### Uncertainty Stability

`uncertainty_stability.py`

Investigates the sources and stability of TabICL uncertainty through:

- Random-seed diversity
- Ensemble size
- Training-context permutation
- Bootstrap training contexts
- Covariate shift

## Environment

The experiments use TabICL together with the probabilistic
uncertainty analysis developed for the probly project.

Install the experiment environment using:

```bash
cd experiments/tabicl_uncertainty
uv sync
```

## Running the Experiments

Run the parameter sensitivity experiment:

```bash
uv run python parameter_sensitivity.py
```

Run the uncertainty stability experiment:

```bash
uv run python uncertainty_stability.py
```
