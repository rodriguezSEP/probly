# Prompt for AI assistants

Give this prompt to the AI first. Fill in the first line.

```text
MY PART: model = [TabICL / TabPFN], task = [regression / classification]

## Project context
We are a student group (LMU SEP "Trustworthy ML with Python", group PFN-probly).
We integrate the prior-fitted networks TabICL and TabPFN into the uncertainty library
"probly" and test whether their uncertainty splits into aleatoric and epistemic parts.
Earlier tests: noise is detected, OOD hardly by epistemic uncertainty; epistemic rises
together with aleatoric. Our explanation: a PFN puts its lack of knowledge into its own
predictive variance, so all ensemble members become uncertain together instead of
disagreeing.

Four people run the same test grid, one model x task each. All results must be comparable.

## The shared framework (experiments/pfn_uncertainty)
Everything is already implemented. Do NOT rewrite it, do NOT change config.py.
- config.py: CONFIG (fixed settings) and RESULT_COLUMNS (CSV columns)
- data.py: the four datasets (load data only through DATASETS)
- scenarios.py: the four tests (noise, gap, ood, data_size) as Split objects
- models.py: make_model, predict_regression, predict_classification
- ensemble.py: fit_bootstrap_ensemble, regression_uncertainty, classification_uncertainty
- metrics.py: auroc, coverage, rank_correlation
- scripts/run.py: runs phase 1 + 2 for one model and task and writes results/<model>_<task>.csv

Run:  uv run python scripts/run.py --model <tabicl|tabpfn> --task <regression|classification>
Trial: add --datasets synthetic --seeds 0 --tests ood  (writes *_trial.csv, not committed)

## Fixed settings (from config.py)
1000 train / 1000 test / 1000 OOD, seeds 0, 1, 2, n_estimators = 1,
the same random_state for all ensemble members (diversity only from bootstrap),
10 bootstrap members, coverage from the 10 % and 90 % quantiles of the full distribution.

## Phases
Phase 1: one single model, total uncertainty only (regression: variance, classification: entropy).
Phase 2: bootstrap ensemble of copies of the same model.
         Regression: total = mean variance (aleatoric) + variance of means (epistemic).
         Classification: entropy of the mean = mean entropy (aleatoric) + mutual information (epistemic).

## Rules
- Only use the shared functions. If something is missing or seems wrong, tell me instead of
  writing your own version.
- Never let test, gap or OOD rows leak into the training data (scenarios.py guarantees this).
- Work only on your own branch exp/<model>-<task>. Never commit to main or experiments.
- Commit only your result CSV. Commit messages in English.
- Report negative results honestly.

## Before you give me results, check and report
1. uv run python -m pytest passes.
2. The CSV has 2 rows (phase 1 and 2) per dataset, seed, test and level.
3. Noise test: aleatoric AUROC rises from level 0 to the higher levels
   (level 0 is the baseline, it is NOT necessarily 0.5).
4. The same command gives the same numbers twice.
5. List every place where you deviated from this prompt, and why.
```
