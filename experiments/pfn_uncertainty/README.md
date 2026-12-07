# PFN uncertainty experiments (TabICL and TabPFN)

Shared framework for testing whether the uncertainty of TabICL and TabPFN splits into a
sensible aleatoric and epistemic part. Everyone runs the same code with the same settings;
each person only chooses their model and task.

## Setup

```bash
cd experiments/pfn_uncertainty
uv sync
```

This creates a separate environment with probly (from this repository), TabICL, TabPFN and
the dataset loaders. probly's own `pyproject.toml` / `uv.lock` are not touched.

TabPFN V3 weights are gated: accept the licence on the TabPFN website and set
`TABPFN_TOKEN` before the first run. The weights are released under a non-commercial licence.

## Run

```bash
uv run python scripts/run.py --model tabicl --task regression
```

| Person | Command |
|---|---|
| Zeynep | `--model tabicl --task regression` |
| Diana | `--model tabicl --task classification` |
| Anna | `--model tabpfn --task regression` |
| Sebastian | `--model tabpfn --task classification` |

This writes `results/<model>_<task>.csv` with phase 1 (single model) and phase 2 (bootstrap
ensemble) for both datasets, all four tests and seeds 0, 1, 2. The file is saved after every
split, so an interrupted run keeps its results.

Trial run (written to `results/<model>_<task>_trial.csv`, not committed):

```bash
uv run python scripts/run.py --model tabicl --task regression --datasets synthetic --seeds 0 --tests ood
```

Checks for the shared splits:

```bash
uv run python -m pytest
```

## What is fixed

All settings live in `src/pfn_uq/config.py` and must not be changed on a personal branch.

| File | Content |
|---|---|
| `config.py` | sizes, seeds, test levels, `n_estimators=1`, same `random_state` for all members, 10 members |
| `data.py` | regression: synthetic sin(x), wine (white = in-distribution, red = OOD); classification: two moons, covertype (class 7 = OOD) |
| `scenarios.py` | the four tests: noise, gap (40-60 % quantile of one feature), OOD, data size |
| `models.py` | creating the models and reading their full predictive distribution |
| `ensemble.py` | bootstrap ensemble and decomposition (variance for regression, entropy for classification) |
| `metrics.py` | AUROC, coverage (10 % / 90 % quantiles), Spearman correlation |
| `scripts/run.py` | loop over datasets, seeds and tests; phase 1 and 2 on the same data |

## Notes

- **TabPFN** runs with model version V3 (`CONFIG["tabpfn_version"]`). Mean and variance come from
  its full bar distribution, the same way as in `probly.integrations.tabpfn`.
- **Device:** all models run on CPU (`CONFIG["device"]`), so everyone uses the same hardware.
- **Decomposition** uses the same formulas as probly's `SecondOrderVarianceDecomposition` and
  `SecondOrderEntropyDecomposition`, computed directly from the members' predictions because
  probly's dispatch currently fails on the ensemble output.
- **Noise test baseline**: at noise level 0 the AUROC is not necessarily 0.5, because the two
  halves differ naturally. Compare every level with level 0.
