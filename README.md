# Simula AD Ranker

The primary evaluation is chronological: fit before 2014-10-27 12:00 UTC, select calibration on the following 24 hours, then evaluate once from 2014-10-28 12:00 UTC onward. The model excludes `session_msg_count` and `num_interactions`; those fields occur only in a diagnostic ablation because their online/point-in-time availability is uncertain (when were they captured?).

## Environment setup

Install [Miniconda](https://docs.conda.io/projects/miniconda/en/latest/) or Anaconda first, then open PowerShell in the repository root. Confirm Conda is available:

```powershell
conda --version
```

Create a clean environment named `simula` with Python 3.14 and activate it:

```powershell
conda create --name simula python=3.14 -y
conda activate simula
```

Upgrade `pip`, then download and install the pinned packages from `requirements.txt` into the active environment:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The installation includes CatBoost, pandas, NumPy, scikit-learn, SciPy, PyArrow, Joblib, and Matplotlib. Verify that the environment and main dependencies load correctly:

```powershell
python --version
python -c "import catboost, pandas, pyarrow, sklearn; print('Environment ready')"
```

You only need to create and install the environment once. In later terminals, run `conda activate simula` before working in the project. The commands below use `conda run -n simula` explicitly, so they also work without activating the environment first.

## Run the pipeline

Run from the repository root:

```powershell
conda run -n simula python scripts/01_prepare_data.py
conda run -n simula python scripts/02_train_baselines.py
conda run -n simula python scripts/03_train_main_model.py
conda run -n simula python scripts/04_evaluate_model.py
conda run -n simula python scripts/05_analyze_cold_start.py
conda run -n simula python scripts/06_analyze_drift.py
conda run -n simula python scripts/07_rank_candidates.py
conda run -n simula python scripts/08_benchmark_inference.py
```

Reusable outputs are written to `artifacts/tables/`, `artifacts/models/`, `artifacts/predictions/`, and `artifacts/metrics/`. Stage-specific outputs are under `artifacts/ctr-pred/`, `artifacts/candidate-ranking/`, `artifacts/cold-start/`, `artifacts/drift/`, and `artifacts/production/`. Start with [`writeup.md`](writeup.md) to understand my thoughts + logic, then read [`results.md`](results.md) for in depth results of experiments.

## Note
Please populate dataset dir with `impressions.csv` and `characters.csv`, could not commit them since they were too large.