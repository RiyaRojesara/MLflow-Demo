# MLflow Demo — End-to-End ML Lifecycle

A hands-on project demonstrating MLflow for experiment tracking, model registry, and serving.

## What's Inside

| File | What it shows |
|------|---------------|
| `src/01_experiment_tracking.py` | Basic logging: params, metrics, artifacts |
| `src/02_autolog_demo.py` | One-line autolog with sklearn |
| `src/03_hyperparam_tuning.py` | Comparing multiple runs in MLflow UI |
| `src/04_model_registry.py` | Register, stage, and load from registry |
| `src/05_model_serving.py` | Serve model as REST API + sample client |
| `MLproject` | Reusable project with entry points |
| `conda.yaml` | Reproducible environment spec |

## Quick Start

```bash
# 1. Install
pip install mlflow scikit-learn pandas matplotlib

# 2. Run any experiment
python src/01_experiment_tracking.py

# 3. Launch UI
mlflow ui --port 5000
# Open http://localhost:5000
```

## MLflow Architecture Used

```
Train Script → Tracking Server (local)
                    ↓
             Experiment Runs (SQLite)
                    ↓
             Model Registry → Staging → Production
                    ↓
             mlflow models serve (REST API)
```

## Key MLflow Concepts Demonstrated

- **Experiments** — organise related runs
- **Runs** — each training run has params, metrics, artifacts
- **Autolog** — automatic logging without boilerplate
- **Model Registry** — versioned model store with lifecycle stages
- **Model Serving** — one-command REST API deployment
