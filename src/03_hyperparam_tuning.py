"""
03_hyperparam_tuning.py
Demonstrates: nested runs, comparing multiple experiments,
              programmatic run querying with MlflowClient.
"""

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-hyperparam-search")

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ─── Grid Search with Nested Runs ────────────────────────────────────────────
C_values    = [0.1, 1.0, 10.0, 100.0]
kernel_vals = ["rbf", "linear"]

# Parent run groups all child tuning runs
with mlflow.start_run(run_name="svm-grid-search") as parent:
    mlflow.set_tag("search_type", "grid")

    best_acc, best_run_id = 0, None

    for C in C_values:
        for kernel in kernel_vals:
            # nested=True creates a child run under the parent
            with mlflow.start_run(run_name=f"C={C}-kernel={kernel}", nested=True) as child:
                mlflow.log_params({"C": C, "kernel": kernel})

                model = SVC(C=C, kernel=kernel)
                cv_scores = cross_val_score(model, X_train, y_train, cv=5)

                mlflow.log_metric("mean_cv_accuracy", cv_scores.mean())
                mlflow.log_metric("std_cv_accuracy", cv_scores.std())

                model.fit(X_train, y_train)
                test_acc = model.score(X_test, y_test)
                mlflow.log_metric("test_accuracy", test_acc)

                if test_acc > best_acc:
                    best_acc = test_acc
                    best_run_id = child.info.run_id
                    mlflow.sklearn.log_model(model, "best_model")

    # Log best result on the parent run
    mlflow.log_metric("best_test_accuracy", best_acc)
    mlflow.set_tag("best_child_run_id", best_run_id)

# ─── Programmatically compare runs ───────────────────────────────────────────
client = MlflowClient("sqlite:///mlflow.db")
experiment = client.get_experiment_by_name("iris-hyperparam-search")

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.test_accuracy DESC"],
    max_results=5,
)

results_df = pd.DataFrame([{
    "run_name": r.data.tags.get("mlflow.runName"),
    "C": r.data.params.get("C"),
    "kernel": r.data.params.get("kernel"),
    "test_accuracy": r.data.metrics.get("test_accuracy"),
} for r in runs if r.data.params.get("C")])

print("\nTop 5 Runs:")
print(results_df.to_string(index=False))
print(f"\nBest run ID: {best_run_id}")
