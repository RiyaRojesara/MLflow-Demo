"""
01_experiment_tracking.py
Demonstrates: experiments, runs, log_param, log_metric, log_artifact, log_model
"""

import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

# ─── Setup ──────────────────────────────────────────────────────────────────
mlflow.set_tracking_uri("sqlite:///mlflow.db")     # use local SQLite as backend
mlflow.set_experiment("iris-classification")        # create/use experiment by name

# ─── Data ───────────────────────────────────────────────────────────────────
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

# ─── Hyperparameters ────────────────────────────────────────────────────────
params = {
    "n_estimators": 100,
    "max_depth": 5,
    "min_samples_split": 2,
    "random_state": 42,
}

# ─── MLflow Run ─────────────────────────────────────────────────────────────
with mlflow.start_run(run_name="random-forest-baseline"):

    # 1. Log all params at once
    mlflow.log_params(params)

    # 2. Add custom tags (helpful for filtering in UI)
    mlflow.set_tag("model_type", "RandomForest")
    mlflow.set_tag("dataset", "iris")

    # 3. Train
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    # 4. Log metrics
    acc = accuracy_score(y_test, preds)
    f1  = f1_score(y_test, preds, average="weighted")
    mlflow.log_metric("accuracy", acc)
    mlflow.log_metric("f1_score", f1)

    # 5. Log an artifact (confusion matrix plot)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax)
    fig.savefig("confusion_matrix.png", bbox_inches="tight")
    mlflow.log_artifact("confusion_matrix.png")
    plt.close()

    # 6. Log feature importance as a CSV artifact
    importance_df = pd.DataFrame({
        "feature": iris.feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    importance_df.to_csv("feature_importance.csv", index=False)
    mlflow.log_artifact("feature_importance.csv")

    # 7. Log the trained model
    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name="IrisClassifier",   # also registers it!
        input_example=X_test[:3],
    )

    print(f"Run complete. Accuracy: {acc:.4f}, F1: {f1:.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")
