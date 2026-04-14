"""
04_model_registry.py
Demonstrates: register model, manage versions, transition stages,
              load by stage, add description + aliases.
"""

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import time

TRACKING_URI = "sqlite:///mlflow.db"
MODEL_NAME   = "IrisClassifier"

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("iris-registry-demo")

client = MlflowClient(TRACKING_URI)

# ─── Train & Register v1 ─────────────────────────────────────────────────────
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

with mlflow.start_run(run_name="registry-v1") as run:
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "model")
    run_id_v1 = run.info.run_id

# Register the model (creates version 1 if model doesn't exist)
mv1 = mlflow.register_model(f"runs:/{run_id_v1}/model", MODEL_NAME)
print(f"Registered: {MODEL_NAME} v{mv1.version}")

# Add description
client.update_model_version(
    name=MODEL_NAME,
    version=mv1.version,
    description="Baseline RF with 50 estimators. Accuracy ~0.93",
)

# ─── Train & Register v2 (better model) ──────────────────────────────────────
with mlflow.start_run(run_name="registry-v2") as run:
    model2 = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    model2.fit(X_train, y_train)
    acc2 = accuracy_score(y_test, model2.predict(X_test))
    mlflow.log_metric("accuracy", acc2)
    mlflow.sklearn.log_model(model2, "model")
    run_id_v2 = run.info.run_id

mv2 = mlflow.register_model(f"runs:/{run_id_v2}/model", MODEL_NAME)

# ─── Lifecycle Transitions ────────────────────────────────────────────────────
# Promote v1 to Staging, v2 to Staging for testing
client.transition_model_version_stage(MODEL_NAME, mv1.version, "Staging")
client.transition_model_version_stage(MODEL_NAME, mv2.version, "Staging")

# After testing, promote v2 to Production
client.transition_model_version_stage(MODEL_NAME, mv2.version, "Production")

# Archive the old version
client.transition_model_version_stage(MODEL_NAME, mv1.version, "Archived")

print(f"v{mv1.version}: Archived | v{mv2.version}: Production")

# ─── Load Model by Stage ─────────────────────────────────────────────────────
# This is how your inference service would load — always gets the current Production model
production_model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/Production")
preds = production_model.predict(X_test[:3])
print(f"\nProduction model predictions: {preds}")

# ─── List all versions ────────────────────────────────────────────────────────
for version in client.search_model_versions(f"name='{MODEL_NAME}'"):
    print(f"  Version {version.version}: stage={version.current_stage}, run={version.run_id[:8]}")
