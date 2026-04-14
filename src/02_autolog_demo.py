"""
02_autolog_demo.py
Demonstrates: mlflow.sklearn.autolog() — logs everything automatically.
Great for rapid experimentation without boilerplate.
"""

import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("iris-autolog")

# ─── Enable autolog BEFORE training ─────────────────────────────────────────
# Automatically logs: all hyperparameters, train/test metrics,
#                     feature importances, the model, requirements.txt
mlflow.sklearn.autolog(
    log_input_examples=True,   # log sample input rows
    log_model_signatures=True, # log input/output schema
    log_models=True,
    silent=False,
)

iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.2, random_state=42
)

with mlflow.start_run(run_name="autolog-gbt"):
    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=3
    )
    model.fit(X_train, y_train)
    # No manual log calls needed — autolog handles everything!

print("Done! Open http://localhost:5000 to see what was auto-logged.")
