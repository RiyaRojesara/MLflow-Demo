"""
05_model_serving.py
Demonstrates: serving a model as REST API and calling it programmatically.

Start the server (terminal):
    mlflow models serve -m "models:/IrisClassifier/Production" -p 5001 --no-conda

Then run this script to call the endpoint.
"""

import requests
import json
import subprocess
import time
import sys

# ─── Option A: Call a running MLflow REST server ──────────────────────────────
def call_rest_server(host="127.0.0.1", port=5001):
    url = f"http://{host}:{port}/invocations"
    headers = {"Content-Type": "application/json"}

    # MLflow expects inputs in this format
    payload = {
        "inputs": [
            [5.1, 3.5, 1.4, 0.2],  # setosa
            [6.7, 3.0, 5.2, 2.3],  # virginica
            [5.5, 2.4, 3.7, 1.0],  # versicolor
        ]
    }

    response = requests.post(url, headers=headers, data=json.dumps(payload))
    if response.status_code == 200:
        result = response.json()
        classes = ["setosa", "versicolor", "virginica"]
        preds = [classes[p] for p in result["predictions"]]
        print("Predictions:", preds)
    else:
        print(f"Error {response.status_code}: {response.text}")


# ─── Option B: Load model directly in Python (batch inference) ────────────────
def batch_inference():
    import mlflow.pyfunc
    import pandas as pd

    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    model = mlflow.pyfunc.load_model("models:/IrisClassifier/Production")

    data = pd.DataFrame(
        [[5.1, 3.5, 1.4, 0.2], [6.7, 3.0, 5.2, 2.3]],
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]
    )

    preds = model.predict(data)
    print("Batch predictions:", preds)


# ─── Option C: Build Docker image ─────────────────────────────────────────────
def build_docker():
    """
    Builds a self-contained Docker image for production deployment.
    Run: docker run -p 5001:8080 iris-classifier
    """
    print("Building Docker image...")
    print("Command: mlflow models build-docker -m models:/IrisClassifier/Production -n iris-classifier")
    print("Then: docker run -p 5001:8080 iris-classifier")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "batch"

    if mode == "rest":
        print("Calling REST server...")
        call_rest_server()
    elif mode == "docker":
        build_docker()
    else:
        print("Running batch inference...")
        batch_inference()
