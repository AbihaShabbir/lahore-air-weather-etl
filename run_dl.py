"""Project 3: tune the PyTorch MLP with Optuna, then train the final model, score the test set
once and register it in MLflow.

    D:\\pfai-venv\\Scripts\\python.exe run_dl.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db       (then open http://127.0.0.1:5000)
"""
import sys
import time

from dl import final, tune


def main():
    t0 = time.time()
    print("=== DL 1/2 OPTUNA TUNING (time-series cross-validation, training part only) ===")
    tune.run()
    print("\n=== DL 2/2 FINAL MODEL + TEST SET + MLFLOW REGISTRY ===")
    final.run()
    print(f"\nProject 3 done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"DL PIPELINE FAILED: {e}")
        sys.exit(1)
