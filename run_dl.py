"""Project 3: tune the PyTorch MLP with Optuna, then train the final model, score the test set
once, register it in MLflow and write the website data (web/dl_data.js).

    D:\\pfai-venv\\Scripts\\python.exe run_dl.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db       (then open http://127.0.0.1:5000)
"""
import sys
import time

from dl import export_dl_web, final, tune


def main():
    t0 = time.time()
    print("=== DL 1/3 OPTUNA TUNING (time-series cross-validation, training part only) ===")
    tune.run()
    print("\n=== DL 2/3 FINAL MODEL + TEST SET + MLFLOW REGISTRY ===")
    final.run()
    print("\n=== DL 3/3 WEBSITE DATA ===")
    export_dl_web.main()
    print(f"\nProject 3 done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"DL PIPELINE FAILED: {e}")
        sys.exit(1)
