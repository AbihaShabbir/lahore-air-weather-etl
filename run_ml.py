"""Project 2: run the machine-learning stage on the data Project 1 already loaded.

    python run_all.py      # Project 1 (only if you have not run it yet)
    python run_ml.py       # Project 2: train, evaluate, save the model, write the website data
"""
from ml import export_ml_web, train


def main():
    print("=== ML 1/2 TRAIN + EVALUATE ===")
    train.main()
    print("\n=== ML 2/2 WEBSITE DATA ===")
    export_ml_web.main()


if __name__ == "__main__":
    main()
