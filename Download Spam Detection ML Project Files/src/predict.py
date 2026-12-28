"""Classify a message with a locally trained model (never load untrusted joblib files)."""
import argparse
from pathlib import Path
import joblib


def main():
    parser = argparse.ArgumentParser(description="Predict spam or ham")
    parser.add_argument("--model", required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("--text must not be empty")
    if not Path(args.model).is_file():
        parser.error("Model file not found; run train.py first")
    model = joblib.load(args.model)
    print("Predicted class:", model.predict([args.text])[0])


if __name__ == "__main__":
    main()
