"""Train a reproducible spam/ham text classifier from a user-provided CSV."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix


def main():
    parser = argparse.ArgumentParser(description="Train a spam text classifier")
    parser.add_argument("--data", required=True, help="CSV with label and text columns")
    parser.add_argument("--output", default="model.joblib", help="Saved model filename")
    args = parser.parse_args()
    df = pd.read_csv(args.data)
    if not {"label", "text"}.issubset(df.columns):
        parser.error("CSV must have 'label' and 'text' columns")
    df = df[["label", "text"]].dropna().drop_duplicates().copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    if not set(df["label"]).issubset({"spam", "ham"}) or set(df["label"]) != {"spam", "ham"}:
        parser.error("Labels must be exactly 'spam' and 'ham' (both required)")
    counts = df["label"].value_counts()
    if counts.min() < 2 or len(df) < 10:
        parser.error("Need at least 10 rows and at least 2 examples per class; more is recommended")
    x_train, x_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("classifier", MultinomialNB()),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    print(f"Train rows: {len(x_train)} | Test rows: {len(x_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(classification_report(y_test, predictions, labels=["ham", "spam"], zero_division=0))
    print("Confusion matrix (true rows, predicted columns; ham then spam):")
    print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output)
    print(f"Saved model: {output}")


if __name__ == "__main__":
    main()
