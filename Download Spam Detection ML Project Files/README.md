# Spam Detection | Supervised Machine Learning

**Text classification · Python · scikit-learn · TF-IDF · Naive Bayes**

> **Portfolio transparency:** This repository is a newly reconstructed, reproducible implementation inspired by my earlier spam-detection project. It is not a recovery of the original source code. No historical performance metrics are claimed.

## Executive summary

This project demonstrates an end-to-end baseline for classifying short text messages as **spam** or **ham** (legitimate). It combines text vectorization and supervised learning in a reproducible Python pipeline.

## Business context

Unwanted messages create friction for communication platforms. A spam filter can assist with triage, but false positives can also block legitimate communication. Evaluation therefore considers precision, recall, and the confusion matrix rather than accuracy alone.

## Solution design

1. Load a labeled CSV dataset (`label`, `text`).
2. Validate labels and remove missing or duplicate records.
3. Split the dataset into training and test sets with stratification.
4. Transform text with TF-IDF and train Multinomial Naive Bayes.
5. Evaluate on held-out test data and save the trained pipeline.
6. Classify new text using the saved model.

## Repository contents

| File | Purpose |
| --- | --- |
| `src/train.py` | Train, evaluate, and save a classification pipeline |
| `src/predict.py` | Classify a message using a saved model |
| `requirements.txt` | Python dependencies |
| `docs/DATASET.md` | Input data specification and privacy guidance |
| `docs/PROJECT_NOTES.md` | Original work vs reconstructed implementation |

## Getting started

Requires Python 3.10+.

1. Download or prepare a legally reusable, labeled CSV dataset with columns `label` and `text`.
2. Create a virtual environment and install dependencies: `pip install -r requirements.txt`.
3. Train: `python src/train.py --data path/to/messages.csv --output model.joblib`.
4. Predict: `python src/predict.py --model model.joblib --text "Example message"`.

**Data is not bundled.** Do not upload private messages or personal information. The dataset must contain at least two examples of each class to support stratified splitting; larger datasets are strongly recommended.

## Evaluation

Training prints the dataset split size, precision, recall, F1 score, accuracy, and a confusion matrix. **No performance numbers are included here because the original dataset and model results are unavailable.** Add actual metrics only after running and validating the pipeline on a documented dataset.

## Limitations

- A simple baseline, not a production-ready moderation system.
- Results depend on dataset quality, language, distribution and label consistency.
- Model artifacts must not be loaded from untrusted sources.
- Real-world use requires monitoring, privacy review and human escalation for uncertain cases.

## Original project reference

The earlier project is listed on [my Linktree](https://linktr.ee/BhargavVenigalla) as **“Supervised ML Model: From Scratch to Deployment! - SPAM DEDUCTION.”** The exact direct demonstration URL has not been verified here.

## Author

**Bhargav Venigalla**  
[GitHub](https://github.com/bhargavenigalla) · [LinkedIn](https://www.linkedin.com/in/bhargav-venigalla/) · [Linktree](https://linktr.ee/BhargavVenigalla)
