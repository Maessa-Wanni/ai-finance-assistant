"""
model.py
Trains a lightweight ML classifier for spending category prediction.
Uses TF-IDF + Logistic Regression (simple but effective).
"""

import random
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


LABELED_KEYWORDS = [
    ("Carrefour", "Groceries"),
    ("Supermarket", "Groceries"),
    ("Grocery", "Groceries"),

    ("Starbucks", "Food & Drink"),
    ("Restaurant", "Food & Drink"),

    ("Uber", "Transport"),
    ("Bus", "Transport"),
    ("Taxi", "Transport"),

    ("Netflix", "Entertainment"),
    ("Cinema", "Entertainment"),

    ("Vodafone", "Utilities"),
    ("Electricity", "Utilities"),

    ("Salary", "Income"),
    ("Deposit", "Income"),

    ("ATM", "Cash"),
    ("Withdrawal", "Cash"),

    ("Amazon", "Shopping"),
    ("Shein", "Shopping"),

    ("Transfer", "Savings"),
]


def label_rule_based(text):
    """
    Rule-based merchant classification used before ML training.
    """
    t = text.lower()
    for keyword, label in LABELED_KEYWORDS:
        if keyword.lower() in t:
            return label
    return "Other"


def train_model(output_path: str):
    """
    Trains a bootstrapped ML model using synthetic data
    generated from known merchant/category pairs.
    """
    train_texts, train_labels = [], []

    for keyword, label in LABELED_KEYWORDS:
        for _ in range(8):
            phrase = f"{keyword} {random.randint(1,300)}.{random.randint(0,99):02d}"
            train_texts.append(phrase)
            train_labels.append(label)

    # Add some noise data
    noise = ["coffee shop", "movie ticket", "parking", "gift shop", "local store"]
    for item in noise:
        train_texts.append(item)
        train_labels.append("Other")

    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1,2), min_df=1),
        LogisticRegression(max_iter=400)
    )

    pipeline.fit(train_texts, train_labels)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_path)

    return pipeline
