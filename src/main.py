"""
main.py
Entry point of the AI Finance Assistant project.
"""

import joblib
from pathlib import Path
from parser import parse_sms_file
from model import train_model, label_rule_based
from analytics import compute_monthly_summary, compute_category_breakdown
from report import generate_pdf_report


BASE = Path("..").resolve()
DATA_IN = BASE / "data" / "sms_logs.txt"
MODEL_PATH = BASE / "model" / "category_model.joblib"
REPORT_PATH = BASE / "reports" / "monthly_report.pdf"


def main():

    print("Reading and parsing SMS file...")
    df = parse_sms_file(str(DATA_IN))

    # Rule-based label before ML
    df["category_rule"] = df["raw"].apply(label_rule_based)

    print("Training ML model...")
    pipeline = train_model(str(MODEL_PATH))

    print("Predicting categories...")
    df["predicted_category"] = pipeline.predict(df["raw"].tolist())

    print("Computing analytics...")
    monthly_df = compute_monthly_summary(df)
    category_df = compute_category_breakdown(df)

    print("Creating PDF report...")
    REPORT_PATH.parent.mkdir(exist_ok=True)
    generate_pdf_report(df, monthly_df, category_df, REPORT_PATH)

    print("\n🎉 Done!")
    print("Parsed CSV:", BASE / "data" / "parsed_sms.csv")
    print("Model saved:", MODEL_PATH)
    print("PDF report:", REPORT_PATH)


if __name__ == "__main__":
    main()
