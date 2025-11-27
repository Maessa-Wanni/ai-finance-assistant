#!/usr/bin/env python3
"""
AI-Finance-Assistant (single-file pipeline)
- Creates sample SMS logs (if not present)
- Parses SMS for date/amount/merchant
- Trains a small TF-IDF + LogisticRegression classifier (synthetic bootstrap)
- Predicts categories and saves model
- Generates a multi-page PDF report (monthly summary, pie chart if applicable, transactions)
Outputs:
  ./data/parsed_sms.csv
  ./model/category_pipeline.joblib
  ./reports/monthly_report.pdf
"""
from pathlib import Path
import re, random, datetime, textwrap
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(".").resolve()
DATA = BASE / "data"
MODEL = BASE / "model"
REPORTS = BASE / "reports"

for p in (DATA, MODEL, REPORTS):
    p.mkdir(parents=True, exist_ok=True)

# 1) sample SMS (overwrites to ensure reproducibility)
sms_samples = [
    "20/11/2025 You spent AED 45.00 at Carrefour. Available balance: AED 1,235.50.",
    "18/11/2025 Purchase: €12.50 at Starbucks London. Card ending 1234.",
    "10/10/2025 POS SALE 75.00 USD AMAZON MKTPLACE",
    "2025-09-05 ATM Withdrawal 200.00 EUR",
    "01-08-2025 Payment received +€1500 Salary",
    "03/11/2025 Vodafone bill paid: €34.99",
    "15/11/2025 Uber trip EUR 9.80 Thank you",
    "12/11/2025 Grocery store - 120.45 AED",
    "05/11/2025 Subscription Netflix €7.99",
    "28/10/2025 Tram ticket 2.50 EUR",
    "02/11/2025 Transfer to Savings -100.00 EUR",
    "30/11/2025 Restaurant 58.30 EUR",
    "29/11/2025 Supermarket 45.60 EUR",
]
sms_path = DATA / "sms_logs.txt"
sms_path.write_text("\n".join(sms_samples), encoding="utf-8")

# 2) extractor
date_patterns = [r"(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})", r"(\d{4}[\/\-]\d{1,2}[\/\-]\d{1,2})"]
def extract_from_sms(text):
    date = None
    for p in date_patterns:
        m = re.search(p, text)
        if m:
            date = m.group(1); break
    # amount detection
    amount = None; currency = None
    m = re.search(r"(AED|EUR|USD|\€|\$)\s*([+\-]?\d+[.,]\d{1,2})", text, re.IGNORECASE)
    if m:
        currency = m.group(1); amount = m.group(2)
    else:
        m2 = re.search(r"([+\-]?\d+[.,]\d{1,2})\s*(AED|EUR|USD|\€|\$)?", text)
        if m2:
            amount = m2.group(1)
            if m2.group(2):
                currency = m2.group(2)
    amount_val = None
    if amount:
        try:
            amount_val = float(amount.replace(",", "."))
        except:
            amount_val = None
    # merchant detection
    merchant = None
    m3 = re.search(r"at\s+([A-Za-z0-9 &\-\']+)", text, re.IGNORECASE)
    if m3:
        merchant = m3.group(1).strip().rstrip(".")
    else:
        m4 = re.findall(r"\b([A-Z][a-zA-Z0-9&\-\']{1,}(?:\s+[A-Z][a-zA-Z0-9&\-\']{1,})*)", text)
        if m4:
            for cand in m4:
                if cand.upper() not in ("AED","EUR","USD"):
                    merchant = cand.split(" - ")[0].split(".")[0].strip()
                    break
    return {"raw": text, "date": date, "amount": amount_val, "currency": currency, "merchant": merchant or "Unknown"}

# parse file
rows = []
with open(sms_path, "r", encoding="utf-8") as f:
    for line in f:
        line=line.strip()
        if not line: continue
        rows.append(extract_from_sms(line))
df = pd.DataFrame(rows)
def parse_date_safe(d):
    if not isinstance(d, str): return None
    for fmt in ("%d/%m/%Y","%d-%m-%Y","%Y-%m-%d","%d/%m/%y"):
        try:
            return datetime.datetime.strptime(d, fmt).date()
        except Exception:
            continue
    try:
        return pd.to_datetime(d, dayfirst=True).date()
    except:
        return None
df['date_parsed'] = df['date'].apply(parse_date_safe)
df['amount'] = df['amount'].apply(lambda x: float(x) if x is not None else 0.0)
df['amount_positive'] = df['amount'].apply(lambda x: x if x>0 else 0.0)
df['currency'] = df['currency'].fillna("EUR")
df['merchant'] = df['merchant'].fillna("Unknown")
df['year_month'] = df['date_parsed'].apply(lambda x: x.strftime("%Y-%m") if x is not None else "unknown")
df.to_csv(DATA / "parsed_sms.csv", index=False)

# 3) synthetic labeled mapping and training
labeled = [
    ("Carrefour", "Groceries"), ("Supermarket", "Groceries"), ("Grocery store", "Groceries"),
    ("Starbucks", "Food & Drink"), ("Restaurant", "Food & Drink"),
    ("Uber", "Transport"), ("Tram", "Transport"),
    ("Netflix", "Entertainment"), ("Vodafone", "Utilities"),
    ("Salary", "Income"), ("ATM Withdrawal", "Cash"),
    ("Amazon", "Shopping"), ("Transfer to Savings", "Savings"),
]
def label_row(raw_text):
    t = raw_text.lower()
    for k,v in labeled:
        if k.lower() in t:
            return v
    return "Other"

df['category'] = df['raw'].apply(label_row)

# build synthetic training data
train_texts, train_labels = [], []
for k,v in labeled:
    for i in range(8):
        noise = random.choice([""," via card"," online"," at store"," in branch",""])
        txt = f"{k}{noise} {random.randint(1,999)}.00"
        train_texts.append(txt); train_labels.append(v)
other_examples = ["coffee shop 4.50","movie ticket 12.00","parking 3.00","bookstore 14.99","gifts 50.00"]
for t in other_examples:
    train_texts.append(t); train_labels.append("Other")

pipeline = make_pipeline(TfidfVectorizer(ngram_range=(1,2), min_df=1), LogisticRegression(max_iter=400))
pipeline.fit(train_texts, train_labels)
MODEL.mkdir(exist_ok=True)
joblib.dump(pipeline, MODEL / "category_pipeline.joblib")

# predict categories
df['predicted_category'] = pipeline.predict(df['raw'].tolist())

# analytics & report
agg = df.groupby('year_month').agg(total_spent=('amount_positive','sum'), transaction_count=('amount','count')).reset_index()
cat_breakdown = df.groupby(['year_month','predicted_category']).agg(total=('amount_positive','sum')).reset_index()

pdf_path = REPORTS / "monthly_report.pdf"
with PdfPages(pdf_path) as pdf:
    # summary table
    fig, ax = plt.subplots(figsize=(8.27,11.69))
    ax.axis('off')
    ax.text(0.5, 0.95, "AI Finance Assistant - Monthly Summary", ha='center', va='top', fontsize=16, weight='bold')
    table_data = agg.values.tolist() if not agg.empty else [["No data",0,0]]
    col_labels = agg.columns.tolist() if not agg.empty else ["year_month","total_spent","transaction_count"]
    table = ax.table(cellText=table_data, colLabels=col_labels, loc='center')
    table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1,1.4)
    pdf.savefig(fig, bbox_inches='tight'); plt.close(fig)

    # pie chart - only if there is positive spending
    if not agg.empty and agg['total_spent'].sum() > 0:
        latest = agg.loc[agg['total_spent'].idxmax()]['year_month']
        latest_df = cat_breakdown[cat_breakdown['year_month']==latest]
        if not latest_df.empty and latest_df['total'].sum() > 0:
            fig2, ax2 = plt.subplots(figsize=(8.27,11.69))
            sizes = latest_df['total'].abs().tolist()
            labels = latest_df['predicted_category'].tolist()
            ax2.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=140)
            ax2.set_title(f"Category Breakdown for {latest}")
            pdf.savefig(fig2, bbox_inches='tight'); plt.close(fig2)

    # transactions table
    fig3, ax3 = plt.subplots(figsize=(8.27,11.69))
    ax3.axis('off')
    ax3.text(0.5, 0.95, "Transactions (parsed)", ha='center', va='top', fontsize=14, weight='bold')
    display_df = df[['date_parsed','raw','amount','predicted_category']].sort_values(by='date_parsed', ascending=False)
    if display_df.empty:
        ax3.text(0.5,0.5,"No transactions available", ha='center')
    else:
        table3 = ax3.table(cellText=display_df.values.tolist(), colLabels=display_df.columns.tolist(), loc='center')
        table3.auto_set_font_size(False); table3.set_fontsize(8); table3.scale(1,1.2)
    pdf.savefig(fig3, bbox_inches='tight'); plt.close(fig3)

print("Done. Outputs:")
print(" - parsed CSV:", DATA / "parsed_sms.csv")
print(" - model:", MODEL / "category_pipeline.joblib")
print(" - report:", pdf_path)
