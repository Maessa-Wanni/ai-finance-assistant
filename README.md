📌 AI Finance Assistant — Intelligent SMS Spending Analyzer (NLP + ML + Reporting)

An end-to-end AI-powered Finance Assistant that reads raw SMS banking messages, extracts financial entities using NLP, classifies spending using Machine Learning, and generates a professional monthly financial report in PDF.

This project simulates how real banking mobile apps and fintech platforms process SMS notifications for personal finance automation.

🧠 Key Features
✔ 1. Smart SMS Parsing (NLP)

Automatically extracts:

Date (supports 11+ international formats)

Amount (supports all global currencies)

Currency detection (EUR, AED, USD, GBP, €, $, £, ¥ …)

Merchant / vendor

Transaction type

✔ 2. Machine Learning Category Classification

Uses:

TF-IDF Vectorizer

Logistic Regression

Synthetic bootstrapped training data

Predicts categories:

Groceries

Food & Drink

Transport

Entertainment

Utilities

Shopping

Savings

Other

✔ 3. Financial Analytics Engine

Produces:

Total monthly spending

Spending frequency

Category-level breakdown

Income vs. expenses separation

✔ 4. Professional PDF Report

Automatically includes:

Monthly spending summary table

Category pie-chart

Full transaction list

Clean layout suitable for business use

✔ 5. Modular, Professional Code Architecture
AI-Finance-Assistant/
│
├── data/                 → Raw SMS logs
├── model/                → Trained ML model
├── reports/              → Generated PDF summaries
│
└── src/
    ├── parser.py         → NLP entity extraction
    ├── date_utils.py     → Smart date handling
    ├── currency_utils.py → Currency & amount parsing
    ├── model.py          → ML training pipeline
    ├── analytics.py      → Spending analysis
    ├── report.py         → PDF generator
    └── main.py           → Main system runner

🚀 How It Works (Architecture)
🔍 1. SMS Text → DataFrame (NLP Parser)

Uses regex + dateutil + custom parsing rules.

🧠 2. ML Classification

Trains lightweight classifier + predicts spending categories.

📊 3. Analytics Engine

Aggregates spending by month and category.

📝 4. PDF Report

Generated with Matplotlib + PDF backend.

▶️ How to Run the Project
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Add your SMS messages

Put them inside:

/data/sms_logs.txt

3️⃣ Run the project
python src/main.py

4️⃣ Outputs will appear automatically:

data/parsed_sms.csv

model/category_model.joblib

reports/monthly_report.pdf

🧪 Example SMS Formats Supported

✔ "20/11/2025 You spent AED 45.00 at Carrefour."
✔ "Nov 18, 2025 Payment Received €1200 Salary"
✔ "2025-11-20 Uber Trip €9.80"
✔ "11.09.2025 ATM Withdrawal USD 150.00"
✔ "2025/11/06 Netflix Subscription €7.99"


/reports/monthly_report.pdf

🌍 Future Enhancements

🔹 OCR support for scanning screenshot bank messages
🔹 Deep Learning classifier (BERT)
🔹 Live dashboard using Streamlit
🔹 Flutter mobile version (your strength as mobile developer)

👤 Author

Maessa Wanni
AI Engineer & Software Developer