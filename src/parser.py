"""
parser.py
Responsible for parsing SMS financial messages.
Extracts: date, amount, currency, merchant, raw text.
"""

import re
import pandas as pd
from .date_utils import safe_parse_date
from .currency_utils import extract_amount_and_currency


def extract_merchant(text: str):
    """
    Extracts merchant name using common patterns like "at <merchant>".
    Falls back to capitalized words if needed.
    """
    # Look for "at MERCHANT"
    m = re.search(r"at\s+([A-Za-z0-9 &\-']{2,40})", text, re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # Fallback: extract words that start with capital letters
    fallback = re.findall(r"\b([A-Z][A-Za-z0-9&\-']+)\b", text)
    if fallback:
        return fallback[0]

    return "Unknown"


def extract_from_sms(text: str):
    """
    Parses a single SMS and extracts structured financial info.
    """

    text_clean = text.strip()

    # Extract date candidates
    date_candidates = re.findall(
        r"\b(\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4}|\d{4}[\/\-.]\d{1,2}[\/\-.]\d{1,2}|"
        r"[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{2,4})\b",
        text_clean
    )

    parsed_date = None
    for d in date_candidates:
        parsed_date = safe_parse_date(d)
        if parsed_date:
            break

    # Extract amount/currency
    amount, currency = extract_amount_and_currency(text_clean)

    # Extract merchant
    merchant = extract_merchant(text_clean)

    return {
        "raw": text_clean,
        "date": parsed_date,
        "amount": amount if amount else 0.0,
        "currency": currency if currency else "UNKNOWN",
        "merchant": merchant,
    }


def parse_sms_file(path: str):
    """
    Reads SMS logs from a file and parses each line.
    Returns a clean pandas DataFrame.
    """

    rows = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(extract_from_sms(line))

    df = pd.DataFrame(rows)

    df["year_month"] = df["date"].dt.strftime("%Y-%m")
    df["amount_positive"] = df["amount"].apply(lambda x: x if x > 0 else 0)

    return df
