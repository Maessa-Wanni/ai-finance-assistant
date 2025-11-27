"""
currency_utils.py
Extracts currency codes and numeric values from SMS texts.
Supports global currencies (ISO codes + symbol-based currencies).
"""

import re

# Regex for detecting universal currencies
CURRENCY_REGEX = r"(?:[A-Z]{3}|[$€£¥₹])"

# Regex for detecting amounts like 1,234.56 or -45.00
AMOUNT_REGEX = r"([+-]?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})|\d+[.,]\d{1,2})"

def extract_amount_and_currency(text: str):
    """
    Extracts amount and currency from SMS text using flexible patterns.
    Returns (amount_float, currency_string)
    """

    pattern = rf"{CURRENCY_REGEX}\s*{AMOUNT_REGEX}|{AMOUNT_REGEX}\s*{CURRENCY_REGEX}"
    match = re.search(pattern, text)

    amount = None
    currency = None

    if match:
        match_str = match.group(0)

        # Extract currency
        currency_match = re.findall(CURRENCY_REGEX, match_str)
        if currency_match:
            currency = currency_match[0]

        # Extract amount
        amount_match = re.findall(AMOUNT_REGEX, match_str)
        if amount_match:
            amt = amount_match[0].replace(",", ".")
            try:
                amount = float(amt)
            except:
                amount = None

    return amount, currency
