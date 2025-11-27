"""
date_utils.py
Utility functions for parsing dates from messy SMS formats.
Handles multiple global date formats reliably.
"""

from dateutil import parser

def safe_parse_date(date_text: str):
    """
    Attempts to parse any human-readable date.
    Returns a datetime object or None.
    """
    if not isinstance(date_text, str):
        return None

    try:
        # dayfirst=True handles dd/mm/yyyy formats
        return parser.parse(date_text, dayfirst=True)
    except Exception:
        return None
