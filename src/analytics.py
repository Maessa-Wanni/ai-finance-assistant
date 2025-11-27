"""
analytics.py
Produces spending summaries grouped by month and category.
"""

def compute_monthly_summary(df):
    """
    Returns aggregated spending grouped by month.
    """
    return df.groupby("year_month").agg(
        total_spent=("amount_positive", "sum"),
        transactions=("amount_positive", "count"),
    ).reset_index()


def compute_category_breakdown(df):
    """
    Returns category-level aggregated spending.
    """
    return df.groupby(["year_month", "predicted_category"]).agg(
        total=("amount_positive", "sum")
    ).reset_index()
