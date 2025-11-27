"""
report.py
Generates PDF financial reports with tables and charts.
"""

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def generate_pdf_report(df, monthly_df, category_df, path):
    """
    Creates a PDF with:
    - Summary table
    - Spending pie chart (if available)
    - Full transactions list
    """

    with PdfPages(path) as pdf:

        # SUMMARY PAGE
        fig, ax = plt.subplots(figsize=(8.27, 11.69))
        ax.axis("off")
        ax.text(0.5, 0.95, "AI Finance Assistant - Summary", ha="center",
                fontsize=16, weight="bold")

        table_data = monthly_df.values.tolist()
        col_labels = monthly_df.columns.tolist()
        table = ax.table(cellText=table_data, colLabels=col_labels, loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)

        pdf.savefig(fig)
        plt.close(fig)

        # PIE CHART
        if not category_df.empty:
            latest_month = monthly_df["year_month"].max()
            month_df = category_df[category_df["year_month"] == latest_month]

            if month_df["total"].sum() > 0:

                fig2, ax2 = plt.subplots(figsize=(8.27, 11.69))
                ax2.pie(
                    month_df["total"],
                    labels=month_df["predicted_category"],
                    autopct="%1.1f%%",
                    startangle=140
                )
                ax2.set_title(f"Spending Breakdown ({latest_month})")
                pdf.savefig(fig2)
                plt.close(fig2)

        # TRANSACTIONS TABLE
        fig3, ax3 = plt.subplots(figsize=(8.27, 11.69))
        ax3.axis("off")
        ax3.text(0.5, 0.95, "Transactions", ha="center",
                 fontsize=14, weight="bold")

        display = df[["date", "merchant", "amount", "currency", "predicted_category"]]
        table3 = ax3.table(cellText=display.values.tolist(),
                           colLabels=display.columns.tolist(),
                           loc="center")
        table3.auto_set_font_size(False)
        table3.set_fontsize(8)
        table3.scale(1, 1.3)

        pdf.savefig(fig3)
        plt.close(fig3)
