"""Compare phone-line churn and identify a low-priority promotion group."""

from collections import Counter

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA

LOW_BILL = 25


def print_rate(label, counts):
    total = sum(counts.values())
    left = counts["Yes"]
    result = f"{left / total:.1%} left ({left:,} of {total:,})" if total else "No known outcomes"
    print(f"  {label} | {result}")


def main():
    rows = [row for _, row in read_moot(DATA) if row["churn"] in ("Yes", "No")]

    print("Are customers with more phone lines less likely to leave?")
    print("No. Customers with multiple lines left slightly more often than those with one line.")
    print("The data records whether customers left the provider.")
    for value, label in (("No", "One line"), ("Yes", "Multiple lines"),
                         ("No_phone_service", "No phone service")):
        print_rate(label, Counter(row["churn"] for row in rows if row["multipleLines"] == value))

    print("\nWho should be lowest priority for retention promotions?")
    print(f"Start by deprioritizing customers on two-year contracts who pay ${LOW_BILL} or less per month.")
    print(f"Among customers paying ${LOW_BILL} or less, here's how often they left by contract type.")
    low_bills = [row for row in rows if row["MonthlyCharges-"] is not None
                 and row["MonthlyCharges-"] <= LOW_BILL]
    for value, label in (("Two_year", "Two-year contract"), ("One_year", "One-year contract"),
                         ("Month_to_month", "Month-to-month contract")):
        print_rate(label, Counter(row["churn"] for row in low_bills if row["contract"] == value))


if __name__ == "__main__":
    main()
