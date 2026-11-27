"""Answer John's questions about phone lines and low-priority promotions."""

from collections import Counter
from statistics import quantiles

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA


def show_line_churn(customers):
    counts = Counter((row["multipleLines"], row["churn"]) for row in customers)
    print("Are customers with more phone lines less likely to leave?")
    rates = []
    for lines, label in (("No", "One line"), ("Yes", "Multiple lines")):
        left = counts[lines, "Yes"]
        total = left + counts[lines, "No"]
        rates.append(left / total)
        print(f"  {label} | {left / total:.1%} left ({left:,} of {total:,})")
    difference = (rates[1] - rates[0]) * 100
    comparison = "higher" if difference > 0 else "lower"
    if difference:
        answer = "No" if difference > 0 else "Yes"
        print(f"{answer}. Churn was {abs(difference):.1f} percentage points "
              f"{comparison} among customers with multiple lines.")
    else:
        print("Both groups had the same churn rate.")
    print("This comparison covers phone subscribers and describes what happened in this snapshot.")


def show_promotion_priority(customers):
    billed = [row for row in customers if row["MonthlyCharges"] is not None]
    cutoff = quantiles([row["MonthlyCharges"] for row in billed], method="inclusive")[0]
    groups = Counter(
        (row["contract"], row["churn"])
        for row in billed if row["MonthlyCharges"] <= cutoff
    )

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    print(f"Use ${cutoff:,.2f} per month or less, the cutoff for the lowest quarter of bills.")
    for contract, label in (("Two_year", "Two-year"), ("One_year", "One-year"),
                            ("Month_to_month", "Month-to-month")):
        left = groups[contract, "Yes"]
        total = left + groups[contract, "No"]
        print(f"  {label} contract | {left / total:.1%} left ({left:,} of {total:,})")

    print("Put customers on two-year contracts at or below that bill cutoff "
          "last in line for paid retention offers. They had the lowest observed churn.")


def main():
    customers = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    show_line_churn(customers)
    show_promotion_priority(customers)


if __name__ == "__main__":
    main()
