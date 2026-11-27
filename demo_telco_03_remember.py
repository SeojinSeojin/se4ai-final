"""Answer two retention questions using observed churn in the telco data."""

from collections import Counter, defaultdict

from demo_telco_01_remember import DATA, load_customers
from demo_telco_02_remember import MONTHLY


LOW_BILL = 30


def churn_summary(counts):
    total = sum(counts.values())
    left = counts["Yes"]
    if not total:
        return "No customers with known churn status"
    return f"{left / total:.1%} ({left:,} of {total:,} left)"


def show_line_churn(customers):
    groups = defaultdict(Counter)
    for customer in customers:
        groups[customer["multipleLines"]][customer["churn"]] += 1

    print("1. Are customers with more phone lines less likely to leave?")
    for value, label in (
        ("Yes", "Multiple phone lines"),
        ("No", "One phone line"),
        ("No_phone_service", "No phone service"),
    ):
        print(f"  {label} | {churn_summary(groups[value])}")

    multiple, single = groups["Yes"], groups["No"]
    if multiple and single:
        gap = multiple["Yes"] / sum(multiple.values()) - single["Yes"] / sum(single.values())
        if abs(gap) < 0.0005:
            print("The two groups had essentially the same churn rate.")
        else:
            answer = "No" if gap > 0 else "Yes"
            direction = "higher" if gap > 0 else "lower"
            print(f"{answer}. In this data, churn was {abs(gap) * 100:.1f} "
                  f"percentage points {direction} for customers with multiple lines.")
        print("These figures compare observed rates, so they cannot tell us what adding a line would do.")


def show_low_priority(customers):
    low_bills = [customer for customer in customers
                 if customer[MONTHLY] is not None and customer[MONTHLY] <= LOW_BILL]
    segment = [customer for customer in low_bills
               if customer["contract"] == "Two_year" and customer["internetService"] == "No"]
    print("\n2. Which low-paying customers are lowest priority for retention offers?")
    print(f"Start with customers paying ${LOW_BILL} a month or less who have a "
          "two-year contract and no internet service.")
    print(f"  This group | {churn_summary(Counter(customer['churn'] for customer in segment))}")
    print(f"  Everyone paying ${LOW_BILL} or less | "
          f"{churn_summary(Counter(customer['churn'] for customer in low_bills))}")


def main():
    customers = [customer for customer in load_customers(DATA)
                 if customer["churn"] in {"Yes", "No"}]
    show_line_churn(customers)
    show_low_priority(customers)


if __name__ == "__main__":
    main()
