"""Choose a discount audience and assess a free second line for seniors."""

from statistics import mean

from demo_telco_01_remember import DATA, read_customers
from demo_telco_02_remember import MONTHLY
from demo_telco_07_blame import (
    BUNDLE, churned, comparisons, controls, estimate, monthly_bill, report, within,
)


DEMOGRAPHICS = (
    ("SeniorCitizen", ((1, "Senior citizens"), (0, "Non-seniors"))),
    ("partner", (("Yes", "Customers with a partner"), ("No", "Customers without a partner"))),
    ("dependents", (("Yes", "Customers with dependents"), ("No", "Customers without dependents"))),
    ("gender", (("Female", "Women"), ("Male", "Men"))),
)


def choose_discount(rows):
    print("1. Who should get the 10% monthly discount?")
    candidates = []
    for field, levels in DEMOGRAPHICS:
        for value, label in levels:
            group = [row for row in rows if row[field] == value]
            cost = 0.10 * sum(map(monthly_bill, group))
            if cost > 0:
                left = sum(map(churned, group))
                candidates.append((1_000 * left / cost, label, left, len(group), cost))

    if not candidates:
        print("  There are no demographic groups with recorded bills to compare.")
        return

    score, label, left, total, cost = max(candidates)
    print(f"  Start with {label.lower()}. In the records, {left:,} of {total:,} "
          f"customers in this group left ({left / total:.1%}). Offering the discount "
          f"to a group of that size and bill mix would cost ${cost:,.0f} per month "
          "if everyone received it.")
    print(f"  This group had the most past departures per $1,000 of monthly discount "
          f"cost ({score:.1f}) among the age, partner, dependent, and gender groups compared.")
    print("  This ranking assumes the discount would prevent the same share of "
          "otherwise-expected departures in each group. The records contain no "
          "discount responses. Test the offer against a randomly selected group "
          "that keeps its current price before expanding it.")


def senior_line_offer(rows):
    print("\n2. How much would a free second line reduce churn among seniors?")
    seniors = [row for row in rows if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in {"Yes", "No"}]

    def has_extra_line(row):
        return row["multipleLines"] == "Yes"

    for extra, label in ((False, "one line"), (True, "multiple lines")):
        group = [row for row in seniors if has_extra_line(row) == extra]
        if group:
            left = sum(map(churned, group))
            print(f"  Among seniors with {label}, {left / len(group):.1%} left "
                  f"({left:,} of {len(group):,}).")

    bundle = tuple(field for field in BUNDLE if field != "multipleLines")
    required = (*bundle, "tenure", "paymentMethod", "paperlessBilling")
    complete = [row for row in seniors if all(row[field] is not None for field in required)]
    groups = comparisons(complete, bundle, has_extra_line)
    if groups:
        columns = [*controls(groups), within(groups, monthly_bill)]
        result = estimate(groups, has_extra_line, churned, columns)
        one_line = [row for group in groups for row in group if not has_extra_line(row)]
        print(f"  Compared {sum(map(len, groups)):,} seniors on the same contract type "
              "with the same other services, accounting for monthly bill, time as "
              "a customer, and billing preferences.")
        report("Adjusted churn difference for multiple lines versus one line", result)
        print(f"  The one-line seniors in this comparison had {mean(map(churned, one_line)):.1%} churn.")

    print("  The actual improvement from a free line is unknown. The records show "
          "which customers had multiple lines and contain no free-line offer or "
          "take-up data.")


def main():
    rows = [row for _, row in read_customers(DATA)
            if row["churn"] in {"Yes", "No"} and row[MONTHLY] is not None]
    choose_discount(rows)
    senior_line_offer(rows)


if __name__ == "__main__":
    main()
