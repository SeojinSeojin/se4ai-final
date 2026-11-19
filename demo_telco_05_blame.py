"""Profile fiber churn and compare payment methods among similar accounts."""

from collections import Counter, defaultdict
from math import erfc, sqrt

from demo_marketing_01_remember import load_moot
from demo_marketing_05_blame import show_profile
from demo_telco_01_remember import DATA, display, tenure_group
from demo_telco_04_remember_guess import BILL

PAYMENT = "paymentMethod"
ELECTRONIC = "Electronic_check"
OUTCOME = "churn"
EXCLUDED = {"customerID", PAYMENT, OUTCOME}


def fiber_profile(customers):
    print("What do fiber customers who leave have in common?")
    measures = (
        ("contract", "Month-to-month contract", "Month_to_month"),
        ("tenure", "Customer for up to 12 months", "0–12 months"),
        ("techSupport", "No tech support", "No"),
        ("onlineSecurity", "No online security", "No"),
        (PAYMENT, "Pay by electronic check", ELECTRONIC),
    )
    groups = defaultdict(list)
    for row in customers:
        if row.get("internetService") != "Fiber_optic":
            continue
        profile = {BILL: row[BILL]} if BILL in row else {}
        for field, _, value in measures:
            if field in row:
                actual = tenure_group(row[field]) if field == "tenure" else row[field]
                profile[field] = actual == value
        groups[row[OUTCOME]].append(profile)

    left, stayed = groups["Yes"], groups["No"]
    if not left or not stayed:
        print("Too few fiber accounts to compare customers who left and stayed.")
        return
    print(f"{len(left):,} of {len(left) + len(stayed):,} fiber customers left "
          f"({len(left) / (len(left) + len(stayed)):.1%}).")
    print(f"Customers who left compared with the {len(stayed):,} who stayed.")
    show_profile(left, stayed, (
        *((field, label, True) for field, label, _ in measures),
        (BILL, "Median monthly bill in dollars", False),
    ))


def payment_comparison(customers):
    print("\nDoes payment method still matter after accounting for customer differences?")
    fields = sorted(set().union(*(row.keys() for row in customers)) - EXCLUDED)
    groups = defaultdict(Counter)
    methods = Counter()
    for row in customers:
        if PAYMENT not in row or any(field not in row for field in fields):
            continue
        controls = {field: row[field] for field in fields}
        controls["tenure"] = tenure_group(controls["tenure"])
        controls[BILL] //= 10
        controls["TotalCharges-"] //= 1000
        method = row[PAYMENT]
        methods[method] += 1
        groups[tuple(controls.values())][method, row[OUTCOME]] += 1

    print(f"Started with {sum(methods.values()):,} accounts with complete records. "
          "Within each comparison, accounts share the same tenure band, $10 monthly "
          "and $1,000 lifetime billing bands, and all other recorded customer details.")
    print("Each line uses accounts in groups where both payment methods were observed.")
    alternatives = sorted(methods.keys() - {ELECTRONIC})
    higher = []
    for method in alternatives:
        count = weight = electronic = other = variance = 0
        for group in groups.values():
            a, b = group[ELECTRONIC, "Yes"], group[method, "Yes"]
            n = a + group[ELECTRONIC, "No"]
            m = b + group[method, "No"]
            if not n or not m:
                continue
            total = n + m
            count += total
            # Use the same mix of matched groups for both rates.
            weight += n * m / total
            electronic += a * m / total
            other += b * n / total
            # Conditional variance of the churn count under equal within-group rates.
            variance += n * m * (a + b) * (total - a - b) / (total**2 * (total - 1))
        if not weight:
            print(f"- {display(method).capitalize()} — no comparable accounts.")
            continue
        gap = electronic - other
        p = min(1, len(alternatives) * erfc(abs(gap) / sqrt(2 * variance))) if variance else 1
        if gap > 0 and p < .05:
            higher.append(display(method))
        print(f"- {display(method).capitalize()} — {other / weight:.1%} churn compared with "
              f"{electronic / weight:.1%} for electronic check across {count:,} matched "
              f"accounts ({gap / weight * 100:+.1f} percentage points for electronic check).")

    if higher:
        print(f"Electronic-check users had higher churn than users of {', '.join(higher)} "
              "after matching, using a 5% threshold adjusted for the three comparisons.")
    else:
        print("The evidence is inconclusive. The gaps could be due to chance after "
              "accounting for the three comparisons.")
    print("These records cannot show whether switching payment methods would reduce churn.")


def main():
    customers = [row for _, row in load_moot(DATA) if row.get(OUTCOME) in ("Yes", "No")]
    fiber_profile(customers)
    payment_comparison(customers)


if __name__ == "__main__":
    main()
