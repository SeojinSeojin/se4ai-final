"""Compare churn by phone lines and identify low-bill retention segments."""

from collections import Counter, defaultdict

from demo_telco_01_remember import DATA, read_customers, readable


def observed_rate(counts):
    return counts["Yes"] / counts.total()


def churn_summary(counts):
    return f"{observed_rate(counts):.1%} ({counts['Yes']:,} of {counts.total():,} left)"


def compare_lines(customers):
    print("Are customers with multiple phone lines less likely to leave?")
    groups = defaultdict(Counter)
    for row in customers:
        if row["phoneService"] == "Yes" and row["multipleLines"] in ("Yes", "No"):
            groups[row["multipleLines"]][row["churn"]] += 1

    for value, label in (("No", "One phone line"), ("Yes", "Multiple phone lines")):
        counts = groups[value]
        if counts:
            print(f"  {label} — {churn_summary(counts)}")
    if not all(groups.values()):
        print("  Both groups need known outcomes for a comparison.")
        return

    gap = 100 * (observed_rate(groups["Yes"]) - observed_rate(groups["No"]))
    if gap:
        direction = "higher" if gap > 0 else "lower"
        answer = "No" if gap > 0 else "Yes"
        print(f"  {answer}. The multiple-line group had a {abs(gap):.1f} percentage point "
              f"{direction} churn rate in this dataset.")
    else:
        print("  Both groups had the same observed churn rate.")
    print("  These figures cover phone subscribers and describe an observed association.")


def find_low_priority(customers):
    print("\nWhich customers are lowest priority for retention promotions?")
    print("  Screen: monthly bill of $25 or less, at least 30 customers per contract "
          "and internet-service group, and at most 1% observed churn.")
    groups = defaultdict(Counter)
    for row in customers:
        bill = row["MonthlyCharges-"]
        group = row["contract"], row["internetService"]
        if bill is not None and bill <= 25 and None not in group:
            groups[group][row["churn"]] += 1

    matches = [
        (observed_rate(counts), contract, internet, counts)
        for (contract, internet), counts in groups.items()
        if counts.total() >= 30 and observed_rate(counts) <= 0.01
    ]
    for _, contract, internet, counts in sorted(matches):
        service = "no internet service" if internet == "No" else f"{readable(internet)} internet"
        print(f"  Customers paying $25/month or less with a {readable(contract).lower()} "
              f"contract and {service} — {churn_summary(counts)}.")
    if matches:
        print("  Use this profile to give qualifying customers lower priority for retention offers.")
    else:
        print("  No group met all three criteria.")


def main():
    customers = [row for _, row in read_customers(DATA) if row["churn"] in ("Yes", "No")]
    compare_lines(customers)
    find_low_priority(customers)


if __name__ == "__main__":
    main()
