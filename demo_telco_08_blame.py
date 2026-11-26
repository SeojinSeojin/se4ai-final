"""Find the strongest single churn signal and compare fiber with DSL."""

from collections import Counter, defaultdict

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, SEGMENTS, display
from demo_telco_03_remember import print_rate
from demo_telco_07_blame import BILL, compare, peers

BAND_WIDTHS = {"tenure": 12, BILL: 20, "TotalCharges-": 1000}
LABELS = {**SEGMENTS, "tenure": "Time as a customer",
          BILL: "Monthly bill", "TotalCharges-": "Total charges to date"}


def churn_groups(rows, field):
    groups = defaultdict(Counter)
    width = BAND_WIDTHS.get(field)
    for row in rows:
        value = row[field]
        if value is not None:
            group = int(float(value) // width) if width else value
            groups[group][row["churn"]] += 1
    return groups


def churn_signal(groups, baseline, total):
    """Measure the reduction in squared error from using group churn rates."""
    return sum(
        size * (counts["Yes"] / size - baseline) ** 2
        for counts in groups.values()
        if (size := sum(counts.values()))
    ) / total


def strongest_signal(rows):
    baseline = sum(row["churn"] == "Yes" for row in rows) / len(rows)
    groups = {field: churn_groups(rows, field) for field in LABELS if field in rows[0]}
    winner = max(groups, key=lambda field: churn_signal(groups[field], baseline, len(rows)))
    print(f"Which single fact tells us the most? {LABELS[winner]}.")
    print(f"Across {len(rows):,} customers, {baseline:.1%} left. "
          "Grouping customers by this fact improved on that overall estimate the most.")
    print("The comparison gives larger groups more weight and uses ranges for tenure and charges.")
    for value, counts in sorted(groups[winner].items()):
        width = BAND_WIDTHS.get(winner)
        label = f"{value * width:g} to under {(value + 1) * width:g}" if width else display(value)
        print_rate(label, counts)


def fiber_comparison(rows):
    options = ("DSL", "Fiber_optic", "No")
    labels = ("DSL", "Fiber", "No internet service")
    groups = churn_groups(rows, "internetService")
    print("\nDoes faster internet reduce churn?")
    for option, label in zip(options, labels):
        print_rate(label, groups[option])

    eligible = [row for row in rows if row["internetService"] in options[:2]
                and all(row[field] is not None for field in ("contract", "tenure", BILL))]
    print("Compare fiber and DSL customers with the same contract type and similar tenure.")
    compare(peers(eligible, ()),
            lambda group: tuple([row for row in group if row["internetService"] == option]
                                for option in options[:2]),
            labels[:2], len(eligible))
    print("The file records service type as a stand-in for speed. These customer records "
          "cannot tell us whether upgrading a customer would make them more likely to stay.")


def main():
    rows = [row for _, row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    strongest_signal(rows)
    fiber_comparison(rows)


if __name__ == "__main__":
    main()
