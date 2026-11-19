"""Describe which customer facts are associated with churn in the telco data."""

from collections import defaultdict
from pathlib import Path
from statistics import quantiles

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_groups(rows, column, churn_at):
    """Summarize churn by category or, for numeric columns, by quartile."""
    pairs = [(row[column.at], row[churn_at]) for row in rows
             if row[column.at] != "?"]
    cuts = ()
    if isinstance(column, ezr.Num) and len(pairs) > 1:
        cuts = quantiles([value for value, _ in pairs], n=4, method="inclusive")

    overall = ezr.Sym()
    groups = defaultdict(ezr.Sym)
    for value, outcome in pairs:
        group = sum(value > cut for cut in cuts) if cuts else value
        ezr.add(overall, outcome)
        ezr.add(groups[group], outcome)
    return overall, groups


def information_gain(rows, column, churn_at):
    """Measure the reduction in churn entropy, weighted by data coverage."""
    overall, groups = churn_groups(rows, column, churn_at)
    remaining = sum(group.n * ezr.div(group) for group in groups.values())
    return (overall.n * ezr.div(overall) - remaining) / len(rows)


def describe(group):
    left = group.has.get("Yes", 0)
    return f"{left / group.n:.1%} ({left:,} of {group.n:,})"


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    churn_at = header.index("churn")
    rows = [row for row in source if row[churn_at] in ("Yes", "No")]
    columns = [
        ezr.Col(name, at) for at, name in enumerate(header)
        if at != churn_at and name != "customerID" and not name.endswith("X")
    ]
    best = max(columns, key=lambda column: information_gain(rows, column, churn_at))
    _, groups = churn_groups(rows, best, churn_at)

    print("Which customer fact tells us the most about who leaves?")
    label = "Contract type" if best.txt == "contract" else best.txt.rstrip("+-")
    print(f"{label} was the strongest single clue in these records.")
    print("Churn by group:")
    for value, group in sorted(groups.items(), key=lambda item: item[1].has.get("Yes", 0) / item[1].n,
                               reverse=True):
        label = f"Quartile {value + 1}" if isinstance(best, ezr.Num) else value.replace("_", " ").replace("Month to month", "Month-to-month")
        print(f"  {label}: {describe(group)}")

    print("\nDid customers with faster internet leave less often?")
    internet = next(column for column in columns if column.txt == "internetService")
    _, services = churn_groups(rows, internet, churn_at)
    for service in ("Fiber_optic", "DSL", "No"):
        label = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}[service]
        print(f"  {label}: {describe(services[service])}")
    fiber, dsl = (services[name] for name in ("Fiber_optic", "DSL"))
    gap = 100 * (fiber.has.get("Yes", 0) / fiber.n - dsl.has.get("Yes", 0) / dsl.n)
    direction = "higher" if gap > 0 else "lower"
    if gap:
        print(f"Fiber customers had a churn rate {abs(gap):.1f} percentage points {direction} than DSL customers.")
    else:
        print("Fiber and DSL customers had the same churn rate.")
    print("The records show which service customers had, and differences in price,")
    print("contracts or customer mix could explain the gap. These figures alone")
    print("cannot tell us whether upgrading a customer to fiber would reduce churn.")


if __name__ == "__main__":
    main()
