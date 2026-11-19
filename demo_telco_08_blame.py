"""Compare single-fact churn signals and observed internet churn rates."""

from collections import Counter, defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def churn_summary(rows, churn_at):
    summary = ezr.Sym()
    for row in rows:
        ezr.add(summary, row[churn_at])
    return summary


def best_split(columns, rows, churn_at):
    """Rank facts by the churn uncertainty removed by one two-way split."""
    baseline = ezr.div(churn_summary(rows, churn_at))
    best = None
    for col in columns:
        for value, matches in ezr.candidates(col, rows):
            groups = [ezr.Sym(), ezr.Sym()]
            for row in rows:
                side = row[col.at] != "?" and matches(row)
                ezr.add(groups[side], row[churn_at])
            if min(group.n for group in groups) < 0.01 * len(rows):
                continue
            remaining = sum(group.n * ezr.div(group) for group in groups)
            gain = baseline - remaining / len(rows)
            if best is None or gain > best[0]:
                best = gain, col, value, groups
    return best


def rate(left, total):
    return f"{left / total:.1%} ({left:,} of {total:,})"


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    churn_at = names.index("churn")
    service_at = names.index("internetService")
    # The file's ID and outcome lack the MOOT suffixes that mark their roles.
    names[names.index("customerID")] += "X"
    names[churn_at] += "!"
    rows = [
        ["?" if value == "" else value for value in row]
        for row in source
        if row[churn_at] in {"Yes", "No"}
    ]
    table = ezr.Cols(ezr.o(names=names, cols={}, x=[], y=[]))
    _, col, value, (other, matched) = best_split(table.x, rows, churn_at)
    fact = {"contract": "contract type"}.get(col.txt, col.txt)
    comparison = "at or below" if isinstance(col, ezr.Num) else "is"
    print(f"1. {fact.capitalize()} was the strongest single churn signal in this data.")
    print(f"   When {fact} {comparison} {str(value).replace('_', ' ').lower()}, "
          f"{rate(matched.has.get('Yes', 0), matched.n)} left, compared with "
          f"{rate(other.has.get('Yes', 0), other.n)} for everyone else.")
    print("   This compares the best two-group split for each customer fact, "
          "with at least 1% of customers on each side.")

    services = defaultdict(Counter)
    for row in rows:
        services[row[service_at]][row[churn_at]] += 1

    print("\n2. Fiber customers left more often than DSL customers in this data.")
    for service, label in [("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet service")]:
        counts = services[service]
        print(f"   {label}: {rate(counts['Yes'], counts.total())} left.")
    print("   These are observed rates by service type. Customers may differ in "
          "contract terms, prices, and other ways, so the comparison cannot tell us "
          "whether upgrading a customer to fiber would reduce their chance of leaving.")


if __name__ == "__main__":
    main()
