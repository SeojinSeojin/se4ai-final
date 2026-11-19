"""Answer two customer churn questions using the Telco customer snapshot."""

from collections import defaultdict
from itertools import chain
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LABELS = {
    "contract": "Contract type",
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
    "Fiber_optic": "Fiber",
    "No": "No internet",
}


def load_customers():
    source = ezr.csv(str(DATA))
    names = next(source)
    names[names.index("customerID")] = "customerIDX"
    outcome = names.index("churn")
    names[outcome] = "churn!"
    labeled = (row for row in source if row[outcome] in ("Yes", "No"))
    return ezr.Tbl(chain([names], labeled))


def strongest_split(customers):
    """Find the one-question split with the biggest drop in churn entropy."""
    outcome = customers.names.index("churn!")
    best_gain = 0
    best = None
    for column in customers.x:
        known = [row for row in customers.rows if row[column.at] != "?"]
        if len(known) < 2 * ezr.the.Leaf:
            continue
        overall = ezr.adds((row[outcome] for row in known), ezr.Sym())
        baseline = ezr.div(overall)
        for value, matches in ezr.candidates(column, known):
            yes, no = ezr.Sym(), ezr.Sym()
            for row in known:
                ezr.add(yes if matches(row) else no, row[outcome])
            if min(yes.n, no.n) < ezr.the.Leaf:
                continue
            remaining = (yes.n * ezr.div(yes) + no.n * ezr.div(no)) / overall.n
            gain = (baseline - remaining) * overall.n / len(customers.rows)
            if gain > best_gain:
                best_gain = gain
                best = column, value, yes, no
    return best


def churn_rate(group):
    left = group.has.get("Yes", 0)
    return f"{left / group.n:.1%} ({left:,} of {group.n:,} customers)"


def main():
    customers = load_customers()
    column, value, yes, no = strongest_split(customers)
    name = LABELS.get(column.txt, column.txt)
    relation = "at or below" if isinstance(column, ezr.Num) else "is"
    value_label = LABELS.get(value, value)
    print(f"1. Which customer fact tells us the most? {name}.")
    print(f"   Among customers whose {name.lower()} {relation} {value_label},")
    print(f"   {churn_rate(yes)} left.")
    print(f"   Among other customers with a known {column.txt}, {churn_rate(no)} left.")
    print("   This split gave the clearest separation in churn rates among the")
    print("   customer attributes tested. The two billing goals were excluded.")

    service_at = customers.names.index("internetService")
    outcome_at = customers.names.index("churn!")
    services = defaultdict(ezr.Sym)
    for row in customers.rows:
        if row[service_at] != "?":
            ezr.add(services[row[service_at]], row[outcome_at])

    print("\n2. Does faster internet reduce churn?")
    for service, group in sorted(services.items()):
        print(f"   {LABELS.get(service, service)}: {churn_rate(group)} left.")
    fiber, dsl = services["Fiber_optic"], services["DSL"]
    difference = fiber.has.get("Yes", 0) / fiber.n - dsl.has.get("Yes", 0) / dsl.n
    direction = "higher" if difference >= 0 else "lower"
    print(f"   Fiber churn was {100 * abs(difference):.1f} percentage points "
          f"{direction} than DSL churn.")
    print("   These records compare service types. Contract terms, prices, and other")
    print("   customer differences may explain the gap, so the data cannot tell us")
    print("   whether upgrading a customer to fiber would make them more likely to stay.")


if __name__ == "__main__":
    main()
