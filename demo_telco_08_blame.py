"""Identify the strongest single churn indicator and compare fiber with DSL."""

from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import quantiles

import ezr
from demo_telco_01_remember import readable
from demo_telco_03_remember import churn_summary
from demo_telco_07_blame import BILL, SERVICES, compare, grouped


def churn_groups(rows, field, numeric=False):
    known = [row for row in rows if row[field] not in ("?", "")]
    values = {row[field] for row in known}
    # Keep low-cardinality numeric fields such as SeniorCitizen intact.
    cuts = quantiles([row[field] for row in known], n=5) if numeric and len(values) > 5 else []
    groups = defaultdict(Counter)
    for row in known:
        value = row[field]
        groups[bisect_right(cuts, value) if cuts else value][row["churn"]] += 1
    return groups


def information_gain(rows, groups):
    # Give missing values zero information rather than treating them as a category.
    outcomes = sum(groups.values(), Counter())
    return (sum(outcomes.values()) * ezr.div(ezr.adds(outcomes.elements(), ezr.Sym()))
            - sum(sum(counts.values()) * ezr.div(ezr.adds(counts.elements(), ezr.Sym()))
                  for counts in groups.values())) / len(rows)


def strongest_fact(rows, names):
    candidates = {name: churn_groups(rows, name, isinstance(ezr.Col(name), ezr.Num))
                  for name in names if name not in {"customerID", "churn"}
                  and not name.endswith("X")}
    winner = max(candidates, key=lambda name: information_gain(rows, candidates[name]))
    label = "Contract type" if winner == "contract" else readable(winner)
    print(f"Which single customer fact tells us the most about churn? {label}.")
    print("It reduced uncertainty about who left more than any other single field "
          "in these records. Numeric fields with many values were split into five groups.")
    for value, counts in sorted(candidates[winner].items()):
        print(f"  {readable(value)} — {churn_summary(counts)}")


def internet_report(rows):
    field = "internetService"
    plans = ("DSL", "Fiber_optic")
    rates = churn_groups(rows, field)
    print("\nDoes faster internet reduce churn?")
    for value, label in (("No", "No internet"), ("DSL", "DSL"), ("Fiber_optic", "Fiber")):
        print(f"  {label} — {churn_summary(rates[value])}")

    services = tuple(service for service in SERVICES if service != field)
    peers = [row for row in rows if row[field] in plans
             and all(row[name] not in ("?", "") for name in (*services, "tenure", "contract", BILL))]
    matched = compare(grouped(peers, services),
                      lambda group: tuple([row for row in group if row[field] == plan]
                                          for plan in plans))
    if matched:
        customers, (dsl, fiber, _, _) = matched
        print(f"Among {customers:,} customers in comparable groups, churn was "
              f"{dsl:.1%} with DSL and {fiber:.1%} with fiber "
              f"({100 * (fiber - dsl):+.1f} percentage points for fiber).")
        print("The comparison matches customers on contract type, time with the company "
              "in broad bands, phone service and the same security and support add-ons.")
    print("Fiber customers left more often overall. The file records service type, "
          "so it cannot tell us whether increasing a customer's speed would change "
          "their chance of leaving.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = [dict(zip(names, values)) for values in source]
    rows = [row for row in rows if row["churn"] in ("Yes", "No")]
    strongest_fact(rows, names)
    internet_report(rows)


if __name__ == "__main__":
    main()
