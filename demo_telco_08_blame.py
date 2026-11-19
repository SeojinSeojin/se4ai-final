"""Rank individual churn indicators and compare fiber with DSL."""

from bisect import bisect_right
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import quantiles

import ezr
from demo_telco_03_remember import churn_stats
from demo_telco_07_blame import fit, percent_points


INTERNET = "internetService"
SERVICE_LABELS = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}
MISSING = ("?", "")


def group_churn(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row["churn"])
    return {value: churn_stats(outcomes) for value, outcomes in groups.items()}


def rank_facts(rows, fields):
    """Compare squared probability errors on the same five held-out folds."""
    shuffled = rows.copy()
    Random(1).shuffle(shuffled)
    errors = dict.fromkeys(fields, 0.0)
    for fold in range(5):
        train = [row for index, row in enumerate(shuffled) if index % 5 != fold]
        test = shuffled[fold::5]
        overall, _, _ = churn_stats(row["churn"] for row in train)
        for field in fields:
            bounds = []
            if field[0].isupper() or field == "tenure":
                values = [row[field] for row in train if row[field] not in MISSING]
                if len(set(values)) > 5:
                    bounds = sorted(set(quantiles(values, n=5)))

            def key(row):
                value = row[field]
                return bisect_right(bounds, value) if bounds and value not in MISSING else value

            rates = group_churn(train, key)
            for row in test:
                probability = rates.get(key(row), (overall, 0, 0))[0]
                errors[field] += (probability - (row["churn"] == "Yes")) ** 2

    return min(errors, key=errors.get)


def compare_internet(rows):
    print("\nDoes faster internet help keep customers?")
    rates = group_churn(rows, lambda row: row[INTERNET])
    for service, label in SERVICE_LABELS.items():
        rate, left, total = rates[service]
        print(f"  {label} — {rate:.1%} left ({left:,} of {total:,}).")

    profiles = ("contract",)
    controls = ("tenure", "SeniorCitizen", "gender", "partner", "dependents")
    subscribers = [row for row in rows if row[INTERNET] in ("Fiber_optic", "DSL")
                   and all(row[field] not in MISSING for field in (*profiles, *controls))]
    fiber = [row[INTERNET] == "Fiber_optic" for row in subscribers]
    churn = [row["churn"] == "Yes" for row in subscribers]
    (gap, margin), = fit(subscribers, profiles, controls, [fiber], churn)
    print(f"  Fiber customers left more often than DSL customers. Among {len(subscribers):,} "
          "subscribers, the estimated fiber-minus-DSL gap after accounting for contract, "
          f"time as a customer and demographics was {percent_points(gap, margin)}.")
    print("  The records show service type. Without measured speeds or an upgrade experiment, "
          "they cannot tell us whether making a customer's internet faster would reduce churn.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = [dict(zip(names, values)) for values in source]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]
    fields = [name for name in names
              if name not in ("customerID", "churn") and not name.endswith("X")]
    best = rank_facts(known, fields)
    labels = {"contract": "Contract type", "tenure": "Time as a customer"}
    print("Which single fact tells us the most about who leaves?")
    print(f"  {labels.get(best, best)} gave the most accurate churn estimates on held-out "
          "customers when we tested each recorded fact on its own.")
    if best == "contract":
        rates = group_churn(known, lambda row: row[best])
        for value, label in (("Month_to_month", "Month-to-month"),
                             ("One_year", "One-year"), ("Two_year", "Two-year")):
            rate, left, total = rates[value]
            print(f"  {label} contracts — {rate:.1%} left ({left:,} of {total:,}).")
    compare_internet(known)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
