"""Rank single customer facts and compare churn by internet service."""

from bisect import bisect_left
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

import ezr
from demo_telco_01_remember import readable
from demo_telco_03_remember import report_rate
from demo_telco_07_blame import churn_gap, estimate, within_bundles


def prediction_error(col, folds, churn):
    """Score group churn rates on customers held out from each fit."""
    error = 0.0
    for test in folds:
        train = [row for fold in folds if fold is not test for row in fold]
        baseline = sum(row[churn] == "Yes" for row in train) / len(train)
        cuts = []
        if isinstance(col, ezr.Num):
            cuts = sorted({v for v, _ in ezr.candidates(col, train)})

        def group(row):
            value = row[col.at]
            if cuts and value != "?":
                return bisect_left(cuts, value)
            return value

        totals, leavers = Counter(), Counter()
        for row in train:
            key = group(row)
            totals[key] += 1
            leavers[key] += row[churn] == "Yes"
        for row in test:
            key = group(row)
            rate = leavers[key] / totals[key] if totals[key] else baseline
            error += (rate - (row[churn] == "Yes")) ** 2
    return error


def strongest_fact(source, rows, churn):
    shuffled = rows.copy()
    Random(42).shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]
    # Charges marked as goals are also eligible as standalone customer facts.
    fields = [col for col in source.cols.values() if col.txt not in {"customerID", "churn"}]
    best = min(fields, key=lambda col: prediction_error(col, folds, churn))

    print("Which single customer fact tells us the most about who leaves?")
    label = "Contract type" if best.txt == "contract" else best.txt
    print(f"  {label} gave the most accurate churn estimates when we tested each "
          "customer fact on records held out from the rate calculations.")
    groups = defaultdict(Counter)
    for row in rows:
        groups[row[best.at]][row[churn]] += 1
    if isinstance(best, ezr.Sym) and len(groups) <= 10:
        for option, counts in sorted(groups.items()):
            report_rate(readable(option).capitalize().replace("Month to month", "Month-to-month"),
                        counts)


def internet_comparison(rows):
    print("\nDoes faster internet reduce churn?")
    for service, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        report_rate(label, Counter(row["churn"] for row in rows
                                  if row["internetService"] == service))

    subscribers = [row for row in rows if row["internetService"] in ("Fiber_optic", "DSL")
                   and all(row[field] != "?" for field in ("contract", "tenure"))]
    center = within_bundles(subscribers, ("contract",))
    tenure = [row["tenure"] for row in subscribers]
    controls = [center(tenure), center([months ** 2 for months in tenure])]
    fiber = center([row["internetService"] == "Fiber_optic" for row in subscribers])
    churn = center([row["churn"] == "Yes" for row in subscribers])
    print("  Among customers with the same contract type, accounting for time with us:")
    churn_gap("Fiber compared with DSL", estimate(fiber, churn, controls))
    print("  Fiber customers left more often, even in that comparison. These records "
          "show the type of service customers had. They do not measure actual speeds "
          "or tell us whether upgrading a customer would make them more likely to stay.")


def main():
    path = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    churn = source.names.index("churn")
    known = [row for row in source.rows if row[churn] in ("Yes", "No")]
    strongest_fact(source, known, churn)
    internet_comparison([dict(zip(source.names, row)) for row in known])


if __name__ == "__main__":
    main()
