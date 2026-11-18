"""Answer two customer churn questions using the MOOT telco data."""

from bisect import bisect_right
from collections import defaultdict
from math import log2
from pathlib import Path
from random import Random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def single_fact_scores(rows, columns, churn_at):
    """Measure held-out improvement over the overall churn rate in bits."""
    shuffled = rows.copy()
    Random(42).shuffle(shuffled)
    gains = dict.fromkeys((col.txt for col in columns), 0.0)

    for fold in range(5):
        test = shuffled[fold::5]
        train = [row for i, row in enumerate(shuffled) if i % 5 != fold]
        baseline = (1 + sum(row[churn_at] == "Yes" for row in train)) / (2 + len(train))

        for col in columns:
            # Learn up to five equal-frequency buckets for numeric facts.
            cuts = []
            if isinstance(col, ezr.Num):
                values = sorted(row[col.at] for row in train if row[col.at] != "?")
                cuts = sorted({values[len(values) * i // 5] for i in range(1, 5)}) if values else []

            def group(row):
                value = row[col.at]
                return bisect_right(cuts, value) if cuts and value != "?" else value

            outcomes = defaultdict(ezr.Sym)
            for row in train:
                ezr.add(outcomes[group(row)], row[churn_at])

            for row in test:
                counts = outcomes.get(group(row))
                chance = baseline
                if counts:
                    # Pull small groups toward the overall rate.
                    chance = (counts.has.get("Yes", 0) + 10 * baseline) / (counts.n + 10)
                if row[churn_at] == "No":
                    gains[col.txt] += log2((1 - chance) / (1 - baseline))
                else:
                    gains[col.txt] += log2(chance / baseline)

    return {name: gain / len(rows) for name, gain in gains.items()}


def rate(counts):
    left = counts.has.get("Yes", 0)
    return f"{left / counts.n:.1%} ({left:,} of {counts.n:,})"


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    # Mark the identifier and outcome explicitly for ezr. Treat blank cells as missing.
    header = [name + {"customerID": "X", "churn": "!"}.get(name, "") for name in names]
    tbl = ezr.Tbl(iter_with_header(header, source))
    churn_at = names.index("churn")
    rows = [row for row in tbl.rows if row[churn_at] in {"Yes", "No"}]
    # Billing goals are also observable customer facts for this question.
    columns = [col for col in tbl.cols.values() if col.at != churn_at]
    scores = single_fact_scores(rows, columns, churn_at)
    best = max(scores, key=scores.get)

    contract_at = names.index("contract")
    internet_at = names.index("internetService")
    contracts = defaultdict(ezr.Sym)
    services = defaultdict(ezr.Sym)
    service_by_contract = defaultdict(ezr.Sym)
    for row in rows:
        contract, service, outcome = row[contract_at], row[internet_at], row[churn_at]
        ezr.add(contracts[contract], outcome)
        if service != "?":
            ezr.add(services[service], outcome)
            ezr.add(service_by_contract[contract, service], outcome)

    print(f"1. The most informative single customer fact is {best}.")
    if best == "contract":
        for contract, counts in sorted(contracts.items()):
            if contract != "?":
                print(f"   {contract.replace('_', ' ')} contract: {rate(counts)} left.")
    print("   Each fact was tested on customers held out from estimating churn rates.")
    print("   The winner gave the biggest improvement over using the overall churn rate.")

    print("\n2. Did faster internet reduce churn?")
    for service, counts in sorted(services.items()):
        label = "No internet service" if service == "No" else service.replace("_", " ")
        print(f"   {label}: {rate(counts)} left.")
    print("   Fiber customers left more often than DSL customers in this dataset.")
    print("   Comparing customers on the same contract term:")
    for contract in sorted(contracts):
        fiber = service_by_contract[contract, "Fiber_optic"]
        dsl = service_by_contract[contract, "DSL"]
        if contract != "?" and fiber.n and dsl.n:
            print(f"   {contract.replace('_', ' ')}: fiber {rate(fiber)}, DSL {rate(dsl)}.")
    print("   The data records service type, and actual speeds are unknown.")
    print("   These comparisons cannot establish what would happen if a customer switched to fiber.")


def iter_with_header(header, rows):
    yield header
    for row in rows:
        yield ["?" if value == "" else value for value in row]


if __name__ == "__main__":
    main()
