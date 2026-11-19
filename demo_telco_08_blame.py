"""Compare single customer facts and internet plans against observed churn."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CONTRACTS = ("Month_to_month", "One_year", "Two_year")
SERVICES = ("Fiber_optic", "DSL", "No")
LABELS = {
    "Month_to_month": "Month-to-month",
    "One_year": "One-year",
    "Two_year": "Two-year",
    "Fiber_optic": "Fiber",
    "DSL": "DSL",
    "No": "No internet service",
}


def best_split_gain(column, rows, churn_at):
    """Measure the largest drop in churn entropy from one question."""
    known = [row for row in rows if row[column.at] != "?"]
    if not known:
        return 0.0
    baseline = ezr.adds((row[churn_at] for row in known), ezr.Sym())
    uncertainty = ezr.div(baseline)
    best = 0.0
    for _, matches in ezr.candidates(column, known):
        yes, no = ezr.Sym(), ezr.Sym()
        for row in known:
            ezr.add(yes if matches(row) else no, row[churn_at])
        if yes.n and no.n:
            remaining = (yes.n * ezr.div(yes) + no.n * ezr.div(no)) / baseline.n
            best = max(best, uncertainty - remaining)
    return best * len(known) / len(rows)


def churn_by(rows, churn_at, *group_columns):
    groups = defaultdict(ezr.Sym)
    for row in rows:
        key = tuple(row[at] for at in group_columns)
        if "?" not in key:
            ezr.add(groups[key], row[churn_at])
    return groups


def rate(group):
    left = group.has.get("Yes", 0)
    return f"{left / group.n:.1%} ({left:,}/{group.n:,})"


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    # Mark the identifier and outcome so ezr excludes them from predictors.
    header[header.index("customerID")] = "customerIDX"
    churn_at = header.index("churn")
    header[churn_at] = "churn!"
    table = ezr.Cols(ezr.o(names=header, cols={}, x=[], y=[]))
    rows = [row for row in source if row[churn_at] in {"Yes", "No"}]
    winner = max(table.x, key=lambda col: best_split_gain(col, rows, churn_at))
    contract_at = header.index("contract")
    service_at = header.index("internetService")

    print("Which customer fact tells us the most?")
    label = "Contract term" if winner.txt == "contract" else winner.txt
    print(f"{label} gave the clearest split between customers who stayed and left.")
    print("I ranked customer facts by how much their best yes-or-no question")
    print("reduced uncertainty about churn, excluding customer IDs and the charge goals.")
    contracts = churn_by(rows, churn_at, contract_at)
    for contract in CONTRACTS:
        print(f"  {LABELS[contract]}: {rate(contracts[contract,])} left")

    print("\nDoes faster internet reduce churn?")
    print("Fiber customers left more often than DSL customers in this dataset.")
    services = churn_by(rows, churn_at, service_at)
    for service in SERVICES:
        print(f"  {LABELS[service]}: {rate(services[service,])} left")

    print("\nFiber also had higher churn within each contract term:")
    by_term = churn_by(rows, churn_at, contract_at, service_at)
    for contract in CONTRACTS:
        fiber = rate(by_term[contract, "Fiber_optic"])
        dsl = rate(by_term[contract, "DSL"])
        print(f"  {LABELS[contract]}: Fiber {fiber}, DSL {dsl}")
    print("These records compare service types. They cannot tell us whether")
    print("switching a customer from DSL to fiber would change their chance of leaving.")


if __name__ == "__main__":
    main()
