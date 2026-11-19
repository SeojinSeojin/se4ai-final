"""Rank individual churn signals and compare internet service types."""

from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from statistics import quantiles

import ezr
from demo_telco_03_remember import churn_rates
from demo_telco_04_remember_guess import CONTRACTS
from demo_telco_07_blame import compare


def information_gain(rows, column, churn):
    known = [row for row in rows if row[column.at] != "?"]
    if not known:
        return 0
    cuts = (quantiles([row[column.at] for row in known], method="inclusive")
            if isinstance(column, ezr.Num) and len(known) > 1 else [])
    groups = defaultdict(ezr.Sym)
    for row in known:
        value = row[column.at]
        group = bisect_left(cuts, value) if cuts else value
        ezr.add(groups[group], row[churn])
    overall = ezr.adds((row[churn] for row in known), ezr.Sym())
    return sum(group.n * (ezr.div(overall) - ezr.div(group))
               for group in groups.values()) / len(rows)


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    churn, internet, contract, tenure, monthly = map(
        names.index, ("churn", "internetService", "contract", "tenure", "MonthlyCharges-")
    )
    rows = [[cell if cell != "" else "?" for cell in row]
            for row in source if row[churn] in ("Yes", "No")]
    facts = [ezr.Col(name, at) for at, name in enumerate(names)
             if name not in {"customerID", "churn"} and not name.endswith("X")]
    best = max(facts, key=lambda col: information_gain(rows, col, churn))
    label = {"contract": "Contract type"}.get(best.txt, best.txt)

    print("Which single customer fact tells us the most about who leaves?")
    print(f"{label} was the strongest signal in these records. We ranked each fact "
          "by how much it reduced uncertainty about who left, grouping numeric "
          "fields into four bands based on their distribution.")
    if best.at == contract:
        churn_rates(rows, contract, churn, CONTRACTS)
        print("For a limited outreach budget, month-to-month customers are a "
              "starting point because they had the highest churn of the contract groups.")

    print("\nDoes faster internet reduce churn?")
    print("Fiber customers left more often than DSL customers in these records.")
    churn_rates(rows, internet, churn, {"DSL": "DSL", "Fiber_optic": "Fiber",
                                       "No": "No internet service"})
    profiles = defaultdict(list)
    for row in rows:
        if (row[internet] in ("DSL", "Fiber_optic")
                and "?" not in (row[contract], row[tenure], row[monthly])):
            profiles[row[contract], row[tenure] // 12].append(row)

    def by_service(group):
        return ([row for row in group if row[internet] == "DSL"],
                [row for row in group if row[internet] == "Fiber_optic"])

    print("We also compared customers with the same contract type and tenure band "
          "(in 12-month steps), weighting each group by the size of its smaller side.")
    compare(profiles, by_service, churn, monthly, "DSL vs fiber")
    print("The records show service type rather than measured speed. They cannot "
          "establish what would happen to churn if a customer upgraded to fiber.")


if __name__ == "__main__":
    main()
