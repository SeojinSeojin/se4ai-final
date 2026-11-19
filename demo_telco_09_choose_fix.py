"""Prioritize a retention discount and compare phone-line churn among seniors."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_03_remember import churn_rates
from demo_telco_07_blame import compare


DEMOGRAPHICS = {
    "SeniorCitizen": {1: "Senior citizens", 0: "Non-seniors"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(rows, columns, churn, monthly):
    candidates = []
    for name, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[columns[name]] == value
                     and isinstance(row[monthly], (int, float)) and row[monthly] > 0]
            if group:
                cost = 0.10 * sum(row[monthly] for row in group)
                left = sum(row[churn] == "Yes" for row in group)
                candidates.append((left / cost, label, len(group), left, cost))

    ranked = sorted(candidates, key=lambda item: item[0], reverse=True)
    _, label, _, _, _ = ranked[0]
    print("Who should get the 10% monthly discount?")
    print(f"Start with {label.lower()}. They had the most past departures per "
          "dollar it would cost to discount the entire group for one month.")
    print("We compared one demographic trait at a time. This ranking assumes the "
          "offer prevents the same share of would-be departures in every group.")
    print(f"{'Demographic':33} {'Customers':>9} {'Churn':>7} "
          f"{'Monthly cost':>13} {'Past departures per $1,000':>26}")
    for score, label, count, left, cost in ranked:
        print(f"{label:33} {count:9,} {left / count:7.1%} "
              f"${cost:12,.2f} {1_000 * score:26.1f}")
    print("The records lack discount-response history. Use a randomized pilot "
          "within the recommended group to measure how many departures the offer prevents.")


def assess_extra_line(rows, columns, churn, monthly):
    senior, phone, lines, tenure, contract, internet = (
        columns[name] for name in ("SeniorCitizen", "phoneService", "multipleLines",
                                    "tenure", "contract", "internetService")
    )
    seniors = [row for row in rows if row[senior] == 1 and row[phone] == "Yes"
               and row[lines] in ("Yes", "No")]
    print("\nHow much would a free extra line improve senior churn?")
    print("The improvement is unknown. The records show who already had multiple "
          "lines, with no record of a free-line offer.")
    churn_rates(seniors, lines, churn, {"No": "Seniors with one line",
                                       "Yes": "Seniors with multiple lines"})
    profiles = defaultdict(list)
    for row in seniors:
        if (isinstance(row[monthly], (int, float))
                and isinstance(row[tenure], (int, float))
                and all(row[at] not in ("?", "") for at in (contract, internet))):
            profiles[row[contract], row[internet], row[tenure] // 12].append(row)

    def split(group):
        return ([row for row in group if row[lines] == "No"],
                [row for row in group if row[lines] == "Yes"])

    print("We compared seniors on the same contract and internet service and in "
          "the same 12-month tenure band. Each group's weight reflects the "
          "number of customers on its smaller side.")
    compare(profiles, split, churn, monthly, "One line vs multiple lines")
    print("To measure the effect of a free line, randomly offer it to some "
          "seniors who currently have one line and compare churn with the rest "
          "over the same period.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    columns = {name: at for at, name in enumerate(next(source))}
    churn, monthly = (columns[name] for name in ("churn", "MonthlyCharges-"))
    rows = [row for row in source if row[churn] in ("Yes", "No")]
    choose_discount(rows, columns, churn, monthly)
    assess_extra_line(rows, columns, churn, monthly)


if __name__ == "__main__":
    main()
