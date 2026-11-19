"""Choose a discount trial group and compare phone-line churn among seniors."""

from collections import defaultdict
from pathlib import Path

import ezr
from demo_telco_01_remember import tenure_band
from demo_telco_03_remember import print_rates
from demo_telco_08_blame import churn_by, rate


DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def choose_discount(rows, columns):
    churn, monthly = (columns[name] for name in ("churn", "MonthlyCharges-"))
    billed = [row for row in rows if row[monthly] != "?"]
    options = []
    for field, labels in DEMOGRAPHICS.items():
        index = columns[field]
        outcomes = churn_by(billed, churn, lambda row: row[index])
        for value, title in labels.items():
            cost = 0.10 * sum(row[monthly] for row in billed if row[index] == value)
            if cost > 0:
                options.append((outcomes[value]["Yes"] / cost, title, cost, outcomes[value]))

    print("Who should get the 10% monthly discount?")
    if not options:
        print("There are too few records with known demographics and bills to pick a group.")
        return

    _, title, cost, counts = max(options)
    print(f"Start with {title.lower()}. In the file, {counts['Yes']:,} of "
          f"{sum(counts.values()):,} left ({rate(counts):.1%}). Giving the whole group "
          f"10% off would cost ${cost:,.2f} for one month at the recorded bills.")
    print("This group had the most past departures per dollar of discount among the "
          "age, gender, partner and dependent groups considered. That makes it the "
          "first group to test if the discount prevents a similar share of departures "
          "in each group.")
    print("The records contain no discount trial. Use a randomly selected group on "
          "regular pricing to measure how many departures the offer actually prevents.")


def compare_senior_lines(rows, columns):
    senior, lines, churn = (columns[name] for name in ("SeniorCitizen", "multipleLines", "churn"))
    seniors = [row for row in rows if row[senior] == 1 and row[lines] in ("No", "Yes")]
    counts = churn_by(seniors, churn, lambda row: row[lines])

    print("\nHow much might a free second line reduce senior churn?")
    print_rates((title, counts[value]) for value, title in (
        ("No", "Seniors with one line"), ("Yes", "Seniors with multiple lines"),
    ))

    # Compare customers within each profile, using the one-line mix as weights.
    contract, tenure, internet = (columns[name] for name in
                                  ("contract", "tenure", "internetService"))
    profiles = defaultdict(list)
    for row in seniors:
        if "?" not in (row[contract], row[tenure], row[internet]):
            profiles[row[contract], tenure_band(row[tenure]), row[internet]].append(row)

    matched = single_left = multiple_left = 0
    for group in profiles.values():
        outcomes = churn_by(group, churn, lambda row: row[lines])
        if outcomes["No"] and outcomes["Yes"]:
            weight = sum(outcomes["No"].values())
            matched += weight
            single_left += outcomes["No"]["Yes"]
            multiple_left += weight * rate(outcomes["Yes"])

    if matched:
        single, multiple = single_left / matched, multiple_left / matched
        gap = (multiple - single) * 100
        print(f"For {matched:,} of {sum(counts['No'].values()):,} one-line seniors, "
              "we could compare customers with the same contract and internet service "
              f"and similar tenure. Churn was {single:.1%} for one line and "
              f"{multiple:.1%} for multiple lines, using the one-line group's mix.")
        print(f"That is {abs(gap):.1f} percentage points "
              f"{'higher' if gap >= 0 else 'lower'} for multiple lines.")
    print("The effect of offering the extra line for free is unknown. The file "
          "records how many lines customers had. A trial among seniors with one "
          "line would measure the effect of the free offer.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    records = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(records))}
    rows = [row for row in records if row[columns["churn"]] in ("Yes", "No")]
    choose_discount(rows, columns)
    compare_senior_lines(rows, columns)


if __name__ == "__main__":
    main()
