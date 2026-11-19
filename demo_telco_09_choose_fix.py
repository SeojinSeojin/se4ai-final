"""Size a retention discount and compare churn by phone-line status."""
from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {0: "non-seniors", 1: "senior citizens"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {
        "Yes": "customers with dependents",
        "No": "customers without dependents",
    },
}


def churn_count(rows, churn):
    return sum(row[churn] == "Yes" for row in rows)


def discount_answer(rows, col):
    candidates = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[col[field]] == value]
            if not group or any(row[col["MonthlyCharges-"]] == "?" for row in group):
                continue
            cost = DISCOUNT * sum(row[col["MonthlyCharges-"]] for row in group)
            churners = churn_count(group, col["churn"])
            candidates.append((label, len(group), churners, cost))

    label, size, churners, cost = max(candidates, key=lambda group: group[2])
    efficient, _, efficient_churners, efficient_cost = max(
        candidates, key=lambda group: group[2] / group[3]
    )
    print("1. Who should get the 10% monthly discount?")
    print(f"   If you can cover the whole group, choose {label} to maximize "
          "the expected number of customers retained.")
    print(f"   This group had {churners:,} departures among {size:,} customers "
          f"({churners / size:.1%}). Offering everyone in the group the discount "
          f"would cost about ${cost:,.0f} per month at the recorded bills.")
    print(f"   To get the most expected retention per dollar, choose {efficient}. This group "
          f"had {efficient_churners:,} departures and would cost about "
          f"${efficient_cost:,.0f} per month to cover. It has the most historical "
          "departures per dollar of discount.")
    print("   These rankings compare one demographic characteristic at a time "
          "and assume the same proportional drop in churn in each group. "
          "The records do not show how customers respond to the discount.")


def senior_answer(rows, col):
    churn = col["churn"]
    seniors = [row for row in rows if row[col["SeniorCitizen"]] == 1]
    eligible = [
        row for row in seniors
        if row[col["phoneService"]] == "Yes" and row[col["multipleLines"]] == "No"
    ]
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    for row in seniors:
        lines = row[col["multipleLines"]]
        if row[col["phoneService"]] != "Yes" or lines not in ("No", "Yes"):
            continue
        tenure = row[col["tenure"]]
        contract = row[col["contract"]]
        internet = row[col["internetService"]]
        if "?" in (tenure, contract, internet):
            continue
        tenure_band = 0 if int(tenure) < 12 else 1 if int(tenure) < 36 else 2
        strata[contract, internet, tenure_band][lines].append(row)

    covered = baseline_churners = comparable_churners = 0
    for groups in strata.values():
        single, multiple = groups["No"], groups["Yes"]
        if min(len(single), len(multiple)) < 5:
            continue
        covered += len(single)
        baseline_churners += churn_count(single, churn)
        # Give each comparison the weight of its one-line customers.
        comparable_churners += len(single) * churn_count(multiple, churn) / len(multiple)

    print("\n2. Would a free additional line reduce senior churn?")
    print(f"   Overall senior churn was {churn_count(seniors, churn) / len(seniors):.1%}. "
          f"Among the {len(eligible):,} seniors with one phone line, it was "
          f"{churn_count(eligible, churn) / len(eligible):.1%}.")
    if covered:
        baseline = baseline_churners / covered
        comparison = comparable_churners / covered
        difference = comparison - baseline
        direction = "higher" if difference >= 0 else "lower"
        print(f"   Among {covered:,} of those {len(eligible):,} seniors with comparable "
              f"customers, churn was {baseline:.1%} with one line versus "
              f"{comparison:.1%} for seniors who already had multiple lines "
              f"({100 * abs(difference):.1f} percentage points {direction}). "
              "The comparison accounts for contract type, "
              "internet service, and time as a customer.")
    print("   The effect of a free line is unknown. To measure the improvement, "
          "randomly offer the free line to some eligible seniors and compare their "
          "churn over the same period with eligible seniors who received no offer.")


def main():
    data = ezr.csv(str(DATA))
    names = next(data)
    col = {name: index for index, name in enumerate(names)}
    rows = [row for row in data if row[col["churn"]] in ("Yes", "No")]
    discount_answer(rows, col)
    senior_answer(rows, col)


if __name__ == "__main__":
    main()
