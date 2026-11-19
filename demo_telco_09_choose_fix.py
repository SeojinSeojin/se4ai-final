"""Compare retention offer targets using the historical telco snapshot."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {0: "Non-seniors", 1: "Seniors"},
    "partner": {"No": "Customers without a partner", "Yes": "Customers with a partner"},
    "dependents": {
        "No": "Customers without dependents",
        "Yes": "Customers with dependents",
    },
}


def churn_count(customers):
    return sum(customer["churn"] == "Yes" for customer in customers)


def compare_discount_targets(customers):
    candidates = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [
                customer for customer in customers
                if customer[field] == value
                and isinstance(customer["MonthlyCharges-"], (int, float))
            ]
            monthly_cost = sum(customer["MonthlyCharges-"] for customer in group) * 0.10
            if monthly_cost:
                churned = churn_count(group)
                candidates.append((churned / monthly_cost, label, len(group), churned, monthly_cost))
    candidates.sort(reverse=True)

    print("1. Who should get the 10% monthly discount?")
    print(f"Start by testing it with {candidates[0][1].lower()}.")
    print("Each option below is one demographic group. Groups can overlap.")
    print(f"{'Group':30} {'Customers':>9} {'Churn':>7} {'Cost/month':>12} {'Churned per $1k':>16}")
    for score, label, count, churned, cost in candidates:
        print(f"{label:30} {count:9,} {churned / count:7.1%} ${cost:11,.0f} {score * 1000:16.1f}")
    print(
        "The ranking uses past churn per $1,000 of monthly discounts. It favors groups "
        "that reach more customers at risk per dollar, assuming the offer prevents the "
        "same share of would-be churn in each group. Actual saves are unknown."
    )
    print(
        "Costs assume everyone in the group gets the discount at their current bill. "
        "If the full group is too expensive, test with a randomly selected subset and "
        "compare churn with a randomly selected group that keeps its current price."
    )


def compare_senior_lines(customers):
    eligible = [
        customer for customer in customers
        if customer["SeniorCitizen"] == 1 and customer["phoneService"] == "Yes"
        and customer["multipleLines"] in ("No", "Yes")
    ]
    single = [customer for customer in eligible if customer["multipleLines"] == "No"]
    multiple = [customer for customer in eligible if customer["multipleLines"] == "Yes"]
    single_rate = churn_count(single) / len(single)
    multiple_rate = churn_count(multiple) / len(multiple)

    # Compare within similar account groups, weighting by the single-line
    # seniors who could receive the offer. Use only groups with both line types.
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    for customer in eligible:
        tenure = customer["tenure"]
        contract = customer["contract"]
        internet = customer["internetService"]
        if not isinstance(tenure, (int, float)) or "?" in (contract, internet):
            continue
        key = (contract, internet, min(int(tenure) // 12, 5))
        strata[key][customer["multipleLines"]].append(customer)

    covered = 0
    weighted_gap = 0.0
    for group in strata.values():
        before, comparison = group["No"], group["Yes"]
        if before and comparison:
            covered += len(before)
            weighted_gap += len(before) * churn_count(comparison) / len(comparison)
            weighted_gap -= churn_count(before)

    print("\n2. How much would a free extra line reduce senior churn?")
    print("The expected reduction is unknown because the records do not track this offer.")
    print(
        f"Among seniors with phone service, {churn_count(single)} of {len(single)} "
        f"single-line customers churned ({single_rate:.1%}), versus "
        f"{churn_count(multiple)} of {len(multiple)} with multiple lines "
        f"({multiple_rate:.1%}). The multiple-line rate was "
        f"{(multiple_rate - single_rate) * 100:+.1f} percentage points higher "
        "in the raw comparison."
    )
    if covered:
        print(
            "Comparing seniors with similar tenure, contract and internet service, "
            f"the multiple-line rate differed by {100 * weighted_gap / covered:+.1f} "
            f"percentage points. This comparison covered {covered} of "
            f"{len(single)} single-line seniors."
        )
    print(
        "To measure the effect of a free line, randomly offer it to some single-line "
        "seniors and compare their churn over the same period with seniors who "
        "were randomly assigned to keep their current plan."
    )


def main():
    source = ezr.csv(str(DATA))
    headers = next(source)
    table = ezr.Tbl(
        [headers, *([value if value != "" else "?" for value in row] for row in source)]
    )
    customers = [dict(zip(table.names, row)) for row in table.rows]
    known_churn = [customer for customer in customers if customer["churn"] in ("Yes", "No")]
    compare_discount_targets(known_churn)
    compare_senior_lines(known_churn)


if __name__ == "__main__":
    main()
