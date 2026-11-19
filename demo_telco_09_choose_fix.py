"""Compare a targeted discount and an extra-line offer using telco churn data."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    names[names.index("customerID")] = "customerIDX"
    return ezr.Tbl(clean_rows(names, rows))


def clean_rows(names, rows):
    yield names
    for row in rows:
        yield ["?" if value == "" else value for value in row]


def discount(customers, column):
    discount_fraction = 0.10
    assumed_churn_reduction = 0.10
    print("1. Who should get the 10% monthly discount?")
    print("I compared seniors and non-seniors by potential saves per dollar.")
    results = []
    for senior_flag, label in ((1, "Seniors"), (0, "Non-seniors")):
        group = [
            row for row in customers
            if row[column["SeniorCitizen"]] == senior_flag
            and row[column["MonthlyCharges-"]] != "?"
        ]
        churned = sum(row[column["churn"]] == "Yes" for row in group)
        monthly_cost = discount_fraction * sum(row[column["MonthlyCharges-"]] for row in group)
        expected_saves = assumed_churn_reduction * churned
        results.append((expected_saves / monthly_cost * 1000, label))
        print(
            f"  {label}: {len(group):,} customers, {churned / len(group):.1%} historical churn, "
            f"${monthly_cost:,.0f}/month to offer it to everyone, "
            f"about {expected_saves:.0f} potential saves in the illustration."
        )

    print("  Illustration: the offer prevents 1 in 10 would-be departures in either group.")
    for saves_per_thousand, label in sorted(results, reverse=True):
        print(f"  {label}: {saves_per_thousand:.1f} potential saves per $1,000 of monthly discounts.")
    winner = max(results)[1]
    print(
        f"  Test the discount with {winner.lower()} first. Randomly hold back the offer "
        "for some eligible customers to measure how many departures it actually prevents. "
        "The historical data contain no discount-offer outcomes."
    )


def extra_line(customers, column):
    seniors = [row for row in customers if row[column["SeniorCitizen"]] == 1]
    # Compare existing single-line and multiline customers on similar plans and tenure.
    strata = defaultdict(lambda: {lines: ezr.Sym("churn") for lines in ("No", "Yes")})
    eligible = 0
    for row in seniors:
        lines = row[column["multipleLines"]]
        if row[column["phoneService"]] != "Yes" or lines not in ("No", "Yes"):
            continue
        eligible += lines == "No"
        tenure = row[column["tenure"]]
        contract = row[column["contract"]]
        internet = row[column["internetService"]]
        if "?" in (tenure, contract, internet):
            continue
        tenure_band = 0 if tenure < 12 else 1 if tenure < 36 else 2
        outcome = row[column["churn"]]
        ezr.add(strata[contract, internet, tenure_band][lines], outcome)

    matched = observed_churn = 0
    estimated_churn = 0.0
    for groups in strata.values():
        single, multiple = groups["No"], groups["Yes"]
        if single.n and multiple.n:
            matched += single.n
            observed_churn += single.has.get("Yes", 0)
            estimated_churn += single.n * multiple.has.get("Yes", 0) / multiple.n

    print("\n2. How much might a free additional phone line reduce senior churn?")
    baseline = sum(row[column["churn"]] == "Yes" for row in seniors) / len(seniors)
    print(f"  Historical churn was {baseline:.1%} across {len(seniors):,} seniors.")
    if not matched:
        print("  There were no comparable single-line and multiline senior customers.")
        return

    difference = observed_churn - estimated_churn
    direction = "lower" if difference >= 0 else "higher"
    print(
        f"  Among {matched:,} of {eligible:,} senior single-line customers with a comparison, "
        f"churn was {observed_churn / matched:.1%}. The comparable multiline rate was "
        f"{estimated_churn / matched:.1%}, or {100 * abs(difference) / matched:.1f} "
        f"percentage points {direction} after accounting for contract type, "
        "internet service and tenure."
    )
    print(
        f"  If the offer reproduced that difference for those {matched:,} customers "
        f"and everyone else's churn stayed the same, overall senior churn would be "
        f"{baseline - difference / len(seniors):.1%} "
        f"({100 * abs(difference) / len(seniors):.1f} percentage points {direction})."
    )
    print(
        "  This comparison uses customers' existing lines. The data contain no free-line "
        "offer or take-up outcomes, so the actual effect is unknown. A randomized offer "
        "to senior single-line customers would measure it."
    )


def main():
    table = load_customers()
    column = {name: index for index, name in enumerate(table.names)}
    customers = [row for row in table.rows if row[column["churn"]] in ("Yes", "No")]
    discount(customers, column)
    extra_line(customers, column)


if __name__ == "__main__":
    main()
