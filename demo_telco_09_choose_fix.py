"""Compare retention offers using the historical Telco customer records."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
SCENARIO_CHURN_REDUCTION = 0.10

DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {0: "Non-senior customers", 1: "Senior citizens"},
    "partner": {"No": "Customers without a partner", "Yes": "Customers with a partner"},
    "dependents": {"No": "Customers without dependents", "Yes": "Customers with dependents"},
}


def load_customers():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    columns = {name: header.index(name) for name in (
        *DEMOGRAPHICS, "MonthlyCharges-", "churn", "phoneService", "multipleLines",
        "tenure", "contract", "internetService",
    )}
    # Load just the fields used by the offers. Treat blanks as missing too.
    projected = (
        [row[i] if row[i] != "" else "?" for i in columns.values()] for row in rows
    )
    table = ezr.Tbl(iter_rows(columns, projected))
    return [dict(zip(table.names, row)) for row in table.rows if row[table.names.index("churn")] in ("Yes", "No")]


def iter_rows(columns, rows):
    yield list(columns)
    yield from rows


def recommend_discount(customers):
    results = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in customers
                     if row[field] == value and row["MonthlyCharges-"] != "?"]
            if not group:
                continue
            bills = ezr.adds((row["MonthlyCharges-"] for row in group),
                            ezr.Num("MonthlyCharges-"))
            cost = DISCOUNT * bills.mu * bills.n
            churners = sum(row["churn"] == "Yes" for row in group)
            saved = SCENARIO_CHURN_REDUCTION * churners
            if cost > 0:
                results.append((saved / cost, label, len(group), churners, cost, saved))

    results.sort(reverse=True)
    _, label, size, churners, cost, saved = results[0]
    print("10% monthly discount")
    print(f"  Start with {label.lower()}. Among the demographic groups compared,")
    print("  this group has the most recorded departures per dollar of monthly discount.")
    print(f"  {churners:,} of {size:,} customers in this group left ({churners / size:.1%}).")
    print(f"  Offering the discount to the whole group would cost ${cost:,.0f} per month.")
    print(f"  If the offer prevented {SCENARIO_CHURN_REDUCTION:.0%} of the departures")
    print(f"  represented in these records, about {saved:,.0f} customers would stay,")
    print(f"  at ${cost / saved:,.0f} in monthly discounts per customer retained.")
    _, runner_up, _, _, next_cost, next_saved = results[1]
    print(f"  The next-best group, {runner_up.lower()}, would cost")
    print(f"  ${next_cost / next_saved:,.0f} per customer retained under the same assumption.")
    print("  The 10% reduction in departures is illustrative. The records contain no")
    print("  discount trial, so the ranking assumes the same proportional response")
    print("  in each group. If the budget covers only a subset, start with a random")
    print("  sample in this group and compare churn with a group offered the usual price.")


def assess_free_line(customers):
    # Existing seniors with one line are the target. Compare within groups
    # with the same contract, internet service and similar account age.
    eligible = [row for row in customers if row["SeniorCitizen"] == 1
                and row["phoneService"] == "Yes" and row["multipleLines"] in ("No", "Yes")]
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    for row in eligible:
        tenure, contract, internet = (row[key] for key in ("tenure", "contract", "internetService"))
        if "?" in (tenure, contract, internet):
            continue
        age_band = sum(tenure >= cutoff for cutoff in (6, 12, 24, 48))
        strata[contract, internet, age_band][row["multipleLines"]].append(row["churn"] == "Yes")

    targets = sum(row["multipleLines"] == "No" for row in eligible)
    matched = left = 0
    expected = 0.0
    for group in strata.values():
        one_line, multiple = group["No"], group["Yes"]
        if one_line and multiple:
            matched += len(one_line)
            left += sum(one_line)
            expected += len(one_line) * sum(multiple) / len(multiple)

    print("\nFree additional phone line for senior citizens")
    if not matched:
        print("  The records contain no comparable groups of seniors with one and multiple lines.")
        return
    current_rate = left / matched
    comparison_rate = expected / matched
    improvement = 100 * (current_rate - comparison_rate)
    print(f"  Historical churn was {current_rate:.1%} among comparable seniors with")
    print(f"  one line and {comparison_rate:.1%} among seniors with multiple lines after")
    print("  adjusting for contract type, internet service and account age.")
    print(f"  That is {abs(improvement):.1f} percentage points "
          f"{'lower' if improvement >= 0 else 'higher'} for customers with multiple lines.")
    print(f"  The comparison covered {matched:,} of {targets:,} seniors with one line.")
    print("  The improvement from a free-line offer is unknown. Customers chose their")
    print("  existing plans, and the records do not track a free-line offer.")
    print("  A randomized offer to seniors with one line would measure the actual change.")


if __name__ == "__main__":
    customers = load_customers()
    recommend_discount(customers)
    assess_free_line(customers)
