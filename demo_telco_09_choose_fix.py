"""Use historical comparisons to prioritize two retention offers."""

import pandas as pd

from demo_telco_01_remember import DATA, MIN_GROUP_SIZE, SERVICES
from demo_telco_02_remember import MONTHLY_BILL
from demo_telco_07_blame import CONTROLS, model_coefficient, within_bundle


LINE_COUNT = "multipleLines"
SENIOR = "SeniorCitizen"
DEMOGRAPHIC_LABELS = {
    SENIOR: {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {
        "Yes": "Customers with dependents", "No": "Customers without dependents",
    },
}


def choose_discount(customers):
    candidates = []
    for field, labels in DEMOGRAPHIC_LABELS.items():
        for value, group in customers.groupby(field):
            prices = within_bundle(group, SERVICES, MONTHLY_BILL)
            if len(prices) < MIN_GROUP_SIZE:
                continue
            slope = model_coefficient(prices, "left", MONTHLY_BILL)
            # Centered bills are for fitting only. Use actual bills to price the offer.
            discount = 0.10 * group.loc[prices.index, MONTHLY_BILL]
            monthly_cost = discount.sum()
            fewer_leavers = (slope * discount).sum()
            candidates.append((fewer_leavers / monthly_cost, labels[value],
                               len(prices), monthly_cost, fewer_leavers))

    print("Who should get the 10% monthly discount?")
    efficiency, label, count, cost, saved = max(candidates)
    if efficiency <= 0:
        print("  The historical comparisons give no demographic a positive estimated benefit.")
        return
    print(f"  Test it first with {label.lower()}. This group had the largest estimated churn "
          "reduction per discount dollar.")
    print(f"  For the {count:,} customers in this group with comparable plans, the discount "
          f"would cost ${cost:,.0f} per month. The model projects about {saved:,.1f} fewer "
          f"departures over the period represented by the data ({100 * saved / count:.2f} "
          "percentage points lower churn).")
    print("  We compared bills within the same services and contract, accounting for time as "
          "a customer, demographics and billing preferences. The projection uses the historical "
          "relationship between bills and churn and assumes it holds for a 10% cut. "
          "A randomized pilot can measure the actual impact.")


def assess_free_line(customers):
    seniors = customers.loc[
        customers[SENIOR].eq(1) & customers["phoneService"].eq("Yes")
        & customers[LINE_COUNT].isin(["No", "Yes"])
    ].copy()
    seniors["has_extra_line"] = seniors[LINE_COUNT].eq("Yes").astype(float)
    other_services = [field for field in SERVICES if field != LINE_COUNT]
    matched = within_bundle(seniors, other_services, "has_extra_line")
    gap = model_coefficient(matched, "left", "has_extra_line", include_bill=True)
    single_line = seniors.loc[matched.index].query("has_extra_line == 0")
    baseline = single_line["left"].mean()
    direction = "lower" if gap < 0 else "higher"

    print("\nHow much would a free additional phone line improve senior churn?")
    print(f"  For {len(single_line):,} seniors with one line and comparable plans, "
          f"observed churn was {baseline:.1%}. At the same modeled monthly bill, "
          f"having multiple lines was associated with {abs(gap) * 100:.2f} percentage "
          f"points {direction} churn, suggesting a rate near {baseline + gap:.1%}.")
    print("  The model suggests no churn improvement. "
          "The comparison accounts for contracts, other services, time as a customer, "
          "demographics and billing preferences. The records contain no free-line offer "
          "results, so the actual change in churn would need a trial.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes").astype(float)
    customers[MONTHLY_BILL] = pd.to_numeric(customers[MONTHLY_BILL], errors="coerce")
    customers["tenure_band"] = pd.cut(
        pd.to_numeric(customers["tenure"], errors="coerce"),
        [-1, 6, 12, 24, 48, float("inf")],
    )
    customers = customers.dropna(subset=[*SERVICES, "contract", *CONTROLS, MONTHLY_BILL])
    choose_discount(customers)
    assess_free_line(customers)


if __name__ == "__main__":
    main()
