"""Estimate how monthly prices and streaming add-ons relate to churn."""

import pandas as pd
from sklearn.linear_model import LinearRegression

from demo_telco_01_remember import DATA, SERVICES
from demo_telco_02_remember import MONTHLY_BILL
from demo_telco_04_remember_guess import PLAN_FIELDS
from demo_telco_06_blame import BILLING, DEMOGRAPHICS


STREAMING = ["streamingTV", "streamingMovies"]
CONTROLS = [*DEMOGRAPHICS, BILLING, "paymentMethod", "tenure_band"]


def within_bundle(customers, services, exposure):
    """Keep comparable bundles and remove each bundle's mean from the model inputs."""
    groups = customers.groupby([*services, "contract"], sort=False)
    varied = groups[exposure].transform("nunique").gt(1)
    bundle = groups.ngroup()[varied]
    fields = list(dict.fromkeys([*CONTROLS, "left", MONTHLY_BILL, exposure]))
    values = pd.get_dummies(
        customers.loc[varied, fields],
        columns=CONTROLS,
        dtype=float,
    )
    return values - values.groupby(bundle).transform("mean")


def model_coefficient(values, outcome, exposure, include_bill=False):
    fields = [name for name in values if name != outcome]
    if MONTHLY_BILL not in (outcome, exposure) and not include_bill:
        fields.remove(MONTHLY_BILL)
    model = LinearRegression().fit(values[fields], values[outcome])
    return model.coef_[fields.index(exposure)]


def main():
    customers = pd.read_csv(DATA, na_values="?")
    fields = list(dict.fromkeys([*SERVICES, *PLAN_FIELDS, *DEMOGRAPHICS, BILLING,
                                 "tenure", MONTHLY_BILL, "churn"]))
    customers[MONTHLY_BILL] = pd.to_numeric(customers[MONTHLY_BILL], errors="coerce")
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"]), fields].dropna()
    customers["left"] = customers["churn"].eq("Yes").astype(float)
    customers["tenure_band"] = pd.cut(customers["tenure"], [-1, 6, 12, 24, 48, float("inf")])

    prices = within_bundle(customers, SERVICES, MONTHLY_BILL)
    per_dollar = model_coefficient(prices, "left", MONTHLY_BILL)
    typical_gap = prices[MONTHLY_BILL].quantile(0.75) - prices[MONTHLY_BILL].quantile(0.25)
    print("How much does the monthly bill matter for people with the same services?")
    print(f"  Among {len(prices):,} customers with matching services and contracts and "
          "varying bills,")
    print(f"  a ${typical_gap:.2f} higher monthly bill was linked to "
          f"{100 * typical_gap * per_dollar:+.2f} percentage points in churn.")
    print("  That dollar gap is the middle-half spread after subtracting each group's average bill.")

    eligible = customers.loc[customers[STREAMING].isin(["Yes", "No"]).all(axis=1)].copy()
    eligible["streams"] = eligible[STREAMING].eq("Yes").any(axis=1).astype(float)
    other_services = [name for name in SERVICES if name not in STREAMING]
    streaming = within_bundle(eligible, other_services, "streams")
    premium = model_coefficient(streaming, MONTHLY_BILL, "streams")
    overall = model_coefficient(streaming, "left", "streams")
    equal_bill = model_coefficient(streaming, "left", "streams", include_bill=True)

    print("\nDo streaming add-ons help customers stay once the bill is factored in?")
    print(f"  Among {len(streaming):,} internet customers with matching contracts and other services,")
    print(f"  customers with TV or movie streaming paid ${premium:.2f} more per month on average.")
    print(f"  Churn with streaming versus neither add-on was {100 * overall:+.2f} percentage points")
    print(f"  at the bills customers paid and {100 * equal_bill:+.2f} points at the same modeled bill.")
    print(f"  Accounting for the monthly bill shifted the streaming comparison by "
          f"{100 * (overall - equal_bill):.2f} percentage points.")
    print("\n  Both comparisons account for time as a customer, demographics and billing preferences.")
    print("  Treat the same-bill comparison cautiously. Streaming usually comes with a higher bill,")
    print("  so the model has limited opportunities to compare similar plans at the same price.")
    print("  These records show associations. Test any pricing or streaming offer on a small group")
    print("  before spending the retention budget on a wider rollout.")


if __name__ == "__main__":
    main()
