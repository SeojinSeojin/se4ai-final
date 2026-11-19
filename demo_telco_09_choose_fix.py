"""Compare a monthly discount and a free additional line as churn scenarios."""

import pandas as pd

from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BASE_SERVICES, CONTROLS, STREAMING, mean_risk

SERVICES = BASE_SERVICES + STREAMING
SENIOR = "SeniorCitizen"
LINES = "multipleLines"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    SENIOR: {1: "Senior citizens", 0: "Non-senior customers"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def print_discount(customers, left):
    bundles = customers.groupby(SERVICES).ngroup()
    bills = customers[BILL].groupby(bundles)
    # Learn the price association from variation within the same service bundle.
    usable = bills.transform("size").ge(10) & bills.transform("nunique").gt(1)
    training = customers.loc[usable, CONTROLS + [BILL]].assign(
        bundle=bundles[usable].astype(str)
    )
    model = fit_churn(training, left[usable])
    profiles = customers[CONTROLS + [BILL]].assign(bundle=bundles.astype(str))
    savings = profiles[BILL] * DISCOUNT
    # An unseen bundle has no estimated baseline. Use observed bundles for scoring.
    profiles = profiles[profiles["bundle"].isin(training["bundle"])]
    before = model.predict_proba(profiles)[:, 1]
    after = model.predict_proba(profiles.assign(**{BILL: profiles[BILL] * (1 - DISCOUNT)}))[:, 1]
    reductions = pd.Series(before - after, index=profiles.index)
    results = []
    for field, groups in DEMOGRAPHICS.items():
        for value, label in groups.items():
            members = customers.index[customers[field].eq(value)]
            scored = reductions.reindex(members).dropna()
            # Charge the full group budget, crediting only customers we can score.
            cost = savings.loc[members].sum()
            results.append((scored.sum() / cost, label, len(members), len(scored),
                            cost, scored.sum(), scored.mean()))

    print("Who should get the 10% monthly discount?")
    print("  With a limited budget, I ranked groups by estimated departures avoided per $1,000")
    print("  of monthly discounts. Each offer covers one group defined by age, gender,")
    print("  partner status or dependent status.")
    results.sort(reverse=True)
    for efficiency, label, count, scored, cost, avoided, rate in results:
        print(f"  {label} | {1_000 * efficiency:.2f} per $1,000 | {avoided:.1f} fewer departures"
              f" | ${cost:,.0f}/month")
    _, label, count, scored, cost, avoided, rate = results[0]
    print(f"  Start with {label.lower()} in a pilot. A full rollout to {count:,} customers")
    print(f"  would cost ${cost:,.0f} per month. The model projects {avoided:.1f} fewer departures")
    print(f"  in a churn period like the one in the file, a {rate * 100:.2f}-point drop among")
    print(f"  the {scored:,} customers in service bundles with enough price data to model.")
    print("  The model uses historical price differences within the same service bundles.")
    print("  The file has no discount outcomes, so a pricing trial is needed to measure the benefit.")


def print_free_line(customers, left):
    seniors = customers.loc[customers[SENIOR].eq(1) & customers["phoneService"].eq("Yes")
                            & customers[LINES].isin(["Yes", "No"])]
    features = seniors[CONTROLS + SERVICES + [BILL]].drop(columns=[SENIOR, "phoneService"])
    eligible = features.loc[features[LINES].eq("No")]
    model = fit_churn(features, left.loc[features.index])
    before = mean_risk(model, eligible)
    after = mean_risk(model, eligible, **{LINES: "Yes"})
    change = 100 * (after - before)
    direction = "increase" if change >= 0 else "decrease"
    print("\nWould a free additional phone line reduce senior churn?")
    print(f"  For {len(eligible):,} seniors with exactly one line, the model estimates churn")
    print(f"  of {before:.1%} today and {after:.1%} with a second line at the same monthly bill")
    print(f"  ({abs(change):.2f} percentage points of {direction}, assuming full uptake).")
    senior_count = customers[SENIOR].eq(1).sum()
    print(f"  Across all {senior_count:,} seniors, that is {change * len(eligible) / senior_count:+.2f}"
          " percentage points if only eligible customers change.")
    print("  This compares seniors with similar recorded plans, bills and account details.")
    print("  The file has no free-line offers, so the actual change and uptake are unknown.")


def main():
    customers = pd.read_csv(DATA, na_values="?").rename(columns={"tenure": "Tenure"})
    numeric = ["Tenure", SENIOR, BILL]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(
        subset=SERVICES + [BILL]
    )
    symbolic = [column for column in CONTROLS if column[0].islower()]
    customers = customers.fillna(dict.fromkeys(symbolic, "Unknown"))
    left = customers["churn"].eq("Yes")
    print_discount(customers, left)
    print_free_line(customers, left)


if __name__ == "__main__":
    main()
