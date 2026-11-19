"""Compare long-tenure customers and examine paperless billing in higher-risk groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = ["SeniorCitizen", "partner", "dependents"]
BILLING = "paperlessBilling"
NUMERIC_CONTROLS = ["tenure", "MonthlyCharges-"]
PLAN_CONTROLS = ["contract", "internetService", "paymentMethod"]
PROFILE_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "paymentMethod": "Payment method",
    BILLING: "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "partner": "Partner",
    "dependents": "Dependents",
}


def describe_long_tenure(data):
    leavers = data[data["churn"].eq(1) & data["tenure"].between(36, 59)]
    stayers = data[data["churn"].eq(0) & data["tenure"].ge(60)]
    print("1. What sets customers who left after several years apart?")
    print(f"   Compared {len(leavers):,} customers who left after 36–59 months "
          f"with {len(stayers):,} customers still with the company after 60+ months.")
    print("   Largest gaps in customer characteristics (leavers vs longer-tenure stayers):")
    gaps = []
    for column, label in PROFILE_FIELDS.items():
        left = leavers[column].value_counts(normalize=True)
        stayed = stayers[column].value_counts(normalize=True)
        difference = left.subtract(stayed, fill_value=0)
        value = difference.abs().idxmax()
        display = {"0": "No", "1": "Yes"}.get(value, value.replace("_", " "))
        gaps.append((abs(difference[value]), label, display, left.get(value, 0),
                     stayed.get(value, 0)))
    for _, label, value, left, stayed in sorted(gaps, reverse=True)[:5]:
        print(f"   - {label}, {value.lower()}: {left:.1%} vs {stayed:.1%}.")
    left_charge = leavers["MonthlyCharges-"].median()
    stayed_charge = stayers["MonthlyCharges-"].median()
    print(f"   Median monthly bill: ${left_charge:.2f} vs ${stayed_charge:.2f}.")
    print("   The groups are at different points in their customer lifetime, so these "
          "differences can reflect tenure or plan choices as well as churn.")


def billing_estimate(group, rng):
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                OneHotEncoder(handle_unknown="ignore"))
    controls = ColumnTransformer([
        ("numeric", numeric, NUMERIC_CONTROLS),
        ("plan", categorical, PLAN_CONTROLS),
    ], sparse_threshold=0)
    plan = controls.fit_transform(group)
    paperless = np.column_stack((np.ones(len(group)), plan))
    paper = np.column_stack((np.zeros(len(group)), plan))
    observed = np.column_stack((group[BILLING].eq("Yes"), plan))
    churn = group["churn"].to_numpy()

    def adjusted_rates(rows):
        model = LogisticRegression(solver="liblinear").fit(observed[rows], churn[rows])
        yes = model.predict_proba(paperless[rows])[:, 1].mean()
        no = model.predict_proba(paper[rows])[:, 1].mean()
        return yes, no

    yes, no = adjusted_rates(np.arange(len(group)))
    gaps = []
    for _ in range(500):
        rows = rng.integers(len(group), size=len(group))
        if np.unique(churn[rows]).size == 2:
            sampled_yes, sampled_no = adjusted_rates(rows)
            gaps.append(sampled_yes - sampled_no)
    low, high = np.percentile(gaps, [2.5, 97.5])
    return yes, no, low, high


def describe_billing(data):
    discovery, comparison = train_test_split(data, test_size=0.5, random_state=42,
                                             stratify=data["churn"])
    risk_model = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression())
    risk_model.fit(discovery[DEMOGRAPHICS], discovery["churn"])
    profiles = discovery.groupby(DEMOGRAPHICS)[BILLING].value_counts().unstack(fill_value=0)
    profiles = profiles.loc[(profiles[["Yes", "No"]] >= 25).all(axis=1)].reset_index()
    profiles["risk"] = risk_model.predict_proba(profiles[DEMOGRAPHICS])[:, 1]
    baseline = discovery["churn"].mean()

    print("\n2. Is paperless billing linked to churn in higher-risk demographics?")
    print(f"   Higher risk means predicted churn above the company-wide discovery rate "
          f"({baseline:.1%}), using age group, partner status and dependents alone.")
    print("   Groups needed at least 25 customers using each billing option in the "
          "discovery half. The comparisons below use the other half of the data.")
    rng = np.random.default_rng(42)
    clear_increases = []
    for _, profile in profiles[profiles["risk"].gt(baseline)].sort_values(
        "risk", ascending=False
    ).iterrows():
        matches = comparison[DEMOGRAPHICS].eq(profile[DEMOGRAPHICS]).all(axis=1)
        group = comparison.loc[matches & comparison[BILLING].isin(["Yes", "No"])]
        observed = group.groupby(BILLING)["churn"].agg(["mean", "size"])
        senior = "Seniors" if profile["SeniorCitizen"] == "1" else "Non-seniors"
        partner = "with a partner" if profile["partner"] == "Yes" else "without a partner"
        dependents = "with dependents" if profile["dependents"] == "Yes" else "without dependents"
        yes, no, low, high = billing_estimate(group, rng)
        label = f"{senior} {partner} and {dependents}"
        print(f"   - {label}")
        print(f"     Observed churn: {observed.loc['Yes', 'mean']:.1%} paperless "
              f"({observed.loc['Yes', 'size']} customers) vs "
              f"{observed.loc['No', 'mean']:.1%} paper ({observed.loc['No', 'size']} customers).")
        print(f"     Adjusted churn: {yes:.1%} vs {no:.1%}. Estimated gap "
              f"{100 * (yes - no):+.1f} percentage points "
              f"(95% interval {100 * low:+.1f} to {100 * high:+.1f}).")
        if low > 0:
            clear_increases.append(label.lower())
        if low <= 0 <= high:
            print("     The interval includes zero, so the direction of the gap is uncertain.")
    print("   Adjusted estimates compare the two billing options for the same mix of "
          "tenure, monthly charges, contract, internet service and payment method.")
    if clear_increases:
        print("   The clearest evidence of higher churn with paperless billing was for "
              + "; ".join(clear_increases) + ".")
    print("   These records cannot establish whether changing billing would change churn.")


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"], keep_default_na=False)
    data = data.loc[:, ~data.columns.str.endswith("X")].dropna(subset=["churn"]).copy()
    # Tenure is recorded as a count despite the lowercase MOOT header.
    for column in ["tenure", *[name for name in data if name[0].isupper()]]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["SeniorCitizen"] = data["SeniorCitizen"].astype("Int64").astype(str)
    data["churn"] = data["churn"].map({"Yes": 1, "No": 0})
    describe_long_tenure(data)
    describe_billing(data)


if __name__ == "__main__":
    main()
