"""Compare long-tenure customers and assess billing within high-risk groups."""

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
NUMERIC = ["tenure", "MonthlyCharges-"]
CATEGORICAL = ["gender", "contract", "internetService", "paymentMethod"]


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"], dtype=str)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers:
        if name[0].isupper() or name == "tenure":
            # Tenure is a month count even though its MOOT header is lowercase.
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    customers = customers[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    return customers


def share(series, value):
    known = series.dropna()
    return f"{known.eq(value).mean():.0%} ({known.eq(value).sum():,}/{len(known):,})"


def explain_long_tenure(customers):
    departed = customers[customers["left"] & customers["tenure"].ge(36)]
    stayed = customers[~customers["left"] & customers["tenure"].ge(60)]
    print("1. What separates long-time customers who leave from those still with us?")
    print(
        f"   {len(departed):,} customers left after at least 3 years "
        f"(median {departed['tenure'].median():.0f} months). "
        f"{len(stayed):,} were still with us after at least 5 years "
        f"(median {stayed['tenure'].median():.0f} months)."
    )
    print("   Among customers with a recorded value, the shares for leavers and stayers were:")
    for label, column, value in [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Electronic check", "paymentMethod", "Electronic_check"),
    ]:
        print(f"   - {label}, {share(departed[column], value)} vs {share(stayed[column], value)}.")
    charge = "MonthlyCharges-"
    print(f"   - Median monthly bill, ${departed[charge].median():.2f} vs ${stayed[charge].median():.2f}.")
    five_year_leavers = departed[departed["tenure"].ge(60)]
    print(
        f"   Among the {len(five_year_leavers):,} who left after at least 5 years, "
        f"{share(five_year_leavers['contract'], 'Month_to_month')} were month-to-month. "
        "That makes month-to-month customers a practical first group for limited outreach. "
        "These are snapshot comparisons, so we cannot tell how long active customers will stay."
    )


def billing_difference(features, outcome, paper, paperless, indices):
    model = LogisticRegression(max_iter=500)
    model.fit(features[indices], outcome[indices])
    return (model.predict_proba(paperless)[:, 1] - model.predict_proba(paper)[:, 1]).mean()


def explain_billing(customers):
    eligible = customers.dropna(subset=DEMOGRAPHICS)
    discovery, assessment = train_test_split(
        eligible, test_size=0.6, random_state=42, stratify=eligible["left"]
    )
    groups = discovery.groupby(DEMOGRAPHICS)["left"].agg(["size", "mean"])
    high_risk = groups[groups["size"].ge(100)].nlargest(2, "mean")

    print("\n2. Is paperless billing linked to higher churn in high-risk demographic groups?")
    print(
        "   We used 40% of the records to find the two groups with the highest churn, "
        "among age-status, partner and dependent groups with at least 100 records. "
        "We compared billing in the remaining 60%."
    )
    rng = np.random.default_rng(42)
    for (senior, partner, dependents), group in high_risk.iterrows():
        mask = (
            assessment["SeniorCitizen"].eq(senior)
            & assessment["partner"].eq(partner)
            & assessment["dependents"].eq(dependents)
            & assessment[BILLING].isin(["Yes", "No"])
        )
        cohort = assessment.loc[mask].copy()
        description = (
            f"{'Seniors' if senior else 'Non-seniors'}, "
            f"{'with' if partner == 'Yes' else 'without'} a partner and "
            f"{'with' if dependents == 'Yes' else 'without'} dependents"
        )
        print(f"   {description} (discovery churn {group['mean']:.0%})")
        raw = cohort.groupby(BILLING)["left"].agg(["size", "sum", "mean"])
        for value, label in [("Yes", "Paperless"), ("No", "Paper")]:
            n, left, rate = raw.loc[value]
            print(f"   - {label}, {rate:.1%} churn ({left:.0f}/{n:.0f}).")

        prepare = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("category", make_pipeline(
                SimpleImputer(strategy="most_frequent"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), CATEGORICAL),
        ])
        controls = prepare.fit_transform(cohort)
        # Give each customer both billing labels while holding their other fields fixed.
        paper = np.column_stack((controls, np.zeros(len(cohort))))
        paperless = np.column_stack((controls, np.ones(len(cohort))))
        features = np.column_stack((controls, cohort[BILLING].eq("Yes").to_numpy()))
        outcome = cohort["left"].to_numpy()
        rows = np.arange(len(cohort))
        estimate = billing_difference(features, outcome, paper, paperless, rows)
        draws = []
        for _ in range(400):
            sample = rng.choice(rows, size=len(rows), replace=True)
            draws.append(billing_difference(
                features, outcome, paper[sample], paperless[sample], sample
            ))
        low, high = np.percentile(draws, [2.5, 97.5])
        conclusion = (
            "Higher churn with paperless billing"
            if low > 0 else "Lower churn with paperless billing"
            if high < 0 else "The adjusted difference is uncertain"
        )
        print(
            f"   - {conclusion}. Adjusted difference (paperless minus paper) "
            f"{100 * estimate:+.1f} percentage points "
            f"(95% interval {100 * low:+.1f} to {100 * high:+.1f})."
        )

    print(
        "   The adjustment accounts for tenure, monthly bill, contract, internet service, "
        "payment method and gender. Customers chose or received their billing setup in "
        "ordinary service. These records cannot establish that switching billing changes churn."
    )


def main():
    customers = load_customers()
    explain_long_tenure(customers)
    explain_billing(customers)


if __name__ == "__main__":
    main()
