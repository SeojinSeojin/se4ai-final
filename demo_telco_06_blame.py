"""Compare long-tenure customers and examine the paperless billing association."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"], dtype=str)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    # The source labels tenure as symbolic, but its values are months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    return customers


def report_long_tenure(customers):
    middle = customers.loc[customers["tenure"].between(36, 59)]
    leavers = middle.loc[middle["left"]]
    longer = customers.loc[customers["tenure"].ge(60) & ~customers["left"]]
    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(leavers):,} customers who left at 36–59 months with "
          f"{len(longer):,} customers still active at 60 months or more.")
    print(f"Median monthly bill was ${leavers['MonthlyCharges-'].median():.2f} for leavers "
          f"and ${longer['MonthlyCharges-'].median():.2f} for longer-staying customers.")

    characteristics = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
        ("Has fiber internet", "internetService", "Fiber_optic"),
    ]
    for label, column, value in characteristics:
        left_share = leavers[column].dropna().eq(value).mean()
        stay_share = longer[column].dropna().eq(value).mean()
        known = middle.loc[middle[column].notna()]
        has_feature = known[column].eq(value)
        with_rate = known.loc[has_feature, "left"].mean()
        without_rate = known.loc[~has_feature, "left"].mean()
        print(f"  {label}: {left_share:.1%} of leavers vs {stay_share:.1%} of longer-stayers. "
              f"Within months 36–59, churn was {with_rate:.1%} with this trait "
              f"and {without_rate:.1%} without it.")

    print("For a low-cost outreach pilot, start with month-to-month customers in years "
          "four and five and offer a plan review. Track retention against a comparison group.")
    print("Tenure is measured at the time of the record. Active customers may still leave later.")


def report_paperless(customers):
    # Define the subgroup by demographics alone, before comparing billing methods.
    high_risk = customers["SeniorCitizen"].eq(1) & customers["dependents"].eq("No")
    eligible = customers["paperlessBilling"].isin(["Yes", "No"])
    group = customers.loc[high_risk & eligible].copy()

    print("\n2. Does paperless billing go with higher churn in a high-risk group?")
    print(f"Seniors without dependents had {customers.loc[high_risk, 'left'].mean():.1%} "
          f"observed churn vs {customers['left'].mean():.1%} across all customers.")
    for value, label in [("Yes", "Paperless"), ("No", "Paper")]:
        outcomes = group.loc[group["paperlessBilling"].eq(value), "left"]
        print(f"  {label}: {outcomes.mean():.1%} churn ({outcomes.sum():,} of {len(outcomes):,}).")

    numeric = ["tenure", "MonthlyCharges-"]
    categorical = [
        "paperlessBilling", "gender", "partner", "contract", "paymentMethod",
        "internetService", "phoneService", "techSupport", "onlineSecurity",
    ]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), categorical),
    ])
    observed = preprocess.fit_transform(group)
    paperless = preprocess.transform(group.assign(paperlessBilling="Yes"))
    paper = preprocess.transform(group.assign(paperlessBilling="No"))
    outcome = group["left"].to_numpy()

    def estimate(rows):
        model = LogisticRegression(max_iter=500).fit(observed[rows], outcome[rows])
        # Average both predictions over the same customer profiles.
        paperless_rate = model.predict_proba(paperless[rows])[:, 1].mean()
        paper_rate = model.predict_proba(paper[rows])[:, 1].mean()
        return paperless_rate, paper_rate

    paperless_rate, paper_rate = estimate(np.arange(len(group)))
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(300):
        rows = rng.integers(0, len(group), size=len(group))
        yes_rate, no_rate = estimate(rows)
        differences.append(yes_rate - no_rate)
    low, high = np.percentile(differences, [2.5, 97.5])
    print("After accounting for tenure, price, contract, payment method, services, "
          "gender and partner status:")
    print(f"  Estimated churn was {paperless_rate:.1%} with paperless billing and "
          f"{paper_rate:.1%} with paper billing "
          f"({100 * (paperless_rate - paper_rate):+.1f} percentage points, "
          f"95% bootstrap interval {100 * low:+.1f} to {100 * high:+.1f}).")
    if low > 0:
        print("Paperless billing was associated with higher churn even after adjustment.")
    elif high < 0:
        print("Paperless billing was associated with lower churn after adjustment.")
    else:
        print("The adjusted comparison is inconclusive about whether paperless customers "
              "churn more often.")
    print("These customer records cannot establish whether billing format itself changes churn. "
          "Keep billing preferences as they are based on this evidence.")


def main():
    customers = load_customers()
    report_long_tenure(customers)
    report_paperless(customers)


if __name__ == "__main__":
    main()
