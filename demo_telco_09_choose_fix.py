"""Prioritize a telco discount and estimate the senior line comparison."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_CHARGE = "MonthlyCharges-"
DEMOGRAPHICS = ["SeniorCitizen", "partner", "dependents"]
DISCOUNT = 0.10


def churn_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name[0].islower()]
    preprocess = ColumnTransformer(
        [
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
        ]
    )
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def describe_demographic(group):
    senior, partner, dependents = group
    age = "Senior citizens" if senior == 1 else "Non-seniors"
    partner_text = "with a partner" if partner == "Yes" else "without a partner"
    dependent_text = "with dependents" if dependents == "Yes" else "without dependents"
    return f"{age} {partner_text} and {dependent_text}"


def recommend_discount(data, features):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(
        churn_model(features), features, data["churn"], cv=folds, method="predict_proba"
    )[:, 1]
    # A common proportional reduction in risk makes expected saves per dollar
    # proportional to baseline risk per dollar of discount.
    candidates = data.dropna(subset=[*DEMOGRAPHICS, MONTHLY_CHARGE]).copy()
    candidates["risk"] = pd.Series(risk, index=data.index)
    candidates["monthly_cost"] = DISCOUNT * candidates[MONTHLY_CHARGE]
    groups = candidates.groupby(DEMOGRAPHICS).agg(
        customers=("risk", "size"),
        expected_churns=("risk", "sum"),
        monthly_cost=("monthly_cost", "sum"),
    )
    score = groups["expected_churns"] / groups["monthly_cost"]
    winner = score.idxmax()
    choice = groups.loc[winner]
    customers = int(choice["customers"])
    risk_rate = choice["expected_churns"] / customers

    print("1. Who should get the 10% monthly discount?")
    print(f"   Start with {describe_demographic(winner).lower()}.")
    print(
        f"   In this dataset, covering all {customers:,} customers in this group "
        f"would cost ${choice['monthly_cost']:,.0f} per month at their listed bills. "
        f"Their average predicted churn risk is {risk_rate:.1%}."
    )
    print(
        "   Among groups defined by senior status, partner status and dependents, "
        "this group has the most predicted churn risk per dollar of discount. "
        "That makes it the best starting point if the discount prevents the same "
        "share of would-be churn in every group."
    )
    print(
        "   The records contain no discount experiment. Use a randomly selected "
        "holdout in this group to measure how many cancellations the offer prevents."
    )


def estimate_senior_line(data, features):
    seniors = data.loc[
        data["SeniorCitizen"].eq(1)
        & data["phoneService"].eq("Yes")
        & data["multipleLines"].isin(["No", "Yes"])
    ]
    # Current charges may already reflect the extra line.
    senior_features = features.loc[seniors.index].drop(
        columns=["SeniorCitizen", "phoneService", MONTHLY_CHARGE]
    )
    model = churn_model(senior_features).fit(senior_features, seniors["churn"])
    one_line = seniors["multipleLines"].eq("No")
    eligible = senior_features.loc[one_line]
    risk_one = model.predict_proba(eligible)[:, 1].mean()
    risk_multiple = model.predict_proba(eligible.assign(multipleLines="Yes"))[:, 1].mean()
    change = (risk_multiple - risk_one) * 100
    direction = "higher" if change >= 0 else "lower"

    print("\n2. How much would a free additional phone line reduce senior churn?")
    print(
        f"   The {one_line.sum():,} seniors with one line had "
        f"{seniors.loc[one_line, 'churn'].mean():.1%} observed churn. For the "
        f"{(~one_line).sum():,} seniors with multiple lines, it was "
        f"{seniors.loc[~one_line, 'churn'].mean():.1%}."
    )
    print(
        f"   For seniors currently on one line, the model estimates {risk_one:.1%} "
        f"churn with one line and {risk_multiple:.1%} with multiple lines, after "
        f"accounting for recorded customer and plan differences. That's "
        f"{abs(change):.1f} percentage points {direction} with multiple lines."
    )
    print(
        "   This comparison measures the association with having multiple lines. "
        "The churn improvement from offering a free line is unknown. A randomized "
        "offer among seniors with one line would measure that improvement directly."
    )


def main():
    data = pd.read_csv(DATA, dtype=str, na_values=["?"])
    data = data.loc[data["churn"].isin(["Yes", "No"])].copy()
    data["churn"] = data["churn"].eq("Yes").astype(int)
    for name in data:
        if name[0].isupper() and not name.endswith("X"):
            data[name] = pd.to_numeric(data[name], errors="coerce")
    # Keep the current bill for discount pricing and omit the customer ID
    # and lifetime charges, which reflect how long the account has been active.
    features = data.drop(columns=["customerID", "TotalCharges-", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    recommend_discount(data, features)
    estimate_senior_line(data, features)


if __name__ == "__main__":
    main()
