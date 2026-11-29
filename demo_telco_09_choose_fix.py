"""Estimate retention offer scenarios from the telecom churn snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRICE = "MonthlyCharges-"
DEMOGRAPHICS = ["gender", "SeniorCitizen", "partner", "dependents"]
DISCOUNT = 0.10


def load_data():
    data = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    data = data.loc[data["churn"].isin(["Yes", "No"])].copy()
    churn = data.pop("churn").eq("Yes")
    # The ID and cumulative bill do not describe the proposed offers.
    features = data.drop(columns=["customerID", "TotalCharges-"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if name not in numeric]
    features[numeric] = features[numeric].apply(pd.to_numeric, errors="coerce")
    features[symbolic] = features[symbolic].astype(str).where(
        features[symbolic].notna(), "Missing"
    )
    return features, churn, numeric, symbolic


def fit_model(features, churn, numeric, symbolic):
    prep = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(prep, LogisticRegression(max_iter=1000))
    train_x, test_x, train_y, test_y = train_test_split(
        features, churn, test_size=0.25, random_state=42, stratify=churn
    )
    model.fit(train_x, train_y)
    auc = roc_auc_score(test_y, model.predict_proba(test_x)[:, 1])
    return model.fit(features, churn), auc


def churn_risk(model, customers):
    return model.predict_proba(customers)[:, 1]


def demographic_label(column, value):
    labels = {
        "SeniorCitizen": {"0": "non-seniors", "1": "senior citizens"},
        "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
        "dependents": {
            "Yes": "customers with dependents", "No": "customers without dependents"
        },
    }
    return labels.get(column, {}).get(str(value), f"customers recorded as {value}")


def report_discount(model, features):
    customers = features.dropna(subset=[PRICE]).copy()
    discounted = customers.copy()
    discounted[PRICE] *= 1 - DISCOUNT
    customers["reduction"] = churn_risk(model, customers) - churn_risk(model, discounted)
    candidates = []
    for column in DEMOGRAPHICS:
        for value, group in customers.groupby(column):
            if value != "Missing":
                candidates.append((
                    group["reduction"].sum(),
                    demographic_label(column, value),
                    len(group),
                    DISCOUNT * group[PRICE].sum(),
                ))

    retained, label, count, cost = max(candidates)
    print("\n10% monthly discount")
    print(f"Target {label} ({count:,} customers in the data) if the offer goes ahead.")
    print(
        f"Projected churn reduction: {retained:+.1f} customers "
        f"({100 * retained / count:+.2f} percentage points), "
        f"with ${cost:,.2f} in discounts each month at full take-up."
    )
    print(
        "The ranking compares one recorded demographic at a time and maximizes "
        "the total projected number of customers retained."
    )
    if retained <= 0:
        print("The model projects no churn reduction for any of the groups compared.")


def report_senior_line(model, features, churn):
    seniors = features.loc[features["SeniorCitizen"].eq(1)]
    eligible = seniors.loc[
        seniors["phoneService"].eq("Yes") & seniors["multipleLines"].eq("No")
    ]
    offered = eligible.assign(multipleLines="Yes")
    before = churn_risk(model, eligible).mean()
    after = churn_risk(model, offered).mean()
    retained = (before - after) * len(eligible)
    senior_change = -100 * retained / len(seniors)
    observed = 100 * churn.loc[seniors.index].mean()
    print("\nFree additional phone line for senior citizens")
    print(
        f"{len(eligible):,} of {len(seniors):,} seniors have exactly one line. "
        f"Their projected churn moves from {before:.1%} to {after:.1%} "
        "if all accept and their bills stay the same."
    )
    print(
        f"Across all seniors, that is a {senior_change:+.2f} percentage-point "
        f"change in churn ({-retained:+.1f} customers leaving). "
        f"The observed churn rate among seniors was {observed:.1f}%."
    )


def main():
    features, churn, numeric, symbolic = load_data()
    model, auc = fit_model(features, churn, numeric, symbolic)
    print("Customer retention estimates")
    report_discount(model, features)
    report_senior_line(model, features, churn)
    print(
        "\nThese projections use differences among existing customers. The data "
        "contains no randomized offer or take-up information, so the actual impact "
        "of either offer remains unknown. "
        f"The model's held-out churn AUC was {auc:.3f}, which measures how well "
        "it ranks churn risk."
    )


if __name__ == "__main__":
    main()
