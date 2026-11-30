"""Compare monthly bills and streaming subscriptions against observed churn."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
BASE_SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport",
]
STREAMING = ["streamingTV", "streamingMovies"]
CUSTOMER_FACTORS = [
    "tenure", "contract", "paperlessBilling", "paymentMethod",
    "gender", "SeniorCitizen", "partner", "dependents",
]


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    required = BASE_SERVICES + STREAMING + [BILL, "churn"]
    customers = customers.dropna(subset=required).copy()
    for column in CUSTOMER_FACTORS:
        # SeniorCitizen is a numeric 0/1 flag. Tenure is symbolic in this CSV.
        customers[column] = customers[column].astype("string").fillna("Unknown")
    customers["left"] = customers["churn"].eq("Yes")
    return customers


def churn_model(customers, categories, numeric=()):
    features = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
        ("numeric", "passthrough", list(numeric)),
    ])
    model = make_pipeline(features, LogisticRegression(solver="liblinear"))
    return model.fit(customers, customers["left"])


def churn_rate(model, customers):
    return 100 * model.predict_proba(customers)[:, 1].mean()


def compare_prices(customers):
    customers = customers.copy()
    # Include streaming TV and movies separately when defining identical service.
    customers["bundle"] = customers.groupby(BASE_SERVICES + STREAMING).ngroup()
    bills = customers.groupby("bundle")[BILL]
    bands = bills.agg(
        count="size", typical="median",
        lower=lambda values: values.quantile(0.25),
        upper=lambda values: values.quantile(0.75),
    )
    bands = bands.loc[(bands["count"] >= 10) & (bands["upper"] > bands["lower"])]
    customers = customers.join(bands, on="bundle", how="inner")
    customers["extra_bill"] = customers[BILL] - customers["typical"]
    model = churn_model(customers, ["bundle"] + CUSTOMER_FACTORS, ["extra_bill"])
    lower = churn_rate(model, customers.assign(extra_bill=customers["lower"] - customers["typical"]))
    upper = churn_rate(model, customers.assign(extra_bill=customers["upper"] - customers["typical"]))
    gap = (customers["upper"] - customers["lower"]).mean()

    print("1. What happens when customers pay more for the same services?")
    print(f"   Across {len(customers):,} customers in the comparison, a typical")
    print(f"   lower-to-higher bill difference was ${gap:.2f} per month.")
    print(f"   Estimated churn went from {lower:.1f}% to {upper:.1f}%")
    print(f"   ({upper - lower:+.1f} percentage points), a small difference.")
    print("   The lower and higher bills were the 25th and 75th percentiles")
    print("   within each identical service bundle.")


def compare_streaming(customers):
    customers = customers.loc[customers["internetService"].ne("No")].copy()
    customers["bundle"] = customers.groupby(BASE_SERVICES).ngroup()
    customers["streams"] = customers[STREAMING].eq("Yes").any(axis=1)
    counts = customers.groupby(["bundle", "streams"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[False, True], fill_value=0)
    comparable = counts.index[counts.min(axis=1) >= 5]
    customers = customers.loc[customers["bundle"].isin(comparable)].copy()

    customers["streaming_plan"] = (
        customers["internetService"] + "/" + customers["streams"].astype(str)
    )
    # Leave monthly bill out so this comparison includes the price that
    # customers actually paid when they chose streaming.
    model = churn_model(customers, ["bundle", "streaming_plan"] + CUSTOMER_FACTORS)
    without = churn_rate(model, customers.assign(
        streaming_plan=customers["internetService"] + "/False"
    ))
    with_streaming = churn_rate(model, customers.assign(
        streaming_plan=customers["internetService"] + "/True"
    ))
    bills = customers.groupby(["bundle", "streams"])[BILL].mean().unstack()
    premium = customers["bundle"].map(bills[True] - bills[False]).mean()

    print("\n2. Does streaming help retention once customers pay for it?")
    print(f"   Among {len(customers):,} internet customers with comparable services,")
    print(f"   customers with streaming TV, movies, or both paid ${premium:.2f} more")
    print("   per month on average within the same base service bundle.")
    print(f"   Estimated churn was {without:.1f}% without streaming and {with_streaming:.1f}%")
    print(f"   with streaming ({with_streaming - without:+.1f} percentage points with streaming).")


def main():
    customers = load_customers()
    compare_prices(customers)
    compare_streaming(customers)
    print("\nBoth churn comparisons account for contract, tenure, billing method,")
    print("and recorded customer characteristics. These comparisons show how")
    print("churn varied in the customer records. They cannot establish what a price")
    print("change would do or whether the higher bill explains the streaming gap.")


if __name__ == "__main__":
    main()
