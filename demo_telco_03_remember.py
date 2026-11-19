"""Compare churn by phone line count and identify low-priority promotion groups."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, readable
from demo_telco_02_remember import MONTHLY


def show_line_churn(customers):
    print("1. Are customers with more phone lines less likely to switch?")
    groups = customers.groupby("multipleLines")["left"]
    for value, label in [("No", "One line"), ("Yes", "Multiple lines"),
                         ("No_phone_service", "No phone service")]:
        left = groups.get_group(value)
        print(f"  {label} — {left.mean():.1%} left ({left.sum():,} of {len(left):,})")

    phone = customers.loc[customers["multipleLines"].isin(["No", "Yes"])]
    categories = ["multipleLines", "contract", "internetService"]
    features = phone[[*categories, "tenure"]].dropna()
    model = make_pipeline(
        make_column_transformer(
            (OneHotEncoder(), categories), (StandardScaler(), ["tenure"])
        ),
        LogisticRegression(),
    )
    model.fit(features, phone.loc[features.index, "left"])
    one, multiple = (
        model.predict_proba(features.assign(multipleLines=value))[:, 1].mean()
        for value in ["No", "Yes"]
    )
    print("  No. Customers with multiple lines left more often in these records.")
    print("  Comparing the same mix of contract types, time with us and internet plans,")
    print(f"  the model estimates {one:.1%} for one line and {multiple:.1%} for multiple lines.")


def show_low_priority(customers):
    print("\n2. Which customers are lowest priority for retention promotions?")
    cutoff = customers[MONTHLY].quantile(0.25)
    cheap = customers.loc[customers[MONTHLY].le(cutoff)]
    groups = cheap.groupby("contract")["left"].agg(["sum", "size", "mean"])
    low = groups.loc[groups["size"].ge(100) & groups["mean"].le(0.05)]
    print(f"  Start with customers paying ${cutoff:.2f} a month or less (the lowest quarter).")
    print("  Among contract groups with at least 100 customers, these had 5% or less leave:")
    for contract, group in low.sort_values("mean").iterrows():
        print(f"  {readable(contract).capitalize()} contract — {group['mean']:.1%} left "
              f"({group['sum']:,.0f} of {group['size']:,.0f})")
    print(f"  Across all customers, {customers['left'].mean():.1%} left in these records.")


def main():
    columns = ["churn", "multipleLines", "contract", "internetService", "tenure", MONTHLY]
    customers = pd.read_csv(DATA, usecols=columns, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    show_line_churn(customers)
    show_low_priority(customers)


if __name__ == "__main__":
    main()
