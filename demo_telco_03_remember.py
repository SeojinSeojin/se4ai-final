"""Compare churn by line count and find a low-priority promotion group."""

from math import floor

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_03_certify import compare
from demo_telco_02_remember import BILL, DATA


def print_line_churn(customers):
    lines = customers["multipleLines"]
    phone = customers.loc[lines.isin(["Yes", "No"])]
    multiple = phone["multipleLines"].eq("Yes")
    (multi_rate,), (single_rate,), ((low, high),) = compare(phone, multiple, ["left"])
    no_phone = customers.loc[lines.eq("No_phone_service"), "left"]

    print("Are customers with more lines less likely to switch?")
    print(f"  No. {multi_rate:.1%} of customers with multiple lines left "
          f"({multiple.sum():,} customers), versus {single_rate:.1%} with one line "
          f"({(~multiple).sum():,} customers).")
    print(f"  That is {(multi_rate - single_rate) * 100:.1f} percentage points higher "
          f"(95% confidence range: {low * 100:+.1f} to {high * 100:+.1f} points).")
    print(f"  Among customers without phone service, {no_phone.mean():.1%} left "
          f"({len(no_phone):,} customers).")
    print("  These records track who left the company. They do not show where they went "
          "or whether having more lines affected their decision.")


def print_promotion_priority(customers):
    known = customers.dropna(subset=[BILL, "contract", "tenure"]).copy()
    known["fixed_term"] = known["contract"].isin(["One_year", "Two_year"])
    features = ["tenure", "fixed_term"]
    train, test = train_test_split(
        known, test_size=0.30, random_state=42, stratify=known["left"]
    )
    cutoff = train[BILL].quantile(0.25)
    cheap_train = train.loc[train[BILL].le(cutoff)]
    cheap_test = test.loc[test[BILL].le(cutoff)]
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=100, random_state=42)
    model.fit(cheap_train[features], cheap_train["left"])
    train_leaves = model.apply(cheap_train[features])
    best_leaf = cheap_train["left"].groupby(train_leaves).mean().idxmin()
    example = cheap_train.loc[train_leaves == best_leaf, features].iloc[[0]]
    tree = model.tree_
    conditions = []
    for node in model.decision_path(example).indices:
        if node == best_leaf:
            continue
        feature = features[tree.feature[node]]
        threshold = tree.threshold[node]
        goes_left = example[feature].iat[0] <= threshold
        if feature == "tenure":
            months = floor(threshold)
            tenure = f"at most {months}" if goes_left else f"at least {months + 1}"
            conditions.append(f"have been customers for {tenure} months")
        else:
            conditions.append("have a month-to-month contract" if goes_left
                              else "have a one- or two-year contract")

    lowest = cheap_test.loc[model.apply(cheap_test[features]) == best_leaf, "left"]
    print("\nWhich low-paying customers should be last in line for promotions?")
    profile = [f"pay ${cutoff:,.2f} a month or less", *conditions]
    print(f"  Give lowest priority to customers who {' and '.join(profile)}.")
    print("  The bill cutoff is the bottom quarter in the training records, including ties.")
    print(f"  In records set aside to check this group, {lowest.sum():,} of "
          f"{len(lowest):,} left ({lowest.mean():.1%}), compared with "
          f"{cheap_test['left'].mean():.1%} across all low-bill customers in those records.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    print_line_churn(customers)
    print_promotion_priority(customers)


if __name__ == "__main__":
    main()
