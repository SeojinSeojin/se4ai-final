"""Compare churn by phone line count and identify low-priority customers."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_telco_01_remember import DATA, readable


def print_line_churn(customers):
    print("Are customers with more phone lines less likely to leave?")
    groups = customers["churn"].eq("Yes").groupby(customers["multipleLines"])
    rates = groups.agg(["mean", "sum", "size"])
    for value, label in [("No", "One phone line"), ("Yes", "Multiple phone lines"),
                         ("No_phone_service", "No phone service")]:
        if value in rates.index:
            rate, left, total = rates.loc[value]
            print(f"  {label}: {rate:.1%} left ({left:,.0f} of {total:,.0f}).")
    gap = 100 * (rates.loc["Yes", "mean"] - rates.loc["No", "mean"])
    direction = "higher" if gap > 0 else "lower"
    print(f"  Multiple-line customers left at a rate {abs(gap):.1f} percentage points "
          f"{direction} than single-line customers in this snapshot.")
    print("  This comparison alone cannot tell us what would happen if someone added a line.")


def print_low_priority(customers):
    bills = pd.to_numeric(customers["MonthlyCharges-"], errors="coerce")
    known_bills = customers.loc[bills.notna()]
    train, test = train_test_split(known_bills, test_size=0.30, random_state=42,
                                   stratify=known_bills["churn"])
    cutoff = bills.loc[train.index].quantile(0.25)
    train = train.loc[bills.loc[train.index].le(cutoff)]
    test = test.loc[bills.loc[test.index].le(cutoff)]
    features = pd.get_dummies(customers["contract"].fillna("Unknown"), dtype=int)
    features["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce").fillna(-1)

    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=100, random_state=42)
    training_features = features.loc[train.index]
    training_leaves = tree.fit(training_features, train["churn"].eq("Yes")).apply(training_features)
    best_leaf = train["churn"].eq("Yes").groupby(training_leaves).mean().idxmin()

    example = training_features.loc[training_leaves == best_leaf].iloc[[0]]
    conditions = []
    for node in tree.decision_path(example).indices:
        column = tree.tree_.feature[node]
        if column < 0:
            continue
        field = features.columns[column]
        threshold = tree.tree_.threshold[node]
        goes_left = example.iloc[0, column] <= threshold
        if field == "tenure":
            months = int(threshold)
            conditions.append(f"tenure of {months} months or less (or unknown)" if goes_left
                              else f"at least {months + 1} months as a customer")
        else:
            contract = "month-to-month" if field == "Month_to_month" else readable(field).lower()
            conditions.append(f"a contract {'other than' if goes_left else 'of type'} {contract}")

    selected = test.loc[tree.apply(features.loc[test.index]) == best_leaf, "churn"].eq("Yes")
    print("\nWhich low-bill customers should be last in line for promotions?")
    print(f"  Start with customers paying ${cutoff:,.2f} a month or less "
          "(the bottom quarter of bills in the training sample).")
    if conditions:
        print(f"  The lowest-churn group the model found within that price range had "
              f"{' and '.join(conditions)}.")
    print(f"  In the separate check sample, {selected.sum():,} of {selected.size:,} "
          f"customers in that group left ({selected.mean():.1%}), compared with "
          f"{test['churn'].eq('Yes').mean():.1%} across all low-bill customers.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    print_line_churn(customers)
    print_low_priority(customers)


if __name__ == "__main__":
    main()
