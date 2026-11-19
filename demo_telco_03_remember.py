"""Compare churn by phone-line status and find a low-cost promotion segment."""

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
FEATURES = ["months with us", "one-year contract", "two-year contract"]


def compare_lines(customers):
    print("Are customers with multiple phone lines less likely to leave?")
    rates = {}
    for value, label in [("No", "One line"), ("Yes", "Multiple lines")]:
        left = customers.loc[customers["multipleLines"].eq(value), "left"]
        rates[value] = left.mean()
        print(f"  {label}: {left.mean():.1%} left ({left.sum():,} of {len(left):,}).")

    difference = 100 * (rates["Yes"] - rates["No"])
    answer = "Yes" if difference < 0 else "No"
    print(f"  {answer} in this dataset. The multiple-line rate minus the single-line "
          f"rate was {difference:+.1f} percentage points.")
    print("  This compares customers with phone service. It does not tell us "
          "whether adding a line would change someone's likelihood of leaving.")


def find_promotion_segment(customers):
    # Set the price cutoff and discover the segment using training customers only.
    eligible = customers.dropna(subset=[BILL, "tenure", "contract"])
    train, check = train_test_split(
        eligible, test_size=0.30, random_state=42, stratify=eligible["left"]
    )
    cutoff = train[BILL].quantile(0.25)
    train = train.loc[train[BILL].le(cutoff)]
    check = check.loc[check[BILL].le(cutoff)]

    def features(rows):
        return pd.DataFrame({
            FEATURES[0]: rows["tenure"],
            FEATURES[1]: rows["contract"].eq("One_year").astype(int),
            FEATURES[2]: rows["contract"].eq("Two_year").astype(int),
        })

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42)
    tree.fit(features(train), train["left"])
    train_rates = train["left"].groupby(tree.apply(features(train))).mean()
    leaf = train_rates.idxmin()

    # Recover the selected leaf's conditions from the fitted tree.
    def conditions(node=0):
        if node == leaf:
            return []
        structure = tree.tree_
        if structure.children_left[node] == structure.children_right[node]:
            return None
        feature = structure.feature[node]
        threshold = structure.threshold[node]
        for child, low in [(structure.children_left[node], True),
                           (structure.children_right[node], False)]:
            rest = conditions(child)
            if rest is not None:
                return [(feature, threshold, low), *rest]
        return None

    segment = check.loc[tree.apply(features(check)) == leaf]
    print("\nWhich customers should be lowest priority for retention promotions?")
    print(f"  Customers paying ${cutoff:.2f} per month or less "
          "(roughly the lowest quarter of bills).")
    path = conditions()
    rules = []
    minimum_months = [int(limit) + 1 for feature, limit, low in path
                      if feature == 0 and not low]
    maximum_months = [int(limit) for feature, limit, low in path
                      if feature == 0 and low]
    if minimum_months:
        rules.append(f"at least {max(minimum_months)} months of service")
    if maximum_months:
        rules.append(f"at most {min(maximum_months)} months of service")
    rules.extend(f"{'no' if low else 'a'} {FEATURES[feature]}"
                 for feature, _, low in path if feature != 0)
    if rules:
        print(f"  Within that price range, look for customers with {' and '.join(rules)}.")
    if segment.empty:
        print("  The held-out sample had no customers in this group.")
        return

    left = int(segment["left"].sum())
    upper = binomtest(left, len(segment)).proportion_ci(method="wilson").high
    print(f"  In the held-out sample, {left} of {len(segment)} in this group left "
          f"({left / len(segment):.1%}), versus {check['left'].mean():.1%} "
          "among all customers in the low-bill group.")
    print(f"  The upper end of the group's 95% confidence interval is {upper:.1%}. "
          "This measures past churn, not the effect of a promotion.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # Tenure is stored as a symbolic MOOT column but represents a month count.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    compare_lines(customers)
    find_promotion_segment(customers)


if __name__ == "__main__":
    main()
