"""Use historical telecom records to answer two retention-budget questions."""

from pathlib import Path

import pandas as pd
from scipy.stats import fisher_exact
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
SEGMENT_FLAGS = {
    "contract is month to month": ("contract", "Month_to_month"),
    "contract is for one year": ("contract", "One_year"),
    "contract is for two years": ("contract", "Two_year"),
    "has internet service": ("internetService", {"DSL", "Fiber_optic"}),
    "has phone service": ("phoneService", "Yes"),
    "uses automatic payment": (
        "paymentMethod", {"Bank_transfer_(automatic)", "Credit_card_(automatic)"}
    ),
}


def compare_phone_lines(customers):
    counts = pd.crosstab(customers["multipleLines"], customers["churn"])
    one = counts.loc["No", ["Yes", "No"]]
    multiple = counts.loc["Yes", ["Yes", "No"]]
    one_rate = one["Yes"] / one.sum()
    multiple_rate = multiple["Yes"] / multiple.sum()
    difference = 100 * (multiple_rate - one_rate)
    p_value = fisher_exact([one.to_list(), multiple.to_list()]).pvalue

    print("1. Are customers with more phone lines less likely to leave?")
    print("   No. In these records, customers with multiple lines left slightly more often.")
    for label, counts, rate in [
        ("One line", one, one_rate), ("Multiple lines", multiple, multiple_rate)
    ]:
        print(f"   {label}: {rate:.1%} left ({counts['Yes']:,} of {counts.sum():,}).")
    print(f"   The gap was {difference:.1f} percentage points.")
    if p_value < 0.05:
        print("   A statistical test suggests this gap is unlikely to be due to chance alone.")
    print("   The comparison covers phone customers and cannot establish what adding a line would do.")


def leaf_rules(model, node=0, conditions=()):
    tree = model.tree_
    if tree.children_left[node] == tree.children_right[node]:
        yield node, conditions
        return
    description = model.feature_names_in_[tree.feature[node]]
    yield from leaf_rules(model, tree.children_left[node], conditions + (f"{description} (no)",))
    yield from leaf_rules(model, tree.children_right[node], conditions + (description,))


def find_low_priority_customers(customers):
    columns = [MONTHLY_BILL, "churn", *(column for column, _ in SEGMENT_FLAGS.values())]
    eligible = customers.dropna(subset=list(dict.fromkeys(columns)))
    train, check = train_test_split(
        eligible, test_size=0.35, random_state=42, stratify=eligible["churn"]
    )
    cutoff = train[MONTHLY_BILL].quantile(0.25)
    train = train.loc[train[MONTHLY_BILL] <= cutoff]
    check = check.loc[check[MONTHLY_BILL] <= cutoff]

    def flags(rows):
        return pd.DataFrame({
            name: rows[column].isin(value if isinstance(value, set) else [value])
            for name, (column, value) in SEGMENT_FLAGS.items()
        }, index=rows.index)

    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=120, random_state=42)
    model.fit(flags(train), train["churn"].eq("Yes"))
    observed = check.assign(
        segment=model.apply(flags(check)), left=check["churn"].eq("Yes")
    )
    overall = customers["churn"].eq("Yes").mean()
    print("\n2. Which low-paying customers should get the fewest retention offers?")
    print(f"   Low-paying means a bill of ${cutoff:.2f} per month or less "
          "(roughly the lowest quarter).")
    print("   The tree found customer groups in one sample. The rates below use separate records.")
    print(f"   For comparison, {overall:.1%} of all customers in the CSV left.")
    print("   Lowest priority goes to groups with at most 5% churn and at least 50 "
          "customers in the separate sample.")

    segments = []
    for leaf, conditions in leaf_rules(model):
        group = observed.loc[observed["segment"] == leaf]
        if len(group) >= 50:
            segments.append((group["left"].mean(), conditions, group))
    recommended = sorted(
        (segment for segment in segments if segment[0] <= 0.05),
        key=lambda segment: segment[0],
    )
    if not recommended:
        print("   No group met both criteria.")
    for rate, conditions, group in recommended:
        rule = ", ".join(conditions) or "all customers within the bill cutoff"
        print(f"   - {rule.capitalize()}: {group['left'].sum()} of {len(group)} left "
              f"({rate:.1%}). Typical monthly bill: ${group[MONTHLY_BILL].median():.2f} (median).")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers[MONTHLY_BILL] = pd.to_numeric(customers[MONTHLY_BILL], errors="coerce")
    compare_phone_lines(customers)
    find_low_priority_customers(customers)


if __name__ == "__main__":
    main()
