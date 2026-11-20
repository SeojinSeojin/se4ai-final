"""Answer two retention questions using the MOOT Telco customer CSV."""

from pathlib import Path

import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
PLAN_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "multipleLines": "Multiple phone lines",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
}
LOW_RISK = 0.05


def rate(labels):
    return f"{labels.mean():.1%} ({labels.sum():,} of {len(labels):,})"


def compare_lines(customers, churn):
    print("1. Are customers with more lines less likely to switch?")
    lines = customers["multipleLines"]
    single = churn[lines.eq("No")]
    multiple = churn[lines.eq("Yes")]
    print(f"   One phone line: {rate(single)} left.")
    print(f"   Multiple phone lines: {rate(multiple)} left.")
    print(f"   No phone service: {rate(churn[lines.eq('No_phone_service')])} left.")

    difference = multiple.mean() - single.mean()
    standard_error = (
        multiple.var(ddof=1) / len(multiple) + single.var(ddof=1) / len(single)
    ) ** 0.5
    margin = norm.ppf(0.975) * standard_error
    if difference - margin > 0:
        print("   No. Customers with multiple lines left more often in these records.")
    elif difference + margin < 0:
        print("   Yes. Customers with multiple lines left less often in these records.")
    else:
        print("   The records do not show a clear difference.")
    print(
        f"   Multiple lines minus one line: {difference * 100:+.1f} percentage points "
        f"(95% confidence interval {100 * (difference - margin):+.1f} to "
        f"{100 * (difference + margin):+.1f})."
    )
    print("   These records show an association. They cannot tell us what adding a line would do.")


def lowest_priority(customers, churn):
    print("\n2. Which customers should be lowest priority for retention promotions?")
    train, test = train_test_split(
        customers.index, test_size=0.30, random_state=42, stratify=churn
    )
    monthly = pd.to_numeric(customers[MONTHLY], errors="coerce")
    cutoff = monthly.loc[train].quantile(0.25)
    cheap = monthly.le(cutoff)
    train = train[cheap.loc[train]]
    test = test[cheap.loc[test]]
    print(f"   Low bill means ${cutoff:,.2f} per month or less, the training data's bottom quarter.")
    print(f"   For 'almost never leave,' we use a churn rate below {LOW_RISK:.0%}.")

    plans = customers[list(PLAN_FIELDS)].fillna("Unknown")
    train_features = pd.get_dummies(plans.loc[train], prefix_sep="=")
    features = pd.get_dummies(plans, prefix_sep="=").reindex(
        columns=train_features.columns, fill_value=False
    )
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=75, random_state=42)
    model.fit(train_features, churn.loc[train])
    leaves = pd.Series(model.apply(features), index=customers.index)
    training_rates = churn.loc[train].groupby(leaves.loc[train]).mean()
    best_leaf = training_rates.idxmin()

    matches = leaves.eq(best_leaf)
    example = train[matches.loc[train]][0]
    print("   Lowest-risk plan profile among customers with low bills:")
    for node in model.decision_path(features.loc[[example]]).indices:
        feature = model.tree_.feature[node]
        if feature < 0:
            continue
        column = features.columns[feature]
        field, value = column.split("=", 1)
        value = value.replace("_", " ")
        condition = "is" if features.at[example, column] else "is other than"
        print(f"   - {PLAN_FIELDS[field]} {condition} {value}")

    validation = churn.loc[test[matches.loc[test]]]
    print(f"   In records reserved for checking, {rate(validation)} in this profile left.")
    print(f"   Across all low-bill customers in those records, {rate(churn.loc[test])} left.")
    if validation.mean() < LOW_RISK:
        print("   Put active customers matching this profile last in line for retention offers.")
    else:
        print("   This profile did not meet the churn target in the reserved records.")
    examples = customers.loc[cheap & matches & churn.eq(0), "customerID"]
    print(f"   {len(examples):,} customers in the file match and were recorded as staying.")
    print(f"   Example customer IDs: {', '.join(examples.head(8))}.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    churn = customers["churn"].eq("Yes").astype(int)
    compare_lines(customers, churn)
    lowest_priority(customers, churn)


if __name__ == "__main__":
    main()
