"""Describe observed churn and the customers who stayed."""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers


def show_churn_groups(customers):
    churned = customers["churn"].eq("Yes")
    print("Which groups have the highest churn rates?")
    print(f"Overall, {churned.sum():,} of {len(customers):,} customers "
          f"churned ({churned.mean():.1%}) in this dataset.")

    eligible = customers.dropna(subset=["contract", "tenure", "internetService"])
    features = pd.DataFrame({
        "tenure": eligible["tenure"],
        "monthly": eligible["contract"].eq("Month_to_month"),
        "fiber": eligible["internetService"].eq("Fiber_optic"),
    })
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42)
    tree.fit(features, churned.loc[eligible.index])
    groups = churned.loc[eligible.index].groupby(tree.apply(features)).agg(["sum", "size"])
    groups["rate"] = groups["sum"] / groups["size"]

    def describe(node, conditions):
        split = tree.tree_
        column = split.feature[node]
        if column < 0:
            return {node: ", ".join(conditions)}
        feature = features.columns[column]
        if feature == "tenure":
            months = int(split.threshold[node])
            low = f"tenure of {months} months or less"
            high = f"tenure over {months} months"
        elif feature == "monthly":
            low, high = "one- or two-year contract", "month-to-month contract"
        else:
            low, high = "DSL or no internet", "fiber internet"
        return {
            **describe(split.children_left[node], [*conditions, low]),
            **describe(split.children_right[node], [*conditions, high]),
        }

    labels = describe(0, [])
    print("\nHighest observed rates among groups found using contract, tenure and internet type.")
    print("Each group has at least 100 customers with those details recorded.")
    for node, row in groups.sort_values("rate", ascending=False).head(3).iterrows():
        print(f"- {labels[node]} — {row['rate']:.1%} churn "
              f"({row['sum']:,.0f} of {row['size']:,.0f} customers).")
    print("These rates describe the records used to find the groups.")


def show_loyal_profile(customers):
    loyal = customers.loc[customers["churn"].eq("No")]
    print(f"\nWhat does a typical customer who stayed look like? ({len(loyal):,} customers)")
    print(f"- The median time as a customer was {loyal['tenure'].median():g} months.")
    for column, label in [
        ("contract", "Contract"),
        ("phoneService", "Phone service"),
        ("multipleLines", "Multiple phone lines"),
        ("internetService", "Internet service"),
    ]:
        shares = loyal[column].value_counts(normalize=True)
        most_common = shares.index[0].replace("_", " ")
        print(f"- {label} was most often recorded as {most_common} ({shares.iloc[0]:.1%}).")

    internet = loyal.loc[loyal["internetService"].isin(["DSL", "Fiber_optic"])]
    print("- Among those with internet, the share subscribed to each add-on was")
    add_ons = {
        "onlineSecurity": "Online security", "onlineBackup": "Online backup",
        "deviceProtection": "Device protection", "techSupport": "Tech support",
        "streamingTV": "Streaming TV", "streamingMovies": "Streaming movies",
    }
    for column, label in add_ons.items():
        share = internet[column].dropna().eq("Yes").mean()
        print(f"  {label} {share:.1%}")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is symbolic in the MOOT header, but its values represent months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    show_churn_groups(customers)
    show_loyal_profile(customers)


if __name__ == "__main__":
    main()
