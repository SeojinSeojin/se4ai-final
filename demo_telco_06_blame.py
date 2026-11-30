"""Compare longtime customers and assess the paperless billing association."""

import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from demo_telco_01_remember import DATA, GROUPS, SERVICES, display
from demo_telco_02_remember import BILL
from demo_telco_05_blame import churn_model

BILLING = "paperlessBilling"
FIELDS = ["gender", "SeniorCitizen", "partner", "dependents", "contract",
          BILLING, "paymentMethod", *SERVICES, BILL]

def compare_longtime_customers(customers):
    left = customers["churn"].eq("Yes")
    leavers = left & customers["tenure"].between(36, 59)
    stayers = ~left & customers["tenure"].ge(60)
    profile = customers.loc[leavers | stayers]
    group = leavers.loc[profile.index]
    train, test, train_group, test_group = train_test_split(
        profile[FIELDS], group, test_size=0.30, stratify=group, random_state=42
    )
    model = churn_model(FIELDS).fit(train, train_group)
    result = permutation_importance(
        model, test, test_group, scoring="roc_auc", n_repeats=10, random_state=42
    )
    importance = pd.Series(result.importances_mean, index=FIELDS)

    print("What separates longtime customers who leave from those who stay even longer?")
    print(f"  Compared {leavers.sum():,} customers who left after 36–59 months with "
          f"{stayers.sum():,} who were still customers at 60 months or more.")
    print("  These details best separated the groups in records held back from training. "
          "Figures are for those who left versus those who stayed longer.")
    for field in importance[importance.gt(0)].nlargest(3).index:
        known = profile[field].dropna()
        if field == BILL:
            medians = known.groupby(group).median()
            print(f"  Median monthly bill — ${medians[True]:.2f} vs. ${medians[False]:.2f}.")
        else:
            shares = pd.crosstab(group.loc[known.index], known, normalize="index")
            value = (shares.loc[True] - shares.loc[False]).abs().idxmax()
            label = GROUPS[field]
            value_label = ("Yes" if value == 1 else "No") if field == "SeniorCitizen" else display(value)
            print(f"  {label}, {value_label.lower()} — "
                  f"{shares.at[True, value]:.1%} vs. {shares.at[False, value]:.1%}.")
    print("  These groups differ in tenure by design, and the records cannot tell us "
          "why individual customers decided to leave.")


def compare_billing(customers):
    print("\nDoes paperless billing increase churn risk among high-risk demographics?")
    print("  We looked at seniors without dependents, split by whether they had a partner.")
    seniors = customers.loc[customers["SeniorCitizen"].eq(1) &
                            customers["dependents"].eq("No") &
                            customers[BILLING].isin(["Yes", "No"])]
    # Use the measured months as a numeric predictor in the shared model.
    fields = [field for field in FIELDS if field not in {"SeniorCitizen", "partner", "dependents"}]
    fields.append("TenureMonths")
    print(f"  Across all customers in the file, {customers['churn'].eq('Yes').mean():.1%} left.")
    gaps = []
    for partner, label in [("No", "Without a partner"), ("Yes", "With a partner")]:
        cohort = seniors.loc[seniors["partner"].eq(partner)].rename(
            columns={"tenure": "TenureMonths"}
        )
        left = cohort["churn"].eq("Yes")
        observed = left.groupby(cohort[BILLING]).agg(["mean", "size"])
        model = churn_model(fields).fit(cohort, left)
        paperless, paper = [
            model.predict_proba(cohort.assign(**{BILLING: option}))[:, 1].mean()
            for option in ["Yes", "No"]
        ]
        gap = 100 * (paperless - paper)
        gaps.append(gap)
        print(f"  {label} ({left.mean():.1%} left overall). "
              f"Observed churn was {observed.at['Yes', 'mean']:.1%} with paperless "
              f"billing ({observed.at['Yes', 'size']:,} customers) and "
              f"{observed.at['No', 'mean']:.1%} with paper bills "
              f"({observed.at['No', 'size']:,} customers).")
        print(f"    Adjusted estimates — {paperless:.1%} vs. {paper:.1%} "
              f"({gap:+.1f} percentage points for paperless).")
    if min(gaps) > 0:
        print("  Paperless billing was linked to higher churn in both groups after "
              "accounting for tenure, contract, monthly bill, payment method, gender and services.")
    else:
        print("  The adjusted estimates show no consistent increase across both groups.")
    print("  These records cannot establish whether changing how customers receive "
          "their bills would change churn.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    compare_longtime_customers(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
