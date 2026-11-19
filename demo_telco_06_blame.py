"""Compare long-tenure customers and estimate the billing association by household."""

import pandas as pd
from sklearn.model_selection import train_test_split

from demo_telco_01_remember import DATA
from demo_telco_02_remember import MONTHLY
from demo_telco_05_blame import fit_churn


BILLING = "paperlessBilling"
DEMOGRAPHICS = ["SeniorCitizen", "partner", "dependents"]
BILLING_FEATURES = [
    BILLING, "tenure", "contract", "internetService", "onlineSecurity",
    "techSupport", "paymentMethod", MONTHLY,
]


def show_long_tenure(customers):
    months = pd.to_numeric(customers["tenure"], errors="coerce")
    peers = customers.loc[months.between(36, 59)]
    groups = [
        peers.loc[peers["left"]],
        customers.loc[months.ge(60) & ~customers["left"]],
        peers.loc[~peers["left"]],
    ]
    print("1. What separates customers who leave after several years from those who stay longer?")
    for group, label in zip(groups, ["left at 3 to under 5 years", "stayed 5 years or more",
                                     "stayed and had 3 to under 5 years of service"]):
        print(f"  {len(group):,} customers {label}.")
    print("  The figures below are in that same order and use known answers.")
    for column, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("techSupport", "No", "Internet service without tech support"),
        ("onlineSecurity", "No", "Internet service without online security"),
    ]:
        shares = [f"{group[column].dropna().eq(value).mean():.0%}" for group in groups]
        print(f"  {label} — {' / '.join(shares)}")
    print("  Month-to-month contracts stand out even among customers with similar tenure. "
          "The records show what these customers had in common when observed.")


def show_billing(customers):
    known = customers.loc[customers[BILLING].isin(["Yes", "No"])].dropna(subset=DEMOGRAPHICS)
    train, test = train_test_split(known, test_size=0.30, random_state=42,
                                   stratify=known["left"])
    baseline = train["left"].mean()
    print("\n2. Is paperless billing linked to higher churn in higher-risk demographics?")
    print(f"  Higher risk means a group had above-average churn in the training records "
          f"({baseline:.1%} overall). Groups combine senior status, partner status and "
          "dependent status. Each reported group had at least 30 customers on each billing "
          "option in training.")
    differences = []
    for (senior, partner, dependents), group in train.groupby(DEMOGRAPHICS):
        billing_counts = group[BILLING].value_counts()
        if group["left"].mean() <= baseline or billing_counts.reindex(
            ["Yes", "No"], fill_value=0
        ).min() < 30:
            continue
        held_out = test.loc[test["SeniorCitizen"].eq(senior) & test["partner"].eq(partner)
                            & test["dependents"].eq(dependents)]
        model = fit_churn(group, BILLING_FEATURES)
        paperless, paper = [
            model.predict_proba(held_out[BILLING_FEATURES].assign(
                **{BILLING: option}
            ))[:, 1].mean()
            for option in ["Yes", "No"]
        ]
        difference = 100 * (paperless - paper)
        differences.append(difference)
        label = ", ".join([
            "Seniors" if senior else "Non-seniors",
            "with a partner" if partner == "Yes" else "without a partner",
            "with dependents" if dependents == "Yes" else "without dependents",
        ])
        print(f"  {label} ({group['left'].mean():.1%} churn in training, "
              f"{len(held_out):,} scored) — {paperless:.1%} paperless vs. {paper:.1%} paper "
              f"({difference:+.1f} percentage points).")
    if differences and min(differences) > 0:
        print(f"  Paperless billing was linked to higher estimated churn in all "
              f"{len(differences)} reported groups.")
    print("  Each pair compares the same held-back customers at the same tenure, contract, "
          "services, payment method and monthly bill. These are associations. The data "
          "cannot tell us whether switching customers to paper would keep them longer.")


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    show_long_tenure(customers)
    show_billing(customers)


if __name__ == "__main__":
    main()
