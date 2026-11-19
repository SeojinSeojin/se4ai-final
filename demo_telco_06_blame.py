"""Compare longtime customers and assess paperless billing in higher-risk households."""

import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

from demo_marketing_05_blame import describe
from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import PAYMENT, PROFILE, fit_churn

BILLING = "paperlessBilling"
DEMOGRAPHICS = ["SeniorCitizen", "partner", "dependents", "gender"]


def print_longtime(customers):
    print("What separates longtime customers who left from customers who stayed longer?")
    left = customers["churn"].eq("Yes")
    longtime = customers.loc[(left & customers["tenure"].ge(36)) |
                             (~left & customers["tenure"].ge(60))]
    left = longtime["churn"].eq("Yes")
    print(f"  Compared {left.sum():,} customers who left after at least 3 years with "
          f"{(~left).sum():,} still with us after at least 5 years.")
    profile = longtime[[BILL]].copy()
    labels = {BILL: "Monthly bill (dollars)"}
    for column, (value, label) in {
        **PROFILE, "internetService": ("Fiber_optic", "Has fiber internet")
    }.items():
        matches = longtime[column].astype("string").eq(value)
        profile[column] = matches.to_numpy(dtype=float, na_value=float("nan")) * 100
        labels[column] = f"{label} (percent)"
    describe(profile, left, labels, ("customer who left", "customer who stayed"))
    print("  The groups have different tenure cutoffs, so these clues may partly reflect tenure.")


def print_paperless(customers):
    print("\nIs paperless billing linked to higher churn in higher-risk demographics?")
    known = customers.dropna(subset=DEMOGRAPHICS)
    groups = ["SeniorCitizen", "partner", "dependents"]
    discovery, evaluation = train_test_split(
        known, test_size=0.5, random_state=42, stratify=known["churn"]
    )
    rates = discovery.assign(left=discovery["churn"].eq("Yes")).groupby(groups)["left"]
    summary = rates.agg(["size", "mean"]).query("size >= 100")
    senior, partner, dependents = summary["mean"].idxmax()
    segment = evaluation.loc[
        evaluation[groups].eq([senior, partner, dependents]).all(axis=1)
        & evaluation[BILLING].isin(["Yes", "No"])
    ]
    print(f"  In the first half of the records, the highest-churn demographic group "
          f"with at least 100 customers was {'seniors' if senior else 'non-seniors'} "
          f"{'with' if partner == 'Yes' else 'without'} a partner and "
          f"{'with' if dependents == 'Yes' else 'without'} dependents "
          f"({summary['mean'].max():.1%} left).")
    print(f"  In the other half, {len(segment):,} customers in that group had known billing preferences.")
    left = segment["churn"].eq("Yes")
    features = segment[[BILLING, "gender", "tenure", BILL, "contract", "internetService", PAYMENT]].copy()
    # Tenure is measured in months despite its lowercase header.
    features = features.rename(columns={"tenure": "Tenure"})
    symbolic = [column for column in features if column[0].islower()]
    features[symbolic] = features[symbolic].fillna("Unknown")
    controls = features.drop(columns=BILLING)
    model = fit_churn(features, left)
    baseline = fit_churn(controls, left)
    gain = log_loss(left, baseline.predict_proba(controls), normalize=False)
    gain -= log_loss(left, model.predict_proba(features), normalize=False)
    p_value = chi2.sf(2 * gain, 1)

    rates = {}
    for choice, label in [("Yes", "Paperless"), ("No", "Paper bills")]:
        used = features[BILLING].eq(choice)
        rates[choice] = model.predict_proba(features.assign(**{BILLING: choice}))[:, 1].mean()
        print(f"  {label}: {left[used].mean():.1%} observed ({left[used].sum():,} of "
              f"{used.sum():,} left), {rates[choice]:.1%} after adjustment.")
    gap = 100 * (rates["Yes"] - rates["No"])
    if p_value < 0.05:
        direction = "higher" if gap > 0 else "lower"
        print(f"  Paperless billing was associated with {direction} churn after adjustment.")
    else:
        print("  The adjusted comparison gives no clear evidence of a billing-related difference.")
    print(f"  The adjusted gap was {gap:+.1f} percentage points (paperless minus paper, "
          f"p = {p_value:.2g}).")
    print("  Adjustment accounts for tenure, monthly bill, contract, internet service, "
          "payment method and gender.")
    print("  These records cannot establish whether switching billing preferences changes churn.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    numeric = ["tenure", BILL, "SeniorCitizen"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    print_longtime(customers)
    print_paperless(customers)


if __name__ == "__main__":
    main()
