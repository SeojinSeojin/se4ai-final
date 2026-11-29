"""Compare three ways to fill the same mail and phone shortlist."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CATALOG, DATA, RESPONSE, STORE, TENURE, WEB
from demo_marketing_04_flow import COUPON_SHARE
from demo_marketing_05_blame import EARLIER
from demo_marketing_06_justify import FIELDS
from demo_marketing_07_choose import rank
from demo_marketing_09_spot import INCOME, SPEND


def answer(question, model_yes, baseline_yes):
    gap = model_yes - baseline_yes
    if gap == 0:
        result = "Both lists found the same number of people who said yes."
    elif gap > 0:
        result = f"Yes. The model found {gap} more people who said yes."
    else:
        result = f"No. The model found {-gap} fewer people who said yes."
    print(f"\n{question}\n{result}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers["Purchases"] = customers[[STORE, WEB, CATALOG]].sum(axis=1, min_count=3)
    customers["Earlier offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])].dropna(
        subset=[INCOME, SPEND, "Earlier offers"]
    )
    history, candidates = train_test_split(
        campaign, test_size=0.25, random_state=42, stratify=campaign[RESPONSE]
    )
    fields = list(FIELDS)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(history[fields], history[RESPONSE])
    slots = max(1, int(len(candidates) * COUPON_SHARE))

    # Give recorded spending and earlier acceptances equal weight on a common scale.
    current = candidates[[SPEND, "Earlier offers"]].rank(pct=True).mean(axis=1)
    rankings = {
        "Highest income": candidates[INCOME].sort_values(ascending=False, kind="stable"),
        "High spend and past yeses": current.sort_values(ascending=False, kind="stable"),
        "Model's picks": rank(model, candidates[fields]),
    }
    print(f"Each rule gets {slots} contacts among the same {len(candidates)} customers "
          f"({COUPON_SHARE:.0%} budget, rounded down).")
    print("We used recorded income as the measure of wealth and weighted spending and "
          "past yeses equally by rank for your current rule.")
    print("The model learned from other customers using shopping frequency, how recently "
          "they shopped, time as a customer, and earlier offers accepted.")
    print("\nWe counted actual yeses to the latest offer on each list.")
    print(f"{'Contact rule':27} {'Said yes':>14} {'Past buys avg.':>15} {'Customer years avg.':>20}")
    yes_counts = []
    for name, scores in rankings.items():
        selected = candidates.loc[scores.head(slots).index]
        yes = int(selected[RESPONSE].sum())
        yes_counts.append(yes)
        print(f"{name:27} {yes:4} ({yes / slots:5.1%}) "
              f"{selected['Purchases'].mean():15.1f} {selected[TENURE].mean() / 365.25:20.1f}")

    richest_yes, current_yes, model_yes = yes_counts
    answer("Does the model beat contacting the richest customers?", model_yes, richest_yes)
    answer("Does it beat contacting high spenders who said yes most often?",
           model_yes, current_yes)
    print("\nPurchases and customer years describe past behavior. This comparison measures "
          "offer acceptance and leaves future purchases and retention untested.")


if __name__ == "__main__":
    main()
