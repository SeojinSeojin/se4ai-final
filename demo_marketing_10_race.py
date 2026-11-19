"""Compare three ways to spend the same campaign contact budget."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import COUPON_SHARE
from demo_marketing_06_justify import TENURE
from demo_marketing_07_choose import FEATURES, rank


def compare(question, rule, model_contacts, baseline, response):
    model_yes = int(response.loc[model_contacts].sum())
    baseline_yes = int(response.loc[baseline].sum())
    slots = len(baseline)
    difference = model_yes - baseline_yes
    print(f"\n{question}")
    print(f"  Model: {model_yes} of {slots} said yes ({model_yes / slots:.1%}).")
    print(f"  {rule}: {baseline_yes} of {slots} said yes "
          f"({baseline_yes / slots:.1%}).")
    if difference:
        direction = "more" if difference > 0 else "fewer"
        answer = "Yes" if difference > 0 else "No"
        print(f"  {answer}. The model found {abs(difference)} {direction} responders.")
    else:
        print("  The two lists found the same number of responders.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    earlier = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    customers["past yeses"] = customers[earlier].sum(axis=1, min_count=len(earlier))
    known = customers.loc[customers[RESPONSE].isin([0, 1])]
    history, check = train_test_split(
        known, test_size=0.25, random_state=42, stratify=known[RESPONSE]
    )
    check = check.sort_index()
    features = [*FEATURES, "MNTTOTAL", "past yeses"]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(history[features], history[RESPONSE])

    slots = max(1, int(len(check) * COUPON_SHARE))
    model_contacts = rank(model, check[features], check.index).head(slots).index
    richest = check["INCOME"].sort_values(ascending=False, kind="stable").head(slots).index
    current_scores = check[["MNTTOTAL", "past yeses"]].rank(pct=True).fillna(0).mean(axis=1)
    current = current_scores.sort_values(ascending=False, kind="stable").head(slots).index

    print(f"Each rule gets {slots} contacts (about {COUPON_SHARE:.0%} of the "
          f"{len(check)} customers set aside for the comparison).")
    print("The model learned from other customers and ranks by estimated chance of "
          "saying yes. The spending-and-campaign rule gives equal weight to each "
          "customer's spending rank and past yeses rank.")
    compare("1. Does the model beat calling our richest customers?",
            "Richest customers", model_contacts, richest, check[RESPONSE])
    compare("2. Does the model beat targeting high spenders with the most past yeses?",
            "Spending and past yeses", model_contacts, current, check[RESPONSE])

    print("\nWhat did each list look like before the campaign?")
    for label, contacts in [("Model", model_contacts), ("Richest", richest),
                            ("Spending and past yeses", current)]:
        selected = check.loc[contacts]
        print(f"  {label}: median past spend {selected['MNTTOTAL'].median():,.0f}, "
              f"median time as a customer {selected[TENURE].median():,.0f} days.")
    print("Past spending and time as a customer give context. This comparison "
          "measures campaign response. Future buying and retention would need follow-up data.")


if __name__ == "__main__":
    main()
