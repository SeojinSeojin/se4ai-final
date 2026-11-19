"""Compare contact lists at the same budget on held-out campaign records."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, SPEND, TENURE
from demo_marketing_04_flow import BUDGET_SHARE
from demo_marketing_06_justify import FEATURES
from demo_marketing_07_choose import shortlist


def compare(question, outcome, model_list, baseline_list, baseline, description):
    model_hits = int(outcome.loc[model_list].sum())
    baseline_hits = int(outcome.loc[baseline_list].sum())
    difference = model_hits - baseline_hits
    slots = len(model_list)
    print(f"\n{question}")
    print(f"  {description}: {model_hits}/{slots} ({model_hits / slots:.1%}) "
          f"on the model's list versus {baseline_hits}/{slots} "
          f"({baseline_hits / slots:.1%}) for {baseline}.")
    if difference:
        direction = "more" if difference > 0 else "fewer"
        print(f"  The model found {abs(difference)} {direction} at the same contact cost.")
    else:
        print("  The two lists tied at the same contact cost.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    past_campaigns = [name for name in customers
                      if name.startswith("ACCEPTEDCMP") and name[-1].isdigit()]
    customers = customers.dropna(subset=[RESPONSE, TENURE, *CHANNELS]).copy()
    customers["past_yes"] = customers[past_campaigns].sum(axis=1, skipna=False)
    purchases = customers[CHANNELS].sum(axis=1)
    history, test = train_test_split(
        customers, test_size=0.30, random_state=42, stratify=customers[RESPONSE]
    )
    purchase_bar = purchases.loc[history.index].median()
    tenure_bar = history[TENURE].median()
    responded = customers[RESPONSE].eq(1)
    all_goals = responded & purchases.ge(purchase_bar) & customers[TENURE].ge(tenure_bar)

    columns = [*FEATURES, "INCOME", "past_yes"]
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    ).fit(history[columns], all_goals.loc[history.index])
    model_list = shortlist(model, test[columns])
    slots = len(model_list)
    income_list = test.sort_values("INCOME", ascending=False, kind="stable").head(slots).index
    current_score = test[[SPEND, "past_yes"]].rank(pct=True).mean(axis=1, skipna=False)
    current_list = current_score.sort_values(ascending=False, kind="stable").head(slots).index

    print(f"Past campaign replay with {len(test)} customers held aside for comparison.")
    print(f"Each strategy gets {slots} contacts, about {BUDGET_SHARE:.0%} of the group.")
    print(f"The model looks for customers who said yes, had at least {purchase_bar:g} "
          f"recorded purchases and had been customers for at least {tenure_bar:g} days.")
    print("The purchase and tenure cutoffs come from the records used to train the model.")
    compare("Is it better than contacting the richest customers?", all_goals,
            model_list, income_list, "highest income first", "Customers meeting all three goals")
    compare("Does it find more responders than our current list?", responded,
            model_list, current_list, "the current rule", "Customers who said yes")
    print("  The current rule gives equal weight to spending rank and past acceptance rank.")
    print("\nRecorded purchases and tenure describe past behavior. This replay shows how "
          "the lists compare on one past offer. Future sales and retention remain unmeasured.")


if __name__ == "__main__":
    main()
