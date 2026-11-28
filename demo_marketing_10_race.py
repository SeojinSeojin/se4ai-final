"""Compare customer targeting rules at the same contact budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CONTACT_SHARE = 0.20
RESPONSE = "RESPONSE+"
FEATURES = [
    "INCOME", "RECENCY", "MNTTOTAL", "MNTWINES", "ACCEPTEDCMPOVERALL",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+", "CUSTOMER_DAYS+",
]
MODEL, RICHEST, CURRENT = "Response model", "Richest first", "Spend and past yeses"


def top_contacts(scores, budget):
    """Break score ties by original file order for every rule."""
    return scores.sort_values(ascending=False, kind="stable").head(budget).index


def compare(customers):
    outcomes = customers[RESPONSE]
    features = customers[FEATURES]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    selections = {name: [] for name in (MODEL, RICHEST, CURRENT)}

    for train, test in folds.split(features, outcomes):
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, learning_rate=0.05, random_state=42
        )
        model.fit(features.iloc[train], outcomes.iloc[train])
        held_out = customers.iloc[np.sort(test)]
        model_scores = pd.Series(
            model.predict_proba(held_out[FEATURES])[:, 1], index=held_out.index
        )
        # Percentile ranks put dollars and campaign counts on the same scale.
        history = held_out[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]]
        current_scores = history.rank(pct=True).fillna(0).mean(axis=1)
        scores = {
            MODEL: model_scores,
            RICHEST: held_out["INCOME"].fillna(-np.inf),
            CURRENT: current_scores,
        }
        budget = round(CONTACT_SHARE * len(held_out))
        for name, ranking in scores.items():
            selections[name].extend(top_contacts(ranking, budget))

    return {name: customers.loc[indices] for name, indices in selections.items()}


def answer(question, results, baseline):
    model_yes = int(results[MODEL][RESPONSE].sum())
    baseline_yes = int(results[baseline][RESPONSE].sum())
    difference = model_yes - baseline_yes
    if difference == 0:
        conclusion = "They tied on recorded campaign responses."
    else:
        direction = "more" if difference > 0 else "fewer"
        verdict = "Yes" if difference > 0 else "No"
        conclusion = (
            f"{verdict}. The model found {abs(difference)} {direction} recorded "
            "responders at the same contact budget."
        )
    print(f"\n{question}\n{conclusion}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.dropna(subset=[RESPONSE])
    results = compare(customers)
    budget = len(results[MODEL])
    print("Which customers should we contact?")
    print(
        f"We assumed a budget of about {CONTACT_SHARE:.0%} of customers. "
        "We split customers into five groups and ranked each group using a model "
        "trained on the other four. Every rule got the same number of contacts "
        f"in each group ({budget:,} contacts out of {len(customers):,} overall)."
    )
    print(
        "We gave spending rank and past campaign acceptance rank equal weight "
        "to represent your current rule."
    )
    print()
    for name, selected in results.items():
        yeses = int(selected[RESPONSE].sum())
        print(f"{name:<23} {yeses:>3} of {budget} responded ({yeses / budget:.1%})")

    answer("Is this better than contacting the richest customers?", results, RICHEST)
    answer(
        "Does this find more responders than using spend and past campaign yeses?",
        results,
        CURRENT,
    )
    print(
        "\nThese are results from a past campaign. Spending and tenure describe "
        "customer history. The data cannot tell us who will buy or stay after "
        "the next contact, or how many responses contacting them would cause."
    )


if __name__ == "__main__":
    main()
