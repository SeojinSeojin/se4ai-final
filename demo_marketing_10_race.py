"""Compare customer contact lists at the same budget on unseen customers."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
OUTCOME = "RESPONSE+"
CONTACT_SHARE = 0.20
SEED = 42


def load_customers():
    customers = pd.read_csv(DATA, na_values="?", skipinitialspace=True)
    customers.columns = customers.columns.str.strip()
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers.loc[customers[OUTCOME].isin([0, 1])]


def top_contacts(scores, budget, tie_order):
    # Use the same outcome-independent tie breaker for each contact rule.
    ranking = pd.DataFrame({"score": scores, "tie": tie_order})
    return ranking.sort_values(
        ["score", "tie"], ascending=[False, True], na_position="last"
    ).head(budget).index


def main():
    customers = load_customers()
    train, holdout = train_test_split(
        customers, test_size=0.40, stratify=customers[OUTCOME], random_state=SEED
    )
    # Use only fields assumed available before the campaign. The two campaign
    # constants, the measured response, and historical complaints are excluded.
    features = train.drop(columns=[OUTCOME, "Z_COSTCONTACT", "Z_REVENUE", "COMPLAIN-"])
    features = features.select_dtypes(include="number")
    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, l2_regularization=2, random_state=SEED
    )
    model.fit(features, train[OUTCOME])
    predictions = pd.Series(
        model.predict_proba(holdout[features.columns])[:, 1], index=holdout.index
    )

    # Equal weight for spend and past yeses, measured by percentile so that
    # currency units do not swamp a count of campaigns.
    current = holdout[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]].rank(
        pct=True, na_option="bottom"
    ).mean(axis=1)
    budget = max(1, int(CONTACT_SHARE * len(holdout)))
    tie_order = np.random.default_rng(SEED).permutation(len(holdout))
    lists = {
        "Richest customers": top_contacts(holdout["INCOME"], budget, tie_order),
        "Most spent and most past yeses": top_contacts(current, budget, tie_order),
        "Predicted most likely to say yes": top_contacts(predictions, budget, tie_order),
    }
    results = {}
    print(f"Same budget for each list, {budget} contacts out of "
          f"{len(holdout)} held-out customers (about {CONTACT_SHARE:.0%}).")
    print("The current rule gives equal weight to spend rank and past campaign yes rank.")
    print()
    for name, contacts in lists.items():
        responders = int(holdout.loc[contacts, OUTCOME].sum())
        results[name] = responders
        print(f"{name:34} {responders:3}/{budget} said yes ({responders / budget:.1%})")

    learned = results["Predicted most likely to say yes"]
    print()
    for question, baseline in [
        ("Is the model better than contacting the richest customers?", "Richest customers"),
        ("Does it find more responders than your current rule?", "Most spent and most past yeses"),
    ]:
        difference = learned - results[baseline]
        if difference > 0:
            answer = f"Yes. It found {difference} more responders at the same budget."
        elif difference < 0:
            answer = f"No. It found {-difference} fewer responders at the same budget."
        else:
            answer = "It tied at the same budget."
        print(question)
        print(answer)
    print()
    print("These are results for one past campaign. The data measure campaign response. "
          "Future purchases, retention, and extra sales caused by contacting customers "
          "would need separate evidence.")


if __name__ == "__main__":
    main()
