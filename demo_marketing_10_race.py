"""Compare three ways to fill a fixed-size campaign contact list."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CONTACT_FRACTION = 0.20


def compare_rankings(customers):
    response = customers[RESPONSE].astype(int)
    # Treat the other customer fields as snapshots available before outreach.
    features = customers.drop(columns=[RESPONSE, "Z_COSTCONTACT", "Z_REVENUE"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    # Keep matching profiles together even when their response labels differ.
    groups = pd.util.hash_pandas_object(features, index=False)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    responders = {"Model": 0, "Highest income": 0, "Past spending and yeses": 0}
    contacts = 0

    for train, test in folds.split(features, response, groups=groups):
        model = HistGradientBoostingClassifier(
            max_iter=120, max_leaf_nodes=15, l2_regularization=1, random_state=42
        )
        model.fit(features.iloc[train], response.iloc[train])

        held_out = customers.iloc[test]
        # Percentiles put dollars and campaign counts on the same scale.
        history_score = (
            held_out[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]]
            .rank(pct=True, na_option="bottom")
            .mean(axis=1)
        )
        scores = {
            "Model": pd.Series(
                model.predict_proba(features.iloc[test])[:, 1], index=held_out.index
            ),
            "Highest income": held_out["INCOME"].fillna(float("-inf")),
            "Past spending and yeses": history_score,
        }
        budget = int(len(test) * CONTACT_FRACTION)
        contacts += budget
        for rule, score in scores.items():
            selected = score.nlargest(budget, keep="first").index
            responders[rule] += int(response.loc[selected].sum())

    return contacts, responders


def print_answer(question, model_count, baseline_count):
    difference = model_count - baseline_count
    if difference > 0:
        result = f"Yes. The model found {difference} more responders"
    elif difference < 0:
        result = f"No. The model found {-difference} fewer responders"
    else:
        result = "They tied. Both found the same number of responders"
    print(f"{question}\n{result} for the same number of contacts.\n")


def main():
    raw = pd.read_csv(DATA, na_values="?")
    customers = raw.dropna(subset=[RESPONSE]).drop_duplicates()
    contacts, responders = compare_rankings(customers)

    print("Who should get the next campaign?")
    print(
        f"We tested {len(customers):,} customer records in five held-out groups, "
        "keeping one copy of each identical record."
    )
    print(
        f"Each rule could contact up to {CONTACT_FRACTION:.0%} of each group, "
        f"for {contacts:,} contacts per rule in total."
    )
    print("The model learned from other groups before ranking each group.")
    print("The current rule weights spending rank and past campaign yes rank equally.\n")
    print(f"{'Contact rule':<25} {'Responders':>10} {'Response rate':>15}")
    for rule, count in responders.items():
        print(f"{rule:<25} {count:>10,} {count / contacts:>15.1%}")
    print()

    print_answer(
        "Is the model better than contacting the richest customers?",
        responders["Model"], responders["Highest income"],
    )
    print_answer(
        "Does it find more responders than targeting past spenders and past yeses?",
        responders["Model"], responders["Past spending and yeses"],
    )
    print(
        "This comparison counts recorded campaign yeses. "
        "The file has past spending and time as a customer, "
        "but does not track later purchases or who stayed after the campaign. "
        "It also cannot tell us how many extra yeses contacting people would cause."
    )


if __name__ == "__main__":
    main()
