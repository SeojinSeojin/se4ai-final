"""Compare three ways to spend the same limited campaign contact budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
TARGET = "RESPONSE+"
RULES = ("Richest customers", "Past spending and campaign yeses", "Response model")


def evaluate(customers):
    outcomes = customers[TARGET].astype(int)
    # Use fields available from the customer record before the campaign.
    # The two Z fields are campaign-wide constants in this file.
    features = customers.drop(columns=[TARGET, "Z_COSTCONTACT", "Z_REVENUE"])
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore", sparse_output=False), symbolic),
    ])
    model = make_pipeline(
        preprocess,
        HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=15, l2_regularization=1, random_state=42
        ),
    )
    # Identical input profiles must not occur on both sides of a split.
    groups = pd.util.hash_pandas_object(features, index=False)
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    selected = {rule: [] for rule in RULES}
    for train, test in folds.split(features, outcomes, groups):
        held_out = customers.iloc[test]
        count = len(test) // 10
        fitted = clone(model).fit(features.iloc[train], outcomes.iloc[train])

        # Give spending and past acceptances equal weight on a common scale.
        history_score = held_out[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]].rank(
            pct=True, na_option="bottom"
        ).mean(axis=1)
        scores = (
            held_out["INCOME"].fillna(-np.inf),
            history_score,
            fitted.predict_proba(features.iloc[test])[:, 1],
        )
        for rule, score in zip(RULES, scores):
            ranking = np.argsort(-np.asarray(score), kind="stable")
            selected[rule].append(held_out.iloc[ranking[:count]])
    return {rule: pd.concat(rows) for rule, rows in selected.items()}


def print_answer(question, baseline, model):
    model_yes = int(model[TARGET].sum())
    baseline_yes = int(baseline[TARGET].sum())
    difference = model_yes - baseline_yes
    if difference:
        direction = "more" if difference > 0 else "fewer"
        verdict = "Yes" if difference > 0 else "No"
        print(f"{question} {verdict}. The model found {abs(difference)} {direction} "
              f"responders ({model_yes} versus {baseline_yes}) on the same budget.")
    else:
        print(f"{question} They tied, with {model_yes} responders each on the same budget.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].dropna(subset=[TARGET])
    with threadpool_limits(limits=1):
        selected = evaluate(customers)

    print("Which customers should Sam contact?")
    print(f"We tested all three rules on {len(customers):,} customer records, "
          "using 10 held-out groups. The model was trained on the other groups each time.")
    print("Each rule could contact up to 1 in 10 customers per group, rounded down.")
    print("The current rule gives equal weight to customers' ranks for total spending "
          "and number of past campaign yeses.")
    print()
    print(f"{'Contact rule':<35} {'Contacts':>8} {'Yeses':>6} {'Yes rate':>9} "
          f"{'Avg past spend':>15} {'Avg tenure (days)':>18}")
    for rule, rows in selected.items():
        print(f"{rule:<35} {len(rows):>8,} {int(rows[TARGET].sum()):>6,} "
              f"{rows[TARGET].mean():>9.1%} {rows['MNTTOTAL'].mean():>15,.0f} "
              f"{rows['CUSTOMER_DAYS+'].mean():>18,.0f}")

    print()
    model = selected[RULES[2]]
    print_answer("1. Better than contacting the richest customers for campaign response?",
                 selected[RULES[0]], model)
    print_answer("2. More responders than the current spending-and-past-yeses rule?",
                 selected[RULES[1]], model)
    print("\nPast spending and tenure describe the selected customers' history. "
          "The file has no follow-up purchase or retention outcomes and cannot tell us "
          "how many responses were caused by contacting customers.")


if __name__ == "__main__":
    main()
