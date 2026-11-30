"""Compare three ways to spend the same campaign contact budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits


DATA_PATH = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CONTACT_SHARE = 0.20
RESPONSE = "RESPONSE+"
SPEND = "MNTTOTAL"
PAST_ACCEPTANCES = "ACCEPTEDCMPOVERALL"
TENURE = "CUSTOMER_DAYS+"

# Use customer history available before the campaign being predicted.
# The CSV uses uppercase initials for numeric fields, including the 0/1 flags.
FEATURES = [
    "INCOME", "KIDHOME", "TEENHOME", "RECENCY", TENURE, SPEND,
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS", "NUMDEALSPURCHASES+",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+", PAST_ACCEPTANCES,
]


def compare(model_results, baseline_results):
    difference = model_results - baseline_results
    if difference == 0:
        return f"The model tied, finding {model_results} responders."
    direction = "more" if difference > 0 else "fewer"
    answer = "Yes" if difference > 0 else "No"
    return (
        f"{answer} in this test. The model found {model_results} responders "
        f"versus {baseline_results}, or {abs(difference)} {direction}."
    )


def main():
    customers = pd.read_csv(DATA_PATH, na_values="?")
    customers = customers.dropna(subset=[RESPONSE])
    history = customers[FEATURES]
    responses = customers[RESPONSE].astype(int)

    # Keep matching customer histories together because the file has no customer ID.
    groups = pd.util.hash_pandas_object(history, index=False)
    splitter = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)
    train, test = next(splitter.split(history, responses, groups))
    # Shuffle once so that ties, particularly among past campaign counts,
    # are settled independently of file order and response.
    test = np.random.default_rng(42).permutation(test)
    held_out = customers.iloc[test]
    budget = max(1, int(len(held_out) * CONTACT_SHARE))

    model = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, learning_rate=0.05, random_state=42
    )
    with threadpool_limits(limits=1, user_api="openmp"):
        model.fit(history.iloc[train], responses.iloc[train])
        probabilities = model.predict_proba(history.iloc[test])[:, 1]

    # The current policy's exact formula is unspecified. Give spending and
    # past acceptances equal weight by averaging their percentile ranks.
    current_score = held_out[[SPEND, PAST_ACCEPTANCES]].rank(
        pct=True, na_option="bottom"
    ).mean(axis=1)
    scores = {
        "Highest income": held_out["INCOME"],
        "Past spending and campaign yeses": current_score,
        "Predicted campaign response": pd.Series(probabilities, index=held_out.index),
    }

    print("Who should get the next campaign?")
    print(
        f"We replayed a past campaign on {len(held_out):,} customer records held "
        f"back from training. Each strategy got {budget} contacts "
        f"(about {CONTACT_SHARE:.0%} of the group)."
    )
    print("The spending-and-yeses rule gives both rankings equal weight.")
    print()
    print(f"{'Contact strategy':36} {'Responders':>10} {'Response rate':>14}"
          f" {'Avg past spend':>15} {'Avg tenure':>12}")
    counts = {}
    for strategy, score in scores.items():
        selected = held_out.loc[score.sort_values(ascending=False, kind="stable").head(budget).index]
        count = int(selected[RESPONSE].sum())
        counts[strategy] = count
        print(f"{strategy:36} {count:10d} {count / budget:14.1%}"
              f" {selected[SPEND].mean():15,.0f} {selected[TENURE].mean():8,.0f} days")

    model_count = counts["Predicted campaign response"]
    print()
    print("Is this better than contacting the richest customers?")
    print(compare(model_count, counts["Highest income"]))
    print()
    print("Does this beat our spending-and-past-yeses rule?")
    print(compare(model_count, counts["Past spending and campaign yeses"]))
    print()
    print(
        "These results measure campaign response. Past spending and tenure describe "
        "the selected groups. The file does not track later purchases or retention, "
        "or show how many responses the outreach itself caused."
    )


if __name__ == "__main__":
    main()
