"""Predict two marketing outcomes from similar historical customers."""

import heapq
import random
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
NEIGHBORS = 25
PROFILE = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
)
CAMPAIGN_HISTORY = (
    "RECENCY", "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
CHANNELS = (
    ("In store", "NUMSTOREPURCHASES+"),
    ("Online", "NUMWEBPURCHASES+"),
    ("By catalog", "NUMCATALOGPURCHASES+"),
)


def estimate(names, training, examples, features, target):
    """Return each example's prediction and actual value, plus the training mean."""
    columns = [names.index(name) for name in (*features, target)]
    tbl = ezr.Tbl([
        [names[i] for i in columns],
        *([row[i] for i in columns] for row in training if row[columns[-1]] != "?"),
    ])
    predictions = []
    for row in examples:
        query = [row[i] for i in columns[:-1]]
        neighbors = heapq.nsmallest(
            NEIGHBORS, tbl.rows, key=lambda past: ezr.xdist(tbl, query, past)
        )
        predictions.append((mean(past[-1] for past in neighbors), row[columns[-1]]))
    return predictions, ezr.mid(tbl.y[0])


def main():
    names, *rows = ezr.csv(str(DATA))
    random.Random(42).shuffle(rows)
    examples, training = rows[:120], rows[120:]

    votes, usual_yes = estimate(
        names, training, examples, PROFILE + CAMPAIGN_HISTORY, "RESPONSE+"
    )
    score, _ = votes[0]
    print("Should we call this customer?")
    print("  Example customer from the group set aside for checking.")
    print(f"  Predicted answer: {'Yes' if score >= 0.5 else 'No'}.")
    print(f"  {score:.0%} of similar customers said yes, compared with "
          f"{usual_yes:.0%} across the historical customers used for prediction.")
    print("  When calls are limited, start with customers with the highest scores.")
    ranked = sorted(
        ((score, actual) for score, actual in votes if actual != "?"),
        key=lambda pair: pair[0], reverse=True,
    )
    top = ranked[:max(1, len(ranked) // 5)]
    print(f"  In the check group, {mean(actual for _, actual in top):.0%} of the "
          f"top {len(top)} prospects said yes, versus "
          f"{mean(actual for _, actual in ranked):.0%} overall.")
    print("  This assumes the recorded spending, recency and earlier campaign "
          "answers were known before the campaign being predicted.")

    print("\nHow often will a new sign-up shop with us?")
    print("  Example using only the same customer's sign-up profile.")
    print("  Estimated purchases over the period covered by the historical counts.")
    for label, target in CHANNELS:
        predictions, typical = estimate(names, training, examples, PROFILE, target)
        predicted, _ = predictions[0]
        known = [(guess, actual) for guess, actual in predictions if actual != "?"]
        error = mean(abs(guess - actual) for guess, actual in known)
        baseline_error = mean(abs(typical - actual) for _, actual in known)
        print(f"  {label}: {predicted:.1f} purchases. In the check group, "
              f"the average miss was {error:.1f} purchases "
              f"({baseline_error:.1f} using the same historical average for everyone).")
    print("  The file gives no time window for the counts, so these are estimates "
          "of purchase totals.")


if __name__ == "__main__":
    main()
