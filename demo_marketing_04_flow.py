"""Replay coupon decisions using only information available at sign-up."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SIGNUP_FIELDS = [
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
]
PURCHASE_FIELDS = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
OUTCOME_FIELDS = PURCHASE_FIELDS + ["RESPONSE+", "CUSTOMER_DAYS+"]
SEED_SIZE = 600
REFERENCE_SIZE = 300
UPDATE_EVERY = 100
BUDGET_PERCENT = 15
MAX_CHANGES_PERCENT = 3
STABLE_UPDATES = 3


def coupon_value(customers, purchase_scale, tenure_low, tenure_high):
    # The three priorities contribute equally on a common 0–1 scale.
    # Deal purchases overlap with channel purchases, so count channels only.
    purchases = customers[PURCHASE_FIELDS].sum(axis=1, min_count=len(PURCHASE_FIELDS))
    purchase_value = (purchases / purchase_scale).clip(0, 1)
    tenure_value = ((customers["CUSTOMER_DAYS+"] - tenure_low) /
                    (tenure_high - tenure_low)).clip(0, 1)
    return (purchase_value + customers["RESPONSE+"] + tenure_value) / 3


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    order = np.random.default_rng(42).permutation(len(customers))
    seed_end = SEED_SIZE
    reference_end = seed_end + REFERENCE_SIZE
    seed = customers.iloc[order[:seed_end]]
    reference = customers.iloc[order[seed_end:reference_end]][SIGNUP_FIELDS]
    stream = customers.iloc[order[reference_end:]]
    history = pd.concat([seed, stream])
    purchase_scale = max(1, seed[PURCHASE_FIELDS].sum(
        axis=1, min_count=len(PURCHASE_FIELDS)
    ).quantile(0.90))
    tenure_low, tenure_high = seed["CUSTOMER_DAYS+"].quantile([0.10, 0.90])
    tenure_high = max(tenure_low + 1, tenure_high)
    values = coupon_value(history, purchase_scale, tenure_low, tenure_high)

    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=30))

    def update_model(seen):
        known = values.iloc[:SEED_SIZE + seen].dropna()
        model.fit(history.loc[known.index, SIGNUP_FIELDS], known)
        scores = model.predict(reference)
        # Place the cutoff between the last eligible and first ineligible scores.
        slots = len(reference) * BUDGET_PERCENT // 100
        scores_sorted = np.sort(scores)
        cutoff = (scores_sorted[-slots - 1] + scores_sorted[-slots]) / 2
        return cutoff, scores > cutoff

    cutoff, previous_advice = update_model(0)
    sent = 0
    streak = 0
    stable_at = None
    print("Coupon advice for Sam")
    print(f"Budget: up to {BUDGET_PERCENT} coupons per 100 sign-ups, with unused slots carried forward.")
    print("The score gives equal weight to likely purchases, campaign response and time as a customer.")
    print("It uses sign-up details only. Time as a customer is a proxy for staying.")
    print("Historical records are replayed in shuffled order. At each update, we assume")
    print("the outcomes for that batch are known. The data does not measure the coupon's added effect.")
    print(f"We start with {SEED_SIZE} past customers and check advice on the same")
    print(f"{REFERENCE_SIZE} separate profiles after each update, assuming budget is available.")

    for start in range(0, len(stream), UPDATE_EVERY):
        batch = stream.iloc[start:start + UPDATE_EVERY]
        scores = model.predict(batch[SIGNUP_FIELDS])
        for seen, (row, score) in enumerate(zip(batch.index, scores), start=start + 1):
            if score <= cutoff:
                advice = "Skip coupon"
            elif sent >= seen * BUDGET_PERCENT // 100:
                advice = "Skip coupon (budget limit)"
            else:
                advice = "Send coupon"
                sent += 1
            print(f"Sign-up {seen:4d} (CSV record {row + 1:4d})  {advice}")

        cutoff, current_advice = update_model(seen)
        changes = np.count_nonzero(current_advice != previous_advice)
        print(f"After {seen} sign-ups, advice changed for {changes} of {len(reference)} check profiles.")
        if 100 * changes <= MAX_CHANGES_PERCENT * len(reference):
            streak += 1
            if streak == STABLE_UPDATES:
                stable_at = seen
        else:
            streak = 0
            stable_at = None
        previous_advice = current_advice

    print(f"\nCoupon total: {sent} of {len(stream)} sign-ups.")
    print(f"Stability means at most {MAX_CHANGES_PERCENT}% of check profiles change advice")
    print(f"at each of {STABLE_UPDATES} consecutive updates.")
    if stable_at is None:
        print(f"We have not seen enough sign-ups to meet that standard after {len(stream)} sign-ups.")
    else:
        print(f"Advice was stable enough after {stable_at} new sign-ups and stayed within")
        print("that limit through the end of the replay.")


if __name__ == "__main__":
    main()
