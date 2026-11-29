"""Replay customer sign-ups and monitor changes in coupon recommendations."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
HISTORY_SIZE = 400
REFERENCE_SIZE = 400
BATCH_SIZE = 100
BUDGET_SHARE = 0.20
MAX_CHANGE = 0.05
CHECKS_REQUIRED = 3


def signup_features(customers):
    """Keep fields that can reasonably be collected on a signup form."""
    profile_fields = {"INCOME", "KIDHOME", "TEENHOME", "AGE"}
    fields = [
        name for name in customers
        if not name.endswith(("+", "-", "X"))
        and (name.upper() in profile_fields
             or name.upper().startswith(("MARITAL_", "EDUCATION_")))
    ]
    return customers.loc[:, fields]


def fit_model(profiles, responses):
    numeric = [name for name in profiles if name[0].isupper()]
    symbolic = [name for name in profiles if not name[0].isupper()]
    preprocessing = ColumnTransformer([
        ("numbers", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categories", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    return model.fit(profiles, responses)


def response_scores(model, profiles):
    return model.predict_proba(profiles)[:, 1]


def coupon_cutoff(model, budget_reference):
    scores = np.sort(response_scores(model, budget_reference))
    # Use a strict cutoff so ties cannot exceed the reference budget.
    slots = int(len(scores) * BUDGET_SHARE)
    return scores[len(scores) - slots - 1]


def recommend_coupon(model, cutoff, profiles):
    return response_scores(model, profiles) > cutoff


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 1  # One-based data row numbers, excluding the header.
    profiles = signup_features(customers)
    responses = customers[RESPONSE]
    order = np.random.default_rng(42).permutation(customers.index)
    budget_rows = order[:REFERENCE_SIZE]
    monitor_rows = order[REFERENCE_SIZE:2 * REFERENCE_SIZE]
    replay = order[2 * REFERENCE_SIZE:]
    budget_reference = profiles.loc[budget_rows]
    monitor = profiles.loc[monitor_rows]

    print("Sam, here's the coupon advice for each signup in this replay.")
    print("The model uses profile details assumed available on your signup form.")
    print(f"I assumed a coupon budget of about {BUDGET_SHARE:.0%} of signups. "
          "The cutoff targets that share on a separate reference group, "
          "so the actual share can vary.")
    print("I shuffled historical records to simulate arrivals and made each "
          "batch's decisions before using its known responses to retrain.")
    print("The model predicts recorded campaign response. The data cannot tell "
          "us whether a coupon causes a purchase or keeps someone shopping.")
    print("Numbers below are data rows in the CSV, excluding the header.")

    previous_advice = None
    changes = []
    results = []
    seen = HISTORY_SIZE
    while True:
        training_rows = replay[:seen]
        known = responses.loc[training_rows].dropna()
        model = fit_model(profiles.loc[known.index], known)
        cutoff = coupon_cutoff(model, budget_reference)
        advice = recommend_coupon(model, cutoff, monitor)
        arrivals_seen = seen - HISTORY_SIZE
        if previous_advice is not None:
            changed = np.count_nonzero(advice != previous_advice)
            changes.append((arrivals_seen, changed))
        previous_advice = advice

        batch = replay[seen:seen + BATCH_SIZE]
        if len(batch) == 0:
            break
        decisions = recommend_coupon(model, cutoff, profiles.loc[batch])
        print(f"\nSignups {arrivals_seen + 1}–{arrivals_seen + len(batch)}")
        for decision, label in [(True, "Send a coupon"), (False, "Skip the coupon")]:
            rows = ", ".join(str(row) for row in batch[decisions == decision])
            print(f"  {label}: {rows or 'none'}")
        results.append(pd.DataFrame({"send": decisions, "response": responses.loc[batch]}))
        seen += len(batch)

    results = pd.concat(results)
    sent = results["send"]
    print(f"\nI recommended coupons for {sent.sum()} of {len(results)} replayed signups "
          f"after starting with {HISTORY_SIZE} historical records.")
    for decision, label in [(True, "people recommended a coupon"),
                            (False, "people advised to skip")]:
        observed = results.loc[sent == decision, "response"].dropna()
        if len(observed):
            print(f"  Recorded campaign response among {label}: "
                  f"{observed.mean():.1%} ({int(observed.sum())}/{len(observed)}).")

    print(f"\nTo check stability, I revisited the same {len(monitor)} profiles "
          "after every retraining.")
    print("New signups seen | Advice changed")
    for count, changed in changes:
        print(f"{count:16} | {changed:3}/{len(monitor)} ({changed / len(monitor):.1%})")

    stable_run = 0
    stable_at = None
    for count, changed in changes:
        if changed / len(monitor) <= MAX_CHANGE:
            stable_run += 1
            if stable_run == CHECKS_REQUIRED:
                stable_at = count
        else:
            stable_run = 0
            stable_at = None
    print(f"\nI call the advice steady after {CHECKS_REQUIRED} consecutive updates "
          f"with at most {MAX_CHANGE:.0%} of decisions changing per update.")
    if stable_at is None:
        print(f"The advice had yet to meet that rule and stay within it by "
              f"{arrivals_seen} new signups.")
    else:
        print(f"The advice met that rule after {stable_at} new signups and "
              f"stayed within it through all {arrivals_seen} replayed signups.")
    if changes[-1][1]:
        print("Some recommendations still changed at the final update.")
    else:
        print("No recommendations changed at the final update.")


if __name__ == "__main__":
    main()
