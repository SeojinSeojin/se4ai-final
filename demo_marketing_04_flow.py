"""Replay coupon decisions and measure their stability on a fixed group."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CONTACT_SHARE = 0.15
BATCH_SIZE = 50
MAX_CHANGE = 0.02
REQUIRED_CHECKS = 3


def fit_policy(customers, features):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(),
    )
    profiles = customers[features]
    model.fit(profiles, customers[RESPONSE])
    scores = model.predict_proba(profiles)[:, 1]
    cutoff = np.quantile(scores, 1 - CONTACT_SHARE)
    return model, cutoff


def score(policy, profiles):
    model, cutoff = policy
    probabilities = model.predict_proba(profiles)[:, 1]
    return probabilities, probabilities > cutoff


def main():
    customers = pd.read_csv(DATA, na_values="?")
    # Only use fields Sam could collect when the customer signs up.
    features = ["INCOME", "KIDHOME", "TEENHOME", "AGE"]
    features += [
        name for name in customers
        if name.startswith(("MARITAL_", "EDUCATION_"))
        and not name.endswith(("+", "-", "X"))
    ]
    # The file has no signup timestamps, so use a reproducible shuffled replay.
    customers = customers.sample(frac=1, random_state=42)
    panel_end = len(customers) // 5
    history_end = 3 * len(customers) // 4
    panel = customers.iloc[:panel_end]
    history = customers.iloc[panel_end:history_end]
    stream = customers.iloc[history_end:]

    print("Sam's coupon trial")
    print("We use signup details to estimate who is likely to accept a campaign.")
    print("The cutoff targets about 15 coupons per 100 sign-ups, based on past scores.")
    print("This replay assumes campaign results are available after each group of 50.")
    print("The file supports predictions of campaign acceptance. Coupon lift and "
          "future purchases and retention remain unmeasured.")
    print(f"Starting with {len(history)} past customers. A separate group of "
          f"{len(panel)} customers stays fixed for the stability checks.\n")

    policy = fit_policy(history, features)
    _, previous = score(policy, panel[features])
    anchor = previous
    checks = 0
    stable_at = None
    sent = 0
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream.iloc[start:start + BATCH_SIZE]
        probabilities, decisions = score(policy, batch[features])
        for number, (probability, send) in enumerate(
            zip(probabilities, decisions), start=start + 1
        ):
            advice = "Send a coupon" if send else "Skip the coupon"
            print(f"Sign-up {number}: {advice} "
                  f"(estimated acceptance chance {probability:.1%}).")
        sent += decisions.sum()

        # Make every recommendation before using this group's campaign outcomes.
        history = pd.concat([history, batch])
        policy = fit_policy(history, features)
        _, current = score(policy, panel[features])
        changed = np.mean(current != previous)
        drift = np.mean(current != anchor)
        seen = start + len(batch)
        print(f"After {seen} sign-ups, advice changed for {changed:.1%} of the "
              f"check group since the last update and {drift:.1%} since the streak began.\n")
        if changed <= MAX_CHANGE and drift <= MAX_CHANGE:
            checks += 1
            if checks == REQUIRED_CHECKS:
                stable_at = seen
        else:
            checks = 0
            stable_at = None
            anchor = current
        previous = current

    print(f"Coupon advice: send to {sent} of {len(stream)} replayed sign-ups.")
    print("We call the advice steady after three updates in a row change at most "
          "2% of the same check group, both from the previous update and from "
          "the start of the run of checks.")
    if stable_at is None:
        print(f"Still learning after {len(stream)} new sign-ups. "
              "The latest advice has yet to meet that stability rule.")
    else:
        print(f"The latest steady stretch qualified after {stable_at} new sign-ups "
              f"and held through sign-up {len(stream)} in this simulated replay.")


if __name__ == "__main__":
    main()
