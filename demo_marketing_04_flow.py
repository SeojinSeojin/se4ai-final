"""Replay customer sign-ups to demonstrate coupon decisions and their stability."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, TENURE

BUDGET_SHARE = 0.10
CHECK_SIZE = 100
MAX_CHANGE = 0.02
STABLE_CHECKS = 3


def send_coupon(model, cutoff, signups):
    """Return a send/skip decision for each supplied sign-up profile."""
    return model.predict_proba(signups)[:, 1] >= cutoff


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    profile = ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    history, held_out = train_test_split(customers, test_size=0.30, random_state=42)
    reference, signups = train_test_split(held_out, test_size=0.50, random_state=42)
    history = history.dropna(subset=[RESPONSE, TENURE, *CHANNELS])
    purchases = history[CHANNELS].sum(axis=1)
    # Keep the definition of a good outcome fixed as training history grows.
    purchase_bar = purchases.iloc[:CHECK_SIZE].median()
    tenure_bar = history[TENURE].iloc[:CHECK_SIZE].median()
    good_outcome = (
        history[RESPONSE].eq(1)
        & purchases.ge(purchase_bar)
        & history[TENURE].ge(tenure_bar)
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    previous = None
    changes = []
    checkpoints = list(range(CHECK_SIZE, len(history), CHECK_SIZE)) + [len(history)]
    for count in checkpoints:
        model.fit(history[profile].iloc[:count], good_outcome.iloc[:count])
        reference_scores = model.predict_proba(reference[profile])[:, 1]
        cutoff = np.quantile(reference_scores, 1 - BUDGET_SHARE)
        decisions = send_coupon(model, cutoff, signups[profile])
        if previous is not None:
            changes.append((count, np.mean(decisions != previous)))
        previous = decisions

    print("Should we send a discount coupon when someone signs up?")
    print("  I use age, income, household, marital and education details available at sign-up.")
    print(f"  I prioritize people likely to accept a similar offer, make at least "
          f"{np.ceil(purchase_bar):.0f} purchases and stay at least {np.ceil(tenure_bar):.0f} days. "
          "The targets come from the first 100 training records. Time as a customer is our measure of loyalty.")
    print("  I assume the budget covers roughly 1 in 10 sign-ups. "
          "I set the cutoff using a separate group of customer profiles.")
    print("  The past campaign shows who accepted it. Extra sales from a coupon "
          "would need to be measured with a test.")
    print("  Here are ten replayed sign-ups. Line numbers identify CSV records.")
    for line, send in zip(signups.index[:10], decisions[:10]):
        print(f"    Line {line}: {'Send a coupon' if send else 'Skip the coupon'}")

    print("\nHow many sign-ups until the advice settles down?")
    print(f"  I replayed past records in a shuffled order and added about {CHECK_SIZE} "
          f"customers with known outcomes at a time. I checked for changes on the same "
          f"{len(signups)} separate sign-up profiles.")
    print(f"  I call the advice steady when at most {MAX_CHANGE:.0%} of those decisions "
          f"change per update for {STABLE_CHECKS} updates in a row and every later "
          "update in this replay stays within that limit.")
    last_large_change = max(
        (i for i, (_, change) in enumerate(changes) if change > MAX_CHANGE), default=-1
    )
    steady = changes[last_large_change + 1:]
    if len(steady) >= STABLE_CHECKS:
        confirmed_at = steady[STABLE_CHECKS - 1][0]
        print(f"  The advice met that rule after {confirmed_at:,} sign-ups with known "
              f"outcomes and stayed steady through {len(history):,} in this replay.")
    else:
        print(f"  I saw too much movement to call the advice steady by {len(history):,} "
              "sign-ups with known outcomes.")
    print(f"  At the last update, {changes[-1][1]:.1%} of decisions changed.")


if __name__ == "__main__":
    main()
