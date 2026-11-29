"""Replay sign-ups and monitor changes in Sam's coupon recommendations."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import RESPONSE, signup_columns


BATCH = 50
STARTER = 200
BUDGET_SHARE = 0.10
MAX_CHANGE = 0.02
QUIET_CHECKS = 3


def main():
    customers = load_customers().dropna(subset=[RESPONSE])
    fields = signup_columns(customers)
    stream, panel = train_test_split(customers, test_size=400, random_state=42)
    signups = stream.iloc[STARTER:]
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())

    print("1. Should I send a discount coupon to this new customer?")
    print("Each replayed sign-up gets a yes or no based on registration details.")
    print("Assumed budget: set the cutoff to target roughly the top 10% of past scores.")
    print("We use past campaign response as a guide. These records cannot tell us "
          "whether a coupon causes extra purchases or longer retention.")
    print(f"We start with {STARTER} past responses and replay the rest in shuffled order, "
          f"assuming outcomes arrive after each group of {BATCH} sign-ups.")

    def update(history):
        model.fit(history[fields], history[RESPONSE])
        scores = model.predict_proba(history[fields])[:, 1]
        return np.quantile(scores, 1 - BUDGET_SHARE)

    cutoff = update(stream.iloc[:STARTER])
    previous = model.predict_proba(panel[fields])[:, 1] >= cutoff
    sent = quiet = 0
    stable_at = None
    changes = []
    for start in range(0, len(signups), BATCH):
        batch = signups.iloc[start:start + BATCH]
        scores = model.predict_proba(batch[fields])[:, 1]
        for line, score in zip(batch.index, scores):
            send = score >= cutoff
            sent += int(send)
            action = "Send a coupon" if send else "Skip the coupon"
            print(f"CSV line {line}: {action} ({score:.1%} estimated response chance).")

        if len(batch) == BATCH:
            seen = start + BATCH
            cutoff = update(stream.iloc[:STARTER + seen])
            current = model.predict_proba(panel[fields])[:, 1] >= cutoff
            changed = np.mean(current != previous)
            changes.append(changed)
            previous = current
            quiet = quiet + 1 if changed <= MAX_CHANGE else 0
            if quiet == 0:
                stable_at = None
            elif quiet == QUIET_CHECKS:
                stable_at = seen

    print(f"Coupons recommended for {sent:,} of {len(signups):,} replayed sign-ups.")
    print("\n2. When has the advice settled?")
    print(f"Every {BATCH} sign-ups, we check the same {len(panel)} separate customers. "
          f"We call the advice settled after {QUIET_CHECKS} checks in a row with "
          f"{MAX_CHANGE:.0%} or fewer recommendations changing per check.")
    if stable_at is None:
        print(f"The advice had yet to settle after {len(changes) * BATCH:,} sign-ups "
              "with outcomes available.")
    else:
        print(f"The advice settled after {stable_at:,} new sign-ups and stayed within "
              "the limit for the rest of the replay.")
    print(f"At the last check, {changes[-1]:.1%} of recommendations changed.")


if __name__ == "__main__":
    main()
