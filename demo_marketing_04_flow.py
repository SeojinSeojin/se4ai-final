"""Replay historical customer profiles as a stream of new sign-ups."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE, SIGNUP


START = 400
PANEL_SIZE = 400
BATCH = 100
COUPON_SHARE = 0.10
MAX_CHANGE = 0.05
STABLE_CHECKS = 3


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    tenure, complaints = "CUSTOMER_DAYS+", "COMPLAIN-"
    customers = customers.dropna(subset=[RESPONSE, tenure, complaints, *CHANNELS])
    # The CSV has no sign-up timestamp. Use a repeatable simulated arrival order.
    customers = customers.sample(frac=1, random_state=42)
    panel, history = customers.iloc[:PANEL_SIZE], customers.iloc[PANEL_SIZE:]
    initial = history.iloc[:START]
    purchases = history[CHANNELS].sum(axis=1)
    targets = (
        history[RESPONSE].eq(1)
        & purchases.ge(purchases.loc[initial.index].median())
        & history[tenure].ge(initial[tenure].median())
        & history[complaints].eq(0)
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )

    print("1. Should I send this sign-up a coupon?")
    print("Each line below gives a decision for one simulated sign-up.")
    print("We prioritize customers likely to respond, shop at least as often as")
    print("a typical past customer, have at least typical recorded tenure,")
    print("and have no recorded complaint. Tenure stands in for staying.")
    print("We aim for about 10 coupons per 100 sign-ups using a reference group.")
    print("The records show past behavior. Coupon impact is unknown.")
    print("This replay starts with 400 past customers and uses a shuffled arrival order.")
    print("In practice, updates need purchase, campaign, and tenure outcomes to arrive.")

    previous = None
    stable = 0
    reached = None
    for seen in range(START, len(history) + BATCH, BATCH):
        labeled = history.iloc[:seen]
        model.fit(labeled[SIGNUP], targets.loc[labeled.index])
        panel_scores = model.predict_proba(panel[SIGNUP])[:, 1]
        cutoff = np.quantile(panel_scores, 1 - COUPON_SHARE)
        current = panel_scores >= cutoff
        if previous is not None:
            change = np.mean(current != previous)
            stable = stable + 1 if change <= MAX_CHANGE else 0
            if stable == 0:
                reached = None
            if stable == STABLE_CHECKS:
                reached = len(labeled) - START
        previous = current

        arrivals = history.iloc[seen:seen + BATCH]
        if arrivals.empty:
            break
        scores = model.predict_proba(arrivals[SIGNUP])[:, 1]
        for line, score in zip(arrivals.index, scores):
            decision = "Send coupon" if score >= cutoff else "Skip coupon"
            print(f"CSV line {line:4}  {decision}")

    print("\n2. How many new sign-ups before the advice settles?")
    print(f"We call it settled when at least {1 - MAX_CHANGE:.0%} of coupon decisions")
    print(f"stay the same on {len(panel)} held-back profiles across each of "
          f"{STABLE_CHECKS} consecutive updates.")
    if reached is None:
        print(f"The advice had not settled by the end of this replay "
              f"({len(history) - START:,} new sign-ups with known outcomes).")
    else:
        print(f"The advice settled after {reached:,} new sign-ups with known "
              "outcomes and stayed within that limit through the end of the replay.")
    print(f"At the final update, {change:.1%} of the reference decisions changed.")


if __name__ == "__main__":
    main()
