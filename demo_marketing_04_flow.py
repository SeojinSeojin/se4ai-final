"""Replay customer sign-ups and check when coupon recommendations settle."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import SIGNUP_FIELDS


RESPONSE = "RESPONSE+"
MAIL_SHARE = 0.20
BATCH_SIZE = 100
MAX_CHANGED = 0.02
MIN_LATER_CHECKS = 3


def fit_coupon_policy(history):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    model.fit(history[SIGNUP_FIELDS], history[RESPONSE])
    scores = model.predict_proba(history[SIGNUP_FIELDS])[:, 1]
    cutoff = np.quantile(scores, 1 - MAIL_SHARE)
    return model, cutoff


def coupon_advice(policy, signups):
    """Return a send decision and estimated response chance for each sign-up."""
    model, cutoff = policy
    chances = model.predict_proba(signups[SIGNUP_FIELDS])[:, 1]
    return chances >= cutoff, chances


def main():
    customers = load_customers().dropna(subset=[RESPONSE])
    history, check = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers[RESPONSE]
    )
    history = history.sample(frac=1, random_state=42)
    sizes = [*range(BATCH_SIZE, len(history), BATCH_SIZE), len(history)]
    decisions = []
    for size in sizes:
        policy = fit_coupon_policy(history.iloc[:size])
        send, chances = coupon_advice(policy, check)
        decisions.append(send)

    print("Should I send a coupon to this new customer?")
    print("Use income, age, and the number of children and teens at home.")
    cutoff = policy[1]
    print("Budget assumption: aim to mail to the highest-scoring 20% of customers. "
          f"With the fitted model, send at an estimated acceptance chance of "
          f"{cutoff:.2%} or higher.")
    print("Examples from customers kept out of training (CSV line numbers):")
    # Show the profiles on either side of the final cutoff, when both exist.
    examples = np.argsort(abs(chances - cutoff))
    for decision in (True, False):
        position = next((i for i in examples if send[i] == decision), None)
        if position is not None:
            action = "Send a coupon" if decision else "Skip the coupon"
            print(f"  Line {check.index[position]}: {action} "
                  f"({chances[position]:.2%} estimated chance of accepting).")
    if send.any():
        print(f"In this check group, {send.sum()} of {len(check)} qualified. "
              f"{check.loc[send, RESPONSE].mean():.1%} of those customers accepted "
              f"the recorded offer, compared with {check[RESPONSE].mean():.1%} overall.")
    print("The model predicts acceptance of a similar offer. The records give "
          "no measure of extra sales or retention caused by sending a coupon.")

    print("\nHow many sign-ups do I need before the advice settles?")
    print(f"We replayed historical sign-ups in shuffled order and refit after "
          f"each {BATCH_SIZE} customers with known responses, including a final "
          f"check at {sizes[-1]:,}. Each time we scored the same {len(check):,} "
          "customers held out from training.")
    print(f"We call the advice steady when every later check changes at most "
          f"{MAX_CHANGED:.0%} of the yes/no decisions from that point, with at "
          f"least {MIN_LATER_CHECKS} later checks.")
    for i, size in enumerate(sizes[:-MIN_LATER_CHECKS]):
        worst_change = np.mean(np.asarray(decisions[i+1:]) != decisions[i],
                               axis=1).max()
        if worst_change <= MAX_CHANGED:
            print(f"The advice first met that rule at {size:,} sign-ups "
                  f"({worst_change:.1%} maximum change in later checks).")
            break
    else:
        print(f"Through {sizes[-1]:,} sign-ups with known responses, "
              "the advice did not meet that rule.")
    print("This is an estimate from the historical replay. New sign-ups "
          "help update the model once their offer outcomes are available.")


if __name__ == "__main__":
    main()
