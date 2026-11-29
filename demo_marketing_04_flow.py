"""Replay new sign-ups and check when coupon decisions settle down."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_02_guess import PROFILE, RESPONSE


CUTOFF = 0.20
SEED_SIZE = 200
BATCH_SIZE = 100


def fit_coupon_model(history, features=PROFILE):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(),
    )
    return model.fit(history[features], history[RESPONSE])


def coupon_advice(model, signups):
    """Return one response score and one coupon decision per sign-up."""
    scores = model.predict_proba(signups[PROFILE])[:, 1]
    return scores, scores >= CUTOFF


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", nargs=4, metavar=("AGE", "INCOME", "KIDS", "TEENS"),
                        help="Score a new sign-up. Use ? for a missing value.")
    args = parser.parse_args()

    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?").dropna(subset=[RESPONSE])
    stream, check = train_test_split(customers, test_size=0.25, random_state=42)
    if args.signup:
        signup = pd.DataFrame([args.signup], columns=PROFILE).replace("?", np.nan)
        try:
            signup = signup.astype(float)
        except ValueError:
            parser.error("Sign-up details must be numbers or ?.")
        score, send = coupon_advice(fit_coupon_model(stream), signup)
        print(f"{'Send a coupon' if send[0] else 'Skip the coupon'} "
              f"(estimated campaign response {score[0]:.2%}).")
        return

    checkpoints = [*range(SEED_SIZE, len(stream), BATCH_SIZE), len(stream)]
    decisions = []

    print("1. Should I send this new customer a coupon?")
    print("Send when the estimated chance of a campaign response is at least 20%. "
          "This is a working cutoff for a limited budget. The file records campaign "
          "response, so the score estimates who will respond. Measuring extra sales "
          "or retention from coupons would require a comparison group.")
    print("This replay shuffles past records to stand in for new arrivals. "
          "It starts with 200 known outcomes and updates after each batch's "
          "responses are available. The model uses age, income and children "
          "at home, all assumed to be available at sign-up.")
    for i, seen in enumerate(checkpoints):
        model = fit_coupon_model(stream.iloc[:seen])
        _, check_send = coupon_advice(model, check)
        decisions.append(check_send)
        if i + 1 == len(checkpoints):
            break
        batch = stream.iloc[seen:checkpoints[i + 1]]
        scores, send = coupon_advice(model, batch)
        for line, score, decision in zip(batch.index + 2, scores, send):
            print(f"  CSV line {line:>4}  {'Send' if decision else 'Skip':4}  {score:6.2%}")

    print("\n2. How many new sign-ups until the advice settles down?")
    print("On a fixed set of customers kept out of training, advice counts as "
          "settled when at most 5% of send/skip decisions differ from that point "
          "at every later check, with at least three later checks.")
    for i, seen in enumerate(checkpoints[:-3]):
        worst_change = max(np.mean(decisions[i] != later) for later in decisions[i + 1:])
        if worst_change <= 0.05:
            print(f"Advice settled after {seen - SEED_SIZE:,} new sign-ups with known "
                  f"responses ({seen:,} including the starting records). "
                  f"At most {worst_change:.1%} of decisions differed at any later check.")
            break
    else:
        print(f"Advice had yet to settle by this rule across the "
              f"{len(stream) - SEED_SIZE:,} new sign-ups in the replay.")

    final_send = decisions[-1]
    print(f"At the final check the model would send {final_send.sum():,} coupons "
          f"for {len(check):,} customers. The recorded response rate was "
          f"{check[RESPONSE].mean():.1%} overall.")
    if final_send.any():
        print(f"Among customers the model would select, "
              f"{check.loc[final_send, RESPONSE].mean():.1%} responded.")
    print(f"For a new customer, run {Path(sys.executable).name} demo_marketing_04_flow.py "
          "--signup 45 50000 1 0.")


if __name__ == "__main__":
    main()
