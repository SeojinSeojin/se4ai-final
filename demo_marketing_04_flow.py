"""Replay coupon recommendations and score a new signup on request."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FEATURES = ["INCOME", "KIDHOME", "TEENHOME"]
RESPONSE = "RESPONSE+"
INITIAL_CUSTOMERS = 500
BATCH_SIZE = 50
REFERENCE_SIZE = 300
MAIL_FRACTION = 0.20
MAX_CHANGE = 0.05
STABLE_CHECKS = 3


def fit_policy(history, reference):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(),
    )
    model.fit(history[FEATURES], history[RESPONSE])
    scores = response_scores(model, reference)
    slots = int(len(scores) * MAIL_FRACTION)
    # Skip ties at the boundary so the reference list stays within budget.
    cutoff = np.sort(scores)[-(slots + 1)]
    return model, cutoff


def response_scores(model, customers):
    return model.predict_proba(customers[FEATURES])[:, 1]


def action(send):
    return "Send a coupon" if send else "Skip the coupon"


def replay(history, reference):
    seen = INITIAL_CUSTOMERS
    model, cutoff = fit_policy(history.iloc[:seen], reference)
    previous = response_scores(model, reference) > cutoff
    anchor = previous
    steady_checks = 0
    confirmed_at = None
    mailed = 0
    responses_in_mailed_group = 0
    print(f"Started with {seen} past customers and their campaign responses.")

    for start in range(seen, len(history), BATCH_SIZE):
        batch = history.iloc[start : start + BATCH_SIZE]
        scores = response_scores(model, batch)
        sends = scores > cutoff
        for number, send in enumerate(sends, start=start - INITIAL_CUSTOMERS + 1):
            print(f"Signup {number}: {action(send)}.")
        mailed += int(sends.sum())
        responses_in_mailed_group += int(batch.loc[sends, RESPONSE].sum())

        # Historical responses become visible only after the whole batch is scored.
        end = start + len(batch)
        model, cutoff = fit_policy(history.iloc[:end], reference)
        current = response_scores(model, reference) > cutoff
        step_change = np.mean(current != previous)
        anchor_change = np.mean(current != anchor)
        new_signups = end - INITIAL_CUSTOMERS
        if max(step_change, anchor_change) > MAX_CHANGE:
            anchor = current
            steady_checks = 0
            confirmed_at = None
        elif len(batch) == BATCH_SIZE:
            steady_checks += 1
            if steady_checks == STABLE_CHECKS:
                confirmed_at = new_signups
        previous = current
        print(
            f"After {new_signups} signups, advice changed for {step_change:.1%} "
            f"of the same {len(reference)} customer profiles since the last check "
            f"and {anchor_change:.1%} since the start of this run of checks."
        )

    observed = history.iloc[INITIAL_CUSTOMERS:]
    print(f"\nCoupon advice: send to {mailed} of {len(observed)} replayed signups.")
    if mailed:
        print(
            f"{responses_in_mailed_group / mailed:.1%} of that group responded to the "
            f"recorded campaign, compared with {observed[RESPONSE].mean():.1%} "
            "of all replayed signups."
        )
    print(
        f"Stability rule: at most {MAX_CHANGE:.0%} of recommendations change "
        f"from both the previous check and the start of the run, for "
        f"{STABLE_CHECKS} consecutive batches of {BATCH_SIZE} signups with responses."
    )
    if confirmed_at is None:
        print(f"Advice had yet to meet and sustain that rule after {len(observed)} new signups.")
    else:
        print(
            f"Advice settled after {confirmed_at} new signups with responses "
            f"and stayed within that rule through signup {len(observed)} in this replay."
        )


def signup_value(value):
    if value == "?":
        return np.nan
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError("enter a number or ? for missing") from None
    if not np.isfinite(number):
        raise argparse.ArgumentTypeError("enter a finite number or ? for missing")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--signup",
        nargs=3,
        metavar=("INCOME", "CHILDREN", "TEENS"),
        type=signup_value,
        help="score one signup using household income, number of children and number of teens",
    )
    args = parser.parse_args()
    data_path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(data_path, na_values="?").dropna(subset=[RESPONSE])
    reference = data.sample(n=REFERENCE_SIZE, random_state=42)
    history = data.drop(reference.index).sort_values(
        "CUSTOMER_DAYS+", ascending=False, kind="stable"
    )

    print(
        "Coupon advice uses income and the number of children and teens in the household. "
        "It targets likely campaign responders, with a budget assumption of up to "
        f"{MAIL_FRACTION:.0%} of a fixed reference list. Actual mailing volume can vary."
    )
    print(
        "The records show past campaign response. Coupon impact on sales and retention "
        "would need a separate measurement."
    )
    if args.signup is None:
        print(
            "This is a historical replay in signup order. It assumes campaign responses "
            "are available after each batch, because response dates are unavailable."
        )
        replay(history, reference)
    else:
        model, cutoff = fit_policy(history, reference)
        customer = pd.DataFrame([args.signup], columns=FEATURES)
        score = response_scores(model, customer)[0]
        print(f"{action(score > cutoff)}. Estimated campaign response chance: {score:.1%}.")


if __name__ == "__main__":
    main()
