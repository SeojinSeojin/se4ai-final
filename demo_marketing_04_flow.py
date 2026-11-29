"""Replay signup-time coupon decisions and measure how they settle with more data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]
RESPONSE = "RESPONSE+"
COUPON_SHARE = 0.20
CHECK_EVERY = 100
MAX_CHANGE = 0.05
STEADY_UPDATES = 3


def load_history():
    history = pd.read_csv(DATA, na_values="?")
    history = history.loc[:, ~history.columns.str.endswith("X")]
    for name in history.columns:
        if name[0].isupper():
            history[name] = pd.to_numeric(history[name], errors="raise")

    # More customer days implies an earlier signup at a common snapshot date.
    history.index += 2  # CSV line number, including the header
    return history.dropna(subset=["CUSTOMER_DAYS+"]).sort_values(
        "CUSTOMER_DAYS+", ascending=False, kind="stable"
    )


def fit_policy(training, reference):
    model = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(training[SIGNUP_FIELDS], training[RESPONSE])
    scores = model.predict_proba(reference[SIGNUP_FIELDS])[:, 1]

    # Put the threshold just above the non-contact group. Tied profiles on
    # the boundary are skipped together to keep within the reference budget.
    slots = int(COUPON_SHARE * len(reference))
    cutoff = np.sort(scores)[len(reference) - slots - 1]
    return model, cutoff, scores > cutoff


def check_stability(training, reference):
    sizes = list(range(CHECK_EVERY, len(training), CHECK_EVERY)) + [len(training)]
    checked_sizes = []
    previous = None
    changes = []
    print("When does the advice settle?")
    print("Past signups with known responses | Reference decisions changed")
    for size in sizes:
        sample = training.iloc[:size]
        if sample[RESPONSE].nunique() < 2:
            continue
        model, cutoff, send = fit_policy(sample, reference)
        if previous is not None:
            changed = np.mean(send != previous)
            changes.append(changed)
            print(f"{size:>32,} | {changed:>6.1%}")
        else:
            print(f"{size:>32,} | First comparison group")
        checked_sizes.append(size)
        previous = send

    # Find the start of the final sustained run of small changes.
    steady = 0
    for change in reversed(changes):
        if change > MAX_CHANGE:
            break
        steady += 1
    if steady >= STEADY_UPDATES:
        start = len(checked_sizes) - steady
        confirmed = checked_sizes[start + STEADY_UPDATES - 1]
        print(
            f"Advice began to settle at {checked_sizes[start]:,} past signups "
            f"and met our {STEADY_UPDATES}-update rule at {confirmed:,}. "
            f"At most {MAX_CHANGE:.0%} of reference decisions flipped per update "
            f"for the final {steady} updates."
        )
    else:
        print(
            f"Advice had yet to settle after {len(training):,} past signups. "
            f"We require {STEADY_UPDATES} consecutive updates with at most "
            f"{MAX_CHANGE:.0%} of reference decisions flipping."
        )
    return model, cutoff


def show_replay(model, cutoff, replay):
    scores = model.predict_proba(replay[SIGNUP_FIELDS])[:, 1]
    send = scores > cutoff
    print(f"\nCoupon advice for {len(replay):,} held-out signups, in signup order")
    for number, (line, score, coupon) in enumerate(zip(replay.index, scores, send), 1):
        action = "Send coupon" if coupon else "Skip coupon"
        print(f"Signup {number:>3} (CSV line {line:>4}) — {action}, {score:.1%} response estimate")

    print(f"\nRecommended coupons for {send.sum():,} of {len(send):,} signups ({send.mean():.1%}).")
    for name, group in [("Send group", replay.loc[send]), ("Skip group", replay.loc[~send])]:
        known = group[RESPONSE].dropna()
        if not known.empty:
            print(f"{name} — {known.mean():.1%} historically responded ({len(known):,} known responses).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", nargs=4, metavar=("AGE", "INCOME", "KIDS", "TEENS"),
                        help="Score one signup. Use ? for any unknown detail.")
    args = parser.parse_args()
    history = load_history()
    first_cut = int(0.60 * len(history))
    second_cut = int(0.80 * len(history))
    training = history.iloc[:first_cut].dropna(subset=[RESPONSE])
    reference = history.iloc[first_cut:second_cut]
    replay = history.iloc[second_cut:]

    print("Coupon targeting from signup details")
    print(
        f"Budget assumption — target up to {COUPON_SHARE:.0%} of a fixed reference group. "
        "The share can vary among later arrivals."
    )
    print(
        "This replay uses customer tenure to approximate signup order and assumes earlier "
        "campaign outcomes are available at training time. It estimates past campaign "
        "response from age, income and household counts. Coupon lift, future spending "
        "and retention remain unmeasured.\n"
    )
    model, cutoff = check_stability(training, reference)

    if args.signup is None:
        show_replay(model, cutoff, replay)
    else:
        try:
            values = [np.nan if value == "?" else float(value) for value in args.signup]
        except ValueError:
            parser.error("Signup details must be numbers or ?.")
        signup = pd.DataFrame([values], columns=SIGNUP_FIELDS)
        score = model.predict_proba(signup)[0, 1]
        action = "Send coupon" if score > cutoff else "Skip coupon"
        print(f"\nNew signup — {action}, {score:.1%} response estimate")


if __name__ == "__main__":
    main()
