"""Replay historical sign-ups and score optional new profiles for coupon mailings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
# Use only fields we assume Sam can collect at registration.
FEATURES = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]
MAILING_SHARE = 0.10
SEED_SIZE = 300
PANEL_SIZE = 200
BATCH_SIZE = 25
MAX_CHANGED = 0.02
CONFIRM_CHECKS = 4


def fit_policy(history, panel):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(),
    )
    model.fit(history[FEATURES], history[RESPONSE])
    panel_scores = model.predict_proba(panel[FEATURES])[:, 1]
    cutoff = np.quantile(panel_scores, 1 - MAILING_SHARE)
    return model, cutoff, panel_scores >= cutoff


def stable_at(checkpoints):
    """Find the first policy that stays within tolerance through the replay."""
    for index, (count, decisions) in enumerate(checkpoints):
        later = checkpoints[index + 1:]
        if len(later) < CONFIRM_CHECKS:
            break
        if all(np.mean(decisions != current) <= MAX_CHANGED for _, current in later):
            return count, later[CONFIRM_CHECKS - 1][0]
    return None


def show_decision(label, score, cutoff):
    action = "Send a coupon" if score >= cutoff else "Skip the coupon"
    print(f"  {label} — {action} (estimated response chance {score:.1%})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--signup", nargs=4, action="append",
        metavar=("AGE", "INCOME", "KIDS", "TEENS"),
        help="Score a new signup. Use ? for an unknown value. Repeat for more signups.",
    )
    args = parser.parse_args()
    profiles = []
    for signup in args.signup or []:
        try:
            values = [np.nan if value == "?" else float(value) for value in signup]
        except ValueError:
            parser.error("Signup values must be numbers or ?.")
        if any(not np.isfinite(number) for value, number in zip(signup, values) if value != "?"):
            parser.error("Signup numbers must be finite.")
        profiles.append(values)

    data = pd.read_csv(DATA, na_values="?")
    data = data.dropna(subset=[RESPONSE, TENURE]).sort_values(
        TENURE, ascending=False, kind="stable"
    )
    panel = data.iloc[:PANEL_SIZE]
    replay = data.iloc[PANEL_SIZE:-PANEL_SIZE]
    test = data.iloc[-PANEL_SIZE:]

    # Train on earlier outcomes and score each incoming batch before learning from it.
    model, cutoff, decisions = fit_policy(replay.iloc[:SEED_SIZE], panel)
    checkpoints = [(0, decisions)]
    for start in range(SEED_SIZE, len(replay), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(replay))
        incoming = replay.iloc[start:end]
        scores = model.predict_proba(incoming[FEATURES])[:, 1]
        if start == SEED_SIZE:
            print("Coupon advice for the first five sign-ups in the replay")
            for number, score in enumerate(scores[:5], start=1):
                show_decision(f"Sign-up {number}", score, cutoff)
        model, cutoff, decisions = fit_policy(replay.iloc[:end], panel)
        checkpoints.append((end - SEED_SIZE, decisions))

    print(f"\nMailing rule — aim for {MAILING_SHARE:.0%} on a reference group of "
          f"{len(panel)} historical customers.")
    print(f"With the latest model, send when estimated response chance reaches {cutoff:.1%}.")
    scores = model.predict_proba(test[FEATURES])[:, 1]
    selected = scores >= cutoff
    responded = test[RESPONSE].to_numpy() == 1
    print(f"Among the {len(test)} newest historical customers held out for testing, "
          f"the rule would mail {selected.sum()}. "
          f"{(selected & responded).sum()} of those customers historically responded. "
          f"{responded.sum()} responded across the full test group.")

    print("\nWhen the advice settled")
    print(f"Starting with {SEED_SIZE} completed customer records, I checked the same "
          f"{len(panel)} profiles after each batch of up to {BATCH_SIZE} additional outcomes.")
    result = stable_at(checkpoints)
    if result is None:
        print(f"The advice had yet to settle after {checkpoints[-1][0]} additional outcomes.")
    else:
        count, confirmation = result
        print(f"The advice settled after {count} additional outcomes "
              f"({SEED_SIZE + count} training records). The fourth follow-up check was "
              f"at {confirmation} additional outcomes.")
    print(f"Settled means at most {MAX_CHANGED:.0%} of reference profiles received different "
          f"advice at every later check compared with that point, with at least "
          f"{CONFIRM_CHECKS} later checks required.")

    print("\nThe replay uses customer tenure to approximate signup order and assumes prior "
          "campaign results are available at each update. This estimates past campaign response. "
          "Purchases caused by a coupon and customer retention would need separate measurement.")
    if profiles:
        print("\nCoupon advice for your new sign-ups")
        new_customers = pd.DataFrame(profiles, columns=FEATURES)
        scores = model.predict_proba(new_customers)[:, 1]
        for number, score in enumerate(scores, start=1):
            show_decision(f"Sign-up {number}", score, cutoff)


if __name__ == "__main__":
    main()
