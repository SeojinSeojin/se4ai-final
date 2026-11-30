"""Replay historical signups and learn a coupon rule from campaign responses."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
# Account details assumed available at signup. Everything else is excluded.
SIGNUP_FIELDS = {
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
}
WARMUP = 700
REFERENCE_SIZE = 200
UPDATE_EVERY = 100
CONTACT_SHARE = 0.20
MAX_CHANGE = 0.05
STABLE_UPDATES = 3


def read_history():
    history = pd.read_csv(DATA, na_values=["?"])
    history = history.loc[:, ~history.columns.str.endswith("X")]
    for name in history:
        if name[0].isupper():
            history[name] = pd.to_numeric(history[name], errors="raise")
    fields = [
        name for name in history
        if name in SIGNUP_FIELDS and not name.endswith(("+", "-"))
    ]
    # Higher recorded tenure is the proxy for an earlier signup.
    history = history.dropna(subset=[TENURE]).sort_values(
        TENURE, ascending=False, kind="stable"
    )
    return history, fields


def learn(customers, fields):
    labeled = customers.loc[customers[RESPONSE].isin([0, 1])]
    features = labeled[fields]
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include=np.number)),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
         ), make_column_selector(dtype_exclude=np.number)),
    ])
    model = make_pipeline(transform, LogisticRegression(max_iter=1000))
    model.fit(features, labeled[RESPONSE])
    scores = model.predict_proba(features)[:, 1]
    # A score cutoff lets us decide immediately for a single arrival.
    cutoff = np.quantile(scores, 1 - CONTACT_SHARE, method="higher")
    return model, cutoff


def show_decisions(model, cutoff, features, labels):
    scores = model.predict_proba(features)[:, 1]
    for label, score in zip(labels, scores):
        action = "Send coupon" if score >= cutoff else "Skip coupon"
        print(f"{label}: {action} (estimated campaign response {score:.0%})")
    return np.count_nonzero(scores >= cutoff)


def comparison_positions():
    # Keep a fixed panel out of every fit so successive rules see the same people.
    return np.linspace(0, WARMUP - 1, REFERENCE_SIZE, dtype=int)


def replay(history, fields):
    positions = comparison_positions()
    reference = history.iloc[positions][fields]
    training = history.iloc[:WARMUP].drop(index=reference.index)
    model, cutoff = learn(training, fields)
    previous = anchor = model.predict_proba(reference)[:, 1] >= cutoff
    streak = sent = processed = 0

    print("COUPON ADVICE FOR EACH SIGNUP")
    print(f"Replay starts after {WARMUP} older records. Signup order is estimated from tenure.")
    print(f"The cutoff targets the top {CONTACT_SHARE:.0%} of response scores in training.")
    print("Actual send volume can vary. Campaign response measures likelihood to respond,")
    print("and the data does not measure extra sales caused by coupons or future retention.")
    print("The replay assumes past campaign results are available at each update.")

    for start in range(WARMUP, len(history), UPDATE_EVERY):
        arrivals = history.iloc[start:start + UPDATE_EVERY]
        labels = [f"Signup {number}" for number in range(start + 1, start + len(arrivals) + 1)]
        sent += show_decisions(model, cutoff, arrivals[fields], labels)
        processed += len(arrivals)

        # Outcomes from this batch are introduced only after its advice is printed.
        training = pd.concat([training, arrivals])
        model, cutoff = learn(training, fields)
        current = model.predict_proba(reference)[:, 1] >= cutoff
        change = np.mean(current != previous)
        if len(arrivals) == UPDATE_EVERY:
            if change <= MAX_CHANGE and np.mean(current != anchor) <= MAX_CHANGE:
                streak += 1
            else:
                streak = 0
                anchor = current
            if streak == STABLE_UPDATES:
                settled_at = processed
        elif change > MAX_CHANGE or np.mean(current != anchor) > MAX_CHANGE:
            streak = 0
        previous = current
        print(f"After {processed:,} new signups, {change:.0%} of the "
              f"{REFERENCE_SIZE} comparison customers changed advice since the last update.")

    print("\nWHEN THE ADVICE SETTLED")
    print(f"Recommended coupons for {sent:,} of {processed:,} new signups ({sent / processed:.1%}).")
    print(f"We call the advice stable after {STABLE_UPDATES} full updates in a row "
          f"with at most {MAX_CHANGE:.0%} of the comparison group changing advice, "
          "both since the prior update and since the start of that run.")
    if streak >= STABLE_UPDATES:
        print(f"The advice met that rule after {settled_at:,} new signups in its "
              "latest stable run and still met it at the end of the replay.")
    else:
        print(f"The advice had yet to meet that rule at the end of {processed:,} new signups.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", help="Score one new signup from a JSON object of CSV field names.")
    args = parser.parse_args()
    history, fields = read_history()
    if args.signup is None:
        replay(history, fields)
        return

    signup = json.loads(args.signup)
    if not isinstance(signup, dict) or signup.keys() - set(fields):
        parser.error(f"Provide a JSON object using these signup fields: {', '.join(fields)}")
    row = pd.DataFrame([signup], columns=fields).replace("?", np.nan)
    for name in fields:
        if name[0].isupper():
            row[name] = pd.to_numeric(row[name], errors="raise").astype(float)
    training = history.drop(index=history.index[comparison_positions()])
    model, cutoff = learn(training, fields)
    show_decisions(model, cutoff, row, ["New signup"])


if __name__ == "__main__":
    main()
