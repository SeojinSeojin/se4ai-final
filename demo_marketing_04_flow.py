"""Recommend coupons at signup and replay how the advice changes with more data."""

import argparse

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers

FEATURES = ["AGE", "INCOME", "KIDHOME", "TEENHOME"]
BATCH_SIZE = 100
MAX_CHANGE = 0.02
MIN_CHECKS = 3


def fit_coupon_rule(history):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    profiles = history[FEATURES]
    model.fit(profiles, history["RESPONSE"])
    # Use the historical score distribution so a single signup can be scored.
    cutoff = pd.Series(model.predict_proba(profiles)[:, 1]).quantile(0.90)
    return model, cutoff


def coupon_advice(rule, profiles):
    model, cutoff = rule
    chances = model.predict_proba(profiles[FEATURES])[:, 1]
    return chances, chances >= cutoff


def replay(history, panel):
    previous = None
    stable_since = None
    stable_checks = 0
    counts = [*range(BATCH_SIZE, len(history), BATCH_SIZE), len(history)]
    for count in counts:
        rule = fit_coupon_rule(history.iloc[:count])
        _, decisions = coupon_advice(rule, panel)
        if previous is not None:
            change = (decisions != previous).mean()
            if change <= MAX_CHANGE:
                if stable_checks == 0:
                    stable_since = count
                stable_checks += 1
            else:
                stable_checks = 0
        previous = decisions
    return rule, stable_since if stable_checks >= MIN_CHECKS else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signup", nargs=4, type=float,
                        metavar=("AGE", "INCOME", "KIDS", "TEENS"),
                        help="score a new signup using age, income, kids and teens")
    args = parser.parse_args()

    customers = load_customers()
    labeled = customers[customers["RESPONSE"].isin([0, 1])].sample(frac=1, random_state=42)
    panel_size = len(labeled) // 5
    panel, history = labeled.iloc[:panel_size], labeled.iloc[panel_size:]
    rule, stable_since = replay(history, panel)

    print("SHOULD I SEND A DISCOUNT COUPON?")
    if args.signup is None:
        profiles = panel.iloc[:5]
        print("Example signups from the reserved customer records.")
    else:
        profiles = pd.DataFrame([args.signup], columns=FEATURES, index=["New signup"])
    chances, decisions = coupon_advice(rule, profiles)
    for row, chance, send in zip(profiles.index, chances, decisions):
        name = f"CSV line {row}" if args.signup is None else row
        advice = "Send a coupon" if send else "Skip the coupon"
        print(f"  {name} — {advice} ({chance:.1%} estimated campaign response).")
    print("For the limited budget, use the score of the top 10% of historical customers "
          "as the cutoff. A signup at or above that score gets a coupon recommendation.")
    print("Past campaign response is the guide. These records cannot show whether a "
          "coupon causes extra purchases or keeps customers longer.")

    print("\nWHEN DOES THE COUPON ADVICE SETTLE DOWN?")
    print(f"We replayed historical signups in shuffled order, updating the rule every "
          f"{BATCH_SIZE} records with known responses and once at the end. Each time, "
          f"we compared advice for the same {panel_size:,} reserved customers.")
    print(f"We call the advice steady when at most {MAX_CHANGE:.0%} of those decisions "
          f"change at each of at least {MIN_CHECKS} consecutive updates through the end.")
    if stable_since is None:
        print(f"The advice had not settled by {len(history):,} signups with known responses "
              "under that rule.")
    else:
        print(f"In this replay, advice settled starting at {stable_since:,} signups "
              "with known responses.")


if __name__ == "__main__":
    main()
