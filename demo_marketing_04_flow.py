"""Recommend coupons from sign-up profiles and replay a historical learning curve."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
BASE_PROFILE = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
RESPONSE = "RESPONSE+"
TENURE = "CUSTOMER_DAYS+"
BUDGET = 0.20
PANEL_SIZE = 300
START_SIZE = 200
UPDATE_SIZE = 100
AGREEMENT = 0.98
REQUIRED_CHECKS = 3


def load_data():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    features = [
        *BASE_PROFILE,
        *(name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
          and not name.endswith(("+", "-"))),
    ]
    outcomes = customers.dropna(subset=[RESPONSE, TENURE, *PURCHASES])
    return outcomes.sample(frac=1, random_state=42), features


def fit_policy(training, calibration, features, purchase_cutoff, tenure_cutoff):
    targets = pd.DataFrame({
        "response": training[RESPONSE],
        "shopping": training[list(PURCHASES)].sum(axis=1) >= purchase_cutoff,
        "tenure": training[TENURE] >= tenure_cutoff,
    }).astype(float)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=20))
    model.fit(training[features], targets)
    calibration_scores = priority(model, calibration[features])
    # Place the cutoff just above the highest score outside the calibration budget.
    slots = int(len(calibration_scores) * BUDGET)
    threshold = np.sort(calibration_scores)[-slots - 1]
    return model, threshold


def priority(model, profiles):
    estimates = np.clip(model.predict(profiles), 0, 1)
    return estimates.mean(axis=1)


def replay(customers, features):
    calibration = customers.iloc[:PANEL_SIZE]
    panel = customers.iloc[PANEL_SIZE:2 * PANEL_SIZE]
    stream = customers.iloc[2 * PANEL_SIZE:]
    initial = stream.iloc[:START_SIZE]
    purchase_cutoff = initial[list(PURCHASES)].sum(axis=1).median()
    tenure_cutoff = initial[TENURE].median()
    checkpoints = [*range(START_SIZE, len(stream), UPDATE_SIZE), len(stream)]
    previous = None
    consecutive = 0
    stable_at = None
    results = []

    for count in checkpoints:
        model, threshold = fit_policy(
            stream.iloc[:count], calibration, features, purchase_cutoff, tenure_cutoff
        )
        decisions = priority(model, panel[features]) > threshold
        if previous is not None:
            changes = int(np.count_nonzero(decisions != previous))
            results.append((count, changes))
            if changes <= round((1 - AGREEMENT) * len(panel)):
                consecutive += 1
                if consecutive == REQUIRED_CHECKS:
                    stable_at = count
            else:
                consecutive = 0
                stable_at = None
        previous = decisions

    return model, threshold, panel, decisions, results, stable_at, purchase_cutoff, tenure_cutoff


def recommendation(send):
    return "Send a discount coupon." if send else "Skip the discount coupon."


def serve(model, threshold, features):
    for line in sys.stdin:
        try:
            signup = json.loads(line)
            if not isinstance(signup, dict):
                raise ValueError("Provide one JSON object per sign-up.")
            profile = pd.DataFrame([signup], columns=features).replace("?", np.nan)
            profile = profile.apply(pd.to_numeric)
            send = priority(model, profile)[0] > threshold
            print(recommendation(send), flush=True)
        except (ValueError, TypeError, OverflowError) as error:
            print(f"Could not score sign-up. {error}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="Read one sign-up JSON object per line from standard input.")
    args = parser.parse_args()

    customers, features = load_data()
    model, threshold, panel, decisions, results, stable_at, purchases, tenure = replay(
        customers, features
    )
    if args.live:
        serve(model, threshold, features)
        return

    print("Should I send a new customer a discount coupon?")
    print("  The mailing budget is assumed to cover about one in five sign-ups.")
    print("  We set a score cutoff on a separate group, so each sign-up gets an immediate decision.")
    print("  The actual mailing share can vary if the mix of new sign-ups changes.")
    print("  We give equal weight to predicted campaign response, shopping, and recorded tenure.")
    print(f"  Shopping means at least {purchases:g} recorded store, web, and catalog purchases combined.")
    print(f"  Recorded tenure of at least {tenure:g} days is a stand-in for staying.")
    print("  These records cannot measure future retention or extra sales caused by a coupon.")
    print("  Sample decisions for held-out customer profiles, identified by CSV line number:")
    for row, send in zip(panel.index[:10], decisions[:10]):
        print(f"    Line {row + 2}: {recommendation(send)}")
    print(f"  The rule recommends coupons for {decisions.sum()} of {len(panel)} held-out profiles.")
    if decisions.any():
        print(f"  Historically, {panel.loc[decisions, RESPONSE].mean():.1%} of those customers "
              f"responded to the campaign, compared with {panel[RESPONSE].mean():.1%} overall.")
        shopping = panel[list(PURCHASES)].sum(axis=1) >= purchases
        stayed = panel[TENURE] >= tenure
        print(f"  The shopping benchmark was met by {shopping[decisions].mean():.1%} "
              f"of that group and {shopping.mean():.1%} overall.")
        print(f"  The tenure benchmark was met by {stayed[decisions].mean():.1%} "
              f"of that group and {stayed.mean():.1%} overall.")
    print("  For new sign-ups, run with --live and enter one JSON profile per line.")
    print('  Example profile: {"AGE": 45, "INCOME": 55000, "KIDHOME": 1, "TEENHOME": 0}')
    print("  The CSV's marital and education fields are optional. Missing values use historical medians.")

    print("\nWhen does the advice settle down?")
    print("  We replayed historical customers in random order because the file gives no sign-up stream.")
    print("  At each update we used newly available outcomes and checked the same 300 held-out profiles.")
    print("  We call the advice stable when at least 98% of decisions agree with the previous")
    print("  update three times in a row. A later drop below 98% resets the count.")
    for count, changes in results:
        print(f"    After {count:>4} training customers, {changes:>2} of {len(panel)} decisions changed.")
    if stable_at is None:
        print(f"  By {results[-1][0]} training customers, the advice had not met that stability rule "
              "through the end of the replay.")
    else:
        print(f"  The advice met that rule after {stable_at} customers with known outcomes "
              "and stayed within it through the last update.")
    print("  Treat this as an estimate from historical data. Live sign-ups need time to produce outcomes.")


if __name__ == "__main__":
    main()
