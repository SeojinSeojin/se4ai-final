"""Show coupon decisions and how they change as labeled sign-ups accumulate."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers

RESPONSE = "RESPONSE+"
BATCH_SIZE = 100
MAIL_SHARE = 0.10
MAX_CHANGE = 0.02
CONFIRMATION_CHECKS = 3


def fit_coupon_rule(history, features):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=1000))
    model.fit(history[features], history[RESPONSE])
    chances = model.predict_proba(history[features])[:, 1]
    cutoff = np.quantile(chances, 1 - MAIL_SHARE)
    return model, cutoff


def coupon_advice(rule, signups):
    """Return response chances and send decisions for one or more sign-ups."""
    model, cutoff = rule
    chances = model.predict_proba(signups)[:, 1]
    return chances, chances >= cutoff


def main():
    customers = load_customers().dropna(subset=[RESPONSE, "CUSTOMER_DAYS+"])
    features = ["INCOME", "KIDHOME", "TEENHOME", "AGE"] + [
        name for name in customers if name.startswith(("MARITAL_", "EDUCATION_"))
    ]
    # Longer tenure serves as a proxy for an earlier sign-up.
    customers = customers.sort_values("CUSTOMER_DAYS+", ascending=False, kind="stable")
    split = len(customers) * 4 // 5
    history, review = customers.iloc[:split], customers.iloc[split:]
    checkpoints = [*range(2 * BATCH_SIZE, len(history), BATCH_SIZE), len(history)]

    previous = None
    changes = []
    for count in checkpoints:
        rule = fit_coupon_rule(history.iloc[:count], features)
        chances, send = coupon_advice(rule, review[features])
        if previous is not None:
            changes.append(np.mean(send != previous))
        previous = send

    print("1. Should I send a discount coupon to this new customer?")
    print("   Use income, age, household, marital status and education at sign-up.")
    print("   Send when their estimated chance of responding reaches the mailing cutoff.")
    print(f"   The cutoff targets roughly {MAIL_SHARE:.0%} of customers based on past scores."
          f" With all {len(history):,} training records, it is {rule[1]:.1%}.")
    print("   Example decisions from the newer records (CSV line identifies the customer):")
    # Show the first example of each decision in the review group, when available.
    for decision in (True, False):
        matches = np.flatnonzero(send == decision)
        if len(matches):
            i = matches[0]
            action = "Send a coupon" if decision else "Skip the coupon"
            print(f"   CSV line {review.iloc[i]['csv_line']:.0f}: {action} "
                  f"({chances[i]:.1%} estimated response chance).")
    print(f"   This rule would send {send.sum():,} coupons to {len(review):,} newer customers.")
    if send.any():
        print(f"   In the newer records, {review.loc[send, RESPONSE].mean():.1%} of those "
              f"selected had responded, versus {review[RESPONSE].mean():.1%} overall.")
    print("   Past campaign response is the basis for the rule. Extra sales and retention "
          "from sending a coupon are unmeasured.")

    print("\n2. How many sign-ups until the coupon advice settles?")
    print("   This replay uses tenure to estimate sign-up order and assumes campaign "
          "outcomes are available when each training batch is added.")
    print(f"   Each update scores the same {len(review):,} newer customers. Advice counts as "
          f"settled when at most {MAX_CHANGE:.0%} switch decisions per update for "
          f"{CONFIRMATION_CHECKS} or more checks in a row through the end of the replay.")
    last_break = max((i for i, change in enumerate(changes) if change > MAX_CHANGE),
                     default=-1)
    if len(changes) - last_break - 1 >= CONFIRMATION_CHECKS:
        settled_at = checkpoints[last_break + 1 + CONFIRMATION_CHECKS]
        print(f"   In this replay, advice met that test after {settled_at:,} sign-ups "
              "with known campaign outcomes.")
    else:
        print(f"   Advice had yet to meet that test after {len(history):,} sign-ups "
              "with known campaign outcomes.")
    print(f"   At the last update, {changes[-1]:.1%} of decisions changed.")


if __name__ == "__main__":
    main()
