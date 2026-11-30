"""Score sign-ups for coupon outreach and check whether the advice settles."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers


BATCH_SIZE = 100
COUPON_SHARE = 0.10
MAX_CHANGE = 0.05
STABLE_CHECKS = 3


def fit_coupon_policy(customers, fields):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(),
    )
    profiles = customers[fields]
    model.fit(profiles, customers["RESPONSE"])
    scores = model.predict_proba(profiles)[:, 1]
    cutoff = np.quantile(scores, 1 - COUPON_SHARE)
    return model, cutoff


def coupon_advice(policy, signup_profiles):
    """Return a send decision and estimated response chance for each profile."""
    model, cutoff = policy
    chances = model.predict_proba(signup_profiles)[:, 1]
    return chances >= cutoff, chances


def main():
    customers = load_customers().dropna(subset=["RESPONSE"])
    fields = ["AGE", "INCOME", "KIDHOME", "TEENHOME"] + [
        field for field in customers if field.startswith(("MARITAL_", "EDUCATION_"))
    ]
    learning, check = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers["RESPONSE"]
    )
    seed, stream = train_test_split(
        learning, train_size=0.25, random_state=42, stratify=learning["RESPONSE"]
    )

    policy = fit_coupon_policy(seed, fields)
    previous, _ = coupon_advice(policy, check[fields])
    changes = []
    for start in range(0, len(stream), BATCH_SIZE):
        batch = stream.iloc[start:start + BATCH_SIZE]
        # Score each arrival before making any outcomes from its batch available.
        send, chances = coupon_advice(policy, batch[fields])
        if start == 0:
            action = "Send a coupon" if send[0] else "Skip the coupon"
            print("Should I send a coupon when someone signs up?")
            print(f"  {action} for the first example sign-up (CSV row {batch.index[0]}).")
            print(f"  Estimated chance of responding to a campaign: {chances[0]:.0%}.")
            print("  Use sign-up details alone. The cutoff targets roughly the top 10%")
            print("  based on past customers, as a starting point for the limited budget.")
            print("  The campaign records estimate response. Extra sales or longer")
            print("  retention from a coupon would need a separate test.")

        seen = start + len(batch)
        policy = fit_coupon_policy(learning.loc[seed.index.union(stream.index[:seen])], fields)
        decisions, _ = coupon_advice(policy, check[fields])
        changes.append((seen, np.mean(decisions != previous)))
        previous = decisions

    print("\nWhen does the coupon advice settle?")
    print(f"  We started with {len(seed):,} past customers and replayed {len(stream):,}")
    print("  sign-ups in shuffled order, updating after each batch's results came in.")
    print(f"  After each update, we checked the same {len(check):,} separate profiles.")
    print(f"  We call the advice steady after {STABLE_CHECKS} updates in a row each")
    print(f"  change at most {MAX_CHANGE:.0%} of those decisions.")

    last_unsteady = max(
        (i for i, (_, change) in enumerate(changes) if change > MAX_CHANGE), default=-1
    )
    confirmation = last_unsteady + STABLE_CHECKS
    if confirmation < len(changes):
        seen, _ = changes[confirmation]
        print(f"  Steady after {seen:,} additional sign-ups with known campaign outcomes,")
        print("  and it stayed within that limit for the rest of this replay.")
    else:
        print("  The advice did not meet that rule during this replay.")
    print(f"  The last update changed {changes[-1][1]:.1%} of decisions.")


if __name__ == "__main__":
    main()
