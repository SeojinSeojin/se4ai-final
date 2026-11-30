"""Replay sign-ups and check whether the coupon advice settles."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import DATA, RESPONSE
from demo_marketing_02_guess import SIGNUP_FIELDS

BATCH_SIZE = 100
COUPON_SHARE = 0.20
MIN_AGREEMENT = 0.95
CHECKS_NEEDED = 3


def response_chances(model, customers):
    return model.predict_proba(customers[SIGNUP_FIELDS])[:, 1]


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates().dropna(subset=[RESPONSE])
    seed, remaining = train_test_split(
        customers, train_size=0.25, random_state=42, stratify=customers[RESPONSE],
    )
    stream, reserved = train_test_split(remaining, test_size=1 / 3, random_state=43)
    budget_sample, check_profiles = train_test_split(reserved, test_size=0.5, random_state=44)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )

    def refresh(history):
        model.fit(history[SIGNUP_FIELDS], history[RESPONSE])
        cutoff = np.quantile(response_chances(model, budget_sample), 1 - COUPON_SHARE)
        return cutoff, response_chances(model, check_profiles) >= cutoff

    cutoff, reference = refresh(seed)
    print("Should we send each new sign-up a discount coupon?")
    print(f"  With an assumed budget for about {COUPON_SHARE:.0%} of sign-ups, "
          "send when the estimated response chance meets the current cutoff.")
    print("  The estimate uses age, income and the numbers of children and teenagers "
          "in the household. The cutoff targets the budget share on a separate sample, "
          "so the share among incoming sign-ups can vary.")
    print("  This replay uses past campaign responses as a guide. It measures response "
          "likelihood. Extra sales from coupons and future retention remain unknown.")
    print(f"  Starting with {len(seed):,} historical customers. We replay the sign-ups "
          "in shuffled order and give advice before using their recorded responses.")
    print("  Sign-up | CSV line | Response chance | Coupon")

    streak = 0
    settled_at = None
    checks = []
    sent = 0
    for start in range(0, len(stream), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(stream))
        batch = stream.iloc[start:end]
        chances = response_chances(model, batch)
        for number, (index, chance) in enumerate(zip(batch.index, chances), start + 1):
            send = chance >= cutoff
            sent += int(send)
            decision = "Send" if send else "Skip"
            print(f"  {number:7,} | {index + 2:8,} | {chance:15.1%} | {decision}")

        cutoff, decisions = refresh(pd.concat([seed, stream.iloc[:end]]))
        agreement = (reference == decisions).mean()
        checks.append((end, agreement))
        if agreement < MIN_AGREEMENT:
            reference = decisions
            streak = 0
            settled_at = None
        else:
            streak += 1
            if streak == CHECKS_NEEDED:
                settled_at = end

    print(f"  Recommended coupons for {sent:,} of {len(stream):,} sign-ups "
          f"({sent / len(stream):.1%}).")
    print("\nWhen did the coupon advice settle?")
    print(f"  After each group of up to {BATCH_SIZE} sign-ups, we update the model "
          f"and check the same {len(check_profiles):,} customer profiles.")
    print(f"  We call the advice steady after {CHECKS_NEEDED} updates in a row "
          f"agree with the same starting advice on at least {MIN_AGREEMENT:.0%} "
          "of those profiles. A lower result starts a new comparison.")
    for seen, agreement in checks:
        print(f"  After {seen:>5,} sign-ups, {agreement:6.1%} of the advice matched.")
    if settled_at is None:
        print(f"  The advice had yet to settle by the end of the {len(stream):,} sign-ups.")
    else:
        print(f"  The advice reached that mark at {settled_at:,} new sign-ups "
              "and held through the end of this replay.")


if __name__ == "__main__":
    main()
