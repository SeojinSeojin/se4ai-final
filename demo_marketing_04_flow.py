"""Replay sign-ups and check when coupon recommendations settle."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import DATA, RESPONSE
from demo_marketing_02_guess import signup_columns


START = 200
BATCH = 100
COUPON_SHARE = 0.20
AGREEMENT = 0.95
FOLLOW_UPS = 3


def main():
    customers = pd.read_csv(DATA, na_values="?").dropna(subset=[RESPONSE])
    customers.index += 2
    fields = signup_columns(customers)
    stream, audit = train_test_split(customers, test_size=0.20, random_state=42)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())

    print("Should I send this new customer a coupon?")
    print(f"Budget assumption: aim for roughly one coupon per {1 / COUPON_SHARE:.0f} sign-ups.")
    print("This replay uses shuffled historical records and only details available at sign-up.")
    print(f"We start with {START} past offer results and refresh after each batch of up to "
          f"{BATCH} further results. Each decision comes before seeing that customer's result.")
    print("The score estimates response to a past-style offer. The data do not show "
          "how many extra purchases or repeat visits a coupon would generate.")

    checkpoints = []
    for seen in [*range(START, len(stream), BATCH), len(stream)]:
        history = stream.iloc[:seen]
        model.fit(history[fields], history[RESPONSE])
        cutoff = np.quantile(model.predict_proba(history[fields])[:, 1], 1 - COUPON_SHARE)
        checkpoints.append((seen, model.predict_proba(audit[fields])[:, 1] >= cutoff))

        arrivals = stream.iloc[seen:seen + BATCH]
        if not arrivals.empty:
            for line, chance in zip(arrivals.index, model.predict_proba(arrivals[fields])[:, 1]):
                advice = "Send a coupon" if chance >= cutoff else "Skip the coupon"
                print(f"CSV line {line:4}  {advice:15}  Estimated offer response {chance:.1%}")

    print("\nWhen does the coupon advice settle?")
    print(f"We checked the same {len(audit):,} reserved customers at every update. "
          f"Advice counts as settled when at least {AGREEMENT:.0%} of their decisions "
          f"match at every later check, with at least {FOLLOW_UPS} later checks.")
    for i, (seen, decisions) in enumerate(checkpoints[:-FOLLOW_UPS]):
        agreement = min(np.mean(decisions == later) for _, later in checkpoints[i + 1:])
        if agreement >= AGREEMENT:
            print(f"In this replay, advice settled after {seen - START:,} new sign-ups "
                  f"had offer results ({seen:,} total including the starting records). "
                  f"At least {agreement:.1%} of decisions matched at each later check.")
            break
    else:
        print(f"Advice did not meet that standard after {len(stream) - START:,} new sign-ups "
              "with offer results.")


if __name__ == "__main__":
    main()
