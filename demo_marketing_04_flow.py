"""Replay historical customers as a stream of signups with delayed outcomes."""

from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# Assume these profile fields are collected at signup. All are numeric in MOOT,
# including the education and marital indicators stored as zeroes and ones.
PROFILE_FIELDS = [
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
]
OUTCOME = "RESPONSE+"
REFERENCE_SIZE = 400
SEED_SIZE = 400
BATCH_SIZE = 100
CONTACT_SHARE = 0.20
MAX_CHANGE = 0.03
STABLE_UPDATES = 3


def fit_policy(profiles, responses, reference):
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(profiles, responses)
    reference_scores = model.predict_proba(reference)[:, 1]
    cutoff = np.quantile(reference_scores, 1 - CONTACT_SHARE)
    return model, cutoff, reference_scores >= cutoff


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    data = data.loc[data[OUTCOME].isin([0, 1])].sample(frac=1, random_state=42)
    profiles = data[PROFILE_FIELDS]
    responses = data[OUTCOME].to_numpy(dtype=int)
    reference = profiles.iloc[:REFERENCE_SIZE]
    stream_start = REFERENCE_SIZE + SEED_SIZE

    print("Should we send this customer a coupon?")
    print(f"Send when their predicted response is in roughly the top "
          f"{CONTACT_SHARE:.0%}, our assumed contact budget.")
    print("The score uses signup profile fields only. It estimates historical "
          "campaign response. Extra purchases and retention attributable to "
          "a coupon cannot be measured from these records.")
    print(f"This replay starts with {SEED_SIZE} labeled customers, then reveals "
          f"outcomes after every {BATCH_SIZE} simulated signups. Historical "
          "rows are shuffled, and signup profile values are assumed to match "
          "the recorded values.")

    model, cutoff, advice = fit_policy(
        profiles.iloc[REFERENCE_SIZE:stream_start],
        responses[REFERENCE_SIZE:stream_start],
        reference,
    )
    recent_advice = deque([advice], maxlen=STABLE_UPDATES + 1)
    stable_since = None
    sent_count = sent_responses = skipped_count = skipped_responses = 0

    for start in range(stream_start, len(data), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(data))
        # Freeze the policy until every decision in the batch has been issued.
        scores = model.predict_proba(profiles.iloc[start:end])[:, 1]
        send = scores >= cutoff
        for position, (score, decision) in enumerate(zip(scores, send), start):
            action = "Send coupon" if decision else "Skip coupon"
            print(f"Signup {position - stream_start + 1:4d} "
                  f"(data row {data.index[position] + 1:4d}): "
                  f"{action} | estimated response {score:.1%}")

        observed = responses[start:end]
        sent_count += int(send.sum())
        sent_responses += int(observed[send].sum())
        skipped_count += int((~send).sum())
        skipped_responses += int(observed[~send].sum())

        model, cutoff, advice = fit_policy(
            profiles.iloc[REFERENCE_SIZE:end], responses[REFERENCE_SIZE:end], reference
        )
        recent_advice.append(advice)
        # Count any profile whose decision changed during the entire window.
        changed = np.any(np.asarray(recent_advice) != recent_advice[0], axis=0).mean()
        seen = end - stream_start
        print(f"After {seen:,} signups, {changed:.1%} of the fixed reference "
              "profiles changed advice across the recent updates.")
        if len(recent_advice) == recent_advice.maxlen and changed <= MAX_CHANGE:
            if stable_since is None:
                stable_since = seen
        else:
            stable_since = None

    print("\nWhen had we seen enough signups?")
    print(f"We call the advice steady when at most {MAX_CHANGE:.0%} of the "
          f"{REFERENCE_SIZE} reference profiles change advice across "
          f"{STABLE_UPDATES} updates in a row.")
    if stable_since is None:
        print(f"The advice had not settled by the end of the replay "
              f"({len(data) - stream_start:,} signups).")
    else:
        print(f"The advice met that rule after {stable_since:,} new signups "
              "and stayed within it through the end of the replay.")
    print("That count is an estimate from this replay.")
    print(f"Replay results: {sent_count:,} of {len(data) - stream_start:,} "
          "signups were recommended for a coupon.")
    for label, count, replied in [
        ("send", sent_count, sent_responses),
        ("skip", skipped_count, skipped_responses),
    ]:
        if count:
            print(f"Historical response among '{label}' recommendations: "
                  f"{replied:,} of {count:,} ({replied / count:.1%}).")


if __name__ == "__main__":
    main()
