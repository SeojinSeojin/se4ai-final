"""Replay a response-label budget and choose customers for two campaigns."""

import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import DATA, RESPONSE
from demo_marketing_04_flow import BUDGET_SHARE
from demo_marketing_06_justify import FEATURES

CHECK_LABELS = 100
TRAIN_LIMIT = 100
BATCH = 10
TOLERANCE = 0.05


def shortlist(model, profiles):
    scores = pd.Series(model.predict_proba(profiles)[:, 1], index=profiles.index)
    return scores.nlargest(max(1, int(len(scores) * BUDGET_SHARE))).index


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    columns = [*FEATURES, "KIDHOME", "TEENHOME", "INCOME"]
    profiles = customers[columns]
    outcomes = customers[RESPONSE]
    pool, replay = train_test_split(profiles, test_size=0.30, random_state=42)
    pool = pool.sample(frac=1, random_state=42)
    check, replay = replay.iloc[:CHECK_LABELS], replay.iloc[CHECK_LABELS:]
    check_outcomes = {}

    pipeline = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    queried = {}
    checkpoints = []
    next_batch = pool.index[:BATCH]
    while len(queried) < TRAIN_LIMIT:
        queried.update(outcomes.loc[next_batch].items())
        pool = pool.drop(next_batch)
        labels = pd.Series(queried)
        labels = labels[labels.isin([0, 1])]
        if labels.nunique() < 2:
            next_batch = pool.index[:BATCH]
            continue
        model = clone(pipeline).fit(profiles.loc[labels.index], labels)
        selected = shortlist(model, check)
        new_lines = selected.difference(check_outcomes)
        check_outcomes.update(outcomes.loc[new_lines].items())
        rate = pd.Series(check_outcomes).loc[selected].mean()
        checkpoints.append((len(queried), rate, model))
        uncertainty = abs(model.predict_proba(pool)[:, 1] - 0.5)
        next_batch = pd.Series(uncertainty, index=pool.index).nsmallest(BATCH).index

    best = max(rate for _, rate, _ in checkpoints)
    count, _, model = next(item for item in checkpoints if item[1] >= best - TOLERANCE)
    print("Who should we contact for a similar offer?")
    print(f"  I assume the budget covers {BUDGET_SHARE:.0%} of each eligible group.")
    print(f"  I started with {BATCH} randomly chosen past responses, then looked up "
          "responses where the model was least sure.")
    print(f"  The first model within {TOLERANCE * 100:g} percentage points of the best "
          f"shortlist response rate used {count} training lookups.")
    print(f"  Choosing it in this replay took {len(queried)} training lookups and "
          f"{len(check_outcomes)} separate responses to compare models.")

    candidates = pd.concat([replay, pool])
    family = profiles[["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)
    for heading, eligible, audit in [
        ("General campaign", candidates, replay),
        ("Family campaign",
         candidates.loc[family.loc[candidates.index]], replay.loc[family.loc[replay.index]]),
    ]:
        selected = shortlist(model, eligible)
        audit_selected = shortlist(model, audit)
        past = outcomes.loc[audit.index]
        print(f"\n{heading}")
        if heading == "Family campaign":
            print("  Eligible households have at least one child or teenager at home.")
        print(f"  Contact these {len(selected)} of {len(eligible)} customers, in priority order.")
        print("  CSV line numbers, counting the header as line 1")
        for start in range(0, len(selected), 15):
            print("   ", ", ".join(map(str, selected[start:start + 15])))
        print(f"  In a separate check using {len(past)} past responses, "
              f"{past.loc[audit_selected].mean():.1%} of the highest-ranked "
              f"{len(audit_selected)} said yes, compared with {past.mean():.1%} overall.")
    print("\nThe family list uses past responses to a different offer. "
          "The new offer's response rate is still unknown.")


if __name__ == "__main__":
    main()
