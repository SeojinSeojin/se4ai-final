"""Choose campaign contacts using a small number of past response lookups."""

import csv

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE, SIGNUP
from demo_marketing_04_flow import COUPON_SHARE

FEATURES = SIGNUP + ["RECENCY", "MNTWINES", "CUSTOMER_DAYS+", *CHANNELS]
TRAIN_LOOKUPS = 100
CHECK_LOOKUPS = 120
SHORTLIST_SIZE = 10


def learn(profiles, pool, lookup):
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    pending = pd.Index(pool)
    answers = {}
    for _ in range(TRAIN_LOOKUPS // 10):
        if len(set(answers.values())) < 2:
            batch = pending[:10]
        else:
            scores = model.predict_proba(profiles.loc[pending])[:, 1]
            batch = pending[np.argsort(abs(scores - 0.5), kind="stable")[:10]]
        for line in batch:
            answer = lookup(line)
            if answer in ("0", "1"):
                answers[line] = int(answer)
        pending = pending.drop(batch)
        if len(set(answers.values())) == 2:
            labels = pd.Series(answers)
            model.fit(profiles.loc[labels.index], labels)
    return model, pending


def rank(model, profiles, lines):
    scores = model.predict_proba(profiles.loc[lines])[:, 1]
    return pd.Series(scores, index=lines).sort_index().sort_values(
        ascending=False, kind="stable"
    )


def show_contacts(title, candidates, check, actual):
    top = check.head(max(1, int(len(check) * COUPON_SHARE)))
    print(f"\n{title}")
    print(f"Eligible customers to rank: {len(candidates):,}. Start with these "
          f"{SHORTLIST_SIZE} CSV lines in order of estimated response:")
    for line in candidates.head(SHORTLIST_SIZE).index:
        print(f"  Line {line}")
    print(f"In a separate check of the top {COUPON_SHARE:.0%}, "
          f"{int(actual.loc[top.index].sum())} of "
          f"{len(top)} top-ranked customers said yes, compared with "
          f"{int(actual.loc[check.index].sum())} of {len(check)} in the eligible check group.")


def main():
    profiles = pd.read_csv(DATA, usecols=FEATURES, na_values="?")[FEATURES]
    profiles.index += 2
    with DATA.open(newline="") as source:
        reader = csv.reader(source)
        response_column = next(reader).index(RESPONSE)
        rows = list(reader)

    def lookup(line):
        return rows[line - 2][response_column]

    order = np.random.default_rng(42).permutation(profiles.index)
    check_lines, pool = order[:CHECK_LOOKUPS], order[CHECK_LOOKUPS:]
    model, candidates = learn(profiles, pool, lookup)
    ranked = rank(model, profiles, candidates)
    actual = pd.Series({line: lookup(line) for line in check_lines})
    actual = actual[actual.isin(["0", "1"])].astype(int)
    check = rank(model, profiles, actual.index)
    family = profiles["KIDHOME"].gt(0) | profiles["TEENHOME"].gt(0)

    print(f"We looked up {TRAIN_LOOKUPS} of {len(profiles):,} past responses to train "
          f"the ranking and {CHECK_LOOKUPS} more to check it. After a random start, "
          "training looked up customers whose responses were hardest to call.")
    print("Both lists use the last campaign to estimate response. For the family "
          "campaign, a household qualifies if it reports a child or teen at home.")
    show_contacts("1. Who should get the first calls or mailings?", ranked, check, actual)
    show_contacts("2. Who should we contact for the family campaign?",
                  ranked.loc[family], check.loc[family], actual)


if __name__ == "__main__":
    main()
