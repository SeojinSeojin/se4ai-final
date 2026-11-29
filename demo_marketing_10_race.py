"""Compare three outreach strategies at the same contact budget."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
TARGET = "RESPONSE+"
CONTACT_SHARE = 0.20
FOLDS = 5
SEED = 42
LEARNED = "Response model"
RICHEST = "Highest income"
CURRENT = "Spending and past campaign acceptances"


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    return customers.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)


def make_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocessing, LogisticRegression(max_iter=1000))


def current_score(customers):
    # Give the two signals equal weight on a common percentile scale.
    signals = customers[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]]
    return signals.rank(pct=True, na_option="bottom").mean(axis=1).to_numpy()


def compare(customers):
    # Learn from unmarked fields and leave other recorded objectives out.
    features = customers.loc[:, ~customers.columns.str.endswith(("+", "-"))]
    responses = customers[TARGET].astype(int).to_numpy()
    # Keep identical predictor profiles together even if their outcomes differ.
    groups = pd.util.hash_pandas_object(features, index=False)
    split = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    rng = np.random.default_rng(SEED)
    hits = dict.fromkeys((LEARNED, RICHEST, CURRENT), 0)
    contacts = 0
    for train, test in split.split(features, responses, groups):
        # Use the same randomized tie order for all strategies.
        test = rng.permutation(test)
        candidates = customers.iloc[test]
        budget = max(1, round(len(test) * CONTACT_SHARE))
        model = make_model(features)
        model.fit(features.iloc[train], responses[train])
        scores = {
            LEARNED: model.predict_proba(features.iloc[test])[:, 1],
            RICHEST: candidates["INCOME"].fillna(-np.inf).to_numpy(),
            CURRENT: current_score(candidates),
        }
        for strategy, score in scores.items():
            selected = np.argsort(-score, kind="stable")[:budget]
            hits[strategy] += int(responses[test[selected]].sum())
        contacts += budget
    return hits, contacts


def print_answer(question, baseline, hits, contacts):
    difference = hits[LEARNED] - hits[baseline]
    if difference > 0:
        verdict = f"Yes. The response model found {difference} more responders."
    elif difference < 0:
        verdict = f"No. The response model found {-difference} fewer responders."
    else:
        verdict = "They tied on recorded responses."
    print(f"\n{question}")
    print(verdict)
    for strategy in (LEARNED, baseline):
        print(f"  {strategy}: {hits[strategy]} of {contacts} contacted "
              f"({hits[strategy] / contacts:.1%}) responded.")


def main():
    customers = load_customers()
    hits, contacts = compare(customers)
    print("Where should Sam spend the outreach budget?")
    print("We tested five groups in turn, training the model on the other four each time.")
    print(f"Each strategy could contact about {CONTACT_SHARE:.0%} of each test group, "
          f"for {contacts} contacts across {len(customers):,} distinct records with known responses.")
    print("We modeled the current rule by giving past spending and past campaign "
          "acceptances equal weight after ranking each separately.")
    print_answer("Is this better than contacting the richest customers?", RICHEST, hits, contacts)
    print_answer("Does this find more responders than the current rule?", CURRENT, hits, contacts)
    print("\nThe test measures recorded campaign acceptance. Future spending, retention "
          "and the extra sales caused by outreach remain unknown.")


if __name__ == "__main__":
    main()
