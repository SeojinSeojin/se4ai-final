"""Rank customers using a small, actively selected sample of past responses."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CATALOG, DATA, RESPONSE, STORE, WEB
from demo_marketing_02_guess import signup_columns
from demo_marketing_06_justify import FIELDS


INITIAL_LOOKUPS = 20
MAX_LOOKUPS = 100
LOOKUPS_PER_ROUND = 10
SHORTLIST = 10
STABLE_ROUNDS = 2


def rank(model, features):
    return pd.Series(model.predict_proba(features)[:, 1], index=features.index
                     ).sort_values(ascending=False, kind="stable")


def print_shortlist(heading, scores):
    print(f"\n{heading}")
    print(f"Start with these {min(SHORTLIST, len(scores))} of {len(scores):,} eligible customers.")
    for line, chance in scores.head(SHORTLIST).items():
        print(f"  CSV line {line:4}   Response score {chance * 100:4.1f}/100")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    customers["Purchases"] = customers[[STORE, WEB, CATALOG]].sum(axis=1, min_count=3)
    fields = signup_columns(customers) + [field for field in FIELDS if field != "Earlier offers"]
    features = customers[fields]
    families = customers[["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)

    # Hide responses until selected. Earlier campaign responses are also excluded.
    unseen = features.sample(frac=1, random_state=42)
    requested = unseen.index[:INITIAL_LOOKUPS]
    responses = pd.Series(dtype=float)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    previous = None
    stable_rounds = 0
    lookups = 0
    while len(requested):
        looked_up = customers.loc[requested, RESPONSE]
        lookups += len(requested)
        responses = pd.concat([responses, looked_up[looked_up.isin([0, 1])].astype(float)])
        unseen = unseen.drop(index=requested)
        if responses.nunique() == 2:
            model.fit(features.loc[responses.index], responses)
            scores = rank(model, unseen)
            family_scores = scores.loc[families]
            shortlists = tuple(set(group.head(SHORTLIST).index) for group in (scores, family_scores))
            stable_rounds = stable_rounds + 1 if shortlists == previous else 0
            if stable_rounds == STABLE_ROUNDS:
                break
            previous = shortlists
            # Ask first about customers whose predicted response is closest to a toss-up.
            order = (scores - 0.5).abs().sort_values(kind="stable").index
        else:
            order = unseen.index
        requested = order[:min(LOOKUPS_PER_ROUND, MAX_LOOKUPS - lookups)]

    if responses.nunique() < 2:
        print(f"After {lookups} lookups, we still need both a yes and a no to build a ranking.")
        return

    print(f"We checked {lookups:,} of {len(customers):,} last-offer results "
          f"({lookups / len(customers):.1%}), with a limit of {MAX_LOOKUPS}.")
    print(f"We started with {INITIAL_LOOKUPS} randomly chosen customers and then checked the cases "
          "where a yes and a no looked most equally likely.")
    if stable_rounds == STABLE_ROUNDS:
        print(f"Both shortlists kept the same members through {STABLE_ROUNDS} updates, so we stopped.")
    else:
        print("We reached the lookup limit before both shortlists settled.")
    print("The rankings use customer profiles and shopping history to estimate response to a "
          "similar offer. Higher scores mean higher priority. The family offer itself has yet to be tested.")
    print_shortlist("Who should get the first mailings or calls?", scores)
    print_shortlist("Who should get the family offer? Households with a child or teen at home.",
                    family_scores)
    print("\nCSV line numbers include the header. Both lists draw from customers whose "
          "last-offer results stayed hidden.")


if __name__ == "__main__":
    main()
