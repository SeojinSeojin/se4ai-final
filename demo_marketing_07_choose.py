"""Choose outreach shortlists with a limited number of past-response lookups."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, TENURE
from demo_marketing_02_guess import SIGNUP_FIELDS

FEATURES = SIGNUP_FIELDS + [
    TENURE, "RECENCY", "MNTTOTAL", *CHANNELS,
    *(f"ACCEPTEDCMP{i}" for i in range(1, 6)),
]
SHORTLIST_SIZE = 10
FIRST_BATCH, NEXT_BATCH, LOOKUP_LIMIT = 40, 20, 200


def choose(profiles, lookup):
    rng = np.random.default_rng(42)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    family = profiles[["KIDHOME", "TEENHOME"]].gt(0).any(axis=1)
    remaining = profiles.index
    history = pd.Series(dtype=float)
    previous = None
    steady_checks = 0
    count = 0
    uncertainty = None

    while len(remaining) and count < LOOKUP_LIMIT:
        size = min(len(remaining), FIRST_BATCH if count == 0 else NEXT_BATCH,
                   LOOKUP_LIMIT - count)
        focus = (uncertainty.loc[remaining].nsmallest(size // 2).index
                 if uncertainty is not None else remaining[:0])
        exploration = rng.choice(remaining.difference(focus), size - len(focus),
                                 replace=False)
        batch = focus.append(pd.Index(exploration))
        observed = lookup(batch).dropna()
        history = observed if history.empty else pd.concat([history, observed])
        remaining = remaining.difference(batch)
        count += len(batch)
        if history.nunique() < 2:
            continue

        model.fit(profiles.loc[history.index], history)
        chances = pd.Series(model.predict_proba(profiles)[:, 1], index=profiles.index)
        uncertainty = (chances - 0.5).abs()
        candidates = chances.loc[remaining]
        family_candidates = candidates.loc[family]
        current = (candidates.nlargest(SHORTLIST_SIZE).index,
                   family_candidates.nlargest(SHORTLIST_SIZE).index)
        if previous is not None and all(
            len(old.intersection(new)) >= 0.8 * len(new)
            for old, new in zip(previous, current)
        ):
            steady_checks += 1
        else:
            steady_checks = 0
        previous = current
        if steady_checks == 2:
            break

    if previous is None:
        return count, False, None, None
    # Recommend only customers whose historical response was kept hidden.
    return count, steady_checks == 2, candidates, family_candidates


def main():
    customers = pd.read_csv(DATA, usecols=[*FEATURES, RESPONSE], na_values="?")
    profiles = customers[FEATURES]
    responses = customers[RESPONSE]
    count, steady, general, family = choose(profiles, lambda rows: responses.loc[rows])

    print(f"Checked {count:,} past responses out of {len(profiles):,} customer records "
          f"({count / len(profiles):.1%}), with a limit of {LOOKUP_LIMIT}.")
    print("We started with a random sample, then checked a mix of random customers "
          "and customers whose response was hardest to predict.")
    if general is None:
        print("Both campaigns need examples of customers who said yes and customers "
              "who said no before we can rank them.")
        return
    if steady:
        print("We stopped after two updates in a row kept at least eight of each "
              "previous top ten.")
    else:
        print("The response checks ended before both top-ten lists settled.")
    print("The rankings use past campaigns as a guide. Response to the new family "
          "offer is still unknown. CSV line 1 is the header.")

    for heading, chances in [
        ("Who should we contact first with our limited mail and phone budget?", general),
        ("Who should we contact first for the family campaign?", family),
    ]:
        print(f"\n{heading}")
        if chances is family:
            print("Eligible households have at least one child or teenager recorded at home.")
        print("Start at the top. Each listed customer's past response was kept hidden.")
        shortlist = chances.nlargest(SHORTLIST_SIZE)
        if shortlist.empty:
            print("  No eligible customers available.")
        for line, chance in shortlist.items():
            score = "over 99%" if chance > 0.99 else f"{chance:.0%}"
            print(f"  CSV line {line + 2:>4} | Model response estimate {score}")


if __name__ == "__main__":
    main()
