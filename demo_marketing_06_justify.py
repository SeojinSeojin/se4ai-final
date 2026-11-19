"""Explain contact decisions and show outcomes for similar past customers."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, SPEND, TENURE
from demo_marketing_04_flow import BUDGET_SHARE
from demo_marketing_05_blame import PROFILE

FEATURES = {
    "RECENCY": PROFILE["RECENCY"].lower(),
    SPEND: "total recorded spending",
    **dict(zip(CHANNELS, ("online purchases", "catalog purchases", "in-store purchases"))),
}


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2  # CSV line numbers, including the header
    history, candidates = train_test_split(customers, test_size=0.30, random_state=42)
    history = history.dropna(subset=[TENURE, *CHANNELS])
    history = history.loc[history[RESPONSE].isin([0, 1])]
    purchases = history[CHANNELS].sum(axis=1)
    purchase_bar, tenure_bar = np.ceil([purchases.median(), history[TENURE].median()])
    good_outcome = (
        history[RESPONSE].eq(1) & purchases.ge(purchase_bar)
        & history[TENURE].ge(tenure_bar)
    )

    columns = list(FEATURES)
    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    ).fit(history[columns], good_outcome)
    scores = pd.Series(model.predict_proba(candidates[columns])[:, 1], index=candidates.index)
    slots = int(len(candidates) * BUDGET_SHARE)
    ranked = scores.sort_values(ascending=False, kind="stable")
    typical = model.named_steps["standardscaler"].mean_
    weights = model.named_steps["logisticregression"].coef_[0]

    print(f"With room for {slots} of {len(candidates)} customers, I would contact the highest ranked.")
    print(f"The ranking favors customers likely to accept an offer, make at least "
          f"{purchase_bar:g} purchases and reach {tenure_bar:g} days as a customer. "
          "The purchase and tenure targets come from the middle of the past records.")
    print("These are examples from a replay using past shopping records. "
          "The scores estimate who meets all three goals based on past patterns.")

    print("\nWhy skip these customers this round?")
    for line, score in ranked.iloc[-3:].items():
        profile = candidates.loc[[line], columns]
        effects = model[:-1].transform(profile)[0] * weights
        print(f"  CSV line {line} scored {score:.1%}. The last available slot went "
              f"to a customer who scored {ranked.iloc[slots - 1]:.1%}.")
        for i in np.argsort(effects)[:2]:
            value = profile.iloc[0, i]
            if effects[i] < 0 and pd.notna(value):
                print(f"    {FEATURES[columns[i]].capitalize()} of {value:,.0f} "
                      f"(past average {typical[i]:,.0f}) pulled the estimate down.")

    print("\nWho should we contact, and how did similar customers respond?")
    print("  I matched on time since last purchase, spending and purchase counts by channel. "
          "Each measure is compared on the same scale.")
    past = model[:-1].transform(history[columns])
    examples = ranked.head(min(3, slots))
    matches = NearestNeighbors(n_neighbors=3).fit(past).kneighbors(
        model[:-1].transform(candidates.loc[examples.index, columns]),
        return_distance=False,
    )
    for (line, score), neighbors in zip(examples.items(), matches):
        print(f"  Contact CSV line {line} (estimated chance of meeting all three goals {score:.1%}).")
        for neighbor, record in history.iloc[neighbors].iterrows():
            outcome = "accepted" if record[RESPONSE] == 1 else "did not accept"
            print(f"    Similar past customer on line {neighbor} {outcome} the offer.")


if __name__ == "__main__":
    main()
