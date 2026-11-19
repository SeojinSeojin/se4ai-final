"""Explain contact decisions and show comparable past customers."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import COUPON_SHARE
from demo_marketing_05_blame import CAMPAIGN_PROFILE


FEATURES = ["earlier acceptances", "RECENCY", "MNTWINES"]
TENURE = "CUSTOMER_DAYS+"


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    earlier = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    customers["earlier acceptances"] = customers[earlier].sum(axis=1, min_count=len(earlier))
    known = customers.loc[customers[RESPONSE].isin([0, 1])]
    known = known.dropna(subset=[TENURE, "COMPLAIN-", *CHANNELS])
    history, candidates = train_test_split(
        known, test_size=0.25, random_state=42, stratify=known[RESPONSE]
    )
    purchases = history[CHANNELS].sum(axis=1)
    target = (
        history[RESPONSE].eq(1)
        & purchases.ge(purchases.median())
        & history[TENURE].ge(history[TENURE].median())
        & history["COMPLAIN-"].eq(0)
    )

    model = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression()
    )
    model.fit(history[FEATURES], target)
    scores = pd.Series(model.predict_proba(candidates[FEATURES])[:, 1], index=candidates.index)
    ranked = scores.sort_index().sort_values(ascending=False, kind="stable")
    slots = max(1, int(len(ranked) * COUPON_SHARE))
    contact, skip = ranked.iloc[:slots], ranked.iloc[slots:]

    print(f"With about {COUPON_SHARE:.0%} of customers in budget, contact the first "
          f"{slots} of {len(ranked)} in the ranking. Ties go to the earlier CSV line.")
    print(f"Higher scores go to profiles more likely to match past customers who responded, "
          f"made at least {purchases.median():g} purchases, had been customers for at least "
          f"{history[TENURE].median():,.0f} days, and had no recorded complaint.")
    print("Time as a customer is our stand-in for staying. Scores reflect past patterns.")
    print("Use CSV line numbers to look up customers. Three examples of each decision follow.")

    print("\n1. Why skip these customers?")
    print(f"The last contact slot scored {contact.iloc[-1]:.1%}.")
    scaler = model.named_steps["standardscaler"]
    weights = model.named_steps["logisticregression"].coef_[0]
    preprocess = model[:-1]
    for line, score in skip.tail(3).sort_values().items():
        profile = candidates.loc[[line], FEATURES]
        contributions = preprocess.transform(profile)[0] * weights
        print(f"  CSV line {line} scored {score:.1%}. Save the contact for a higher-ranked customer.")
        for i in contributions.argsort()[:2]:
            if contributions[i] >= 0:
                break
            feature = FEATURES[i]
            value = profile.iloc[0][feature]
            detail = f"{value:,.0f}" if pd.notna(value) else "missing, so we used the past median"
            print(f"    Their {CAMPAIGN_PROFILE[feature]} ({detail}) lowered the score "
                  f"compared with the past average ({scaler.mean_[i]:,.1f}).")

    print("\n2. Who responded among similar past customers?")
    print("We matched on earlier campaigns accepted, days since last purchase, and wine spend.")
    print("We scaled the three measures to comparable units and used past medians for missing values.")
    print("Past responses show what happened in the last campaign.")
    neighbors = NearestNeighbors(n_neighbors=3).fit(preprocess.transform(history[FEATURES]))
    matches = neighbors.kneighbors(
        preprocess.transform(candidates.loc[contact.head(3).index, FEATURES]),
        return_distance=False,
    )
    for (line, score), positions in zip(contact.head(3).items(), matches):
        print(f"  Contact CSV line {line} (score {score:.1%}). {describe(candidates.loc[line])}")
        peers = history.iloc[positions]
        for peer_line, peer in peers.iterrows():
            response = "Yes" if peer[RESPONSE] == 1 else "No"
            print(f"    CSV line {peer_line} responded? {response}. {describe(peer)}")
        print(f"    {peers[RESPONSE].eq(1).sum()} of {len(peers)} similar customers responded.")


def describe(customer):
    values = [f"{customer[feature]:,.0f}" if pd.notna(customer[feature]) else "unknown"
              for feature in FEATURES]
    accepted, days, wine = values
    return f"Earlier campaigns accepted {accepted} | Days since purchase {days} | Wine spend {wine}"


if __name__ == "__main__":
    main()
