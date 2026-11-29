"""Explain example contact decisions using past campaign responses."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_02_guess import CAMPAIGN, RESPONSE
from demo_marketing_04_flow import CUTOFF
from demo_marketing_05_blame import LABELS


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?").dropna(subset=[RESPONSE])
    history, examples = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers[RESPONSE]
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression())
    model.fit(history[CAMPAIGN], history[RESPONSE])
    features = examples[CAMPAIGN]
    transform = model[:-1].transform
    scores = pd.Series(model.predict_proba(features)[:, 1], index=examples.index)
    ranked = scores.sort_values(kind="stable")
    skip = ranked[ranked < CUTOFF]
    contact = ranked[ranked >= CUTOFF]

    print(f"With a limited mail and phone budget, prioritize customers with an "
          f"estimated response chance of at least {CUTOFF:.0%}. This is a working "
          "cutoff. The estimate is for saying yes to an offer. The data does "
          "not measure extra sales or whether contact helps customers stay.")
    print("These examples were kept out of model training.")

    print("\n1. Why skip this customer?")
    if not skip.empty:
        row = skip.index[len(skip) // 2]
        print(f"Skip CSV line {row + 2}. The estimated chance of saying yes "
              f"is {scores[row]:.1%}.")
        customer = features.loc[[row]]
        baseline = history[CAMPAIGN].median().to_frame().T
        difference = (transform(customer) - transform(baseline))[0]
        effects = difference * model[-1].coef_[0]
        print("These details pulled the estimate down the most compared with "
              "the middle values seen in past customers:")
        for i in np.argsort(effects)[:3]:
            if effects[i] >= 0:
                break
            feature = CAMPAIGN[i]
            value = customer.at[row, feature]
            shown = "missing (filled with the middle value)" if pd.isna(value) else f"{value:,.0f}"
            print(f"  {LABELS[feature]} ({shown} for this customer, "
                  f"{baseline.at[0, feature]:,.0f} for the middle value).")
    else:
        print("Every example met the contact cutoff.")

    print("\n2. Who is similar to a customer worth contacting?")
    if not contact.empty:
        row = contact.index[len(contact) // 2]
        print(f"Contact CSV line {row + 2}. The estimated chance of saying yes "
              f"is {scores[row]:.1%}.")
        neighbors = NearestNeighbors(n_neighbors=5).fit(transform(history[CAMPAIGN]))
        indices = neighbors.kneighbors(transform(features.loc[[row]]),
                                       return_distance=False)[0]
        matches = history.iloc[indices]
        print(f"{int(matches[RESPONSE].sum())} of the 5 closest past customers "
              "said yes. Similarity uses shopping history, earlier offers and "
              "customer details, with each field put on a comparable scale.")
        print("  CSV line     Days since purchase     Total spend     Earlier offers accepted     Last offer")
        fields = ["RECENCY", "MNTTOTAL", "ACCEPTEDCMPOVERALL"]
        for i, record in pd.concat([examples.loc[[row]], matches]).iterrows():
            outcome = "contact example" if i == row else (
                "said yes" if record[RESPONSE] == 1 else "said no"
            )
            days, spend, offers = [
                "unknown" if pd.isna(record[field]) else f"{record[field]:,.0f}"
                for field in fields
            ]
            print(f"  {i + 2:>8} {days:>23} {spend:>15} {offers:>27}     {outcome}")
    else:
        print("No example met the contact cutoff.")


if __name__ == "__main__":
    main()
