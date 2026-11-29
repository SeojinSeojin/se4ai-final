"""Prioritize a small outreach list and show the evidence for each decision."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FEATURES = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "recorded spending",
    "CUSTOMER_DAYS+": "days as a customer",
}
RESPONSE = "RESPONSE+"
CONTACT_BUDGET = 5
NEIGHBOR_COUNT = 5


def profile(customer):
    return ", ".join(
        f"{label}: {customer[column]:,.0f}"
        if pd.notna(customer[column])
        else f"{label}: unknown"
        for column, label in FEATURES.items()
    )


def main():
    # These named MOOT fields are numeric. Their suffixes are part of the CSV
    # headers. Only the known purchase and tenure fields enter the model.
    data = pd.read_csv(DATA, na_values="?", usecols=[*FEATURES, RESPONSE])
    data.index += 1  # Identify customers by their data row, excluding the header.
    data = data.dropna(subset=[RESPONSE])
    history, candidates = train_test_split(
        data, test_size=0.25, random_state=42, stratify=data[RESPONSE]
    )

    train_profiles = history[list(FEATURES)]
    candidate_profiles = candidates[list(FEATURES)]
    prepare = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    train_values = prepare.fit_transform(train_profiles)
    candidate_values = prepare.transform(candidate_profiles)
    model = LogisticRegression().fit(train_values, history[RESPONSE])
    scores = model.predict_proba(candidate_values)[:, 1]
    order = np.argsort(-scores, kind="stable")
    contacts = order[:CONTACT_BUDGET]

    print("Sam's outreach shortlist")
    print(
        f"Assumed budget: {CONTACT_BUDGET} contacts among {len(candidates)} sample "
        f"customers, ranked by estimated campaign response."
    )
    print(
        "The estimates use past shopping and time as a customer. The data tracks "
        "campaign response, so future purchases and retention are unverified."
    )
    print(
        f"Historical campaign response rate: {history[RESPONSE].mean():.0%}. "
        "Customer numbers are CSV data rows, starting at 1 after the header."
    )

    nearest = NearestNeighbors(n_neighbors=NEIGHBOR_COUNT).fit(train_values)
    matches = nearest.kneighbors(candidate_values[contacts], return_distance=False)
    print("\nContact these customers")
    print(
        "The estimate uses the full history. The five matches show what happened "
        "to the customers with the most similar shopping and tenure."
    )
    for position, match_positions in zip(contacts, matches):
        customer = candidates.iloc[position]
        peers = history.iloc[match_positions]
        print(f"\nCustomer {customer.name}: {scores[position]:.1%} estimated response")
        print(f"  {profile(customer)}")
        print(f"  {int(peers[RESPONSE].sum())} of {len(peers)} similar customers responded.")
        for row, peer in peers.iterrows():
            outcome = "responded" if peer[RESPONSE] == 1 else "did not respond"
            print(f"    Customer {row}: {outcome} ({profile(peer)})")

    # Compare each prediction with a reference profile at the historical medians.
    # In logistic regression these signed contributions add on the log-odds scale.
    typical = train_profiles.median()
    reference = prepare.transform(typical.to_frame().T)[0]
    contributions = (candidate_values - reference) * model.coef_[0]
    print("\nSkip for this round")
    print(
        "The last available contact slot went to a customer with an estimated "
        f"{scores[contacts[-1]]:.1%} chance of responding."
    )
    print("The first example is next in line. The other two had the lowest estimates.")
    for position in [order[CONTACT_BUDGET], *order[-2:]]:
        customer = candidates.iloc[position]
        print(f"\nCustomer {customer.name}: {scores[position]:.1%} estimated response.")
        if position == order[CONTACT_BUDGET]:
            print("  Five customers ranked higher, filling this round's contact budget.")
        reasons = 0
        for feature in np.argsort(contributions[position]):
            if contributions[position, feature] >= 0 or reasons == 2:
                break
            column = list(FEATURES)[feature]
            value = customer[column]
            if pd.isna(value):
                continue
            label = FEATURES[column]
            print(
                f"  {label.capitalize()}: {value:,.0f} versus a typical "
                f"{typical[column]:,.0f}. That lowered their estimated chance of responding."
            )
            reasons += 1


if __name__ == "__main__":
    main()
