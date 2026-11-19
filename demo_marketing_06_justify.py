"""Show Sam how to prioritize a small outreach list using past campaign results."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
FEATURES = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "past spending",
    "CUSTOMER_DAYS+": "days as a customer",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}
NEIGHBORS = 15
CONTACT_SLOTS = 3
NEIGHBORS_SHOWN = 5


def profile(customer, fields):
    return ", ".join(
        f"{label} {customer[column]:,.0f}"
        if pd.notna(customer[column])
        else f"{label} unknown"
        for column, label in fields.items()
    )


def main():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers.index += 2  # CSV line numbers, including the header.
    # The selected columns start with uppercase letters, so MOOT treats them
    # as numeric. RESPONSE+ is the outcome and stays out of the feature list.
    features = customers[list(FEATURES)].apply(pd.to_numeric)
    responses = pd.to_numeric(customers[RESPONSE])
    known = responses.dropna().astype(int)
    history, candidates = train_test_split(
        features.loc[known.index], test_size=0.25, random_state=42, stratify=known
    )

    # Learn typical values and scales from the reference customers only.
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=NEIGHBORS),
    )
    model.fit(history, known.loc[history.index])
    scores = candidates.copy()
    scores["response_share"] = model.predict_proba(candidates)[:, 1]
    scores["row"] = scores.index
    ranked = scores.sort_values(
        ["response_share", "MNTTOTAL", "CUSTOMER_DAYS+", "row"],
        ascending=[False, False, False, True],
    )
    contacts = ranked.head(CONTACT_SLOTS)
    reference_rate = known.loc[history.index].mean()
    cutoff_share = contacts["response_share"].iloc[-1]

    print("Sam's campaign shortlist")
    print(f"Assumed budget: {CONTACT_SLOTS} contacts among {len(candidates):,} demo candidates.")
    print(f"The demo uses {len(history):,} other customers whose campaign results are known.")
    print("We rank candidates by how often their 15 closest matches responded.")
    print("For equal response rates, we prefer higher past spending, then longer membership.")
    print("Spending and membership show past buying and loyalty. Future purchases and")
    print("whether customers stayed after the campaign are unknown in this data.")
    print(f"Across the reference customers, {reference_rate:.0%} responded.")
    print("Customer numbers below are CSV line numbers.")

    print("\nContact these customers")
    closest = model[-1].kneighbors(
        model[:-1].transform(candidates.loc[contacts.index]), return_distance=False
    )
    for (row, customer), matches in zip(contacts.iterrows(), closest):
        count = round(customer["response_share"] * NEIGHBORS)
        print(f"\nCustomer {row} — {count} of {NEIGHBORS} similar customers responded.")
        print(f"  Their history: {profile(customer, FEATURES)}.")
        print(f"  The {NEIGHBORS_SHOWN} closest matches, in order:")
        for match_row in history.index[matches[:NEIGHBORS_SHOWN]]:
            outcome = "responded" if known.at[match_row] == 1 else "did not respond"
            print(f"    Customer {match_row} {outcome} ({profile(history.loc[match_row], FEATURES)}).")

    print(f"\nSave the budget on the other {len(ranked) - CONTACT_SLOTS:,} candidates")
    print("These three examples are among the lowest-ranked.")
    cutoff_count = round(cutoff_share * NEIGHBORS)
    for row, customer in ranked.tail(3).iterrows():
        count = round(customer["response_share"] * NEIGHBORS)
        print(f"\nCustomer {row} — skip this round.")
        print(f"  Their history: {profile(customer, FEATURES)}.")
        print(f"  Only {count} of {NEIGHBORS} similar customers responded.")
        print(f"  The last available contact slot went to a customer with {cutoff_count}"
              f" of {NEIGHBORS} similar customers responding.")


if __name__ == "__main__":
    main()
