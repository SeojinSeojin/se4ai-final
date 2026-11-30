"""Explain a sample outreach shortlist using past campaign responses."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


RESPONSE = "RESPONSE+"
FEATURES = {
    "RECENCY": ("days since the last purchase", "more days since the last purchase", "fewer days since the last purchase"),
    "MNTWINES": ("recorded wine spending", "higher wine spending", "lower wine spending"),
    "MNTTOTAL": ("recorded total spending", "higher total spending", "lower total spending"),
    "ACCEPTEDCMPOVERALL": ("earlier offers accepted", "more earlier offers accepted", "fewer earlier offers accepted"),
}


def load_data():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?")
    # Use one-based data row numbers because this CSV has no customer ID.
    data.index += 1
    inputs = [
        name for name in data
        if name[0].isupper() and not name.endswith(("+", "-", "X")) and name in FEATURES
    ]
    return data[inputs], data[RESPONSE]


def describe_value(value):
    return "missing" if pd.isna(value) else f"{value:g}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="explain every decision in the demonstration group")
    args = parser.parse_args()

    features, response = load_data()
    labeled = response.index[response.isin([0, 1])]
    history, candidates = train_test_split(
        labeled, test_size=0.25, random_state=42, stratify=response.loc[labeled]
    )
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression())
    model.fit(features.loc[history], response.loc[history])

    # The same scaled shopping and campaign records drive scoring and similarity.
    transform = model[:-1]
    history_vectors = transform.transform(features.loc[history])
    candidate_vectors = transform.transform(features.loc[candidates])
    neighbors = NearestNeighbors(n_neighbors=5).fit(history_vectors)
    similar = neighbors.kneighbors(candidate_vectors, return_distance=False)
    probabilities = model.predict_proba(features.loc[candidates])[:, 1]
    ranked = np.lexsort((candidates.to_numpy(), -probabilities))
    budget = max(1, len(candidates) // 10)

    medians = features.loc[history].median()
    baseline = transform.transform(medians.to_frame().T)[0]
    weights = model[-1].coef_[0]
    effects = (candidate_vectors - baseline) * weights

    print("Sam's mail and phone shortlist")
    print(f"Assumed budget: {budget} contacts for {len(candidates)} customers in this demonstration.")
    print(f"Historical campaign response rate: {response.loc[history].mean():.0%}.")
    print("Ranked by estimated campaign response using past shopping and earlier offers.")
    print("Future purchases and retention are unknown in this data.")
    print("Customer numbers are data row numbers, counting from 1 after the CSV header.")
    if not args.all:
        print("Showing three examples per decision. Use --all to see every decision.")

    selections = ranked[:budget] if args.all else ranked[:3]
    skipped = ranked[budget:] if args.all else ranked[-3:]
    print("\nCONTACT")
    for position in selections:
        customer = candidates[position]
        similar_customers = history[similar[position]]
        print(f"\nCustomer {customer}: {probabilities[position]:.0%} estimated response.")
        print("  Five closest past customers by spending, time since purchase and earlier offers:")
        for peer in similar_customers:
            values = ", ".join(
                f"{FEATURES[name][0]} {describe_value(features.at[peer, name])}"
                for name in features
            )
            outcome = "responded" if response.at[peer] == 1 else "did not respond"
            print(f"  Customer {peer} {outcome} ({values}).")

    print("\nSKIP FOR THIS CAMPAIGN")
    for position in skipped:
        customer = candidates[position]
        print(f"\nCustomer {customer}: {probabilities[position]:.0%} estimated response. "
              f"The last budgeted contact scored {probabilities[ranked[budget - 1]]:.0%}.")
        reasons = [
            (index, name)
            for index, name in enumerate(features)
            if effects[position, index] < -1e-9
        ]
        reasons.sort(key=lambda item: effects[position, item[0]])
        for _, name in reasons[:2]:
            value = features.at[customer, name]
            label = FEATURES[name][1 if value > medians[name] else 2]
            print(f"  {label.capitalize()} ({value:g} versus a typical {medians[name]:g}) "
                  "lowered the response estimate.")
        if not reasons:
            print("  This customer's overall estimate fell behind the customers the budget covers.")


if __name__ == "__main__":
    main()
