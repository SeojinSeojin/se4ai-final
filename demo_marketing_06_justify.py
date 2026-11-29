"""Explain a budget-limited campaign shortlist using historical responses."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
TARGET = "RESPONSE+"
CONTACT_FRACTION = 0.10
EXAMPLES_PER_DECISION = 3
NEIGHBOR_COUNT = 5
FEATURE_LABELS = {
    "RECENCY": "days since the last purchase",
    "MNTWINES": "past spending on wine",
    "MNTFRUITS": "past spending on fruit",
    "MNTMEATPRODUCTS": "past spending on meat",
    "MNTFISHPRODUCTS": "past spending on fish",
    "MNTSWEETPRODUCTS": "past spending on sweets",
    "MNTGOLDPRODS": "past spending on gold products",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}


def explain_skip(row, transformed_row, model, average):
    """Report the largest downward contributions to the model's score."""
    contributions = transformed_row * model.coef_[0]
    disadvantages = [
        index for index in np.argsort(contributions) if contributions[index] < 0
    ]
    if not disadvantages:
        print("  The available contact slots went to customers with higher estimates.")
        return
    for index in disadvantages[:2]:
        column = row.index[index]
        label = FEATURE_LABELS[column]
        if pd.isna(row[column]):
            print(f"  The record is missing {label}. Using the typical value "
                  "for that field lowered the estimate.")
            continue
        direction = "above" if transformed_row[index] > 0 else "below"
        print(f"  Their {label} ({row[column]:,.0f}) was {direction} "
              f"the historical average ({average[index]:,.1f}). "
              "That lowered the response estimate.")


def main():
    data = pd.read_csv(DATA, na_values="?")
    # Headerless record numbers give Sam a stable way to locate the examples.
    data.index = pd.RangeIndex(1, len(data) + 1, name="record")
    numeric_inputs = [
        name for name in data
        if name[0].isupper() and not name.endswith(("+", "-", "X"))
    ]
    features = data[[name for name in FEATURE_LABELS if name in numeric_inputs]]
    known_response = data[TARGET].isin([0, 1])
    history, candidates = train_test_split(
        features.loc[known_response],
        test_size=0.30,
        random_state=42,
        stratify=data.loc[known_response, TARGET],
    )
    history_response = data.loc[history.index, TARGET]
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(max_iter=1000),
    )
    model.fit(history, history_response)

    scores = model.predict_proba(candidates)[:, 1]
    ranking = np.argsort(-scores, kind="stable")
    contact_count = max(1, int(len(candidates) * CONTACT_FRACTION))
    shortlist = ranking[:contact_count]
    cutoff = scores[shortlist[-1]]
    transformed_history = model[:-1].transform(history)
    transformed_candidates = model[:-1].transform(candidates)
    neighbors = NearestNeighbors(n_neighbors=min(NEIGHBOR_COUNT, len(history)))
    neighbors.fit(transformed_history)

    print("Campaign contact shortlist for Sam")
    print("A response means the customer accepted the recorded campaign offer.")
    print("The data shows past shopping and campaign responses. It cannot tell us "
          "whether contacting someone will cause a purchase or whether they will stay.")
    print(f"Assumed budget of {contact_count} contacts for {len(candidates)} "
          f"customers (about {CONTACT_FRACTION:.0%}).")
    print("This is a practice run on historical customers whose responses were "
          "kept out of model training and neighbor lookup.")
    print("Record numbers count data rows starting at 1, after the header.")
    contacted_responses = data.loc[candidates.index[shortlist], TARGET]
    candidate_response_rate = data.loc[candidates.index, TARGET].mean()
    print(f"In this practice run, {int(contacted_responses.sum())} of the "
          f"{contact_count} shortlisted customers responded "
          f"({contacted_responses.mean():.0%}), compared with "
          f"{candidate_response_rate:.0%} of all practice customers.")

    print("\nContact these customers first")
    print("Similar past customers are matched on time since their last purchase, "
          "spending across product categories, and earlier offers accepted.")
    for index in shortlist[:EXAMPLES_PER_DECISION]:
        record = candidates.index[index]
        matches = neighbors.kneighbors(
            transformed_candidates[[index]], return_distance=False
        )[0]
        similar_responses = history_response.iloc[matches]
        print(f"\nContact record {record} (estimated response chance {scores[index]:.1%}).")
        print(f"  {int(similar_responses.sum())} of {len(matches)} similar "
              "past customers responded.")
        for past_record, responded in similar_responses.items():
            outcome = "responded" if responded else "did not respond"
            print(f"  Past record {past_record} {outcome}.")

    print("\nSkip these customers for this mailing or calling round")
    # Include the first customer outside the budget and two from the bottom.
    skipped = ranking[contact_count:]
    examples = list(dict.fromkeys([*skipped[:1], *skipped[-(EXAMPLES_PER_DECISION - 1):][::-1]]))
    classifier = model.named_steps["logisticregression"]
    average = model.named_steps["standardscaler"].mean_
    for index in examples:
        record = candidates.index[index]
        print(f"\nSkip record {record} (estimated response chance {scores[index]:.1%}).")
        print(f"  This customer ranked outside the {contact_count} available slots. "
              f"The last slot went to a customer estimated at {cutoff:.1%}.")
        explain_skip(candidates.iloc[index], transformed_candidates[index], classifier, average)


if __name__ == "__main__":
    main()
