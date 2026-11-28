"""Show Sam how a limited contact budget could be allocated on past campaign data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CONTACT_SHARE = 0.20
RESPONSE = "RESPONSE+"
FEATURES = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "past wine spend",
    "MNTREGULARPRODS": "past spend on regular products",
    "NUMWEBPURCHASES+": "past web purchases",
    "NUMCATALOGPURCHASES+": "past catalog purchases",
    "NUMSTOREPURCHASES+": "past store purchases",
    "CUSTOMER_DAYS+": "days as a customer",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}


def describe_group(tree, sample, feature_names):
    path = tree.decision_path(sample.reshape(1, -1)).indices
    conditions = []
    for node, child in zip(path, path[1:]):
        feature = tree.tree_.feature[node]
        threshold = tree.tree_.threshold[node]
        # All fields in this CSV are recorded in whole units.
        if child == tree.tree_.children_left[node]:
            condition = f"{int(np.floor(threshold)):,} or fewer"
        else:
            condition = f"{int(np.floor(threshold)) + 1:,} or more"
        conditions.append(f"{condition} {feature_names[feature]}")
    return ", ".join(conditions) or "all customers share the same estimate"


def main():
    data = pd.read_csv(DATA, na_values="?").drop_duplicates()
    data = data.dropna(subset=[RESPONSE])
    # The selected fields are numeric under the MOOT header convention.
    # Purchase and tenure goals are used here as historical measurements.
    features = data[list(FEATURES)].apply(pd.to_numeric)
    outcomes = pd.to_numeric(data[RESPONSE]).astype(int)

    # Keep identical shopping profiles on the same side of the split.
    groups = pd.util.hash_pandas_object(features, index=False)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    past, review = next(splitter.split(features, outcomes, groups=groups))
    imputer = SimpleImputer(strategy="median")
    history = imputer.fit_transform(features.iloc[past])
    candidates = imputer.transform(features.iloc[review])
    names = [FEATURES[name] for name in imputer.get_feature_names_out()]
    past_response = outcomes.iloc[past].to_numpy()
    review_response = outcomes.iloc[review].to_numpy()

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=42)
    tree.fit(history, past_response)
    history_leaves = tree.apply(history)
    review_leaves = tree.apply(candidates)
    scores = tree.predict_proba(candidates)[:, list(tree.classes_).index(1)]
    count = max(1, int(CONTACT_SHARE * len(review)))
    # Source row is a stable tie-break when estimates are equal.
    review_rows = data.index.to_numpy()[review] + 2
    past_rows = data.index.to_numpy()[past] + 2
    ranked = np.lexsort((review_rows, -scores))
    contact, skip = ranked[:count], ranked[count:]
    cutoff = scores[contact[-1]]

    print("Sam's mail and phone shortlist")
    print(f"Assumed budget: contact up to {CONTACT_SHARE:.0%} of customers.")
    print(f"In this replay, that buys {count} contacts out of {len(review)} customers.")
    print("The shortlist ranks expected offer response using past shopping and offer history.")
    print("The data measures offer response. Future purchases and retention were not verified.")
    print("Customer references are line numbers in the CSV, including its header.")

    print("\nWhy some customers are lower priority")
    for leaf in dict.fromkeys(review_leaves[skip[::-1]]):
        group = skip[review_leaves[skip] == leaf]
        example = group[0]
        history_group = past_response[history_leaves == leaf]
        print(f"  {len(group)} skipped, including line {review_rows[example]}.")
        print(f"    Shared profile: {describe_group(tree, candidates[example], names)}.")
        print(f"    {history_group.sum()} of {len(history_group)} past customers "
              f"in this group responded ({scores[example]:.0%}).")
        if scores[example] == cutoff:
            print("    This group tied at the budget cutoff. Earlier CSV lines got the slots.")
        else:
            print(f"    The last contact slot went to a group with a {cutoff:.0%} response rate.")

    scaler = StandardScaler().fit(history)
    neighbors = NearestNeighbors(n_neighbors=5).fit(scaler.transform(history))
    # Sample across the shortlist to show how the recommendation applies near the cutoff too.
    examples = contact[np.unique(np.linspace(0, count - 1, num=3, dtype=int))]
    matches = neighbors.kneighbors(scaler.transform(candidates[examples]), return_distance=False)
    print("\nWho to contact and how similar customers responded")
    print("Three shortlist examples, each with five past customers whose shopping, tenure,")
    print("and earlier offer history were most similar.")
    display_fields = [names.index(name) for name in (
        "days since last purchase", "past wine spend", "past catalog purchases",
        "earlier offers accepted",
    ) if name in names]

    def describe_customer(values):
        return ", ".join(f"{names[i]}: {values[i]:,.0f}" for i in display_fields)

    for candidate, matches_for_customer in zip(examples, matches):
        print(f"  Contact line {review_rows[candidate]} "
              f"({scores[candidate]:.0%} estimated response).")
        print(f"    Customer: {describe_customer(candidates[candidate])}")
        for match in matches_for_customer:
            result = "responded" if past_response[match] else "did not respond"
            print(f"    Past line {past_rows[match]} {result}. {describe_customer(history[match])}")
        print(f"    {past_response[matches_for_customer].sum()} of 5 similar customers responded.")

    print("\nWhat happened in the replay")
    print(f"  Shortlist: {review_response[contact].sum()} of {count} responded "
          f"({review_response[contact].mean():.0%}).")
    print(f"  Everyone in the review group: {review_response.sum()} of {len(review)} "
          f"responded ({review_response.mean():.0%}).")


if __name__ == "__main__":
    main()
