"""Explain a sample campaign shortlist using historical customer behavior."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, _tree


# Use shopping history and earlier campaigns as inputs for the next campaign.
FEATURE_LABELS = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold-product spending",
    "ACCEPTEDCMP1": "accepted earlier campaign 1",
    "ACCEPTEDCMP2": "accepted earlier campaign 2",
    "ACCEPTEDCMP3": "accepted earlier campaign 3",
    "ACCEPTEDCMP4": "accepted earlier campaign 4",
    "ACCEPTEDCMP5": "accepted earlier campaign 5",
}
RESPONSE = "RESPONSE+"
PURCHASES = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
TENURE = "CUSTOMER_DAYS+"


def profile(data, row):
    purchases = data.loc[row, PURCHASES].sum(min_count=len(PURCHASES))
    tenure = data.at[row, TENURE]
    purchase_text = "unknown" if pd.isna(purchases) else f"{purchases:g}"
    tenure_text = "unknown" if pd.isna(tenure) else f"{tenure:g}"
    return f"recorded web, catalog and store purchases {purchase_text}; days as a customer {tenure_text}"


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    data = pd.read_csv(path, na_values="?", dtype=str)
    data.columns = data.columns.str.strip()
    for name in data.columns:
        if not name.endswith("X") and name[0].isupper():
            data[name] = pd.to_numeric(data[name])

    data.index = pd.RangeIndex(1, len(data) + 1)
    data = data.loc[data[RESPONSE].notna()]
    features = [
        name for name in data.columns
        if name in FEATURE_LABELS and not name.endswith(("+", "-", "X"))
    ]
    train, test = train_test_split(
        data, test_size=0.25, random_state=42, stratify=data[RESPONSE]
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_x = imputer.fit_transform(train[features])
    test_x = imputer.transform(test[features])
    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=40, random_state=42)
    tree.fit(train_x, train[RESPONSE])
    train_leaves = tree.apply(train_x)
    test_leaves = tree.apply(test_x)
    scores = tree.predict_proba(test_x)[:, list(tree.classes_).index(1)]

    # Use CSV row order to break ties between customers in the same tree leaf.
    ranked = pd.Series(scores, index=test.index).sort_index().sort_values(
        ascending=False, kind="stable"
    )
    budget = max(1, len(test) // 10)
    shortlist = ranked.head(budget)
    print("Campaign shortlist for Sam")
    print(f"Example budget: {budget} of {len(test)} customers (about 10%).")
    print("I ranked customers using their shopping history and earlier campaign responses.")
    print("Purchase counts and customer tenure give context. The data records campaign")
    print("response and past activity, so this ranking estimates response only.")
    print(f"Among customers set aside to check the ranking, "
          f"{test.loc[shortlist.index, RESPONSE].mean():.0%} of the shortlist responded, "
          f"compared with {test[RESPONSE].mean():.0%} overall.")
    print("Customer numbers refer to CSV records, counting from 1 after the header.")

    for row, decision in [(ranked.index[-1], "Skip this round"), (ranked.index[0], "Contact")]:
        position = test.index.get_loc(row)
        customer = test_x[position:position + 1]
        in_group = train_leaves == test_leaves[position]
        group_responses = train.loc[in_group, RESPONSE]
        print(f"\n{decision} | Customer {row}")
        print(f"  {profile(data, row)}.")
        print(f"  {int(group_responses.sum())} of {len(group_responses)} historical customers "
              f"in this group responded ({ranked[row]:.0%}).")
        print("  Shopping and campaign history that put this customer in the group:")
        path_nodes = tree.decision_path(customer).indices
        for node in path_nodes:
            split = tree.tree_.feature[node]
            if split == _tree.TREE_UNDEFINED:
                continue
            name = features[split]
            value = customer[0, split]
            cutoff = tree.tree_.threshold[node]
            if name.startswith("ACCEPTEDCMP"):
                rule = FEATURE_LABELS[name] if value > cutoff else f"did not {FEATURE_LABELS[name].replace('accepted', 'accept', 1)}"
            else:
                comparison = "at most" if value <= cutoff else "more than"
                rule = f"{FEATURE_LABELS[name]} was {comparison} {cutoff:g} (value {value:g})"
            missing = " (record missing, using a typical value)" if pd.isna(data.at[row, name]) else ""
            print(f"    - {rule}{missing}")

        if decision == "Skip this round":
            print(f"  With limited contact slots, this group ranked below the shortlist "
                  f"(estimated response {shortlist.min():.0%} or higher).")
            continue

        scaler = StandardScaler().fit(train_x)
        group_x = scaler.transform(train_x[in_group])
        neighbors = NearestNeighbors(n_neighbors=min(5, len(group_x))).fit(group_x)
        nearest = neighbors.kneighbors(scaler.transform(customer), return_distance=False)[0]
        print("  Closest historical customers in this group, using shopping and campaign history:")
        for neighbor in nearest:
            peer = group_responses.index[neighbor]
            outcome = "responded" if group_responses.loc[peer] == 1 else "did not respond"
            print(f"    - Customer {peer}: {outcome}; {profile(data, peer)}.")


if __name__ == "__main__":
    main()
