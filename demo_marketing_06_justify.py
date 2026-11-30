"""Explain who to prioritize for a limited campaign budget."""

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS
from demo_marketing_04_flow import MAIL_SHARE, RESPONSE


FIELDS = {
    "purchases": "purchases across web, catalog, and stores",
    "RECENCY": "days since the last purchase",
    "CUSTOMER_DAYS+": "days as a customer",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}


def main():
    customers = load_customers()
    customers = customers.loc[customers[RESPONSE].isin([0, 1])].copy()
    customers["purchases"] = customers[list(CHANNELS)].sum(
        axis=1, min_count=len(CHANNELS)
    )
    history, candidates = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers[RESPONSE]
    )
    fields = list(FIELDS)
    imputer = SimpleImputer(strategy="median")
    past = imputer.fit_transform(history[fields])
    current = imputer.transform(candidates[fields])
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=40, random_state=42)
    model.fit(past, history[RESPONSE])
    scores = model.predict_proba(current)[:, 1]
    ranking = candidates.assign(chance=scores).sort_values(
        ["chance", "purchases", "CUSTOMER_DAYS+", "RECENCY"],
        ascending=[False, False, False, True],
    )
    slots = int(len(ranking) * MAIL_SHARE)
    contact, skip = ranking.iloc[:slots], ranking.iloc[slots:]
    scaler = StandardScaler().fit(past)
    similar = NearestNeighbors(n_neighbors=5).fit(scaler.transform(past))

    print("Who should Sam contact with a limited mail and phone budget?")
    print(f"Budget assumption: prioritize {slots} of {len(ranking)} customers "
          f"(about {MAIL_SHARE:.0%}). Rank by estimated offer acceptance, with "
          "more purchases, longer tenure, and a more recent purchase breaking ties.")
    print("These examples come from customers held out of training. CSV line numbers "
          "identify each record. Purchase history and tenure describe past behavior, "
          "and future purchases and retention are unmeasured.")

    print("\nWhy skip these customers this time?")
    examples = skip.assign(leaf=model.apply(current[candidates.index.get_indexer(skip.index)]))
    examples = examples.sort_values("chance", kind="stable").drop_duplicates("leaf")
    for line, row in examples.head(2).iterrows():
        position = candidates.index.get_loc(line)
        conditions = []
        for node in model.decision_path(current[[position]]).indices:
            feature = model.tree_.feature[node]
            if feature >= 0:
                cutoff = model.tree_.threshold[node]
                direction = "at most" if current[position, feature] <= cutoff else "more than"
                label = FIELDS[fields[feature]]
                amount = "no" if direction == "at most" and int(cutoff) == 0 else (
                    f"{direction} {int(cutoff):,}"
                )
                conditions.append(f"{amount} {label}")
        print(f"  Line {line}: lower priority for this budget. Among past customers "
              f"with {' and '.join(conditions)}, {row.chance:.0%} accepted.")
    print(f"  The lowest estimated acceptance chance among customers selected "
          f"for contact was {contact.chance.min():.0%}.")

    print("\nWho should Sam contact, and did similar customers respond?")
    print("Similarity uses purchase count, how recently they bought, time as a "
          "customer, and earlier offers accepted. Missing values use typical "
          "values from the historical group.")
    for line, row in contact.head(2).iterrows():
        position = candidates.index.get_loc(line)
        matches = similar.kneighbors(
            scaler.transform(current[[position]]), return_distance=False
        )[0]
        peers = history.iloc[matches]
        print(f"  Contact line {line} ({row.chance:.0%} estimated acceptance). "
              f"{int(peers[RESPONSE].sum())} of its {len(peers)} closest past "
              "customers accepted the last offer.")
        for peer_line, peer in peers.iterrows():
            answer = "Yes" if peer[RESPONSE] == 1 else "No"
            print(f"    Line {peer_line}: {answer}")


if __name__ == "__main__":
    main()
