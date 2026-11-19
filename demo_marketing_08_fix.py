"""Find the closest observed customers with the outcomes Sam wants."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE
from demo_marketing_05_blame import CAMPAIGN_PROFILE
from demo_marketing_06_justify import FEATURES, TENURE

MATCH_FIELDS = [*FEATURES, TENURE, "purchases"]
LABELS = {**CAMPAIGN_PROFILE, "purchases": "total purchases"}


def show_matches(customers, targets, peers, outcome):
    if not targets.any() or not peers.any():
        print("There are too few eligible records to compare these groups.")
        return
    print(f"Matched {targets.sum():,} customers against {peers.sum():,} possible peers.")
    profiles = customers.loc[targets | peers, MATCH_FIELDS]
    preprocess = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    scaled = pd.DataFrame(preprocess.fit_transform(profiles), index=profiles.index)
    sources = scaled.loc[targets]
    references = scaled.loc[peers]
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(references)
    distances, positions = neighbors.kneighbors(sources)
    matches = pd.DataFrame(
        {"distance": distances[:, 0], "peer": references.index[positions[:, 0]]},
        index=sources.index,
    )
    print("Closest recorded pair first. Within each pair, the customer is shown before the peer.")
    for line, match in matches.sort_values("distance", kind="stable").head(3).iterrows():
        peer = int(match["peer"])
        customer, comparison = customers.loc[line], customers.loc[peer]
        differences = []
        for field in MATCH_FIELDS:
            before, after = customer[field], comparison[field]
            if pd.isna(before) or pd.isna(after):
                differences.append(f"{LABELS[field]} partly unknown")
            elif before != after:
                differences.append(f"{LABELS[field]} {before:,.0f} to {after:,.0f}")
        detail = ", ".join(differences) or "same values on all matching details"
        print(f"  CSV lines {line} and {peer} ({outcome(customer, comparison)})")
        print(f"    Profile differences: {detail}.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    earlier = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    customers["earlier acceptances"] = customers[earlier].sum(axis=1, min_count=len(earlier))
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    deals = customers["NUMDEALSPURCHASES+"]
    purchases = customers["purchases"]
    customers["deal share"] = deals.div(purchases.where(purchases.gt(0) & deals.between(0, purchases)))

    print("We match each customer to the peer with the smallest combined gap in")
    print(", ".join(LABELS[field] for field in MATCH_FIELDS) + ".")
    print("For matching, we fill gaps with medians and put details on comparable scales.")
    print("The comparisons show past behavior. They cannot tell us what would change it.")

    print("\n1. What separates lapsed customers from similar customers who still respond?")
    print("Both groups last bought over 60 days ago. We compare their last campaign responses.")
    lapsed = customers["RECENCY"].gt(60)
    response = customers[RESPONSE]
    show_matches(customers, lapsed & response.eq(0), lapsed & response.eq(1),
                 lambda customer, peer: "no recorded response vs. responded")

    print("\n2. What separates discount shoppers from similar full-price shoppers?")
    print("We count purchases across web, catalog and stores. More than half bought")
    print("with a deal means mostly discount. Less than half means mostly full price.")
    share = customers["deal share"]
    show_matches(customers, share.gt(0.5), share.lt(0.5),
                 lambda customer, peer: f"{customer['deal share']:.0%} vs. "
                 f"{peer['deal share']:.0%} bought with a deal")


if __name__ == "__main__":
    main()
