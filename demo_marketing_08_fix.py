"""Find the closest observed comparison customer for each customer in two groups."""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import RESPONSE
from demo_marketing_06_justify import MEASURES

DEALS = "NUMDEALSPURCHASES+"
LABELS = {**MEASURES, "MNTTOTAL": "total recorded spending"}


def show_matches(source, peers, features, outcome, show_outcome):
    source = source.dropna(subset=features)
    peers = peers.dropna(subset=features)
    if source.empty or peers.empty:
        print("There are too few complete records to make this comparison.")
        return

    scaler = StandardScaler()
    scaler.fit(np.concatenate([source[features], peers[features]]))
    neighbors = NearestNeighbors(n_neighbors=1).fit(scaler.transform(peers[features].to_numpy()))
    distances, positions = neighbors.kneighbors(scaler.transform(source[features].to_numpy()))
    matched = peers.iloc[positions[:, 0]]
    gaps = matched[features].to_numpy() - source[features].to_numpy()
    print(f"Matched each of {len(source):,} customers to the closest of {len(peers):,} "
          "eligible comparison customers. A comparison customer can be used more than once.")
    details = ", ".join(LABELS[field] for field in features)
    print(f"Matching used {details}. Each detail was weighted by how much it usually varies.")

    shifts = np.median(gaps, axis=0)
    order = np.argsort(-abs(shifts / scaler.scale_), kind="stable")
    print("Median changes from the original customer to their closest match:")
    for j in order:
        print(f"  {LABELS[features[j]].capitalize()}: {shifts[j]:+,.1f}")

    i = distances[:, 0].argmin()
    original, match = source.iloc[i], matched.iloc[i]
    print(f"Closest pair in the file: CSV lines {original['csv_line']:.0f} and "
          f"{match['csv_line']:.0f} (header is line 1).")
    for j, field in enumerate(features):
        if gaps[i, j]:
            print(f"  {LABELS[field].capitalize()}: {original[field]:,.0f} → {match[field]:,.0f}")
    if not gaps[i].any():
        print("  Both customers have the same values on every matching detail.")
    print(f"  {show_outcome(original[outcome])} → {show_outcome(match[outcome])}")


def main():
    customers = load_customers()
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    earlier = [name for name in customers if name.startswith("ACCEPTEDCMP") and name[-1].isdigit()]
    customers["earlier_accepts"] = customers[earlier].sum(axis=1, min_count=len(earlier))

    print("1. How do lapsed customers differ from similar customers who still respond?")
    lapsed = customers.loc[customers["RECENCY"].gt(60)]
    print("Both groups last bought more than 60 days ago. Response refers to the last campaign.")
    show_matches(lapsed.loc[lapsed[RESPONSE].eq(0)], lapsed.loc[lapsed[RESPONSE].eq(1)],
                 list(MEASURES), RESPONSE, lambda response: "Responded" if response else "No response")

    print("\n2. How do mostly discount shoppers differ from similar mostly full-price shoppers?")
    print("Mostly means more than half. The discount share divides deal purchases by all "
          "recorded online, catalog and store purchases. The remaining purchases count as full price.")
    valid = customers.loc[customers["purchases"].gt(0) & customers[DEALS].ge(0)
                          & customers[DEALS].le(customers["purchases"])].copy()
    valid["discount_share"] = valid[DEALS] / valid["purchases"]
    share = valid["discount_share"]
    print("Customers split exactly 50/50 and records without a usable share are excluded.")
    show_matches(valid.loc[share.gt(0.5)], valid.loc[share.lt(0.5)],
                 [field for field in MEASURES if field != "earlier_accepts"],
                 "discount_share", lambda fraction: f"{fraction:.1%} of purchases on discount")
    print("\nThese comparisons describe past behavior. Changing a shopping habit or sending "
          "an offer may have a different effect.")


if __name__ == "__main__":
    main()
