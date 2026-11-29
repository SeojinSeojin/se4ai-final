"""Find the closest historical comparisons for two customer groups."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_02_guess import CAMPAIGN, RESPONSE, SHOPPING
from demo_marketing_05_blame import LABELS


DEALS = "NUMDEALSPURCHASES+"


def describe_matches(group, peers, features, outcomes):
    """Match each customer to the nearest observed peer on scaled features."""
    if group.empty or peers.empty:
        print("There are too few records here to make this comparison.")
        return

    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    peer_values = scale.fit_transform(peers[features])
    neighbors = NearestNeighbors(n_neighbors=1).fit(peer_values)
    distances, positions = neighbors.kneighbors(scale.transform(group[features]))
    closest = distances[:, 0].argmin()
    customer = group.iloc[closest]
    peer = peers.iloc[positions[closest, 0]]
    print(f"Matched each of {len(group):,} customers to the closest of "
          f"{len(peers):,} eligible peers. A peer can match more than once.")
    print(f"The closest pair is CSV line {customer.name + 2} and its peer "
          f"on line {peer.name + 2}. {outcomes(customer, peer)}")

    differences = (customer[features] - peer[features]).dropna()
    differences = differences[differences.ne(0)]
    if differences.empty:
        print("Their recorded matching details agree wherever both have a value.")
    else:
        print("Here are the differences in their matching details (customer first).")
        for field in differences.index:
            print(f"  {LABELS[field]} — {customer[field]:,.0f} vs. {peer[field]:,.0f}")

    # Align the peer rows with their matched customers before taking differences.
    matched = peers.iloc[positions[:, 0]][features].set_axis(group.index)
    gaps = (matched - group[features]).median()
    summary = ", ".join(f"{LABELS[field].lower()} {gap:+,.0f}"
                        for field, gap in gaps.items() if gap != 0 and pd.notna(gap))
    print(f"Across all matches, median differences from customer to peer were {summary}."
          if summary else "Across all matches, the median gap was zero on every matching detail.")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    print("1. Who still responds after more than 60 days without buying?")
    dormant = customers.loc[customers["RECENCY"].gt(60)]
    print("Both customers in each pair had gone more than 60 days without buying. "
          "We paired customers who skipped the last offer with customers who accepted it.")
    describe_matches(
        dormant.loc[dormant[RESPONSE].eq(0)],
        dormant.loc[dormant[RESPONSE].eq(1)],
        CAMPAIGN,
        lambda customer, peer: "The customer skipped the last offer and the peer accepted it.",
    )

    print("\n2. Who mostly pays full price among otherwise similar shoppers?")
    purchases = customers[SHOPPING].sum(axis=1, min_count=len(SHOPPING))
    share = customers[DEALS].div(purchases.where(purchases.gt(0)))
    share = share.where(share.between(0, 1))
    print("We count purchases across the three shopping channels and treat purchases "
          "without a recorded deal as full price. Each group gets more than half its "
          "purchases at its respective price type.")
    describe_matches(
        customers.loc[share.gt(0.5)],
        customers.loc[share.lt(0.5)],
        [field for field in CAMPAIGN if field not in SHOPPING],
        lambda customer, peer: (
            f"The customer bought on deal {customer[DEALS]:.0f} out of "
            f"{purchases.at[customer.name]:.0f} times and the peer did so "
            f"{peer[DEALS]:.0f} out of {purchases.at[peer.name]:.0f} times."
        ),
    )
    print("\nCloseness is measured across the selected shopping and customer details "
          "after putting them on comparable scales. These past matches show what "
          "differed between customers. A change in any one detail has an unknown "
          "effect on future purchases, responses, or retention.")


if __name__ == "__main__":
    main()
