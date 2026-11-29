"""Find the closest real customer comparisons for two outreach questions."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import CATALOG, DATA, DEALS, RESPONSE, STORE, WEB
from demo_marketing_05_blame import EARLIER, PROFILE


def compare(source, peers, fields, measures):
    if source.empty or peers.empty:
        print("There are too few records to make this comparison.")
        return

    # Match on background and shopping activity, leaving the outcome out.
    scale = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    scale.fit(pd.concat([source[fields], peers[fields]]))
    neighbors = NearestNeighbors(n_neighbors=1, metric="manhattan")
    neighbors.fit(scale.transform(peers[fields]))
    distances, positions = neighbors.kneighbors(scale.transform(source[fields]))
    matched = peers.iloc[positions[:, 0]]
    closest = distances[:, 0].argmin()
    first, second = source.iloc[closest], matched.iloc[closest]

    print(f"Matched {len(source):,} customers to {matched.index.nunique():,} distinct peers. "
          "A peer can be the closest match for several customers.")
    print(f"Closest pair overall, CSV lines {first.name} and {second.name} "
          "(counting the header as line 1).")
    for field, label, fmt in measures:
        left, right = first[field], second[field]
        if pd.notna(left) and pd.notna(right):
            print(f"  {label} went from {left:{fmt}} in the first record "
                  f"to {right:{fmt}} in the peer record.")

    print("Across all pairs, the middle of the customer-to-peer differences was:")
    for field, label, fmt in measures:
        gap = (matched[field].to_numpy() - source[field]).median()
        if pd.notna(gap):
            unit = " percentage points" if fmt == ".0%" else ""
            change = f"{100 * gap:+.0f}" if unit else f"{gap:+,.0f}"
            print(f"  {label} {change}{unit}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers.index += 2
    customers["Purchases"] = customers[[STORE, WEB, CATALOG]].sum(axis=1, min_count=3)
    customers["Earlier offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))
    fields = [*PROFILE, "Purchases"]
    print("We looked for the closest real customer in the other group for each customer. "
          "We compared time since last purchase, time as a customer, age, income, "
          "children at home and total purchases, allowing for their different scales.")

    print("\nWho still responds after more than 60 days without buying?")
    lapsed = customers.loc[customers["RECENCY"].gt(60)]
    quiet = lapsed.loc[lapsed[RESPONSE].eq(0)]
    responders = lapsed.loc[lapsed[RESPONSE].eq(1)]
    print(f"Among {len(quiet) + len(responders):,} customers past 60 days with a known "
          f"result, {len(responders):,} accepted the last offer.")
    compare(quiet, responders, fields, [
        ("RECENCY", "Days since last purchase", ",.0f"),
        ("Purchases", "Total purchases", ",.0f"),
        ("Earlier offers", "Earlier offers accepted", ",.0f"),
    ])

    print("\nWhat separates mostly discount buyers from mostly full-price buyers?")
    valid = customers["Purchases"].gt(0) & customers[DEALS].between(0, customers["Purchases"])
    shoppers = customers.loc[valid].copy()
    shoppers["Deal share"] = shoppers[DEALS] / shoppers["Purchases"]
    discounted = shoppers.loc[shoppers["Deal share"].gt(0.5)]
    full_price = shoppers.loc[shoppers["Deal share"].lt(0.5)]
    print("We use purchases without a recorded deal as a proxy for full price. "
          "Mostly means more than half of recorded purchases.")
    compare(discounted, full_price, fields, [
        ("Purchases", "Total purchases", ",.0f"),
        (DEALS, "Purchases with a deal", ",.0f"),
        ("Deal share", "Share bought with a deal", ".0%"),
    ])
    print("\nThese are differences between past customers. "
          "The matches cannot tell us what would make someone respond or pay full price.")


if __name__ == "__main__":
    main()
