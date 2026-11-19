"""Compare customers with their closest observed counterparts."""

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_06_justify import FEATURES

CHANNELS = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
PROFILE = {**FEATURES, "INCOME": "Recorded income", "AGE": "Age"}


def compare(source, peers, columns, outcome):
    source_count, peer_count = len(source), len(peers)
    source = source.dropna(subset=columns)
    peers = peers.dropna(subset=columns)
    if source.empty or peers.empty:
        print("There are too few complete records to find a match.")
        return

    scale = StandardScaler().fit(peers[columns])
    search = NearestNeighbors(n_neighbors=1).fit(scale.transform(peers[columns]))
    distances, positions = search.kneighbors(scale.transform(source[columns]))
    matches = peers.iloc[positions.ravel()].set_axis(source.index)
    print(f"Matched {len(source):,} of {source_count:,} customers to their closest "
          f"counterpart among {len(peers):,} of {peer_count:,} comparison customers.")
    print("Matching uses complete records and puts these measures on comparable scales.")
    print("  " + ", ".join(PROFILE[column].lower() for column in columns) + ".")

    # Show the closest observed pair, alongside a summary across all the matches.
    closest = distances.ravel().argmin()
    customer, peer = source.iloc[closest], peers.iloc[positions[closest, 0]]
    print(f"Closest pair in the CSV (lines {customer.name:,} and {peer.name:,})")
    print(f"  {outcome(customer)} vs. {outcome(peer)}.")
    for column in columns:
        if customer[column] != peer[column]:
            print(f"  {PROFILE[column]} was {customer[column]:,.0f} vs. {peer[column]:,.0f}.")
    if customer[columns].equals(peer[columns]):
        print("  The two records matched on every measure used.")

    gaps = (source[columns] - matches[columns]).abs().median()
    print("Across all matches, the middle absolute gap on each measure was")
    print("  " + ", ".join(f"{PROFILE[column].lower()} {gaps[column]:,.1f}"
                         for column in columns) + ".")


def main():
    customers = load_customers()
    customers["PURCHASES"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    print("HOW CLOSE ARE LAPSED NONRESPONDERS TO CUSTOMERS WHO STILL RESPOND?")
    print("Lapsed means more than 60 days since the last purchase. Response means "
          "a yes on the recorded campaign.")
    compare(
        customers.loc[customers["RECENCY"].gt(60) & customers["RESPONSE"].eq(0)],
        customers.loc[customers["RESPONSE"].eq(1)],
        list(PROFILE),
        lambda row: f"{row['RECENCY']:.0f} days since purchase, "
                    f"{'responded' if row['RESPONSE'] == 1 else 'did not respond'}",
    )

    print("\nHOW CLOSE ARE MOSTLY DISCOUNT SHOPPERS TO MOSTLY FULL-PRICE SHOPPERS?")
    print("We count deal purchases as part of web, catalog and store purchases. "
          "Above half means mostly discount, below half means mostly full price. "
          "We skip ties and records without a valid share.")
    deals, total = customers["NUMDEALSPURCHASES"], customers["PURCHASES"]
    valid = total.gt(0) & deals.ge(0) & deals.le(total)
    shoppers = customers.loc[valid].assign(deal_share=deals[valid] / total[valid])
    compare(
        shoppers.loc[shoppers["deal_share"].gt(0.5)],
        shoppers.loc[shoppers["deal_share"].lt(0.5)],
        list(PROFILE),
        lambda row: f"{row['deal_share']:.0%} of purchases on a deal",
    )

    print("\nThese are differences in past records. Whether changing an offer or "
          "contacting a customer changes their behavior remains unknown.")


if __name__ == "__main__":
    main()
