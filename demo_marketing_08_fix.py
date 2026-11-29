"""Find observed lookalikes for Sam's two customer groups."""

from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS, RESPONSE
from demo_marketing_05_blame import EARLIER
from demo_marketing_06_justify import FIELDS, profile


def compare(source, reference, outcome, format_outcome):
    source = source.dropna(subset=list(FIELDS))
    reference = reference.dropna(subset=list(FIELDS))
    if source.empty or reference.empty:
        print("There are too few complete customer profiles to make this comparison.")
        return

    scale = StandardScaler().fit(reference[list(FIELDS)])
    neighbors = NearestNeighbors(n_neighbors=1).fit(scale.transform(reference[list(FIELDS)]))
    distances, positions = neighbors.kneighbors(scale.transform(source[list(FIELDS)]))
    matches = reference.iloc[positions[:, 0]]
    print(f"Matched {len(source):,} customers to their closest lookalikes among "
          f"{len(reference):,} comparison customers. {matches.index.nunique():,} "
          "different lookalikes were used.")

    # Use every matched pair for the group summary, including reused lookalikes.
    differences = matches[list(FIELDS)].to_numpy() - source[list(FIELDS)]
    average = differences.mean()
    field = (average.abs() / scale.scale_).idxmax()
    if average[field]:
        direction = "more" if average[field] > 0 else "fewer"
        print(f"The biggest average profile difference after matching was in "
              f"{FIELDS[field]}. Lookalikes had {abs(average[field]):.1f} "
              f"{direction} on average.")

    closest = distances[:, 0].argmin()
    if distances[closest, 0] == 0:
        print("The closest pair had identical values on all four matching details.")
    else:
        print("Closest pair in the file")
    for row in (source.iloc[closest], matches.iloc[closest]):
        print(f"  CSV line {row.name} ({format_outcome(row[outcome])}) had {profile(row)}.")


def main():
    customers = load_customers()
    channels = list(CHANNELS.values())
    customers["purchases"] = customers[channels].sum(axis=1, min_count=len(channels))
    customers["earlier_offers"] = customers[EARLIER].sum(axis=1, min_count=len(EARLIER))

    print("Lookalikes are matched on time since last purchase, purchase count, "
          "time as a customer, and earlier offers accepted, putting the four "
          "details on a comparable scale.")
    print("\n1. What separates lapsed customers from similar customers who still respond?")
    print("Here, lapsed means over 60 days since the last purchase. Both groups "
          "are lapsed and are compared by whether they answered the last campaign.")
    lapsed = customers.loc[customers["RECENCY"].gt(60)]
    compare(lapsed.loc[lapsed[RESPONSE].eq(0)], lapsed.loc[lapsed[RESPONSE].eq(1)],
            RESPONSE, {0: "didn't respond", 1: "responded"}.__getitem__)

    print("\n2. What separates mostly discount shoppers from similar full-price shoppers?")
    print("We treat deal purchases as part of the total across web, catalog, and "
          "store. We compare shoppers above and below half on deals, leaving "
          "out exact halves and records without a valid share.")
    deals = customers["NUMDEALSPURCHASES+"]
    purchases = customers["purchases"]
    valid = purchases.gt(0) & deals.ge(0) & deals.le(purchases)
    share = deals.where(valid).div(purchases.where(valid))
    shoppers = customers.assign(deal_share=share)
    compare(shoppers.loc[share.gt(0.5)], shoppers.loc[share.lt(0.5)],
            "deal_share", lambda value: f"{value:.1%} of purchases on deals")
    print("\nThese are differences in past records. Whether a change in outreach "
          "would improve response or sales would take a test.")


if __name__ == "__main__":
    main()
