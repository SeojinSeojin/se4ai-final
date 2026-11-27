"""Compare lapsed and discount-heavy shoppers with their closest peers."""

from statistics import median

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import PROFILE, similar_customers


def closest_pairs(shoppers, peers):
    # Match on customer profile so the shopping and response measures can be compared.
    for shopper, (peer,) in zip(shoppers, similar_customers(peers, shoppers, PROFILE, 1)):
        yield shopper, peer


def show_gap(shoppers, peers, measure, label, value_format, unit="", gap_unit=""):
    pairs = [
        (measure(shopper), measure(peer), shopper["record"], peer["record"])
        for shopper, peer in closest_pairs(shoppers, peers)
    ]
    if not pairs:
        print("  There are no comparable customers with known values.")
        return

    def gap(pair):
        return abs(pair[1] - pair[0])

    first, second, shopper, peer = min(pairs, key=gap)
    print(f"  Smallest gap in {label} among the closest matches was "
          f"{format(abs(second - first), value_format)}{gap_unit}.")
    print(f"  CSV record {shopper} had {format(first, value_format)}{unit} and its "
          f"comparison record {peer} had {format(second, value_format)}{unit}.")
    typical = median(second - first for first, second, _, _ in pairs)
    print(f"  Across {len(pairs):,} matches, the median difference (peer minus shopper) "
          f"was {format(typical, '+' + value_format)}{gap_unit}.")


def main():
    customers = list(read_customers())
    print("Each shopper is paired with the closest eligible customer by age, income,")
    print("household, marital status and education. The same peer can match several shoppers.")
    print("CSV record numbers start at 1 after the header.")

    lapsed = [
        row for row in customers
        if row["RECENCY"] is not None and row["RECENCY"] > 60
        and row["ACCEPTEDCMPOVERALL"] is not None
    ]
    print("\nWhat differs between lapsed shoppers who did and didn't respond?")
    print("  Both groups last bought over 60 days ago. We compare earlier offers")
    print("  accepted by shoppers who passed on the recorded campaign and those who said yes.")
    show_gap(
        [row for row in lapsed if row["RESPONSE"] == 0],
        [row for row in lapsed if row["RESPONSE"] == 1],
        lambda row: row["ACCEPTEDCMPOVERALL"], "earlier offers accepted", ".0f",
    )

    def deal_share(row):
        return 100 * row["NUMDEALSPURCHASES"] / row["purchases"]

    buyers = [
        row for row in customers
        if row["purchases"] and row["NUMDEALSPURCHASES"] is not None
        and 0 <= row["NUMDEALSPURCHASES"] <= row["purchases"]
    ]
    print("\nWhat differs between shoppers who mostly buy on deals and mostly pay full price?")
    print("  We divide deal purchases by total purchases across web, catalog and stores.")
    print("  Mostly means more than half. We treat purchases without a recorded deal as full price.")
    show_gap(
        [row for row in buyers if deal_share(row) > 50],
        [row for row in buyers if deal_share(row) < 50],
        deal_share, "deal share", ".1f", "%", " percentage points",
    )


if __name__ == "__main__":
    main()
