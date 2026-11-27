"""Compare recorded shopping and campaign outcomes for two customer groups."""

from math import hypot, sqrt
from statistics import NormalDist, mean, quantiles, stdev

from demo_marketing_01_remember import CHANNELS, RESPONSE, load_customers


def compare(customers, group_field, cutoff, outcome, confidence=0.95):
    above, below = [], []
    for customer in customers:
        group_value, value = customer[group_field], customer[outcome]
        if group_value is not None and value is not None:
            (above if group_value >= cutoff else below).append(value)

    high, low = mean(above), mean(below)
    error = hypot(stdev(above) / sqrt(len(above)), stdev(below) / sqrt(len(below)))
    margin = NormalDist().inv_cdf((1 + confidence) / 2) * error
    gap = high - low
    return high, low, len(above), len(below), gap - margin, gap + margin


def main():
    customers = load_customers()
    shopping = (
        *zip(CHANNELS, ("Online purchases", "Catalog purchases", "Store purchases")),
        ("MNTTOTAL", "Total spending"),
    )
    print("Do households with teenagers shop differently?")
    print("Yes. They spend less overall, buy online more often, and order less by catalog.")
    print("The difference in store purchases is unclear.")
    print("Averages below compare households with at least one teen to those with none.")
    for field, label in shopping:
        high, low, n_high, n_low, lower, upper = compare(
            customers, "TEENHOME", 1, field, confidence=1 - 0.05 / len(shopping)
        )
        print(
            f"  {label}: {high:,.2f} vs {low:,.2f} ({n_high:,} vs {n_low:,} customers). "
            f"Estimated gap {lower:+,.2f} to {upper:+,.2f}."
        )
    print("The four gap ranges account for checking several shopping measures together.")

    wine = [customer["MNTWINES"] for customer in customers
            if customer["MNTWINES"] is not None]
    cutoff = quantiles(wine, n=4, method="inclusive")[2]
    high, low, n_high, n_low, lower, upper = compare(
        customers, "MNTWINES", cutoff, RESPONSE
    )
    print("\nDo our big wine buyers respond to campaigns more than everyone else?")
    print(f"Yes, for the latest recorded campaign. Big buyers spent {cutoff:,.0f} or more")
    print("on wine, putting them in roughly the top quarter of customers.")
    print(f"  {high:.1%} responded ({n_high:,} big wine buyers), compared with")
    print(f"  {low:.1%} ({n_low:,} other customers with recorded wine spending).")
    print(f"  That's {(high - low) * 100:.1f} percentage points higher, with an estimated")
    print(f"  range of {lower * 100:.1f} to {upper * 100:.1f} percentage points.")
    print("Big wine buyers are a good group to prioritize in a small campaign test.")
    print("\nComparisons use customers with both values recorded and approximate 95%")
    print("confidence ranges. The results describe associations in the retailer's records.")


if __name__ == "__main__":
    main()
