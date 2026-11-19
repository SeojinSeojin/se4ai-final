"""Check whether two customer segments differ in recorded shopping and response."""

from random import Random
from statistics import mean, quantiles

from demo_marketing_01_remember import PURCHASE_CHANNELS, load_customers
from demo_marketing_02_guess import CHANNEL_NAMES, RESPONSE

TRIALS = 4999
SIGNIFICANCE = 0.05 / 5  # Three purchase channels and two response measures.


def compare(rows, outcome, in_segment, measure, rng, binary=False):
    groups = ([], [])
    for row in rows:
        group = in_segment(row)
        if group is not None and outcome in row:
            value = row[outcome]
            groups[group].append(int(value > 0) if binary else value)

    other, segment = groups
    if not other or not segment:
        print(f"  {measure} has too few records for a comparison.")
        return

    segment_mean, other_mean = mean(segment), mean(other)
    values = segment + other
    total, size = sum(values), len(segment)
    # With fixed group sizes, this distance is proportional to the mean gap.
    expected = total * size / len(values)
    observed = abs(sum(segment) - expected)
    at_least_as_large = 1
    for _ in range(TRIALS):
        rng.shuffle(values)
        at_least_as_large += abs(sum(values[:size]) - expected) >= observed
    p_value = at_least_as_large / (TRIALS + 1)
    clear = p_value <= SIGNIFICANCE
    if binary:
        result = (f"{segment_mean:.1%} vs {other_mean:.1%} "
                  f"({100 * (segment_mean - other_mean):+.1f} percentage points)")
    else:
        result = f"{segment_mean:.2f} vs {other_mean:.2f} purchases per customer"
    evidence = "clear difference" if clear else "no clear difference"
    print(f"  {measure} — {result}, {evidence} "
          f"(p={p_value:.4f}, {size:,} vs {len(other):,} customers).")
    return (segment_mean > other_mean) - (segment_mean < other_mean) if clear else 0


def main():
    rows = [row for _, row in load_customers()]
    rng = Random(42)

    print("Do households with teenagers shop differently?")
    print("We compare customers with at least one teen at home with those with none.")
    more, fewer = [], []
    for channel in PURCHASE_CHANNELS:
        name = CHANNEL_NAMES[channel]
        direction = compare(
            rows, channel, lambda row: row["TEENHOME"] > 0 if "TEENHOME" in row else None,
            name.capitalize(), rng,
        )
        if direction:
            (more if direction > 0 else fewer).append(name)
    if more or fewer:
        differences = []
        if more:
            differences.append("make more purchases " + " and ".join(more))
        if fewer:
            differences.append("make fewer purchases " + " and ".join(fewer))
        print("Yes. On average, households with teens " + " and ".join(differences) + ".")
    else:
        print("The records do not establish a difference in shopping by channel.")

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    wine_spending = [row["MNTWINES"] for row in rows if "MNTWINES" in row]
    if len(wine_spending) < 2:
        print("There are too few recorded wine spending amounts to compare buyers.")
        return
    cutoff = quantiles(wine_spending, method="inclusive")[2]
    print(f"Big wine buyers are the top quarter by recorded wine spending "
          f"({cutoff:,.2f} or more, including ties).")

    def big_wine_buyer(row):
        return row["MNTWINES"] >= cutoff if "MNTWINES" in row else None

    latest = compare(rows, RESPONSE, big_wine_buyer, "Latest recorded campaign", rng, binary=True)
    earlier = compare(
        rows, "ACCEPTEDCMPOVERALL", big_wine_buyer,
        "Accepted at least one earlier campaign", rng, binary=True,
    )
    if latest == earlier == 1:
        print("Yes. Big wine buyers responded more often in both campaign measures.")
    elif latest == 1 or earlier == 1:
        measure = "the latest campaign" if latest == 1 else "earlier campaigns"
        print(f"Big wine buyers responded more often in {measure}.")
    elif latest == -1 or earlier == -1:
        print("The clearest differences show lower response among big wine buyers.")
    else:
        print("The records do not establish higher response among big wine buyers.")

    print("\nEach comparison uses customers with both fields recorded. We check whether")
    print("shuffling group labels could produce differences this large and account for")
    print("the five comparisons. These records show associations. A randomized outreach")
    print("test can measure whether mail or calls generate enough extra sales to pay off.")


if __name__ == "__main__":
    main()
