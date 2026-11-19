"""Compare customers with the closest examples of the behavior Sam wants."""

from statistics import median

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, find_neighbors

DEALS = "NUMDEALSPURCHASES+"
RECENCY = "RECENCY"


def match_customers(group, comparison, features):
    if not group or not comparison:
        print("There are too few records to match these groups.")
        return []

    # Use the same matching fields for every pair.
    complete = [row for row in comparison if all(name in row for name in features)]
    if not complete:
        print("No comparison customers have all the matching details.")
        return []

    nearest = find_neighbors(complete, features, neighbors=1)
    pairs = [(row, nearest(row)[0]) for row in group
             if all(name in row for name in features)]
    print(f"Matched {len(pairs):,} of {len(group):,} customers to their closest "
          f"match among {len(complete):,} eligible comparison customers.")
    return pairs


def main():
    customers = list(load_customers())
    records = {id(row): record for record, row in customers}
    rows = [row for _, row in customers]
    print("Matches use household details, shopping history, time as a customer, "
          "and earlier offer acceptances. A comparison customer can match more than once.")
    print("Record numbers start at 1 below the CSV header.")

    print("\nWhat separates customers who have gone over 60 days without buying?")
    lapsed = [row for row in rows if row.get(RECENCY, 0) > 60]
    pairs = match_customers(
        [row for row in lapsed if row.get(RESPONSE) == 0],
        [row for row in lapsed if row.get(RESPONSE) == 1],
        OUTREACH,
    )
    if pairs:
        def days_gap(pair):
            row, match = pair
            return abs(row[RECENCY] - match[RECENCY])

        row, match = min(pairs, key=days_gap)
        print(f"The closest gap in days since shopping among the matched pairs was "
              f"{days_gap((row, match)):g} days. Record {records[id(row)]} "
              f"had gone {row[RECENCY]:g} days and did not respond. Its match, record "
              f"{records[id(match)]}, had gone {match[RECENCY]:g} days and responded.")
        print(f"They had made {row['orders']:g} and {match['orders']:g} recorded "
              f"purchases, respectively. Across all matched pairs, the median gap "
              f"in days since shopping was {median(map(days_gap, pairs)):g} days.")

    print("\nHow close are mostly-discount shoppers to mostly-full-price shoppers?")
    shares = {id(row): row[DEALS] / row["orders"] for row in rows
              if row.get("orders", 0) > 0 and 0 <= row.get(DEALS, -1) <= row["orders"]}
    print("Mostly means more than half of recorded purchases. "
          "We count purchases without a recorded deal as full price and leave out ties.")
    pairs = match_customers(
        [row for row in rows if shares.get(id(row), .5) > .5],
        [row for row in rows if shares.get(id(row), .5) < .5],
        OUTREACH,
    )
    if pairs:
        def share_gap(pair):
            row, match = pair
            return shares[id(row)] - shares[id(match)]

        row, match = min(pairs, key=share_gap)
        print(f"The smallest gap in deal share among the matched pairs was "
              f"{100 * share_gap((row, match)):.1f} percentage points. "
              f"Record {records[id(row)]} bought {row[DEALS]:g} of {row['orders']:g} "
              f"times on a deal. Its match, record {records[id(match)]}, bought "
              f"{match[DEALS]:g} of {match['orders']:g} times on a deal.")
        print(f"The median gap across matched pairs was "
              f"{100 * median(map(share_gap, pairs)):.1f} percentage points.")

    print("\nThese comparisons describe past behavior. "
          "The effect of a call, mailing, or price change would require a test.")


if __name__ == "__main__":
    main()
