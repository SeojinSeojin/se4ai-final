"""Find the closest recorded comparisons for two customer groups."""

from statistics import median

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_04_flow import RESPONSE

PROFILE = {
    "AGE": "Age in years",
    "INCOME": "Recorded income",
    "CUSTOMER_DAYS+": "Days since enrollment",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teens at home",
}


def compare(title, definition, groups):
    print(f"\n{title}")
    print(definition)
    first, second = groups
    print(f"Usable records in the two groups, respectively — {len(first):,} and {len(second):,}.")
    if not first or not second:
        print("There are too few usable records to make a comparison.")
        return

    table = ezr.Tbl([
        ["CsvRowX", *(name.rstrip("+") for name in PROFILE), "GroupX"],
        *first, *second,
    ])

    def distance(left, right):
        return ezr.xdist(table, left, right)

    pairs = [(left, min(second, key=lambda right: distance(left, right))) for left in first]
    left, right = min(pairs, key=lambda pair: distance(*pair))
    print(f"Closest pair in the file — CSV rows {left[0]} and {right[0]} (header is row 1).")
    print(f"  Recorded results — {left[-1]} and {right[-1]}.")
    changes = [
        f"{label} {left[i]:,g} vs {right[i]:,g}"
        for i, label in enumerate(PROFILE.values(), 1) if left[i] != right[i]
    ]
    if changes:
        print("  Profile differences — " + ", ".join(changes) + ".")
    else:
        print("  All five profile details match exactly.")
    print("Across the first group, median absolute gaps to each customer's closest match")
    print("  " + ", ".join(
        f"{label.lower()} {median(abs(a[i] - b[i]) for a, b in pairs):,g}"
        for i, label in enumerate(PROFILE.values(), 1)
    ) + ".")


def main():
    source = ezr.csv(str(DATA))
    positions = {name: i for i, name in enumerate(next(source))}
    lapsed = ([], [])
    discounts = ([], [])
    for line, row in enumerate(source, 2):
        profile = [row[positions[name]] for name in PROFILE]
        if "?" in profile:
            continue
        customer = [line, *profile]
        days, reply = (row[positions[name]] for name in ("RECENCY", RESPONSE))
        if days != "?" and days > 60 and reply in (0, 1):
            answer = "accepted" if reply else "passed"
            lapsed[reply].append([*customer, f"{answer} after {days} days since purchase"])

        deals, *channels = [row[positions[name]] for name in ("NUMDEALSPURCHASES+", *CHANNELS)]
        if "?" in (deals, *channels):
            continue
        total = sum(channels)
        if total > 0 and 0 <= deals <= total and 2 * deals != total:
            discounts[int(2 * deals < total)].append(
                [*customer, f"{deals} of {total} recorded purchases on a deal"]
            )

    print("We match on age, income, time since enrollment and children and teens at home.")
    print("Each customer in the first group is compared with their closest match in the second.")
    compare(
        "What differs between lapsed customers who passed and those who responded?",
        "Both groups last bought more than 60 days ago. Response means accepting the recorded campaign.",
        lapsed,
    )
    compare(
        "What differs between customers who mostly buy on deals and those who mostly pay full price?",
        "Mostly means more than half of purchases. Purchases without a recorded deal count as full price.",
        discounts,
    )
    print("\nThese comparisons describe past behavior. They cannot establish what would change a customer's behavior.")


if __name__ == "__main__":
    main()
