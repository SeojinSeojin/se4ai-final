"""Compare recorded shopping habits and campaign response for Sam."""

from math import sqrt
from statistics import NormalDist, mean, quantiles, variance

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import PURCHASES


SHOPPING = (
    ("All purchases", "purchases"),
    ("In-store purchases", PURCHASES[0]),
    ("Online purchases", PURCHASES[1]),
    ("Catalog purchases", PURCHASES[2]),
    ("Purchases made with a deal", "NUMDEALSPURCHASES"),
)


def compare(customers, group, in_group, outcome, confidence):
    """Return group means and an approximate interval for their difference."""
    selected, others = [], []
    for row in customers:
        if row[group] is not None and row[outcome] is not None:
            values = selected if in_group(row[group]) else others
            values.append(row[outcome])

    first, second = mean(selected), mean(others)
    error = sqrt(variance(selected) / len(selected) + variance(others) / len(others))
    margin = NormalDist().inv_cdf((1 + confidence) / 2) * error
    difference = first - second
    return first, second, difference - margin, difference + margin, len(selected), len(others)


def main():
    customers = list(read_customers())
    print("Do households with teenagers shop differently?")
    differences = []
    # Five 99% intervals give at least 95% simultaneous coverage by Bonferroni.
    for label, outcome in SHOPPING:
        teens, no_teens, low, high, n_teens, n_no_teens = compare(
            customers, "TEENHOME", lambda count: count > 0, outcome, 0.99
        )
        if low > 0 or high < 0:
            differences.append(label.lower())
        print(f"  {label}: {teens:.2f} with teens (n={n_teens:,}), "
              f"{no_teens:.2f} without (n={n_no_teens:,}). "
              f"Difference range {low:+.2f} to {high:+.2f}.")
    if differences:
        print(f"  Yes. The data show differences in {', '.join(differences)}.")
    else:
        print("  The data do not show a clear difference in these shopping measures.")
    print("  These are average counts per customer. The five ranges account for")
    print("  checking several shopping measures together.")

    cutoff = quantiles(
        [row["MNTWINES"] for row in customers if row["MNTWINES"] is not None],
        method="inclusive",
    )[2]
    wine, rest, low, high, n_wine, n_rest = compare(
        customers, "MNTWINES", lambda spend: spend >= cutoff, "RESPONSE", 0.95
    )
    print("\nDo big wine buyers respond more often?")
    if low > 0:
        print("  Yes. Big wine buyers said yes more often in the recorded campaign.")
    elif high < 0:
        print("  No. Big wine buyers said yes less often in the recorded campaign.")
    else:
        print("  The data do not establish a clear difference in response rates.")
    print(f"  The top quarter by wine spend starts at {cutoff:g}, including ties.")
    print(f"  Response was {wine:.1%} among these {n_wine:,} customers "
          f"and {rest:.1%} among the other {n_rest:,}.")
    print(f"  The gap was {(wine - rest) * 100:+.1f} percentage points "
          f"(95% range {low * 100:+.1f} to {high * 100:+.1f}).")
    print("\nThese comparisons use records with known values for each measure.")
    print("They describe past behavior. Test response in a small mailing before")
    print("committing more of the outreach budget.")


if __name__ == "__main__":
    main()
