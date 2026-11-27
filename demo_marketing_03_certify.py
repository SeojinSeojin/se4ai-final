"""Compare observed shopping and campaign outcomes between customer groups."""

from math import sqrt
from statistics import NormalDist, mean, quantiles, variance

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_02_guess import RESPONSE


def compare(pairs, critical):
    """Return group means, counts and a large-sample interval for their difference."""
    group = [value for member, value in pairs if member and value is not None]
    rest = [value for member, value in pairs if not member and value is not None]
    if min(len(group), len(rest)) < 30:
        return None
    first, second = mean(group), mean(rest)
    margin = critical * sqrt(variance(group) / len(group) + variance(rest) / len(rest))
    return first, second, len(group), len(rest), first - second - margin, first - second + margin


def compare_shopping(customers):
    print("Do households with teenagers shop differently?")
    measures = tuple(zip(("Online purchases", "Catalog purchases", "Store purchases"), CHANNELS))
    measures += (("Total spend", "MNTTOTAL"),)
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(measures)))
    differences = []
    for label, field in measures:
        result = compare([
            (row["TEENHOME"] > 0, row[field])
            for row in customers if row["TEENHOME"] is not None
        ], critical)
        if result is None:
            print(f"  {label}: too few records to compare.")
            continue
        first, second, n_first, n_second, low, high = result
        print(f"  {label}: {first:.2f} with teens ({n_first:,} households), "
              f"{second:.2f} without ({n_second:,}). "
              f"Estimated gap {low:+.2f} to {high:+.2f}.")
        if low > 0 or high < 0:
            differences.append(f"{'higher' if low > 0 else 'lower'} {label.lower()}")
    if differences:
        print("Yes. Households with teens had " + ", ".join(differences) + " on average.")
    else:
        print("The available comparisons do not establish a difference.")
    print("The ranges allow for checking four measures at once (95% confidence overall).")


def compare_response(customers):
    print("\nDo big wine buyers respond to campaigns more often?")
    buyers = [row for row in customers if row["MNTWINES"] is not None]
    if len(buyers) < 2:
        print("There are too few wine spending records to compare.")
        return
    cutoff = quantiles([row["MNTWINES"] for row in buyers], method="inclusive")[2]
    result = compare([
        (row["MNTWINES"] >= cutoff, row[RESPONSE])
        for row in buyers if row[RESPONSE] in (0, 1)
    ], NormalDist().inv_cdf(0.975))
    print(f"Big wine buyers are customers at or above the 75th percentile of wine spend "
          f"({cutoff:g} in recorded spending units, including ties).")
    if result is None:
        print("There are too few known responses to compare.")
        return
    first, second, n_first, n_second, low, high = result
    print(f"Recorded response rate: {first:.1%} among big wine buyers ({n_first:,} customers) "
          f"and {second:.1%} among other buyers ({n_second:,}).")
    print(f"The estimated gap is {(first - second) * 100:+.1f} percentage points "
          f"(95% confidence range {low * 100:+.1f} to {high * 100:+.1f}).")
    if low > 0:
        print("Yes. Big wine buyers responded more often in the recorded campaign.")
    elif high < 0:
        print("No. Big wine buyers responded less often in the recorded campaign.")
    else:
        print("The recorded responses do not establish a higher response rate for big wine buyers.")


if __name__ == "__main__":
    customers = [row for _, row in load_customers()]
    compare_shopping(customers)
    compare_response(customers)
    print("\nThese comparisons describe past behavior. They do not measure the extra sales "
          "or responses that mail or phone outreach would generate.")
