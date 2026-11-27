"""Check observed shopping and campaign differences between customer groups."""

from random import Random
from statistics import mean, quantiles

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import CHANNEL_NAMES, RESPONSE


def compare(customers, group, outcome, rng):
    """Return group averages and a two-sided permutation p-value."""
    groups = {True: [], False: []}
    for row in customers:
        value = row[outcome]
        if value is not None:
            groups[group(row)].append(value)

    selected, others = groups[True], groups[False]
    if len(selected) < 2 or len(others) < 2:
        return None

    first, second = mean(selected), mean(others)
    pooled = selected + others
    size = len(selected)
    # With fixed group sizes and total, the group sum determines the mean gap.
    expected = sum(pooled) * size / len(pooled)
    observed = abs(sum(selected) - expected)
    repeats = 4_999
    as_extreme = 0
    for _ in range(repeats):
        rng.shuffle(pooled)
        as_extreme += abs(sum(pooled[:size]) - expected) >= observed
    return first, second, size, len(others), (as_extreme + 1) / (repeats + 1)


def main():
    customers = list(read_customers())
    rng = Random(42)

    print("Do families with teenagers really shop differently?")
    known_teens = [row for row in customers if row["TEENHOME"] is not None]
    measures = {
        "purchases": "Total purchases",
        **{key: f"{label} purchases" for key, label in CHANNEL_NAMES.items()},
        "MNTTOTAL": "Recorded product spending",
    }
    differences = []
    for key, label in measures.items():
        result = compare(known_teens, lambda row: row["TEENHOME"] > 0, key, rng)
        if result is None:
            print(f"- {label}: too few records to compare.")
            continue
        teens, others, n_teens, n_others, p = result
        reliable = p < 0.05 / len(measures)
        if reliable:
            differences.append(label.lower())
        evidence = "clear difference" if reliable else "no clear difference"
        print(f"- {label}: {teens:,.1f} with teens vs {others:,.1f} without "
              f"(averages for {n_teens:,} vs {n_others:,} customers, {evidence}).")
    if differences:
        print(f"Yes. The clearest differences are in {', '.join(differences)}.")
    else:
        print("The available records do not show a clear shopping difference.")
    print("The checks account for comparing five shopping measures.")

    print("\nDo our big wine buyers really respond to campaigns more?")
    known_wine = [row for row in customers if row["MNTWINES"] is not None]
    if len(known_wine) < 2:
        print("Too few customers have recorded wine spending to define the groups.")
        return
    cutoff = quantiles([row["MNTWINES"] for row in known_wine], method="inclusive")[2]
    result = compare(known_wine, lambda row: row["MNTWINES"] >= cutoff, RESPONSE, rng)
    if result is None:
        print("Too few customers have recorded campaign responses to compare the groups.")
        return
    big, others, n_big, n_others, p = result
    if p >= 0.05:
        answer = "There is no clear evidence that big wine buyers respond more often."
    elif big > others:
        answer = "Yes, big wine buyers responded more often in the recorded campaign."
    else:
        answer = "Big wine buyers responded less often in the recorded campaign."
    print(answer)
    print(f"Big buyers spent at least {cutoff:g} on wine, the upper-quarter cutoff.")
    print(f"Response was {big:.1%} among big wine buyers ({n_big:,} customers) and "
          f"{others:.1%} among other buyers with known wine spending ({n_others:,} customers), "
          f"a gap of {abs(big - others) * 100:.1f} percentage points.")
    print("These comparisons describe past behavior. A randomized outreach test would "
          "show whether targeting either group changes results.")


if __name__ == "__main__":
    main()
