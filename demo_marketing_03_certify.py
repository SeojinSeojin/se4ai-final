"""Check two customer claims against recorded shopping and campaign behavior."""

import numpy as np
from sklearn.utils import resample

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CHANNELS


def compare(data, in_group, outcomes, tail):
    groups = [data.loc[in_group.eq(member), outcomes].to_numpy()
              for member in (True, False)]
    means = [group.mean(axis=0) for group in groups]
    rng = np.random.RandomState(42)
    # Resample whole customer rows within each group to retain channel correlations.
    differences = [
        resample(groups[0], random_state=rng).mean(axis=0)
        - resample(groups[1], random_state=rng).mean(axis=0)
        for _ in range(5000)
    ]
    lower, upper = np.quantile(differences, [tail, 1 - tail], axis=0)
    return [len(group) for group in groups], zip(*means, lower, upper)


def main():
    customers = load_customers()
    # Bonferroni adjustment for the three channels and one response comparison.
    tail = 0.05 / (2 * (len(CHANNELS) + 1))

    shopping = customers.dropna(subset=["TEENHOME", *CHANNELS])
    (with_teens, without_teens), comparisons = compare(
        shopping, shopping["TEENHOME"].gt(0), list(CHANNELS), tail
    )
    print("Do households with teenagers shop differently?")
    print(f"Average recorded purchases per customer for {with_teens:,} customers "
          f"with teens at home and {without_teens:,} without:")
    for channel, (with_mean, without_mean, low, high) in zip(CHANNELS.values(), comparisons):
        if low > 0:
            finding = "households with teens bought more often"
        elif high < 0:
            finding = "households with teens bought less often"
        else:
            finding = "the data leaves the direction uncertain"
        print(f"  {channel}: {with_mean:.2f} vs {without_mean:.2f}. "
              f"Difference {with_mean - without_mean:+.2f} purchases "
              f"(range {low:+.2f} to {high:+.2f}); {finding}.")

    wine = customers.dropna(subset=["MNTWINES"])
    cutoff = wine["MNTWINES"].quantile(0.75)
    wine = wine.dropna(subset=["RESPONSE+"])
    (big, others), comparisons = compare(
        wine, wine["MNTWINES"].ge(cutoff), ["RESPONSE+"], tail
    )
    big_rate, other_rate, low, high = next(comparisons)
    print("\nDo big wine buyers respond more often?")
    if low > 0:
        print("Yes, they accepted the last recorded offer more often.")
    elif high < 0:
        print("They accepted the last recorded offer less often.")
    else:
        print("The data leaves the direction of the difference uncertain.")
    print(f"  Among customers in roughly the top quarter of wine spending "
          f"({cutoff:,.0f} or more), {big_rate:.1%} of {big:,} accepted, "
          f"versus {other_rate:.1%} of the other {others:,}.")
    print(f"  Difference {(big_rate - other_rate) * 100:+.1f} percentage points "
          f"(range {low * 100:+.1f} to {high * 100:+.1f}).")
    print("\nThe ranges account for sampling uncertainty across all four comparisons "
          "using a 95% overall confidence level. These are historical associations. "
          "To measure how many extra sales outreach generates, compare a randomly "
          "contacted group with a group that receives no outreach.")


if __name__ == "__main__":
    main()
