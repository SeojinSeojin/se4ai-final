"""Check two customer group comparisons against the marketing records."""

import numpy as np
import pandas as pd
from sklearn.utils import resample

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, SPEND


def compare(customers, group, outcomes, tail):
    """Return group sizes, means and bootstrap intervals for their differences."""
    first = customers.loc[group, outcomes].to_numpy()
    rest = customers.loc[~group, outcomes].to_numpy()
    rng = np.random.RandomState(42)
    differences = [
        resample(first, random_state=rng).mean(axis=0)
        - resample(rest, random_state=rng).mean(axis=0)
        for _ in range(4000)
    ]
    low, high = np.quantile(differences, [tail, 1 - tail], axis=0)
    return len(first), len(rest), zip(first.mean(axis=0), rest.mean(axis=0), low, high)


def main():
    customers = pd.read_csv(DATA, na_values="?")
    shopping = CHANNELS + [SPEND]
    families = customers.dropna(subset=["TEENHOME", *shopping])
    n_teens, n_others, results = compare(
        families, families["TEENHOME"].gt(0), shopping, 0.025 / len(shopping)
    )
    results = list(results)
    different = any(low > 0 or high < 0 for _, _, low, high in results)

    print("Do households with teenagers shop differently?")
    if different:
        print("Yes. The records show differences in how these households shop.")
    else:
        print("The records do not show a clear difference on these shopping measures.")
    print(f"  Compared {n_teens:,} customers with teens at home and "
          f"{n_others:,} without.")
    for label, (teens, others, low, high) in zip(
        ["Online purchases", "Catalog purchases", "In-store purchases", "Total spending"],
        results,
    ):
        print(f"  {label}: {teens:,.1f} vs {others:,.1f} on average "
              f"(difference {teens - others:+,.1f}, uncertainty range "
              f"{low:+,.1f} to {high:+,.1f}).")
    print("  The ranges account for checking four shopping measures at once.")

    wine = "MNTWINES"
    cutoff = customers[wine].quantile(0.75)
    outreach = customers.dropna(subset=[wine, RESPONSE])
    n_big, n_rest, results = compare(outreach, outreach[wine].ge(cutoff), [RESPONSE], 0.025)
    (big, rest, low, high), = results

    print("\nDo big wine buyers accept the recorded campaign more often?")
    if low > 0:
        print("Yes. High wine spenders accepted this campaign more often.")
    elif high < 0:
        print("They accepted this campaign less often.")
    else:
        print("The records do not show a clear advantage for high wine spenders.")
    print(f"  Big wine buyers spent at least {cutoff:,.1f} on wine, "
          "the cutoff for the top quarter, including ties.")
    print(f"  {big:.1%} of {n_big:,} big wine buyers accepted, compared with "
          f"{rest:.1%} of {n_rest:,} other customers.")
    print(f"  Difference: {100 * (big - rest):+.1f} percentage points "
          f"(uncertainty range {100 * low:+.1f} to {100 * high:+.1f}).")
    print("  The ranges use 95% confidence. These comparisons describe past behavior. "
          "A randomized outreach test would measure whether contacting these customers "
          "generates extra sales.")


if __name__ == "__main__":
    main()
