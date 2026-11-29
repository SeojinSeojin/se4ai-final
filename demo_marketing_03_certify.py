"""Check two customer-group differences in Sam's marketing data."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils import resample

from demo_marketing_02_guess import RESPONSE, SHOPPING


def mean_differences(group, comparison, confidence):
    """Estimate differences and uncertainty by resampling whole customer rows."""
    rng = np.random.RandomState(42)
    draws = np.array([
        resample(group, random_state=rng).mean(axis=0)
        - resample(comparison, random_state=rng).mean(axis=0)
        for _ in range(4000)
    ])
    tail = (1 - confidence) / 2
    low, high = np.quantile(draws, [tail, 1 - tail], axis=0)
    return group.mean(axis=0) - comparison.mean(axis=0), low, high


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")

    shopping = customers.dropna(subset=["TEENHOME", *SHOPPING])
    has_teen = shopping["TEENHOME"].gt(0)
    teens = shopping.loc[has_teen, SHOPPING].to_numpy()
    others = shopping.loc[~has_teen, SHOPPING].to_numpy()
    # Adjust for checking three channels together.
    difference, low, high = mean_differences(teens, others, 1 - 0.05 / len(SHOPPING))
    different = (low > 0) | (high < 0)

    print("Do households with teenagers shop differently?")
    channels = ("online", "by catalog", "in store")
    if different.any():
        findings = [
            f"{'more' if gap > 0 else 'fewer'} purchases {channel}"
            for channel, gap, clear in zip(channels, difference, different)
            if clear
        ]
        print(f"Yes. Households with teens made {' and '.join(findings)}.")
    else:
        print("The data give no clear evidence of a difference in purchase counts.")
    print(f"Compared {len(teens):,} households with teens and {len(others):,} without.")
    for i, channel in enumerate(["Online", "Catalog", "In store"]):
        print(f"  {channel}: {teens[:, i].mean():.2f} vs {others[:, i].mean():.2f} "
              f"purchases on average. Difference {difference[i]:+.2f} "
              f"(range {low[i]:+.2f} to {high[i]:+.2f}).")
    print("The ranges account for checking all three channels at once at the 95% "
          "confidence level.")

    cutoff = customers["MNTWINES"].quantile(0.75)
    campaign = customers.dropna(subset=["MNTWINES", RESPONSE])
    big_buyer = campaign["MNTWINES"].ge(cutoff)
    big = campaign.loc[big_buyer, RESPONSE].to_numpy()
    rest = campaign.loc[~big_buyer, RESPONSE].to_numpy()
    difference, low, high = mean_differences(big, rest, 0.95)

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    if low > 0:
        print("Yes. The highest-spending wine buyers said yes more often in the "
              "campaign recorded here.")
    elif high < 0:
        print("No. The highest-spending wine buyers said yes less often in the "
              "campaign recorded here.")
    else:
        print("The recorded campaign gives no clear evidence that big wine buyers "
              "said yes more often.")
    print(f"The top quarter by wine spending, including ties at the cutoff of "
          f"{cutoff:g}, responded at {big.mean():.1%} ({len(big):,} customers) "
          f"versus {rest.mean():.1%} for everyone else ({len(rest):,} customers).")
    print(f"That's a difference of {100 * difference:+.1f} percentage points "
          f"(95% confidence range {100 * low:+.1f} to {100 * high:+.1f}).")
    print("\nThese are historical comparisons. Other customer differences could "
          "explain the gaps, and future campaigns may get different results.")


if __name__ == "__main__":
    main()
