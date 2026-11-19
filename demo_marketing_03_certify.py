"""Check whether two customer groups behave differently."""

import numpy as np
import pandas as pd
from scipy.stats import bootstrap
from sklearn.linear_model import LinearRegression

from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import RESPONSE


def compare(customers, group, outcomes, confidence):
    """Estimate group averages and bootstrap intervals for their differences."""
    members = customers.loc[group, outcomes].to_numpy()
    others = customers.loc[~group, outcomes].to_numpy()
    indicator = np.repeat([0, 1], [len(others), len(members)]).reshape(-1, 1)
    model = LinearRegression().fit(indicator, np.vstack([others, members]))
    intervals = bootstrap(
        (members, others),
        lambda a, b, axis: a.mean(axis=axis) - b.mean(axis=axis),
        axis=0, confidence_level=confidence, method="percentile",
        n_resamples=9999, batch=256, random_state=42,
    ).confidence_interval
    return model.predict([[1], [0]]), intervals


def main():
    customers = pd.read_csv(DATA, na_values="?")

    shopping = customers.dropna(subset=["TEENHOME", *CHANNELS])
    teens = shopping["TEENHOME"].gt(0)
    (with_teens, without_teens), bounds = compare(
        shopping, teens, CHANNELS, 1 - 0.05 / len(CHANNELS)
    )
    print("Do households with teenagers shop differently?")
    different = (bounds.low > 0) | (bounds.high < 0)
    print("Yes, purchase counts differ in at least one channel."
          if different.any() else "The data show no clear difference by channel.")
    print(f"Comparing {teens.sum():,} households with teens with "
          f"{(~teens).sum():,} without teens.")
    for i, label in enumerate(["Online", "Catalog", "In store"]):
        print(f"  {label}: {with_teens[i]:.1f} vs {without_teens[i]:.1f} "
              f"purchases per household (gap {with_teens[i] - without_teens[i]:+.1f}, "
              f"uncertainty range {bounds.low[i]:+.2f} to {bounds.high[i]:+.2f}).")
    for i, label in enumerate(["online", "by catalog", "in store"]):
        if different[i]:
            direction = "more" if bounds.low[i] > 0 else "less"
            print(f"Households with teenagers bought {direction} often {label}.")
        else:
            print(f"The difference {label} is unclear.")
    print("The uncertainty ranges account for checking three channels at once.")

    cutoff = customers["MNTWINES"].quantile(0.75)
    campaign = customers.dropna(subset=["MNTWINES", RESPONSE])
    big_buyers = campaign["MNTWINES"].ge(cutoff)
    (big, rest), bounds = compare(campaign, big_buyers, [RESPONSE], 0.95)
    print("\nDo our big wine buyers respond more often?")
    if bounds.low[0] > 0:
        print("Yes, big wine buyers responded more often to the recorded campaign.")
    elif bounds.high[0] < 0:
        print("No, big wine buyers responded less often to the recorded campaign.")
    else:
        print("The data don't clearly show that big wine buyers responded more often.")
    print(f"Big wine buyers spent at least {cutoff:.2f} on wine "
          f"(roughly the top quarter).")
    print(f"  {big[0]:.1%} of {big_buyers.sum():,} big wine buyers responded "
          f"vs {rest[0]:.1%} of the other {(~big_buyers).sum():,} customers.")
    print(f"  Gap: {(big[0] - rest[0]) * 100:+.1f} percentage points "
          f"(95% uncertainty range {bounds.low[0] * 100:+.1f} "
          f"to {bounds.high[0] * 100:+.1f}).")
    print("\nThese are comparisons of past behavior. Other customer differences "
          "may help explain the gaps.")


if __name__ == "__main__":
    main()
