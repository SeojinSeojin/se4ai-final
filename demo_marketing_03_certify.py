"""Compare historical shopping and campaign response for Sam."""
import numpy as np
import pandas as pd
from sklearn.utils import resample

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE


def compare(customers, group, outcomes):
    """Estimate mean gaps by resampling whole customers within each group."""
    members = customers.loc[group, outcomes].to_numpy()
    others = customers.loc[~group, outcomes].to_numpy()
    random = np.random.RandomState(42)
    gaps = [
        resample(members, random_state=random).mean(axis=0)
        - resample(others, random_state=random).mean(axis=0)
        for _ in range(5000)
    ]
    tail = 2.5 / len(outcomes)
    intervals = np.percentile(gaps, [tail, 100 - tail], axis=0).T
    return members.mean(axis=0), others.mean(axis=0), intervals


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    shopping_fields = CHANNELS + ["NUMDEALSPURCHASES+", "MNTTOTAL"]
    shopping = customers.dropna(subset=["TEENHOME", *shopping_fields])
    teens = shopping["TEENHOME"].gt(0)
    with_teens, without_teens, intervals = compare(shopping, teens, shopping_fields)

    print("Do households with teenagers shop differently?")
    print(f"  Compared {teens.sum():,} households with teenagers and "
          f"{(~teens).sum():,} without, using records with all five shopping measures.")
    print("  Average per customer, with teenagers vs. without. "
          "The ranges give roughly 95% confidence across the five comparisons together.")
    supported = []
    for name, first, second, (low, high) in zip(
        ["Online purchases", "Catalog purchases", "Store purchases",
         "Purchases with a deal", "Recorded spending (in the file's units)"],
        with_teens, without_teens, intervals,
    ):
        print(f"  {name} — {first:,.1f} vs. {second:,.1f} "
              f"(difference {first - second:+,.1f}, range {low:+,.1f} to {high:+,.1f}).")

        if low > 0 or high < 0:
            supported.append(name.lower().split(" (")[0])
    if supported:
        print(f"  Yes. The clearest differences were in {', '.join(supported)}.")
    else:
        print("  The data give no clear evidence of a difference on these measures.")

    wine = customers.dropna(subset=["MNTWINES"])
    cutoff = wine["MNTWINES"].quantile(0.75)
    response = wine.dropna(subset=[RESPONSE])
    big_buyers = response["MNTWINES"].ge(cutoff)
    (big_rate,), (other_rate,), ((low, high),) = compare(response, big_buyers, [RESPONSE])

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    print(f"  Big wine buyers are the top quarter by recorded wine spending "
          f"(at least {cutoff:g} in the file's units, including ties).")
    print(f"  In the recorded campaign, {big_rate:.1%} of big wine buyers "
          f"(n={big_buyers.sum():,}) responded, versus {other_rate:.1%} of other customers "
          f"(n={(~big_buyers).sum():,}).")
    print(f"  The gap was {(big_rate - other_rate) * 100:+.1f} percentage points "
          f"(95% confidence range {low * 100:+.1f} to {high * 100:+.1f}).")
    if low > 0:
        print("  Yes. Big wine buyers were more likely to respond to this campaign.")
    elif high < 0:
        print("  Big wine buyers were less likely to respond to this campaign.")
    else:
        print("  The data give no clear evidence of a difference in response rates.")
    print("  Test the mailing or call list against a randomly selected group who receive "
          "no outreach to see how many extra sales the contact generates.")


if __name__ == "__main__":
    main()
