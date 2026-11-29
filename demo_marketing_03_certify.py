"""Check two customer-group differences and quantify their uncertainty."""

import numpy as np
import pandas as pd
from sklearn.utils import resample

from demo_marketing_01_remember import CATALOG, DATA, DEALS, RESPONSE, STORE, WEB


def compare(first, second, labels, rates=False):
    """Bootstrap differences by resampling customers within each group."""
    first, second = first.to_numpy(), second.to_numpy()
    rng = np.random.RandomState(42)
    gaps = np.array([
        resample(first, random_state=rng).mean(axis=0)
        - resample(second, random_state=rng).mean(axis=0)
        for _ in range(5000)
    ])
    # Bonferroni intervals cover all measures in this comparison together.
    tail = 0.025 / len(labels)
    lower, upper = np.quantile(gaps, [tail, 1 - tail], axis=0)
    print(f"  Customers compared: {len(first):,} vs {len(second):,}.")
    for label, a, b, low, high in zip(
        labels, first.mean(axis=0), second.mean(axis=0), lower, upper
    ):
        if rates:
            values = f"{a:.1%} vs {b:.1%}"
            interval = f"{low * 100:+.1f} to {high * 100:+.1f} percentage points"
        else:
            values = f"{a:.2f} vs {b:.2f} per customer"
            interval = f"{low:+.2f} to {high:+.2f} purchases"
        print(f"  {label}: {values} (estimated gap range {interval}).")
    return lower > 0, upper < 0


def main():
    customers = pd.read_csv(DATA, na_values="?")

    print("Do families with teenagers shop differently?")
    channels = [WEB, CATALOG, STORE, DEALS]
    families = customers.dropna(subset=["KIDHOME", "TEENHOME", *channels])
    teens = families["TEENHOME"].gt(0)
    more, less = compare(
        families.loc[teens, channels],
        families.loc[~teens & families["KIDHOME"].gt(0), channels],
        ["Online", "By catalog", "In store", "With deals"],
    )
    answer = "Yes, shopping patterns differed." if (more | less).any() else (
        "The data do not show a clear shopping difference."
    )
    print(f"  {answer} The comparison is with families who have younger children and no teens.")
    print("  Deal purchases can also count toward the other three measures.")

    print("\nDo big wine buyers respond to campaigns more often?")
    wine = "MNTWINES"
    cutoff = customers[wine].quantile(0.75)
    earlier = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
    campaign = customers.dropna(subset=[wine, RESPONSE, *earlier]).copy()
    campaign["Earlier offer"] = campaign[earlier].eq(1).any(axis=1)
    big = campaign[wine].ge(cutoff)
    outcomes = [RESPONSE, "Earlier offer"]
    print(f"  Big wine buyers are roughly the top quarter by recorded wine spend ({cutoff:g} or more).")
    more, _ = compare(
        campaign.loc[big, outcomes].astype(float),
        campaign.loc[~big, outcomes].astype(float),
        ["Latest offer accepted", "At least one of five earlier offers accepted"],
        rates=True,
    )
    if more.all():
        print("  Yes. Big wine buyers accepted the latest offer and earlier offers more often.")
    elif more.any():
        print("  The higher response rate is clear for only one of the two measures.")
    else:
        print("  The data do not establish a higher response rate for big wine buyers.")
    print("  Test this group in a small outreach trial with a randomly selected group held back.")
    print("  That will help estimate how many extra responses the mail or calls generate.")

    print("\nThe gap ranges account for sampling uncertainty at 95% within each question.")
    print("These comparisons describe past behavior. Household makeup, wine spending, and offer timing may be related to other customer differences.")


if __name__ == "__main__":
    main()
