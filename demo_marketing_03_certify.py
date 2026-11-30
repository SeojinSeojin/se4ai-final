"""Compare recorded shopping and campaign outcomes for two customer groups."""

import numpy as np
from scipy.stats import bootstrap

from demo_marketing_01_remember import CHANNELS, load_customers


def compare(values, group, confidence=0.95):
    first = values[group].dropna().to_numpy()
    rest = values[~group].dropna().to_numpy()

    def difference(a, b, axis):
        return np.mean(a, axis=axis) - np.mean(b, axis=axis)

    interval = bootstrap(
        (first, rest), difference, confidence_level=confidence,
        method="basic", n_resamples=9999, batch=256, random_state=42,
    ).confidence_interval
    return first.mean(), rest.mean(), interval, len(first), len(rest)


def main():
    customers = load_customers()
    households = customers.dropna(subset=["TEENHOME"])
    teens = households["TEENHOME"].gt(0)
    print("Do households with teenagers shop differently?")
    print("  Average recorded purchases per customer, with teens versus without:")
    clear = []
    for channel, label in zip(CHANNELS, ["online", "by catalog", "in store"]):
        # Keep the chance of a false finding across all three comparisons at about 5%.
        first, rest, interval, n_first, n_rest = compare(
            households[channel], teens, confidence=1 - 0.05 / len(CHANNELS)
        )
        print(f"  {label.capitalize()} — {first:.1f} vs {rest:.1f} "
              f"({n_first:,} vs {n_rest:,} customers). "
              f"Estimated gap {first - rest:+.1f} "
              f"(range {interval.low:+.2f} to {interval.high:+.2f}).")
        if interval.low > 0 or interval.high < 0:
            direction = "more" if interval.low > 0 else "fewer"
            clear.append(f"{direction} purchases {label}")
    if clear:
        print("  Yes. Households with teens averaged " + ", ".join(clear) + ".")
    else:
        print("  The recorded counts show no clear difference by shopping channel.")
    print("  The ranges give about 95% confidence across all three shopping channels.")

    spenders = customers.dropna(subset=["MNTWINES"])
    cutoff = spenders["MNTWINES"].quantile(0.75)
    first, rest, interval, n_first, n_rest = compare(
        spenders["RESPONSE"], spenders["MNTWINES"].ge(cutoff)
    )
    print("\nDo our big wine buyers respond more often?")
    print(f"  Big wine buyers spent at least {cutoff:g} on wine, the cutoff for the top quarter.")
    print(f"  {first:.1%} said yes, versus {rest:.1%} of other buyers "
          f"({n_first:,} vs {n_rest:,} customers with a recorded response).")
    print(f"  The gap was {100 * (first - rest):+.1f} percentage points "
          f"(95% range {100 * interval.low:+.1f} to {100 * interval.high:+.1f}).")
    if interval.low > 0:
        print("  Yes. Big wine buyers said yes more often in the recorded campaign.")
    elif interval.high < 0:
        print("  Big wine buyers said yes less often in the recorded campaign.")
    else:
        print("  The campaign records give no clear evidence of a higher response rate.")
    print("  These comparisons show past behavior. A small randomized outreach test "
          "can measure how many extra sales mail or calls generate.")


if __name__ == "__main__":
    main()
