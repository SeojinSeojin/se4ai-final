"""Compare recorded shopping and campaign response across customer groups."""

from math import sqrt
from statistics import NormalDist, quantiles

import ezr
from demo_marketing_01_remember import CHANNELS, DATA
from demo_marketing_02_guess import CHANNEL_NAMES


def compare(groups, column, critical):
    summaries = [ezr.adds(row[column] for row in group) for group in groups]
    if min(col.n for col in summaries) < 2:
        return None
    first, second = (ezr.mid(col) for col in summaries)
    margin = critical * sqrt(sum(ezr.div(col)**2 / col.n for col in summaries))
    return first, second, first - second - margin, first - second + margin


def main():
    source = ezr.csv(str(DATA))
    columns = {name: i for i, name in enumerate(next(source))}
    rows = list(source)
    teen = columns["TEENHOME"]
    families = ([row for row in rows if row[teen] != "?" and row[teen] > 0],
                [row for row in rows if row[teen] == 0])
    shopping = {"MNTTOTAL": "Total spending (as recorded)",
                "NUMDEALSPURCHASES+": "Purchases with a deal",
                **{name: f"{CHANNEL_NAMES[name]} purchases" for name in CHANNELS}}
    # Use a Bonferroni adjustment for the five shopping comparisons.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(shopping)))

    print("Do households with teenagers shop differently?")
    print(f"Comparing {len(families[0]):,} customers with teens at home "
          f"with {len(families[1]):,} without.")
    differences = 0
    for name, label in shopping.items():
        result = compare(families, columns[name], critical)
        if result is None:
            print(f"  {label} — too few records to compare.")
            continue
        first, second, low, high = result
        direction = "higher" if low > 0 else "lower" if high < 0 else "no clear difference"
        differences += direction != "no clear difference"
        print(f"  {label} — {first:,.1f} vs {second:,.1f} on average ({direction}).")
    print("Yes, the averages differ on the measures marked higher or lower."
          if differences else "The data show no clear difference on these measures.")
    print("The comparisons account for checking five measures at once.")

    print("\nDo big wine buyers respond to campaigns more?")
    wine, response = (columns[name] for name in ("MNTWINES", "RESPONSE+"))
    known_wine = [row for row in rows if row[wine] != "?"]
    if len(known_wine) < 2:
        print("Too few customers have recorded wine spending to compare.")
        return
    cutoff = quantiles([row[wine] for row in known_wine], method="inclusive")[2]
    high_buyers, others = groups = (
        [row for row in known_wine if row[wine] > cutoff and row[response] in (0, 1)],
        [row for row in known_wine if row[wine] <= cutoff and row[response] in (0, 1)],
    )
    print(f"Big wine buyers spent above the 75th percentile ({cutoff:,.2f} "
          "in recorded wine spending). Buyers at the cutoff are in the comparison group.")
    result = compare(groups, response, NormalDist().inv_cdf(0.975))
    if result is None:
        print("Too few customers with a recorded reply to compare.")
        return
    first, second, low, high = result
    print(f"  {first:.1%} of {len(high_buyers):,} big wine buyers said yes to the recorded "
          f"campaign, compared with {second:.1%} of {len(others):,} other customers.")
    if low > 0:
        print("Yes, big wine buyers responded more often in this campaign.")
    elif high < 0:
        print("Big wine buyers responded less often in this campaign.")
    else:
        print("The data do not show a clear difference in response rates.")
    print(f"  Gap: {(first - second) * 100:+.1f} percentage points "
          f"(approximate 95% confidence interval {low * 100:+.1f} to {high * 100:+.1f}).")


if __name__ == "__main__":
    main()
