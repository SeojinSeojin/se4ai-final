"""Check shopping and campaign-response differences in customer records."""

from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import ezr
from demo_marketing_02_guess import CHANNELS, HISTORY, SIGNUP


def compare(rows, group_at, cutoff, outcome_at, margin, format_mean):
    groups = ([], [])
    for row in rows:
        group, outcome = row[group_at], row[outcome_at]
        if "?" not in (group, outcome):
            groups[group <= cutoff].append(outcome)
    if min(map(len, groups)) < 2:
        print("Too few complete records to compare these groups.")
        return None, None

    first, second = map(ezr.adds, groups)
    difference = first.mu - second.mu
    # Large-sample interval for the difference between independent means.
    error = margin * hypot(ezr.div(first) / sqrt(first.n),
                           ezr.div(second) / sqrt(second.n))
    print(f"{format_mean(first.mu)} ({first.n:,} customers) vs "
          f"{format_mean(second.mu)} ({second.n:,} customers).")
    return difference, error


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    columns = {name: at for at, name in enumerate(next(source))}
    rows = list(source)

    print("Do families with teenagers shop differently?")
    print("Households with at least one teen come first in each comparison.")
    # Adjust the three channel comparisons together to 95% confidence.
    margin = NormalDist().inv_cdf(1 - .05 / (2 * len(CHANNELS)))
    for channel, target in zip(CHANNELS, HISTORY[3:]):
        print(f"Average purchases {channel}")
        diff, error = compare(rows, columns[SIGNUP[2]], 0, columns[target],
                              margin, lambda avg: f"{avg:.2f}")
        if diff is not None:
            if abs(diff) > error:
                direction = "more" if diff > 0 else "fewer"
                print(f"Teen households averaged {abs(diff):.2f} {direction} purchases.")
            else:
                print("The records do not show a clear difference for this channel.")
            print(f"Estimated difference ranges from {diff-error:+.2f} to "
                  f"{diff+error:+.2f} purchases, allowing for the three comparisons.")

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    wine = columns["MNTWINES"]
    cutoff = quantiles([row[wine] for row in rows if row[wine] != "?"],
                       method="inclusive")[-1]
    print(f"Big wine buyers spent above {cutoff:,.2f} on wine, the top-quarter cutoff.")
    print("Last recorded campaign response, big wine buyers first")
    diff, error = compare(rows, wine, cutoff, columns["RESPONSE+"],
                          NormalDist().inv_cdf(.975), lambda avg: f"{avg:.1%}")
    if diff is not None:
        if diff > error:
            print("Yes. Big wine buyers said yes more often.")
        elif diff < -error:
            print("No. Big wine buyers said yes less often.")
        else:
            print("The records do not show a clear response advantage for big wine buyers.")
        print(f"The response gap was {100*diff:+.1f} percentage points "
              f"(95% confidence interval {100*(diff-error):+.1f} to "
              f"{100*(diff+error):+.1f}).")
    print("These comparisons describe past behavior. A campaign test would show "
          "whether targeting these buyers improves response.")


if __name__ == "__main__":
    main()
