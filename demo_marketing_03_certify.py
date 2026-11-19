"""Compare shopping habits and campaign acceptance across customer groups."""

from math import sqrt
from pathlib import Path
from statistics import quantiles

import ezr
from demo_marketing_01_remember import FEATURES


def compare_shopping(rows, teenager, positions):
    families = [row for row in rows if row[teenager] > 0]
    others = [row for row in rows if row[teenager] == 0]
    print("Do households with teenagers shop differently?")
    print(f"  Comparing {len(families):,} households with teenagers and "
          f"{len(others):,} without. Averages below are per household.")
    differences = []
    for name, label in FEATURES.items():
        at = positions[name]
        with_teens, without_teens = [
            sorted(row[at] for row in group if row[at] != "?")
            for group in (families, others)
        ]
        a, b = (ezr.mid(ezr.adds(values)) for values in (with_teens, without_teens))
        print(f"  {label}: {a:.1f} with teenagers, {b:.1f} without.")
        if not ezr.cliffs(with_teens, without_teens) and not ezr.ks(with_teens, without_teens):
            if label.endswith("spend"):
                direction = "higher" if a > b else "lower"
            else:
                direction = "more" if a > b else "fewer"
            differences.append(f"{direction} {label.lower()}")
    if differences:
        print("  Yes. The strongest evidence was for " + ", ".join(differences) + ".")
    else:
        print("  No clear differences stood out across these measures.")


def compare_campaign(rows, wine, response):
    cutoff = quantiles([row[wine] for row in rows if row[wine] != "?"], method="inclusive")[2]
    big, others = [], []
    for row in rows:
        if row[wine] != "?" and row[response] in (0, 1):
            (big if row[wine] >= cutoff else others).append(row[response])
    a, b = (ezr.mid(ezr.adds(values)) for values in (big, others))
    gap = a - b
    margin = 1.96 * sqrt(a * (1 - a) / len(big) + b * (1 - b) / len(others))

    print("\nDo big wine buyers accept campaigns more often?")
    print(f"  For the last recorded campaign, {a:.1%} of big wine buyers accepted "
          f"({sum(big):,} of {len(big):,}), compared with {b:.1%} of other buyers "
          f"({sum(others):,} of {len(others):,}).")
    print(f"  Big wine buyers are the top quarter by wine spend "
          f"({cutoff:g} or more, including ties).")
    print(f"  The gap was {100 * gap:+.1f} percentage points "
          f"(approximate 95% confidence interval: {100 * (gap - margin):+.1f} "
          f"to {100 * (gap + margin):+.1f}).")
    if gap > margin:
        print("  Yes. Big wine buyers accepted the last recorded campaign more often.")
    elif gap < -margin:
        print("  No. Big wine buyers accepted the last recorded campaign less often.")
    else:
        print("  The data do not show a clear difference in acceptance rates.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    positions = {name: at for at, name in enumerate(next(source))}
    rows = list(source)
    teenager = positions["TEENHOME"]
    compare_shopping([row for row in rows if row[teenager] != "?"], teenager, positions)
    compare_campaign(rows, positions["MNTWINES"], positions["RESPONSE+"])


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
