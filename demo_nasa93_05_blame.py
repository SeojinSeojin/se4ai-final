"""Compare NASA93 projects on effort and defects per thousand lines."""

from collections import Counter
from pathlib import Path
from statistics import median, quantiles

import ezr
from demo_nasa93_01_remember import DRIVERS, RATINGS


DRIVER_LABELS = {
    **DRIVERS,
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "runtime constraints",
    "stor": "memory constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "schedule rating",
}
RATING_LABELS = {
    **RATINGS, "vl": "very low", "l": "low", "vh": "very high", "xh": "extra high",
}


def show_ratings(table, groups):
    differences = []
    for col in table.x:
        counts = [Counter(row[col.at] for _, row in group if row[col.at] != "?")
                  for group in groups]
        first, second = counts
        n_first, n_second = map(Counter.total, counts)
        if not n_second:
            continue
        for rating, count in first.items():
            if count < 5:
                continue
            a, b = count / n_first, second[rating] / n_second
            if a > b:
                label = f"{RATING_LABELS.get(rating, rating)} {DRIVER_LABELS[col.txt]}"
                differences.append((a - b, label, a, b, count, n_first,
                                    second[rating], n_second))

    if differences:
        print("  Ratings most overrepresented in the first group")
        for _, label, a, b, count, n_first, other, n_second in sorted(
            differences, key=lambda item: (-item[0], item[1])
        )[:5]:
            print(f"    {label.capitalize()} — {a:.0%} ({count}/{n_first}) vs. "
                  f"{b:.0%} ({other}/{n_second})")
    else:
        print("  No rating was more common and recorded for at least five projects "
              "in the first group.")


def compare(table, outcome, unit, effort=False):
    size = table.names.index("Kloc+")
    target = table.names.index(outcome)
    records = [(row[target] / row[size], row) for row in table.rows
               if "?" not in (row[size], row[target]) and row[size] > 0]
    if len(records) < 4:
        print("  Too few projects have both a recorded outcome and positive code size.")
        return

    low, middle, high = quantiles([rate for rate, _ in records], method="inclusive")
    limit = middle if effort else low
    if high <= limit:
        print("  The rate cutoffs overlap, so there are no distinct groups to compare.")
        return

    upper = [(rate, row) for rate, row in records if rate >= high]
    lower = [(rate, row) for rate, row in records if rate <= limit]
    print(f"  Compared {len(upper)} projects at or above {high:.2f} with "
          f"{len(lower)} at or below {limit:.2f} {unit} per 1,000 lines.")
    print(f"  Median {unit} per 1,000 lines — {median(rate for rate, _ in upper):.2f} "
          f"vs. {median(rate for rate, _ in lower):.2f}.")
    show_ratings(table, (upper, lower))


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))

    print("What do the most over-budget projects have in common?")
    print("  NASA93 records actual effort. To approximate a budget, multiply project")
    print("  size by the historical median staff-months per 1,000 lines. We compare")
    print("  the highest-effort quartile by that rate with projects that meet this budget.")
    compare(table, "Effort-", "staff-months", effort=True)

    print("\nWhy do some projects ship far more bugs per thousand lines?")
    print("  We compare the highest and lowest quarters by recorded defects per")
    print("  1,000 lines of code.")
    compare(table, "Defects-", "defects")
    print("\n  These are historical associations. Ratings can occur together, and the")
    print("  data cannot establish which factors caused overruns or defects.")


if __name__ == "__main__":
    main()
