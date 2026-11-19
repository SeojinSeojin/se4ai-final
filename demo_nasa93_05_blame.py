"""Compare NASA93 project ratings by relative effort and defect density."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import NEIGHBORS, neighbor_matches
from demo_nasa93_01_remember import RATINGS, TRAITS


RATING_ORDER = ("vl", "l", "n", "h", "vh", "xh")


LABELS = {
    **TRAITS,
    "prec": "familiarity with this kind of project",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite coordination",
    "sced": "schedule compression rating",
}


def profile(table, first, second):
    """Print the largest rating frequency gaps, one rating per trait."""
    gaps = []
    ranks = {rating: at for at, rating in enumerate(RATING_ORDER)}
    for col in table.x:
        known_first = [row for row in first if row[col.at] != "?"]
        known_second = [row for row in second if row[col.at] != "?"]
        if not known_first or not known_second:
            continue
        options = []
        for cutoff, rating in enumerate(RATING_ORDER[1:], start=1):
            a, b = (sum(ranks[row[col.at]] >= cutoff for row in group)
                    for group in (known_first, known_second))
            gap = abs(a / len(known_first) - b / len(known_second))
            options.append((gap, rating, a, b))
        gap, rating, a, b = max(options)
        if gap:
            gaps.append((gap, col.txt, rating, a, len(known_first), b, len(known_second)))

    for _, name, rating, a, n, b, m in sorted(gaps, reverse=True)[:4]:
        print(f"- {LABELS[name].capitalize()} rated {RATINGS[rating]} or higher on "
              f"{a}/{n} projects ({a/n:.0%}) vs {b}/{m} ({b/m:.0%}).")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))

    history = [(i, row) for i, row in enumerate(table.rows)
               if "?" not in (row[size], row[effort]) and row[size] > 0]
    relative_effort = []
    for record in history:
        peers = [other for other in history if other[0] != record[0]]
        _, row, matches = next(neighbor_matches(
            table.names, peers, [record], ("Kloc+",), "Effort-",
        ))
        baseline = median(peer[effort] for _, peer in matches)
        relative_effort.append((row[effort] / baseline, row))

    ranked = sorted(relative_effort, key=lambda pair: pair[0])
    worst = [(ratio, row) for ratio, row in ranked[-(len(ranked) // 4):] if ratio > 1]
    within = [(ratio, row) for ratio, row in ranked if ratio <= 1]
    print("What do the projects furthest over their effort benchmark have in common?")
    print(f"NASA93 has no approved budgets. For each of {len(ranked)} projects, "
          f"we use the median staff-months of the {NEIGHBORS} other projects closest "
          "in code size as a budget benchmark.")
    print(f"The {len(worst)} projects furthest above the benchmark (the top quarter) "
          f"used a median of {median(ratio for ratio, _ in worst):.1f} times their "
          f"benchmark. We compare them with the {len(within)} projects at or below it.")
    profile(table, [row for _, row in worst], [row for _, row in within])

    density = sorted(
        ((row[defects] / row[size], row) for row in table.rows
         if "?" not in (row[defects], row[size]) and row[size] > 0),
        key=lambda pair: pair[0],
    )
    quarter = len(density) // 4
    low, high = density[:quarter], density[-quarter:]
    print("\nWhat distinguishes projects with many more estimated bugs per thousand lines?")
    print(f"Of {len(density)} projects, the highest and lowest quarters "
          f"({quarter} projects each) had medians of "
          f"{median(rate for rate, _ in high):.1f} vs "
          f"{median(rate for rate, _ in low):.1f} estimated defects per thousand lines.")
    profile(table, [row for _, row in high], [row for _, row in low])
    print("The ratings show which traits went with higher effort or defect density "
          "in this sample. Several traits may vary together, so these comparisons "
          "cannot establish causes. The defect counts are expert estimates, "
          "and NASA93 does not track bugs observed after release.")


if __name__ == "__main__":
    main()
