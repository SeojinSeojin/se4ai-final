"""Compare NASA93 projects by effort above estimate and recorded defect density."""

from collections import Counter
from statistics import median

import ezr
from demo_marketing_02_guess import forecasts
from demo_nasa93_01_remember import DATA, FACTORS, RATINGS
from demo_nasa93_04_flow import FEATURES


LABELS = {
    **FACTORS, "prec": "Similarity to past work", "flex": "Development flexibility",
    "resl": "Architecture and risk resolution", "team": "Team cohesion",
    "ruse": "Required reusability", "docu": "Documentation fit",
    "time": "Runtime constraint", "stor": "Memory constraint",
    "pvol": "Platform volatility", "acap": "Analyst capability",
    "pcap": "Programmer capability", "pcon": "Personnel continuity",
    "apex": "Application experience", "plex": "Platform experience",
    "ltex": "Language and tool experience", "tool": "Use of software tools",
    "site": "Multisite development", "sced": "Schedule pressure",
}


def compare_ratings(history, worse, peers, count=4):
    """Report the ratings with the largest prevalence gaps between the groups."""
    gaps = []
    for col in history.x:
        if col.txt not in LABELS:
            continue
        at, label = col.at, LABELS[col.txt]
        first, second = (
            Counter(row[at] for _, row in group if row[at] != "?")
            for group in (worse, peers)
        )
        totals = sum(first.values()), sum(second.values())
        if min(totals) == 0:
            continue
        options = [
            (n / totals[0] - second[rating] / totals[1], rating)
            for rating, n in first.items() if n >= 3
        ]
        if options:
            gap, rating = max(options)
            if gap > 0:
                gaps.append((gap, label, rating, (first[rating], second[rating]), totals))
    print("  Ratings with the largest gaps, shown as projects with that rating")
    for _, label, rating, (a, b), (n, m) in sorted(gaps, reverse=True)[:count]:
        print(f"  {label} rated {RATINGS.get(rating, rating)} — {a}/{n} ({a/n:.0%}) "
              f"vs {b}/{m} ({b/m:.0%}).")


def main():
    records = ezr.csv(str(DATA))
    names = next(records)
    size_at, effort_at, defect_at = map(names.index, ("Kloc+", "Effort-", "Defects-"))
    names[size_at] = "Kloc"
    history = ezr.Tbl([names, *records])

    def sized(row):
        return row[size_at] != "?" and row[size_at] > 0

    effort = [row for row in history.rows if sized(row) and row[effort_at] != "?"]
    overruns = []
    for i, row in enumerate(effort):
        (estimate,), = forecasts(history, effort[:i] + effort[i+1:], [row],
                                 FEATURES, ("Effort-",))
        if estimate > 0:
            overruns.append((row[effort_at] / estimate, row))
    above = sorted((item for item in overruns if item[0] > 1), key=lambda item: item[0])
    worst = above[-(len(overruns) // 4):]
    within = [item for item in overruns if item[0] <= 1]

    print("What do the projects that most exceeded their effort estimates have in common?")
    print("  NASA93 has no approved budgets. For each project, we estimate staff-months")
    print("  from up to 25 other projects with similar code size, complexity, required")
    print("  reliability, process maturity and database size.")
    print(f"  Among {len(overruns)} projects with an estimate, we compare the {len(worst)}")
    print(f"  largest percentage overruns with the {len(within)} projects at or below estimate.")
    print(f"  Median actual effort was {median(x for x, _ in worst):.0%} of estimate vs "
          f"{median(x for x, _ in within):.0%}.")
    compare_ratings(history, worst, within)
    print(f"  Median project size was {median(r[size_at] for _, r in worst):.1f} vs "
          f"{median(r[size_at] for _, r in within):.1f} thousand lines.")

    print("  The size gap suggests the estimating method may underpredict effort for")
    print("  larger projects. The rating gaps are descriptive.")

    density = sorted(((row[defect_at] / row[size_at], row) for row in history.rows
                      if sized(row) and row[defect_at] != "?"), key=lambda item: item[0])
    quarter = len(density) // 4
    low, high = density[:quarter], density[-quarter:]
    print("\nWhy do some projects record far more bugs per thousand lines?")
    print(f"  Among {len(density)} projects with size and defect counts, the highest and")
    print(f"  lowest quarters ({quarter} projects each) had medians of "
          f"{median(x for x, _ in high):.1f} vs {median(x for x, _ in low):.1f} "
          "recorded defects per thousand lines.")
    compare_ratings(history, high, low)
    print(f"  Median project size was {median(r[size_at] for _, r in high):.1f} vs "
          f"{median(r[size_at] for _, r in low):.1f} thousand lines.")
    print("  These ratings can overlap. The records lack defect discovery dates, so the")
    print("  comparison cannot establish what caused the gap or how many bugs shipped.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
