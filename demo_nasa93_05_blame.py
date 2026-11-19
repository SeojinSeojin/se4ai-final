"""Compare historical NASA projects on size-adjusted effort and defect density."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


FACTORS = {
    "prec": "similarity to previous projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to code size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation fit",
    "time": "execution-time constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development",
    "sced": "required development schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def effort_ratios(rows, size, effort):
    """Predict each project's effort from the other projects' sizes."""
    points = [(log(row[size]), log(row[effort])) for row in rows]
    scored = []
    for i, (log_size, log_effort) in enumerate(points):
        training = points[:i] + points[i + 1:]
        slope, intercept = linear_regression(*zip(*training))
        scored.append((exp(log_effort - (intercept + slope * log_size)), rows[i]))
    return sorted(scored, key=lambda pair: pair[0])


def show_patterns(table, higher, comparison):
    """Print the strongest overrepresented rating per factor, with counts."""
    high_table = ezr.clone(table, [row for _, row in higher])
    comparison_table = ezr.clone(table, [row for _, row in comparison])
    patterns = []
    for high, base in zip(high_table.x, comparison_table.x):
        if not isinstance(high, ezr.Sym) or not high.n or not base.n:
            continue
        contrasts = [
            (count / high.n - base.has.get(level, 0) / base.n, level, count)
            for level, count in high.has.items() if count >= 4
        ]
        if contrasts:
            gap, level, count = max(contrasts)
            if gap > 0:
                patterns.append((gap, high.txt, level, count, high.n,
                                 base.has.get(level, 0), base.n))

    for _, factor, level, high_count, high_total, base_count, base_total in sorted(
        patterns, reverse=True
    )[:5]:
        print(f"  {FACTORS.get(factor, factor).capitalize()}, {LEVELS.get(level, level)}"
              f" rating — {high_count}/{high_total} versus {base_count}/{base_total}.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    effort_rows = [row for row in table.rows
                   if row[size] != "?" and row[size] > 0
                   and row[effort] != "?" and row[effort] > 0]
    ratios = effort_ratios(effort_rows, size, effort)
    highest = ratios[-(len(ratios) // 4):]
    within = [pair for pair in ratios if pair[0] <= 1][-len(highest):]

    print("1. Which projects took the most extra staff-months for their size?")
    print("The file has actual effort but no approved budgets. As a stand-in,")
    print("each project's benchmark comes from fitting a staff-months versus")
    print("code size curve to the other projects. Actual budget overruns are unknown.")
    print(f"Among {len(ratios)} projects, the {len(highest)} furthest above the")
    print(f"benchmark in percentage terms used a median {median(s for s, _ in highest):.2f}×")
    print(f"their benchmark effort. The {len(within)} closest to it from at or below")
    print(f"used a median {median(s for s, _ in within):.2f}×. Ratings more common in the first group:")
    show_patterns(table, highest, within)

    rates = sorted(
        ((row[defects] / row[size], row) for row in table.rows
         if row[size] != "?" and row[size] > 0 and row[defects] != "?"),
        key=lambda pair: pair[0],
    )
    quarter = len(rates) // 4
    highest, lowest = rates[-quarter:], rates[:quarter]
    print("\n2. What distinguishes projects with more bugs per thousand lines?")
    print(f"Among {len(rates)} projects, the highest {len(highest)} had a median")
    print(f"{median(s for s, _ in highest):.1f} recorded defects per thousand lines,")
    print(f"versus {median(s for s, _ in lowest):.1f} for the lowest {len(lowest)}.")
    print("Ratings more common in the high-defect group:")
    show_patterns(table, highest, lowest)
    print("\nThese are historical associations. Ratings can occur together, so these")
    print("comparisons cannot isolate causes. The file does not say when defects")
    print("were found or how many reached users.")


if __name__ == "__main__":
    main()
