"""Compare NASA93 projects with unusually high effort or defect density."""

from collections import Counter
from math import exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


DRIVERS = {
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "applications experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "sced": "schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def benchmark(projects):
    """Return actual/typical ratios using a log-log fit to other projects."""
    sizes = [log(size) for _, size, _ in projects]
    outcomes = [log(outcome) for _, _, outcome in projects]
    ratios = []
    for i, ((row, _, outcome), size) in enumerate(zip(projects, sizes)):
        slope, intercept = linear_regression(
            sizes[:i] + sizes[i + 1:], outcomes[:i] + outcomes[i + 1:]
        )
        ratios.append((outcome / exp(intercept + slope * size), row, outcome))
    return sorted(ratios, key=lambda item: item[0], reverse=True)


def show_drivers(columns, high, comparison):
    """Rank rating levels by their excess prevalence in the high group."""
    findings = []
    for col in columns:
        high_counts = Counter(row[col.at] for _, row, _ in high if row[col.at] != "?")
        other_counts = Counter(
            row[col.at] for _, row, _ in comparison if row[col.at] != "?"
        )
        high_total, other_total = sum(high_counts.values()), sum(other_counts.values())
        if not high_total or not other_total:
            continue
        gaps = []
        for level, count in high_counts.items():
            other = other_counts[level]
            gap = count / high_total - other / other_total
            if count >= 5 and gap > 0:
                gaps.append((gap, level, count, other))
        if gaps:
            gap, level, count, other = max(gaps)
            label = f"{LEVELS.get(level, level).capitalize()} {DRIVERS[col.txt]}"
            findings.append((gap, label, count, high_total, other, other_total))

    for _, label, count, total, other, other_total in sorted(findings, reverse=True)[:4]:
        print(f"  {label} — {count}/{total} ({count / total:.0%}) "
              f"versus {other}/{other_total} ({other / other_total:.0%})")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = map(table.names.index, ("Kloc+", "Effort-", "Defects-"))
    drivers = [col for col in table.x if col.txt in DRIVERS]
    effort_projects = [
        (row, row[size], row[effort]) for row in table.rows
        if row[size] != "?" and row[size] > 0 and row[effort] != "?" and row[effort] > 0
    ]
    defect_projects = [
        (row, row[size], row[defects] / row[size]) for row in table.rows
        if row[size] != "?" and row[size] > 0 and row[defects] != "?" and row[defects] > 0
    ]
    print(f"NASA93 project review ({len(table.rows)} projects)")
    print("For each project, we estimate typical effort and defect density for its size")
    print("from the other projects, fitting a line on log scales.")

    effort_ranked = benchmark(effort_projects)
    high_effort = [item for item in effort_ranked if item[0] > 1][:len(effort_ranked) // 4]
    within_benchmark = [item for item in effort_ranked if item[0] <= 1]
    print("\n1. What do the most over-budget projects have in common?")
    print("NASA93 records actual staff-months. Approved budgets are unavailable, so")
    print("we use typical effort for a project of the same size as a budget proxy.")
    print(f"The {len(high_effort)} largest relative overruns used a median of "
          f"{median(ratio for ratio, _, _ in high_effort):.2f} times the benchmark.")
    print(f"The ratings below were more common in these projects than in the "
          f"{len(within_benchmark)} at or below their benchmark.")
    show_drivers(drivers, high_effort, within_benchmark)

    defect_ranked = benchmark(defect_projects)
    split = len(defect_ranked) // 4
    high_defects, other_defects = defect_ranked[:split], defect_ranked[split:]
    densities = [density for _, _, density in defect_projects]
    print("\n2. Why do some projects have so many more defects per thousand lines?")
    print(f"Recorded densities range from {min(densities):.1f} to {max(densities):.1f} "
          "defects per thousand lines.")
    print(f"The {len(high_defects)} projects furthest above their size benchmark had a "
          f"median of {median(ratio for ratio, _, _ in high_defects):.2f} times "
          "the expected density.")
    print(f"These ratings were more common in that group than in the other "
          f"{len(other_defects)} projects.")
    show_drivers(drivers, high_defects, other_defects)
    print("The file gives defect counts without distinguishing defects found after release.")

    print("\nThese are historical associations. Ratings can occur together, so the")
    print("comparisons cannot establish which ratings caused overruns or defects.")


if __name__ == "__main__":
    main()
