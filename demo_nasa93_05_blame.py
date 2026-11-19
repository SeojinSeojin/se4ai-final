"""Compare NASA project profiles by effort and defect density."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
LEVELS = list(RATINGS)
DRIVERS = {
    "prec": "familiarity with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size relative to code size",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation needs",
    "time": "execution-time constraints",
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
    "sced": "schedule allowance",
}


def effort_ratios(projects, size, effort):
    """Observed effort divided by the size-based estimate from other rows."""
    points = [(log(row[size]), log(row[effort])) for row in projects]
    for i, (log_size, log_effort) in enumerate(points):
        sizes, efforts = zip(*(points[:i] + points[i + 1:]))
        slope, intercept = linear_regression(sizes, efforts)
        yield exp(log_effort - (intercept + slope * log_size))


def show_drivers(columns, high, comparison, comparison_name):
    """Rank rating contrasts by the gap in prevalence between the cohorts."""
    results = []
    for col in columns:
        if col.txt not in DRIVERS:
            continue
        high_counts = ezr.adds((row[col.at] for row in high), ezr.Sym())
        comparison_counts = ezr.adds((row[col.at] for row in comparison), ezr.Sym())
        if not high_counts.n or not comparison_counts.n:
            continue
        best = None
        for cut in range(1, len(LEVELS)):
            levels = LEVELS[cut:]
            a = sum(high_counts.has.get(level, 0) for level in levels)
            b = sum(comparison_counts.has.get(level, 0) for level in levels)
            total = high_counts.n + comparison_counts.n
            if min(a + b, total - a - b) < 5:
                continue
            if a / high_counts.n < b / comparison_counts.n:
                a, b = high_counts.n - a, comparison_counts.n - b
                rating = RATINGS[LEVELS[cut - 1]]
                if cut > 1:
                    rating += " or lower"
            else:
                rating = RATINGS[LEVELS[cut]]
                if len(levels) > 1:
                    rating += " or higher"
            gap = a / high_counts.n - b / comparison_counts.n
            result = (gap, DRIVERS[col.txt], rating, a, high_counts.n,
                      b, comparison_counts.n)
            if gap > 0 and (best is None or gap > best[0]):
                best = result
        if best:
            results.append(best)

    for _, name, rating, a, n, b, m in sorted(results, reverse=True)[:3]:
        print(f"  - {name.capitalize()} ({rating}) in {a}/{n} ({a/n:.0%}) "
              f"of the high group and {b}/{m} ({b/m:.0%}) of {comparison_name}.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    sized = [row for row in table.rows if row[size] != "?" and row[size] > 0]
    effort_rows = [row for row in sized if row[effort] != "?" and row[effort] > 0]
    defect_rows = [row for row in sized if row[defects] != "?"]
    print(f"NASA software projects ({len(table.rows)} records)")

    ratios = list(zip(effort_ratios(effort_rows, size, effort), effort_rows))
    quarter = len(ratios) // 4
    over = sorted(ratios, key=lambda item: item[0], reverse=True)[:quarter]
    near = sorted(ratios, key=lambda item: abs(log(item[0])))[:quarter]

    print("\n1. What do projects with the largest effort overruns have in common?")
    print("  The file has no approved budgets. I used the typical staff-months "
          "for a project of the same code size as a benchmark, estimated "
          "from all the other usable records on a log scale.")
    print(f"  The {len(over)} records with the largest effort ratios used a median "
          f"{median(ratio for ratio, _ in over):.2f} times their benchmark. "
          f"The {len(near)} closest to benchmark used a median "
          f"{median(ratio for ratio, _ in near):.2f} times theirs.")
    show_drivers(table.x, [row for _, row in over], [row for _, row in near],
                 "the near-benchmark group")

    densities = sorted(((row[defects] / row[size], row) for row in defect_rows),
                       key=lambda item: item[0])
    quarter = len(densities) // 4
    high, low = densities[-quarter:], densities[:quarter]

    print("\n2. What distinguishes projects with more bugs per thousand lines?")
    print(f"  The highest and lowest quarters ({quarter} records each) had "
          f"medians of {median(rate for rate, _ in high):.1f} and "
          f"{median(rate for rate, _ in low):.1f} recorded defects per thousand "
          "lines, respectively.")
    show_drivers(table.x, [row for _, row in high], [row for _, row in low],
                 "the low-defect-density group")
    print("  The defect field gives no release timing. These historical "
          "comparisons show which ratings tend to occur together with each "
          "outcome. They cannot establish what caused the differences.")


if __name__ == "__main__":
    main()
