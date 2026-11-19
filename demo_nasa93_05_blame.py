"""Compare NASA93 projects on size-adjusted effort and defect density."""

from math import exp, isfinite, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


DRIVERS = {
    "prec": "Familiarity with similar projects",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required software reliability",
    "data": "Database size relative to program size",
    "cplx": "Product complexity",
    "ruse": "Required reusability",
    "docu": "Documentation requirements",
    "time": "Execution-time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Applications experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "site": "Multisite development rating",
    "sced": "Required development schedule",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def valid_number(value, minimum, *, inclusive=False):
    if not isinstance(value, (int, float)) or not isfinite(value):
        return False
    return value >= minimum if inclusive else value > minimum


def effort_ratios(projects, size, effort):
    """Predict each project's effort using the other projects only."""
    log_sizes = [log(row[size]) for row in projects]
    log_efforts = [log(row[effort]) for row in projects]
    ratios = []
    for i, row in enumerate(projects):
        slope, intercept = linear_regression(
            log_sizes[:i] + log_sizes[i + 1:],
            log_efforts[:i] + log_efforts[i + 1:],
        )
        ratios.append((exp(log_efforts[i] - intercept - slope * log_sizes[i]), row))
    return sorted(ratios, key=lambda pair: pair[0])


def show_drivers(table, focus, comparison, focus_name, comparison_name):
    left = ezr.clone(table, [row for _, row in focus])
    right = ezr.clone(table, [row for _, row in comparison])
    contrasts = []
    for col in table.x:
        if not isinstance(col, ezr.Sym):
            continue
        a, b = left.cols[col.at], right.cols[col.at]
        if not a.n or not b.n:
            continue
        candidates = []
        for rating, count in a.has.items():
            other_count = b.has.get(rating, 0)
            gap = count / a.n - other_count / b.n
            if count >= 5 and gap > 0:
                candidates.append((gap, col.txt, str(rating), count, a.n, other_count, b.n))
        if candidates:
            contrasts.append(max(candidates))

    print(f"  Ratings more common in the {focus_name} group "
          f"(compared with the {comparison_name} group):")
    for _, name, rating, count, total, other, other_total in sorted(
        contrasts, reverse=True
    )[:4]:
        print(f"  - {DRIVERS.get(name, name)} rated {RATINGS.get(rating, rating)} "
              f"on {count}/{total} projects ({count / total:.0%}) vs "
              f"{other}/{other_total} ({other / other_total:.0%}).")
    if not contrasts:
        print("  No rating met the minimum support for this comparison.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name)
                            for name in ("Kloc+", "Effort-", "Defects-"))
    effort_rows = [row for row in table.rows if valid_number(row[size], 0)
                   and valid_number(row[effort], 0)]
    defect_rates = sorted(
        ((row[defects] / row[size], row) for row in table.rows
         if valid_number(row[size], 0) and valid_number(row[defects], 0, inclusive=True)),
        key=lambda pair: pair[0],
    )

    ratios = effort_ratios(effort_rows, size, effort)
    worst = [pair for pair in ratios[len(ratios) - len(ratios) // 4:] if pair[0] > 1]
    baseline = [pair for pair in ratios if pair[0] <= 1]
    print("1. What do projects with the largest effort overruns have in common?")
    print("  The file has actual staff-months. Planned budgets are unavailable.")
    print(f"  Across {len(ratios)} projects with usable effort and size, each project's")
    print("  benchmark comes from a log-log fit of staff-months against thousands")
    print("  of lines of code using all the other projects.")
    print(f"  The largest benchmark overruns ({len(worst)} projects from the top quarter)")
    print(f"  used a median of {median(rate for rate, _ in worst):.2f} times expected effort.")
    print(f"  The {len(baseline)} projects at or below benchmark used a median of")
    print(f"  {median(rate for rate, _ in baseline):.2f} times expected effort.")
    show_drivers(table, worst, baseline, "largest-overrun", "at-or-below-benchmark")

    quarter = len(defect_rates) // 4
    low, high = defect_rates[:quarter], defect_rates[-quarter:]
    print("\n2. What is associated with more bugs per thousand lines?")
    print("  Defect density is recorded defects divided by thousands of lines of code.")
    print(f"  Of {len(defect_rates)} projects with usable defect counts and size, the highest")
    print(f"  and lowest quarters ({quarter} projects each) had median densities of")
    print(f"  {median(rate for rate, _ in high):.1f} and "
          f"{median(rate for rate, _ in low):.1f} defects per thousand lines, respectively.")
    show_drivers(table, high, low, "high-density", "low-density")
    print(f"  Median project size was {median(row[size] for _, row in high):.1f} thousand")
    print(f"  lines in the high-density group vs {median(row[size] for _, row in low):.1f}")
    print("  in the low-density group. Size may still matter after dividing by lines.")
    print("\n  These historical comparisons show associations. Ratings can occur together,")
    print("  and the file gives no defect timing to establish which bugs escaped into release.")


if __name__ == "__main__":
    main()
