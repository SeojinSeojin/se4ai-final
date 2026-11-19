"""Compare historical NASA software projects on effort and defect density."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


DRIVERS = {
    "pmat": "Process maturity",
    "rely": "Required software reliability",
    "data": "Database size relative to code size",
    "cplx": "Product complexity",
    "time": "Execution-time constraint",
    "stor": "Memory constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "sced": "Required development schedule",
}
RATING = {"vl": 1, "l": 2, "n": 3, "h": 4, "vh": 5, "xh": 6}


def effort_ratios(rows, size, effort):
    """Predict each project's effort from the other projects' size and effort."""
    pairs = [(log(row[size]), log(row[effort])) for row in rows]
    scored = []
    for i, (x, y) in enumerate(pairs):
        slope, intercept = linear_regression(*zip(*(pairs[:i] + pairs[i + 1:])))
        scored.append((exp(y - (intercept + slope * x)), rows[i]))
    return scored


def show_drivers(table, high, comparison):
    """Rank differences in rating prevalence, allowing one contrast per driver."""
    findings = []
    for col in table.x:
        if col.txt not in DRIVERS:
            continue
        high_ratings = [RATING[row[col.at]] for _, row in high if row[col.at] in RATING]
        other_ratings = [
            RATING[row[col.at]] for _, row in comparison if row[col.at] in RATING
        ]
        if len(high_ratings) < 5 or len(other_ratings) < 5:
            continue

        contrasts = []
        for label, ratings in (
            ("above nominal", {4, 5, 6}),
            ("below nominal", {1, 2}),
        ):
            a = sum(rating in ratings for rating in high_ratings)
            b = sum(rating in ratings for rating in other_ratings)
            n, m = len(high_ratings), len(other_ratings)
            if min(a + b, n + m - a - b) < 5:
                continue
            contrast = a / n - b / m
            contrasts.append((abs(contrast), label, a, n, b, m))
        if contrasts:
            gap, label, a, n, b, m = max(contrasts)
            findings.append((gap, DRIVERS[col.txt], label, a, n, b, m))

    for _, driver, label, a, n, b, m in sorted(findings, reverse=True)[:4]:
        print(f"  {driver} ({label}) — {a}/{n} ({a/n:.0%}) vs {b}/{m} ({b/m:.0%})")
    if not findings:
        print("  Too few known ratings to compare the groups.")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    goals = {col.txt: col.at for col in table.y}
    size, effort, defects = (goals[name] for name in ("Kloc+", "Effort-", "Defects-"))
    sized = [row for row in table.rows if row[size] != "?" and row[size] > 0]
    effort_rows = [row for row in sized if row[effort] != "?" and row[effort] > 0]
    ratios = sorted(effort_ratios(effort_rows, size, effort), key=lambda item: item[0])
    worst_effort = [pair for pair in ratios[-(len(ratios) // 4):] if pair[0] > 1.25]
    near_expected = [pair for pair in ratios if 0.75 <= pair[0] <= 1.25]

    print("1. What do projects with the biggest effort overruns have in common?")
    print("The file has actual effort but no approved budgets. For each project,")
    print("I used the effort expected for its code size, estimated from the other")
    print(f"projects ({len(ratios)} usable records), as a stand-in for budget.")
    print(f"The highest quarter above 125% of expected effort ({len(worst_effort)} projects)")
    print(f"used a median of {median(score for score, _ in worst_effort):.2f} times expected staff-months.")
    print(f"The comparison group is within 25% of expected effort ({len(near_expected)} projects).")
    print("Biggest rating differences, high-effort projects first:")
    show_drivers(table, worst_effort, near_expected)

    density = sorted(
        ((row[defects] / row[size], row) for row in sized if row[defects] != "?"),
        key=lambda item: item[0],
    )
    quarter = len(density) // 4
    low, high = density[:quarter], density[-quarter:]
    print("\n2. What goes along with more bugs per thousand lines?")
    print(f"Among {len(density)} usable records, the highest and lowest quarters")
    print(f"({quarter} projects each) had median densities of")
    print(f"{median(score for score, _ in high):.1f} and {median(score for score, _ in low):.1f}"
          " recorded defects per thousand lines, respectively.")
    print("Biggest rating differences, high-density projects first:")
    show_drivers(table, high, low)

    print("\nCounts use known ratings. The project ratings can move together, so these")
    print("historical comparisons cannot establish what caused either outcome.")
    print("The file gives defect counts without saying when the bugs were found.")


if __name__ == "__main__":
    main()
