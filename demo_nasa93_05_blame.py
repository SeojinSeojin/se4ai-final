"""Compare project ratings for high effort and high defect density."""

from math import exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = dict(vl="Very low", l="Low", n="Nominal", h="High",
               vh="Very high", xh="Extra high")
DRIVERS = dict(
    prec="similarity to past projects", flex="development flexibility",
    resl="architecture and risk resolution", team="team cohesion",
    pmat="process maturity", rely="required software reliability",
    data="database size rating", cplx="product complexity",
    ruse="required reusability", docu="documentation fit to life-cycle needs",
    time="execution-time constraint", stor="storage constraint",
    pvol="platform volatility", acap="analyst capability",
    pcap="programmer capability", pcon="personnel continuity",
    apex="application experience", plex="platform experience",
    ltex="language and tool experience", tool="software tool support",
    site="multisite development support", sced="required development schedule",
)


def compare_profiles(table, high, reference):
    """Print the four ratings most overrepresented in the high group."""
    high_table = ezr.clone(table, [row for _, row in high])
    ref_table = ezr.clone(table, [row for _, row in reference])
    differences = []
    for col in table.x:
        if not isinstance(col, ezr.Sym):
            continue
        left, right = high_table.cols[col.at], ref_table.cols[col.at]
        if not left.n or not right.n:
            continue
        gaps = [
            (count / left.n - right.has.get(rating, 0) / right.n, rating)
            for rating, count in left.has.items()
        ]
        gap, rating = max(gaps)
        if gap > 0:
            label = f"{RATINGS.get(rating, rating)} {DRIVERS.get(col.txt, col.txt)}"
            differences.append((gap, label, left.has[rating], left.n,
                                right.has.get(rating, 0), right.n))

    for _, label, a, n, b, m in sorted(differences, reverse=True)[:4]:
        print(f"  {label} — {a}/{n} ({a/n:.0%}) vs. {b}/{m} ({b/m:.0%}).")


def effort_ratios(rows, size, effort):
    """Compare actual effort with an estimate fitted on the other projects."""
    eligible = [row for row in rows if row[size] != "?" and row[size] > 0
                and row[effort] != "?" and row[effort] > 0]
    sizes = [log(row[size]) for row in eligible]
    efforts = [log(row[effort]) for row in eligible]
    ratios = []
    for i, row in enumerate(eligible):
        slope, intercept = linear_regression(
            sizes[:i] + sizes[i + 1:], efforts[:i] + efforts[i + 1:]
        )
        ratios.append((row[effort] / exp(intercept + slope * sizes[i]), row))
    return sorted(ratios, key=lambda pair: pair[0])


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    goals = {col.txt: col.at for col in table.y}
    size, effort, defects = (goals[name] for name in ("Kloc+", "Effort-", "Defects-"))

    print("1. What do the biggest effort overruns have in common?")
    print("  The archive has no approved budgets. As a stand-in, estimate each project's")
    print("  staff-months from delivered code size using a curve fitted to the other projects.")
    ratios = effort_ratios(table.rows, size, effort)
    high = [pair for pair in ratios[-(len(ratios) // 4):] if pair[0] > 1.2]
    near = [pair for pair in ratios if 0.8 <= pair[0] <= 1.2]
    print(f"  Of {len(ratios)} projects, the {len(high)} biggest overruns of the size-based")
    print(f"  estimate used {median(r for r, _ in high):.2f} times expected effort at the median.")
    print(f"  Their most common rating differences vs. {len(near)} projects within 20%")
    print("  of the estimate:")
    compare_profiles(table, high, near)

    print("\n2. What is associated with more defects per thousand lines?")
    density = sorted(
        ((row[defects] / row[size], row) for row in table.rows
         if row[size] != "?" and row[size] > 0 and row[defects] != "?"),
        key=lambda pair: pair[0],
    )
    quartile = len(density) // 4
    high, low = density[-quartile:], density[:quartile]
    high_median = median(rate for rate, _ in high)
    low_median = median(rate for rate, _ in low)
    print(f"  The highest and lowest quarters each contain {quartile} of {len(density)} projects.")
    print(f"  The typical project in each group had {high_median:.1f} vs. {low_median:.1f}")
    print("  recorded defects per thousand lines. The biggest rating differences were:")
    compare_profiles(table, high, low)
    print("  These ratings can move together, so the comparisons show associations.")
    print("  The archive does not establish what caused the defects or when they were found.")


if __name__ == "__main__":
    main()
