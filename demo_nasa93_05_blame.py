"""Compare NASA93 project ratings across effort and defect-density groups."""

from math import ceil, exp, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
FACTORS = {
    "prec": "similarity to past projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to code size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
    "stor": "memory constraint",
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
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def usable(value, minimum, *, inclusive=False):
    if value == "?":
        return False
    return value >= minimum if inclusive else value > minimum


def effort_ratios(rows, size, effort):
    """Estimate each project's typical effort from all other eligible projects."""
    sizes = [log(row[size]) for row in rows]
    efforts = [log(row[effort]) for row in rows]
    scored = []
    for i, row in enumerate(rows):
        slope, intercept = linear_regression(
            sizes[:i] + sizes[i + 1:], efforts[:i] + efforts[i + 1:]
        )
        scored.append((exp(efforts[i] - intercept - slope * sizes[i]), row))
    return scored


def upper_quarter(scored):
    """Keep projects with equal scores together at the boundary."""
    ordered = sorted(scored, key=lambda item: item[0], reverse=True)
    cutoff = ordered[ceil(len(ordered) / 4) - 1][0]
    return (
        [item for item in ordered if item[0] >= cutoff],
        [item for item in ordered if item[0] < cutoff],
    )


def show_ratings(table, high, comparison):
    high_table = ezr.clone(table, [row for _, row in high])
    comparison_table = ezr.clone(table, [row for _, row in comparison])
    contrasts = []
    for col in high_table.x:
        if not isinstance(col, ezr.Sym):
            continue
        other = comparison_table.cols[col.at]
        if not other.n:
            continue

        levels = []
        for level, count in col.has.items():
            other_count = other.has.get(level, 0)
            gap = count / col.n - other_count / other.n
            if count >= 4 and gap > 0:
                levels.append((gap, level, count, other_count))
        if levels:
            gap, level, count, other_count = max(levels, key=lambda item: item[0])
            label = FACTORS.get(col.txt, col.txt)
            detail = (
                f"{label.capitalize()}, rated {LEVELS.get(level, level)}"
                f" — {count}/{col.n} ({count / col.n:.0%}) vs "
                f"{other_count}/{other.n} ({other_count / other.n:.0%})"
            )
            contrasts.append((gap, detail))
    for _, detail in sorted(contrasts, reverse=True)[:4]:
        print(f"  - {detail}")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    size, effort, defects = map(table.names.index, ("Kloc+", "Effort-", "Defects-"))
    sized = [row for row in table.rows if usable(row[size], 0)]
    effort_rows = [row for row in sized if usable(row[effort], 0)]
    scored = effort_ratios(effort_rows, size, effort)
    highest, _ = upper_quarter(scored)
    high = [item for item in highest if item[0] > 1]
    at_or_below = [item for item in scored if item[0] <= 1]

    print("1. What do projects with the biggest apparent overruns have in common?")
    print("   The file has actual staff-months but no approved budgets.")
    print("   I used typical effort at the same code size as a budget proxy, fitted")
    print("   on a log scale from the other projects separately for each project.")
    print(
        f"   Of {len(scored)} eligible projects, the {len(high)} with the largest"
        f" ratios used at least {min(score for score, _ in high):.2f}x expected"
        " effort."
    )
    print(f"   Their ratings compared with {len(at_or_below)} projects at or below expected effort:")
    show_ratings(table, high, at_or_below)

    scored = [
        (row[defects] / row[size], row)
        for row in sized if usable(row[defects], 0, inclusive=True)
    ]
    high, rest = upper_quarter(scored)
    print("\n2. What distinguishes projects with the most bugs per thousand lines?")
    print(
        f"   The {len(high)} highest-density projects had a median of "
        f"{median(score for score, _ in high):.1f} recorded defects per thousand"
        " lines,"
    )
    print(f"   compared with {median(score for score, _ in rest):.1f} among the other {len(rest)} projects.")
    print("   The ratings most overrepresented in the high-density group were:")
    show_ratings(table, high, rest)
    print("   The file gives defect counts without saying when the bugs were found.")
    print("\nThe report ranks ratings by the percentage-point gap, showing one level")
    print("per factor and requiring at least four projects with that rating in the high group.")
    print("Percentages use projects with a known rating for that factor.")
    print("Several ratings can describe the same projects. These comparisons show")
    print("associations, and the independent causes of higher effort and defect density remain unknown.")


if __name__ == "__main__":
    main()
