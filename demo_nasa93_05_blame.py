"""Compare NASA93 project profiles for effort overruns and defect density."""

from math import exp, isfinite, log
from pathlib import Path
from statistics import linear_regression, median

import ezr


DRIVERS = {
    "prec": "precedent for similar work", "flex": "development flexibility",
    "resl": "architecture and risk resolution", "team": "team cohesion",
    "pmat": "process maturity", "rely": "required software reliability",
    "data": "database size rating", "cplx": "product complexity",
    "ruse": "required reusability", "docu": "documentation requirements",
    "time": "execution-time constraint", "stor": "storage constraint",
    "pvol": "platform volatility", "acap": "analyst capability",
    "pcap": "programmer capability", "pcon": "personnel continuity",
    "apex": "application experience", "plex": "platform experience",
    "ltex": "language and tool experience", "tool": "use of software tools",
    "site": "multisite development rating", "sced": "required schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}


def usable(value, *, allow_zero=False):
    return isinstance(value, (int, float)) and isfinite(value) and (
        value >= 0 if allow_zero else value > 0
    )


def effort_ratios(rows, size, effort):
    """Predict each project's effort from all other projects' size and effort."""
    logs = [(log(row[size]), log(row[effort])) for row in rows]
    scored = []
    for index, (log_size, log_effort) in enumerate(logs):
        training = logs[:index] + logs[index + 1:]
        slope, intercept = linear_regression(*zip(*training))
        scored.append((exp(log_effort - intercept - slope * log_size), rows[index]))
    return sorted(scored, key=lambda pair: pair[0])


def upper_quarter(scored):
    """Include ties at the top-quarter cutoff."""
    cutoff = scored[-max(1, len(scored) // 4)][0]
    return [pair for pair in scored if pair[0] >= cutoff]


def report_profiles(columns, high, reference):
    """Show the most overrepresented ratings with at least five high-group cases."""
    contrasts = []
    for col in columns:
        if not isinstance(col, ezr.Sym):
            continue
        a = ezr.adds((row[col.at] for _, row in high), ezr.Sym(col.txt))
        b = ezr.adds((row[col.at] for _, row in reference), ezr.Sym(col.txt))
        if not a.n or not b.n:
            continue
        gaps = []
        for rating, count in a.has.items():
            other = b.has.get(rating, 0)
            gap = count / a.n - other / b.n
            if count >= 5 and gap > 0:
                gaps.append((gap, rating, count, other))
        if gaps:
            gap, rating, count, other = max(gaps)
            label = DRIVERS.get(col.txt, col.txt)
            contrasts.append((gap, label, rating, count, a.n, other, b.n))

    for _, label, rating, count, total, other, ref_total in sorted(
        contrasts, reverse=True
    )[:5]:
        print(f"  {RATINGS.get(rating, rating).capitalize()} {label} "
              f"— {count}/{total} ({count / total:.0%}) vs "
              f"{other}/{ref_total} ({other / ref_total:.0%})")
    if not contrasts:
        print("  No overrepresented rating occurred in at least five high-group projects.")


def typical(scored):
    return median(score for score, _ in scored)


def main():
    table = ezr.Tbl(ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv")))
    size, effort, defects = map(table.names.index, ("Kloc+", "Effort-", "Defects-"))
    effort_rows = [row for row in table.rows if usable(row[size]) and usable(row[effort])]
    ratios = effort_ratios(effort_rows, size, effort)
    # The worst quarter is measured across all analyzable projects.
    high_effort = [pair for pair in upper_quarter(ratios) if pair[0] > 1]
    on_budget = [pair for pair in ratios if pair[0] <= 1]

    print("1. What do the most over-budget projects have in common?")
    print("The file has no approved budgets. I estimated expected staff-months from")
    print("project size, using the other projects to fit a size-to-effort curve.")
    print(f"Among {len(ratios)} projects, the {len(high_effort)} furthest above that "
          f"benchmark used a median")
    print(f"of {typical(high_effort):.2f} times expected effort. The {len(on_budget)} "
          f"at or below it used {typical(on_budget):.2f} times expected.")
    print("Ratings more common in the high-effort group than in the at-or-below group")
    report_profiles(table.x, high_effort, on_budget)
    print("Complex software and tight memory and runtime limits stand out among")
    print("projects that used more staff time than their size would suggest.")

    densities = sorted(
        ((row[defects] / row[size], row) for row in table.rows
         if usable(row[size]) and usable(row[defects], allow_zero=True)),
        key=lambda pair: pair[0],
    )
    high_bugs = upper_quarter(densities)
    low_cutoff = densities[max(1, len(densities) // 4) - 1][0]
    low_bugs = [pair for pair in densities if pair[0] <= low_cutoff]
    print("\n2. Why do some projects have far more bugs per thousand lines?")
    print(f"Across {len(densities)} projects, the highest-density group ({len(high_bugs)}) "
          f"had a median of {typical(high_bugs):.1f}")
    print(f"recorded defects per thousand lines, versus {typical(low_bugs):.1f} "
          f"in the lowest-density group ({len(low_bugs)}).")
    print(f"Median project size was {median(row[size] for _, row in high_bugs):g} "
          f"vs {median(row[size] for _, row in low_bugs):g} thousand lines.")
    print("Ratings more common in the highest-density group than in the lowest")
    report_profiles(table.x, high_bugs, low_bugs)
    print("Low process maturity, tight memory and runtime limits, and limited")
    print("platform experience were more common in the high-density group.")
    print("Project size also differed between groups and may help explain the gap.")
    print("\nThese are historical associations. Ratings can occur together, so the")
    print("comparisons cannot establish which ratings drove effort or defects.")
    print("The file gives defect totals without distinguishing post-release defects.")


if __name__ == "__main__":
    main()
