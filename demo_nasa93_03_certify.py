"""Check analyst effort and schedule defects in the NASA93 project records."""

from math import exp, log, sqrt
from statistics import NormalDist, linear_regression

from demo_marketing_03_certify import compare
from demo_nasa93_01_remember import read_projects


def size_adjusted(rows, rating, selected, outcome):
    """Estimate the group ratio at equal code size using log-linear regression."""
    sizes = [log(row["Kloc"]) for row in rows]
    groups = [float(selected(row[rating])) for row in rows]
    outcomes = [log(row[outcome]) for row in rows]
    # Remove the linear relationship with log size from both variables.
    group_fit = linear_regression(sizes, groups)
    outcome_fit = linear_regression(sizes, outcomes)
    group_residuals = [g - group_fit.intercept - group_fit.slope * s
                       for g, s in zip(groups, sizes)]
    outcome_residuals = [y - outcome_fit.intercept - outcome_fit.slope * s
                         for y, s in zip(outcomes, sizes)]
    weight = sum(g * g for g in group_residuals)
    gap = sum(g * y for g, y in zip(group_residuals, outcome_residuals)) / weight
    squared_error = sum((y - gap * g) ** 2
                        for g, y in zip(group_residuals, outcome_residuals))
    margin = NormalDist().inv_cdf(0.975) * sqrt(squared_error / (len(rows) - 3) / weight)
    return tuple(exp(value) - 1 for value in (gap, gap - margin, gap + margin))


def report(projects, rating, levels, baseline, outcome, unit, labels):
    selected = levels.__contains__
    rows = [row for row in projects
            if row[rating] in levels | baseline and row[outcome] is not None]
    sized = [row for row in rows if row["Kloc"] is not None and row["Kloc"] > 0
             and row[outcome] > 0]
    if any(sum(selected(row[rating]) == membership for row in group) < 2
           for group in (rows, sized) for membership in (True, False)):
        print("  Too few usable projects to compare the groups.")
        return

    first, second, _, _, n_first, n_second = compare(rows, rating, selected, outcome, 0.95)
    print(f"  Historical averages were {first:,.0f} {unit} for {labels[0]} "
          f"({n_first} projects) and {second:,.0f} for {labels[1]} ({n_second} projects).")
    gap, low, high = size_adjusted(sized, rating, selected, outcome)
    print(f"  At equal code size, the estimated difference was {gap:+.0%} "
          f"(approximate 95% range {low:+.0%} to {high:+.0%}, {len(sized)} projects).")
    if low <= 0 <= high:
        print("  The size-adjusted comparison leaves both an increase and a decrease plausible.")
    else:
        direction = "lower" if high < 0 else "higher"
        print(f"  The size-adjusted comparison points to {direction} {unit} for {labels[0]}.")


def main():
    projects = list(read_projects())
    print("Do projects with top-rated analysts take less effort?")
    report(projects, "acap", {"vh"}, {"h", "n", "l", "vl"}, "Effort", "staff-months",
           ("very-high-rated analysts", "other analyst ratings"))
    print("  These historical comparisons cannot isolate the effect of staffing.")

    print("\nDoes squeezing a project schedule lead to more bugs?")
    # Dataset provenance: https://openscience.us/repo/effort/cocomo/nasa93.html
    print("  These records cannot answer that directly. JPL added expected defect counts,")
    print("  so the comparison below concerns estimates of bugs.")
    report(projects, "sced", {"vl", "l"}, {"n"}, "Defects", "expected defects",
           ("compressed schedules", "nominal schedules"))


if __name__ == "__main__":
    main()
