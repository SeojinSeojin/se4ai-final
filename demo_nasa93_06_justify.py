"""Explain an effort estimate and a budget decision using NASA93 history."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
HOLDOUT_YEAR = 1985
NEIGHBORS = 5

DRIVERS = dict(
    prec="similarity to past work", flex="development flexibility",
    resl="early architecture and risk resolution", team="team cohesion",
    pmat="process maturity", rely="required software reliability",
    data="database size rating", cplx="product complexity",
    ruse="required reuse", docu="documentation requirements",
    time="run-time constraint", stor="memory constraint",
    pvol="platform volatility", acap="analyst capability",
    pcap="programmer capability", pcon="personnel continuity",
    apex="application experience", plex="platform experience",
    ltex="language and tool experience", tool="use of software tools",
    site="multisite development rating", sced="schedule rating",
)
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high", u="unspecified", **{"?": "unknown"})


def amount(value):
    return f"{value:,.1f}".removesuffix(".0")


def effort_path(tree, proposal, names, effort):
    """Return the historical effort estimate and the comparisons behind it."""
    steps = []
    node = tree
    while node.kids:
        yes = node.go(proposal)
        match, other = node.kids if yes else node.kids[::-1]
        steps.append((names[node.at], proposal[node.at], node.v, yes,
                      len(match.rows), median(row[effort] for row in match.rows),
                      len(other.rows), median(row[effort] for row in other.rows)))
        node = match
    return median(row[effort] for row in node.rows), len(node.rows), steps


def main():
    source = ezr.Tbl(ezr.csv(str(DATA)))
    project, year, size, effort, defects = (
        source.names.index(name)
        for name in ("idX", "YearX", "Kloc+", "Effort-", "Defects-")
    )
    history = ezr.clone(source, [
        row for row in source.rows
        if row[year] < HOLDOUT_YEAR and row[effort] != "?" and row[defects] != "?"
    ])
    proposals = [row for row in source.rows if row[year] >= HOLDOUT_YEAR]

    # Fit the explanation to effort alone. Keep the original goal roles for
    # matching so size and realized outcomes never enter the distance.
    effort_names = list(history.names)
    for goal in history.y:
        if goal.at != effort:
            effort_names[goal.at] += "X"
    effort_table = ezr.Tbl([effort_names, *history.rows])
    tree = ezr.tree(effort_table, effort_table.rows)

    effort_limit = median(row[effort] for row in history.rows)
    defect_limit = median(row[defects] for row in history.rows)

    def breaches(neighbor):
        return neighbor[effort] > effort_limit and neighbor[defects] > defect_limit

    # Select a replay case using estimates and precedent alone.
    cases = []
    for proposal in proposals:
        neighbors = sorted(history.rows, key=lambda row: (
            ezr.xdist(history, proposal, row), row[project]
        ))[:NEIGHBORS]
        estimate, count, steps = effort_path(tree, proposal, history.names, effort)
        cases.append((proposal, neighbors, estimate, count, steps))
    proposal, neighbors, estimate, count, steps = max(cases, key=lambda case: (
        case[2] > effort_limit and sum(map(breaches, case[1])) >= 3,
        case[2],
    ))
    failures = sum(map(breaches, neighbors))
    reject = estimate > effort_limit and failures >= 3

    print(f"NASA93 budget review | Project {proposal[project]} ({proposal[year]}) "
          "replayed as a new proposal")
    print(f"Historical reference: {len(history.rows)} projects before {HOLDOUT_YEAR}.")
    print(f"Illustrative ceilings (historical medians): "
          f"{amount(effort_limit)} staff-months and {amount(defect_limit)} defects.")

    print("\n1. Why this project is expected to cost what it does")
    print(f"Estimated effort: {amount(estimate)} staff-months, the median for "
          f"{count} projects in its final comparison group. The full historical "
          f"median was {amount(effort_limit)} staff-months.")
    for name, rating, split, yes, left_n, left, right_n, right in steps:
        level = RATINGS.get(split, split)
        condition = f"a {level} rating" if yes else f"a rating other than {level}"
        print(f"  {DRIVERS.get(name, name).capitalize()} was "
              f"{RATINGS.get(rating, rating)}. At this step, {left_n} projects "
              f"with {condition} had a median of {amount(left)} staff-months "
              f"versus {amount(right)} for the other {right_n}.")
    print("These are historical associations. Each comparison uses the projects "
          "remaining after the preceding comparisons.")

    heading = "Recommend rejecting as submitted" if reject else "Rejection rule not met"
    print(f"\n2. {heading}")
    print(f"Rule: reject if estimated effort exceeds its ceiling and at least "
          f"three of the five closest projects exceeded both ceilings. "
          f"{failures} of {len(neighbors)} exceeded both.")
    print("Closest projects by proposal ratings, with equal weight per rating. "
          "Recorded size and outcomes are shown for context only.")
    print(f"{'Project':>7} {'Year':>5} {'Rating gaps':>12} {'Size (KLOC)':>12} "
          f"{'Staff-months':>13} {'Defects':>9} {'Over both':>10}")
    for row in neighbors:
        gaps = sum(ezr.gap(col, proposal[col.at], row[col.at]) for col in history.x)
        recorded_size = "unknown" if row[size] == "?" else amount(row[size])
        print(f"{row[project]:>7} {row[year]:>5} {gaps:>5}/{len(history.x):<6} "
              f"{recorded_size:>12} {amount(row[effort]):>13} "
              f"{amount(row[defects]):>9} {('yes' if breaches(row) else 'no'):>10}")
    print("A rating gap is a different or unknown rating. Ties are ordered by project ID.")
    print(f"\nReplay outcome: project {proposal[project]} used {amount(proposal[effort])} "
          f"staff-months and recorded {amount(proposal[defects])} defects. "
          "Its outcomes were held back until this check.")
    if reject and proposal[effort] <= effort_limit and proposal[defects] <= defect_limit:
        print("The actual project came in below both ceilings. The ratings "
              "and precedents overstated its risk.")


if __name__ == "__main__":
    main()
