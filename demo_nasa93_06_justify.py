"""Explain an effort forecast and a budget decision using NASA93 projects."""

from pathlib import Path
from statistics import median

import ezr


EXAMPLE_PROJECT = 61

DRIVERS = {
    "prec": "similar work done before",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size relative to program size",
    "cplx": "software complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution time constraints",
    "stor": "storage constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "staff continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
    "site": "multisite development support",
    "sced": "required development schedule",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def main():
    source = Path(__file__).with_name("data") / "nasa93dem.csv"
    projects = ezr.Tbl(ezr.csv(str(source)))
    effort, defects = (projects.names.index(name) for name in ("Effort-", "Defects-"))
    size = projects.names.index("Kloc+")
    identifier = projects.names.index("idX")

    # Use one archived profile as a proposal and hide all its recorded outcomes.
    example = next(row for row in projects.rows if row[identifier] == EXAMPLE_PROJECT)
    proposal = ["?"] * len(projects.names)
    for col in projects.x:
        proposal[col.at] = example[col.at]
    history = ezr.clone(projects, [row for row in projects.rows if row is not example])

    # Train the explanation on effort alone. Keep all outcomes in history for reporting.
    effort_header = [
        name + "X" if name[-1] in "+-" and at != effort else name
        for at, name in enumerate(history.names)
    ]
    effort_rows = [row for row in history.rows if row[effort] != "?"]
    training = ezr.Tbl([effort_header, *effort_rows])
    node = ezr.tree(training, training.rows)
    baseline = median(row[effort] for row in effort_rows)

    print(f"NASA93 budget review | example proposal based on project {EXAMPLE_PROJECT}'s ratings")
    print("  This profile illustrates the rejection screen. Its outcomes are held out.")
    print("\n1. Why the project is forecast to cost what it does")
    while node.kids:
        at = node.at
        rating = proposal[at]
        matched = node.go(proposal)
        branch = node.kids[0 if matched else 1]
        parent_effort = median(row[effort] for row in node.rows)
        branch_effort = median(row[effort] for row in branch.rows)
        driver = DRIVERS[training.names[at]]
        level = LEVELS.get(node.v, node.v)
        actual = LEVELS.get(rating, rating) if rating != "?" else "unknown"
        comparison = "matches" if matched else "falls outside"
        print(f"  The {driver} rating is {actual}. It {comparison} the {level} group.")
        print(f"    Median effort goes from {parent_effort:,.1f} to {branch_effort:,.1f}"
              f" staff-months across this split ({len(branch.rows)} projects in the branch).")
        node = branch

    forecast = median(row[effort] for row in node.rows)
    print(f"  Forecast: {forecast:,.1f} staff-months from {len(node.rows)} projects"
          f" with that rating pattern. The archive median is {baseline:,.1f} staff-months.")
    print("  These are historical associations between ratings and effort.")

    print("\n2. Budget recommendation and closest past projects")
    ranked = sorted(
        history.rows,
        key=lambda row: (ezr.xdist(history, proposal, row), row[identifier]),
    )
    neighbors = ranked[:5]
    defect_baseline = median(row[defects] for row in history.rows if row[defects] != "?")
    neighbor_defects = [row[defects] for row in neighbors if row[defects] != "?"]
    defect_forecast = median(neighbor_defects) if neighbor_defects else None
    reject = (
        forecast > baseline
        and defect_forecast is not None
        and defect_forecast > defect_baseline
    )
    decision = "Reject the proposal as submitted" if reject else "Do not reject on this evidence"
    print(f"  {decision}. This demo screens for both above-typical effort and"
          " above-typical defect counts.")
    if defect_forecast is not None:
        print(f"  Median defects among the closest projects: {defect_forecast:,.0f}"
              f" ({defect_baseline:,.0f} across the archive).")
    print("  Similarity uses proposal ratings only. Projects tied on distance are ordered by ID.")
    print(f"  {'Project':>7} {'Rating gaps*':>12} {'Size (KLOC)':>12}"
          f" {'Staff-months':>13} {'Defects':>9}")
    for row in neighbors:
        gaps = sum(ezr.gap(col, proposal[col.at], row[col.at]) for col in history.x)
        print(f"  {row[identifier]:>7} {gaps:>9}/{len(history.x):<2} {row[size]:>12}"
              f" {row[effort]:>13} {row[defects]:>9}")
    print("  *Different or missing ratings. Size is in thousands of lines of code.")


if __name__ == "__main__":
    main()
