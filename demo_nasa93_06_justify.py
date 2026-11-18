"""Explain an effort estimate and a funding recommendation using NASA93."""
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PROPOSAL_ID = 90
NEIGHBOR_COUNT = 5

FACTOR_NAMES = {
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "run-time constraint",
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
    "sced": "schedule constraint",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def display(value):
    return f"{value:,.1f}".removesuffix(".0") if isinstance(value, (int, float)) else str(value)


def explain_effort(history, proposal, effort):
    tree = ezr.tree(history, history.rows)
    comparable = ezr.leaf(tree, proposal)
    typical = median(row[effort] for row in history.rows)
    estimate = median(row[effort] for row in comparable.rows)

    print("\n1. Why the effort estimate is high")
    print(f"The estimate is {display(estimate)} staff-months. The archive median "
          f"is {display(typical)} staff-months.")
    node = tree
    while node.kids:
        yes = node.go(proposal)
        group, other = node.kids if yes else reversed(node.kids)
        factor = FACTOR_NAMES.get(history.names[node.at], history.names[node.at])
        rating = RATINGS.get(node.v, node.v)
        condition = "have" if yes else "have a rating other than"
        group_effort = median(row[effort] for row in group.rows)
        other_effort = median(row[effort] for row in other.rows)
        print(f"The proposal and {len(group.rows)} projects in this comparison {condition} "
              f"'{rating}' for {factor}. Those projects took a median of "
              f"{display(group_effort)} staff-months, compared with "
              f"{display(other_effort)} for the other {len(other.rows)} projects.")
        node = group

    print("That comparison supports the estimate. The archive alone cannot establish "
          "how much effort the constraint caused.")


def justify_decision(history, proposal, effort, defects, size, project_id):
    ranked = sorted(
        ((ezr.xdist(history, proposal, row), row[project_id], row)
         for row in history.rows),
        key=lambda match: (match[0], match[1]),
    )
    closest = ranked[:NEIGHBOR_COUNT]
    effort_median = median(row[effort] for _, _, row in closest)
    defect_median = median(row[defects] for _, _, row in closest)
    effort_limit = quantiles([row[effort] for row in history.rows], n=4)[2]
    defect_limit = quantiles([row[defects] for row in history.rows], n=4)[2]
    reject = effort_median > effort_limit or defect_median > defect_limit

    print("\n2. Funding recommendation and comparable projects")
    print("Recommendation: " + ("reject as submitted." if reject else "keep under consideration."))
    print("For this demo, reject if the median of the five closest projects exceeds "
          "the archive's 75th percentile for either effort or defects.")
    print(f"Effort median: {display(effort_median)} staff-months "
          f"(cutoff {display(effort_limit)}).")
    print(f"Defect median: {display(defect_median)} defects "
          f"(cutoff {display(defect_limit)}).")
    print("Projects are ordered by similarity in their proposal ratings. "
          "A distance of zero means the ratings match exactly. "
          "Ties are ordered by project ID. KLOC means thousands of lines of code.")
    print(f"{'Project':>7} {'Distance':>9} {'Staff-months':>14} {'Defects':>10} {'KLOC':>8}")
    for distance, identifier, row in closest:
        print(f"{identifier:>7} {distance:>9.3f} {display(row[effort]):>14} "
              f"{display(row[defects]):>10} {display(row[size]):>8}")


def main():
    rows = ezr.csv(str(DATA))
    names = next(rows)
    project_id, effort, defects, size = (
        names.index(name) for name in ("idX", "Effort-", "Defects-", "Kloc+")
    )
    archive = list(rows)
    source = next(row for row in archive if row[project_id] == PROPOSAL_ID)
    proposal = [
        "?" if name.endswith(("+", "-", "X")) else value
        for name, value in zip(names, source)
    ]

    # Fit the explanation tree to effort alone. Keep other outcomes on the
    # archived rows so they can be shown alongside effort in the comparison.
    effort_header = [
        name + "X" if name.endswith(("+", "-")) and at != effort else name
        for at, name in enumerate(names)
    ]
    history = ezr.Tbl([effort_header] + [row for row in archive if row is not source])
    print(f"NASA93 budget review | project {PROPOSAL_ID} treated as a new proposal")
    print(f"The estimate and funding screen use only its proposal ratings and "
          f"the records of {len(history.rows)} other projects.")
    explain_effort(history, proposal, effort)
    justify_decision(history, proposal, effort, defects, size, project_id)


if __name__ == "__main__":
    main()
