"""Explain a budget estimate and a screening decision for a held-out project."""

from pathlib import Path
from statistics import median, quantiles

import ezr


RATINGS = {
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required software reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reuse",
    "docu": "documentation requirements",
    "time": "pressure to meet runtime limits",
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
    "sced": "required development schedule rating",
}
LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high", "?": "unknown",
}
PROPOSAL_ID = 90
PEER_COUNT = 5


def num(value):
    return f"{value:,.1f}" if value != "?" else "unknown"


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    data = ezr.Tbl(ezr.csv(str(path)))
    project, size, effort, defects = (
        data.names.index(name)
        for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    proposal = next(row for row in data.rows if row[project] == PROPOSAL_ID)
    history = ezr.clone(data, [row for row in data.rows if row is not proposal])

    # Fit the explanation tree on effort alone. Keep the original predictor roles.
    effort_header = [
        name + "X" if name.endswith(("+", "-")) and at != effort else name
        for at, name in enumerate(data.names)
    ]
    cost_data = ezr.Tbl([
        effort_header, *(row for row in history.rows if row[effort] != "?")
    ])
    node = ezr.tree(cost_data, cost_data.rows)
    baseline = median(row[effort] for row in node.rows)

    print(f"Budget review for proposal {proposal[project]}")
    print("This rehearsal uses an archived project as the proposal and hides its outcomes.")
    print()
    print("1. Why the effort estimate is high")
    print(f"The typical archived project took {num(baseline)} staff-months (median).")
    while node.kids:
        label = RATINGS[data.names[node.at]]
        actual = LEVELS[proposal[node.at]]
        split = LEVELS[node.v]
        chosen = node.go(proposal)
        node = node.kids[0 if chosen else 1]
        typical = median(row[effort] for row in node.rows)
        if actual == "unknown":
            condition = f"{label} is unknown and falls outside the {split} group"
        elif chosen:
            condition = f"{label} is {actual}"
        else:
            condition = f"{label} is {actual}, outside the {split} group"
        print(f"  The proposal's {condition}. In that group, {len(node.rows)} projects "
              f"typically took {num(typical)} staff-months.")
    estimate = median(row[effort] for row in node.rows)
    low, high = min(row[effort] for row in node.rows), max(row[effort] for row in node.rows)
    print(f"Budget estimate: {num(estimate)} staff-months. The final group ranged "
          f"from {num(low)} to {num(high)}.")
    print("The estimate reflects an association in the archive. The wide range shows "
          "how much effort varied even among projects in the final group.")
    print()

    print("2. Recommendation and the closest past projects")
    ranked = sorted(
        ((ezr.xdist(history, proposal, row), row) for row in history.rows),
        key=lambda pair: (pair[0], pair[1][project]),
    )
    # Include every project tied at the cutoff so IDs do not affect the evidence.
    cutoff = ranked[min(PEER_COUNT, len(ranked)) - 1][0]
    peers = [(distance, row) for distance, row in ranked if distance <= cutoff]
    effort_limit, defect_limit = (
        quantiles([row[at] for row in history.rows if row[at] != "?"], n=4,
                  method="inclusive")[2]
        for at in (effort, defects)
    )
    peer_effort = [row[effort] for _, row in peers if row[effort] != "?"]
    peer_defects = [row[defects] for _, row in peers if row[defects] != "?"]
    high_defect_count = sum(value > defect_limit for value in peer_defects)
    reject = (peer_effort and median(peer_effort) > effort_limit
              and high_defect_count > 0)
    print("Recommendation: reject as submitted." if reject else
          "Recommendation: the comparison does not trigger rejection.")
    print(f"For this rehearsal, reject if typical peer effort exceeds the archive's "
          f"75th percentile ({num(effort_limit)} staff-months) and at least one peer "
          f"exceeds the archive's 75th percentile for defects ({num(defect_limit)}).")
    if peer_effort and peer_defects:
        print(f"Peer medians were {num(median(peer_effort))} staff-months "
              f"and {num(median(peer_defects))} defects. "
              f"{high_defect_count} of {len(peer_defects)} peers with defect records "
              "exceeded the defect threshold.")
    print(f"Closest {len(peers)} projects, including any ties at the cutoff. "
          "Similarity uses the proposal ratings only.")
    print(" Project  Ratings different or unknown  Staff-months    Defects   1,000 lines")
    for _, row in peers:
        gaps = sum(ezr.gap(col, proposal[col.at], row[col.at]) for col in history.x)
        print(f"{row[project]:8}  {gaps:28.0f}  {num(row[effort]):12}  "
              f"{num(row[defects]):>9}  {num(row[size]):>12}")


if __name__ == "__main__":
    main()
