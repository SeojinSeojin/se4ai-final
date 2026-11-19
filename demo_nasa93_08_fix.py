"""Find minimum-change plans among comparable NASA93 projects."""

from pathlib import Path
from statistics import quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
LEVERS = {
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
RATINGS = dict(zip(("vl", "l", "n", "h", "vh", "xh"),
                   ("very low", "low", "nominal", "high", "very high", "extra high")))
RATING_STEPS = {rating: step for step, rating in enumerate(RATINGS)}


def scaled(row, source, size, outcome):
    return source[outcome] * row[size] / source[size]


def plans(table, baseline, size, effort, defects):
    """Transfer outcomes per KLOC from observed profiles with matching constraints."""
    editable = [col for col in table.x if col.txt in LEVERS]
    fixed = [col.at for col in table.x if col.txt not in LEVERS]
    for peer in table.rows:
        if peer is baseline or any(peer[at] == "?" for at in (size, effort, defects)):
            continue
        if not 0.5 <= peer[size] / baseline[size] <= 2:
            continue
        if any(peer[at] == "?" or peer[at] != baseline[at] for at in fixed):
            continue
        if any(row[col.at] not in RATINGS for col in editable for row in (baseline, peer)):
            continue
        changes = [(col.txt, baseline[col.at], peer[col.at]) for col in editable
                   if baseline[col.at] != peer[col.at]]
        if changes:
            yield (peer, changes, scaled(baseline, peer, size, effort),
                   scaled(baseline, peer, size, defects))


def change_cost(plan):
    return sum(abs(RATING_STEPS[old] - RATING_STEPS[new])
               for _, old, new in plan[1])


def report(plan, project_id):
    if plan is None:
        print("  No comparable historical profile met the target.")
        return
    peer, changes, effort, defects = plan
    print(f"  Closest qualifying change set (historical project {peer[project_id]}):")
    for name, old, new in changes:
        print(f"    {LEVERS[name].capitalize()}: {RATINGS[old]} → {RATINGS[new]}")
    print(f"  Estimated outcome: {effort:.1f} staff-months and {defects:,.0f} defects.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    project_id, size, effort, defects = (
        table.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    projects = {row[project_id]: row for row in table.rows}
    proposal, team = projects[10], projects[16]
    cap = 60
    best_density = quantiles(
        [row[defects] / row[size] for row in table.rows
         if row is not team and row[defects] != "?" and row[size] != "?" and row[size] > 0],
        n=4, method="inclusive",
    )[0]
    defect_target = best_density * team[size]

    print("NASA93 budget and quality review")
    print("Historical projects 10 and 16 stand in for the proposal and the team.")
    print("Estimates use historical effort and defects per thousand lines of code.")
    print("Comparisons match project constraints, with historical sizes within a factor")
    print("of two of the baseline. Each estimate comes from a single observed project.")
    print()

    print("1. What is the smallest change that brings the proposal under budget?")
    print(f"  Proposal: {proposal[size]:g} thousand lines, {proposal[effort]:g} staff-months "
          f"against an assumed cap of {cap}.")
    budget_plan = min(
        (plan for plan in plans(table, proposal, size, effort, defects) if plan[2] <= cap),
        key=lambda plan: (len(plan[1]), change_cost(plan), plan[3], plan[2]),
        default=None,
    )
    report(budget_plan, project_id)
    if budget_plan:
        print(f"  Estimated savings: {proposal[effort] - budget_plan[2]:.1f} staff-months. "
              f"Defects rise from {proposal[defects]:,} to about {budget_plan[3]:,.0f}."
              if budget_plan[3] > proposal[defects]
              else f"  Estimated savings: {proposal[effort] - budget_plan[2]:.1f} staff-months.")
    print()

    print("2. What is the cheapest change that brings the team up to top-tier quality?")
    print(f"  Team baseline: {team[defects]:,} defects over {team[size]:g} thousand lines.")
    print(f"  Top-tier target: {best_density:.1f} defects per thousand lines (best historical")
    print(f"  quartile), or about {defect_target:,.0f} defects at this size, within "
          f"{team[effort]:g} staff-months.")
    print("  With no prices for interventions, each step on the rating scale counts equally.")
    quality_plan = min(
        (plan for plan in plans(table, team, size, effort, defects)
         if plan[3] <= defect_target and plan[2] <= team[effort]),
        key=lambda plan: (change_cost(plan), len(plan[1]), plan[2], plan[3]),
        default=None,
    )
    report(quality_plan, project_id)
    if quality_plan:
        print(f"  Total change: {change_cost(quality_plan)} rating steps. Estimated reduction: "
              f"{team[defects] - quality_plan[3]:,.0f} defects.")
    print("\nHistorical comparisons support these estimates. Actual savings and the cost of")
    print("changing staffing, training, or tools would need separate validation.")


if __name__ == "__main__":
    main()
