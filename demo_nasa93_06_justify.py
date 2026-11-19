"""Explain an effort estimate and show the evidence behind a proposal rejection."""

from heapq import nsmallest
from pathlib import Path
from statistics import mean, median, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS
from demo_nasa93_02_guess import OUTCOMES, show_estimates
from demo_nasa93_04_flow import review
from demo_nasa93_05_blame import LABELS, RATINGS


def closest(history, proposal):
    return nsmallest(NEIGHBORS, history.rows,
                     key=lambda peer: ezr.xdist(history, proposal, peer))


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    project_id, year, size, effort, defects = map(
        table.names.index, ("idX", "YearX", "Kloc+", *OUTCOMES)
    )
    # Replay a 1984 project whose estimate exceeds the effort cutoff.
    proposal = next(row for row in table.rows if row[project_id] == 51)
    history = ezr.clone(table, [
        row for row in table.rows if row[year] < proposal[year]
        and all(row[at] != "?" for at in (effort, defects))
    ])
    ratings = [(col, label) for col, label in zip(history.x, LABELS, strict=True)
               if proposal[col.at] != "?"]
    # Use recorded code size as a stand-in for the proposal's planned size.
    history.x = [col for col, _ in ratings]
    if proposal[size] != "?":
        history.x.append(history.cols[size])

    peers = closest(history, proposal)
    estimates = tuple(mean(peer[at] for peer in peers) for at in (effort, defects))
    limits = [quantiles([row[at] for row in history.rows], method="inclusive")[1:]
              for at in (effort, defects)]
    effort_limit, defect_limit = (upper for _, upper in limits)

    print(f"NASA93 budget review for sample proposal {proposal[project_id]} "
          f"({proposal[year]})")
    print(f"  We use the {len(peers)} closest of {len(history.rows)} earlier projects, "
          "matched by code size and available project ratings. "
          "This replay uses recorded size as the planned size. "
          "The estimates are averages of their recorded outcomes.")

    print("\nWhy is the staffing estimate high?")
    show_estimates(*estimates)
    print(f"  The average exceeds the historical effort cutoff of {effort_limit:,.1f} "
          "staff-months. The typical match took "
          f"{median(peer[effort] for peer in peers):,.1f} staff-months (the median).")
    print("  These ratings made the biggest difference to the estimate when tested alone.")
    effects = []
    for col, label in ratings:
        typical = ezr.mid(col)
        if typical in ("?", proposal[col.at]):
            continue
        scenario = proposal.copy()
        scenario[col.at] = typical
        revised = mean(peer[effort] for peer in closest(history, scenario))
        if revised < estimates[0]:
            effects.append((revised, label, proposal[col.at], typical))
    for revised, label, actual, typical in sorted(effects)[:3]:
        print(f"  {label} is rated {RATINGS[actual]}. Using the most common historical "
              f"rating ({RATINGS[typical]}) gives {revised:,.1f} staff-months.")
    print("  Each rating change brings a different set of projects into the estimate. "
          "These comparisons show what drives the estimate, and actual staffing "
          "needs could differ.")

    decision = review(estimates, limits)
    print(f"\nRecommendation for this replay — {decision}")
    print(f"  Reject if either estimate exceeds the historical top-quarter cutoff "
          f"({effort_limit:,.1f} staff-months or {defect_limit:,.0f} recorded defects). "
          "This proposal crosses the staffing cutoff, and its defect estimate "
          "is below the defect cutoff.")
    print(f"  The five closest projects, in order of similarity "
          f"(proposal size {proposal[size]:g} thousand lines):")
    for peer in peers[:5]:
        print(f"    Project {peer[project_id]} ({peer[year]}) — "
              f"{peer[size]:g} thousand lines, {peer[effort]:,.1f} staff-months, "
              f"{peer[defects]:,} recorded defects.")
    above = sum(peer[effort] > effort_limit for peer in peers)
    print(f"  Across all {len(peers)} matches, {above} exceeded the staffing cutoff.")
    print(f"  The held-out project actually took {proposal[effort]:,.1f} staff-months "
          f"and recorded {proposal[defects]:,} defects, both below the screening cutoffs.")


if __name__ == "__main__":
    main()
