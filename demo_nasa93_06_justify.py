"""Explain an expensive proposal and show the historical evidence for rejection."""

from heapq import nsmallest
from random import Random
from statistics import mean, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS
from demo_nasa93_01_remember import DATA, RATINGS
from demo_nasa93_02_guess import model
from demo_nasa93_04_flow import GOALS, advice
from demo_nasa93_05_blame import LABELS


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    project_id, effort, defects = map(header.index, ("idX", *GOALS))
    projects = [row for row in source if row[effort] != "?" and row[defects] != "?"]
    Random(42).shuffle(projects)
    examples, past = projects[:13], projects[13:]
    history = ezr.Tbl([header, *past])
    predict = model(header, past, [col.txt for col in history.x], GOALS)

    limits = []
    for at in (effort, defects):
        values = [row[at] for row in past]
        _, median, upper = quantiles(values, method="inclusive")
        limits.append((min((median + mean(values)) / 2, upper), upper))
    effort_limit, defect_limit = [upper for _, upper in limits]

    print("Why is this proposal expected to be expensive?")
    print(f"We replay completed projects as proposals. Estimates average the recorded "
          f"outcomes of the {NEIGHBORS} closest projects in a separate history of "
          f"{len(past)} projects. We match on known proposal ratings.")
    print(f"For this demo, reject if estimated effort exceeds {effort_limit:,.0f} "
          f"staff-months or estimated defects exceed {defect_limit:,.0f}. "
          "These are the historical upper quartiles.")

    scored = [(predict(row), row) for row in examples]
    expensive = [(estimates, row) for estimates, row in scored
                 if advice(estimates, limits) == "Reject" and estimates[0] > effort_limit]
    if not expensive:
        print("No held-out proposal exceeded the effort cutoff.")
        return
    (staff, bugs), proposal = max(expensive, key=lambda item: item[0][0])
    print(f"  Project {proposal[project_id]} is estimated at {staff:,.0f} staff-months "
          f"and {bugs:,.0f} defects. The effort estimate is "
          f"{staff - effort_limit:,.0f} staff-months above the rejection cutoff.")

    known = [col for col in history.x if proposal[col.at] != "?"]
    changes = []
    for col in known:
        without_rating = proposal.copy()
        without_rating[col.at] = "?"
        reduced, _ = predict(without_rating)
        if reduced < staff:
            changes.append((staff - reduced, col.txt, proposal[col.at], reduced))
    for drop, name, rating, reduced in sorted(changes, reverse=True)[:3]:
        print(f"  The proposal's {LABELS[name]} is {RATINGS.get(rating, rating)}. "
              f"Leaving that rating out brings the estimate to {reduced:,.0f} "
              f"staff-months, about {drop:,.0f} lower.")
    if changes:
        print("  Leaving out a rating changes which past projects inform the estimate. "
              "These differences measure how the estimate depends on the ratings.")
    else:
        print("  Leaving out individual ratings did not lower the effort estimate.")

    print(f"\nHow did the closest past projects turn out for rejected proposal {proposal[project_id]}?")
    matching = ezr.o(x=known)
    neighbors = nsmallest(
        NEIGHBORS, past, key=lambda row: ezr.xdist(matching, proposal, row)
    )
    over_effort = sum(row[effort] > effort_limit for row in neighbors)
    over_defects = sum(row[defects] > defect_limit for row in neighbors)
    print(f"Among the {len(neighbors)} projects used for the estimate, "
          f"{over_effort} exceeded the effort cutoff and {over_defects} exceeded "
          "the defect cutoff.")
    print("The five closest projects are listed in order of similarity, with actual outcomes.")
    for row in neighbors[:5]:
        matches = sum(row[col.at] == proposal[col.at] for col in known)
        print(f"  Project {row[project_id]} | {matches}/{len(known)} ratings match | "
              f"{row[effort]:,.1f} staff-months | {row[defects]:,g} defects")


if __name__ == "__main__":
    main()
