"""Find small planning changes that meet historical NASA effort and quality targets."""

from heapq import nsmallest
from itertools import combinations, product
from statistics import mean, median, quantiles

import ezr
from demo_nasa93_05_blame import LABELS, LEVELS


LOCAL_MATCHES = 3
RATING_ORDER = ("vl", "l", "n", "h", "vh", "xh")
STEPS = {rating: step for step, rating in enumerate(RATING_ORDER)}
MANAGED = ("team", "pmat", "resl", "acap", "pcap", "pcon",
           "apex", "plex", "ltex", "tool", "site", "sced")


def smallest_change(project, options, forecast, qualifies):
    """Minimize changed fields, then rating steps, then forecast staff-months."""
    for count in range(1, len(options) + 1):
        best = None
        for fields in combinations(options, count):
            for edits in product(*fields):
                revised = project.copy()
                steps = 0
                for at, rating in edits:
                    revised[at] = rating
                    steps += STEPS[rating] - STEPS[project[at]]
                outcomes = forecast(revised)
                priority = (steps, *outcomes[:2], edits)
                if qualifies(*outcomes[:2]) and (best is None or priority < best[0]):
                    best = priority, edits, outcomes
        if best is not None:
            return best[1:]
    return None


def advise(projects, example_id, quality=False):
    project_id, size, effort, defects, reliability = map(
        projects.names.index, ("idX", "Kloc+", "Effort-", "Defects-", "rely")
    )
    project = next(row for row in projects.rows if row[project_id] == example_id)
    peers = [
        row for row in projects.rows
        if row is not project and project[reliability] != "?"
        and row[reliability] == project[reliability]
        and all(row[at] != "?" for at in (size, effort, defects))
        and row[size] > 0 and project[size] / 2 <= row[size] <= 2 * project[size]
    ]

    def density(row):
        return row[defects] / row[size]

    def forecast(profile):
        matches = nsmallest(LOCAL_MATCHES, peers,
                            key=lambda row: ezr.xdist(projects, profile, row))
        return mean(row[effort] for row in matches), mean(map(density, matches)), matches

    print(f"  Example uses project {example_id}'s planning ratings and assumes "
          f"{project[size]:g} thousand lines.")
    if len(peers) < LOCAL_MATCHES:
        print("  There are too few comparable projects to recommend a change.")
        return
    print(f"  Compared with {len(peers)} other projects at the same reliability requirement "
          "and between half and twice the example's size.")
    before_effort, before_density, _ = forecast(project)
    if quality:
        target = quantiles(list(map(density, peers)), method="inclusive")[0]
        print(f"  The example recorded {density(project):.2f} defects per 1,000 lines. "
              f"The best quarter of peers starts at {target:.2f} or fewer.")
        print("  A change must also keep forecast effort at or below its starting level.")

        def qualifies(staff_months, defect_rate):
            return defect_rate <= target and staff_months <= before_effort
    else:
        target = median(row[effort] for row in peers)
        print(f"  Using the peer median as the budget, the cap is {target:,.0f} staff-months.")

        def qualifies(staff_months, defect_rate):
            return staff_months <= target

    print(f"  Starting forecast is {before_effort:,.0f} staff-months "
          f"and {before_density:.2f} defects per 1,000 lines.")
    if qualifies(before_effort, before_density):
        print("  The starting forecast already meets the target.")
        return

    options = []
    for col in projects.x:
        if col.txt in MANAGED and project[col.at] in STEPS:
            ratings = {row[col.at] for row in peers}
            upgrades = [(col.at, rating) for rating in RATING_ORDER
                        if rating in ratings and STEPS[rating] > STEPS[project[col.at]]]
            if upgrades:
                options.append(upgrades)
    answer = smallest_change(project, options, forecast, qualifies)
    if answer is None:
        print("  No tested set of rating improvements meets the target.")
        return

    edits, (after_effort, after_density, matches) = answer
    print(f"  Smallest qualifying change affects {len(edits)} "
          f"{'rating' if len(edits) == 1 else 'ratings'}.")
    for at, rating in edits:
        print(f"    Raise {LABELS[projects.names[at]]} from "
              f"{LEVELS[project[at]]} to {LEVELS[rating]}.")
    ids = ", ".join(str(row[project_id]) for row in matches)
    print(f"  Revised forecast is {after_effort:,.0f} staff-months "
          f"and {after_density:.2f} defects per 1,000 lines, based on projects {ids}.")


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    print("What is the smallest change that brings the proposal within budget?")
    advise(projects, 54)
    print("\nWhat is the cheapest change that reaches the best teams' defect rates?")
    advise(projects, 81, quality=True)
    print("\nEach forecast averages the three peers with the closest planning ratings. "
          "The search keeps size and requirements fixed and tries improvements "
          "seen among peers. We use the fewest changed ratings, then the fewest "
          "rating steps, as a proxy for implementation cost. These historical "
          "comparisons estimate what similar projects achieved. The effect and "
          "cost of making the changes remain unknown.")


if __name__ == "__main__":
    main()
