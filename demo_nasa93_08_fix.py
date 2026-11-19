"""Find the smallest staffing and process changes backed by NASA93 examples."""

from math import log
from pathlib import Path
from statistics import median

import ezr
from demo_nasa93_01_remember import RATINGS
from demo_nasa93_05_blame import LABELS, PEERS
from demo_nasa93_07_choose import SETUP


LEVEL = {rating: index for index, rating in enumerate(RATINGS)}


def recommend(title, example, candidates, outcome, limit, unit):
    print(f"\n{title}")
    print(f"Project {example['idX']} represents a {example['Kloc+']:g}-thousand-line "
          f"project with {RATINGS[example['rely']]} required reliability.")
    print(f"Starting benchmark {outcome(example):,.2f} {unit}. "
          f"Target at most {limit:,.2f} {unit}.")
    if not candidates:
        print("No comparable historical project met this target.")
        return

    def changes(peer):
        return [field for field in SETUP if example[field] != peer[field]]

    def rank(peer):
        fields = changes(peer)
        steps = sum(abs(LEVEL[peer[field]] - LEVEL[example[field]]) for field in fields)
        return len(fields), steps, abs(log(peer["Kloc+"] / example["Kloc+"])), peer["idX"]

    peer = min(candidates, key=rank)
    fields = changes(peer)
    print(f"Closest qualifying setup was project {peer['idX']} "
          f"({peer['Kloc+']:g} thousand lines), with {outcome(peer):,.2f} {unit} "
          "on this comparison.")
    if fields:
        print(f"Match these {len(fields)} staffing or process ratings:")
        for field in fields:
            print(f"  {LABELS[field]} — {RATINGS[example[field]]} → {RATINGS[peer[field]]}")
    else:
        print("The peer already matches all eight setup ratings. "
              "These ratings alone suggest no specific change.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "nasa93dem.csv"))
    names = next(source)
    projects = [dict(zip(names, row)) for row in source]
    projects = [p for p in projects if p["Kloc+"] != "?" and p["Kloc+"] > 0
                and all(p[field] != "?" for field in ("Effort-", "Defects-"))
                and all(p[field] in RATINGS for field in ("rely", *SETUP))]

    def peers(project):
        size = project["Kloc+"]
        return [p for p in projects if p is not project and p["rely"] == project["rely"]
                and size / 2 <= p["Kloc+"] <= size * 2]

    def effort_at_size(project, size):
        return project["Effort-"] * size / project["Kloc+"]

    def defect_rate(project):
        return project["Defects-"] / project["Kloc+"]

    comparable = [(p, peers(p)) for p in projects]
    comparable = [(p, pool) for p, pool in comparable if len(pool) >= 4]
    overruns = []
    for project, pool in comparable:
        size = project["Kloc+"]
        nearest = sorted(pool, key=lambda p: abs(log(p["Kloc+"] / size)))[:PEERS]
        budget = median(effort_at_size(p, size) for p in nearest)
        overruns.append((project["Effort-"] - budget, project, pool, budget))

    print("NASA93 historical examples. Peers had the same required reliability and "
          "between half and twice the example's code size.")
    print("We count changed ratings first, then rating steps as a proxy for cost. "
          "Actual change costs are unavailable.")
    if not overruns:
        print("Too few comparable projects to assess either question.")
        return

    gap, project, pool, budget = max(overruns, key=lambda entry: entry[0])
    if gap > 0:
        def projected_effort(peer):
            return effort_at_size(peer, project["Kloc+"])

        recommend("What is the smallest change to get back within budget?",
                  project, [p for p in pool if projected_effort(p) <= budget],
                  projected_effort, budget, "staff-months")
        print("The example has the largest excess over its working budget. That "
              "budget is the median size-adjusted effort of up to 15 nearest peers.")
    else:
        print("No comparable example exceeded its working budget.")

    project, pool = max(comparable, key=lambda pair: defect_rate(pair[0]))
    ranked = sorted(pool, key=defect_rate)
    limit = defect_rate(ranked[len(ranked) // 4 - 1])
    recommend("What is the cheapest change to match the teams with fewer bugs?",
              project, [p for p in ranked if defect_rate(p) <= limit],
              defect_rate, limit, "recorded defects per 1,000 lines")
    print("The example has the highest defect rate among projects with enough peers. "
          "The target is the lowest quarter of its peers by defect rate.")
    print("\nEach recommendation is based on a past project. Other differences between "
          "projects may explain the results. NASA93 records projects and defects, "
          "so the quality example stands in for a team with repeated releases.")


if __name__ == "__main__":
    main()
