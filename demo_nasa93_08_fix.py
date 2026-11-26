"""Find the smallest historically supported setup changes for two NASA93 examples."""

import csv
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, load_projects
from demo_nasa93_05_blame import LEVELS, RATINGS
from demo_nasa93_07_choose import SETUP_FIELDS, summarize


RATING_STEPS = {level: step for step, level in enumerate(LEVELS)}


def comparison(project, projects, ratings, setups):
    project_id, size, _, _, complexity = project
    reliability = ratings[project_id]["rely"]
    peers = [row for row in projects if row[0] != project_id
             and row[4] == complexity and ratings[row[0]]["rely"] == reliability
             and size / 2 <= row[1] <= size * 2]
    return summarize(peers, setups, size)


def find_fix(baseline, options, outcome, target):
    candidates = []
    for setup, _, effort, defects, peers in options:
        changes = [(field, before, after)
                   for field, before, after in zip(SETUP_FIELDS, baseline, setup)
                   if before != after]
        result = (effort, defects)[outcome]
        if changes and result <= target:
            steps = sum(abs(RATING_STEPS[before] - RATING_STEPS[after])
                        for _, before, after in changes)
            candidates.append((changes, steps, result, peers))
    return min(candidates, key=lambda item: (len(item[0]), item[1], -len(item[3]), item[2]),
               default=None)


def show_fix(fix, unit):
    if fix is None:
        print("No different setup among the comparable projects met this target.")
        return
    changes, steps, estimate, peers = fix
    print("Smallest supported change")
    print(f"  Ratings changed — {len(changes)}. Total levels moved — {steps}.")
    for field, before, after in changes:
        label = RATINGS.get(field, "Team cohesion")
        descriptions = dict(LEVELS, l="compressed") if field == "sced" else LEVELS
        print(f"  Move {label.lower()} from {descriptions[before]} to {descriptions[after]}.")
    ids = ", ".join(row[0] for row in peers)
    print(f"At the example's size, the median for this setup was "
          f"{estimate:,.1f} {unit} (historical project IDs {ids}).")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        ratings = {row["idX"].strip(): {key: value.strip() for key, value in row.items()}
                   for row in csv.DictReader(source)}
    setups = {pid: tuple(row[field] for field in SETUP_FIELDS)
              for pid, row in ratings.items()}
    projects = [row for row in load_projects() if None not in row[1:4] and row[1] > 0
                and row[4] in LEVELS and ratings[row[0]]["rely"] in LEVELS
                and all(level in LEVELS for level in setups[row[0]])]
    print("No proposal or team was specified, so these examples use two NASA93 projects. "
          "Each uses other projects with the same "
          "complexity and required reliability, between half and twice its size. "
          "Effort and defects are scaled in proportion to code size.")

    for outcome, title, project_id, unit in (
        (0, "What is the smallest change that fits the budget?", "52", "staff-months"),
        (1, "What is the cheapest change toward the best defect results?", "13", "defects"),
    ):
        project = next(row for row in projects if row[0] == project_id)
        options = comparison(project, projects, ratings, setups)
        peer_results = [row[outcome + 2] for option in options for row in option[-1]]
        target = (median(peer_results) if outcome == 0
                  else quantiles(peer_results, method="inclusive")[0])
        target_label = "assumed budget (peer median)" if outcome == 0 else "best-quarter cutoff"
        print(f"\n{title}")
        print(f"Example project {project_id} delivered {project[1]:g} thousand lines "
              f"and recorded {project[outcome + 2]:,.1f} {unit}. "
              f"The {target_label} is {target:,.1f} {unit} across {len(peer_results)} peers.")
        show_fix(find_fix(setups[project_id], options, outcome, target), unit)

    print("\nChange cost is approximated by the number of ratings changed, then "
          "the number of levels moved. The archive has no intervention prices or "
          "team histories. These are historical comparisons, and other project "
          "differences may explain the results.")


if __name__ == "__main__":
    main()
