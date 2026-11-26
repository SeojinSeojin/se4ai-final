"""Compare NASA93 effort estimates and benchmark staffing advice."""

import csv
from math import isfinite
from statistics import mean, median

from demo_nasa93_01_remember import DATA, load_projects
from demo_nasa93_02_guess import similar_projects
from demo_nasa93_05_blame import LEVELS
from demo_nasa93_07_choose import SETUP_FIELDS
from demo_nasa93_08_fix import comparison


def race_effort(projects):
    size_errors, peer_errors = [], []
    fallbacks = 0
    for project_id, size, effort, _, complexity in projects:
        history = [row for row in projects if row[0] != project_id]
        size_only = size * median(row[2] / row[1] for row in history)
        peers = similar_projects(size, complexity, history) if complexity in LEVELS else []
        estimate = median(row[2] for row in peers) if peers else size_only
        fallbacks += not peers
        size_errors.append(abs(size_only - effort))
        peer_errors.append(abs(estimate - effort))

    baseline, advice = mean(size_errors), mean(peer_errors)
    answer = "Yes" if advice < baseline else "No, it tied" if advice == baseline else "No"
    print("Does the effort estimate beat the code-size rule?")
    print(f"{answer}. Average absolute error was {advice:,.1f} staff-months for the "
          f"size-and-complexity estimate versus {baseline:,.1f} for size alone.")
    print(f"Each of {len(projects)} projects was tested using only the other projects. "
          "The size rule multiplies recorded size by the historical median staff-months "
          "per thousand lines. The peer estimate takes the median effort of up to five "
          "projects with the same complexity and closest proportional sizes. "
          f"It used the size rule as a fallback on {fallbacks} projects.")
    print("Recorded size stands in for planned size in this archive.")


def race_staffing(projects, ratings):
    setups = {pid: tuple(row[field] for field in SETUP_FIELDS)
              for pid, row in ratings.items()}
    projects = [row for row in projects if row[3] is not None and row[3] >= 0
                and row[4] in LEVELS and ratings[row[0]]["rely"] in LEVELS
                and all(level in LEVELS for level in setups[row[0]])]

    def top(project_id):
        row = ratings[project_id]
        return row["acap"] == row["pcap"] == "vh"

    top_projects = [row for row in projects if top(row[0])]
    alternatives = [row for row in projects if not top(row[0])]
    differences = []
    print("\nIs the setup advice better than always assigning top-rated people?")
    print("The archive cannot establish that. Here is the historical benchmark, "
          "using very high analyst and programmer ratings to define top-rated staffing.")
    for project in top_projects:
        pid, size, effort, defects, _ = project
        options = comparison(project, alternatives, ratings, setups)
        if not options:
            continue
        # Use the typical comparable alternative's effort as the planning cap.
        cap = median(peer[2] for option in options for peer in option[-1])
        _, _, advised_effort, advised_defects, peers = min(
            (option for option in options if option[2] <= cap),
            key=lambda option: (option[3], option[2], -len(option[-1])),
        )
        differences.append((advised_effort - effort, advised_defects - defects))
        print(f"  Project {pid} | top-rated {effort:,.1f} staff-months and {defects:,} "
              f"defects | suggested setup {advised_effort:,.1f} and "
              f"{advised_defects:,.0f} (from {len(peers)} comparable projects)")
    print(f"Comparable alternatives were available for {len(differences)} of "
          f"{len(top_projects)} top-rated projects.")
    if differences:
        both = sum(effort < 0 and defects < 0 for effort, defects in differences)
        print(f"The suggested setup had lower historical benchmarks on both measures "
              f"in {both} of those {len(differences)} comparisons.")
    print("Alternatives match complexity and required reliability and come from projects "
          "between half and twice the original size. Effort and defects are scaled to "
          "the original size. The advice picks the lowest median defects among setups "
          "within the comparable projects' median effort. The same alternative outcomes "
          "were used to pick and describe the setups, and other project differences can "
          "affect the comparison.")


def main():
    projects = [row for row in load_projects()
                if all(value is not None and isfinite(value) and value > 0
                       for value in row[1:3])]
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        ratings = {row["idX"].strip(): {key: value.strip() for key, value in row.items()}
                   for row in csv.DictReader(source)}
    race_effort(projects)
    race_staffing(projects, ratings)


if __name__ == "__main__":
    main()
