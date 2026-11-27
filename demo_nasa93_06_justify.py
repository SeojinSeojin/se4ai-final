"""Explain a NASA93 budget estimate and show the precedents for a rejection."""

from statistics import median

from demo_marketing_02_guess import make_neighbor_finder
from demo_nasa93_01_remember import (
    DATA, DEFECTS, HIGH_COMPLEXITY, OTHER_COMPLEXITY, SIZE, read_moot,
)
from demo_nasa93_04_flow import FEATURES, STARTING_HISTORY, TARGETS, decision
from demo_nasa93_05_blame import LEVELS


def profile(row):
    size = "size unknown" if row[SIZE] is None else f"{row[SIZE]:g} thousand lines of code"
    complexity = LEVELS.get((row["cplx"] or "").strip(), "unknown")
    return f"{size}, rated complexity {complexity}"


def main():
    projects = []
    for record, row in enumerate(read_moot(DATA), start=1):
        complexity = (row["cplx"] or "").strip()
        higher = int(complexity in HIGH_COMPLEXITY) if complexity in (
            HIGH_COMPLEXITY | OTHER_COMPLEXITY
        ) else None
        projects.append(dict(row, record=record, higher_complexity=higher))

    history = projects[:STARTING_HISTORY]
    by_record = {row["record"]: row for row in history}
    baseline = [
        median(row[target] / row[SIZE] for row in history
               if row[SIZE] and row[target] is not None)
        for target in TARGETS
    ]
    finders = [make_neighbor_finder(history, FEATURES, target) for target in TARGETS]

    print(f"This example uses the first {len(history)} NASA93 records as history "
          "and treats a later record as a new proposal. Record numbers count data "
          "rows after the header.")
    for proposal in projects[STARTING_HISTORY:]:
        size = proposal[SIZE]
        if not size or proposal["higher_complexity"] is None:
            continue
        matches = [find(proposal) for find in finders]
        if not all(matches):
            continue
        estimates = [median(value for _, _, value in group) for group in matches]
        benchmarks = [size * rate for rate in baseline]
        if decision(estimates, size, baseline) == "Reject" and estimates[0] > 1.2 * benchmarks[0]:
            break
    else:
        print("No held-out project met the trial rejection rule on effort.")
        return

    effort, defects = estimates
    effort_budget, defect_budget = benchmarks
    effort_matches = matches[0]
    high_group = "high through extra high" if proposal["higher_complexity"] else "nominal or lower"
    same_group = sum(by_record[record]["higher_complexity"] == proposal["higher_complexity"]
                     for _, record, _ in effort_matches)

    print("\nWhy do we expect this proposal to be expensive?")
    print(f"Proposal record {proposal['record']} calls for {profile(proposal)}.")
    print(f"Plan for about {effort:,.1f} staff-months, "
          f"{effort / effort_budget - 1:.0%} above the usual {effort_budget:,.1f} "
          "for that amount of code. The benchmark uses the historical median "
          "staff-months per thousand lines.")
    print(f"We compare projects by code size and complexity group. "
          f"Of the {len(effort_matches)} closest projects with effort recorded, "
          f"{same_group} had complexity in the same group ({high_group}). "
          f"The middle effort in that set was {effort:,.1f} staff-months.")
    print("Those projects show what comparable work took. The records alone do "
          "not establish why individual projects took longer.")

    print("\nWhy reject it, and how did the closest past projects turn out?")
    print(f"Reject as submitted. The trial rule rejects when projected effort or defects "
          f"exceed 120% of the size-based benchmark. Effort exceeds the "
          f"{1.2 * effort_budget:,.1f} staff-month limit. The defect estimate is "
          f"{defects:,.0f} against a limit of {1.2 * defect_budget:,.0f}.")
    closest = effort_matches[:5]
    over_limit = sum(value > 1.2 * effort_budget for _, _, value in closest)
    print(f"{over_limit} of the {len(closest)} closest projects used more staff-months "
          "than this proposal's trial limit. Here they are in order of similarity.")
    for _, record, actual_effort in closest:
        past = by_record[record]
        actual_defects = past[DEFECTS]
        quality = ("defect estimate unavailable" if actual_defects is None
                   else f"{actual_defects:,.0f} estimated defects")
        print(f"- Record {record} ({profile(past)}) used {actual_effort:,.1f} "
              f"staff-months and had {quality}.")
    print("The dataset gives expert defect estimates. Shipped bug counts are unavailable.")


if __name__ == "__main__":
    main()
