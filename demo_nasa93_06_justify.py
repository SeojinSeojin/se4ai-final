"""Explain a NASA software budget recommendation using completed projects."""

from random import Random

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_moot
from demo_nasa93_04_flow import NEIGHBORS, OUTCOMES, REJECT_RATIO, advise, planning_model


def main():
    projects = [(record, row) for record, row in load_moot(DATA) if row.get(SIZE, 0) > 0]
    Random(42).shuffle(projects)
    split = max(1, len(projects) // 5)
    proposals = projects[:split]
    completed = [(record, row) for record, row in projects[split:]
                 if all(key in row for key in OUTCOMES)]
    if len(completed) < NEIGHBORS:
        print(f"At least {NEIGHBORS} completed projects are needed for this screening example.")
        return

    history = [row for _, row in completed]
    estimate, benchmarks = planning_model(history)
    closest = find_neighbors(history, (SIZE,), neighbors=NEIGHBORS)
    record_by_row = {id(row): record for record, row in completed}

    # Find an example where projected effort alone warrants rejection.
    for record, proposal in proposals:
        size = proposal[SIZE]
        typical_effort = benchmarks[0] * size
        effort, defects = estimate(proposal)
        if effort > REJECT_RATIO * typical_effort:
            break
    else:
        print("No proposal in the held-out sample crossed the effort rejection threshold.")
        return

    matches = closest(proposal)
    over = sum(row[EFFORT] > typical_effort for row in matches)
    print("NASA software budget screening example")
    print("A fixed shuffle sets aside one fifth of the records as example proposals.")
    print("We use recorded code size as proposed size and estimate from the remaining projects.")
    print("Project numbers are CSV data-row numbers, starting at 1 below the header.")

    print(f"\nWhy would proposal {record} be expensive?")
    print(f"At {size:,.1f} thousand lines, its staffing estimate is {effort:,.1f} staff-months, "
          f"{effort / typical_effort - 1:.0%} above the {typical_effort:,.1f} staff-month benchmark.")
    print("The benchmark applies the historical median effort per 1,000 lines to this proposal's size.")
    print(f"The estimate is the middle of the effort figures from the {len(matches)} closest "
          f"projects by code size. {over} of them used more staff-months than this benchmark.")
    print("The comparison uses code size. It gives a staffing estimate without identifying "
          "which project conditions drove the effort.")

    print(f"\nWhy recommend rejecting proposal {record}?")
    print(f"The screening rule recommends rejection if estimated effort or defects exceed "
          f"their size-based benchmark by more than {REJECT_RATIO - 1:.0%}.")
    print(advise(proposal, estimate, benchmarks))
    print(f"The effort estimate exceeds the rejection threshold of "
          f"{REJECT_RATIO * typical_effort:,.1f} staff-months.")
    print(f"The defect estimate of {defects:,.1f} is the median of the recorded counts below.")
    print(f"\nThe {len(matches)} closest completed projects by code size, closest first")
    print(f"{'Project':>7}  {'1,000 lines':>12}  {'Staff-months':>12}  {'Recorded defects':>16}")
    for row in matches:
        print(f"{record_by_row[id(row)]:>7}  {row[SIZE]:>12,.1f}  "
              f"{row[EFFORT]:>12,.1f}  {row[DEFECTS]:>16,.0f}")


if __name__ == "__main__":
    main()
