"""Explain a NASA93 budget decision with the projects behind the estimates."""

from random import Random
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_02_guess import nearest_projects
from demo_nasa93_04_flow import HOLDOUT_SIZE, OUTCOMES, STARTING_PROJECTS, review


def show_peers(peers, lines):
    print(f"  {'CSV line':>8} {'1,000s of lines':>16} {'Staff-months':>14} {'Defects':>10}")
    for row in peers:
        effort = "missing" if row[EFFORT] is None else f"{row[EFFORT]:,.1f}"
        defects = "missing" if row[DEFECTS] is None else f"{row[DEFECTS]:,.0f}"
        print(f"  {lines[id(row)]:8d} {row[SIZE]:16,.1f} {effort:>14} {defects:>10}")


def main():
    records = list(load_customers(DATA))
    lines = {id(row): line for line, row in records}
    Random(93).shuffle(records)
    sized_lines = [line for line, row in records if row[SIZE] is not None]
    holdout = set(sized_lines[:HOLDOUT_SIZE])
    arrivals = [row for line, row in records if line not in holdout]
    history = arrivals[:STARTING_PROJECTS]
    benchmark = [
        [row[outcome] / row[SIZE] for row in history if row[SIZE] and row[outcome] is not None]
        for outcome in OUTCOMES
    ]
    if not all(benchmark):
        print("Too few historical outcomes to set planning limits for effort and defects.")
        return
    rates = tuple(map(median, benchmark))

    for proposal in arrivals[STARTING_PROJECTS:]:
        size = proposal[SIZE]
        if review(history, size, rates).startswith("Reject"):
            break
        history.append(proposal)
    else:
        print("No proposal in the historical replay exceeded both planning limits.")
        return

    effort_peers = nearest_projects(history, size, EFFORT)
    defect_peers = nearest_projects(history, size, DEFECTS)
    efforts = [row[EFFORT] for row in effort_peers]
    defects = [row[DEFECTS] for row in defect_peers]
    effort_limit, defect_limit = (size * rate for rate in rates)

    print(f"Budget review for a proposal of {size:,.1f} thousand lines of code "
          f"(NASA93 CSV line {lines[id(proposal)]}).")
    print("In this shuffled replay, each decision uses only projects already reviewed.")
    print("The demo limits use the median effort and defect rates per thousand lines "
          f"from the first {STARTING_PROJECTS} projects, scaled to the proposed size.")

    print("\nWhy do we expect this project to be expensive?")
    print(f"The five closest projects by code size took {min(efforts):,.1f} to "
          f"{max(efforts):,.1f} staff-months. The middle result was "
          f"{median(efforts):,.1f}, about {median(efforts) - effort_limit:,.1f} "
          f"staff-months above the {effort_limit:,.1f} planning limit.")
    print("The estimate reflects what similarly sized projects actually took.")

    print("\nWhy reject this proposal, and how did the closest projects turn out?")
    print(f"Recommend rejecting the proposal as submitted. The effort estimate and "
          f"the estimate of {median(defects):,.0f} recorded defects both exceed their "
          f"planning limits ({effort_limit:,.1f} staff-months and {defect_limit:,.1f} defects).")
    print("Closest projects by code size, with their recorded outcomes "
          "(CSV line numbers include the header).")
    if effort_peers == defect_peers:
        show_peers(effort_peers, lines)
    else:
        print("Projects used for the effort estimate")
        show_peers(effort_peers, lines)
        print("Projects used for the defect estimate")
        show_peers(defect_peers, lines)


if __name__ == "__main__":
    main()
