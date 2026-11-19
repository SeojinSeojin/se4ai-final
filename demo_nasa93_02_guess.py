"""Estimate effort and defects for a proposed NASA software project."""

from demo_marketing_02_guess import estimate
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE, read_customers


def main():
    planned_size = 25  # Thousands of lines of code for the example proposal.
    proposal = {SIZE: planned_size}
    history = [row for _, row in read_customers(DATA)]
    effort = estimate(history, proposal, (SIZE,), EFFORT)
    defects = estimate(history, proposal, (SIZE,), BUGS)

    print(f"With no project size supplied, assume {planned_size:,},000 lines of code.")
    print("Each estimate averages the recorded results of up to 25 past projects closest in size.")
    if effort is None:
        print("Budget: No historical effort figures are available.")
    else:
        print(f"Budget about {effort:,.0f} staff-months as a starting estimate.")
    if defects is None:
        print("QA: No historical defect counts are available.")
    else:
        print(f"For QA planning, expect about {defects:,.0f} recorded defects.")


if __name__ == "__main__":
    main()
