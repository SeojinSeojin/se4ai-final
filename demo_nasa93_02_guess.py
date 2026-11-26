"""Estimate effort and defects for an example NASA software proposal."""

from heapq import nsmallest
from statistics import median

from demo_marketing_01_remember import read_moot
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE


def main():
    projects = list(read_moot(DATA))
    record, proposal = projects[0]
    size = proposal[SIZE]
    complexity = proposal["cplx"].strip()
    comparable = (
        row for _, row in projects[1:]
        if row[SIZE] is not None and (row["cplx"] or "").strip() == complexity
    )
    peers = nsmallest(5, comparable, key=lambda row: abs(row[SIZE] - size))

    print("Proposal details were unavailable, so this demo uses project "
          f"{record} as an example.")
    print(f"Example scope is {size:g} thousand lines of code at high complexity.")
    print("Estimates use the median of the five closest projects by code size "
          "among other projects with the same complexity.")

    for question, target, label, unit in (
        ("How many staff-months should I budget?", EFFORT, "Budget about", "staff-months"),
        ("How many defects should QA expect?", BUGS, "Plan for about", "defects"),
    ):
        print(f"\n{question}")
        values = [row[target] for row in peers if row[target] is not None]
        if values:
            print(f"{label} {median(values):,.0f} {unit}. "
                  f"The {len(values)} comparable records ranged from "
                  f"{min(values):,g} to {max(values):,g} {unit}.")
        else:
            print("The comparable projects have no recorded results for this estimate.")


if __name__ == "__main__":
    main()
