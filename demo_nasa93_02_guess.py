"""Estimate effort and defects for a proposed NASA software project."""

from demo_marketing_02_guess import nearest
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers, summarize

PLANNED_KLOC = 50
COMPLEXITY = "h"
PEER_COUNT = 5


def main():
    proposal = {SIZE: PLANNED_KLOC}
    history = [
        row for _, row in customers(DATA)
        if row[SIZE] is not None and (row["cplx"] or "").strip() == COMPLEXITY
    ]

    print(f"Planning assumption for this proposal: {PLANNED_KLOC:,},000 lines of code "
          "and high complexity.")
    for target, action, units, precision in (
        (EFFORT, "Budget", "staff-months", ",.1f"),
        (DEFECTS, "Plan QA for", "defects", ",.0f"),
    ):
        peers = nearest(proposal, history, (SIZE,), target)[:PEER_COUNT]
        if peers:
            estimate = summarize(peers, lambda row: row[target], precision)
            print(f"{action} about {estimate} {units}.")
            print(f"  This is the median for the {len(peers)} closest projects by code size "
                  "with the same complexity and a recorded result.")
        else:
            print(f"No historical estimate available for {units} at this complexity.")


if __name__ == "__main__":
    main()
