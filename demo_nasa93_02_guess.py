"""Estimate effort and defects for an example NASA software proposal."""

from math import ceil

import ezr
from demo_marketing_02_guess import estimate
from demo_nasa93_01_remember import DATA


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    example, *history = table.rows
    features = tuple(table.names[col.at] for col in table.x)
    proposal = ["?"] * len(table.names)
    for col in table.x:
        proposal[col.at] = example[col.at]

    (effort, defects), count = estimate(
        table.names, history, proposal, features, ("Effort-", "Defects-"),
    )

    print("No proposal details were supplied. This example uses the planning")
    print("ratings from the first NASA project in the file as the proposed profile.")
    print(f"The estimates average the outcomes of {count} other projects with similar ratings.")
    print(f"Budget about {ceil(effort):,} staff-months of software effort.")
    print(f"Plan for about {round(defects):,} software defects when sizing the QA team.")


if __name__ == "__main__":
    main()
