"""Estimate effort and defects from similar historical NASA93 projects."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import closest_customers


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    example, *history = source.rows
    size = "Kloc+"
    targets = ("Effort-", "Defects-")
    inputs = {col.txt for col in source.x if example[col.at] != "?"}
    planned_size = example[source.names.index(size)]
    if planned_size != "?":
        inputs.add(size)

    _, (effort_col, defect_col), neighbors = closest_customers(
        source.names, history, example, inputs, targets
    )
    effort = median(row[effort_col] for row in neighbors)
    defects = median(row[defect_col] for row in neighbors)

    print("No proposal details were supplied, so this estimate uses the first")
    print("NASA93 project's planning ratings as an example.")
    if planned_size != "?":
        print(f"It assumes a planned size of {planned_size:g} thousand lines of code.")
    print()
    print(f"How much effort should I budget? About {effort:,.1f} staff-months.")
    print(f"How many defects should QA expect? About {defects:,.0f} defects.")
    print()
    print(f"Both figures are medians from the {len(neighbors)} most similar other")
    print("NASA93 projects, matched on available planning ratings and code size.")


if __name__ == "__main__":
    main()
