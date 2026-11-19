"""Give Morgan initial planning estimates from the NASA93 projects."""

from pathlib import Path
from statistics import median, quantiles

import ezr


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(path)))
    goals = {history.names[col.at]: col.at for col in history.y}

    print("No size or other project details were supplied. These estimates")
    print(f"use the {len(history.rows)} projects in the NASA93 dataset as a baseline.")
    print()

    for goal, label, unit in (
        ("Effort-", "Budget", "staff-months"),
        ("Defects-", "QA workload", "defects"),
    ):
        at = goals[goal]
        values = [row[at] for row in history.rows if row[at] != "?"]
        typical = median(values)
        planning = quantiles(values, n=5, method="inclusive")[3]
        print(f"{label}: plan for about {planning:,.0f} {unit}.")
        print(f"  The historical median was {typical:,.0f} {unit}.")

    print()
    print("The planning figures use the historical 80th percentiles.")
    print("To turn the defect estimate into a tester headcount, use your")
    print("team's testing throughput and the time available for QA.")


if __name__ == "__main__":
    main()
