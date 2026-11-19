"""Give initial effort and defect estimates from historical NASA projects."""

from pathlib import Path
from statistics import median, quantiles

import ezr


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(data_path)))
    goals = {column.txt: column.at for column in history.y}

    print("Initial planning estimates for the proposed software project")
    print("With no project size or other details supplied, these estimates use")
    print("the median of the historical NASA projects with a recorded outcome.")
    print()

    for goal, action, unit in (
        ("Effort-", "Budget about", "staff-months"),
        ("Defects-", "QA should plan for about", "defects"),
    ):
        index = goals[goal]
        values = [row[index] for row in history.rows if row[index] != "?"]
        lower, _, upper = quantiles(values, n=4, method="inclusive")
        print(f"{action} {median(values):,.0f} {unit}.")
        print(
            f"  The middle half of {len(values)} historical projects ranged "
            f"from {lower:,.0f} to {upper:,.0f} {unit}."
        )


if __name__ == "__main__":
    main()
