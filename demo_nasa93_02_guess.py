"""Estimate effort and defects for a proposal without project details."""

from math import ceil
from pathlib import Path
from statistics import median

import ezr


def main() -> None:
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(data_path)))
    outcomes = {column.txt: column.at for column in history.y}

    print("No size or other project details were supplied. These starting estimates")
    print("use the middle reported value for each outcome in the NASA93 project data.")
    for outcome, label, unit in (
        ("Effort-", "Budget", "staff-months"),
        ("Defects-", "QA workload", "defects"),
    ):
        index = outcomes[outcome]
        reported = [row[index] for row in history.rows if row[index] != "?"]
        estimate = ceil(median(reported))
        print(f"{label}: about {estimate:,} {unit} (based on {len(reported)} projects).")


if __name__ == "__main__":
    main()
