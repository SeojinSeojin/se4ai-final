"""Give a historical planning estimate when the proposed project has no profile."""

import csv
import math
from pathlib import Path
from statistics import median, quantiles


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = {"Effort-": [], "Defects-": []}
    with data_path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            for column, values in history.items():
                value = row[column].strip()
                if value != "?":
                    values.append(float(value))

    efforts = history["Effort-"]
    defects = history["Defects-"]
    _, _, upper_effort = quantiles(efforts, n=4, method="inclusive")
    lower_defects, _, upper_defects = quantiles(defects, n=4, method="inclusive")

    print("With no details about the proposed project, these are starting estimates from past NASA projects.")
    print(
        f"Budget {math.ceil(upper_effort):,} staff-months. "
        f"About three quarters of the {len(efforts)} past projects stayed within that budget."
    )
    print(
        f"QA should plan for about {median(defects):,.0f} defects, "
        f"the median across {len(defects)} past projects. "
        f"The middle half had roughly {lower_defects:,.0f} to {upper_defects:,.0f} defects."
    )


if __name__ == "__main__":
    main()
