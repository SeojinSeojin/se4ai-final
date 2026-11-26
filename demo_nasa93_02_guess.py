"""Give initial effort and defect estimates from the NASA93 project data."""

import csv
import math
from pathlib import Path
from statistics import median, quantiles


DATA_PATH = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"


def main():
    with DATA_PATH.open(newline="", encoding="utf-8") as source:
        projects = list(csv.DictReader(source))

    effort, defects = (
        [float(row[column]) for row in projects if row[column].strip() != "?"]
        for column in ("Effort-", "Defects-")
    )
    effort_low, _, effort_high = quantiles(effort, method="inclusive")
    defects_low, _, defects_high = quantiles(defects, method="inclusive")

    print("Initial planning estimates using NASA93 historical projects")
    print("With no size or other details for the proposed project, we use the historical medians.")
    print()
    print(f"Budget {math.ceil(median(effort)):,} staff-months as a starting point.")
    print(f"The middle half of the {len(effort)} effort values spans about "
          f"{effort_low:,.0f} to {effort_high:,.0f} staff-months.")
    print()
    print(f"QA should plan for about {median(defects):,.0f} defects.")
    print(f"The middle half of the {len(defects)} defect values spans about "
          f"{defects_low:,.0f} to {defects_high:,.0f} defects.")
    print("To turn that estimate into a tester count, use your team's defect-handling "
          "capacity per tester over the planned QA window.")


if __name__ == "__main__":
    main()
