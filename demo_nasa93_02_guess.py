"""Estimate effort and defects for a proposal with no project details."""

import csv
from pathlib import Path
from statistics import median, quantiles


def main():
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    outcomes = {"Effort-": [], "Defects-": []}
    with data_path.open(newline="", encoding="utf-8") as source:
        for project in csv.DictReader(source):
            for column, values in outcomes.items():
                value = project[column].strip()
                if value not in {"?", ""}:
                    values.append(float(value))

    print("No size or other details were supplied for the proposed project.")
    print("These starting estimates use the median of completed NASA projects.")

    for column, question, unit in (
        ("Effort-", "How much effort should I budget?", "staff-months"),
        ("Defects-", "How many defects should QA expect?", "defects"),
    ):
        values = outcomes[column]
        low, _, high = quantiles(values, n=4, method="inclusive")
        print(f"\n{question} About {median(values):,.0f} {unit}.")
        print(
            f"The middle half of the {len(values)} historical records with "
            f"this measure spans about {low:,.0f} to {high:,.0f} {unit}."
        )


if __name__ == "__main__":
    main()
