"""Estimate software effort and defects from historical NASA projects."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import guess


OUTCOMES = ("Effort-", "Defects-")


def show_estimates(effort, defects):
    print(f"  Budget estimate: {effort:,.1f} staff-months.")
    print(f"  QA estimate: about {defects:,.0f} defects.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    effort_at, defects_at = (table.names.index(name) for name in OUTCOMES)
    efforts = [row[effort_at] for row in table.rows if row[effort_at] != "?"]
    defects = [row[defects_at] for row in table.rows if row[defects_at] != "?"]

    print("Initial estimates for the proposed project")
    print(f"  With no project ratings supplied, use the historical medians "
          f"from {len(efforts)} effort records and {len(defects)} defect records.")
    show_estimates(median(efforts), median(defects))

    example, *history = table.rows
    inputs = [col.txt for col in table.x if example[col.at] != "?"]
    estimates, count = guess(table.names, history, example, inputs, OUTCOMES)
    print("\nExample when project ratings are available")
    print(f"  Using the first historical project's ratings as a sample proposal, "
          f"average the outcomes of the {count} closest other projects.")
    show_estimates(estimates[len(inputs)], estimates[len(inputs) + 1])


if __name__ == "__main__":
    main()
