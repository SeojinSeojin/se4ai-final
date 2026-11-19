"""Explain a NASA93 effort estimate and show the precedents for a decision."""

from pathlib import Path
from statistics import median

import ezr


DEMO_PROJECT = 90
EFFORT_LIMIT = 1_000
DEFECT_LIMIT = 2_500
NEIGHBOR_COUNT = 5
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
REQUIREMENTS = {
    "rely": "required software reliability",
    "cplx": "product complexity",
    "time": "execution-time constraints",
    "stor": "memory constraints",
}


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    archive = ezr.Tbl(ezr.csv(str(path)))
    project_id, size, effort, defects = (
        archive.names.index(name)
        for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    example = next(row for row in archive.rows if row[project_id] == DEMO_PROJECT)
    history = ezr.clone(archive, [row for row in archive.rows if row is not example])
    # Simulate intake with only the proposal's predictor values available.
    proposal = ["?"] * len(archive.names)
    for col in history.x:
        proposal[col.at] = example[col.at]

    ranked = sorted(
        ((ezr.xdist(history, proposal, row), row) for row in history.rows),
        key=lambda match: match[0],
    )
    cutoff = ranked[NEIGHBOR_COUNT - 1][0]
    matches = [(distance, row) for distance, row in ranked if distance <= cutoff]
    effort_values = [row[effort] for _, row in matches if row[effort] != "?"]
    defect_values = [row[defects] for _, row in matches if row[defects] != "?"]
    effort_estimate = median(effort_values)
    defect_estimate = median(defect_values)

    print(f"NASA93 budget review | historical project {DEMO_PROJECT} used as a mock proposal")
    print(f"Example approval limits are {EFFORT_LIMIT:,} staff-months and "
          f"{DEFECT_LIMIT:,} defects.")
    print()
    print("Why we expect high effort")
    print(f"Budget estimate: {effort_estimate:,.1f} staff-months, the median of "
          f"the {len(matches)} closest past projects.")
    columns = {col.txt: col.at for col in history.x}
    print("The proposal calls for " + ", ".join(
        f"{RATINGS[proposal[columns[name]]]} {label}"
        for name, label in REQUIREMENTS.items()
    ) + ".")
    exact = [row[effort] for distance, row in matches
             if distance == 0 and row[effort] != "?"]
    typical = median(row[effort] for row in history.rows if row[effort] != "?")
    print(f"The {len(exact)} projects that matched every rating used "
          f"{min(exact):,.1f} to {max(exact):,.1f} staff-months. "
          f"The archive median was {typical:,.1f}.")
    print("That track record is the reason for the high estimate. The projects "
          "differed in delivered size, which can also affect effort.")
    print()
    print("Recommendation and closest past projects")
    breaches = []
    if effort_estimate > EFFORT_LIMIT:
        breaches.append("the staff-month limit")
    if defect_estimate > DEFECT_LIMIT:
        breaches.append("the defect limit")
    decision = ("Reject as submitted because the estimate exceeds " + " and ".join(breaches)
                if breaches else "Approve under the example limits")
    print(f"{decision}.")
    print(f"{sum(value > EFFORT_LIMIT for value in effort_values)} of "
          f"{len(effort_values)} past projects exceeded the staff-month limit. "
          f"{sum(value > DEFECT_LIMIT for value in defect_values)} of "
          f"{len(defect_values)} exceeded the defect limit.")
    print(f"The median defect count was {defect_estimate:,.0f}.")
    print(f"Projects are ranked by agreement across {len(history.x)} proposal ratings. "
          "All ties at the cutoff are included. Unknown ratings count as differences. "
          "Delivered size, effort and defects are shown as outcomes.")
    print(f"{'Project ID':>10} {'Rating differences':>19} "
          f"{'Size (KLOC)':>12} {'Staff-months':>13} {'Defects':>10}")
    for _, row in matches:
        differences = sum(ezr.gap(col, proposal[col.at], row[col.at])
                          for col in history.x)
        size_text = "unknown" if row[size] == "?" else f"{row[size]:,.1f}"
        effort_text = "unknown" if row[effort] == "?" else f"{row[effort]:,.1f}"
        defect_text = "unknown" if row[defects] == "?" else f"{row[defects]:,}"
        print(f"{row[project_id]:>10} {differences:>19} "
              f"{size_text:>12} {effort_text:>13} {defect_text:>10}")


if __name__ == "__main__":
    main()
