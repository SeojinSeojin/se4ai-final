"""Explain an illustrative NASA93 proposal estimate and budget decision."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
PROPOSAL_ID = 90
NEIGHBOR_COUNT = 5
EFFORT_CAP = 1_000
DEFECT_CAP = 3_000
DRIVERS = (
    ("rely", "required reliability"),
    ("cplx", "product complexity"),
    ("time", "run-time constraints"),
    ("stor", "memory constraints"),
)
RATINGS = {"n": "nominal", "h": "high", "vh": "very high", "xh": "extra high"}


def nearest(history, proposal, id_at):
    """Rank on proposal inputs only, using ezr's normalized distance."""
    ranked = sorted(
        (ezr.xdist(history, proposal, row), row[id_at], row)
        for row in history.rows
    )
    return ranked[:NEIGHBOR_COUNT]


def estimate(analogs, at):
    return median(row[at] for _, _, row in analogs if row[at] != "?")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    at = {name: index for index, name in enumerate(table.names)}
    id_at = at["idX"]
    size_at = at["Kloc+"]
    effort_at = at["Effort-"]
    defect_at = at["Defects-"]
    held_out = next(row for row in table.rows if row[id_at] == PROPOSAL_ID)
    archive = [row for row in table.rows if row[id_at] != PROPOSAL_ID]

    # Treat the recorded size as the planning estimate in this historical replay.
    # Keep it as an input so small jobs do not look identical to large jobs.
    names = table.names.copy()
    names[size_at] = "Kloc"
    history = ezr.Tbl([names, *archive])
    proposal = ["?"] * len(names)
    for col in history.x:
        proposal[col.at] = held_out[col.at]

    analogs = nearest(history, proposal, id_at)
    effort = estimate(analogs, effort_at)
    defects = estimate(analogs, defect_at)
    typical_effort = median(row[effort_at] for row in archive if row[effort_at] != "?")
    typical_size = median(row[size_at] for row in archive if row[size_at] != "?")

    print(f"NASA93 budget review for proposal {PROPOSAL_ID}")
    print(f"Historical exercise using {len(archive)} other projects. "
          "The archived size stands in for the size estimate at proposal time.")
    print()
    print("Why the effort estimate is high")
    print(f"The five closest projects put the estimate at {effort:,.1f} staff-months "
          f"and {defects:,.0f} defects, using the middle observed value for each.")
    print(f"The typical project in the archive took {typical_effort:,.1f} staff-months.")
    print(f"This proposal calls for {proposal[size_at]:g} thousand lines of code. "
          f"The archive median is {typical_size:g} thousand.")
    closest = analogs[0][2]
    matched_ratings = sum(
        proposal[col.at] != "?" and proposal[col.at] == closest[col.at]
        for col in history.x if isinstance(col, ezr.Sym)
    )
    print(f"Project {closest[id_at]} matches {matched_ratings} of the proposal's "
          f"{sum(isinstance(col, ezr.Sym) for col in history.x)} project ratings "
          f"and took {closest[effort_at]:,.1f} staff-months to deliver "
          f"{closest[size_at]:g} thousand lines of code.")
    for key, label in DRIVERS:
        driver_at = at[key]
        rating = proposal[driver_at]
        if rating in {"?", "n"}:
            continue
        matches = sum(row[driver_at] == rating for _, _, row in analogs)
        print(f"  {matches} of {len(analogs)} close projects had the same "
              f"{RATINGS.get(rating, rating)} rating for {label}.")
    print("The estimate reflects what similarly demanding projects cost in the past.")
    print()
    print("Budget recommendation and closest past projects")
    reject = effort > EFFORT_CAP or defects > DEFECT_CAP
    print(f"Illustrative limits are {EFFORT_CAP:,} staff-months and {DEFECT_CAP:,} defects.")
    if reject:
        exceeded = []
        if effort > EFFORT_CAP:
            exceeded.append("effort")
        if defects > DEFECT_CAP:
            exceeded.append("defect")
        print(f"Reject as submitted. The estimate exceeds the {' and '.join(exceeded)} "
              f"{'limits' if len(exceeded) == 2 else 'limit'}.")
    else:
        print("The estimates are within both limits.")
    for outcome, limit, label in (
        (effort_at, EFFORT_CAP, "effort"),
        (defect_at, DEFECT_CAP, "defect"),
    ):
        observed = [row[outcome] for _, _, row in analogs if row[outcome] != "?"]
        over = sum(value > limit for value in observed)
        print(f"{over} of {len(observed)} comparable projects with recorded results "
              f"exceeded the {label} limit.")
    print("Projects are ordered from closest to farthest using size and project "
          "ratings. Lower distance means a closer match.")
    print(f"{'Project':>7} {'Distance':>9} {'Size (kLOC)':>12} "
          f"{'Staff-months':>13} {'Defects':>9}")
    for distance, project_id, row in analogs:
        size, actual_effort, actual_defects = (row[i] for i in (size_at, effort_at, defect_at))
        print(f"{project_id:>7} {distance:9.3f} {size:12g} "
              f"{actual_effort:13,.1f} {actual_defects:9,}")


if __name__ == "__main__":
    main()
