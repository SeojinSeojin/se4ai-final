"""Find small, historically observed changes for two NASA93 project profiles."""

import csv
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
BUDGET = 500
SIZE_TOLERANCE = 0.25
LEVERS = {
    "resl": "risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "applications experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "use of software tools",
}
CONTEXT = {
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "rely": "required reliability",
    "data": "database size rating",
    "cplx": "product complexity",
    "ruse": "required reusability",
    "docu": "documentation requirements",
    "time": "execution-time constraint",
    "stor": "storage constraint",
    "pvol": "platform volatility",
    "site": "site arrangement",
    "sced": "schedule constraint",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
LEVELS = {rating: index for index, rating in enumerate(RATINGS)}


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        drivers = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        projects = []
        for raw in reader:
            row = {"idX": raw["idX"].strip()}
            for name in drivers + ["Kloc+", "Effort-", "Defects-"]:
                value = raw[name].strip()
                row[name] = (
                    None if value in ("", "?")
                    else float(value) if name[0].isupper()
                    else value
                )
            projects.append(row)
    return drivers, projects


def defect_rate(project):
    return project["Defects-"] / project["Kloc+"]


def compare(target, projects, drivers, effort_cap, defect_cap):
    size = target["Kloc+"]
    candidates = []
    for peer in projects:
        size_gap = abs(peer["Kloc+"] - size) / size
        if peer is target or size_gap > SIZE_TOLERANCE or peer["rely"] != target["rely"]:
            continue
        if any(target[name] is None or peer[name] is None for name in drivers):
            continue
        effort = peer["Effort-"] * size / peer["Kloc+"]
        rate = defect_rate(peer)
        if effort > effort_cap or rate > defect_cap:
            continue
        edits = [name for name in LEVERS if target[name] != peer[name]]
        if not edits or any(LEVELS[peer[name]] < LEVELS[target[name]] for name in edits):
            continue
        context = [name for name in drivers if name not in LEVERS and target[name] != peer[name]]
        steps = sum(LEVELS[peer[name]] - LEVELS[target[name]] for name in edits)
        rank = (len(edits), steps, len(context), size_gap, effort, rate, peer["idX"])
        candidates.append((rank, peer, edits, context, effort, rate))
    return min(candidates) if candidates else None


def report(target, projects, drivers, effort_cap, defect_cap):
    print(f"Project {target['idX']} stands in for this case. It delivered {target['Kloc+']:g} "
          f"thousand lines in {target['Effort-']:,.1f} staff-months and recorded "
          f"{defect_rate(target):.1f} defects per thousand lines.")
    match = compare(target, projects, drivers, effort_cap, defect_cap)
    if match is None:
        print("No comparable project offers a recorded change that meets both limits.")
        return

    _, peer, edits, context, effort, rate = match
    print(f"Smallest change to investigate ({len(edits)} rating change{'s' if len(edits) != 1 else ''})")
    for name in edits:
        print(f"  Raise {LEVERS[name]} from {RATINGS[target[name]]} to {RATINGS[peer[name]]}.")
    print(f"Historical project {peer['idX']} took {peer['Effort-']:,.1f} staff-months "
          f"for {peer['Kloc+']:g} thousand lines. At the target size, its effort rate "
          f"implies {effort:,.1f} staff-months and its defect rate was "
          f"{rate:.1f} per thousand lines.")
    if context:
        differences = ", ".join(CONTEXT.get(name, name) for name in context)
        print(f"The comparison also differs in {differences}.")


def main():
    drivers, rows = load_projects()
    projects = [row for row in rows if row["Kloc+"] and row["Kloc+"] > 0
                and row["Effort-"] is not None and row["Defects-"] is not None]
    by_id = {row["idX"]: row for row in projects}
    low, _, high = quantiles([defect_rate(row) for row in projects], n=4)

    print("1. What is the smallest change that could bring the proposal within budget?")
    print(f"Assumed budget is {BUDGET} staff-months, with no increase in defects per thousand lines.")
    proposal = by_id["50"]
    report(proposal, projects, drivers, BUDGET, defect_rate(proposal))

    print("\n2. What is the cheapest change that could bring the buggy team up to the best teams?")
    team = by_id["14"]
    print(f"The highest-defect quarter starts at {high:.1f} defects per thousand lines. "
          f"The goal is the lowest-defect quarter ({low:.1f} or fewer) without increasing effort.")
    report(team, projects, drivers, team["Effort-"], low)

    print("\nThe search keeps required reliability fixed and compares projects within 25% "
          "of the target size. It ranks upgrades by the number of team or process ratings "
          "changed, then by the total number of rating levels moved. Ties favor peers "
          "with fewer other differences and closer size.")
    print("Rating changes are a proxy for implementation cost because the archive has no "
          "prices for those changes. Each result is a lead from one historical project. "
          "Check the implementation cost and re-estimate before committing funds.")


if __name__ == "__main__":
    main()
