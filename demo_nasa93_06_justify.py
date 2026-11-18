"""Explain a NASA93 effort estimate and show the projects behind the decision."""

import csv
from math import log
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
SIZE = "Kloc+"
EFFORT = "Effort-"
DEFECTS = "Defects-"
PROPOSAL_ID = "90"
EFFORT_BUDGET = 1_000
DEFECT_LIMIT = 2_500
NEIGHBOR_COUNT = 5

DRIVER_NAMES = {
    "prec": "precedent for similar work",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "rely": "required reliability",
    "data": "database size",
    "cplx": "product complexity",
    "ruse": "required reuse",
    "docu": "documentation requirements",
    "time": "execution-time constraints",
    "stor": "storage constraints",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development",
    "sced": "schedule rating",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}


def load_projects():
    with DATA.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        inputs = [name for name in reader.fieldnames
                  if not name.endswith(("X", "+", "-"))]
        projects = {}
        for row in reader:
            project = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("?", ""):
                    project[name] = None
                else:
                    project[name] = float(value) if name[0].isupper() else value
            projects[row["idX"].strip()] = project  # Display label only.
    return projects, inputs


def distance(proposal, past, inputs, numeric_ranges, size_span):
    """Lower is closer. Size and the average input difference count equally."""
    size_gap = min(abs(log(proposal[SIZE] / past[SIZE])) / size_span, 1)
    gaps = []
    for name in inputs:
        left, right = proposal[name], past[name]
        if left is None or right is None:
            continue
        if name[0].isupper():
            span = numeric_ranges[name]
            gaps.append(min(abs(left - right) / span, 1) if span else 0)
        else:
            gaps.append(float(left != right))
    return (size_gap + sum(gaps) / len(gaps)) / 2 if gaps else size_gap


def main():
    projects, inputs = load_projects()
    proposal = projects.pop(PROPOSAL_ID)
    history = {label: past for label, past in projects.items() if (past[SIZE] or 0) > 0}
    sizes = [past[SIZE] for past in history.values()]
    size_span = log(max(sizes) / min(sizes)) or 1
    numeric_ranges = {}
    for name in inputs:
        if name[0].isupper():
            values = [past[name] for past in history.values() if past[name] is not None]
            numeric_ranges[name] = max(values) - min(values) if values else 0

    neighbors = sorted(history.items(), key=lambda item: (
        distance(proposal, item[1], inputs, numeric_ranges, size_span), item[0]
    ))[:NEIGHBOR_COUNT]
    size = proposal[SIZE]
    effort_rate = median(past[EFFORT] / past[SIZE] for _, past in neighbors
                         if past[EFFORT] is not None)
    defect_rate = median(past[DEFECTS] / past[SIZE] for _, past in neighbors
                         if past[DEFECTS] is not None)
    effort, defects = size * effort_rate, size * defect_rate

    print(f"NASA93 budget review for example proposal #{PROPOSAL_ID}")
    print("This is a replay of a historical proposal. Its actual effort and defects")
    print("are withheld from the estimate. Its recorded size stands in for a scope estimate.")
    print(f"Illustrative approval limits are {EFFORT_BUDGET:,} staff-months and "
          f"{DEFECT_LIMIT:,} recorded defects.")
    print()
    print("Why the effort estimate is high")
    print(f"The scope is {size:g} thousand lines of code. At that size, the budget")
    print(f"allows {EFFORT_BUDGET / size:.1f} staff-months per thousand lines. The middle")
    print(f"rate among the closest historical projects was {effort_rate:.1f} staff-months")
    print(f"per thousand lines, which puts this estimate at about {effort:,.0f} staff-months.")
    print(f"The same comparison puts the defect estimate at about {defects:,.0f}.")
    for name in ("rely", "cplx", "time", "stor"):
        value = proposal[name]
        if value is not None:
            matches = sum(past[name] == value for _, past in neighbors)
            print(f"  The {DRIVER_NAMES[name]} rating is {RATINGS.get(value, value)}. "
                  f"It matches {matches} of the {len(neighbors)} projects.")
    print("These ratings help find comparable work. The historical rates reflect the")
    print("projects as a whole, so individual ratings have no separate cost estimate here.")
    print()
    print("Approval recommendation and historical evidence")
    breaches = []
    if effort > EFFORT_BUDGET:
        breaches.append(f"effort exceeds the budget by about {effort - EFFORT_BUDGET:,.0f} staff-months")
    if defects > DEFECT_LIMIT:
        breaches.append(f"defects exceed the limit by about {defects - DEFECT_LIMIT:,.0f}")
    if breaches:
        print("Reject as submitted. Estimated " + " and estimated ".join(breaches) + ".")
    else:
        print("Approve under these example limits. Both estimates are within their limits.")
    print("Closest projects first. Matching gives equal weight to relative code size")
    print("and the share of comparable project ratings that differ. Missing ratings")
    print("are skipped. Effort and defects play no part in the ranking.")
    print()
    print(f"{'Project':>7}  {'1,000 lines':>11}  {'Staff-months':>12}  {'Defects':>10}")
    for label, past in neighbors:
        actual_effort = (f"{past[EFFORT]:,.2f}".rstrip("0").rstrip(".")
                         if past[EFFORT] is not None else "unknown")
        actual_defects = "unknown" if past[DEFECTS] is None else f"{past[DEFECTS]:,.0f}"
        print(f"{label:>7}  {past[SIZE]:>11,g}  {actual_effort:>12}  {actual_defects:>10}")
    print()
    print("The estimates scale historical rates to the proposed size. Treat them as")
    print("planning figures, especially if the proposed scope changes.")


if __name__ == "__main__":
    main()
