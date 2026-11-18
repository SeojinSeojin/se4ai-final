"""Find the smallest observed setup changes that meet two NASA93 targets."""

import csv
from math import ceil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
CASE_ID = "53"
BUDGET = 725
SIZE_TOLERANCE = 0.25
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
RANK = {rating: index for index, rating in enumerate(RATINGS)}
LEVERS = {
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "tool": "software tool support",
}


def parse(name, value):
    value = value.strip()
    if value in {"", "?"}:
        return None
    return float(value) if name[0].isupper() else value


def load_projects():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        inputs = [name for name in reader.fieldnames if not name.endswith(("X", "+", "-"))]
        projects = [
            (row["idX"].strip(), {
                name: parse(name, value)
                for name, value in row.items() if not name.endswith("X")
            })
            for row in reader
        ]
    return inputs, projects


def projected_outcomes(peer, size):
    ratio = size / peer["Kloc+"]
    return peer["Effort-"] * ratio, peer["Defects-"] * ratio


def candidates(case, peers, inputs):
    for peer_id, peer in peers:
        if peer_id == CASE_ID or any(
            case[name] is None or peer[name] is None for name in inputs
        ):
            continue
        changes = [name for name in inputs if case[name] != peer[name]]
        if not changes or any(
            name not in LEVERS or case[name] not in RANK or peer[name] not in RANK
            for name in changes
        ):
            continue
        steps = sum(abs(RANK[case[name]] - RANK[peer[name]]) for name in changes)
        effort, defects = projected_outcomes(peer, case["Kloc+"])
        yield changes, steps, effort, defects, peer_id


def describe(winner, case, by_id, label):
    if winner is None:
        print("  No comparable historical setup met the target.")
        return
    changes, steps, effort, defects, peer_id = winner
    for name in changes:
        print(f"  Change {LEVERS[name]} from {RATINGS[case[name]]} "
              f"to {RATINGS[by_id[peer_id][name]]}.")
    print(f"  Historical project {peer_id} provides the comparison. "
          f"The number of setup changes is {len(changes)}, totaling {steps} rating steps.")
    print(f"  At the case's code size, that project's rates imply {effort:,.1f} "
          f"staff-months and about {defects:,.0f} defects.")
    print(f"  {label(effort, defects)}")


def main():
    inputs, projects = load_projects()
    by_id = dict(projects)
    case = by_id[CASE_ID]
    size = case["Kloc+"]
    peers = [
        (peer_id, peer) for peer_id, peer in projects
        if peer["Kloc+"] is not None and peer["Kloc+"] > 0
        and abs(peer["Kloc+"] / size - 1) <= SIZE_TOLERANCE
        and peer["Effort-"] is not None and peer["Defects-"] is not None
    ]
    options = list(candidates(case, peers, inputs))
    quality_rates = sorted(
        peer["Defects-"] / peer["Kloc+"] for peer_id, peer in peers if peer_id != CASE_ID
    )
    quality_target = quality_rates[ceil(len(quality_rates) / 3) - 1]

    print(f"Demo case for both questions: NASA93 project {CASE_ID}, with {size:g} "
          f"thousand lines of code, {case['Effort-']:g} staff-months and "
          f"{case['Defects-']:,.0f} defects.")
    print("\n1. Smallest change to bring the proposal within budget")
    print(f"  With an assumed budget of {BUDGET} staff-months, the baseline is "
          f"{case['Effort-'] - BUDGET:g} staff-months over.")
    budget_fix = min(
        (option for option in options if option[2] <= BUDGET and option[3] <= case["Defects-"]),
        key=lambda option: (len(option[0]), option[1], option[2], option[3]),
        default=None,
    )
    describe(budget_fix, case, by_id,
             lambda effort, _: f"That leaves {BUDGET - effort:,.1f} staff-months of headroom.")

    print("\n2. Cheapest change to reach the best teams' defect rates")
    print(f"  The cutoff among the best third of {len(quality_rates)} similarly sized "
          f"projects is {quality_target:.1f} defects per thousand lines. "
          f"The baseline is {case['Defects-'] / size:.1f}.")
    quality_fix = min(
        (option for option in options if option[3] / size <= quality_target),
        key=lambda option: (option[1], option[2], len(option[0]), option[3]),
        default=None,
    )
    describe(quality_fix, case, by_id,
             lambda _, defects: f"That is about {1 - defects / case['Defects-']:.0%} fewer defects.")

    print("\nMatches keep the other recorded inputs the same and use projects within "
          "25% of the case's code size. The budget search also requires no increase in defects.")
    print("The CSV has no prices for setup changes. The quality search uses total rating "
          "steps as a proxy for implementation cost and breaks ties by projected staff-months.")
    print("The projections scale the historical rates to the case's size. They show "
          "what a comparable project achieved and cannot isolate the effect of the change.")


if __name__ == "__main__":
    main()
