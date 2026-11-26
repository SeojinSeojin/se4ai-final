"""Find small changes with historical precedents in the NASA93 archive."""

import csv
from math import ceil
from pathlib import Path
from statistics import median


SIZE, EFFORT, DEFECTS = "Kloc+", "Effort-", "Defects-"
LEVERS = {
    "pmat": "development process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
}
RATINGS = dict(zip(
    ("vl", "l", "n", "h", "vh", "xh"),
    ("very low", "low", "nominal", "high", "very high", "extra high"),
))
LEVELS = {rating: index for index, rating in enumerate(RATINGS)}


def load_projects(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, skipinitialspace=True)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        projects = {}
        for record in reader:
            project = {}
            for name in fields:
                raw = record[name].strip()
                project[name] = (
                    None if raw == "?" else float(raw) if name[0].isupper() else raw
                )
            # Keep the ignored ID solely for identifying examples to the reader.
            projects[record["idX"].strip()] = project
    fixed = [name for name in fields if name[-1] not in "+-" and name not in LEVERS]
    return projects, fixed


def comparisons(projects, fixed, example_id):
    """Compare similar-sized projects with the same recorded fixed conditions."""
    target = projects[example_id]
    if not target[SIZE] or any(target[name] is None for name in fixed):
        return []
    return [
        (peer_id, peer) for peer_id, peer in projects.items()
        if peer_id != example_id
        and peer[SIZE] is not None
        and target[SIZE] / 2 <= peer[SIZE] <= target[SIZE] * 2
        and all(peer[name] == target[name] for name in fixed)
        and all(peer[name] in LEVELS and target[name] in LEVELS for name in LEVERS)
        and peer[EFFORT] is not None and peer[DEFECTS] is not None
    ]


def changes(target, peer):
    return [(name, target[name], peer[name]) for name in LEVERS
            if target[name] != peer[name]]


def effort_at_size(peer, size):
    return peer[EFFORT] / peer[SIZE] * size


def defect_rate(peer):
    return peer[DEFECTS] / peer[SIZE]


def show_recommendation(target, peers, qualifies, cheapest):
    size = target[SIZE]
    candidates = []
    for peer_id, peer in peers:
        edits = changes(target, peer)
        if not edits or not qualifies(peer):
            continue
        steps = sum(abs(LEVELS[after] - LEVELS[before]) for _, before, after in edits)
        # Prefer the closer size match when the change scores tie.
        change_rank = (steps, len(edits)) if cheapest else (len(edits), steps)
        rank = (*change_rank, abs(peer[SIZE] - size), effort_at_size(peer, size), peer_id)
        candidates.append((rank, peer_id, peer, edits))

    if not candidates:
        print("No comparable historical setup with a recorded change meets the target.")
        return

    _, peer_id, peer, edits = min(candidates)
    print(f"Recommended setup from historical project {peer_id}")
    for name, before, after in edits:
        print(f"  Raise {LEVERS[name]} from {RATINGS[before]} to {RATINGS[after]}."
              if LEVELS[after] > LEVELS[before] else
              f"  Change {LEVERS[name]} from {RATINGS[before]} to {RATINGS[after]}.")
    print(f"  At the example's size, this peer's rates imply "
          f"{effort_at_size(peer, size):,.1f} staff-months "
          f"(historical baseline {target[EFFORT]:,.1f}) and about "
          f"{defect_rate(peer) * size:,.0f} defects "
          f"(historical baseline {target[DEFECTS]:,.0f}).")


def main():
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    projects, fixed = load_projects(path)
    print("NASA93 budget and quality review")
    print("The archive supplies two historical stand-ins because no live proposal, "
          "team profile, or budget was supplied.")

    proposal_id = "10"
    proposal = projects[proposal_id]
    peers = comparisons(projects, fixed, proposal_id)
    print("\n1. Smallest change to bring the proposal within budget")
    if peers:
        size = proposal[SIZE]
        budget = median(effort_at_size(peer, size) for _, peer in peers)
        print(f"Project {proposal_id} stands in for a {size:g}-thousand-line proposal "
              f"at {proposal[EFFORT]:,.1f} staff-months. The assumed budget is "
              f"{budget:,.1f} staff-months, the median of {len(peers)} comparable "
              "projects scaled to that size.")
        print("Smallest means changing the fewest ratings, then moving those ratings "
              "the fewest levels.")
        show_recommendation(proposal, peers,
                            lambda peer: effort_at_size(peer, size) <= budget,
                            cheapest=False)
    else:
        print("No comparable projects were available to set a budget.")

    team_id = "13"
    team = projects[team_id]
    peers = comparisons(projects, fixed, team_id)
    print("\n2. Cheapest change to reach the best teams' defect rates")
    if peers:
        rates = sorted(defect_rate(peer) for _, peer in peers)
        threshold = rates[ceil(len(rates) / 4) - 1]
        print(f"Project {team_id} stands in for the team at {defect_rate(team):.1f} "
              f"defects per thousand lines. The target is {threshold:.1f} or fewer, "
              f"the best-quarter cutoff across {len(peers)} comparable projects.")
        print("The archive has no implementation prices. Each one-level rating move "
              "counts equally as a rough measure of change cost.")
        show_recommendation(team, peers, lambda peer: defect_rate(peer) <= threshold,
                            cheapest=True)
    else:
        print("No comparable projects were available to set a defect target.")

    print("\nComparisons hold the recorded project conditions and requirements fixed "
          "and use projects within a factor of two in code size. Estimates scale "
          "historical effort and defects in direct proportion to code size. "
          "The examples show what comparable projects achieved, and the effect "
          "of making the changes would need to be verified on the new project.")


if __name__ == "__main__":
    main()
