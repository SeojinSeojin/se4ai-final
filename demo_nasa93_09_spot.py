"""Review unusual NASA93 records and compare effort with similar projects."""

from heapq import nsmallest
from math import exp, log
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import fit


PEERS = 5
MIN_PEERS = 3
SIZE_WINDOW = 2
REVIEW_FENCE = 3
LARGE_GAP = 2


def check_records(projects, project_id, size, effort):
    """Return positive, complete records whose effort per size passes review."""
    usable = []
    rates = []
    flags = []
    for row in projects:
        kloc, months = row[size], row[effort]
        invalid = [f"{label} is {value:g}" for label, value in
                   (("size", kloc), ("effort", months)) if value != "?" and value <= 0]
        if invalid:
            flags.append((row[project_id], ", ".join(invalid)))
        elif "?" not in (kloc, months):
            rates.append((log(months / kloc), row))

    print("Which records should we check for typos?")
    if len(rates) >= 2:
        low, _, high = quantiles([rate for rate, _ in rates], method="inclusive")
        spread = REVIEW_FENCE * (high - low)
        lower, upper = low - spread, high + spread
        print(f"  Review effort outside {exp(lower):.2f} to {exp(upper):.2f} "
              "staff-months per thousand lines of code. These bounds are based "
              "on the middle half of the recorded rates on a log scale.")
    else:
        lower, upper = float("-inf"), float("inf")
        print("  Too few complete records to establish a typical effort range.")
    for rate, row in rates:
        if rate < lower or rate > upper:
            flags.append((row[project_id], f"{row[effort]:,.1f} staff-months for "
                          f"{row[size]:g} thousand lines ({exp(rate):.1f} per thousand)"))
        else:
            usable.append(row)
    for identifier, reason in sorted(flags):
        print(f"  Project {identifier} — {reason}.")
    if flags:
        print("  Check the source records to confirm the size and effort entries.")
    else:
        print("  No records triggered the typo check.")
    return usable


def compare_effort(projects, usable):
    print("\nWhich projects used much more or less effort than similar projects?")
    ratings = [projects.names[col.at] for col in projects.x]
    # Give size an input role, with effort and the ID carried along for reporting.
    names = ["Kloc" if name == "Kloc+" else name for name in projects.names]
    model = fit(names, usable, [*ratings, "Kloc"], ("Effort-", "idX"))
    comparisons = []
    for row in model.rows:
        size, effort, identifier = row[-3:]
        peers = nsmallest(
            PEERS,
            (other for other in model.rows if other is not row
             and size / SIZE_WINDOW <= other[-3] <= size * SIZE_WINDOW),
            key=lambda other: (ezr.xdist(model, row, other), other[-1]),
        )
        if len(peers) >= MIN_PEERS:
            typical = median(other[-2] for other in peers)
            comparisons.append((effort / typical, identifier, size, effort, typical, peers))

    print(f"  Compared {len(comparisons)} of {len(projects.rows)} projects. Each baseline is "
          f"the median effort of {MIN_PEERS} to {PEERS} other projects, matched on size "
          f"(within a factor of {SIZE_WINDOW}) and ratings such as complexity and reliability.")
    print("  Projects flagged above, those missing size or effort, and those with "
          "too few peers were excluded from the results.")
    print(f"  The lists show projects that used at least {LARGE_GAP} times their "
          "peer median or at most half their peer median.")
    for label, direction in (("More effort", 1), ("Less effort", -1)):
        print(f"  {label} (up to five largest differences by ratio)")
        group = [entry for entry in comparisons if entry[0] ** direction >= LARGE_GAP]
        for ratio, identifier, size, effort, typical, peers in sorted(
            group, key=lambda entry: (-(entry[0] ** direction), entry[1])
        )[:5]:
            peer_ids = ", ".join(str(other[-1]) for other in peers)
            print(f"    Project {identifier} ({size:g} thousand lines) used {effort:,.1f} "
                  f"staff-months vs. a peer median of {typical:,.1f} "
                  f"({ratio:.2f} times the median, {effort - typical:+,.1f} staff-months). "
                  f"Peer IDs {peer_ids}.")
        if not group:
            print("    No projects met the cutoff.")


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    identifier, size, effort = map(projects.names.index, ("idX", "Kloc+", "Effort-"))
    usable = check_records(projects.rows, identifier, size, effort)
    compare_effort(projects, usable)


if __name__ == "__main__":
    main()
