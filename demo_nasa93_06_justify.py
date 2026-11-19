"""Explain an effort estimate and a funding decision with NASA93 precedents."""

from pathlib import Path
from statistics import median

import ezr


PROPOSAL_ID = 90
NEIGHBOR_COUNT = 5
EFFORT_LIMIT = 1_000
DEFECT_LIMIT = 2_000

DRIVERS = {
    "rely": "required software reliability",
    "cplx": "product complexity",
    "time": "execution-time constraints",
    "stor": "main-memory constraints",
}
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high"}


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    rows = ezr.csv(str(path))
    header = next(rows)
    project_id = header.index("idX")
    size = header.index("Kloc+")
    effort = header.index("Effort-")
    defects = header.index("Defects-")

    proposal = None
    history = []
    for row in rows:
        if row[project_id] == PROPOSAL_ID:
            # Only proposal-time ratings and the display ID are available.
            proposal = [value if name[-1] not in "+-" else "?"
                        for name, value in zip(header, row)]
        else:
            history.append(row)
    if proposal is None:
        raise ValueError(f"NASA93 project {PROPOSAL_ID} is missing")

    table = ezr.Tbl([header, *history])
    ranked = sorted(
        (ezr.xdist(table, proposal, row), row[project_id], row)
        for row in table.rows
        if row[effort] != "?" and row[defects] != "?"
    )
    neighbors = ranked[:NEIGHBOR_COUNT]
    estimate = median(row[effort] for _, _, row in neighbors)
    baseline = median(row[effort] for _, _, row in ranked)
    over_effort = sum(row[effort] > EFFORT_LIMIT for _, _, row in neighbors)
    over_defects = sum(row[defects] > DEFECT_LIMIT for _, _, row in neighbors)

    print(f"NASA93 budget review | Historical project {PROPOSAL_ID} used as a mock proposal")
    print("\nWhy does the proposal look expensive?")
    print(f"The {len(neighbors)} closest projects suggest {estimate:,.1f} staff-months "
          f"(their median), versus {baseline:,.1f} for the historical reference set.")
    print("The proposal calls for demanding software. Here is where its ratings "
          "line up with the closest projects:")
    for name, label in DRIVERS.items():
        at = header.index(name)
        rating = proposal[at]
        if rating == "?":
            continue
        matches = sum(row[at] == rating for _, _, row in neighbors)
        print(f"  {RATINGS.get(rating, rating).capitalize()} {label} "
              f"({matches} of {len(neighbors)} peers had the same rating).")
    print("Tight processor and memory limits can add optimization and testing work. "
          "Demanding reliability and complex software can add verification work. "
          "These are plausible reasons for the workload seen in the peer projects.")

    print("\nWould we approve it under the example limits?")
    print(f"Example limits: {EFFORT_LIMIT:,} staff-months and {DEFECT_LIMIT:,} defects. "
          "Recommend rejection if a majority of peers exceed either individual limit.")
    if max(over_effort, over_defects) > len(neighbors) / 2:
        print("Recommendation: Reject the proposal as scoped under these example limits.")
    else:
        print("Recommendation: The historical comparisons do not trigger rejection.")
    print(f"{over_effort} of {len(neighbors)} peers exceeded the effort limit and "
          f"{over_defects} of {len(neighbors)} exceeded the defect limit.")

    print("\nClosest past projects and their recorded outcomes")
    print("Peers are ranked by agreement across the project ratings. "
          "Effort, defects and delivered size are outcome columns.")
    print(f"{'Project':>7}  {'Matching ratings':>16}  {'Staff-months':>12}  "
          f"{'Defects':>8}  {'Delivered KLOC':>14}")
    for _, identifier, row in neighbors:
        matches = sum(proposal[col.at] != "?" and proposal[col.at] == row[col.at]
                      for col in table.x)
        delivered_size = "unknown" if row[size] == "?" else f"{row[size]:,.2f}"
        print(f"{identifier:>7}  {matches:>12}/{len(table.x):<3}  {row[effort]:>12,.1f}  "
              f"{row[defects]:>8,d}  {delivered_size:>14}")
    print("KLOC means thousands of lines of code. The comparison uses historical "
          "defect counts and does not establish how many bugs shipped.")


if __name__ == "__main__":
    main()
