"""Choose NASA93 precedents using a small number of historical outcome reviews."""

import argparse
from pathlib import Path
import random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = {"vl": "very low", "l": "low", "n": "nominal", "h": "high",
           "vh": "very high", "xh": "extra high", "?": "unknown"}
SETUP = {
    "team": "team cohesion",
    "rely": "required reliability",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "pmat": "process maturity",
    "resl": "architecture and risk resolution",
    "tool": "tool support",
    "site": "multisite support",
}


def describe(row, index):
    print(f"  Historical project {row[index['idX']]} delivered "
          f"{row[index['Kloc+']]:g} thousand lines with "
          f"{row[index['Effort-']]:g} staff-months and "
          f"{row[index['Defects-']]:,g} defects.")
    for name, label in SETUP.items():
        rating = row[index[name]]
        print(f"  {label.capitalize()} — {RATINGS.get(rating, rating)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-budget", type=int, default=16,
                        help="maximum files for the overall search (default 16)")
    parser.add_argument("--flight-size", type=float, default=25,
                        help="planned size in thousands of lines (default 25)")
    parser.add_argument("--effort-cap", type=float, default=120,
                        help="flight effort ceiling in staff-months (default 120)")
    args = parser.parse_args()
    if args.review_budget < ezr.the.Start:
        parser.error(f"--review-budget must be at least {ezr.the.Start}")
    if not (0 < args.flight_size < float("inf") and
            0 < args.effort_cap < float("inf")):
        parser.error("flight size and effort cap must be positive and finite")

    source = ezr.csv(str(DATA))
    names = next(source)
    index = {name: at for at, name in enumerate(names)}
    catalog = ezr.Tbl([names])
    goal_columns = {column.at for column in catalog.y}
    project_id = index["idX"]
    size = index["Kloc+"]
    effort = index["Effort-"]
    defects = index["Defects-"]
    reliability = index["rely"]

    outcomes = {}
    sizes = {}
    for row in source:
        key = row[project_id]
        outcomes[key] = row
        # Treat historical size and reliability as available in the catalog.
        sizes[key] = row[size]
        ezr.addRow(catalog, [
            "?" if at in goal_columns else value for at, value in enumerate(row)
        ])

    reviewed = {}

    def review(candidate):
        key = candidate[project_id]
        if key not in reviewed:
            reviewed[key] = outcomes[key]
        return reviewed[key]

    random.seed(ezr.the.Seed)
    sample = ezr.acquire(catalog, cap=args.review_budget, label=review)
    scored = ezr.clone(catalog, sample)
    winner = min(sample, key=lambda row: ezr.ydist(scored, row))

    print("1. Best overall setup found with a small file review")
    print(f"  Reviewed {len(reviewed)} of {len(catalog.rows)} outcome files. "
          "After four random starts, the search favored setups resembling "
          "the better results already seen.")
    print("  The comparison gives equal weight to delivering more software, "
          "using fewer staff-months, and recording fewer defects, "
          "after putting all three on the same scale.")
    describe(winner, index)
    print("  This is the best result among the files reviewed for this search.")

    low, high = 0.5 * args.flight_size, 1.5 * args.flight_size
    before = len(reviewed)
    peers = [
        review(row) for row in catalog.rows
        if row[reliability] in {"h", "vh"}
        and sizes[row[project_id]] != "?"
        and low <= sizes[row[project_id]] <= high
    ]
    affordable = [
        row for row in peers
        if row[effort] != "?" and row[effort] <= args.effort_cap
        and row[defects] != "?"
    ]

    print("\n2. Fewest defects within the flight effort ceiling")
    print(f"  Planning assumptions: {args.flight_size:g} thousand lines "
          f"and at most {args.effort_cap:g} staff-months.")
    print("  Used high or very high required reliability as a proxy for "
          f"flight-critical work and screened projects of {low:g}–{high:g} "
          "thousand lines.")
    print(f"  Checked {len(peers)} comparable files, including "
          f"{len(reviewed) - before} new reviews. "
          f"{len(affordable)} had known effort within the ceiling "
          f"and a known defect count. Total unique files reviewed "
          f"across both decisions: {len(reviewed)}.")
    if affordable:
        flight = min(affordable, key=lambda row: (row[defects], row[effort]))
        describe(flight, index)
        print("  Use this setup as a planning precedent. "
              "Validate the effort estimate at the planned size before signing off.")
    else:
        print("  No comparable project with known defects met the effort ceiling.")


if __name__ == "__main__":
    main()
