"""Use archived NASA projects to screen software team and process setups."""

import argparse
from pathlib import Path
import random
from statistics import median

import ezr


REVIEW_LIMIT = 12
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unrecorded",
}
SETUP = {
    "pmat": "Process maturity",
    "team": "Team cohesion",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Software tool support",
    "sced": "Schedule rating",
}


def describe(row, columns):
    def value(name):
        return row[columns[name]]

    print(
        f"  Archived project {value('idX')} delivered {value('Kloc+'):,g} "
        f"thousand lines with {value('Effort-'):,g} staff-months "
        f"and {value('Defects-'):,g} recorded defects."
    )
    for name, label in SETUP.items():
        rating = value(name)
        print(f"  {label} — {RATINGS.get(rating, rating)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, help="Flight cap in staff-months")
    parser.add_argument(
        "--min-kloc", type=float, default=0,
        help="Minimum comparable flight software size in thousands of lines",
    )
    args = parser.parse_args()
    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    columns = {name: index for index, name in enumerate(names)}
    header = ezr.Tbl([names])
    goal_positions = [column.at for column in header.y]

    archive = {}
    catalog_rows = []
    for row in source:
        archive[row[columns["idX"]]] = row
        entry = row.copy()
        for position in goal_positions:
            entry[position] = "?"
        catalog_rows.append(entry)
    catalog = ezr.clone(header, catalog_rows)

    reviewed = {}

    def open_file(entry):
        project = entry[columns["idX"]]
        if project not in reviewed:
            reviewed[project] = archive[project]
        return reviewed[project]

    def complete(row):
        return all(row[position] != "?" for position in goal_positions)

    def label(entry):
        row = open_file(entry)
        if not complete(row):
            raise IncompleteFile
        return row

    random.seed(ezr.the.Seed)
    # ezr needs complete goals. If an opened file lacks results, restart
    # acquisition on unopened entries with the remaining review budget.
    candidates = catalog
    while min(len(candidates.rows), REVIEW_LIMIT - len(reviewed)) >= ezr.the.Start:
        try:
            ezr.acquire(candidates, REVIEW_LIMIT - len(reviewed), label=label)
            break
        except IncompleteFile:
            candidates = ezr.clone(header, [
                entry for entry in candidates.rows
                if entry[columns["idX"]] not in reviewed
            ])

    sample = [row for row in reviewed.values() if complete(row)]
    print("Best overall setup with a limited archive review")
    print(f"  Opened {len(reviewed)} of {len(catalog.rows)} project files.")
    if sample:
        scored = ezr.clone(header, sample)
        best = min(sample, key=lambda row: ezr.ydist(scored, row))
        print("  Best observed balance with equal weight on more delivered code,")
        print("  fewer staff-months, and fewer defects.")
        describe(best, columns)
        print("  This is a starting point based on the files reviewed.")
    else:
        print("  The files reviewed had no complete results to compare.")

    print("\nFewest defects for a high-reliability flight project")
    print("  Used very high required reliability as the flight proxy.")
    print("  The archive has no flight/ground designation.")
    before = len(reviewed)
    peers = [
        open_file(entry) for entry in catalog.rows
        if entry[columns["rely"]] == "vh"
    ]
    print(f"  Checked {len(peers)} high-reliability files "
          f"({len(reviewed) - before} additional opens).")

    size, effort, defects = (columns[k] for k in ("Kloc+", "Effort-", "Defects-"))
    peers = [
        row for row in peers
        if all(row[i] != "?" for i in (size, effort, defects))
        and row[size] >= args.min_kloc
    ]
    if not peers:
        print("  No files with complete results met the size requirement.")
        return
    budget = args.budget if args.budget is not None else median(
        row[effort] for row in peers
    )
    basis = "supplied cap" if args.budget is not None else "median peer effort, assumed cap"
    print(f"  Budget ceiling is {budget:,g} staff-months ({basis}).")
    if args.min_kloc:
        print(f"  Minimum comparable size is {args.min_kloc:,g} thousand lines.")
    affordable = [row for row in peers if row[effort] <= budget]
    if not affordable:
        print("  None of the comparable projects came in within that budget.")
        return
    chosen = min(affordable, key=lambda row: (row[defects], row[effort]))
    print(f"  Lowest recorded defect count among {len(affordable)} projects within budget.")
    describe(chosen, columns)
    if not args.min_kloc:
        print("  No minimum size was supplied. Total defect counts favor smaller jobs.")
    print("  Use this setup as a historical starting point for a comparable scope.")


class IncompleteFile(Exception):
    """An opened file lacks at least one outcome required for overall scoring."""


if __name__ == "__main__":
    main()
