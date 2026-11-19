"""Choose historical NASA software setups with a limited records review."""

from pathlib import Path
import random
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
REVIEW_LIMIT = 12
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal",
    "h": "high", "vh": "very high", "xh": "extra high",
}
SETUP_LABELS = {
    "team": "team cohesion",
    "pmat": "process maturity",
    "prec": "prior experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "tool": "software tool support",
    "rely": "required reliability",
}


def describe(row, columns):
    print(f"  Historical project {row[columns['idX']]}")
    for field, name in SETUP_LABELS.items():
        value = row[columns[field]]
        print(f"  {name.capitalize()} — {RATINGS.get(value, value)}")
    size, effort, defects = (row[columns[name]]
                             for name in ("Kloc+", "Effort-", "Defects-"))
    size_text = "unknown code size" if size == "?" else f"{size:,g} thousand lines of code"
    print(f"  Recorded {size_text}, "
          f"{effort:,g} staff-months and {defects:,g} defects.")


def main():
    records = ezr.csv(str(DATA))
    header = next(records)
    columns = {name: i for i, name in enumerate(header)}
    reliability = columns["rely"]
    effort, defects = (columns[name] for name in ("Effort-", "Defects-"))
    archive = {}
    eligible = []
    catalog = ezr.Tbl([header])
    goal_positions = [col.at for col in catalog.y]

    for original in records:
        listing = original.copy()
        for at in goal_positions:
            listing[at] = "?"
        ezr.addRow(catalog, listing)
        # File IDs can repeat. Each catalog row identifies a separate record.
        archive[id(listing)] = original
        if all(original[at] != "?" for at in goal_positions):
            eligible.append(listing)

    reviewed = {}

    def open_record(listing):
        key = id(listing)
        if key not in reviewed:
            reviewed[key] = archive[key]
        return reviewed[key]

    random.seed(ezr.the.Seed)
    if len(eligible) >= ezr.the.Start:
        pool = ezr.clone(catalog, eligible)
        measured = ezr.acquire(pool, cap=REVIEW_LIMIT, label=open_record)
    else:
        measured = [open_record(row) for row in eligible]
    print("Best all-around setup")
    print(f"  Reviewed {len(reviewed)} of {len(catalog.rows)} project files. "
          "After a small random start, each review used setup ratings to "
          "look for projects similar to the strongest results so far.")
    if len(eligible) < len(catalog.rows):
        print("  The comparison used files with all three outcomes available.")
    if measured:
        scored = ezr.clone(catalog, measured)
        best = min(measured, key=lambda row: ezr.ydist(scored, row))
        print("  This project came closest to the best combination of more "
              "code delivered, fewer staff-months and fewer defects, with "
              "equal weight on the three measures.")
        describe(best, columns)
    else:
        print("  The reviewed files did not have complete outcomes.")

    print("\nFewest defects for a high-reliability flight project")
    print("  The archive has no flight-project flag. Very high required "
          "reliability is the comparison criterion.")
    already_reviewed = len(reviewed)
    peers = [open_record(row) for row in catalog.rows
             if row[reliability] in ("vh", "xh")]
    print(f"  Reviewed all {len(peers)} qualifying projects, opening "
          f"{len(reviewed) - already_reviewed} additional files "
          f"({len(reviewed)} total across both questions).")
    efforts = [row[effort] for row in peers if row[effort] != "?"]
    if not efforts:
        print("  No qualifying project has recorded effort.")
        return
    cap = median(efforts)
    print(f"  With no budget supplied, the working limit is {cap:,g} "
          "staff-months, the median effort of these projects.")
    affordable = [row for row in peers if row[effort] != "?"
                  and row[effort] <= cap and row[defects] != "?"]
    if not affordable:
        print("  No project within that limit has a recorded defect count.")
        return
    best = min(affordable, key=lambda row: (row[defects], row[effort]))
    print(f"  This setup had the fewest defects among the {len(affordable)} "
          "projects with known outcomes within the limit.")
    describe(best, columns)
    print("  Use this project as a benchmark. Its recorded effort and defect "
          "count reflect its own size and scope.")


if __name__ == "__main__":
    main()
