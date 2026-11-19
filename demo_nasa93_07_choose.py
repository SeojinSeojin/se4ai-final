"""Choose historical NASA software setups with a limited outcome review."""

from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
GENERAL_FILE_LIMIT = 12
FLIGHT_SIZE_RANGE = (40, 75)  # thousands of lines for an assumed 50 KLOC project
FLIGHT_EFFORT_CAP = 1800  # staff-months
RATINGS = dict(vl="very low", l="low", n="nominal", h="high",
               vh="very high", xh="extra high", **{"?": "unknown"})
SETUP_FIELDS = (
    ("team", "team cohesion"), ("pmat", "process maturity"),
    ("acap", "analyst capability"), ("pcap", "programmer capability"),
    ("pcon", "personnel continuity"), ("resl", "architecture and risk resolution"),
    ("tool", "software tools"), ("site", "multisite coordination"),
    ("docu", "documentation"), ("sced", "schedule pressure"),
    ("prec", "experience with similar projects"), ("flex", "development flexibility"),
    ("apex", "application experience"), ("plex", "platform experience"),
    ("ltex", "language and tool experience"), ("rely", "required reliability"),
)


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    positions = {name: at for at, name in enumerate(names)}
    project, size, effort, defects = (
        positions[name] for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    pool = ezr.Tbl([names])
    archive = {}
    reviewed = {}

    for row in source:
        archive[row[project]] = row
        summary = row.copy()
        for goal in pool.y:
            summary[goal.at] = "?"
        ezr.addRow(pool, summary)

    def review(summary):
        key = summary[project]
        if key not in reviewed:
            reviewed[key] = archive[key]
        return reviewed[key]

    def show_setup(row):
        print(f"  Historical project {row[project]} delivered {row[size]:g} thousand "
              f"lines with {row[effort]:g} staff-months and {row[defects]:,} defects.")
        for field, label in SETUP_FIELDS:
            value = row[positions[field]]
            print(f"    {label.capitalize()} — {RATINGS.get(value, value)}")

    opened = ezr.acquire(pool, cap=GENERAL_FILE_LIMIT, label=review)
    scored = ezr.clone(pool, opened)
    best = min(opened, key=lambda row: ezr.ydist(scored, row))

    print("1. Best overall setup with a limited file review")
    print(f"  Reviewed {len(opened)} of {len(pool.rows)} project outcomes. "
          "After an initial random sample, the search favored setups "
          "similar to the better projects already reviewed.")
    print("  The best reviewed project balances more delivered code, "
          "less effort, and fewer defects, weighting all three equally.")
    show_setup(best)

    print("\n2. Fewest defects within the flight project's effort cap")
    low, high = FLIGHT_SIZE_RANGE
    print(f"  Assumed a 50-thousand-line project and a {FLIGHT_EFFORT_CAP:,} "
          f"staff-month cap. Compared projects with {low}–{high} thousand lines "
          "and very high required reliability as a proxy for flight.")
    # The scenario assumes delivered size is available as scope metadata.
    peers = [
        row for row in pool.rows
        if row[positions["rely"]] == "vh"
        and archive[row[project]][size] != "?"
        and low <= archive[row[project]][size] <= high
    ]
    before = len(reviewed)
    comparable = [review(row) for row in peers]
    eligible = [row for row in comparable
                if row[effort] != "?" and row[defects] != "?"
                and row[effort] <= FLIGHT_EFFORT_CAP]
    print(f"  Found {len(comparable)} comparable projects. "
          f"{len(eligible)} had known defects and effort within the cap. "
          f"This took {len(reviewed) - before} additional file reviews "
          f"({len(reviewed)} total).")
    if eligible:
        safest = min(eligible, key=lambda row: (row[defects], row[effort]))
        show_setup(safest)
        print(f"  This precedent had the fewest recorded defects under the cap "
              f"and used {FLIGHT_EFFORT_CAP - safest[effort]:g} staff-months less "
              "than the assumed budget.")
        print("  Treat it as a planning precedent. The archive gives no "
              "assurance of the new project's defect count or effort.")
    else:
        print("  The comparable records provide no budget-qualified setup "
              "with a known defect count.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
