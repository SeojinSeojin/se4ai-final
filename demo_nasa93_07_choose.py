"""Choose historical NASA software setups under a limit on file reviews."""

import random

import ezr


REVIEWS_PER_SEARCH = 12
FLIGHT_EFFORT_LIMIT = 250  # Planning assumption in staff-months.
HIGH_RELIABILITY = {"h", "vh", "xh"}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unknown",
}
SETUP = (
    ("team", "team cohesion"),
    ("pmat", "process maturity"),
    ("resl", "architecture and risk resolution"),
    ("acap", "analyst capability"),
    ("pcap", "programmer capability"),
    ("apex", "application experience"),
    ("plex", "platform experience"),
    ("ltex", "language and tool experience"),
    ("tool", "software tool support"),
    ("sced", "schedule rating"),
)


def describe(row, columns):
    print(f"  Use historical project {row[columns['idX']]} as the reference setup.")
    for name, label in SETUP:
        print(f"    {label.capitalize()} — {RATINGS[row[columns[name]]]}")
    rating = RATINGS[row[columns["rely"]]]
    print(f"    Required reliability — {rating}")
    size, effort, defects = (row[columns[name]] for name in
                             ("Kloc+", "Effort-", "Defects-"))
    print(f"  Recorded results — {size:g} thousand lines of code, "
          f"{effort:g} staff-months, {defects:,} defects.")


def main():
    source = ezr.csv("data/nasa93dem.csv")
    names = next(source)
    columns = {name: i for i, name in enumerate(names)}
    goals = [i for i, name in enumerate(names) if name.endswith(("+", "-"))]
    # Treat the CSV as an archive. The search starts with outcomes hidden.
    archive = {}
    index = []
    for record in source:
        archive[record[0]] = record
        visible = record.copy()
        for at in goals:
            visible[at] = "?"
        index.append(visible)

    opened = {}

    def review(row):
        project = row[0]
        if project not in opened:
            opened[project] = archive[project]
        return opened[project].copy()

    random.seed(1)
    table = ezr.Tbl([names, *index])
    reviewed = ezr.acquire(table, REVIEWS_PER_SEARCH, review)
    scored = ezr.clone(table, reviewed)
    best = min(reviewed, key=lambda row: ezr.ydist(scored, row))

    print("1. Best overall setup with a limited file review")
    print(f"  Reviewed {len(opened)} of {len(index)} project files. "
          "After a random start, the search favored setups similar to "
          "the stronger projects already reviewed.")
    print("  The choice balances more code delivered, fewer staff-months, "
          "and fewer defects, with equal weight after scaling.")
    describe(best, columns)
    print("  Team cohesion has the same rating throughout the archive, "
          "so these records cannot distinguish its effect.")

    print("\n2. Fewest defects for a high-reliability flight project")
    print(f"  Planning assumptions — at most {FLIGHT_EFFORT_LIMIT} "
          "staff-months and a high or higher required-reliability rating. "
          "The archive has no flight/ground flag, so that rating is used "
          "to shortlist comparable projects.")
    reliability = columns["rely"]
    effort = columns["Effort-"]
    defects = columns["Defects-"]
    flight_index = [row for row in index if row[reliability] in HIGH_RELIABILITY]

    # During the flight search, favor low effort and low defects.
    # At selection time, apply the hard effort cap before ranking by defects.
    flight_names = names.copy()
    flight_names[columns["Kloc+"]] = "KlocX"
    flight_table = ezr.Tbl([flight_names, *flight_index])
    previous_count = len(opened)
    ezr.acquire(flight_table, REVIEWS_PER_SEARCH, review)

    eligible = [row for row in opened.values()
                if row[reliability] in HIGH_RELIABILITY]
    affordable = [row for row in eligible if row[effort] <= FLIGHT_EFFORT_LIMIT]
    print(f"  Opened {len(opened) - previous_count} additional files, "
          f"for {len(opened)} unique reviews across both searches. "
          f"{len(affordable)} of {len(eligible)} reviewed high-reliability "
          "projects fit the cap.")
    if affordable:
        safest = min(affordable, key=lambda row: (row[defects], row[effort]))
        describe(safest, columns)
        print(f"  The reference used {FLIGHT_EFFORT_LIMIT - safest[effort]:g} "
              "staff-months less than the assumed cap.")
        print("  Defect totals depend on project size. Use the reference "
              "only as a starting point until the flight scope is known.")
    else:
        print("  The reviewed files provide no reference setup within the cap.")


if __name__ == "__main__":
    main()
