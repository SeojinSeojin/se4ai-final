"""Choose historical NASA software setups under a limited file-review budget."""

import argparse
from pathlib import Path
from statistics import median

import ezr


REVIEW_BUDGET = 12
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unrecorded",
}
SETUP = {
    "team": "Team cohesion",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "pmat": "Process maturity",
    "resl": "Architecture and risk resolution",
    "prec": "Similarity to past work",
    "flex": "Development flexibility",
    "tool": "Software tool support",
    "site": "Multisite coordination",
    "sced": "Schedule rating",
}
CONTEXT = {
    "rely": "Required reliability",
    "data": "Database size",
    "cplx": "Product complexity",
    "ruse": "Required reusability",
    "docu": "Documentation requirements",
    "time": "Execution time constraint",
    "stor": "Storage constraint",
    "pvol": "Platform volatility",
}


def review(names, archive, project_id):
    """Expose project profiles to ezr and reveal outcomes on demand."""
    profiles = ezr.Tbl([names])
    goals = [col.at for col in profiles.y]
    records = {record[project_id]: record for record in archive}
    for record in archive:
        profile = record.copy()
        for at in goals:
            profile[at] = "?"
        ezr.addRow(profiles, profile)

    opened = set()

    def open_file(profile):
        identifier = profile[project_id]
        opened.add(identifier)
        return records[identifier]

    reviewed = ezr.acquire(profiles, cap=REVIEW_BUDGET, label=open_file)
    complete = [row for row in reviewed if all(row[at] != "?" for at in goals)]
    return ezr.clone(profiles, complete), len(opened)


def describe(row, columns):
    for title, fields in (("Team and process setup", SETUP),
                          ("Project conditions", CONTEXT)):
        details = ", ".join(
            f"{label.lower()} {RATINGS.get(row[columns[key]], row[columns[key]])}"
            for key, label in fields.items()
        )
        print(f"  {title} — {details}.")
    print(
        f"  Project {row[columns['idX']]} delivered {row[columns['Kloc+']]:g} "
        f"thousand lines of code in {row[columns['Effort-']]:g} staff-months "
        f"and recorded {row[columns['Defects-']]:,} defects."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=float, metavar="STAFF_MONTHS",
                        help="flight effort ceiling (default: median reviewed effort)")
    args = parser.parse_args()
    if args.budget is not None and not 0 < args.budget < float("inf"):
        parser.error("--budget must be a finite positive number")

    path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    source = ezr.csv(str(path))
    names = next(source)
    archive = list(source)
    columns = {name: index for index, name in enumerate(names)}
    reviewed, opened = review(names, archive, columns["idX"])

    print(f"Opened {opened} of {len(archive)} historical project files in a simulation.")
    print("After a small random start, ezr picked each next file using similarities "
          "to the better-performing profiles reviewed so far.")
    if not reviewed.rows:
        print("Neither decision has a reviewed project with complete outcomes.")
        return

    print("\n1. Best overall setup among the reviewed projects")
    print("  Gave equal weight to more code delivered, less effort, and fewer defects.")
    overall = min(reviewed.rows, key=lambda row: ezr.ydist(reviewed, row))
    describe(overall, columns)

    print("\n2. Fewest recorded defects for a flight project within budget")
    effort, defects = columns["Effort-"], columns["Defects-"]
    budget = args.budget
    if budget is None:
        budget = median(row[effort] for row in reviewed.rows)
        print(f"  Assumed a ceiling of {budget:g} staff-months, the median reviewed effort.")
    else:
        print(f"  Applied the supplied ceiling of {budget:g} staff-months.")
    affordable = [row for row in reviewed.rows if row[effort] <= budget]
    if affordable:
        flight = min(affordable, key=lambda row: (row[defects], row[effort]))
        print(f"  Lowest recorded defect count among {len(affordable)} projects within the ceiling.")
        describe(flight, columns)
    else:
        print("  No reviewed project met the effort ceiling.")
    print("  The archive has no flight/ground flag. Use this as a historical "
          "reference and check it against planned flight scope and assurance requirements.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
