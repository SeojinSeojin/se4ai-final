"""Choose NASA93 project setups using a limited number of outcome lookups."""

from pathlib import Path
from statistics import quantiles

import ezr
from demo_nasa93_01_remember import show_project
from demo_nasa93_02_guess import OUTCOMES
from demo_nasa93_05_blame import LABELS, RATINGS


LOOKUPS_PER_GROUP = 12
FLIGHT_RELIABILITY = {"h", "vh", "xh"}
SETUP = ("team", "pmat", "resl", "acap", "pcap", "pcon", "tool")


def show_setup(table, row):
    show_project(row, table.names.index("idX"), table.y)
    labels = {col.txt: label for col, label in zip(table.x, LABELS, strict=True)}
    for name in SETUP:
        rating = row[table.names.index(name)]
        print(f"    {labels[name]} — {RATINGS.get(rating, 'unrecorded')}")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    names, *records = ezr.csv(str(path))
    catalog = ezr.Tbl([names])
    goals = [col.at for col in catalog.y]
    project_id, reliability, effort, defects = map(
        names.index, ("idX", "rely", *OUTCOMES)
    )
    archive = {row[project_id]: row for row in records}
    for record in records:
        row = record.copy()
        for at in goals:
            row[at] = "?"
        ezr.addRow(catalog, row)

    def open_file(row):
        return archive[row[project_id]]

    # Reserve lookups for high-reliability work so it has its own comparison.
    flight, other = [], []
    for row in catalog.rows:
        (flight if row[reliability] in FLIGHT_RELIABILITY else other).append(row)

    flight_files, other_files = (
        ezr.acquire(ezr.clone(catalog, group), LOOKUPS_PER_GROUP, open_file)
        for group in (flight, other)
    )
    reviewed = flight_files + other_files
    complete = ezr.clone(catalog, [
        row for row in reviewed if all(row[at] != "?" for at in goals)
    ])
    best = min(complete.rows, key=lambda row: ezr.ydist(complete, row))

    print(f"Simulated opening {len(reviewed)} of {len(records)} historical files "
          f"for results, including {len(flight_files)} high-reliability projects.")
    print("We used project ratings to steer the search toward setups resembling "
          "those with better results in the files already opened.")

    print("\nWhich setup gave the best overall results?")
    print("  Use the setup from this project as a benchmark. It came closest to "
          "delivering more code with less effort and fewer defects, giving all "
          "three measures equal weight within the reviewed sample.")
    show_setup(catalog, best)

    print("\nWhich setup should we use for a mission-critical flight project?")
    print("  We use high or higher required reliability as a stand-in for flight "
          "work because the archive has no flight/ground flag.")
    flight_results = [row for row in flight_files
                      if row[effort] != "?" and row[defects] != "?"]
    # Follow the prior budget review's upper-quartile planning convention.
    cap = quantiles([row[effort] for row in flight_results], method="inclusive")[2]
    affordable = [row for row in flight_results if row[effort] <= cap]
    safest = min(affordable, key=lambda row: (row[defects], row[effort]))
    print(f"  With no approved budget supplied, use {cap:,.1f} staff-months as "
          "the planning ceiling. That is the 75th percentile of effort among "
          "the reviewed high-reliability projects with both outcomes recorded.")
    print(f"  This setup had the fewest recorded defects among the "
          f"{len(affordable)} projects within that ceiling.")
    show_setup(catalog, safest)
    print(f"    Required reliability — {RATINGS[safest[reliability]]}")
    print("  Check that the new project's planned size is comparable before using "
          "these effort and defect counts. They are historical results from a "
          "small, targeted sample, and the setup alone cannot guarantee them.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
