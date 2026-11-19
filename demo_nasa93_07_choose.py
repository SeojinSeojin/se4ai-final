"""Recommend historical NASA software setups with a limited outcome review."""

import argparse
import math
from pathlib import Path
import random
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
GENERAL_REVIEWS = 12
FLIGHT_REVIEWS = 8

LEVELS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unknown",
}
PEOPLE = {
    "team": "Team cohesion", "acap": "Analyst capability",
    "pcap": "Programmer capability", "pcon": "Personnel continuity",
    "apex": "Application experience", "plex": "Platform experience",
    "ltex": "Language and tool experience",
}
PROCESS = {
    "pmat": "Process maturity", "resl": "Architecture and risk resolution",
    "docu": "Documentation", "tool": "Tool support",
    "site": "Multisite working support", "sced": "Schedule pressure rating",
}
CONTEXT = {
    "prec": "Familiarity with this kind of project", "flex": "Development flexibility",
    "rely": "Required reliability", "cplx": "Product complexity",
    "data": "Database size rating", "ruse": "Required reusability",
    "time": "Execution time constraint", "stor": "Storage constraint",
    "pvol": "Platform volatility",
}


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("enter a finite number greater than zero")
    return number


def show_setup(row, columns):
    for title, fields in (
        ("Team", PEOPLE), ("Process", PROCESS), ("Project context", CONTEXT)
    ):
        values = []
        for name, label in fields.items():
            value = row[columns[name]]
            values.append(f"{label.lower()} {LEVELS.get(value, value)}")
        print(f"  {title} — {', '.join(values)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=positive_number, default=10,
                        help="planned size in thousands of lines (default 10)")
    parser.add_argument("--budget", type=positive_number,
                        help="staff-month ceiling (default uses reviewed flight analogues)")
    args = parser.parse_args()
    random.seed(ezr.the.Seed)

    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name: at for at, name in enumerate(header)}
    size, effort, defects = (columns[name] for name in ("Kloc+", "Effort-", "Defects-"))
    metadata = ezr.Tbl([header])
    goals = [col.at for col in metadata.y]
    id_at = columns["idX"]

    # Simulate a catalog with setup ratings and a separate archive of outcomes.
    archive = {}
    catalog = []
    for row in source:
        archive[row[id_at]] = tuple(row[at] for at in goals)
        for at in goals:
            row[at] = "?"
        catalog.append(row)

    reviewed = {}

    def open_file(row):
        project = row[id_at]
        if project not in reviewed:
            reviewed[project] = archive[project]
        outcome = row.copy()
        for at, value in zip(goals, reviewed[project]):
            outcome[at] = value
        return outcome

    # ezr's scores require complete numeric goals. A file with a missing
    # outcome still counts as opened, but cannot serve as a scored example.
    def acquire(table, cap, label):
        candidates = table.rows.copy()
        labeled = []
        while candidates and len(labeled) < cap:
            def count_usable(row):
                result = label(row)
                if any(result[at] == "?" for at in goals):
                    raise MissingOutcome(row)
                return result

            try:
                if min(cap, len(candidates)) < ezr.the.Start:
                    labeled = [count_usable(row) for row in
                               random.sample(candidates, min(cap, len(candidates)))]
                else:
                    labeled = ezr.acquire(ezr.clone(table, candidates),
                                          min(cap, len(candidates)), count_usable)
            except MissingOutcome as error:
                candidates.remove(error.args[0])
        return labeled

    general = acquire(ezr.Tbl([header, *catalog]), GENERAL_REVIEWS, open_file)
    general_count = len(reviewed)
    print("1. Best overall setup with a limited file review")
    if general:
        scale = ezr.Tbl([header, *general])
        winner = min(general, key=lambda row: ezr.ydist(scale, row))
        print(f"  Start with project {winner[id_at]}'s setup. It had the best balance "
              f"among {len(general)} scored files, giving equal weight to more code "
              "delivered, fewer staff-months and fewer defects.")
        show_setup(winner, columns)
        print(f"  Recorded outcome — {winner[size]:g} thousand lines, "
              f"{winner[effort]:g} staff-months, {winner[defects]:,} defects.")
    else:
        print("  No reviewed project had all three outcomes recorded.")
    print(f"  Opened {general_count} of {len(catalog)} historical project files.")
    print()

    print("2. Fewest defects within budget for a critical flight project")
    analogues = [row for row in catalog if row[columns["rely"]] in {"h", "vh"}]
    print(f"  Used high or very high required reliability as a proxy for critical "
          f"flight work ({len(analogues)} catalog matches). Flight status is unrecorded.")
    flight_header = header.copy()
    flight_header[size] = "KlocX"

    def project_to_planned_size(row):
        outcome = open_file(row)
        if any(outcome[at] == "?" for at in goals) or outcome[size] <= 0:
            for at in goals:
                outcome[at] = "?"
            return outcome
        factor = args.size / outcome[size]
        outcome[effort] *= factor
        outcome[defects] *= factor
        return outcome

    flight = []
    unreviewed = []
    for row in analogues:
        if row[id_at] in reviewed:
            projected = project_to_planned_size(row)
            if projected[size] != "?":
                flight.append(projected)
        else:
            unreviewed.append(row)
    remaining = max(0, FLIGHT_REVIEWS - len(flight))
    flight.extend(acquire(ezr.Tbl([flight_header, *unreviewed]), remaining,
                          project_to_planned_size))
    if flight:
        if args.budget is None:
            ceiling = median(row[effort] for row in flight)
            basis = "median projected effort among the reviewed analogues"
        else:
            ceiling = args.budget
            basis = "your specified ceiling"
        print(f"  Planning case — {args.size:g} thousand lines and a "
              f"{ceiling:,.1f} staff-month ceiling ({basis}).")
        affordable = [row for row in flight if row[effort] <= ceiling]
        if affordable:
            winner = min(affordable, key=lambda row: (row[defects], row[effort]))
            print(f"  Use project {winner[id_at]}'s setup as the starting point. Of "
                  f"{len(affordable)} setups within the ceiling, it projects the "
                  f"fewest defects — about {winner[defects]:,.0f} at "
                  f"{winner[effort]:,.1f} staff-months.")
            show_setup(winner, columns)
        else:
            cheapest = min(flight, key=lambda row: row[effort])
            print(f"  No scored setup fit the ceiling. The lowest projected effort "
                  f"was {cheapest[effort]:,.1f} staff-months (project {cheapest[id_at]}).")
        print("  Projections scale each historical project's effort and defects by "
              "code size. Use them as planning estimates.")
    else:
        print("  No reviewed analogue had usable size, effort and defect records.")
    print(f"  Scored {len(flight)} analogues using {len(reviewed) - general_count} "
          f"additional files. Total opened across both decisions — "
          f"{len(reviewed)} of {len(catalog)}.")


class MissingOutcome(Exception):
    """A reviewed file cannot supply all of the outcomes needed for scoring."""


if __name__ == "__main__":
    main()
