"""Choose NASA93 precedents with a limited budget for opening outcome records."""

import random
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
TRAIN_FILES = 20
CHECK_FILES_PER_ASK = 4
SEED = 42

SETUP_FACTORS = {
    "prec": "experience with similar projects",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "schedule constraint",
    "rely": "required software reliability",
}
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unknown",
}


def show_setup(names, row):
    print("Use this historical setup as a starting point:")
    for name, description in SETUP_FACTORS.items():
        rating = row[names.index(name)]
        print(f"  {description.capitalize()}: {RATINGS.get(rating, rating)}")


def main():
    source = ezr.csv(str(DATA))
    names = [*next(source), "RecordX"]
    record = names.index("RecordX")
    project, size, effort, defects, reliability = (
        names.index(name)
        for name in ("idX", "Kloc+", "Effort-", "Defects-", "rely")
    )
    goals = [at for at, name in enumerate(names) if name.endswith(("+", "-"))]
    # Project IDs can repeat. The data row number identifies each file.
    archive = {number: [*row, number] for number, row in enumerate(source, 1)}
    profiles = []
    for original in archive.values():
        profile = original.copy()
        for at in goals:
            profile[at] = "?"
        profiles.append(profile)

    opened = {}

    def open_file(profile):
        identifier = profile[record]
        if identifier not in opened:
            opened[identifier] = archive[identifier]
        return opened[identifier]

    def high_reliability(row):
        return row[reliability] in {"h", "vh", "xh"}

    random.seed(SEED)
    random.shuffle(profiles)
    split = len(profiles) // 2
    pool = ezr.Tbl([names, *profiles[:split]])
    checks = profiles[split:]
    reviewed = ezr.acquire(pool, cap=TRAIN_FILES, label=open_file)
    training = ezr.clone(pool, reviewed)
    overall_candidates = sorted(checks, key=ezr.ranker(training))
    overall_checks = [open_file(row) for row in overall_candidates[:CHECK_FILES_PER_ASK]]
    overall = min(overall_checks, key=lambda row: ezr.ydist(training, row))

    # Reliability is recorded in the proposal ratings. Use it as a proxy
    # for flight-critical work because the archive has no flight/ground flag.
    reliable_training = [row for row in reviewed if high_reliability(row)]
    effort_limit = median(row[effort] for row in reliable_training)

    def flight_priority(profile):
        neighbors = sorted(
            reliable_training,
            key=lambda row: (ezr.xdist(pool, profile, row), row[record]),
        )[:3]
        predicted_effort = median(row[effort] for row in neighbors)
        predicted_defects = median(row[defects] for row in neighbors)
        return (predicted_effort > effort_limit, predicted_defects, predicted_effort)

    flight_candidates = sorted(
        (row for row in checks if high_reliability(row)), key=flight_priority
    )
    flight_checks = [open_file(row) for row in flight_candidates[:CHECK_FILES_PER_ASK]]
    affordable = [row for row in flight_checks if row[effort] <= effort_limit]

    def describe(row):
        return (
            f"Project {row[project]} (archive row {row[record]}) used "
            f"{row[effort]:,g} staff-months "
            f"and recorded {row[defects]:,g} defects for "
            f"{row[size]:,g} thousand lines of code."
        )

    print("NASA93 | Budget and quality choices")
    print(
        f"Reviewed outcomes for {len(opened)} of {len(archive)} projects "
        f"({len(opened) / len(archive):.0%}). Used {len(reviewed)} files to learn "
        f"which profiles to check and {len(opened) - len(reviewed)} separate "
        "files to compare finalists. The CSV simulates these file lookups."
    )
    print("\n1. Best overall team and process setup")
    print(
        f"Among {len(overall_checks)} finalists, project {overall[project]} "
        "had the best combined score. The score gives equal weight to delivering "
        "more code, spending fewer staff-months, and having fewer defects."
    )
    print(describe(overall))
    show_setup(names, overall)

    print("\n2. Fewest defects within a flight project budget")
    print(
        "Used projects rated high or above for required reliability as flight "
        "comparisons. In the absence of a budget figure, used "
        f"{effort_limit:,g} staff-months, the median for the "
        f"{len(reliable_training)} high-reliability training projects."
    )
    print(
        f"{len(affordable)} of {len(flight_checks)} flight finalists met that cap."
    )
    if affordable:
        flight = min(affordable, key=lambda row: (row[defects], row[effort]))
        print("Choose the setup with the fewest defects among those within the cap.")
        print(describe(flight))
        show_setup(names, flight)
    else:
        print("No checked setup qualifies for this budget.")
    print(
        "\nThese are historical comparisons. The flight figures apply to the "
        "reference project's size and scope. Meeting a flight reliability "
        "requirement still depends on verification for the new mission."
    )


if __name__ == "__main__":
    main()
