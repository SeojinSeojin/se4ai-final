"""Estimate effort and defects from historical NASA software projects."""

import argparse
import math
from pathlib import Path
from statistics import median

import ezr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "details", nargs="*", metavar="FIELD=VALUE",
        help="Known project details, for example Kloc=25 rely=h. Omit unknowns.",
    )
    args = parser.parse_args()
    data_path = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
    history = ezr.Tbl(ezr.csv(str(data_path)))

    # An up-front estimate of size can be used when the requester supplies one.
    size = history.names.index("Kloc+")
    fields = {col.txt: col for col in history.x}
    fields["Kloc"] = history.cols[size]
    profile = {}
    for detail in args.details:
        name, separator, raw = detail.partition("=")
        if not separator or name not in fields or not raw.strip():
            parser.error(f"expected FIELD=VALUE with a field from {', '.join(fields)}")
        value = ezr.atom(raw)
        if value == "?":
            continue
        col = fields[name]
        if isinstance(col, ezr.Num):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                parser.error(f"{name} must be a positive number")
        elif value not in col.has:
            parser.error(f"{name} must be one of {', '.join(sorted(col.has))}")
        profile[col.at] = value

    rows = history.rows
    if profile:
        def distance(row):
            return ezr.dist(
                (ezr.gap(history.cols[at], value, row[at])
                 for at, value in profile.items()),
                len(profile),
            )

        ranked = sorted((distance(row), index) for index, row in enumerate(rows))
        cutoff = ranked[min(10, len(ranked)) - 1][0]
        rows = [rows[index] for gap, index in ranked if gap <= cutoff]
        print(f"Planning estimates based on {len(rows)} similar NASA projects.")
    else:
        print(f"No project details supplied. Using the medians of {len(rows)} "
              "historical NASA projects as an initial planning baseline.")

    for target, label, unit in (
        ("Effort-", "Budget", "staff-months"),
        ("Defects-", "QA should plan for", "defects"),
    ):
        at = history.names.index(target)
        values = [row[at] for row in rows if row[at] != "?"]
        if values:
            print(f"{label} about {math.ceil(median(values)):,} {unit}.")
        else:
            print(f"No historical {unit} are available for this estimate.")


if __name__ == "__main__":
    main()
