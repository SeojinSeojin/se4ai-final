"""Spot possible data errors and unusual effort in NASA software projects."""

from math import exp, isfinite, log
from statistics import quantiles

from demo_nasa93_01_remember import project_label, read_projects
from demo_nasa93_05_blame import effort_gaps


def flag_records(projects):
    flagged = set()
    rates = []
    print("\nWhich records should we check for possible typos?")
    for row in projects:
        for field, label, positive in (
            ("Kloc", "code size", True), ("Effort", "staff-months", True),
            ("Defects", "expected defect count", False),
        ):
            value = row[field]
            if value is not None and (
                not isfinite(value) or value < 0 or (positive and value == 0)
            ):
                flagged.add(row["record"])
                print(f"  Project {project_label(row)} — invalid {label} ({value:g}).")
        if (row["record"] not in flagged
                and row["Kloc"] is not None and row["Effort"] is not None):
            rates.append((row, log(row["Effort"]) - log(row["Kloc"])))

    if len(rates) >= 4:
        low, _, high = quantiles([rate for _, rate in rates], method="inclusive")
        spread = high - low
        lower, upper = low - 3 * spread, high + 3 * spread
        print(f"  Check extreme effort per thousand lines, below {exp(lower):.2f} "
              f"or above {exp(upper):.2f} staff-months.")
        for row, rate in rates:
            if rate < lower or rate > upper:
                flagged.add(row["record"])
                print(f"  Project {project_label(row)} — {row['Effort']:,.1f} staff-months "
                      f"for {row['Kloc']:g} thousand lines "
                      f"({exp(rate):.1f} staff-months per thousand lines).")
    print(f"  Records flagged — {len(flagged)}. Check the original entries to confirm any typo.")
    return flagged


def show_effort_gaps(projects, flagged):
    eligible = [row for row in projects if row["record"] not in flagged
                and row["Kloc"] is not None and row["Effort"] is not None]
    gaps = sorted(effort_gaps(eligible), key=lambda entry: entry[1])
    print("\nWhich projects used far more or far less effort than similar projects?")
    print("  Each benchmark is the median effort of up to 10 other projects closest")
    print("  in delivered code size. Flagged records and those missing size or effort")
    print(f"  were excluded. Compared {len(gaps)} projects by size alone.")
    for heading, matches in (
        ("At least twice the typical effort", [(row, gap) for row, gap in reversed(gaps)
                                               if gap >= 1]),
        ("At most half the typical effort", [(row, gap) for row, gap in gaps if gap <= -0.5]),
    ):
        print(f"  {heading} ({len(matches)} projects)")
        for row, gap in matches:
            effort = row["Effort"]
            print(f"    Project {project_label(row)} — {row['Kloc']:g} thousand lines, "
                  f"{effort:,.1f} vs {effort / (1 + gap):,.1f} typical staff-months "
                  f"({gap:+.0%}).")


def main():
    projects = list(read_projects())
    print(f"Reviewed {len(projects)} NASA project records.")
    show_effort_gaps(projects, flag_records(projects))


if __name__ == "__main__":
    main()
