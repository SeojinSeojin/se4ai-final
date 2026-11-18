"""Screen NASA93 records and compare project effort with similar-sized work."""

from csv import DictReader
from heapq import nsmallest
from math import exp, isfinite, log
from statistics import median, quantiles

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, read_customers


def screen(projects):
    print("1. Which records should we check for possible data errors?")
    labels = {SIZE: "code size", EFFORT: "staff-months", DEFECTS: "defects"}
    rates = {}
    for field in (EFFORT, DEFECTS):
        values = [
            log(row[field]) - log(row[SIZE]) for row in projects.values()
            if all(row[name] is not None and isfinite(row[name]) and row[name] > 0
                   for name in (SIZE, field))
        ]
        if len(values) >= 2:
            low, _, high = quantiles(values, method="inclusive")
            spread = high - low
            rates[field] = (exp(low - 3 * spread), exp(high + 3 * spread))

    print("Check invalid values and extreme effort or defect counts for the code size.")
    for field, (low, high) in rates.items():
        print(f"  Historical review range per thousand lines: "
              f"{low:,.2f} to {high:,.2f} {labels[field]}.")
    clean = {}
    for project, row in projects.items():
        size = row[SIZE]
        issues = [
            f"invalid {label} ({row[field]:g})" for field, label in labels.items()
            if row[field] is not None and
            (not isfinite(row[field]) or row[field] < 0 or (field != DEFECTS and row[field] == 0))
        ]
        if size is not None and isfinite(size) and size > 0:
            for field, (low, high) in rates.items():
                value = row[field]
                if value is not None and isfinite(value) and value > 0:
                    rate = value / size
                    if not low <= rate <= high:
                        issues.append(f"{value:,.1f} {labels[field]} for {size:g} thousand "
                                      f"lines ({rate:,.2f} per thousand)")
        if issues:
            print(f"  {project} — " + ", ".join(issues))
        else:
            clean[project] = row
    print(f"{len(projects) - len(clean)} of {len(projects)} records flagged for source verification.")
    return clean


def compare_effort(projects):
    print("\n2. Which projects used far more or far less effort than similar projects?")
    print("Use up to ten other projects closest in code size, within half to twice the size.")
    print("Require five peers and list projects whose effort is")
    print("outside the peers' middle 80% and at least twice or at most half their median.")
    sized = {
        project: (log(row[SIZE]), row[EFFORT])
        for project, row in projects.items()
        if row[SIZE] is not None and row[EFFORT] is not None
    }
    higher, lower = [], []
    compared = 0
    for project, (size, effort) in sized.items():
        peers = nsmallest(
            10,
            ((abs(other_size - size), other_effort)
             for other, (other_size, other_effort) in sized.items()
             if other != project and abs(other_size - size) <= log(2)),
            key=lambda peer: peer[0],
        )
        if len(peers) < 5:
            continue
        compared += 1
        efforts = [amount for _, amount in peers]
        typical = median(efforts)
        ratio = effort / typical
        deciles = quantiles(efforts, n=10, method="inclusive")
        result = (ratio, project, effort, typical, len(peers))
        if ratio >= 2 and effort > deciles[-1]:
            higher.append(result)
        elif ratio <= 0.5 and effort < deciles[0]:
            lower.append(result)

    print(f"Compared {compared} of {len(projects)} unflagged projects. "
          "Similarity is based on code size alone.")
    for label, results, reverse in (("Much more effort", higher, True),
                                    ("Much less effort", lower, False)):
        print(f"\n{label} ({len(results)} projects met the rule)")
        for ratio, project, effort, typical, count in sorted(results, reverse=reverse):
            print(f"  {project} — {projects[project][SIZE]:g} thousand lines, "
                  f"{effort:,.1f} vs. {typical:,.1f} staff-months typical "
                  f"({ratio:.2f}× the median of {count} peers)")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        labels = [f"Project {row['idX'].strip()} (CSV line {line})"
                  for line, row in enumerate(DictReader(source), start=2)]
    projects = dict(zip(labels, (row for _, row in read_customers(DATA)), strict=True))
    compare_effort(screen(projects))


if __name__ == "__main__":
    main()
