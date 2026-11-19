"""Check two staffing and schedule claims against NASA project history."""

from statistics import median

import ezr
from demo_nasa93_01_remember import DATA


def compare(groups, outcome, unit, direction, size=None):
    samples = [
        sorted(row[outcome] if size is None else row[outcome] / row[size]
               for row in group
               if row[outcome] != "?" and
               (size is None or (row[size] != "?" and row[size] > 0)))
        for group in groups
    ]
    first, second = samples
    if min(map(len, samples)) < 2:
        print(f"  Too few projects to compare {unit}.")
        return False
    a, b = map(median, samples)
    separated = not ezr.ks(first, second) and not ezr.cliffs(first, second)
    print(f"  Median {unit}: {a:,.2f} ({len(first)} projects) vs "
          f"{b:,.2f} ({len(second)} projects).")
    return separated and direction * (a - b) > 0


def main():
    source = ezr.csv(str(DATA))
    columns = {name: i for i, name in enumerate(next(source))}
    rows = list(source)
    size = columns["Kloc+"]

    checks = (
        ("Do top-rated analysts need less effort?", "acap", "vh", {"h", "n"},
         "Very-high analyst capability vs high or nominal capability.",
         "Effort-", "staff-months", -1, "lower effort"),
        ("Do squeezed schedules produce buggier software?", "sced", "l", {"n"},
         "Low schedule rating (compressed) vs nominal schedule rating.",
         "Defects-", "defects", 1, "more defects"),
    )
    print(f"Evidence from {len(rows)} historical NASA software projects.")
    for question, field, rating, baseline, labels, outcome, unit, direction, claim in checks:
        print(f"\n{question}")
        print(labels)
        group = columns[field]
        groups = ([row for row in rows if row[group] == rating],
                  [row for row in rows if row[group] in baseline])
        total = compare(groups, columns[outcome], unit, direction)
        rate = compare(groups, columns[outcome], f"{unit} per 1,000 lines", direction, size)
        if total and rate:
            print(f"  The comparison supports {claim} both in total and per 1,000 lines.")
        elif total or rate:
            measure = "in total" if total else "per 1,000 lines"
            print(f"  The comparison supports {claim} {measure} only.")
        else:
            print(f"  The historical data give no clear evidence of {claim}.")

    print("\nWe look for both a difference beyond sampling noise (5% test per comparison)")
    print("and a meaningful tendency for projects in one group to rank above the other.")
    print("The per-line figures account for code volume. These historical comparisons")
    print("cannot establish what changing staffing or schedules would cause.")


if __name__ == "__main__":
    main()
