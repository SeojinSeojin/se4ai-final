"""Spot questionable NASA93 records and unusually high or low project effort."""

from math import exp, log
from statistics import median, quantiles

from demo_marketing_09_spot import usable
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_02_guess import estimate

LABELS = {SIZE: "thousand lines of code", EFFORT: "staff-months", DEFECTS: "defects"}


def review_records(projects):
    print("\nWhich records should Morgan verify for possible typos?")
    ceilings = {}
    for field in (EFFORT, DEFECTS):
        rates = [
            log(row[field]) - log(row[SIZE]) for _, row in projects
            if all(usable(row[name]) and row[name] > 0 for name in (SIZE, field))
        ]
        if len(rates) >= 2:
            lower, _, upper = quantiles(rates, method="inclusive")
            ceilings[field] = exp(upper + 3 * (upper - lower))

    print("Check invalid counts and exceptionally high effort or defect counts for the code size.")
    if ceilings:
        limits = ", ".join(f"{limit:,.1f} {LABELS[field]}" for field, limit in ceilings.items())
        print(f"Historical screening limits per thousand lines of code are {limits}.")
    print("Check flagged entries against the source records before treating them as errors.")

    clean = []
    for line, row in projects:
        reasons = []
        for field, label in LABELS.items():
            value = row[field]
            if value is None:
                continue
            if (not usable(value) or value < 0 or (field in (SIZE, EFFORT) and value == 0)
                    or (field == DEFECTS and not value.is_integer())):
                reasons.append(f"invalid value ({value:g} {label})")
            elif field in ceilings and usable(row[SIZE]) and row[SIZE] > 0:
                rate = value / row[SIZE]
                if rate > ceilings[field]:
                    reasons.append(f"{value:,.1f} {label} for {row[SIZE]:g} thousand lines "
                                   f"({rate:,.1f} per thousand lines)")
        if reasons:
            print(f"  CSV line {line} — " + "; ".join(reasons))
        else:
            clean.append((line, row))

    print(f"{len(projects) - len(clean)} of {len(projects)} records flagged for verification.")
    return clean


def compare_effort(projects):
    print("\nWhich projects used far more or far less effort than similar projects?")
    print("Each project is compared with the five other projects closest in code size")
    print("on a logarithmic scale. Records flagged for verification are left out.")
    print("A project is listed if its effort is at least double or at most half the")
    print("peer median and falls outside the middle 80% of peer efforts.")

    eligible = [(line, row) for line, row in projects if None not in (row[SIZE], row[EFFORT])]
    above, below = [], []
    compared = 0
    for line, row in eligible:
        size, actual = row[SIZE], row[EFFORT]
        peers = estimate([peer for other, peer in eligible if other != line], size, EFFORT)
        if len(peers) < 5:
            continue
        compared += 1
        typical = median(peers)
        low, *_, high = quantiles(peers, n=10, method="inclusive")
        result = (abs(actual - typical), line, size, actual, typical)
        if actual >= 2 * typical and actual > high:
            above.append(result)
        elif actual <= typical / 2 and actual < low:
            below.append(result)

    print(f"Compared {compared} projects. Skipped {len(projects) - compared} unflagged "
          "projects with missing data or too few peers.")
    for label, results in (("Used far more", above), ("Used far less", below)):
        print(f"\n{label} effort ({len(results)} projects)")
        for gap, line, size, actual, typical in sorted(results, key=lambda item: (-item[0], item[1])):
            print(f"  CSV line {line} — {size:g} thousand lines, {actual:,.1f} staff-months "
                  f"vs. {typical:,.1f} typical ({gap:,.1f} staff-month gap)")


def main():
    print("NASA software effort review (CSV line numbers include the header).")
    compare_effort(review_records(list(load_customers(DATA))))


if __name__ == "__main__":
    main()
