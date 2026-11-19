"""Spot questionable NASA project records and unusual effort among size peers."""

from math import isfinite, log
from statistics import median

from demo_marketing_02_guess import nearest_customers
from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE, read_customers


def data_issues(row, typical_rate):
    for column, label, allow_zero in (
        (SIZE, "code size", False), (EFFORT, "effort", False), (BUGS, "defect count", True)
    ):
        value = row[column]
        if value is None:
            if column != BUGS:
                yield f"missing {label}"
        elif (not isfinite(value) or value < 0 or (value == 0 and not allow_zero)
              or (column == BUGS and not value.is_integer())):
            yield f"invalid {label} ({value:g})"

    size, effort = row[SIZE], row[EFFORT]
    if typical_rate and size and effort and size > 0 and effort > 0:
        rate = effort / size
        if rate >= 10 * typical_rate or rate <= typical_rate / 10:
            yield (f"{effort:,.1f} staff-months for {size:g} KLOC "
                   f"({rate:.1f} staff-months per KLOC)")


def print_effort(projects):
    print("\n2. Which projects used much more or less effort than similar builds?")
    print("For each project, take the median effort per KLOC of the seven other")
    print("projects closest in code size by ratio, then scale it to this project's size.")
    print("Flag at least twice or at most half the expected effort. Code size is the")
    print("basis for comparison, so differences may reflect scope or complexity.")
    higher, lower = [], []
    for line, row in projects:
        peers = nearest_customers(
            [peer for peer_line, peer in projects if peer_line != line],
            row, ("log_size",), EFFORT,
        )[:7]
        if not peers:
            continue
        expected = row[SIZE] * median(peer[EFFORT] / peer[SIZE] for peer in peers)
        ratio = row[EFFORT] / expected
        result = ratio, line, row[SIZE], row[EFFORT], expected, len(peers)
        if ratio >= 2:
            higher.append(result)
        elif ratio <= 0.5:
            lower.append(result)

    print(f"Eligible projects after the data checks: {len(projects)}.")
    for label, matches in (
        ("Much more effort", sorted(higher, key=lambda result: -result[0])),
        ("Much less effort", sorted(lower)),
    ):
        print(f"\n{label} | {len(matches)} projects")
        for ratio, line, size, actual, expected, count in matches:
            print(f"  CSV line {line:>2} | {size:g} KLOC | {actual:,.1f} vs. "
                  f"{expected:,.1f} expected staff-months ({ratio:.2f}x, {count} peers)")


def main():
    projects = list(read_customers(DATA))
    rates = [
        row[EFFORT] / row[SIZE] for _, row in projects
        if all(row[name] is not None and isfinite(row[name]) and row[name] > 0
               for name in (SIZE, EFFORT))
    ]
    typical_rate = median(rates) if rates else None
    print(f"Checked {len(projects)} NASA projects. CSV line numbers include the header.")
    print("KLOC means thousands of lines of code.")
    print("\n1. Which records should we verify against the source?")
    if typical_rate is not None:
        print(f"The median is {typical_rate:.1f} staff-months per KLOC. Review rates")
        print("at least ten times or at most one tenth of that median, as well as")
        print("missing size or effort and invalid size, effort, or defect counts.")
    eligible = []
    for line, row in projects:
        issues = list(data_issues(row, typical_rate))
        if issues:
            print(f"  CSV line {line:>2} | " + ", ".join(issues))
        else:
            eligible.append((line, {**row, "log_size": log(row[SIZE])}))
    print(f"{len(projects) - len(eligible)} records to verify. Extreme values may be genuine.")
    print_effort(eligible)


if __name__ == "__main__":
    main()
