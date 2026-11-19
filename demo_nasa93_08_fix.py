"""Find a scope cut and a team improvement using NASA project history."""

from collections import defaultdict
from math import floor
from statistics import median, quantiles

from demo_nasa93_01_remember import BUGS, DATA, EFFORT, SIZE, read_customers
from demo_nasa93_04_flow import LIMITS_PER_KLOC, forecast
from demo_nasa93_05_blame import FACTORS, RATINGS
from demo_nasa93_07_choose import PLANNED_SIZE


TEAM_LEVERS = {"pmat", "acap", "pcap", "apex", "plex", "ltex", "tool"}


def fix_budget(rows):
    effort, _ = forecast(rows, PLANNED_SIZE)
    budget = PLANNED_SIZE * LIMITS_PER_KLOC[0]
    lines = PLANNED_SIZE * 1_000
    print("1. Smallest scope cut to meet the budget")
    print(f"  The {lines:,}-line proposal is forecast at {effort:,.1f} staff-months "
          f"against a fixed cap of {budget:,.0f}.")
    if effort <= budget:
        print("  The forecast fits the cap without a scope cut.")
        return
    affordable = floor(lines * budget / effort)
    print(f"  Defer at least {lines - affordable:,} lines of implementation, leaving "
          f"at most {affordable:,} lines for this release.")
    print("  This is the smallest whole-line cut if effort scales with code size "
          "at the forecast rate and the budget stays fixed.")


def fix_quality(projects):
    print("\n2. Cheapest team change to match the best defect rates")
    lower, typical, _ = quantiles(
        [row[BUGS] / row[SIZE] for _, row in projects], method="inclusive"
    )
    groups = defaultdict(list)
    for line, row in projects:
        profile = tuple(row[name] for name in FACTORS)
        if all(level in RATINGS for level in profile):
            groups[profile].append((line, row))

    rates = {
        profile: median(row[BUGS] / row[SIZE] for _, row in group)
        for profile, group in groups.items()
    }
    for line, row in sorted(projects, key=lambda item: abs(item[1][SIZE] - PLANNED_SIZE)):
        current = tuple(row[name] for name in FACTORS)
        if rates.get(current, 0) <= typical:
            continue
        options = []
        for peer, rate in rates.items():
            if rate > lower:
                continue
            changes = [
                (name, old, new) for name, old, new in zip(FACTORS, current, peer)
                if old != new
            ]
            if all(name in TEAM_LEVERS for name, _, _ in changes):
                options.append((changes, rate, groups[peer]))
        if options:
            changes, rate, peers = min(options, key=lambda option: (len(option[0]), option[1]))
            print(f"  Example team from CSV line {line}, the closest project to "
                  f"{PLANNED_SIZE:,},000 lines with an above-median defect profile and "
                  "a qualifying comparison.")
            for name, old, new in changes:
                print(f"  Change {FACTORS[name].lower()} from {RATINGS[old]} to {RATINGS[new]}.")
            print(f"  Median recorded defects per 1,000 lines were {rates[current]:.1f} "
                  f"across {len(groups[current])} project(s) with the current ratings and "
                  f"{rate:.1f} across {len(peers)} with the proposed ratings. "
                  f"The best quarter of projects recorded {lower:.1f} or fewer.")
            print("  With no implementation prices, cheapest means the fewest team or "
                  "process rating changes. The comparison holds other ratings fixed "
                  "and shows historical outcomes.")
            return
    print("  No above-median team profile has a comparable setup in the best quarter.")


def main():
    projects = [
        (line, {name: value.strip() if isinstance(value, str) else value
                for name, value in row.items()})
        for line, row in read_customers(DATA)
        if row[SIZE] is not None and row[SIZE] > 0
    ]
    fix_budget([row for _, row in projects])
    fix_quality([(line, row) for line, row in projects if row[BUGS] is not None])


if __name__ == "__main__":
    main()
