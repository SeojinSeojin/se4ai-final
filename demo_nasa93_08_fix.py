"""Find small staffing and quality changes supported by NASA project records."""

from random import Random

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, DEFECTS, SIZE, load_moot
from demo_nasa93_04_flow import OUTCOMES
from demo_nasa93_05_blame import FACTORS, RATINGS
from demo_nasa93_07_choose import MIN_PROJECTS, SETUP, options, rates

PEERS = 30
LEVELS = tuple(RATINGS)


def change_size(before, after):
    return sum(abs(LEVELS.index(a) - LEVELS.index(b)) for a, b in zip(before, after))


def report(example, quality=False):
    _, record, row, baseline, choices, cap = example
    setup, count, effort, defects = baseline
    size = row[SIZE]
    target = min(choice[3] for choice in choices)
    if quality:
        print(f"Project {record} recorded {row[DEFECTS] / size:.1f} defects per 1,000 lines. "
              f"Its setup's peer median was {defects:.1f}, versus {target:.1f} "
              "for the best-performing comparable setup.")
        eligible = [choice for choice in choices if choice[3] <= target]
        rank = lambda choice: (choice[2], change_size(setup, choice[0]))
    else:
        print(f"At {size:g} thousand lines, project {record}'s current setup projects to "
              f"{effort * size:,.1f} staff-months against a {cap * size:,.1f} staff-month budget.")
        eligible = [choice for choice in choices if choice[2] <= cap]
        rank = lambda choice: (change_size(setup, choice[0]), choice[3], choice[2])

    if not eligible:
        print("No setup with enough historical support met the budget.")
        return

    revised, peers, new_effort, new_defects = min(eligible, key=rank)
    for field, old, new in zip(SETUP, setup, revised):
        if old != new:
            print(f"Raise" if LEVELS.index(new) > LEVELS.index(old) else "Lower", end=" ")
            print(f"{FACTORS[field].lower()} from {RATINGS[old]} to {RATINGS[new]}.")
    print(f"Across {count} current-setup peers and {peers} proposed-setup peers, "
          f"the estimates move from {effort * size:,.1f} to {new_effort * size:,.1f} "
          f"staff-months and from {defects:.1f} to {new_defects:.1f} defects per 1,000 lines.")


def main():
    projects = [(record, row) for record, row in load_moot(DATA)
                if row.get(SIZE, 0) > 0 and all(key in row for key in OUTCOMES)]
    Random(42).shuffle(projects)
    split = len(projects) // 5
    history = [row for _, row in projects[split:]]
    closest = find_neighbors(history, (SIZE,), neighbors=PEERS)
    budget_cases, quality_cases = [], []
    for record, row in projects[:split]:
        peers = closest(row)
        choices = options([peer for peer in peers
                           if all(peer.get(key, "").strip() in RATINGS for key in SETUP)])
        setup = tuple(row.get(key, "").strip() for key in SETUP)
        baseline = next((choice for choice in choices if choice[0] == setup), None)
        if baseline is None:
            continue
        cap, _ = rates(peers)
        _, _, effort, defects = baseline
        if effort > cap > 0:
            budget_cases.append((effort / cap, record, row, baseline, choices, cap))
        if defects > min(choice[3] for choice in choices):
            quality_cases.append((row[DEFECTS] / row[SIZE], record, row, baseline, choices, cap))

    print("Historical examples use a fixed held-out fifth of the project records. "
          "Project numbers are CSV data-row numbers.")
    print(f"Each example keeps code size fixed and uses the {PEERS} closest projects "
          f"by size from the remaining records. Each setup needs at least {MIN_PROJECTS} peers.")

    print("\nWhat is the smallest change that brings the proposal within budget?")
    print("The budget uses the peer median staff-months per 1,000 lines. We use the example "
          "with the largest projected overrun in percentage terms and count rating steps to find the smallest change.")
    if budget_cases:
        report(max(budget_cases))
    else:
        print("No held-out example had a supported setup projected to exceed its budget.")

    print("\nWhat is the cheapest change that reaches the best teams' defect rate?")
    print("We use the highest observed defect rate among examples whose setup trails the best "
          "comparable setup. Each project stands in for a team. Cheapest means the fewest "
          "estimated staff-months among setups that reach the lowest peer median defect rate.")
    if quality_cases:
        report(max(quality_cases), quality=True)
    else:
        print("No held-out example with a supported setup trailed its best comparable setup.")

    print("\nThese are historical planning estimates. The records give no implementation costs "
          "for changing a rating and cannot establish how much a change would actually save.")


if __name__ == "__main__":
    main()
