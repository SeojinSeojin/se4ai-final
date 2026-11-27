"""Find small changes to NASA project plans using comparable completed projects."""

from itertools import combinations, product
from statistics import median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_04_flow import review_limits
from demo_nasa93_05_blame import DRIVERS, LEVELS
from demo_nasa93_06_justify import closest, rating


# Keep scope and technical requirements fixed. Consider improvements the office
# could pursue through staffing, process, or tooling.
LEVERS = ("resl", "pmat", "team", "acap", "pcap", "tool")
STEPS = {level: index for index, level in enumerate(LEVELS)}


def estimate(history, plan):
    fields = tuple(field for field in DRIVERS if rating(plan, field) is not None)
    peers = closest(history, plan, fields)
    return tuple(median(peer[target] for peer in peers) for target in (EFFORT, DEFECTS))


def find_change(history, plan, meets_target):
    options = {}
    for field in LEVERS:
        current = STEPS.get(rating(plan, field))
        if current is not None:
            options[field] = [
                (STEPS[level] - current, field, level)
                for level in LEVELS
                if STEPS[level] > current
                and any(rating(row, field) == level for row in history)
            ]

    candidates = sorted(
        (sum(step for step, _, _ in edits), edits)
        for count in (1, 2)
        for fields in combinations(options, count)
        for edits in product(*(options[field] for field in fields))
    )
    for cost, edits in candidates:
        revised = dict(plan)
        revised.update((field, level) for _, field, level in edits)
        effort, bugs = estimate(history, revised)
        if meets_target(effort, bugs):
            return cost, edits, effort, bugs
    return None


def main():
    records = [(number, row) for number, row in enumerate(load_customers(DATA), 1)
               if row[SIZE] and row[SIZE] > 0 and None not in (row[EFFORT], row[DEFECTS])]
    if len(records) < 3:
        print("Too few completed projects to answer either question.")
        return

    print("NASA software budget and quality review")
    print("No live proposal or team was supplied. Each example uses a historical")
    print("project's size and ratings, with its results held out of the estimate.")
    print("We show the first flagged example for each question with a change that")
    print("meets its target without worsening the other estimate.")
    print("Estimates use the middle results from up to five projects closest in size")
    print("and ratings. Size and requirements stay fixed. We test improvements to")
    print("up to two staffing, process or tooling ratings using levels seen in the data.")
    print("Each rating step counts equally as a proxy for change cost. The records")
    print("contain no implementation prices or evidence of what a change would cause.")

    for goal, question in enumerate(("What is the smallest change to meet the budget?",
                                     "What is the cheapest change to match the best teams?")):
        print(f"\n{goal + 1}. {question}")
        for number, plan in records:
            history = [row for _, row in records if row is not plan]
            effort, bugs = estimate(history, plan)
            (_, budget_rate), (quality_rate, high_bug_rate) = review_limits(history)
            budget = budget_rate * plan[SIZE]
            quality = quality_rate * plan[SIZE]
            if goal == 0:
                if effort <= budget:
                    continue

                def meets_target(new_effort, new_bugs):
                    return new_effort <= budget and new_bugs <= bugs
            else:
                if bugs <= high_bug_rate * plan[SIZE]:
                    continue

                def meets_target(new_effort, new_bugs):
                    return new_bugs <= quality and new_effort <= effort
            change = find_change(history, plan, meets_target)
            if change is not None:
                break
        else:
            print("  No flagged example had a tested change that met the target.")
            continue

        print(f"  Example project on data row {number}, at {plan[SIZE]:g} thousand lines.")
        print(f"  Current estimate is {effort:,.1f} staff-months and {bugs:,.0f} recorded bugs.")
        if goal == 0:
            print(f"  Budget benchmark is {budget:,.1f} staff-months, based on the upper")
            print("  quarter cutoff for historical staffing per thousand lines.")
        else:
            print(f"  Quality target is {quality:,.1f} bugs at this size, based on the")
            print("  lowest quarter of historical bugs per thousand lines.")

        cost, edits, new_effort, new_bugs = change
        for _, field, level in edits:
            print(f"  Raise {DRIVERS[field]} from {LEVELS[rating(plan, field)]} to {LEVELS[level]}.")
        print(f"  Total rating steps needed: {cost}.")
        print(f"  Revised estimate is {new_effort:,.1f} staff-months and {new_bugs:,.0f} recorded bugs.")


if __name__ == "__main__":
    main()
