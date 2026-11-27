"""Compare NASA effort estimates and staffing advice with two simple rules."""

from statistics import mean

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_04_flow import estimates, review_limits
from demo_nasa93_06_justify import rating
from demo_nasa93_08_fix import STEPS, estimate, find_change
from demo_nasa93_09_spot import positive


CAPABILITY = ("acap", "pcap")


def top_ratings(history):
    return {field: max((rating(row, field) for row in history),
                       key=lambda level: STEPS.get(level, -1))
            for field in CAPABILITY}


def staffing_options(history, plan, current):
    budget_rate = review_limits(history)[0][1]
    budget = budget_rate * plan[SIZE]

    def meets_target(effort, bugs):
        return effort <= budget and bugs <= current[1]

    change = (find_change(history, plan, meets_target)
              if current[0] > budget else None)
    advice = change[2:] if change else current
    top = estimate(history, {**plan, **top_ratings(history)})
    return advice, top, change is not None


def main():
    records = [row for row in load_customers(DATA)
               if positive(row[SIZE]) and positive(row[EFFORT])
               and row[DEFECTS] is not None]
    if len(records) < 3:
        print("Too few projects with recorded size, effort and bugs to compare either rule.")
        return

    size_errors, rating_errors, staffing = [], [], []
    for index, row in enumerate(records):
        history = records[:index] + records[index + 1:]
        plan = {field: value for field, value in row.items()
                if field not in (EFFORT, DEFECTS)}
        size_effort, _ = next(estimates(history, [plan]))
        current = estimate(history, plan)
        size_errors.append(abs(size_effort - row[EFFORT]))
        rating_errors.append(abs(current[0] - row[EFFORT]))
        if all(rating(plan, field) in STEPS for field in CAPABILITY):
            staffing.append(staffing_options(history, plan, current))

    size_error, rating_error = mean(size_errors), mean(rating_errors)
    answer = ("Yes" if rating_error < size_error else
              "No" if rating_error > size_error else "It tied")
    print("1. Does the effort estimate beat using code size alone?")
    print(f"{answer}, in this backtest. Across {len(records)} projects, the average miss was")
    print(f"{rating_error:,.1f} staff-months using size and project ratings versus")
    print(f"{size_error:,.1f} staff-months using size alone.")
    print("Both estimates use the median effort of the five closest other projects.")
    print("Each project took a turn being held out. Its recorded size stood in for planned size.")

    print("\n2. Is the advice better than always assigning top-rated people?")
    if not staffing:
        print("Too few projects have both capability ratings to compare the staffing options.")
        return
    print("The records cannot establish which policy would work better in practice.")
    print("For an estimate, we replayed both choices for each project at the same size.")
    print("The advice keeps the plan unless a small staffing, process or tooling change")
    print("is estimated to bring it within the historical budget benchmark without adding bugs.")
    print("That benchmark is the upper-quarter cutoff for staff-months per thousand lines.")
    print("The other rule assigns the highest observed analyst and programmer ratings.")
    top = top_ratings(records)
    top_count = sum(all(rating(row, field) == level for field, level in top.items())
                    for row in records)
    print(f"Only {top_count} of {len(records)} completed projects had both top ratings.")
    print(f"The advice changed {sum(changed for _, _, changed in staffing)} of {len(staffing)} plans.")
    for label, position in (("Targeted advice", 0), ("Always top-rated", 1)):
        effort, bugs = map(mean, zip(*(result[position] for result in staffing)))
        print(f"  {label}: average estimate of {effort:,.1f} staff-months and {bugs:,.1f} bugs.")

    advice_wins = top_wins = 0
    for advice, top, _ in staffing:
        advice_wins += advice != top and all(a <= b for a, b in zip(advice, top))
        top_wins += advice != top and all(b <= a for a, b in zip(advice, top))
    print(f"The advice improved at least one estimate without worsening the other on "
          f"{advice_wins} projects. The top-rated rule did so on {top_wins}.")
    print(f"The remaining {len(staffing) - advice_wins - top_wins} had ties or trade-offs.")
    print("These figures come from matching to completed projects. Each project has")
    print("results for the team it actually used, so the effects of switching teams are unknown.")


if __name__ == "__main__":
    main()
