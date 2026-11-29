"""Find small, historically grounded changes to effort and defect estimates."""

from itertools import product

import pandas as pd

from demo_nasa93_01_remember import DRIVERS, RATINGS
from demo_nasa93_04_flow import OUTCOMES, SIZE, load_review_split, make_model, review_limits


EDITABLE = ["pmat", "tool", "acap", "pcap", "pcon", "apex", "plex", "ltex"]
FIELDS = [SIZE, *DRIVERS]
EFFORT, DEFECTS = OUTCOMES


def find_fix(model, history, examples, estimates, target, budget):
    setups = list(history[EDITABLE].dropna().drop_duplicates().itertuples(index=False, name=None))
    steps = {rating: i for i, rating in enumerate(RATINGS)}
    # Use the first example with a viable change in the stated review order.
    for line in estimates[target].sort_values(ascending=target == EFFORT).index:
        baseline = estimates.loc[line]
        original = examples.loc[line, FIELDS]
        limit = budget
        if target == DEFECTS:
            # Compare with the best quarter of historical projects closest in size.
            peers = history.loc[(history[SIZE] - original[SIZE]).abs().nsmallest(20).index]
            limit = pd.Series(model.predict(peers[FIELDS])[:, 1]).quantile(.25)
        if baseline[target] <= limit or original[EDITABLE].isna().any():
            continue

        sizes = [original[SIZE]]
        current = tuple(original[EDITABLE])
        options = [current, *setups]
        if target == EFFORT:
            sizes += sorted(history.loc[history[SIZE].lt(original[SIZE]), SIZE].unique())
        else:
            options = list(product(*[
                [original[field], *[
                    value for value in history[field].dropna().unique()
                    if steps[value] > steps[original[field]]
                ]]
                for field in EDITABLE
            ]))
        settings = pd.DataFrame(
            [(size, *setup) for size, setup in product(sizes, options)],
            columns=[SIZE, *EDITABLE],
        ).drop_duplicates().reset_index(drop=True)
        candidates = pd.DataFrame([original.to_dict()] * len(settings), columns=FIELDS)
        candidates[settings.columns] = settings
        scores = pd.DataFrame(model.predict(candidates), columns=OUTCOMES)
        scores["scope cut"] = original[SIZE] - settings[SIZE]
        scores["changes"] = settings[EDITABLE].ne(original[EDITABLE]).sum(axis=1)
        scores["steps"] = sum(
            (settings[field].map(steps) - steps[original[field]]).abs() for field in EDITABLE
        )
        changed = scores["changes"].gt(0) | scores["scope cut"].gt(0)
        feasible = scores.loc[scores[target].le(limit) & changed]
        if target == EFFORT:
            feasible = feasible.loc[feasible[DEFECTS].le(baseline[DEFECTS])]
            order = ["scope cut", "changes", "steps", EFFORT, DEFECTS]
        else:
            order = [EFFORT, "changes", "steps", DEFECTS]
        if feasible.empty:
            continue

        selected = feasible.sort_values(order).iloc[0]
        print(f"  Example project {examples.at[line, 'idX']} (CSV line {line}), "
              f"at {original[SIZE]:,.1f} thousand lines of code.")
        print(f"  Target is at most {limit:,.1f} "
              f"{'staff-months' if target == EFFORT else 'expected defects'}.")
        if selected["scope cut"] > 0:
            print(f"  Trim planned scope by {selected['scope cut']:,.1f} thousand lines "
                  f"to {settings.at[selected.name, SIZE]:,.1f} thousand.")
        for field, rating in settings.loc[selected.name, EDITABLE].items():
            if rating != original[field]:
                print(f"  Move {DRIVERS[field].lower()} from {RATINGS[original[field]]} "
                      f"to {RATINGS[rating]}.")
        print(f"  Estimated effort goes from {baseline[EFFORT]:,.1f} to "
              f"{selected[EFFORT]:,.1f} staff-months and expected defects go from "
              f"{baseline[DEFECTS]:,.1f} to {selected[DEFECTS]:,.1f}.")
        return
    print("  No example met the target with the historical setups tested.")


def main():
    history, examples = load_review_split()
    model = make_model().fit(history[FIELDS], history[OUTCOMES])
    estimates = pd.DataFrame(model.predict(examples[FIELDS]), index=examples.index, columns=OUTCOMES)
    _, (budget, _) = review_limits(history)

    print("No proposal or team details were supplied, so these are historical examples "
          "whose project IDs were held out of training.")
    print("We use planning and team ratings from past projects, "
          "keeping other requirements fixed. Delivered code size stands in for planned size.")
    print("For budget, we start just above the cap. For quality, we start with the highest "
          "defect estimate. We show the first case where a tested change meets the target.")

    print("\n1. What is the smallest change that brings the proposal within budget?")
    print("  Use the earlier budget review's upper-quartile effort as the cap. "
          "Prefer the smallest scope cut among sizes seen in the past, then the fewest ratings changed, "
          "then the fewest rating levels moved. Expected defects must stay flat or fall.")
    find_fix(model, history, examples, estimates, EFFORT, budget)

    print("\n2. What is the cheapest change that brings expected defects in line with the best teams?")
    print("  Aim for the lowest quarter of model estimates for the 20 historical projects "
          "closest in code size. Keep scope fixed and test only rating upgrades to levels seen before. "
          "Cheapest means the lowest estimated total staff-months.")
    find_fix(model, history, examples, estimates, DEFECTS, budget)
    print("\nThese are model estimates from past projects. Implementation costs are unknown, "
          "and the historical comparisons cannot establish what a change will cause.")


if __name__ == "__main__":
    main()
