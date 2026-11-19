"""Find small planning changes that meet effort and quality targets."""

from sklearn.model_selection import GroupShuffleSplit

from demo_nasa93_01_remember import BUGS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator
from demo_nasa93_06_justify import DRIVER_NAMES
from demo_nasa93_07_choose import SETUP

BUDGET = 2500


def search(history, example, inputs, effort_model, defect_model):
    """Try historically observed setup bundles at the example's fixed scope."""
    levels = {rating: step for step, rating in enumerate(RATINGS)}
    bundles = history[SETUP].drop_duplicates()
    bundles = bundles.loc[bundles.isin(list(levels)).all(axis=1)]
    profile = example[inputs].iloc[0]
    alternatives = bundles.assign(**profile.drop(SETUP).to_dict())[inputs]
    steps = (bundles.replace(levels).astype(int)
             - profile[SETUP].map(levels)).abs()
    return bundles.assign(
        changes=steps.gt(0).sum(axis=1), steps=steps.sum(axis=1),
        effort=effort_model.predict(alternatives),
        defects=defect_model.predict(alternatives),
    )


def print_changes(example, options, order):
    if options.empty:
        print("  None of the historical setups tested reached this target.")
        return
    best = options.sort_values(order).iloc[0]
    for field in SETUP:
        before, after = example[field].iloc[0], best[field]
        if before != after:
            print(f"  Change {DRIVER_NAMES[field]} from {RATINGS[before]} to {RATINGS[after]}.")
    print(f"  Ratings changed = {best.changes}. Total rating steps = {best.steps}.")
    print(f"  New estimate is {best.effort:,.1f} staff-months "
          f"and {best.defects:,.0f} defects.")


def main():
    projects, inputs = load_projects()
    records = projects.dropna(subset=[EFFORT, BUGS]).loc[lambda rows: rows[SIZE].gt(0)]
    train, test = next(GroupShuffleSplit(test_size=0.25, random_state=42).split(
        records, groups=records["idX"]
    ))
    history, examples = records.iloc[train], records.iloc[test]
    examples = examples.loc[examples[SETUP].isin(list(RATINGS)).all(axis=1)]
    effort = make_estimator(inputs).fit(history[inputs], history[EFFORT])
    defects = make_estimator(inputs).fit(history[inputs], history[BUGS])
    estimates = examples.assign(effort=effort.predict(examples[inputs]),
                                defects=defects.predict(examples[inputs]))
    defect_rates = history[BUGS] / history[SIZE]
    quality_rate = defect_rates.quantile(0.25)

    print("I used historical projects as stand-ins because no proposal or team profile was supplied.")
    print("I tried team and process setups seen in the archive, keeping code size and")
    print("other requirements fixed. Each step on a rating scale counts equally.")
    print("For budget, I look for the fewest ratings to change. For quality,")
    print("I use the fewest rating steps as a proxy for cost because change prices are unavailable.")
    print("\nWhat is the smallest change that would bring the proposal within budget?")
    over = estimates.loc[estimates.effort.gt(BUDGET)].sort_values("effort")
    if over.empty:
        print(f"  No example exceeded the assumed {BUDGET:,} staff-month cap.")
    else:
        proposal = over.iloc[[0]]
        print(f"  Example from CSV line {proposal.index[0] + 2}, the closest over budget.")
        print(f"  At {proposal[SIZE].iloc[0]:g} thousand lines, the estimate is "
              f"{proposal.effort.iloc[0]:,.1f} against a cap of "
              f"{BUDGET:,} staff-months.")
        options = search(history, proposal, inputs, effort, defects)
        print_changes(proposal, options.loc[options.effort.le(BUDGET)],
                      ["changes", "steps", "effort"])

    print("\nWhat is the cheapest change that would bring defects in line with our best teams?")
    print(f"  I used the best quarter of historical projects as the benchmark "
          f"({quality_rate:.1f} defects per thousand lines or fewer).")
    print("  I ranked the example teams by estimated defects per thousand lines.")
    ranked = estimates.assign(rate=estimates.defects / estimates[SIZE])
    ranked = ranked.loc[ranked.rate.gt(quality_rate)].sort_values("rate", ascending=False)
    for skipped, index in enumerate(ranked.index):
        team = ranked.loc[[index]]
        size = team[SIZE].iloc[0]
        target = quality_rate * size
        options = search(history, team, inputs, effort, defects)
        qualified = options.loc[options.defects.le(target)]
        if qualified.empty:
            continue
        if skipped:
            print(f"  The setups tested fell short for {skipped} examples with higher defect rates.")
        print(f"  CSV line {index + 2} is the highest-rate example with a setup "
              "that reached the benchmark.")
        print(f"  At {size:g} thousand lines, aim for about {target:,.1f} defects or fewer, "
              f"down from {team.defects.iloc[0]:,.0f} estimated.")
        print_changes(team, qualified, ["steps", "changes", "effort"])
        break
    else:
        print("  None of the example teams above the benchmark reached it with the setups tested.")
    print("\nThese estimates come from past projects. Confirm feasibility and cost "
          "before committing to a change.")


if __name__ == "__main__":
    main()
