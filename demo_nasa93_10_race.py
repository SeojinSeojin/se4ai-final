"""Compare NASA effort estimates and staffing advice with simple rules."""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold

from demo_nasa93_02_guess import BUGS, EFFORT, SIZE, load_projects, make_estimator
from demo_nasa93_08_fix import search

TOP_STAFF = {"acap": "vh", "pcap": "vh"}


def compare_effort(records, actual, size_only, with_ratings):
    size_error = mean_absolute_error(actual, size_only)
    model_error = mean_absolute_error(actual, with_ratings)
    print("Does the effort estimate beat code size alone?")
    print(f"  I tested {len(records)} past records. Each estimate came from a model "
          "trained without that project's ID.")
    print("  The code-size rule assumes doubling size always multiplies effort "
          "by the same factor.")
    print(f"  Average miss in staff-months was {size_error:,.1f} for the code-size rule "
          f"and {model_error:,.1f} for the estimate that also uses project ratings.")
    if model_error < size_error:
        print(f"  Yes. Project ratings cut the average miss by {1 - model_error / size_error:.1%}.")
    elif model_error > size_error:
        print("  No. The code-size rule had the smaller average miss.")
    else:
        print("  The two estimates tied on average error.")


def compare_staffing(results, top_count):
    top, advice = np.asarray(results).mean(axis=0)
    print("\nIs the advice better than assigning top-rated people to every project?")
    print("  I treated top staffing as very-high analyst and programmer capability, "
          "with the other proposal ratings kept as recorded.")
    print(f"  The archive has {top_count} usable records with both top ratings.")
    print("  For the advice, I kept size and requirements fixed and tried team and process "
          "setups seen in the training projects. I divided each estimate by its training "
          "median and chose the setup whose worse ratio was lowest.")
    print(f"  Average estimates per proposal across {len(results)} held-out records")
    print(f"    Top staffing     {top[0]:,.1f} staff-months and {top[1]:,.1f} defects")
    print(f"    Setup advice     {advice[0]:,.1f} staff-months and {advice[1]:,.1f} defects")
    if (advice <= top).all() and (advice < top).any():
        print("  The model favors the setup advice on these proposals.")
    elif (top <= advice).all() and (top < advice).any():
        print("  The model favors top staffing on these proposals.")
    elif (advice == top).all():
        print("  The two approaches tied on both averages.")
    else:
        print("  The model shows a trade-off between effort and defects.")
    print("  These are predictions for alternative setups. The archive records only the "
          "setup each project actually used, so it cannot verify the gains from switching.")


def main():
    projects, inputs = load_projects()
    records = projects.loc[projects[SIZE].gt(0) & projects[EFFORT].gt(0)]
    actual, size_only, with_ratings, staffing = [], [], [], []
    for train, test in GroupKFold(n_splits=5).split(records, groups=records["idX"]):
        history, held_out = records.iloc[train], records.iloc[test]
        rule = LinearRegression().fit(np.log(history[[SIZE]]), np.log(history[EFFORT]))
        effort = make_estimator(inputs).fit(history[inputs], history[EFFORT])
        actual.extend(held_out[EFFORT])
        size_only.extend(np.exp(rule.predict(np.log(held_out[[SIZE]]))))
        with_ratings.extend(effort.predict(held_out[inputs]))

        quality_history = history.loc[history[BUGS].ge(0)]
        defects = make_estimator(inputs).fit(quality_history[inputs], quality_history[BUGS])
        typical = quality_history[[EFFORT, BUGS]].median().clip(lower=1).to_numpy()
        top = held_out[inputs].assign(**TOP_STAFF)
        top_estimates = zip(effort.predict(top), defects.predict(top))
        for index, baseline in zip(held_out.index, top_estimates):
            options = search(history, held_out.loc[[index]], inputs, effort, defects)
            estimates = options[["effort", "defects"]].to_numpy()
            best = np.argmin((estimates / typical).max(axis=1))
            staffing.append((baseline, estimates[best]))

    compare_effort(records, actual, size_only, with_ratings)
    top_count = records[list(TOP_STAFF)].eq("vh").all(axis=1).sum()
    compare_staffing(staffing, top_count)


if __name__ == "__main__":
    main()
