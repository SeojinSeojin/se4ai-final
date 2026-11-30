"""Compare NASA effort estimates and staffing rules on held-out project profiles."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import median_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE
from demo_nasa93_02_guess import effort_defect_model
from demo_nasa93_04_flow import FEATURES, TARGETS
from demo_nasa93_07_choose import FLIGHT_SIZE, PROJECT, SETUP
from demo_nasa93_08_fix import setup_estimates


def rate_model(history):
    rates = history[TARGETS].div(history[SIZE], axis=0)
    return effort_defect_model().fit(
        history[FEATURES], np.column_stack([history[[SIZE, *TARGETS]], rates])
    )


def staffing_comparison(history, profiles):
    # Use distinct project IDs to recommend a setup and to estimate its outcomes.
    split = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    choose, score = next(split.split(history, groups=history[PROJECT]))
    selection, evaluation = history.iloc[choose], history.iloc[score]
    adviser, scorer = rate_model(selection), rate_model(evaluation)
    setups = selection[SETUP].dropna().drop_duplicates().reset_index(drop=True)
    for _, profile in profiles.iterrows():
        top_staff = profile[SETUP].to_frame().T.assign(acap="vh", pcap="vh")
        options = setup_estimates(profile, setups, adviser)
        # Give effort and defects equal weight by averaging their ranks.
        pick = options[TARGETS].rank().mean(axis=1).idxmin()
        pair = pd.concat([setups.loc[[pick]], top_staff], ignore_index=True)
        yield setup_estimates(profile, pair, scorer)[TARGETS].to_numpy()


def main():
    records = pd.read_csv(DATA, skipinitialspace=True, na_values="?")
    records = records.loc[records[SIZE].gt(0) & records[EFFORT].gt(0)
                          & records[DEFECTS].ge(0)]
    ratings, size_only = np.empty(len(records)), np.empty(len(records))
    staffing = []
    for train, test in GroupKFold(n_splits=5).split(records, groups=records[PROJECT]):
        history, profiles = records.iloc[train], records.iloc[test]
        model = effort_defect_model().fit(history[FEATURES], history[TARGETS])
        ratings[test] = model.predict(profiles[FEATURES])[:, 0].clip(min=0)
        # Same size-only power-law benchmark used in the earlier budget demo.
        baseline = LinearRegression().fit(np.log(history[[SIZE]]), np.log(history[EFFORT]))
        size_only[test] = np.exp(baseline.predict(np.log(profiles[[SIZE]])))
        staffing.extend(staffing_comparison(history, profiles))

    print(f"Historical check on {len(records)} records from {records[PROJECT].nunique()} "
          "projects. Each project ID was held out of training when tested.")
    print("\nDoes our effort estimate beat the code-size rule?")
    ours = median_absolute_error(records[EFFORT], ratings)
    baseline = median_absolute_error(records[EFFORT], size_only)
    answer = "Yes." if ours < baseline else "No." if ours > baseline else "It's a tie."
    print(f"  {answer} The typical miss was {ours:,.1f} staff-months using proposal ratings "
          f"and {baseline:,.1f} using delivered code size alone.")
    print("  Typical miss is the median absolute difference from actual effort. "
          "The size rule used the final line count as a stand-in for a size estimate.")

    print("\nIs our staffing advice better than assigning top-rated people to every project?")
    results = np.array(staffing)
    advised, top = results[:, 0], results[:, 1]
    average_advised, average_top = advised.mean(axis=0), top.mean(axis=0)
    if (average_advised < average_top).all():
        print("  The advice had lower projected effort and fewer projected defects on average.")
    elif (average_top < average_advised).all():
        print("  The top-staff rule had lower projected effort and fewer projected defects on average.")
    else:
        print("  Neither rule was ahead on both projected averages.")
    lower = (advised <= top).all(axis=1) & (advised < top).any(axis=1)
    higher = (top <= advised).all(axis=1) & (top < advised).any(axis=1)
    print(f"  At {FLIGHT_SIZE:,} thousand lines for each profile, the advice weighs staff-months "
          "and defects equally when choosing among past team and process setups.")
    print("  The top-staff rule assigns very high analyst and programmer capability "
          "and keeps the other team and process ratings as recorded.")
    for label, estimates in [("Our advice", average_advised), ("Top-staff rule", average_top)]:
        effort, defects = estimates
        print(f"  {label} averaged {effort:,.1f} predicted staff-months "
              f"and {defects:,.1f} predicted recorded defects.")
    print(f"  The advice improved at least one outcome with no increase in the other on "
          f"{lower.sum()} profiles. The top-staff rule did so on {higher.sum()}. "
          f"The other {len(results) - lower.sum() - higher.sum()} had a trade-off or a tie.")
    print("  Separate project files were used to choose and score the advice. "
          "The archive records one setup per record, so the real-world effect of switching "
          "setups remains unknown. The defect counts cover all recorded defects.")


if __name__ == "__main__":
    main()
