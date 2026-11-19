"""Compare NASA93 effort estimates and staffing choices on historical projects."""

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import median_absolute_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import load_customers
from demo_nasa93_02_guess import size_model
from demo_nasa93_04_flow import TARGETS
from demo_nasa93_05_blame import RATINGS
from demo_nasa93_08_fix import GRADE

STAFF = ["acap", "pcap"]
CONTEXT = [rating for rating in RATINGS if rating not in STAFF]


def profile_model():
    return TransformedTargetRegressor(
        regressor=make_pipeline(SimpleImputer(strategy="median"), Ridge()),
        func=np.log1p, inverse_func=np.expm1,
    )


def compare_estimates(projects, profiles):
    effort = projects["Effort"]
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    size_only = cross_val_predict(size_model(), projects[["Kloc"]], effort, cv=folds)
    full = cross_val_predict(profile_model(), profiles, effort, cv=folds)
    size_miss = median_absolute_error(effort, np.ceil(size_only))
    full_miss = median_absolute_error(effort, np.ceil(full.clip(min=0)))
    answer = "Yes" if full_miss < size_miss else "No"
    print("Does the effort estimate beat the code-size rule?")
    print(f"  {answer}. Across {len(effort)} projects, the typical miss was "
          f"{full_miss:,.1f} staff-months using size and project ratings, versus "
          f"{size_miss:,.1f} with the existing size-only estimate.")
    print("  Typical miss means median absolute error. Both estimates used the same "
          "five test groups and learned from other projects in each test.")


def compare_staffing(projects, profiles):
    top = profiles[STAFF].eq(GRADE["vh"]).all(axis=1)
    available = profiles.loc[~top].dropna(subset=STAFF)
    outcomes = projects[list(TARGETS)]
    choices = []

    for line, anchor in profiles.loc[top].iterrows():
        size_gap = (available["log_size"] - anchor["log_size"]).abs()
        comparable = available.loc[
            available["rely"].eq(anchor["rely"])
            & available["cplx"].eq(anchor["cplx"])
            & size_gap.le(np.log(2))
        ]
        if comparable.empty:
            continue
        rating_gap = comparable[CONTEXT].sub(anchor[CONTEXT]).abs().mean(axis=1)
        closest = comparable.assign(distance=rating_gap + size_gap).sort_values(
            "distance", kind="stable"
        ).drop_duplicates(STAFF)
        options = pd.concat([profiles.loc[[line]], closest[profiles.columns]])

        # Estimate each staffing option on the same project profile.
        proposals = profiles.loc[[line] * len(options)].set_axis(options.index)
        proposals[STAFF] = options[STAFF]
        history = profiles.drop(index=options.index)
        model = profile_model().fit(history, outcomes.loc[history.index])
        predicted = model.predict(proposals).clip(min=0)
        # Equal weight to proportional changes in effort and defects.
        selected = options.index[np.log1p(predicted).sum(axis=1).argmin()]
        size_ratio = projects.at[line, "Kloc"] / projects.at[selected, "Kloc"]
        choices.append((selected, outcomes.loc[selected] * size_ratio, outcomes.loc[line]))
        available = available.drop(index=closest.index)

    print("\nIs the staffing advice better than using top-rated people every time?")
    print("  Top-rated means very high analyst and programmer capability. "
          f"Only {top.sum()} projects had both ratings.")
    if not choices:
        print("  The records provide no comparable projects for testing this choice.")
        return
    _, advised, baseline = zip(*choices)
    advised = pd.DataFrame(advised).mean()
    baseline = pd.DataFrame(baseline).mean()
    switches = sum(selected != actual.name for selected, _, actual in choices)
    if switches == 0:
        print(f"  No improvement in this test. The model also picked top-rated staff "
              f"in all {len(choices)} comparisons.")
    else:
        print(f"  The model picked a different staffing option in {switches} of "
              f"{len(choices)} comparisons.")
    print(f"  Average outcomes at comparable sizes were {advised['Effort']:,.0f} "
          f"staff-months and {advised['Defects']:,.0f} recorded defects with the advice, "
          f"versus {baseline['Effort']:,.0f} staff-months and "
          f"{baseline['Defects']:,.0f} with top-rated staffing.")
    print("  The replay matched projects on reliability and complexity, with sizes "
          "within a factor of two. It scaled the recorded outcomes in proportion to "
          "code size and withheld the choices' outcomes when fitting the model.")
    print("  The model gave similar weight to percentage changes in staff time and "
          "recorded defects when choosing a staffing option.")
    print("  These few comparisons leave the benefit of changing staff uncertain. "
          "The records also leave the timing of the defects unspecified.")


def main():
    projects = load_customers("nasa93dem.csv")
    projects = projects.loc[projects["Kloc"].gt(0)]
    profiles = projects[list(RATINGS)].apply(lambda values: values.str.strip().map(GRADE))
    profiles["log_size"] = np.log(projects["Kloc"])
    effort = projects.dropna(subset=["Effort"])
    complete = projects.dropna(subset=list(TARGETS))
    compare_estimates(effort, profiles.loc[effort.index])
    compare_staffing(complete, profiles.loc[complete.index])


if __name__ == "__main__":
    main()
