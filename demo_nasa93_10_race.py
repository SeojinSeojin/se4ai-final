"""Compare NASA93 effort estimates and staffing policies on later projects."""

import numpy as np
from sklearn.metrics import mean_absolute_error

from demo_nasa93_02_guess import load_customers, planning_ratings
from demo_nasa93_04_flow import REVIEW_YEAR, TARGETS, estimate, fit_estimator
from demo_nasa93_07_choose import SETUP, SIZE
from demo_nasa93_08_fix import PEER_COUNT, RANK

EFFORT, DEFECTS = TARGETS
CAPABILITY = ["acap", "pcap"]


def compare_staffing(models, history, review):
    top = {
        field: max(history[field].dropna().unique(), key=RANK.__getitem__)
        for field in CAPABILITY
    }
    comparisons = []
    for _, proposal in review.iterrows():
        peers = history[SIZE].sub(proposal[SIZE]).abs().nsmallest(PEER_COUNT).index
        setups = history.loc[peers, SETUP].dropna().drop_duplicates()
        top_staff = proposal.copy()
        top_staff[CAPABILITY] = list(top.values())
        baseline = estimate(models, top_staff.to_frame().T)[0]
        candidates = setups.assign(**proposal.drop(labels=SETUP).to_dict())
        predicted = estimate(models, candidates[history.columns])
        # Give equal weight to percentage changes in effort and defects.
        best = predicted[(predicted / baseline).mean(axis=1).argmin()]
        comparisons.append((baseline, best))

    baseline, advice = np.asarray(comparisons).transpose(1, 0, 2)
    print("\n2. Is the advice better than assigning top-rated people to every project?")
    print("The top-staff rule gives every project very-high-rated analysts and programmers "
          "and keeps its other ratings. The advice tries staffing and process setups from "
          f"the {PEER_COUNT} closest earlier projects by size, with scope and requirements "
          "held fixed. It chooses the lowest combined score, giving equal weight to "
          "percentage changes in effort and defects against the top-staff rule.")
    for label, scores in [("Top-rated staff", baseline), ("Project-specific advice", advice)]:
        effort, defects = scores.mean(axis=0)
        print(f"  {label} averages {effort:,.1f} staff-months and {defects:,.1f} expected defects.")
    wins = ((advice <= baseline).all(axis=1) & (advice < baseline).any(axis=1)).sum()
    print(f"The advice is predicted to improve one or both outcomes without worsening "
          f"either on {wins} of {len(review)} projects.")
    print("These are model comparisons of hypothetical assignments. The archive records "
          "one setup per project and expert defect estimates, so real savings and release "
          "quality remain unverified.")


def main():
    projects = load_customers("nasa93dem.csv")
    projects = projects.loc[projects[SIZE].gt(0)].dropna(subset=["YearX", EFFORT])
    inputs = planning_ratings(projects).assign(**{SIZE: projects[SIZE]})
    earlier = projects["YearX"].lt(REVIEW_YEAR)
    history, review = inputs.loc[earlier], inputs.loc[~earlier]
    outcomes = projects.loc[earlier, TARGETS]
    models = fit_estimator(history, outcomes)

    rate = (outcomes[EFFORT] / history[SIZE]).median()
    actual = projects.loc[review.index, EFFORT]
    size_error = mean_absolute_error(actual, rate * review[SIZE])
    model_error = mean_absolute_error(actual, models[0].predict(review))

    print("1. Does the effort estimate beat the code-size rule?")
    print(f"Fit both estimates on {len(history)} projects before {REVIEW_YEAR} and "
          f"checked them against recorded effort for {len(review)} later projects.")
    print("Both use delivered code size as a stand-in for the scope estimate available "
          "when setting a budget.")
    print(f"  Size alone, at {rate:.2f} staff-months per thousand lines, "
          f"missed by {size_error:,.1f} staff-months on average.")
    print(f"  Size plus planning ratings missed by {model_error:,.1f} staff-months on average.")
    if model_error < size_error:
        print(f"Yes, adding planning ratings reduced the average miss by "
              f"{size_error - model_error:,.1f} staff-months in this check.")
    elif model_error > size_error:
        print(f"No, the size-only rule missed by {model_error - size_error:,.1f} "
              "fewer staff-months on average in this check.")
    else:
        print("The two estimates tied in this check.")

    compare_staffing(models, history, review)


if __name__ == "__main__":
    main()
