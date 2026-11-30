"""Give proposal advice and check how estimates change as NASA93 history grows."""

import numpy as np

from demo_nasa93_02_guess import effort_defect_model, load_customers, planning_ratings

TARGETS = ["Effort-", "Defects-"]
REVIEW_YEAR = 1985
MAX_CHANGE = 0.10
STABLE_SHARE = 0.90
CONFIRMATION_CHECKS = 3


def fit_estimator(ratings, outcomes):
    models = []
    for target in TARGETS:
        known = outcomes[target].notna()
        models.append(effort_defect_model(ratings).fit(
            ratings.loc[known], outcomes.loc[known, target]
        ))
    return models


def estimate(models, ratings):
    return np.column_stack([model.predict(ratings) for model in models])


def proposal_advice(models, proposal, approve_limits, reject_limits):
    """Score a one-row proposal using its planning ratings."""
    predicted = estimate(models, planning_ratings(proposal))[0]
    if (predicted > reject_limits).any():
        return "Reject", predicted
    if (predicted <= approve_limits).all():
        return "Approve", predicted
    return "Question", predicted


def main():
    projects = load_customers("nasa93dem.csv").sort_values("YearX", kind="stable")
    projects = projects.dropna(subset=TARGETS, how="all")
    history = projects.loc[projects["YearX"] < REVIEW_YEAR]
    review = projects.loc[projects["YearX"] >= REVIEW_YEAR]
    ratings = planning_ratings(history)
    review_ratings = planning_ratings(review)
    outcomes = history[TARGETS]
    approve_limits, reject_limits = outcomes.quantile([0.50, 0.75]).to_numpy()
    checkpoints = [*range(20, len(history), 10), len(history)]
    predictions = []
    for count in checkpoints:
        models = fit_estimator(ratings.iloc[:count], outcomes.iloc[:count])
        predictions.append(estimate(models, review_ratings))

    print("1. What should I do when a proposal arrives?")
    print(f"Fit on {len(history)} earlier projects and replay {len(review)} projects from "
          f"{REVIEW_YEAR} onward as incoming proposals.")
    print("Each proposal gets a decision from its planning ratings as soon as it arrives.")
    print("With no program limits supplied, this example uses the earlier projects' "
          "medians and upper quartiles as screening limits.")
    print(f"Approve if both estimates are at or below {approve_limits[0]:,.1f} staff-months "
          f"and {approve_limits[1]:,.1f} defects.")
    print(f"Reject if either estimate exceeds its upper limit of "
          f"{reject_limits[0]:,.1f} staff-months or {reject_limits[1]:,.1f} defects.")
    print("Question the proposal and ask for a firmer staffing and test plan otherwise.")
    for i in range(len(review)):
        proposal = review.iloc[[i]]
        action, (effort, defects) = proposal_advice(
            models, proposal, approve_limits, reject_limits
        )
        print(f"  CSV line {proposal['csv_line'].iat[0]:3d}  {action:8s}  "
              f"{effort:>7,.1f} staff-months  {defects:>8,.1f} expected defects")

    errors = (review[TARGETS] - predictions[-1]).abs().mean()
    print(f"On these later records, estimates differed from the recorded values "
          f"by {errors.iloc[0]:,.0f} staff-months and {errors.iloc[1]:,.0f} defects "
          "on average.")
    print("The dataset records expert estimates of defects. Bugs at release would "
          "need to be measured directly.")

    print("\n2. How many past projects before the estimates settle?")
    print("Add earlier records by year, using CSV order within a year, and rescore "
          "the same later proposals after each batch.")
    print(f"Call the estimates settled after {CONFIRMATION_CHECKS} consecutive updates "
          f"where both estimates move by at most {MAX_CHANGE:.0%} for at least "
          f"{STABLE_SHARE:.0%} of proposals, with that pattern holding through the replay.")
    streak = 0
    settled_at = None
    for count, previous, current in zip(checkpoints[1:], predictions, predictions[1:]):
        within_limit = np.abs(current - previous) <= MAX_CHANGE * np.abs(previous)
        share = within_limit.all(axis=1).mean()
        print(f"  {count:2d} past projects  {share:>4.0%} of proposals within tolerance")
        streak = streak + 1 if share >= STABLE_SHARE else 0
        if streak == 0:
            settled_at = None
        elif streak == CONFIRMATION_CHECKS:
            settled_at = count
    if settled_at is not None:
        print(f"The estimates met this stability test after {settled_at} past projects.")
    else:
        print(f"The estimates had yet to settle after all {len(history)} past projects "
              "available for this replay.")


if __name__ == "__main__":
    main()
