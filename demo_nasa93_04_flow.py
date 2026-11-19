"""Screen arriving software proposals and check when estimates settle."""

import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import BUGS, EFFORT, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator

OUTCOMES = [EFFORT, BUGS]
CHECK_SIZE = 10
MAX_CHANGE = 0.10
STABLE_CHECKS = 3


def screen(proposal, models, inputs, limits, buffers):
    """Screen one proposal against its effort and defect limits."""
    profile = proposal.to_frame().T[inputs]
    estimates = np.array([model.predict(profile)[0] for model in models])
    lower = np.maximum(0, estimates - buffers)
    upper = estimates + buffers
    if not np.isfinite(proposal[SIZE]) or proposal[SIZE] <= 0:
        return "Question", "confirm the planned code size", estimates
    if (lower > limits).any():
        return "Reject", "effort or defects exceed the limit even at the low estimate", estimates
    if (upper <= limits).all():
        return "Approve", "both high estimates fit within the limits", estimates
    return "Question", "the estimate range crosses an effort or defect limit", estimates


def main():
    projects, inputs = load_projects()
    history, held_out = train_test_split(projects, test_size=0.30, random_state=42)
    calibration, arrivals = train_test_split(held_out, test_size=0.50, random_state=42)
    history = history.dropna(subset=OUTCOMES)
    calibration = calibration.dropna(subset=OUTCOMES)
    arrivals = arrivals.sort_index()
    limits = history[OUTCOMES].quantile(0.75).to_numpy()
    models = [make_estimator(inputs) for _ in OUTCOMES]
    previous = None
    stable_run = []
    checkpoints = [*range(CHECK_SIZE, len(history), CHECK_SIZE), len(history)]
    checks = []
    for count in checkpoints:
        batch = history.iloc[:count]
        for target, model in zip(OUTCOMES, models):
            model.fit(batch[inputs], batch[target])
        estimates = np.column_stack([model.predict(arrivals[inputs]) for model in models])
        if previous is not None:
            relative_change = np.abs(estimates - previous) / np.maximum(np.abs(previous), 1)
            change = np.quantile(relative_change, 0.90, axis=0)
            checks.append((count, change))
            if (change <= MAX_CHANGE).all():
                stable_run.append(count)
            else:
                stable_run.clear()
        previous = estimates

    buffers = np.array([
        mean_absolute_error(calibration[target], model.predict(calibration[inputs]))
        for target, model in zip(OUTCOMES, models)
    ])
    print("Should we approve the next software proposal?")
    print(f"  Demo limits are {limits[0]:,.1f} staff-months and {limits[1]:,.1f} defects,")
    print("  the upper quartile of past outcomes. Use the actual project limits when available.")
    print("  Estimates use planned code size and proposal ratings. For each estimate,")
    print(f"  I add and subtract the average miss on {len(calibration)} separate past projects")
    print(f"  ({buffers[0]:,.1f} staff-months and {buffers[1]:,.1f} defects) as a screening margin.")
    print("  Replaying held-out proposals one at a time. Line numbers include the CSV header.")
    for index, proposal in arrivals.iterrows():
        decision, reason, estimates = screen(proposal, models, inputs, limits, buffers)
        print(f"    Line {index + 2} | {decision} | {estimates[0]:,.1f} staff-months, "
              f"{estimates[1]:,.1f} defects | {reason}")

    print("\nHow much history is enough for the estimates to settle?")
    print(f"  I added completed projects in shuffled batches of up to {CHECK_SIZE} and")
    print(f"  re-scored the same {len(arrivals)} held-out proposals each time.")
    print(f"  I call estimates steady when both measures move by at most {MAX_CHANGE:.0%}")
    print(f"  at the 90th percentile (roughly 9 in 10 proposals for each measure), for")
    print(f"  {STABLE_CHECKS} updates in a row and at every later update in this replay.")
    for count, (effort, bugs) in checks:
        print(f"    {count} completed projects | staff-month estimates moved {effort:.1%}, "
              f"defect estimates moved {bugs:.1%} at the 90th percentile")
    if len(stable_run) >= STABLE_CHECKS:
        print(f"  Estimates settled after {stable_run[STABLE_CHECKS - 1]} completed "
              f"projects and stayed steady through {len(history)} in this replay.")
    else:
        print(f"  Estimates had not settled by {len(history)} completed projects in this replay.")


if __name__ == "__main__":
    main()
