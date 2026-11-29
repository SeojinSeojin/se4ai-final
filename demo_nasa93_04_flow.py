"""Screen NASA93 proposals and check when effort and defect estimates settle."""

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from demo_nasa93_01_remember import DEFECTS, EFFORT, RATINGS, SIZE
from demo_nasa93_02_guess import load_projects, make_estimator


OUTCOMES = [EFFORT, DEFECTS]
START = 20
TOLERANCE = 0.10
LATER_CHECKS = 3


def report(project, estimates, limits):
    effort, defects = estimates
    ratio = max(estimates / limits)
    if ratio > 1 + TOLERANCE:
        decision = "Reject"
    elif ratio <= 1 - TOLERANCE:
        decision = "Approve"
    else:
        decision = "Question"
    print(f"  {project} — {decision}. Estimated {effort:,.1f} staff-months "
          f"and {defects:,.0f} defects.")


def replay(history, ratings, limits):
    stream, review = train_test_split(history, test_size=0.25, random_state=42)
    features = [SIZE, *ratings]
    predictions = []
    model = make_estimator(ratings)

    print("1. What should I do when a proposal arrives?")
    print("This replay shuffles historical projects. Each proposal gets a decision "
          "before its outcomes enter the training records. Historical delivered "
          "size stands in for the planned size you would supply.")
    print(f"Example limits are {limits[0]:g} staff-months and {limits[1]:g} defects. "
          "Approve if both estimates are at least 10% below their limits. Reject if "
          "either is more than 10% above its limit. Question the rest.")

    for seen in range(START, len(stream) + 1):
        known = stream.iloc[:seen]
        model.fit(known[features], known[OUTCOMES])
        predictions.append(model.predict(review[features]).clip(min=0))
        if seen < len(stream):
            arrival = stream.iloc[[seen]]
            estimates = model.predict(arrival[features])[0].clip(min=0)
            report(f"CSV line {arrival.index[0] + 2} ({seen} past projects)", estimates, limits)

    print("\n2. How much history is enough for the estimates to settle?")
    print(f"At each step we estimate effort and defects for the same {len(review)} "
          "projects kept out of training. Estimates count as settled when both stay "
          "within 10% of their earlier values for at least 90% of those projects at "
          "every later check, with at least three later checks.")
    for offset, baseline in enumerate(predictions[:-LATER_CHECKS]):
        changes = np.abs(np.asarray(predictions[offset + 1:]) - baseline)
        within = (changes <= TOLERANCE * baseline).all(axis=2)
        worst_share = within.mean(axis=1).min()
        if worst_share >= 0.90:
            print(f"Estimates settled after {START + offset} completed projects. "
                  f"At least {worst_share:.0%} stayed within tolerance at each later check.")
            break
    else:
        print(f"The replay found no stable point with {len(stream)} completed "
              "projects available and three later checks required.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=float, metavar="KLOC",
                        help="Score a new proposal given its planned size in thousands of lines.")
    parser.add_argument("--budget", type=float, default=500, help="Limit in staff-months.")
    parser.add_argument("--defect-limit", type=float, default=2000, help="Limit in defects.")
    parser.add_argument("--rating", action="append", default=[], metavar="NAME=VALUE",
                        help="Set a project rating. Repeat as needed. Omitted ratings use nominal.")
    args = parser.parse_args()
    limits = np.array([args.budget, args.defect_limit])
    if not (np.isfinite(limits) & (limits > 0)).all():
        parser.error("Budget and defect limits must be finite and positive.")

    projects, ratings = load_projects()
    history = projects.dropna(subset=OUTCOMES)
    if args.proposal is None:
        if args.rating:
            parser.error("--rating requires --proposal.")
        replay(history, ratings, limits)
        print("\nFor a new proposal, run python demo_nasa93_04_flow.py "
              "--proposal 25 --budget 500 --defect-limit 2000 --rating cplx=h")
        return

    if not np.isfinite(args.proposal) or args.proposal <= 0:
        parser.error("Planned size must be finite and positive.")
    inputs = {SIZE: args.proposal, **dict.fromkeys(ratings, "n")}
    for assignment in args.rating:
        name, _, value = assignment.partition("=")
        if name not in ratings or value not in {*RATINGS, "?"}:
            parser.error(f"Invalid rating {assignment!r}. Use an input column and a rating or ?.")
        inputs[name] = np.nan if value == "?" else value
    model = make_estimator(ratings).fit(history[[SIZE, *ratings]], history[OUTCOMES])
    print(f"Screening against {limits[0]:g} staff-months and {limits[1]:g} defects "
          "with a 10% review margin. Omitted ratings are nominal.")
    report("New proposal", model.predict(pd.DataFrame([inputs]))[0].clip(min=0), limits)


if __name__ == "__main__":
    main()
