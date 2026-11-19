"""Give initial effort and defect estimates for a proposal with no details."""

import ezr
from demo_marketing_02_guess import model
from demo_nasa93_01_remember import DATA


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    history = list(source)
    features = [name for name in header if not name.endswith(("+", "-", "X"))]
    predict = model(header, history, features, ("Effort-", "Defects-"))

    # The shared estimator uses all historical projects when no inputs are known.
    effort, defects = predict(["?"] * len(header))
    print(f"With no details supplied for the proposal, these starting estimates "
          f"use the averages from {len(history)} past NASA software projects.")
    print(f"Budget about {effort:,.0f} staff-months.")
    print(f"QA should plan for about {defects:,.0f} defects.")
    print("To turn that defect estimate into a tester count, use the team's "
          "defect-handling rate and the time available for testing.")


if __name__ == "__main__":
    main()
