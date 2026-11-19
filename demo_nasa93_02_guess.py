"""Estimate effort and defects for an example software proposal."""

import ezr
from demo_marketing_02_guess import NEIGHBORS, fit, guess


def main():
    projects = ezr.Tbl(ezr.csv("data/nasa93dem.csv"))
    example, *history = projects.rows
    features = [projects.names[col.at] for col in projects.x]
    targets = ("Effort-", "Defects-")
    model = fit(projects.names, history, features, targets)
    profile = [example[col.at] for col in projects.x] + ["?"] * len(targets)
    effort, defects = guess(model, profile)

    project_id = example[projects.names.index("idX")]
    print(f"For this example, assume the proposal has the same planning ratings "
          f"as historical project {project_id}. No proposal ratings or planned size were supplied.")
    print(f"The estimates average the recorded results of the {NEIGHBORS} other "
          "projects with the most similar ratings, such as complexity and required reliability.")
    print()
    print(f"How much effort should I budget? Start with about {effort:,.0f} staff-months.")
    print(f"How many defects should QA expect? Plan for about {defects:,.0f} defects.")
    print("Tester headcount also depends on how many defects a tester can handle "
          "and how much time QA has.")


if __name__ == "__main__":
    main()
