"""Estimate effort and defects for an illustrative NASA software proposal."""

import ezr
from demo_marketing_02_guess import forecasts
from demo_nasa93_01_remember import DATA, FACTORS


def main():
    columns = ezr.csv(str(DATA))
    names = next(columns)
    # Treat planned size as a proposal input when estimating effort and defects.
    names[names.index("Kloc+")] = "Kloc"
    history = ezr.Tbl([names, *columns])
    features = ("Kloc", *FACTORS)
    proposal = dict.fromkeys(FACTORS, "n")
    proposal["Kloc"] = 25
    profile = [proposal.get(name, "?") for name in names]
    effort, defects = next(forecasts(history, history.rows, [profile], features,
                                     ("Effort-", "Defects-")))

    print("No project details were supplied, so this estimate assumes 25,000 lines of code")
    print("and nominal ratings for complexity, reliability, process maturity, and database size.")
    print("The estimates average the recorded results of the 25 most similar historical projects.")
    print(f"\nHow much should I budget? About {effort:,.0f} staff-months.")
    print(f"How many defects should QA expect? About {defects:,.0f} defects.")
    print("To turn that defect estimate into a tester count, use your team's triage and")
    print("retest workload per defect and the time available for testing.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
