"""Explain an effort estimate and a budget recommendation using NASA93."""

from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).with_name("data") / "nasa93dem.csv"
NEIGHBORS = 5
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high",
}
DRIVERS = {
    "prec": "Familiarity with similar projects",
    "flex": "Development flexibility",
    "resl": "Architecture and risk resolution",
    "team": "Team cohesion",
    "pmat": "Process maturity",
    "rely": "Required software reliability",
    "data": "Database size rating",
    "cplx": "Product complexity",
    "ruse": "Required reusability",
    "docu": "Documentation requirements",
    "time": "Execution time constraint",
    "stor": "Main storage constraint",
    "pvol": "Platform volatility",
    "acap": "Analyst capability",
    "pcap": "Programmer capability",
    "pcon": "Personnel continuity",
    "apex": "Application experience",
    "plex": "Platform experience",
    "ltex": "Language and tool experience",
    "tool": "Use of software tools",
    "site": "Multisite development support",
    "sced": "Required development schedule rating",
}


def screen(archive, held_out, project_id, effort, defects):
    history = ezr.clone(archive, [row for row in archive.rows if row is not held_out])
    proposal = ["?"] * len(archive.names)
    for col in history.x:
        proposal[col.at] = held_out[col.at]

    ranked = sorted(
        (ezr.xdist(history, proposal, row), row[project_id], row)
        for row in history.rows
        if row[effort] != "?" and row[defects] != "?"
    )
    outcomes = [row for _, _, row in ranked]
    peers = ranked[:NEIGHBORS]
    effort_values = [row[effort] for row in outcomes]
    effort_limit = quantiles(effort_values, method="inclusive")[2]
    defect_limit = quantiles([row[defects] for row in outcomes], method="inclusive")[2]
    return ezr.o(
        project=held_out[project_id], proposal=proposal, history=history,
        outcomes=outcomes, peers=peers, typical=median(effort_values),
        effort_limit=effort_limit, defect_limit=defect_limit,
        estimate=median(row[effort] for _, _, row in peers),
        both=sum(
            row[effort] > effort_limit and row[defects] > defect_limit
            for _, _, row in peers
        ),
    )


def explain_effort(case, effort):
    print("Why the effort estimate is high")
    print(
        f"The five closest projects suggest {case.estimate:,.1f} staff-months "
        f"(their median), compared with {case.typical:,.1f} for a typical "
        "project in the comparison archive."
    )
    evidence = []
    for col in case.history.x:
        value = case.proposal[col.at]
        if value == "?":
            continue
        matching = [row[effort] for row in case.outcomes if row[col.at] == value]
        support = sum(row[col.at] == value for _, _, row in case.peers)
        if support >= 3 and len(matching) >= 5 and median(matching) > case.typical:
            evidence.append((support, median(matching), col.txt, value, len(matching)))
    if evidence:
        print("These proposal ratings also appear in several of the closest projects.")
        for support, typical, name, value, count in sorted(evidence, reverse=True)[:3]:
            print(
                f"  {DRIVERS.get(name, name)} is {RATINGS.get(value, value)}. "
                f"{support} of the five closest projects share that rating. "
                f"The {count} archive projects with it used a median of "
                f"{typical:,.1f} staff-months."
            )
        print("These historical associations can overlap and do not establish cause.")


def main():
    archive = ezr.Tbl(ezr.csv(str(DATA)))
    project_id, size, effort, defects = (
        archive.names.index(name) for name in ("idX", "Kloc+", "Effort-", "Defects-")
    )
    cases = [screen(archive, row, project_id, effort, defects) for row in archive.rows]
    case = max(cases, key=lambda item: (item.both, item.estimate / item.effort_limit))

    print(f"NASA93 budget review for proposal {case.project}")
    print(
        "This demonstration treats one archived project as a new proposal and "
        "hides its results. It showcases the proposal with the most nearby "
        "projects above both risk cutoffs, breaking ties by relative effort estimate."
    )
    print()
    explain_effort(case, effort)
    print()
    print("Budget recommendation and the closest past projects")
    high_effort = sum(row[effort] > case.effort_limit for _, _, row in case.peers)
    recommendation = (
        "Reject as submitted" if high_effort >= 3 and case.both >= 2
        else "The rejection rule did not trigger"
    )
    print(
        f"{recommendation}. {high_effort} of the five closest projects exceeded "
        f"the effort cutoff, and {case.both} of those also exceeded the defect cutoff."
    )
    print(
        "For this demo, reject when at least three of the five closest projects "
        "exceeded the effort cutoff and at least two exceeded both cutoffs. "
        f"The cutoffs are {case.effort_limit:,.2f} staff-months and "
        f"{case.defect_limit:,.2f} defects, the archive's 75th percentiles."
    )
    print(
        "Similarity uses proposal ratings only. Project identifiers and recorded "
        "outcomes, including delivered code size, are excluded from the distance. "
        "Lower distance means a closer match."
    )
    print(f"{'Project':>7} {'Distance':>9} {'Staff-months':>14} {'Defects':>9} {'Code (KLOC)':>12}")
    for distance, identifier, row in case.peers:
        code_size = "unknown" if row[size] == "?" else f"{row[size]:,.2f}"
        print(
            f"{identifier:>7} {distance:>9.3f} {row[effort]:>14,.1f} "
            f"{row[defects]:>9,} {code_size:>12}"
        )


if __name__ == "__main__":
    main()
