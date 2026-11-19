"""Explain NASA software cost estimates and show the evidence for rejection."""

from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import nearest
from demo_nasa93_04_flow import DATA, DEMO_LIMITS, PANEL_SIZE, REJECT_RATIO, TARGETS, review


def main():
    source = ezr.csv(DATA)
    header = next(source)
    positions = [header.index(name) for name in ("Kloc+", *TARGETS, "idX")]
    records = [[row[i] for i in positions] for row in source]
    Random(42).shuffle(records)
    panel, archive = records[:PANEL_SIZE], records[PANEL_SIZE:]
    table = ezr.Tbl([["Kloc", *TARGETS, "idX"], *archive])
    typical_size = median(row[0] for row in archive if row[0] != "?")
    effort_limit, defect_limit = DEMO_LIMITS

    def outcomes(peers):
        return [ezr.mid(col) if col.n else None for col in ezr.clone(table, peers).y]

    typical_effort, _ = outcomes(nearest(table, [typical_size]))
    print("Why does the estimate say this project will be expensive?")
    print(f"We replay {len(panel)} archived projects as proposals and compare them with "
          f"{len(archive)} other completed projects. We assume the recorded code size was "
          "known at proposal time. The estimates average the actual staff-months and "
          "recorded defects of the projects closest on the model’s code-size scale.")
    print(f"For comparison, a proposal at the archive's median size of {typical_size:g} "
          f"thousand lines would be estimated at {typical_effort:,.0f} staff-months.")
    print(f"The example limits are {effort_limit:,} staff-months and {defect_limit:,} "
          f"recorded defects. We recommend rejection if either estimate exceeds its "
          f"limit by more than {REJECT_RATIO - 1:.0%}.")

    rejections = []
    for row in panel:
        size, _, _, project_id = row
        peers = nearest(table, row)
        estimates = outcomes(peers)
        effort, _ = estimates
        review(f"Project {project_id} ({size:g} thousand lines)", estimates, DEMO_LIMITS)
        if effort is not None and effort > effort_limit:
            peer_size = median(peer[0] for peer in peers if peer[0] != "?")
            print(f"    At {size:g} thousand lines, the project was matched with "
                  f"{len(peers)} completed projects whose median size was "
                  f"{peer_size:g} thousand lines. Their average effort puts this "
                  f"proposal {effort - effort_limit:,.0f} staff-months over budget.")
        if all(value is not None for value in estimates) and any(
            value > limit * REJECT_RATIO for value, limit in zip(estimates, DEMO_LIMITS)
        ):
            reasons = [
                f"the {label} estimate is {value / limit - 1:.0%} above its limit"
                for value, limit, label in zip(estimates, DEMO_LIMITS, ("effort", "defect"))
                if value > limit * REJECT_RATIO
            ]
            rejections.append((project_id, " and ".join(reasons), peers))

    print("\nWhich past projects support the rejection recommendations?")
    if not rejections:
        print("None of the example proposals crossed the rejection threshold.")
    for project_id, reason, peers in rejections:
        print(f"  Project {project_id}. Recommend rejection because {reason}.")
        print("    Five closest matches on the model’s code-size scale, closest first.")
        for size, effort, defects, peer_id in peers[:5]:
            effort_text = "effort unavailable" if effort == "?" else f"{effort:,.1f} staff-months"
            defect_text = "defects unavailable" if defects == "?" else f"{defects:,} recorded defects"
            print(f"    Project {peer_id} delivered {size:g} thousand lines, "
                  f"with {effort_text} and {defect_text}.")
    print("The defect counts cover recorded defects. The archive does not say how many reached users.")


if __name__ == "__main__":
    main()
