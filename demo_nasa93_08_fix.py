"""Show Morgan the smallest historical changes that meet two planning targets."""

from demo_nasa93_01_remember import DEFECTS, EFFORT, SIZE, read_projects
from demo_nasa93_04_flow import LIMITS, estimate
from demo_nasa93_05_blame import FACTORS, RATINGS


PROPOSED_SIZE = 100  # Same example as the budget justification demo.
TEAM_LEVERS = ("pmat", "team", "acap", "pcap", "pcon", "apex", "plex", "ltex", "tool")
LABELS = {**FACTORS, "team": "Team cohesion", "pcon": "Staff continuity"}


def fix_budget(projects):
    print("What is the smallest scope cut that fits the budget?")
    budget = LIMITS[0]
    history = [(p["idX"], p) for p in projects]
    baseline, _ = estimate(history, PROPOSED_SIZE)
    print(f"Assume {PROPOSED_SIZE:g} thousand lines and a cap of {budget:,} staff-months.")
    if baseline is None:
        print("There is no historical effort estimate for this proposal.")
        return
    print(f"The seven closest projects by size give a median of {baseline[0]:,g} "
          "staff-months at the proposed scope.")
    if baseline[0] <= budget:
        print("The median estimate already fits the cap.")
        return

    sizes = {p[SIZE] for p in projects if p[SIZE] < PROPOSED_SIZE and p[EFFORT] is not None}
    for size in sorted(sizes, reverse=True):
        effort, _ = estimate(history, size)
        typical, highest = effort
        if typical <= budget:
            print(f"Defer about {PROPOSED_SIZE - size:g} thousand lines to a later release, "
                  f"leaving {size:g} thousand in scope.")
            print(f"This is the smallest cut among recorded project sizes that brings "
                  f"the median within budget ({typical:,g} staff-months). "
                  f"The highest effort among the seven peers was {highest:,g} staff-months.")
            return
    print("No smaller recorded scope brings the median effort within budget.")


def defect_rate(project):
    return project[DEFECTS] / project[SIZE]


def fix_defects(projects):
    print("\nWhat is the cheapest change that would make the team look like the best?")
    ranked = sorted((p for p in projects if p[DEFECTS] is not None), key=defect_rate)
    quarter = len(ranked) // 4
    if not quarter:
        print("There are too few projects to identify a lowest-defect quarter.")
        return

    example = ranked[-1]
    ratings = tuple(field for field in example if field.islower() and not field.endswith("X"))
    print(f"Use project {example['idX']} as the example. It had the highest recorded "
          f"defect rate ({defect_rate(example):.1f} per thousand lines).")
    matches = []
    for peer in ranked[:quarter]:
        size_gap = abs(peer[SIZE] - example[SIZE])
        if (size_gap > example[SIZE] / 4 or example["rely"] is None
                or peer["rely"] != example["rely"]
                or any(example[field] is None or peer[field] is None for field in ratings)):
            continue
        changes = [field for field in ratings if example[field] != peer[field]]
        matches.append((len(changes), size_gap, peer["idX"], peer, changes))

    print("Compare the lowest-defect quarter by defects per thousand lines, using "
          "projects within 25% of the example's size and with the same required reliability.")
    if not matches:
        print("No peer meets those conditions with complete ratings.")
        return

    _, _, _, peer, changes = min(matches)
    print(f"Project {peer['idX']} is the closest match by number of rating changes, "
          f"with size breaking ties. It recorded {defect_rate(peer):.1f} defects per "
          f"thousand lines over {peer[SIZE]:g} thousand lines, versus {example[SIZE]:g} thousand.")
    print("The file has no prices for changing team practices. Each rating difference "
          "counts equally as a proxy for the size of the change.")
    for heading, fields in (
        ("Team changes to price first", [field for field in changes if field in TEAM_LEVERS]),
        ("Other differences that may affect the result", [field for field in changes if field not in TEAM_LEVERS]),
    ):
        if fields:
            print(heading)
            for field in fields:
                before, after = example[field], peer[field]
                print(f"  {LABELS.get(field, field)} from {RATINGS.get(before, before)} "
                      f"to {RATINGS.get(after, after)}.")
    print("The defect rate is a benchmark from one past project. The records show "
          "association and count recorded defects across the project, with no shipment breakdown.")


def main():
    projects = [p for p in read_projects() if p[SIZE] is not None and p[SIZE] > 0]
    fix_budget(projects)
    fix_defects(projects)


if __name__ == "__main__":
    main()
