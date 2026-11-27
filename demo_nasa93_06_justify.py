"""Explain staffing estimates and show the evidence behind proposal rejections."""

from random import Random
from statistics import median, quantiles

from demo_marketing_02_guess import similar_customers
from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, load_customers
from demo_nasa93_04_flow import display, review, review_limits
from demo_nasa93_05_blame import DRIVERS, LEVELS


# These ratings describe scope, technical demands and staffing at proposal review.
RATINGS = ("cplx", "rely", "acap", "pcap", "sced")


def rating(row, field):
    value = (row[field] or "").strip()
    return value if value and value != "?" else None


def closest(history, proposal, fields):
    # Encode each symbolic rating as agreement with the proposal for the
    # existing numeric neighbor search. Keep the historical row for display.
    example = {SIZE: proposal[SIZE], **{field: 1 for field in fields}}
    candidates = [{SIZE: row[SIZE], EFFORT: row[EFFORT], "record": row}
                  for row in history]
    for candidate in candidates:
        for field in fields:
            observed = rating(candidate["record"], field)
            candidate[field] = None if observed is None else int(observed == rating(proposal, field))
    matches = next(similar_customers(candidates, [example], (SIZE, *fields), EFFORT, neighbors=5))
    return [match["record"] for match in matches]


def main():
    projects = load_customers(DATA)
    row_numbers = {id(row): number for number, row in enumerate(projects, 1)}
    projects = [row for row in projects if row[SIZE] and row[SIZE] > 0]
    Random(42).shuffle(projects)
    panel = projects[:20]
    history = [row for row in projects[20:] if None not in (row[EFFORT], row[DEFECTS])]
    if len(history) < 2:
        print("Too few completed projects to justify staffing estimates or rejection.")
        return
    limits = review_limits(history)
    typical_size = median(row[SIZE] for row in history)
    typical_effort, _, expensive = quantiles(
        [row[EFFORT] for row in history], method="inclusive"
    )

    print(f"NASA software budget review for {len(panel)} sample proposals.")
    print("Each sample uses its recorded size and ratings as proposal inputs.")
    print("We estimate staffing and bugs from the middle results of the five closest")
    print("completed projects outside the sample. We compare size and agreement on")
    print("complexity, reliability, analyst and programmer capability, and schedule.")
    print("We scale each comparison by its spread in the historical records.")
    print("Row numbers count from the first project below the CSV header.")

    high_cost = []
    rejected = []
    for proposal in panel:
        fields = tuple(field for field in RATINGS if rating(proposal, field) is not None)
        peers = closest(history, proposal, fields)
        effort = median(row[EFFORT] for row in peers)
        bugs = median(row[DEFECTS] for row in peers)
        if effort > expensive:
            high_cost.append((proposal, fields, peers, effort))
        if review(proposal[SIZE], (effort, bugs), limits)[0] == "Reject":
            rejected.append((proposal, peers, effort, bugs))

    print("\n1. Why do we expect these proposals to be expensive?")
    print(f"We flag estimates above {expensive:,.1f} staff-months, the top-quarter cutoff")
    print(f"in the completed projects. The typical completed project took {typical_effort:,.1f}")
    print(f"staff-months and delivered {typical_size:,.1f} thousand lines.")
    if not high_cost:
        print("No sample proposal crossed the staffing cutoff.")
    for proposal, fields, peers, effort in high_cost:
        size_only = median(row[EFFORT] for row in closest(history, proposal, ()))
        low, high = min(row[EFFORT] for row in peers), max(row[EFFORT] for row in peers)
        print(f"  Row {row_numbers[id(proposal)]}, {proposal[SIZE]:,.1f} thousand lines.")
        print(f"    Similar projects used {low:,.1f} to {high:,.1f} staff-months.")
        print(f"    Budget estimate is {effort:,.1f} staff-months. Matching on size alone")
        print(f"    gives {size_only:,.1f} staff-months.")
        changes = [
            (effort - median(row[EFFORT] for row in closest(
                history, proposal, tuple(other for other in fields if other != field)
            )), field)
            for field in fields
        ]
        if changes and (increase := max(changes))[0] > 0:
            amount, field = increase
            level = rating(proposal, field)
            print(f"    Matching on {DRIVERS[field]} (rated {LEVELS.get(level, level)})")
            print(f"    raised the estimate by {amount:,.1f} staff-months compared with")
            print("    leaving that rating out. This reflects which peers were selected.")

    print("\n2. Which proposals should we reject, and how did their closest peers turn out?")
    print("Recommend rejection when estimated staffing or bugs per thousand lines")
    print("exceed the historical top-quarter cutoff for that measure.")
    if not rejected:
        print("No sample proposal crossed either rejection cutoff.")
    for proposal, peers, effort, bugs in rejected:
        size = proposal[SIZE]
        print(f"  Reject row {row_numbers[id(proposal)]} ({size:,.1f} thousand lines).")
        print(f"    Estimated {effort:,.1f} staff-months and {bugs:,.0f} bugs.")
        for value, (_, cutoff), unit in zip((effort, bugs), limits, ("staff-months", "bugs")):
            if value / size > cutoff:
                print(f"    {value / size:,.2f} {unit} per thousand lines exceeds "
                      f"the {cutoff:,.2f} cutoff.")
        print("    Closest rows   Thousand lines   Actual staff-months   Recorded bugs")
        for peer in peers:
            print(f"    {row_numbers[id(peer)]:>12}   {display(peer[SIZE]):>14}"
                  f"   {display(peer[EFFORT]):>19}   {peer[DEFECTS]:>13,.0f}")


if __name__ == "__main__":
    main()
