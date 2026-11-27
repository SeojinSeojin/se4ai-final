"""Compare NASA planning rules using held-out project outcomes."""

from random import Random
from statistics import mean, median

from demo_nasa93_01_remember import DATA, DEFECTS, EFFORT, SIZE, customers
from demo_nasa93_03_certify import per_kloc
from demo_nasa93_04_flow import PEER_COUNT, TARGETS, estimates, profile
from demo_nasa93_07_choose import rating

FOLDS = 5
STAFF = ("acap", "pcap")


def top_staff(row):
    return all(rating(row, field) == "vh" for field in STAFF)


def staffing_race(candidates):
    print("\n2. Is the advice better than always using top-rated staff?")
    top = [row for _, row in candidates if top_staff(row)]
    if not top:
        print("The archive has too few comparable top-rated teams to answer.")
        return

    suggested = [row for _, row in sorted(candidates, key=lambda case: case[0])[:len(top)]]
    print(f"We compared two shortlists of {len(top)} from the same {len(candidates)} projects.")
    print("The staffing rule picks projects with very-high-rated analysts and programmers.")
    print("The advice picks projects with the lowest predicted effort and bugs per 1,000 lines.")
    print("Each prediction is measured against its typical training rate and both get equal weight.")
    results = []
    for label, shortlist in (("Top-rated staff", top), ("Peer advice", suggested)):
        effort, bugs = rates = tuple(mean(per_kloc(row, target) for row in shortlist)
                                    for target in TARGETS)
        results.append(rates)
        print(f"  {label}: {effort:,.1f} staff-months and {bugs:,.1f} bugs per 1,000 lines "
              "on average, as recorded.")
    changes = [a - b for a, b in zip(results[1], results[0])]
    if all(change <= 0 for change in changes) and any(change < 0 for change in changes):
        print("Yes in this replay. The advice improved at least one measure and matched or beat the other.")
    elif changes == [0, 0]:
        print("The two shortlists tied on both measures.")
    elif all(change >= 0 for change in changes):
        print("No in this replay. The top-staff shortlist matched or beat the advice on both measures.")
    else:
        tradeoff = "less effort and more bugs" if changes[0] < 0 else "more effort and fewer bugs"
        print(f"The peer shortlist used {tradeoff} per 1,000 lines. Neither rule won on both.")
    print("The archive records one staffing setup per project. It cannot tell us what")
    print("would happen if Morgan assigned top-rated staff to every project.")


def main():
    rows = [row for _, row in customers(DATA) if row[SIZE] is not None and row[SIZE] > 0]
    Random(42).shuffle(rows)
    errors, candidates = [], []
    fallback_count = 0
    for fold in range(FOLDS):
        test = rows[fold::FOLDS]
        history = [row for index, row in enumerate(rows) if index % FOLDS != fold]
        rates = [median(rate for row in history if (rate := per_kloc(row, target)) is not None)
                 for target in TARGETS]
        for row in test:
            size_only = row[SIZE] * rates[0]
            predictions, counts = estimates(profile(row), history)
            if row[EFFORT] is not None:
                enough = counts[0] >= PEER_COUNT
                forecast = predictions[0] if enough else size_only
                fallback_count += not enough
                errors.append((abs(size_only - row[EFFORT]), abs(forecast - row[EFFORT])))

            if (min(counts) >= PEER_COUNT and all(rates)
                    and all(row[target] is not None for target in (EFFORT, DEFECTS))
                    and all(rating(row, field) not in ("", "?") for field in STAFF)):
                score = sum(value / (row[SIZE] * rate) for value, rate in zip(predictions, rates))
                candidates.append((score, row))

    print("NASA software budget review for Morgan")
    print(f"We split the archive into {FOLDS} groups and estimated each group using the other four.")
    print("The replay uses delivered code size as a stand-in for planned size.")
    print("\n1. Does the effort estimate beat the code-size rule of thumb?")
    if errors:
        baseline, peer = map(mean, zip(*errors))
        print(f"Across {len(errors)} projects, the average miss in staff-months was:")
        print(f"  Code size alone: {baseline:,.1f}")
        print(f"  Code size and complexity: {peer:,.1f}")
        if peer < baseline:
            print(f"Yes in this replay. The peer estimate missed by {baseline - peer:,.1f} fewer staff-months.")
        elif peer > baseline:
            print(f"No in this replay. The peer estimate missed by {peer - baseline:,.1f} more staff-months.")
        else:
            print("The two estimates tied.")
        print("The size-only rule multiplies code size by the typical staff-months per 1,000 lines.")
        print(f"The peer estimate takes the middle effort of the {PEER_COUNT} closest projects")
        print(f"by size at the same complexity. It used the size-only rule for {fallback_count} projects")
        print("with too few peers.")
    else:
        print("There were too few projects with size and effort recorded to compare.")
    staffing_race(candidates)


if __name__ == "__main__":
    main()
