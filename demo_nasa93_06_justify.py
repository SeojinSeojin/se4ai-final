"""Explain an example NASA93 budget decision with historical comparisons."""

from heapq import nsmallest
from statistics import median

import ezr
from demo_marketing_02_guess import forecasts
from demo_nasa93_01_remember import DATA, FACTORS, RATINGS
from demo_nasa93_04_flow import FEATURES, OUTCOMES, print_decision


def main():
    records = ezr.csv(str(DATA))
    names = next(records)
    fields = (*FEATURES, *OUTCOMES, "idX")
    positions = [names.index("Kloc+" if name == "Kloc" else name) for name in fields]
    rows = [[record[at] for at in positions] for record in records]
    history = ezr.Tbl([list(fields), *rows])
    effort_at, defect_at, id_at = (fields.index(name) for name in (*OUTCOMES, "idX"))
    completed = [row for row in rows if "?" not in (row[effort_at], row[defect_at])]
    proposal = [150, "h", "h", "n", "h", "?", "?", "?"]
    limits = (500, 1500)

    typical_size = median(row[0] for row in completed if row[0] != "?")
    smaller = [typical_size, *proposal[1:]]
    estimate, (smaller_effort, _) = forecasts(
        history, completed, [proposal, smaller], FEATURES, OUTCOMES
    )

    print("Why is the effort estimate high?")
    print(f"  The example calls for {proposal[0]:,} thousand lines of code.")
    for name, rating in zip(FACTORS, proposal[1:]):
        print(f"  {FACTORS[name]} is {RATINGS[rating]}.")
    print(f"  The 25 closest past projects averaged {estimate[0]:,.1f} staff-months.")
    print(f"  At {typical_size:g} thousand lines, the middle size in the historical records,")
    print(f"  the same ratings give an estimate of {smaller_effort:,.1f} staff-months.")
    print("  That comparison shows how planned size changes the estimate by changing")
    print("  which past projects we draw on.")

    print("\nWhy reject this proposal, and how did the closest projects turn out?")
    print(f"  Illustrative limits are {limits[0]:,} staff-months and {limits[1]:,} defects.")
    print("  We recommend rejection when both averages exceed their limits.")
    print_decision("Example proposal", estimate, limits)
    reference = ezr.clone(history, completed)
    matches = nsmallest(25, completed, key=lambda row: ezr.xdist(reference, proposal, row))
    over_both = sum(row[effort_at] > limits[0] and row[defect_at] > limits[1]
                    for row in matches)
    print(f"  {over_both} of the {len(matches)} matches exceeded both limits.")
    print("  These are the five closest by planned code size and the four ratings above.")
    print(f"  {'Project ID':>10}  {'1000s of lines':>14}  {'Staff-months':>12}  "
          f"{'Defects':>9}  Ratings matched")
    for row in matches[:5]:
        matched = sum(a == b for a, b in zip(row[1:effort_at], proposal[1:effort_at]))
        print(f"  {row[id_at]:>10}  {row[0]:>14,g}  {row[effort_at]:>12,.1f}  "
              f"{row[defect_at]:>9,}  {matched} of {len(FACTORS)}")
    print("  The defect counts are recorded totals. The records do not say how many shipped.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
