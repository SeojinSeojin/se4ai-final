"""Choose historical NASA software setups for a budget review."""
import argparse
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "nasa93dem.csv"
RATINGS = {
    "vl": "very low", "l": "low", "n": "nominal", "h": "high",
    "vh": "very high", "xh": "extra high", "?": "unknown",
}
SETUP = (
    ("team", "team cohesion"),
    ("acap", "analyst capability"),
    ("pcap", "programmer capability"),
    ("pcon", "personnel continuity"),
    ("apex", "application experience"),
    ("plex", "platform experience"),
    ("ltex", "language and tool experience"),
    ("pmat", "process maturity"),
    ("resl", "architecture and risk resolution"),
    ("tool", "tool support"),
    ("sced", "schedule rating"),
    ("rely", "required reliability"),
)


def print_setup(row, columns, positions):
    size, effort, defects = (row[columns[name]]
                             for name in ("Kloc+", "Effort-", "Defects-"))
    print(f"  Historical record {positions[id(row)]}, project ID {row[columns['idX']]}")
    print(f"  {size:g} thousand lines of code, {effort:g} staff-months, "
          f"{defects:,} recorded defects.")
    for name, description in SETUP:
        rating = row[columns[name]]
        print(f"  {description.capitalize()} — {RATINGS.get(rating, rating)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=int, default=12,
                        help="maximum files to review for the overall choice")
    parser.add_argument("--flight-budget", type=float, default=100,
                        help="flight effort ceiling in staff-months")
    parser.add_argument("--min-kloc", type=float, default=10,
                        help="minimum comparable flight size in thousands of lines")
    parser.add_argument("--max-kloc", type=float, default=20,
                        help="maximum comparable flight size in thousands of lines")
    args = parser.parse_args()
    if not 0 < args.flight_budget or not 0 < args.min_kloc <= args.max_kloc:
        parser.error("use a positive flight budget and an ordered, positive size range")

    names, *history = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(names)}
    positions = {id(row): number for number, row in enumerate(history, start=1)}
    goals = [col.at for col in ezr.Tbl([names]).y]
    eligible = [row for row in history if all(row[at] != "?" for at in goals)]
    if not ezr.the.Start <= args.reviews <= len(eligible):
        parser.error(f"--reviews must be between {ezr.the.Start} and {len(eligible)}")

    metadata = []
    originals = {}
    for row in eligible:
        masked = row.copy()
        for at in goals:
            masked[at] = "?"
        metadata.append(masked)
        originals[id(masked)] = row

    # Only the review callback exposes outcomes to the acquisition algorithm.
    ezr.the.Few = len(metadata)
    reviewed = ezr.acquire(ezr.Tbl([names, *metadata]), args.reviews,
                           lambda row: originals[id(row)])
    reference = ezr.Tbl([names, *reviewed])
    overall = min(reviewed, key=lambda row: ezr.ydist(reference, row))
    first_seen = next(i for i, row in enumerate(reviewed, start=1) if row is overall)

    print("Best overall setup with a limited file review")
    print(f"  Reviewed {len(reviewed)} of {len(history)} historical files. After "
          f"{ezr.the.Start} random starting files, ezr prioritized setups resembling "
          "the better results seen so far.")
    print("  The choice balances more software delivered, fewer staff-months, "
          "and fewer defects, with equal weight after scaling.")
    print_setup(overall, columns, positions)
    print(f"  This file was found on review {first_seen}. The choice is the best "
          "among the files reviewed for this question.")

    reliability = columns["rely"]
    size, effort, defects = (columns[name] for name in ("Kloc+", "Effort-", "Defects-"))
    flight_records = [row for row in history if row[reliability] in ("h", "vh")]
    comparable = [row for row in flight_records
                  if all(row[at] != "?" for at in (size, effort, defects))
                  and args.min_kloc <= row[size] <= args.max_kloc]
    affordable = [row for row in comparable if row[effort] <= args.flight_budget]
    reviewed_ids = {id(row) for row in reviewed}
    reused = sum(id(row) in reviewed_ids for row in flight_records)

    print("\nFewest defects for a flight project within budget")
    print(f"  Assumed scope is {args.min_kloc:g}–{args.max_kloc:g} thousand lines "
          f"of code, with a ceiling of {args.flight_budget:g} staff-months.")
    print("  The archive has no flight flag. High and very high required "
          "reliability serve as the proxy for flight-critical work.")
    print(f"  Checked {len(flight_records)} high-reliability files ({reused} reused). "
          f"{len(comparable)} had complete results in the size range and "
          f"{len(affordable)} came in within budget.")
    if affordable:
        flight = min(affordable, key=lambda row: (row[defects], row[effort]))
        print_setup(flight, columns, positions)
        print(f"  That project used {args.flight_budget - flight[effort]:g} fewer "
              "staff-months than the ceiling. Its defect count is a historical "
              "result and cannot establish flight readiness.")
    elif comparable:
        print(f"  No comparable file met the ceiling. The lowest observed effort was "
              f"{min(row[effort] for row in comparable):g} staff-months.")
    else:
        print("  No comparable high-reliability project had complete results.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
