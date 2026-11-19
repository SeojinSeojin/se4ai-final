"""Screen NASA93 records for possible errors and compare effort with peers."""

from math import exp, isfinite, log
from statistics import median, quantiles

from demo_marketing_02_guess import find_neighbors
from demo_nasa93_01_remember import DATA, EFFORT, SIZE, load_moot
from demo_nasa93_05_blame import RATINGS

PEERS = 5
COMPLEXITY = {rating: rank for rank, rating in enumerate(RATINGS)}


def effort_comparisons(projects, reference):
    for record, row in projects:
        size = row[SIZE]
        candidates = [
            peer for other, peer in reference
            if other != record and size / 2 <= peer[SIZE] <= size * 2
        ]
        if "cplx" not in row or len(candidates) < 3:
            continue
        closest = find_neighbors(candidates, ("log_size", "cplx"), neighbors=PEERS)
        peers = closest(row)
        typical = size * median(peer[EFFORT] / peer[SIZE] for peer in peers)
        yield row[EFFORT] / typical, record, row, typical, len(peers)


def main():
    projects = list(load_moot(DATA))
    print("Project numbers count data rows starting at 1 below the CSV header.")
    print("\nRecords to check for possible reporting errors")
    valid = []
    for record, row in projects:
        invalid = [label for key, label in ((SIZE, "code size"), (EFFORT, "effort"))
                   if not isfinite(row.get(key, 0)) or row.get(key, 0) <= 0]
        if invalid:
            print(f"  Project {record} — missing or invalid " + " and ".join(invalid))
            continue
        row["log_size"] = log(row[SIZE])
        rating = COMPLEXITY.get(row.pop("cplx", "").strip())
        if rating is not None:
            row["cplx"] = rating
        valid.append((record, row))

    reference = []
    if len(valid) >= 4:
        q1, _, q3 = quantiles([log(row[EFFORT] / row[SIZE]) for _, row in valid],
                              method="inclusive")
        cutoff = exp(q3 + 1.5 * (q3 - q1))
        print(f"Check rates above {cutoff:,.1f} staff-months per 1,000 lines. "
              "The cutoff uses the spread of the middle half of historical rates on a log scale.")
        for record, row in valid:
            rate = row[EFFORT] / row[SIZE]
            if rate > cutoff:
                print(f"  Project {record} — {row[EFFORT]:,.1f} staff-months for "
                      f"{row[SIZE]:,g} thousand lines ({rate:,.1f} per 1,000 lines).")
            elif "cplx" in row:
                reference.append((record, row))
        print("Verify the flagged figures against source records. High effort can be real.")
    else:
        print("Too few projects with usable size and effort to screen for unusually high rates.")

    print("\nProjects that used far more or far less effort than similar projects")
    print("Use up to five other projects within half to twice the code size, "
          "choosing the closest by code size (on a log scale) and complexity rating.")
    print("Apply their median staff-months per 1,000 lines to the project's size. "
          "Flagged records can be compared, with flagged records excluded from the peer pool.")
    gaps = sorted(effort_comparisons(valid, reference))
    print(f"Compared {len(gaps)} of {len(projects)} projects. "
          "Each comparison requires a complexity rating and at least three eligible peers.")
    for title, cases in (
        ("Far more effort (at least twice the peer estimate)", [g for g in reversed(gaps) if g[0] >= 2]),
        ("Far less effort (at most half the peer estimate)", [g for g in gaps if g[0] <= 0.5]),
    ):
        print(f"\n{title} — {len(cases)} projects")
        for ratio, record, row, typical, count in cases:
            print(f"  Project {record} — {row[EFFORT]:,.1f} vs. {typical:,.1f} staff-months "
                  f"({ratio:.0%} of the estimate from {count} peers).")


if __name__ == "__main__":
    main()
