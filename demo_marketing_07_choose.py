"""Build two outreach shortlists with a shared response lookup budget."""

from heapq import nsmallest
from pathlib import Path
import random

import ezr


LOOKUP_BUDGET = 40
SHORTLIST_SIZE = 20
NEIGHBORS = 9


def main():
    source = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    records = ezr.csv(str(source))
    header = next(records)
    response = header.index("RESPONSE+")
    kids = header.index("KIDHOME")
    teens = header.index("TEENHOME")

    # Keep purchase and tenure measures as predictors even if the source
    # marks them as goals. The only outcome for this task is RESPONSE+.
    names = [
        name if i == response or name.endswith("X")
        else name + "X" if name.startswith(("ACCEPTEDCMP", "Z_"))
        else name.rstrip("+-")
        for i, name in enumerate(header)
    ]
    rows = {number: row for number, row in enumerate(records, start=2)}
    masked = {}
    for number, row in rows.items():
        profile = [*row, number]
        profile[response] = "?"
        masked[number] = profile
    customers = ezr.Tbl([names + ["CSV_ROWX"], *masked.values()])

    looked_up = {}

    def reveal_response(profile):
        number = profile[-1]
        looked_up[number] = rows[number][response]
        labeled = profile.copy()
        labeled[response] = looked_up[number]
        return labeled

    random.seed(ezr.the.Seed)
    examples = ezr.acquire(customers, cap=LOOKUP_BUDGET, label=reveal_response)
    known = [row for row in examples if row[response] in (0, 1)]

    def response_score(profile):
        nearest = nsmallest(
            NEIGHBORS,
            ((ezr.xdist(customers, profile, row), row[response]) for row in known),
            key=lambda pair: pair[0],
        )
        weights = [1 / (0.05 + distance) for distance, _ in nearest]
        return sum(w * pair[1] for w, pair in zip(weights, nearest)) / sum(weights)

    candidates = [row for number, row in masked.items() if number not in looked_up]
    ranked = sorted(candidates, key=lambda row: (-response_score(row), row[-1]))
    families = [
        row for row in ranked
        if any(isinstance(row[i], (int, float)) and row[i] > 0 for i in (kids, teens))
    ]

    print(f"Looked up {len(looked_up):,} past responses across {len(rows):,} customers.")
    print(f"Ranked {len(ranked):,} customers whose responses were left hidden.")
    print("Rankings favor customers who resemble people who responded before.")
    print("The file has no customer IDs. Use CSV row numbers, counting the header as row 1.")
    for title, group in (
        ("General campaign", ranked),
        ("Family campaign (children or teens at home)", families),
    ):
        shortlist = group[:SHORTLIST_SIZE]
        print(f"\n{title}")
        print(f"Contact these {len(shortlist)} customers first, in this order:")
        print(", ".join(str(row[-1]) for row in shortlist))


if __name__ == "__main__":
    main()
