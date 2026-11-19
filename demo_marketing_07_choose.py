"""Choose two outreach lists using a shared budget of past response lookups."""

from heapq import nsmallest
from pathlib import Path

import ezr


LOOKUP_BUDGET = 40
SHORTLIST_SIZE = 10
NEIGHBOR_COUNT = 9


def print_shortlist(title, ranked, record_numbers, children_at_home):
    print(f"\n{title}")
    print("CSV line  Children at home  Past responders among 9 similar customers")
    for _, responders, row in ranked[:SHORTLIST_SIZE]:
        child_count = children_at_home(row)
        print(f"{record_numbers[id(row)]:>8}  {str(child_count):>16}  {responders:>3} of 9")


def main():
    source = ezr.csv(str(Path(__file__).resolve().parent / "data/Marketing_Analytics.csv"))
    header = next(source)
    response_at = header.index("RESPONSE+")
    kid_at, teen_at = header.index("KIDHOME"), header.index("TEENHOME")

    # Keep existing secondary goals out of both the response objective and
    # the profile distance. Use only the recorded response as the label.
    names = [
        name + "X" if at != response_at and name.endswith(("+", "-", "!")) else name
        for at, name in enumerate(header)
    ]
    profiles = ezr.Tbl([names])
    record_numbers = {}
    archived_responses = {}
    for line, row in enumerate(source, start=2):
        response = row[response_at]
        row[response_at] = "?"
        ezr.addRow(profiles, row)
        record_numbers[id(row)] = line
        archived_responses[line] = response

    looked_up = set()

    def reveal_response(row):
        line = record_numbers[id(row)]
        looked_up.add(line)
        labeled = row.copy()
        labeled[response_at] = archived_responses[line]
        return labeled

    def children_at_home(row):
        counts = [row[kid_at], row[teen_at]]
        known_count = sum(count for count in counts if count != "?")
        if "?" in counts:
            return f"{known_count}+" if known_count else "Unknown"
        return known_count

    # Start with a random sample, then use ezr to look up profiles resembling
    # the responders already found. Both campaigns reuse those same labels.
    ezr.the.Start = 12
    eligible_for_lookup = ezr.clone(
        profiles,
        [row for row in profiles.rows if archived_responses[record_numbers[id(row)]] != "?"],
    )
    labeled = ezr.acquire(eligible_for_lookup, cap=LOOKUP_BUDGET, label=reveal_response)

    ranked = []
    for row in profiles.rows:
        if record_numbers[id(row)] in looked_up:
            continue
        neighbors = nsmallest(
            NEIGHBOR_COUNT,
            ((ezr.xdist(profiles, row, past), past[response_at]) for past in labeled),
            key=lambda neighbor: neighbor[0],
        )
        weights = [1 / (0.1 + distance) for distance, _ in neighbors]
        score = sum(
            weight * response for weight, (_, response) in zip(weights, neighbors)
        ) / sum(weights)
        ranked.append((score, sum(response for _, response in neighbors), row))
    ranked.sort(key=lambda candidate: (-candidate[0], record_numbers[id(candidate[2])]))

    family = [
        entry for entry in ranked
        if any(entry[2][at] != "?" and entry[2][at] > 0 for at in (kid_at, teen_at))
    ]
    print(f"Used {len(looked_up)} past response lookups across {len(profiles.rows):,} customers.")
    print("Both lists rank customers whose past response was left unopened.")
    print("Customers move up the list when more of their closest matches responded.")
    print("The counts show past responses among those matches. Future response rates are unverified.")
    print("Use the CSV line number to locate each customer. The header is line 1.")
    print_shortlist("General campaign — contact these customers first", ranked, record_numbers, children_at_home)
    print_shortlist("Family campaign — contact these households with children or teens first",
                    family, record_numbers, children_at_home)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
