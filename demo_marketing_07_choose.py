"""Shortlist customers for general and family campaigns on a shared lookup budget."""

from heapq import nsmallest

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import CALL, RESPONSE, forecasts


SHORTLIST_SIZE = 10


def print_shortlist(title, scored, table):
    kids, teens, recency = map(table.names.index, ("KIDHOME", "TEENHOME", "RECENCY"))
    best = nsmallest(
        SHORTLIST_SIZE, scored,
        key=lambda item: (-item[1], float("inf") if item[0][recency] == "?"
                          else item[0][recency], item[0][0]),
    )
    print(f"\n{title}")
    print(f"{'CSV line':>8}  {'Similar customers who said yes':>30}  {'Kids':>4}  {'Teens':>5}")
    for row, rate in best:
        print(f"{row[0]:>8}  {rate:>30.0%}  {row[kids]:>4}  {row[teens]:>5}")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    features = [names.index(name) for name in CALL]
    response_at = names.index(RESPONSE)
    records = dict(enumerate(source, start=2))
    table = ezr.Tbl([["CsvLineX", *CALL, RESPONSE], *(
        [line, *(row[at] for at in features), "?"] for line, row in records.items()
    )])
    looked_up = set()

    def look_up(row):
        line = row[0]
        looked_up.add(line)
        return [*row[:-1], records[line][response_at]]

    # A larger random start helps the search see both kinds of response.
    ezr.the.Start = 12
    labeled = ezr.acquire(table, cap=50, label=look_up)
    candidates = [row for row in table.rows if row[0] not in looked_up]
    rates = forecasts(table, labeled, candidates, CALL, (RESPONSE,))
    scored = [(row, rate) for row, (rate,) in zip(candidates, rates)]
    household = [table.names.index(name) for name in ("KIDHOME", "TEENHOME")]
    families = [(row, rate) for row, rate in scored
                if any(row[at] != "?" and row[at] > 0 for at in household)]

    print(f"We checked {len(looked_up)} past responses out of {len(records):,} customer records "
          f"({len(looked_up) / len(records):.1%}) for both lists combined.")
    print("After a random start, we looked up more customers who resembled past responders.")
    print(f"We ranked {len(scored):,} customers whose responses we did not look up by the share "
          "of their 25 closest matches who said yes. Ties favor more recent shoppers.")
    print("Matches use age, income, children and teens at home, time since the last purchase, "
          "and earlier offers accepted.")
    print("Use the CSV line number to find each customer. These shares describe the past "
          "campaign and give a starting point for the next one.")

    print_shortlist("General campaign — contact these customers first", scored, table)
    print_shortlist(
        f"Family campaign — start here among {len(families):,} households with children or teens",
        families, table,
    )
    print("\nThe lists can overlap. If both campaigns run together, count each customer once "
          "when setting the contact budget.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
