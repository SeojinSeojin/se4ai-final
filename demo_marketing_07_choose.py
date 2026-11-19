"""Build two contact shortlists with a shared past-response lookup budget."""

from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 50
SHORTLIST_SIZE = 10


def main():
    source = ezr.csv(str(DATA))
    headers = next(source)
    response_at = headers.index("RESPONSE+")
    kids_at = headers.index("KIDHOME")

    # Use response as the sole outcome. Keep historical purchase metrics
    # as predictors and leave MOOT's ignored columns out.
    model_headers = [
        name if at == response_at or name.endswith("X") else name.rstrip("+-")
        for at, name in enumerate(headers)
    ]
    hidden_responses = {}
    record_numbers = {}
    rows = []
    for number, row in enumerate(source, start=1):
        hidden_responses[number], row[response_at] = row[response_at], "?"
        record_numbers[id(row)] = number
        rows.append(row)

    looked_up = set()

    def reveal_response(row):
        number = record_numbers[id(row)]
        looked_up.add(number)
        labeled = row.copy()
        labeled[response_at] = hidden_responses[number]
        return labeled

    def has_kids(row):
        return row[kids_at] != "?" and row[kids_at] > 0

    families = [row for row in rows if has_kids(row)]
    other_customers = [row for row in rows if not has_kids(row)]
    labeled = []
    for group in (families, other_customers):
        candidates = [
            row for row in group
            if hidden_responses[record_numbers[id(row)]] != "?"
        ]
        if candidates:
            table = ezr.Tbl([model_headers, *candidates])
            if len(candidates) < ezr.the.Start:
                labeled.extend(ezr.grabs(table, LOOKUP_BUDGET // 2, reveal_response))
            else:
                labeled.extend(ezr.acquire(table, LOOKUP_BUDGET // 2, reveal_response))

    print(f"Past campaign responses checked: {len(looked_up)} of {len(rows):,} "
          f"customer records ({len(looked_up) / len(rows):.1%}).")
    print("The two lists share those lookups, with half the budget set aside "
          "for customers with kids at home.")
    if not labeled:
        print("There are no recorded responses to learn from.")
        return

    score = ezr.ranker(ezr.Tbl([model_headers, *labeled]))
    print(f"Start with up to {SHORTLIST_SIZE} customers per campaign. "
          "These are model estimates based on past campaign response.")
    print("Record numbers count from 1 on the first data row after the CSV header. "
          "Customers with tied estimates appear in file order.")

    for title, group in (
        ("General campaign", rows),
        ("Family campaign (at least one child recorded in KIDHOME)", families),
    ):
        unreviewed = [row for row in group if record_numbers[id(row)] not in looked_up]
        shortlist = sorted(unreviewed, key=score)[:SHORTLIST_SIZE]
        numbers = ", ".join(str(record_numbers[id(row)]) for row in shortlist)
        print(f"\n{title}")
        print(f"Contact these records first: {numbers or 'no eligible records'}")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
