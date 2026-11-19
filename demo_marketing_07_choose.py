"""Build two contact shortlists from a shared budget of past-response lookups."""

from pathlib import Path
import random

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 50
SHORTLIST_SIZE = 10


def print_shortlist(title, prospects, score, row_numbers, kid_at, teen_at):
    print(f"\n{title}")
    print(f"Eligible customers with unchecked responses: {len(prospects):,}")
    print("CSV data row   Kids at home   Teens at home   Past responders in similar group")
    for row in sorted(prospects, key=score, reverse=True)[:SHORTLIST_SIZE]:
        row_number = row_numbers[id(row)]
        _, responders, group_size = score(row)
        print(f"{row_number:>12}   {row[kid_at]:>12}   {row[teen_at]:>13}"
              f"   {responders} of {group_size}")


def main():
    random.seed(42)
    records = ezr.csv(str(DATA))
    headers = next(records)
    response_at = headers.index("RESPONSE+")
    kid_at = headers.index("KIDHOME")
    teen_at = headers.index("TEENHOME")

    # Past responses stay out of the customer profiles and are read by the
    # acquisition callback only. Other goal columns are available predictors.
    names = [
        name if at == response_at else name.rstrip("+-")
        for at, name in enumerate(headers)
    ]
    past_records = {}
    profiles = []
    row_numbers = {}
    for number, record in enumerate(records, start=1):
        profile = record.copy()
        profile[response_at] = "?"
        profiles.append(profile)
        row_numbers[id(profile)] = number
        past_records[id(profile)] = record

    looked_up = set()

    def look_up(profile):
        key = id(profile)
        looked_up.add(key)
        labeled = profile.copy()
        labeled[response_at] = past_records[key][response_at]
        return labeled

    customers = ezr.Tbl([names, *profiles])
    labeled = ezr.acquire(customers, cap=LOOKUP_BUDGET, label=look_up)
    training = ezr.clone(customers, [row for row in labeled if row[response_at] != "?"])
    if not training.rows:
        print(f"Checked {len(looked_up)} past responses. None were available to train a ranking.")
        return
    model = ezr.tree(training, training.rows)
    group_scores = {}
    for group in ezr.leafs(model):
        total = len(group.rows)
        responded = sum(row[response_at] == 1 for row in group.rows)
        # Add one of each outcome so tiny groups do not get extreme scores.
        group_scores[id(group)] = (responded + 1) / (total + 2), responded, total

    def score(profile):
        return group_scores[id(ezr.leaf(model, profile))]

    prospects = [profile for profile in profiles if id(profile) not in looked_up]
    random.shuffle(prospects)  # Keep ties reproducible without favoring early CSV rows.
    families = [
        row for row in prospects
        if any(row[at] != "?" and row[at] > 0 for at in (kid_at, teen_at))
    ]

    print(f"Checked {len(looked_up)} past responses across {len(profiles):,} customers "
          f"({len(looked_up) / len(profiles):.1%}). Both lists share those lookups.")
    print("The CSV has no customer ID. Data row 1 is the first record below the header.")
    print("The ranking uses response counts from similar customers. Actual campaign "
          "response rates have yet to be measured.")
    print_shortlist("General campaign | Contact these customers first",
                    prospects, score, row_numbers, kid_at, teen_at)
    print_shortlist("Family campaign | Contact these households with kids or teens first",
                    families, score, row_numbers, kid_at, teen_at)


if __name__ == "__main__":
    main()
