"""Explain example contact decisions using similar customers' records."""

from heapq import nsmallest
from random import Random
from statistics import mean, median

import ezr
from demo_marketing_01_remember import customer_table
from demo_marketing_04_flow import MIN_RESPONSE


def describe(row):
    line, recency, wine, spending, visits = row[:5]
    return (f"CSV line {line}, last purchase {recency} days ago, wine spend {wine:,}, "
            f"total spend {spending:,}, {visits} website visits per month")


def main():
    source = customer_table()
    purchases, tenure, response = (col.at for col in source.y)
    rows = [row for row in source.rows if "?" not in row[1:response + 1]]
    Random(42).shuffle(rows)
    examples, history = rows[:100], rows[100:]
    reference = ezr.clone(source, history)
    targets = (
        (response, MIN_RESPONSE, "response", ".0%"),
        (purchases, median(row[purchases] for row in history), "purchases", ".1f"),
        (tenure, median(row[tenure] for row in history), "days as a customer", ",.0f"),
    )

    print("Who should get a call or mailing?")
    print(f"  Contact customers when at least {MIN_RESPONSE:.0%} of their 25 closest matches "
          f"responded and those matches averaged at least {targets[1][1]:g} purchases "
          f"and {targets[2][1]:,.0f} days as customers.")
    print("  The response target is a budget assumption. The purchase and tenure targets "
          "are the middle values in the comparison records.")
    print("  Matches use purchase recency, wine spending, total spending and website visits. "
          "CSV line numbers identify records in the file.")

    shown = set()
    for row in examples:
        matches = nsmallest(25, history, key=lambda other: ezr.xdist(reference, row, other))
        results = [(mean(other[at] for other in matches), floor, label, spec)
                   for at, floor, label, spec in targets]
        missed = [f"{value:{spec}} {label} on average (target {floor:{spec}})"
                  for value, floor, label, spec in results if value < floor]
        contact = not missed
        if contact in shown:
            continue
        shown.add(contact)
        print(f"\n{'Contact' if contact else 'Skip for this campaign'} — {describe(row)}.")
        if missed:
            print("  Similar customers fell short: " + ", and ".join(missed) + ".")
        else:
            yes = sum(other[response] == 1 for other in matches)
            print(f"  {yes} of {len(matches)} similar customers responded ({results[0][0]:.0%}). "
                  f"They averaged {results[1][0]:.1f} purchases and "
                  f"{results[2][0]:,.0f} days as customers.")
            print("  Here are the five closest matches and their recorded campaign responses.")
            for other in matches[:5]:
                answer = "Yes" if other[response] == 1 else "No"
                print(f"    {describe(other)}. Responded? {answer}.")
        if len(shown) == 2:
            break

    print("\nThese examples use past campaign responses and recorded tenure. "
          "They cannot estimate the extra sales or retention a new call or mailing would generate.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
