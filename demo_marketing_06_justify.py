"""Explain example outreach decisions using similar customers' recorded results."""

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import NEIGHBORS, RESPONSE, SIGNUP_FIELDS, similar_customers
from demo_marketing_04_flow import CHECK_SIZE, TARGETS, outcomes


def main():
    records = list(load_customers())
    candidates = records[:CHECK_SIZE]
    history = [
        row for _, row in records[CHECK_SIZE:]
        if row[RESPONSE] in (0, 1) and all(row[name] is not None for name in TARGETS)
    ]
    if len(history) < NEIGHBORS:
        print("There are too few complete customer records to recommend paid outreach.")
        return

    lines = {id(row): line for line, row in records}
    response, orders, tenure = outcomes(history)
    minimums = (1.5 * response, orders, tenure)
    labels = ("said yes to the campaign", "recorded purchases", "days as a customer")
    formats = (".1%", ".1f", ",.0f")
    headings = ("Save the contact budget", "Recommend contacting")
    examples = {}

    print(f"Outreach examples from the first {len(candidates)} customer records.")
    print("We compare customers by age, income, and how many children and teenagers "
          "live at home. The rest of the file supplies the comparison history.")
    print("For paid outreach, similar customers need to have said yes at least "
          "1.5 times as often as the comparison group, and averaged at least as "
          "many purchases and days as customers.")

    for line, customer in candidates:
        neighbors = similar_customers(customer, history, SIGNUP_FIELDS, TARGETS)
        if len(neighbors) < NEIGHBORS:
            continue
        results = outcomes(neighbors)
        contact = all(actual >= minimum for actual, minimum in zip(results, minimums))
        examples.setdefault(contact, (line, neighbors, results))
        if len(examples) == 2:
            break

    for contact, heading in enumerate(headings):
        print(f"\n{heading}")
        if contact not in examples:
            print("No example with enough comparable records met this decision in this sample.")
            continue
        line, neighbors, results = examples[contact]
        yes = sum(row[RESPONSE] == 1 for row in neighbors)
        print(f"Customer on CSV line {line}. {yes} of {len(neighbors)} similar "
              "customers said yes to the campaign.")
        for label, fmt, actual, minimum in zip(labels, formats, results, minimums):
            if contact or actual < minimum:
                print(f"  {actual:{fmt}} {label} (outreach minimum {minimum:{fmt}}).")

        if contact:
            print("  Similar customers and their recorded campaign responses:")
            for row in neighbors:
                answer = "Yes" if row[RESPONSE] == 1 else "No"
                print(f"    CSV line {lines[id(row)]:,} — {answer}")

    print("\nRecorded days as a customer give a rough guide to staying. "
          "These examples use past outcomes to guide a future contact decision.")


if __name__ == "__main__":
    main()
