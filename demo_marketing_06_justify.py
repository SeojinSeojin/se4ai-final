"""Explain outreach decisions using recorded outcomes from similar customers."""

from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import SIGNUP, nearest
from demo_marketing_04_flow import OUTCOMES


MEASURES = (
    ("campaign response", ".1%"),
    ("purchases across web, catalog and store", ".1f"),
    ("days as a customer", ",.0f"),
)


def summarize(response, online, catalog, store, days):
    return response, online + catalog + store, days


def profile(row, columns):
    age, income, children, teens = (row[columns[name]] for name in SIGNUP)
    income = "unknown" if income == "?" else f"{income:,}"
    return f"age {age}, income {income}, young children {children}, teens {teens}"


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    columns = {name: at for at, name in enumerate(names)}
    unique = {}
    for line, row in enumerate(source, start=2):
        unique.setdefault(tuple(row), (line, row))
    records = list(unique.values())
    Random(42).shuffle(records)
    examples = records[:50]
    targets = [columns[name] for name in OUTCOMES]
    history = [(line, row) for line, row in records[50:]
               if all(row[at] != "?" for at in targets)]
    history_rows = [row for _, row in history]
    benchmarks = summarize(*(mean(row[at] for row in history_rows) for at in targets))

    print("Who should Sam contact with a limited mail and phone budget?")
    print("  Contact when similar customers meet all three historical averages:")
    for (label, fmt), cutoff in zip(MEASURES, benchmarks):
        print(f"    {format(cutoff, fmt)} {label}")
    print("  Customers are matched by age, income and household counts where known.")
    print("  Exact duplicate records count once. The examples are held out of the history.")
    print("  CSV lines identify records.")
    print("  Past responses and recorded tenure are guides for outreach.")

    decisions = {False: [], True: []}
    for line, customer in examples:
        training, neighbors = nearest(names, history_rows, customer, SIGNUP, OUTCOMES)
        averages = ezr.mids(ezr.clone(training, neighbors))
        results = summarize(*(averages[col.at] for col in training.y))
        misses = [(label, fmt, result, cutoff)
                  for (label, fmt), result, cutoff in zip(MEASURES, results, benchmarks)
                  if result < cutoff]
        group = decisions[not misses]
        if len(group) < 2:
            group.append((line, customer, neighbors, results, misses))
        if all(len(group) == 2 for group in decisions.values()):
            break

    print("\nWhy hold off on contacting these customers?")
    for line, _, neighbors, _, misses in decisions[False]:
        print(f"  CSV line {line}: Save the contact budget. Among {len(neighbors)} similar customers:")
        for label, fmt, result, cutoff in misses:
            print(f"    {label.capitalize()} averaged {format(result, fmt)}, "
                  f"below our {format(cutoff, fmt)} benchmark.")

    print("\nWho should we contact, and how did similar customers respond?")
    for line, customer, neighbors, results, _ in decisions[True]:
        print(f"  CSV line {line}: Contact. {profile(customer, columns)}.")
        replies = sum(history[row[-1]][1][targets[0]] == 1 for row in neighbors)
        print(f"    {replies} of {len(neighbors)} similar customers responded ({results[0]:.1%}).")
        print(f"    They averaged {results[1]:.1f} purchases and {results[2]:,.0f} days as customers.")
        print("    Closest matches and their recorded campaign responses:")
        for neighbor in neighbors[:5]:
            past_line, past = history[neighbor[-1]]
            response = "Responded" if past[targets[0]] == 1 else "No response"
            print(f"      CSV line {past_line}: {profile(past, columns)}. {response}.")


if __name__ == "__main__":
    main()
