"""Describe the customers behind two marketing outcomes."""

from pathlib import Path

import ezr
from demo_marketing_02_guess import CHANNELS, HISTORY, SIGNUP


PROFILE = {
    **dict(zip(SIGNUP, ("Income", "Children at home", "Teenagers at home", "Age"))),
    **dict(zip(HISTORY[:3], ("Days since last purchase", "Total spending",
                            "Days as a customer"))),
}
VISITS = "NUMWEBVISITSMONTH+"
FREQUENT = 7
FEW_ONLINE = 2
FEW_OVERALL = 6


def show_means(columns, first, second, labels, strongest=None):
    comparisons = []
    for name, label in labels.items():
        at = columns[name]
        left, right = (ezr.adds(row[at] for row in group)
                       for group in (first, second))
        if min(left.n, right.n) < 2:
            continue
        spread = ezr.div(ezr.adds(row[at] for row in first + second))
        gap = abs(left.mu - right.mu) / spread if spread else 0
        comparisons.append((gap, label, left, right))

    if strongest is not None:
        comparisons.sort(key=lambda item: item[0], reverse=True)
    for _, label, left, right in comparisons[:strongest]:
        print(f"- {label} averaged {left.mu:,.1f} vs {right.mu:,.1f}.")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    columns = {name: at for at, name in enumerate(next(source))}
    rows = list(source)

    response = columns["RESPONSE+"]
    ignored, replied = ([row for row in rows if row[response] == value]
                        for value in (0, 1))
    print("What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored):,} had no recorded yes and {len(replied):,} said yes.")
    print("Among the customer traits we compared, these had the largest gaps "
          "relative to how much each trait varies. Nonresponders come first.")
    show_means(columns, ignored, replied, PROFILE, strongest=4)

    store, online, catalog = (columns[name] for name in HISTORY[3:])
    visits = columns[VISITS]
    frequent = [row for row in rows if "?" not in (row[visits], row[online])
                and row[visits] >= FREQUENT]
    few, more = ([row for row in frequent if (row[online] <= FEW_ONLINE) == low]
                 for low in (True, False))

    print("\nWhy do some customers visit the website a lot but hardly ever buy?")
    print(f"Among customers with at least {FREQUENT} website visits in the recorded "
          f"month, {len(few):,} made {FEW_ONLINE} or fewer recorded online purchases "
          f"and {len(more):,} made more. The low-online group comes first below.")
    show_means(columns, few, more,
               {name: f"Purchases {channel}" for name, channel in zip(HISTORY[3:], CHANNELS)})
    complete = [(row[store], row[online], row[catalog]) for row in few
                if "?" not in (row[store], row[catalog])]
    if complete:
        low_total = sum(sum(counts) <= FEW_OVERALL for counts in complete)
        print(f"{low_total:,} of {len(complete):,} low-online buyers with all "
              f"three channel counts made {FEW_OVERALL} or fewer purchases overall.")
    print("These visitors also averaged fewer store and catalog purchases. "
          "Here are the biggest differences in their household profiles.")
    show_means(columns, few, more, {name: PROFILE[name] for name in SIGNUP},
               strongest=2)
    print("The records show who tends to buy less across channels. They cannot "
          "tell us what brought those customers to the site or why they left "
          "without buying.")


if __name__ == "__main__":
    main()
