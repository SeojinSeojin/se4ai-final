"""Summarize observed churn and flag low-priority promotion segments."""

from collections import defaultdict
from itertools import chain
from math import ceil
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / 'data' / 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
MIN_SEGMENT_SIZE = 50
LOW_CHURN_RATE = 0.05


def churn_rate(outcomes):
    return outcomes.has.get('Yes', 0) / outcomes.n


def describe(outcomes):
    return f'{outcomes.has.get("Yes", 0):,}/{outcomes.n:,} left ({churn_rate(outcomes):.1%})'


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    # Treat the customer identifier as an ignored column for this analysis.
    header[header.index('customerID')] = 'customerIDX'
    table = ezr.Tbl(chain([header], source))
    lines, contract, internet, monthly, churn = map(
        header.index, ('multipleLines', 'contract', 'internetService', 'MonthlyCharges-', 'churn')
    )
    known_churn = [row for row in table.rows if row[churn] in ('Yes', 'No')]
    by_lines = defaultdict(ezr.Sym)
    by_contract = defaultdict(lambda: defaultdict(ezr.Sym))
    for row in known_churn:
        if row[lines] in ('Yes', 'No', 'No_phone_service'):
            ezr.add(by_lines[row[lines]], row[churn])
            if row[contract] != '?':
                ezr.add(by_contract[row[contract]][row[lines]], row[churn])

    print('1. Are customers with extra phone lines less likely to switch?')
    if by_lines['Yes'].n and by_lines['No'].n:
        difference = churn_rate(by_lines['Yes']) - churn_rate(by_lines['No'])
        if difference:
            direction = 'higher' if difference > 0 else 'lower'
            answer = 'No' if difference > 0 else 'Yes'
            print(f'{answer}, overall churn was {abs(difference) * 100:.1f} percentage points '
                  f'{direction} for customers with multiple lines.')
        else:
            print('The overall churn rates were the same.')
    else:
        print('There are too few known outcomes to compare both phone-line groups.')

    for key, label in [('Yes', 'Multiple lines'), ('No', 'One line'),
                       ('No_phone_service', 'No phone service')]:
        if by_lines[key].n:
            print(f'  {label}: {describe(by_lines[key])}')
    print('  By contract type (multiple lines compared with one line):')
    for name, groups in sorted(by_contract.items()):
        if groups['Yes'].n and groups['No'].n:
            print(f'    {name.replace("_", " ")}: {describe(groups["Yes"])} vs. '
                  f'{describe(groups["No"])}')
    print('The data records churn, and the comparison cannot establish what causes it.')

    print('\n2. Which low-paying customers are lowest priority for promotions?')
    bills = sorted(row[monthly] for row in table.rows if row[monthly] != '?')
    if not bills:
        print('There are no known monthly bills to compare.')
        return
    cutoff = bills[ceil(len(bills) / 4) - 1]
    print(f'Low-paying means a monthly bill of ${cutoff:.2f} or less '
          '(the bottom quarter, including ties).')
    segments = defaultdict(ezr.Sym)
    for row in known_churn:
        if row[monthly] != '?' and row[monthly] <= cutoff and '?' not in (row[contract], row[internet]):
            ezr.add(segments[row[contract], row[internet]], row[churn])

    eligible = [(key, group) for key, group in segments.items()
                if group.n >= MIN_SEGMENT_SIZE and churn_rate(group) <= LOW_CHURN_RATE]
    print(f'Among those customers, the following contract and internet-service groups '
          f'had at least {MIN_SEGMENT_SIZE} known outcomes and churn of {LOW_CHURN_RATE:.0%} or less:')
    for (term, service), group in sorted(eligible, key=lambda item: (churn_rate(item[1]), -item[1].n, item[0])):
        service_label = 'no internet service' if service == 'No' else f'{service.replace("_", " ")} internet'
        print(f'  {term.replace("_", " ").capitalize()} contract, {service_label}: {describe(group)}')
    if eligible:
        print('The first group is the lowest priority for retention promotions.')
    else:
        print('  No group met both thresholds.')


if __name__ == '__main__':
    main()
