from lib import (col, make_group, mean, neighbors, norm, percentile, read_csv,
                 split, telco_sym_cols, vectors)

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def pay_most_most_at_risk(header, rows):
    groups = make_group(header, rows, telco_sym_cols(header), 2)
    monthly_charges = col(header, rows, 'MonthlyCharges-')
    churn = col(header, rows, 'churn')
    res = [
        (k,
         mean(
             monthly_charges[i] for i in idxs),
            mean(
             churn[i] == 'Yes' for i in idxs)) for k,
        idxs in groups.items() if len(idxs) >= 100]
    norm_means = norm([r[1] for r in res])
    res = [(k, bill, rate, nb) for (k, bill, rate), nb in zip(res, norm_means)]
    res.sort(key=lambda x: x[3] + x[2], reverse=True)
    print(
        f"\nCustomer groups with high churn rate and high monthly bills:")
    for i in range(min(len(res), 10)):
        print(
            f"{res[i][0]}: avg bill ${res[i][1]:.2f}, churn rate {res[i][2]:.2%}")


def guess_leave_next_year(header, rows):
    names = ['SeniorCitizen', 'MonthlyCharges-', 'TotalCharges-']
    X = vectors(header, rows, names)
    y = [1 if c == 'Yes' else 0 for c in col(header, rows, 'churn')]
    train, test = split(len(rows))

    nb, prob = {}, {}
    tp = fp = fn = tn = 0
    for t in test:
        nb[t] = neighbors(X, t, train, 15)
        prob[t] = mean(y[j] for j in nb[t])
        call = prob[t] >= 0.5
        if call and y[t] == 1:
            tp += 1
        elif call:
            fp += 1
        elif y[t] == 1:
            fn += 1
        else:
            tn += 1

    hit = tp / (tp + fp)
    random_hit = (tp + fn) / len(test)

    print(
        f"Will this customer leave next year? ({len(train)} customers to learn from, {len(test)} kept aside to test on)")
    print(f"- I'd flag {tp + fp} of the {len(test)} as likely to leave. {tp} of them actually left, so our flagging hit {hit:.0%} of the time.")
    print(
        f"- Picking customers at random finds a leaver {random_hit:.0%} of the time, so we are {hit/random_hit:.1f}x better.")
    print(
        f"- We find {tp} of the {tp + fn} customers who actually left (recall {tp/(tp+fn):.2f}).")

    test.sort(key=lambda t: prob[t])
    examples = [test[0], test[len(test) // 2], test[-1]]
    for t in examples:
        print(
            f"customer #{t}: of their 15 most similar customers, {sum(y[j] for j in nb[t]):.0f} would leave -> {prob[t]:.0%}.")


pay_most_most_at_risk(header, rows)
guess_leave_next_year(header, rows)
