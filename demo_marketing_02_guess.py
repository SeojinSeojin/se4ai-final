from lib import read_csv, col, mean, vectors, split, neighbors

header, rows = read_csv('data/Marketing_Analytics.csv')

def will_respond(header, rows):
    names = [name for name in header if name not in ('RESPONSE+', 'Z_COSTCONTACT', 'Z_REVENUE')]
    X = vectors(header, rows, names)
    y = col(header, rows, 'RESPONSE+')
    train, test = split(len(rows))

    nb = {}
    prob = {}
    tp = fp = fn = tn = 0
    for t in test:
        nb[t] = neighbors(X, t, train, 5)
        prob[t] = mean(y[j] for j in nb[t])
        call = prob[t] >= 0.3
        if call and y[t] == 1: tp += 1
        elif call: fp += 1
        elif y[t] == 1: fn += 1
        else: tn += 1

    hit = tp / (tp + fp)
    random_hit = (tp + fn) / len(test)
    acc = (tp + tn) / len(test)

    print(f"Question 1: will a customer say yes to the next campaign? ({len(train)} customers to learn from, {len(test)} kept aside to test on)")
    print(f"- I'd tell you to call {tp + fp} of the {len(test)}. {tp} of them did say yes, so our calls hit {hit:.0%} of the time.")
    print(f"- Calling people at random hits {random_hit:.0%} of the time, so we are {hit/random_hit:.1f}x better.")
    print(f"- We find {tp} of the {tp + fn} customers who would have said yes (recall {tp/(tp+fn):.2f}).")
    print(f"- Overall we are right {acc:.1%} of the time, but a lazy 'nobody ever says yes' is right {(tn + fp)/len(test):.1%} -- accuracy is the wrong yardstick here, the hit rate is what pays for the phone calls.")
    print(f"will_respond = kNN k=5 over the 36 known columns (all but RESPONSE+, Z_COSTCONTACT, Z_REVENUE), say yes when 30% of the 5 look-alikes responded (0.3, not 0.5: only 15% of customers respond at all)")

    t = test[0]
    print(f"\nExample, customer #{t}: of their 5 most similar customers, {sum(y[j] for j in nb[t]):.0f} said yes -> {prob[t]:.0%}.")
    print(f"Advice: {'call them' if prob[t] >= 0.3 else "don't spend the money on a call"}. That customer actually {'said yes' if y[t] == 1 else 'said no'}.")

def purchases(header, rows):
    names = ['INCOME', 'KIDHOME', 'TEENHOME', 'AGE']
    names += [name for name in header if name.startswith('MARITAL_') or name.startswith('EDUCATION_')]
    X = vectors(header, rows, names)
    train, test = split(len(rows))
    targets = ['NUMSTOREPURCHASES+', 'NUMWEBPURCHASES+', 'NUMCATALOGPURCHASES+']
    CHANNEL = {'NUMSTOREPURCHASES+': 'in store', 'NUMWEBPURCHASES+': 'online', 'NUMCATALOGPURCHASES+': 'by catalog'}

    example = test[0]
    guess = {}
    actual = {}

    print(f"\nQuestion 2: how often will a new sign-up shop with us? ({len(names)} columns known at sign-up, 10 neighbours)")
    for name in targets:
        yy = col(header, rows, name)
        flat = mean(yy[j] for j in train)
        knn_err = 0
        flat_err = 0
        pred = {}
        for t in test:
            pred[t] = mean(yy[j] for j in neighbors(X, t, train, 10))
            knn_err += abs(pred[t] - yy[t])
            flat_err += abs(flat - yy[t])
        knn_err /= len(test)
        flat_err /= len(test)
        guess[name] = pred[example]
        actual[name] = yy[example]
        print(f"- {CHANNEL[name]:10s} we are off by {knn_err:.2f} purchases on average; guessing the average customer ({flat:.1f}) is off by {flat_err:.2f}, so we cut the error by {1 - knn_err/flat_err:.0%}.")

    print(f"purchases = kNN k=10 averaging the neighbours' {targets[0]} / {targets[1]} / {targets[2]}, from INCOME, KIDHOME, TEENHOME, AGE + the 10 marital and education flags; no MNT*, NUM*, RECENCY or CUSTOMER_DAYS+, a new sign-up has none of those yet")

    print(f"\nExample, a new sign-up like #{example}: we expect {guess['NUMSTOREPURCHASES+']:.1f} store, {guess['NUMWEBPURCHASES+']:.1f} online and {guess['NUMCATALOGPURCHASES+']:.1f} catalog purchases.")
    print(f"That customer actually made {actual['NUMSTOREPURCHASES+']:.0f} store, {actual['NUMWEBPURCHASES+']:.0f} online and {actual['NUMCATALOGPURCHASES+']:.0f} catalog purchases.")


will_respond(header, rows)
purchases(header, rows)
