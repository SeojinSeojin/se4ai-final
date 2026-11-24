from collections import Counter

from lib import col, make_group, mean, read_csv, telco_sym_cols

header, rows = read_csv('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')


def common_churn_fiber(header, rows):
    internet_service, churn = col(
        header, rows, 'internetService'), col(
        header, rows, 'churn')
    fiber = [i for i, s in enumerate(internet_service) if s == 'Fiber_optic']

    fiber_churn = [i for i in fiber if churn[i] == 'Yes']
    fiber_not_churn = [i for i in fiber if churn[i] == 'No']
    target_cols = [c for c in telco_sym_cols(header) if c != 'internetService']

    res = []
    for tc in target_cols:
        values = col(header, rows, tc)
        churn_cnt = Counter(values[i] for i in fiber_churn)
        not_churn_cnt = Counter(values[i] for i in fiber_not_churn)
        for v in churn_cnt.keys():
            res.append(
                (tc,
                 v,
                 churn_cnt[v] /
                    len(fiber_churn),
                    not_churn_cnt[v] /
                    len(fiber_not_churn)))

    res.sort(key=lambda x: x[2] - x[3], reverse=True)
    print(f"\nCommon churn factors for customers with Fiber optic internet service:")
    for r in res[:10]:
        print(f"{r[0]}_{r[1]}: Churned: {r[2]:.0%} /  Not churned: {r[3]:.0%}")


def payment_method_effect(header, rows):
    print("How does payment method affect churn?")
    churn, payment = col(
        header, rows, 'churn'), col(
        header, rows, 'paymentMethod')

    echeck_all = [i for i, p in enumerate(payment) if p == 'Electronic_check']
    not_echeck_all = [i for i, p in enumerate(
        payment) if p != 'Electronic_check']
    echeck_churn_rate = mean(churn[i] == 'Yes' for i in echeck_all)
    not_echeck_churn_rate = mean(churn[i] == 'Yes' for i in not_echeck_all)
    print(
        f"\nChurn rate using Electronic check: {echeck_churn_rate:.2%}, Other payment methods:: {not_echeck_churn_rate:.2%}")

    groups = make_group(
        header, rows, [
            c for c in telco_sym_cols(header) if c != 'paymentMethod'], 2)
    res = []
    for h, group in groups.items():
        echeck = [i for i in group if payment[i] == 'Electronic_check']
        not_echeck = [i for i in group if payment[i] != 'Electronic_check']
        if len(echeck) < 30 or len(not_echeck) < 30:
            continue
        res.append(
            (h, mean(
                churn[i] == 'Yes' for i in echeck), mean(
                churn[i] == 'Yes' for i in not_echeck)))

    res.sort(key=lambda x: x[1] - x[2], reverse=True)
    for h, echeck_rate, not_echeck_rate in res[:5]:
        print(
            f"{h}: Electronic_check: {echeck_rate:.2%}, Other payment methods: {not_echeck_rate:.2%}")
    echeck_higher_count = sum(1 for r in res if r[1] > r[2])
    print(
        f"\nElectronic_check has a higher churn rate in {echeck_higher_count} out of {len(res)} groups.")


common_churn_fiber(header, rows)
payment_method_effect(header, rows)
