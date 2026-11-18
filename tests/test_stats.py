import random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "harness"))
from stats import same, ranks, cliffs, ks


def test_same_on_identical_samples():
    xs = [random.gauss(10, 1) for _ in range(50)]
    assert same(xs, list(xs))


def test_different_samples_are_not_same():
    random.seed(1)
    xs = [random.gauss(10, 1) for _ in range(30)]
    ys = [random.gauss(20, 1) for _ in range(30)]
    assert not same(xs, ys)


def test_cliffs_and_ks_bounds():
    assert cliffs([1, 2, 3], [4, 5, 6]) == 1
    assert ks([1, 2, 3], [1, 2, 3]) == 0


def test_ranks_groups_ties():
    random.seed(2)
    d = {"a": [random.gauss(5, 1) for _ in range(30)],
         "b": [random.gauss(5, 1) for _ in range(30)],
         "c": [random.gauss(50, 1) for _ in range(30)]}
    r = ranks(d)
    assert r["ranks"]["c"] > r["ranks"]["a"]
    assert set(r["winners"]) >= {"a"} or set(r["winners"]) >= {"b"}
