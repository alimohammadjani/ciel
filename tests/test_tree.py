"""آزمون درخت اندیس مفهوم‌ها (ciel/tree.py) و دنیای سلسله‌مراتبی."""
import json

import numpy as np

from ciel.tree import ConceptTree
from sim.hierarchical_world import HierarchicalWorld


def _means(n_groups=40, per=6, dim=32, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 3.0, (n_groups, dim))
    M = np.repeat(centers, per, axis=0) + rng.normal(0, 0.6, (n_groups * per, dim))
    return {i: M[i] for i in range(len(M))}


def test_every_concept_is_in_exactly_one_bucket_and_depth_grows():
    small, big = ConceptTree(), ConceptTree()
    small.rebuild(_means(1, 8))
    big.rebuild(_means())
    assert small.depth() == 1 and big.depth() >= 3             # مفهوم کم = یک سطل؛ مفهوم زیاد = چند سطح
    assert len(big) == 240 and sorted(big._where) == list(range(240))
    ids, _ = ConceptTree(beam=None).candidates(np.zeros(32))
    assert ids == []                                           # درخت خالی


def test_infinite_beam_returns_every_concept_in_ascending_order():
    t = ConceptTree(beam=None)
    m = _means()
    t.rebuild(m)
    ids, _ = t.candidates(m[17])
    assert ids == sorted(m)


def test_beam_search_finds_the_true_nearest_and_is_cheaper_than_flat():
    t, m = ConceptTree(beam=3), _means()
    t.rebuild(m)
    X = np.stack([m[i] for i in sorted(m)])
    rng = np.random.default_rng(1)
    hits, costs = 0, []
    for _ in range(300):
        q = X[rng.integers(len(X))] + rng.normal(0, 0.3, X.shape[1])
        true = int(((X - q) ** 2).sum(axis=1).argmin())
        ids, cost = t.candidates(q)
        hits += true in ids
        costs.append(cost + len(ids))                          # فاصله‌ی مرکزها + فاصله‌ی دقیق
    assert hits / 300 >= 0.95
    assert np.mean(costs) < 0.3 * len(X)                       # کمتر از ۳۰٪ هزینه‌ی جستجوی کامل


def test_insert_and_remove_between_rebuilds():
    t, m = ConceptTree(beam=None), _means()
    t.rebuild(m)
    q = m[5] + 0.01
    t.insert(1000, q)
    assert 1000 in t.candidates(q)[0]
    t.remove(1000)
    t.remove(7)
    ids = t.candidates(q)[0]
    assert 1000 not in ids and 7 not in ids and len(t) == 239
    t2 = ConceptTree()                                         # درخت خالی با insert شروع می‌شه
    t2.insert(3, np.ones(4))
    assert t2.candidates(np.ones(4))[0] == [3]


def test_identical_points_do_not_break_the_build():
    t = ConceptTree(branch=4, leaf_max=3)
    t.rebuild({i: np.zeros(5) for i in range(30)})
    assert len(t) == 30 and t.depth() >= 2


def test_state_roundtrip_and_same_search_results():
    t, m = ConceptTree(beam=2), _means()
    t.rebuild(m)
    t.insert(999, m[3] + 0.1)
    t2 = ConceptTree.from_state(json.loads(json.dumps(t.to_state())))
    assert t2.to_state() == t.to_state()
    q = m[40] + 0.2
    assert t2.candidates(q) == t.candidates(q)


def test_hierarchical_world_siblings_are_closer_than_strangers():
    w = HierarchicalWorld(10, 3, 32, seed=2)
    assert w.n_categories == 30 and w.classes_in_group(4) == [12, 13, 14]
    d = lambda a, b: float(np.linalg.norm(w.protos[a] - w.protos[b]))      # noqa: E731
    sib = np.mean([d(12, 13), d(12, 14), d(13, 14)])
    stranger = np.mean([d(12, c) for c in range(30) if w.group_of[c] != 4])
    assert sib < 0.6 * stranger
    x, c = w.sample(13)
    assert x.shape == (32,) and c == 13 and w.outcome(13, 0).shape == (w.out_dim,)
