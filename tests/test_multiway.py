"""آزمون تقسیم چندتایی و محافظ مفهوم درهم (مرحله‌ی ۹). بخش اول بدون پایتورچ اجرا می‌شه."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from ciel.memory.concepts import ConceptMemory
from ciel.split import find_multiway_split

NA, OD, D = 4, 4, 8      # کارهای ۰ تا ۲ قابل‌پیش‌بینی، کار ۳ نویز خالص


def _mixture(C, n, rng, sep=3.0, sd=0.5, noise=0.1):
    cent = rng.normal(0, sep, (C, D))
    proto = rng.normal(0, 1, (C, NA, OD))
    y = rng.integers(C, size=n)
    Z = cent[y] + rng.normal(0, sd, (n, D))
    A = rng.integers(NA, size=n)
    Y = proto[y, A] + rng.normal(0, noise, (n, OD))
    noisy = A == NA - 1
    Y[noisy] = rng.normal(0, 1, (int(noisy.sum()), OD))
    return Z, A, Y, y


def _purity(labels, y):
    return sum(Counter(y[labels == k].tolist()).most_common(1)[0][1] for k in set(labels.tolist())) / len(y)


def test_multiway_splits_many_classes_hidden_in_one_concept():
    rng = np.random.default_rng(0)
    Z, A, Y, y = _mixture(6, 400, rng)
    r = find_multiway_split(Z, A, Y, NA, rng)
    assert r is not None and r["k"] >= 5 and r["gain"] > 0.3
    assert _purity(r["labels"], y) > 0.9
    assert np.mean(r["classify"](Z) == r["labels"]) > 0.9


def test_multiway_leaves_a_pure_concept_alone():
    rng = np.random.default_rng(1)
    Z, A, Y, _ = _mixture(1, 400, rng)
    assert find_multiway_split(Z, A, Y, NA, rng) is None


def test_multiway_ignores_pure_noise_outcomes():
    rng = np.random.default_rng(2)
    Z = rng.normal(0, 1, (400, D))
    A = rng.integers(NA, size=400)
    Y = rng.normal(0, 1, (400, OD))          # نتیجه هیچ ربطی به شکل نداره
    assert find_multiway_split(Z, A, Y, NA, rng) is None


def _feed(cm, cid, n, rng, protos, noise=0.1):
    """n نتیجه برای مفهوم cid؛ هر بار نتیجه از یکی از جدول‌های protos (چند جدول = مفهوم درهم)."""
    for _ in range(n):
        a = int(rng.integers(NA))
        if a == NA - 1:
            y = rng.normal(0, 1, OD)
        else:
            y = protos[int(rng.integers(len(protos)))][a] + rng.normal(0, noise, OD)
        cm.update_outcome(cid, a, y)


def test_mixed_concepts_flags_only_the_confused_one():
    rng = np.random.default_rng(3)
    cm = ConceptMemory(D)
    cm.enable_outcomes(NA, OD)
    ids = []
    for _ in range(3):
        ids.append(cm.create_from(rng.normal(0, 1, (300, D))))
    tables = [rng.normal(0, 1, (NA, OD)) for _ in range(6)]
    _feed(cm, ids[0], 300, rng, [tables[0]])       # خالص
    _feed(cm, ids[1], 300, rng, [tables[1]])       # خالص
    _feed(cm, ids[2], 300, rng, tables[2:])        # چهار دسته‌ی قاطی
    assert cm.mixed_concepts(8.0) == {ids[2]}
    assert cm.mixed_concepts(8.0, min_members=1000) == set()    # مفهوم کم‌عضو قضاوت نمی‌شه


# ---------------- بخش مغز (نیاز به پایتورچ) ----------------
def _brain(rng, C=5):
    pytest.importorskip("torch")
    from ciel.analyzer import FastAnalyzer
    from ciel.brain import Brain
    from ciel.memory.episodic import EpisodicMemory
    from ciel.memory.working import WorkingMemory
    cfg = dict(split_multiway=True, split_min_n=60, split_max_per_sleep=4, split_passes=2,
               mixed_guard_ratio=8.0, mixed_refresh=10 ** 9, familiar_threshold=1.3, novel_threshold=2.2,
               cost_familiar=1.0, cost_partial=5.0, cost_novel=20.0)
    b = object.__new__(Brain)
    b.cfg, b.t, b.split_checked, b.splits, b.multiway, b.pruned, b.mixed = cfg, 1, {}, 0, 0, 0, set()
    b.concepts = ConceptMemory(D, init_spread=1.0)
    b.concepts.enable_outcomes(NA, OD)
    b.episodic = EpisodicMemory(600, D, D)
    b.episodic.enable_experience(OD, 2)
    b.working = WorkingMemory(8)
    b.analyzer = FastAnalyzer(b.concepts, cfg)
    b.encoder = SimpleNamespace(encode=lambda x: np.asarray(x, dtype=np.float64))
    b.pending, b.last, b.total_cost = [], (-1, -1), 0.0
    Z, A, Y, y = _mixture(C, 400, rng)
    cid = b.concepts.create_from(Z, A, Y)
    for i in range(len(Z)):
        s = b.episodic.add(Z[i], Z[i], i, cid, 1.0)
        b.episodic.annotate(s, i, int(A[i]), Y[i], np.zeros(2), 1.0)
    return b, cid, y


def test_brain_breaks_a_mixed_concept_into_pieces():
    rng = np.random.default_rng(4)
    b, cid, y = _brain(rng)
    assert b.split_concepts(rng) >= 1
    assert len(b.concepts) >= 4 and cid not in b.concepts.concepts and b.multiway >= 1
    lab = b.episodic.concept[b.episodic.used]
    assert set(lab.tolist()) <= set(b.concepts.concepts)
    assert _purity(lab, y) > 0.85


def test_brain_guard_keeps_a_mixed_concept_from_taking_new_members():
    rng = np.random.default_rng(5)
    b, cid, _ = _brain(rng)
    z = b.concepts.concepts[cid].mean.copy()
    probe = b.analyzer.analyze(z)
    assert probe.mode == "familiar"
    b.mixed = {cid}
    n0 = b.concepts.concepts[cid].n
    assert b.perceive(z).mode == "partial"
    assert b.concepts.concepts[cid].n == n0 and len(b.pending) == 1


def test_concept10_floor_still_flags_when_most_concepts_are_mixed():
    """کف قدیمی (چارک همه‌ی جفت‌ها) وقتی بیشتر مفهوم‌ها درهمن بالا می‌ره و هیچ‌کس رو نمی‌شناسه؛ کف «مفهوم‌ها» نه."""
    rng = np.random.default_rng(3)
    cm = ConceptMemory(D)
    cm.enable_outcomes(NA, OD)
    ids = [cm.create_from(rng.normal(0, 1, (300, D))) for _ in range(5)]
    tables = [rng.normal(0, 1, (NA, OD)) for _ in range(30)]
    _feed(cm, ids[0], 300, rng, [tables[0]])                       # یکی خالص
    for k in range(1, 5):
        _feed(cm, ids[k], 300, rng, tables[5 * k:5 * k + 4])        # چهار تا درهم
    assert cm.mixed_concepts(8.0) == set()                          # روش قدیمی: هیچ‌کدوم
    assert cm.mixed_concepts(8.0, floor_mode="concept10") == set(ids[1:])
    assert ids[0] not in cm.mixed_concepts(8.0, floor_mode="concept10")
