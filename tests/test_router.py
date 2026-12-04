"""آزمون مسیریاب (مرحله‌ی ۱۰). Router فقط numpy می‌خواد؛ بخش Brain نیاز به پایتورچ داره."""
from types import SimpleNamespace

import numpy as np
import pytest

from ciel.router import Router


def _data(rng, C=4, n=120, d=20, sep=1.5):
    cent = rng.normal(0, sep, (C, d))
    y = rng.integers(C, size=C * n)
    return cent[y] + rng.normal(0, 1.0, (len(y), d)), y


def test_router_learns_classes_from_raw_input():
    rng = np.random.default_rng(0)
    X, y = _data(rng)
    ids = np.array([10, 20, 30, 40])
    r = Router()
    assert r.fit(X, ids[y], rng) and r.val_acc > 0.85 and r.usable(0.6)
    Xt, yt = _data(np.random.default_rng(0))             # همون مرکزها، نمونه‌ی تازه
    pred, p = r.predict(Xt)
    assert np.mean(pred == ids[yt]) > 0.85 and (p > 0).all() and (p <= 1).all()
    cid, pone = r.predict_one(Xt[0])
    assert cid == pred[0] and abs(pone - p[0]) < 1e-9


def test_router_needs_two_real_classes():
    rng = np.random.default_rng(1)
    X, y = _data(rng, C=2, n=60)
    r = Router()
    assert not r.fit(X, np.zeros(len(y), dtype=int), rng)                 # یک مفهوم
    assert not r.usable(0.0)
    lab = np.where(np.arange(len(y)) < 5, 7, 3)                           # مفهوم ۷ فقط ۵ نمونه داره (< ۱۵)
    assert not r.fit(X, lab, rng)


def _brain(rng, n=60):
    pytest.importorskip("torch")
    from ciel.brain import Brain
    from ciel.memory.concepts import ConceptMemory
    from ciel.memory.episodic import EpisodicMemory
    d = 12
    cent = rng.normal(0, 2.0, (3, d))
    b = object.__new__(Brain)
    b.cfg = dict(router=True, router_min_acc=0.6, router_conf=0.6, router_min_n=30)
    b.concepts = ConceptMemory(d)
    ids = [b.concepts.create_from(cent[c] + rng.normal(0, 1, (n, d))) for c in range(3)]
    b.episodic = EpisodicMemory(400, d, d)
    for c in range(3):
        for _ in range(n):
            x = cent[c] + rng.normal(0, 1, d)
            b.episodic.add(x, x, 1, ids[c], 1.0)
    b.mixed, b.router, b.routed = set(), None, 0
    return b, cent, ids


def test_fit_router_and_routing_rules():
    rng = np.random.default_rng(2)
    b, cent, ids = _brain(rng)
    assert b.fit_router(rng) and b.router.usable(0.6)
    x = cent[1] + rng.normal(0, 0.3, cent.shape[1])          # در این آزمون z همون ورودی خامه
    # شیء «آشنا» که شکلش به مفهوم اشتباه نزدیک‌تر بوده: مسیریاب درستش می‌کنه
    res = SimpleNamespace(mode="familiar", concept_id=ids[0])
    b._route(res, x, x)
    assert res.concept_id == ids[1] and res.mode == "familiar" and b.routed == 1
    # اگه مسیریاب با مفهوم فعلی موافقه کاری نمی‌کنه؛ probe شمارش نمی‌کنه
    res2 = SimpleNamespace(mode="familiar", concept_id=ids[1])
    b._route(res2, x, x)
    assert res2.concept_id == ids[1] and b.routed == 1
    res3 = SimpleNamespace(mode="familiar", concept_id=ids[0])
    b._route(res3, x, x, count=False)
    assert res3.concept_id == ids[1] and b.routed == 1
    # «نیمه‌آشنا» و «ناآشنا» دست نمی‌خورن: مسیریاب گزینه‌ی «هیچ‌کدوم» نداره و نباید جلوی ساخته‌شدن مفهوم تازه رو بگیره
    for mode in ("partial", "novel"):
        r = SimpleNamespace(mode=mode, concept_id=ids[0])
        b._route(r, x, x)
        assert r.concept_id == ids[0] and r.mode == mode
    # مفهومی که از نظر شکل دوره (z خیلی دور) انتخاب نمی‌شه
    far = SimpleNamespace(mode="familiar", concept_id=ids[0])
    b._route(far, x, x + 100.0)
    assert far.concept_id == ids[0]
    # به مفهوم درهم مسیر نمی‌ده؛ خاموش = هیچ‌کاری
    b.mixed = {ids[1]}
    res5 = SimpleNamespace(mode="familiar", concept_id=ids[0])
    b._route(res5, x, x)
    assert res5.concept_id == ids[0]
    b.mixed = set()
    b.cfg["router"] = False
    assert not b.fit_router(rng)
    b.router = None
    res6 = SimpleNamespace(mode="familiar", concept_id=ids[0])
    b._route(res6, x, x)
    assert res6.concept_id == ids[0]