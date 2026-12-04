"""آزمون تصحیح عضویت با رفتار (مرحله‌ی ۱۰): remove، outcome_fit، behavior_candidate، Brain.behavior_fix."""
from types import SimpleNamespace

import numpy as np
import pytest

from ciel.memory.concepts import ConceptMemory

NA, OD, D = 4, 4, 8        # کارهای ۰ تا ۲ قابل‌پیش‌بینی، کار ۳ نویز خالص


def test_remove_undoes_update():
    rng = np.random.default_rng(0)
    cm = ConceptMemory(D)
    cid = cm.create_from(rng.normal(0, 1, (50, D)))
    c = cm.concepts[cid]
    n0, mean0, ssq0, m20 = c.n, c.mean.copy(), c.ssq, c.m2.copy()
    z = rng.normal(0, 3, D)
    cm.update(cid, z)
    assert cm.remove(cid, z)
    assert c.n == n0 and np.allclose(c.mean, mean0) and abs(c.ssq - ssq0) < 1e-9 and np.allclose(c.m2, m20)
    small = cm.create(rng.normal(0, 1, D))
    assert not cm.remove(small, z)            # مفهوم کوچیک دست نمی‌خوره


def _world(rng, n_pure=3, n=200):
    """چند مفهوم خالص (هر کدوم یک دسته با نتیجه‌ی مخصوص) + یک مفهوم درهم از دو دسته‌ی دیگه."""
    C = n_pure + 2
    cent = rng.normal(0, 3.0, (C, D))
    cent[0] = cent[n_pure] + rng.normal(0, 0.3, D)       # دسته‌ی ۰ از نظر شکل نزدیک دسته‌ی درهمه
    proto = rng.normal(0, 1, (C, NA, OD))
    cm = ConceptMemory(D)
    cm.enable_outcomes(NA, OD)

    def sample(c, k):
        Z = cent[c] + rng.normal(0, 0.5, (k, D))
        A = rng.integers(NA, size=k)
        Y = proto[c, A] + rng.normal(0, 0.1, (k, OD))
        noisy = A == NA - 1
        Y[noisy] = rng.normal(0, 1, (int(noisy.sum()), OD))
        return Z, A, Y

    pure = []
    for c in range(n_pure):
        pure.append(cm.create_from(*sample(c, n)))
    parts = [sample(c, n) for c in (n_pure, n_pure + 1)]
    giant = cm.create_from(*[np.concatenate(x) for x in zip(*parts)])
    return cm, cent, proto, pure, giant, sample


def test_candidate_finds_the_concept_that_explains_the_outcome():
    rng = np.random.default_rng(1)
    cm, cent, proto, pure, giant, sample = _world(rng)
    floor = cm.mixed_floor(10, 100, "concept10")
    max_var = 10 * floor
    z = cent[0] + rng.normal(0, 0.5, D)
    y = proto[0, 0] + rng.normal(0, 0.1, OD)
    cand = cm.behavior_candidate(0, y, z, max_var, exclude=giant)
    assert cand is not None and cand[0] == pure[0]
    # نتیجه‌ی بی‌ربط یا کار نویز: هیچ مفهومی جور نیست
    assert cm.behavior_candidate(0, rng.normal(0, 3, OD), z, max_var) is None
    # مفهوم درهم قابل‌پیش‌بینی نیست، پس خودش هیچ‌وقت کاندید نمی‌شه
    assert cm.outcome_fit(giant, 0, y, max_var)[0] is False


def test_candidate_refuses_a_concept_that_is_far_in_shape():
    rng = np.random.default_rng(2)
    cm, cent, proto, pure, giant, sample = _world(rng)
    max_var = 10 * cm.mixed_floor(10, 100, "concept10")
    z = cent[0] + 40.0                                    # از نظر شکل خیلی دور
    assert cm.behavior_candidate(0, proto[0, 0], z, max_var) is None


def test_candidate_is_ambiguous_for_twin_concepts():
    rng = np.random.default_rng(3)
    cm, cent, proto, pure, giant, sample = _world(rng)
    twin = cm.create_from(*sample(0, 200))                # دوقلوی مفهوم خالص ۰ (همون دسته)
    max_var = 10 * cm.mixed_floor(10, 100, "concept10")
    z = cent[0]
    assert cm.behavior_candidate(0, proto[0, 0], z, max_var, exclude=giant) is None


def _brain(rng):
    pytest.importorskip("torch")
    from ciel.brain import Brain
    from ciel.memory.episodic import EpisodicMemory
    cm, cent, proto, pure, giant, sample = _world(rng)
    b = object.__new__(Brain)
    b.cfg = dict(behavior_fix=True, mixed_floor="concept10", mixed_min_n=100)
    b.concepts, b.pending, b.fixed, b.adopted = cm, [], 0, 0
    b.episodic = EpisodicMemory(50, D, D)
    return b, cent, proto, pure, giant


def _object(b, cent, proto, rng, concept, mode):
    z = cent[0] + rng.normal(0, 0.3, D)
    slot = b.episodic.add(z, z, 5, concept, 1.0)
    if mode == "familiar":
        b.concepts.update(concept, z)                # مثل perceive: آمار مفهوم با شکل به‌روز شده
    else:
        b.pending.append((slot, 5))
    res = SimpleNamespace(mode=mode, concept_id=concept, z=z)
    y = proto[0, 0] + rng.normal(0, 0.1, OD)
    return res, slot, y


def test_behavior_fix_moves_a_familiar_object_out_of_a_mixed_concept():
    rng = np.random.default_rng(4)
    b, cent, proto, pure, giant = _brain(rng)
    res, slot, y = _object(b, cent, proto, rng, giant, "familiar")
    n_g, n_p = b.concepts.concepts[giant].n, b.concepts.concepts[pure[0]].n
    assert b.behavior_fix(res, slot, 5, 0, y)
    assert res.concept_id == pure[0] and res.mode == "familiar"
    assert b.concepts.concepts[giant].n == n_g - 1 and b.concepts.concepts[pure[0]].n == n_p + 1
    assert b.episodic.concept[slot] == pure[0] and b.fixed == 1


def test_behavior_fix_adopts_a_partial_object():
    rng = np.random.default_rng(5)
    b, cent, proto, pure, giant = _brain(rng)
    res, slot, y = _object(b, cent, proto, rng, giant, "partial")
    n_g = b.concepts.concepts[giant].n
    assert b.behavior_fix(res, slot, 5, 0, y)
    assert res.mode == "familiar" and res.concept_id == pure[0]
    assert b.concepts.concepts[giant].n == n_g and b.pending == [] and b.adopted == 1


def test_behavior_fix_leaves_a_correctly_placed_object_and_respects_the_switch():
    rng = np.random.default_rng(6)
    b, cent, proto, pure, giant = _brain(rng)
    res, slot, y = _object(b, cent, proto, rng, pure[0], "familiar")    # از اول درست بوده
    assert not b.behavior_fix(res, slot, 5, 0, y) and res.concept_id == pure[0]
    res2, slot2, y2 = _object(b, cent, proto, rng, giant, "familiar")
    b.cfg["behavior_fix"] = False
    assert not b.behavior_fix(res2, slot2, 5, 0, y2) and res2.concept_id == giant