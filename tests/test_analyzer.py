"""آزمون تحلیل‌گر سریع (بدون نیاز به پایتورچ)."""
import numpy as np

from ciel.analyzer import FastAnalyzer
from ciel.interfaces import FAMILIAR, NOVEL
from ciel.memory.concepts import ConceptMemory

CFG = {
    "familiar_threshold": 1.6, "novel_threshold": 2.6,
    "cost_familiar": 1.0, "cost_partial": 6.0, "cost_novel": 20.0,
}


def make_world():
    rng = np.random.default_rng(0)
    cm = ConceptMemory(8, init_spread=2.0)
    center = np.zeros(8)
    cid = cm.create(center)
    for _ in range(100):
        cm.update(cid, center + rng.normal(0, 0.5, 8))
    return cm, cid


def test_empty_memory_is_novel():
    an = FastAnalyzer(ConceptMemory(8), CFG)
    res = an.analyze(np.zeros(8))
    assert res.mode == NOVEL and res.concept_id == -1 and res.cost == 20.0


def test_member_is_familiar_and_stranger_is_novel():
    cm, cid = make_world()
    an = FastAnalyzer(cm, CFG)
    member = np.full(8, 0.1)
    stranger = np.full(8, 10.0)
    r1, r2 = an.analyze(member), an.analyze(stranger)
    assert r1.mode == FAMILIAR and r1.concept_id == cid and r1.cost == 1.0
    assert r2.mode == NOVEL
    assert r1.diff is not None and r1.diff.shape == (8,)


def test_analyze_has_no_side_effects():
    cm, cid = make_world()
    n_before, mean_before = cm.concepts[cid].n, cm.concepts[cid].mean.copy()
    FastAnalyzer(cm, CFG).analyze(np.full(8, 0.2))
    assert cm.concepts[cid].n == n_before
    assert np.array_equal(cm.concepts[cid].mean, mean_before)
