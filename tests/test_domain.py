"""آزمون بسته‌ی حوزه و شناسه‌ی موجودیت روی مغز واقعی (مرحله‌ی ۱)."""
import pytest

from tests.test_persistence import _agent, _life


def test_brain_has_one_domain_and_aliases_point_to_it():
    _, ag = _agent()
    b = ag.brain
    assert list(b.domains) == ["objects"]
    d = b.domains["objects"]
    assert b.concepts is d.concepts and b.analyzer is d.analyzer and b.language is d.language
    assert d.concepts.registry is b.registry and d.concepts.domain == "objects"


def test_alias_setter_updates_the_domain_and_hand_built_brain_works():
    from ciel.brain import Brain
    from ciel.memory.concepts import ConceptMemory
    _, ag = _agent()
    b = ag.brain
    new = ConceptMemory(b.cfg["concept_dim"])
    b.concepts = new
    assert b.domains["objects"].concepts is new
    hand = object.__new__(Brain)                               # مغز دست‌ساز بدون حوزه‌ها (مثل آزمون مسیریاب)
    hand.concepts = new
    assert hand.concepts is new and not hasattr(hand, "language")


def test_every_concept_has_its_own_entity_after_a_life():
    world, ag = _agent()
    _life(ag, world, 1500, seed=0)
    b = ag.brain
    r, cm = b.registry, b.concepts
    ents = [r.entity("objects", cid) for cid in cm.concepts]
    assert None not in ents and len(set(ents)) == len(ents)    # همه ثبت‌شده و هیچ‌دو مفهومی موجودیت مشترک ندارن
    assert {c for _, c, _ in r.to_state()["of"]} == set(cm.concepts)    # مفهوم شبح هم توی ثبت‌کننده نیست
    if b.splits:                                               # اگه تقسیمی شده، تکه‌های جدا شده از کجا اومدن ثبت شده
        assert r.to_state()["origin"]
