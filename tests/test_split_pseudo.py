"""آزمون مرحله‌ی ۷: جداسازی مفهوم، رفتار مفهوم‌ها، مرور مصنوعی. (بیشترشون بدون پایتورچ اجرا می‌شن.)"""
import numpy as np
import pytest

from ciel.energy import Energy
from ciel.memory.concepts import ConceptMemory
from ciel.memory.episodic import EpisodicMemory
from ciel.sleep import Sleeper
from ciel.split import find_split
from ciel.world_model import WorldModel
from tests.test_energy_emotion_sleep import cfg

NA, OD = 4, 4      # کارهای ۰ تا ۲ قابل‌پیش‌بینی، کار ۳ نویز خالص


def _data(n, rng, centers, tables, noise=0.1, sd=0.5, d=8):
    """n نمونه از چند «دسته» با شکل و جدول نتیجه‌ی مخصوص هر کدوم. خروجی: Z, A, Y, برچسب واقعی."""
    lab = rng.integers(len(centers), size=n)
    Z = np.stack([centers[l] + rng.normal(0, sd, d) for l in lab])
    A = rng.integers(NA, size=n)
    Y = np.stack([tables[l][a] + rng.normal(0, noise, OD) if a < 3 else rng.normal(0, 1.0, OD)
                  for l, a in zip(lab, A)])
    return Z, A, Y, lab


def _world(rng, k, gap, d=8):
    centers = [rng.normal(0, 1, d) * 0 + i * gap * np.eye(d)[0] for i in range(k)]
    tables = [rng.normal(0, 1, (3, OD)) for _ in range(k)]
    return centers, tables


# ---------------- جداسازی ----------------
def test_split_finds_two_behaviors_hidden_in_one_concept():
    rng = np.random.default_rng(0)
    centers, tables = _world(rng, 2, gap=2.5)
    Z, A, Y, lab = _data(300, rng, centers, tables)
    r = find_split(Z, A, Y, NA, rng)
    assert r is not None and r["gain"] > 0.5
    agree = np.mean(r["labels"] == lab)
    assert max(agree, 1 - agree) > 0.95
    pred = r["classify"](Z)                       # فقط از روی شکل هم باید همین رو بگه
    assert max(np.mean(pred == lab), 1 - np.mean(pred == lab)) > 0.9


def test_split_refuses_pure_noise_and_coherent_concepts():
    rng = np.random.default_rng(1)
    # ۱) یک دسته‌ی خالص، با پراکندگی شکل زیاد ولی رفتار یکسان
    centers, tables = _world(rng, 1, gap=0.0)
    for sd in (0.5, 1.5):
        Z, A, Y, _ = _data(300, rng, centers, tables, sd=sd)
        assert find_split(Z, A, Y, NA, rng) is None
    # ۲) فقط نویز: همه‌ی کارها نتیجه‌ی تصادفی
    Z = rng.normal(0, 1, (300, 8))
    A = rng.integers(NA, size=300)
    Y = rng.normal(0, 1, (300, OD))
    assert all(find_split(Z, A, Y, NA, np.random.default_rng(s)) is None for s in range(5))


def test_split_ignores_too_few_samples():
    rng = np.random.default_rng(2)
    centers, tables = _world(rng, 2, gap=2.5)
    Z, A, Y, _ = _data(40, rng, centers, tables)
    assert find_split(Z, A, Y, NA, rng, min_n=60) is None


# ---------------- رفتار مفهوم‌ها ----------------
def test_outcome_stats_and_merge_match_joint_statistics():
    rng = np.random.default_rng(3)
    cm = ConceptMemory(3)
    cm.enable_outcomes(2, 2)
    a, b = cm.create(np.zeros(3)), cm.create(np.ones(3))
    ya, yb = rng.normal(0, 1, (30, 2)), rng.normal(2, 1, (40, 2))
    for y in ya:
        cm.update_outcome(a, 1, y)
    for y in yb:
        cm.update_outcome(b, 1, y)
    cm.merge(a, b)
    allY = np.vstack([ya, yb])
    c = cm.concepts[a]
    assert c.out_n[1] == 70 and c.out_n[0] == 0
    assert np.allclose(c.out_mean[1], allY.mean(0)) and np.isclose(c.out_ssq[1], ((allY - allY.mean(0)) ** 2).sum())


def test_create_from_matches_incremental():
    rng = np.random.default_rng(4)
    Z = rng.normal(1, 0.5, (60, 5))
    cm = ConceptMemory(5)
    cm.enable_outcomes(2, 2)
    one = cm.create_from(Z, A=np.zeros(60, int), Y=Z[:, :2])
    two = cm.create(Z[0])
    for z in Z[1:]:
        cm.update(two, z)
    a, b = cm.concepts[one], cm.concepts[two]
    assert np.allclose(a.mean, b.mean) and np.isclose(a.ssq, b.ssq) and np.allclose(a.m2, b.m2) and a.n == b.n


def test_behavior_gap_and_merge_guard():
    rng = np.random.default_rng(5)
    cm = ConceptMemory(2)
    cm.enable_outcomes(NA, OD)
    table = rng.normal(0, 1, (3, OD))
    ids = [cm.create(np.array([0.0, 0.0])), cm.create(np.array([0.1, 0.0])), cm.create(np.array([0.05, 0.0]))]
    other = rng.normal(0, 1, (3, OD))
    for cid, tb in zip(ids, (table, table, other)):         # دوم هم‌رفتار اولی؛ سومی رفتار دیگه‌ای داره
        for _ in range(40):
            for a in range(3):
                cm.update_outcome(cid, a, tb[a] + rng.normal(0, 0.1, OD))
            cm.update_outcome(cid, 3, rng.normal(0, 1, OD))   # نویز
    assert cm.behavior_gap(ids[0], ids[1]) < 3.0 < 8.0 < cm.behavior_gap(ids[0], ids[2])
    for c in cm.concepts.values():                           # همه‌ی مفهوم‌ها از نظر شکل خیلی نزدیکن
        c.n, c.ssq = 50, 50 * 0.5
    assert cm.find_merge_pair(1.2) is not None
    pair = cm.find_merge_pair(1.2, max_gap=8.0)
    assert pair is not None and set(pair) == {ids[0], ids[1]}   # فقط هم‌رفتارها ادغام می‌شن


# ---------------- مرور مصنوعی ----------------
class _FakeBrain:
    def __init__(self, cm, ep):
        self.concepts, self.episodic = cm, ep

    def consolidate(self):
        pass


def test_pseudo_replay_teaches_world_model_from_concept_knowledge_alone():
    """هیچ رویداد خامی نیست؛ فقط دانش مفهوم‌ها. مدل دنیا باید از همین یاد بگیره."""
    rng = np.random.default_rng(6)
    d = 6
    protos = rng.normal(0, 2, (3, d))
    table = rng.normal(0, 1, (3, 3, OD))
    cm = ConceptMemory(d)
    cm.enable_outcomes(NA, OD)
    ids = []
    for c in range(3):
        Z = protos[c] + rng.normal(0, 0.2, (80, d))
        A = rng.integers(3, size=80)
        Y = np.stack([table[c, a] + rng.normal(0, 0.05, OD) for a in A])
        ids.append(cm.create_from(Z, A, Y))
    ep = EpisodicMemory(50, d, d)
    ep.enable_experience(OD, 5)                                  # خالی
    wm = WorldModel(d, NA, OD, seed=0)
    for z in protos:
        wm._stats_update(z.astype(np.float32))
    for z in rng.normal(0, 2, (50, d)):
        wm._stats_update(z.astype(np.float32))
    Zt = np.repeat(protos, 3, axis=0)
    At = np.tile(np.arange(3), 3)
    Yt = np.stack([table[c, a] for c in range(3) for a in range(3)])
    before = wm.error_on(Zt, At, Yt)
    e = Energy(cfg())
    e.level = 0.1
    sl = Sleeper(_FakeBrain(cm, ep), wm, e, cfg(pseudo_batches=8))
    sl.run_full()
    assert sl.total["pseudo"] > 0 and sl.total["replayed"] == 0
    assert wm.error_on(Zt, At, Yt) < 0.3 * before


def test_pseudo_replay_skips_noise_and_off_when_disabled():
    rng = np.random.default_rng(7)
    cm = ConceptMemory(4)
    cm.enable_outcomes(NA, OD)
    for c in range(2):
        Z = rng.normal(c * 3, 0.3, (60, 4))
        A = np.tile(np.arange(NA), 15)
        Y = np.stack([np.full(OD, float(c + a)) + rng.normal(0, 0.05, OD) if a < 3 else rng.normal(0, 1, OD)
                      for a in A])
        cm.create_from(Z, A, Y)
    wm = WorldModel(4, NA, OD, seed=0)
    ep = EpisodicMemory(10, 4, 4)
    ep.enable_experience(OD, 5)
    sl = Sleeper(_FakeBrain(cm, ep), wm, Energy(cfg()), cfg(pseudo_batches=4))
    cid, A, *_, coh = sl._pseudo_table()
    assert coh[A == 3].max() < 0.01 * coh[A < 3].min()           # کار نویز تقریباً هیچ وزنی نمی‌گیره
    off = Sleeper(_FakeBrain(cm, ep), wm, Energy(cfg()), cfg(pseudo_batches=0))
    off.energy.level = 0.1
    off.run_full()
    assert off.total["pseudo"] == 0


# ---------------- عامل کامل (به رمزگذار نیاز داره) ----------------
def test_agent_splits_merged_twins_and_keeps_healthy_concepts():
    from tests.test_energy_emotion_sleep import _agent
    world, ag = _agent(cfg=dict(split_min_n=40))
    rng = np.random.default_rng(0)
    for _ in range(2500):
        c = int(rng.integers(8))
        x, _ = world.sample(c)
        ag.step(x, lambda a, c=c: world.outcome(c, a))
    k = len(ag.brain.concepts)
    assert ag.brain.splits == 0 or k <= 16                    # دنیای آسون: خرد نمی‌شه
    # دو دسته‌ی هم‌شکل با رفتار متفاوت رو عمداً تو یک مفهوم می‌ریزیم؛ خواب باید جداشون کنه
    brain, ep = ag.brain, ag.brain.episodic
    ids = [i for i in np.unique(ep.concept[ep.used & ep.has_exp]) if i >= 0]
    assert len(ids) >= 2
    a, b = ids[0], ids[1]
    n_before = len(brain.concepts)
    brain.concepts.merge(a, b)
    ep.relabel(b, a)
    brain.split_checked.clear()
    assert brain.split_concepts(np.random.default_rng(0)) >= 1
    assert len(brain.concepts) >= n_before


# ---------- ادغام رفتارمحور ----------
def _two_concepts(out_a, out_b, n_a=200, n_b=2, shift=3.0):
    """یک مفهوم بزرگ (رفتار out_a) و یک تکه‌ی ریز با رفتار out_b که با فاصله‌ی shift×پراکندگی کنارشه."""
    rng = np.random.default_rng(0)
    cm = ConceptMemory(dim=4)
    cm.enable_outcomes(2, 3)
    big = cm.create_from(rng.normal(0, 1, (n_a, 4)), np.arange(n_a) % 2,
                         np.where((np.arange(n_a) % 2)[:, None] == 0, out_a[0], out_a[1]) + 0.1 * rng.normal(0, 1, (n_a, 3)))
    z = np.full((n_b, 4), shift) / 2 + 0.1 * rng.normal(0, 1, (n_b, 4))
    small = cm.create_from(z, np.arange(n_b) % 2,
                           np.where((np.arange(n_b) % 2)[:, None] == 0, out_b[0], out_b[1]))
    return cm, big, small


def test_behavior_merge_absorbs_matching_fragment():
    ob = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    cm, big, small = _two_concepts(ob, ob)
    assert cm.find_merge_pair(0.5) is None                      # آستانه‌ی معمولی نمی‌گیرتش
    assert cm.find_merge_pair(0.5, loose_threshold=3.0, loose_ratio=3.0) == (big, small)


def test_behavior_merge_keeps_fragment_with_other_behavior():
    ob = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    other = (np.array([-1.0, 1, 0]), np.array([0, 0, 1.0]))
    cm, big, small = _two_concepts(ob, other)
    assert cm.find_merge_pair(0.5, loose_threshold=3.0, loose_ratio=3.0) is None


def test_behavior_merge_needs_evidence():
    ob = (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]))
    cm, big, small = _two_concepts(ob, ob, n_b=1)
    cm.concepts[small].out_n[:] = 0                              # هیچ نتیجه‌ای ندیده
    assert cm.find_merge_pair(0.5, loose_threshold=3.0, loose_ratio=3.0) is None
