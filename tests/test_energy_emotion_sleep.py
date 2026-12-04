"""آزمون انرژی، احساس و خواب. آزمون‌های «Agent» به رمزگذار (torch) نیاز دارن؛ اگه نصب نباشه رد می‌شن."""
import os

import numpy as np
import pytest
import yaml

from ciel.drives import CuriosityDrive
from ciel.emotion import Emotion
from ciel.energy import Energy
from ciel.interfaces import FAMILIAR, NOVEL
from ciel.memory.episodic import EpisodicMemory
from ciel.sleep import Sleeper
from ciel.world_model import LearningTracker, WorldModel

CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "default.yaml")


def cfg(**over):
    with open(CFG_PATH, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    c.update(over)
    return c


# ---------------- انرژی ----------------
def test_novel_things_cost_more_energy_than_familiar():
    a, b = Energy(cfg()), Energy(cfg())
    for _ in range(100):
        a.spend(20.0)    # تحلیل کامل
        b.spend(1.0)     # تحلیل سریع
    assert a.level < b.level < 1.0


def test_sleep_restores_faster_than_rest_and_efficiency_falls_with_fatigue():
    e = Energy(cfg())
    e.level = 0.19
    assert e.tired and e.efficiency() < 1.0
    r = Energy(cfg()); r.level = 0.19
    e.sleep_tick(); r.rest()
    assert e.level > r.level
    levels = [0.0, 0.1, 0.25, 0.5, 1.0]
    effs = []
    for lv in levels:
        e.level = lv
        effs.append(e.efficiency())
    assert effs == sorted(effs) and effs[0] >= e.min_eff - 1e-9 and effs[-1] == 1.0


# ---------------- احساس ----------------
def _feel(errs_fn, steps=400, mode=FAMILIAR):
    tr = LearningTracker()
    em = Emotion(tr, cfg())
    rng = np.random.default_rng(0)
    for i in range(steps):
        err = errs_fn(i, rng)
        tr.update("k", err)
        em.update("k", err, mode, 1.0)
    return em


def test_pure_noise_makes_frustration_but_mastery_makes_satisfaction():
    noise = _feel(lambda i, r: r.chisquare(4) / 4)                 # خطای ثابتِ بالا، بدون پیشرفت
    master = _feel(lambda i, r: 0.01 + abs(r.normal(0, 0.005)))    # از اول تسلط
    assert noise["frustration"] > 0.5 and master["frustration"] < 0.05
    assert master["satisfaction"] > 0.9 and noise["satisfaction"] < 0.3


def test_learning_is_curious_and_mastery_is_bored():
    learn = _feel(lambda i, r: np.exp(-i / 60) + 0.01, steps=90)   # وسط یادگیری
    done = _feel(lambda i, r: 0.01, steps=600)                     # همه‌چیز تموم شده
    assert learn["curiosity"] > done["curiosity"]
    assert done.mood() == "bored"


def test_novel_object_raises_curiosity_and_fatigue_tracks_energy():
    tr = LearningTracker()
    em = Emotion(tr, cfg())
    for _ in range(40):
        tr.update("k", 0.01)
        em.update("k", 0.01, FAMILIAR, 1.0)
    before = em["curiosity"]
    for _ in range(10):
        tr.update("k", 0.01)
        em.update("k", 0.01, NOVEL, 0.3)
    assert em["curiosity"] > before
    assert abs(em["fatigue"] - 0.7) < 1e-6


def test_drive_never_picks_banned_action():
    tr = LearningTracker()
    for mode in ("progress", "surprise", "random"):
        d = CuriosityDrive(4, tr, mode=mode, seed=1)
        assert all(d.choose(0, banned=[3]) != 3 for _ in range(300))
    d = CuriosityDrive(4, tr, mode="random", seed=1)
    assert d.choose(0, banned=[0, 1, 2, 3]) in range(4)          # همه banned: نادیده گرفته می‌شه


# ---------------- حافظه‌ی رویدادها ----------------
def test_annotate_and_stale_slot():
    em = EpisodicMemory(2, 2, 2)
    em.enable_experience(1, 5)
    s = em.add(np.zeros(2, np.float32), np.zeros(2, np.float32), 0, 0, 1.0)
    assert em.annotate(s, 0, 2, np.array([1.0]), np.zeros(5), 0.7) and em.has_exp[s]
    em.add(np.zeros(2, np.float32), np.zeros(2, np.float32), 1, 0, 1.0)
    em.add(np.zeros(2, np.float32), np.zeros(2, np.float32), 2, 0, 1.0)   # یکی از خونه‌ها بازنویسی می‌شه
    reused = [i for i in range(2) if em.t[i] == 2][0]
    assert not em.has_exp[reused]                                          # تجربه‌ی قبلی پاک شده
    assert reused == s and not em.annotate(s, 0, 2, np.array([1.0]), np.zeros(5), 0.7)   # خونه‌ی قدیمی دیگه مال اون رکورد نیست


def test_balanced_forget_keeps_every_concept():
    em = EpisodicMemory(300, 2, 2)
    em.enable_experience(1, 5)
    em.balanced = True
    t = 0
    for c, n, imp in ((0, 20, 0.05), (1, 20, 0.05), (2, 260, 0.9)):   # دو مفهوم قدیمیِ کم‌اهمیت، یکی شلوغ و مهم
        for _ in range(n):
            s = em.add(np.zeros(2, np.float32), np.zeros(2, np.float32), t, c, imp)
            em.annotate(s, t, 0, np.zeros(1), np.zeros(5), imp)
            t += 1
    em.forget(60)
    left = np.bincount(em.concept[em.used], minlength=3)
    assert left.sum() == 60 and left[0] >= 15 and left[1] >= 15      # قدیمی‌ها نمردن
    plain = EpisodicMemory(300, 2, 2)
    plain.enable_experience(1, 5)
    t = 0
    for c, n, imp in ((0, 20, 0.05), (1, 20, 0.05), (2, 260, 0.9)):
        for _ in range(n):
            plain.add(np.zeros(2, np.float32), np.zeros(2, np.float32), t, c, imp)
            t += 1
    plain.forget(60)
    assert np.bincount(plain.concept[plain.used], minlength=3)[0] == 0   # بدون توازن، قدیمی‌ها محو می‌شن


def test_sampling_prefers_important_and_balance_helps_rare_concepts():
    em = EpisodicMemory(400, 2, 2)
    em.enable_experience(1, 5)
    for i in range(400):
        c, imp = (0, 0.05) if i < 40 else (1, 1.0)
        s = em.add(np.zeros(2, np.float32), np.zeros(2, np.float32), i, c, imp)
        em.annotate(s, i, 0, np.zeros(1), np.zeros(5), imp)
    rng = np.random.default_rng(0)
    share = lambda b: np.mean(em.concept[em.sample(4000, rng, balance=b)] == 0)
    assert share(0.0) < 0.01 and share(0.5) > 0.2


# ---------------- خواب (بدون نیاز به رمزگذار) ----------------
class _FakeBrain:
    def __init__(self, ep):
        self.episodic, self.concepts, self.calls = ep, [], 0

    def consolidate(self):
        self.calls += 1


def test_sleep_wakes_rested_replays_and_forgets_when_full():
    ep = EpisodicMemory(200, 4, 4)
    ep.enable_experience(2, 5)
    ep.balanced = True
    for i in range(200):
        s = ep.add(np.ones(4, np.float32) * i, np.ones(4, np.float32), i, i % 2, 0.5)
        ep.annotate(s, i, 0, np.zeros(2), np.zeros(5), 0.5)
    wm = WorldModel(4, 2, 2, seed=0)
    e = Energy(cfg())
    e.level = 0.15
    brain = _FakeBrain(ep)
    sl = Sleeper(brain, wm, e, cfg(forget_trigger=0.8, forget_keep=0.5))
    sl.run_full()
    assert e.rested and brain.calls == 1                  # تحکیم یک بار، در شروع خواب
    assert sl.total["replayed"] > 0 and sl.total["forgotten"] == 100 and len(ep) == 100


def test_replay_teaches_the_world_model_old_outcomes():
    rng = np.random.default_rng(0)
    protos = rng.normal(0, 2, (3, 6))
    table = rng.normal(0, 1, (3, 2))
    ep = EpisodicMemory(600, 6, 6)
    ep.enable_experience(2, 5)
    for i in range(600):
        c = i % 3
        z = (protos[c] + rng.normal(0, 0.1, 6)).astype(np.float32)
        s = ep.add(z, z, i, c, 0.5)
        ep.annotate(s, i, 0, table[c].astype(np.float32), np.zeros(5), 0.5)
    wm = WorldModel(6, 1, 2, seed=0)
    wm._stats_update(ep.z[0])
    for z in ep.z[:50]:
        wm._stats_update(z)
    before = wm.error_on(ep.z, np.zeros(600, int), ep.outcome)
    sl = Sleeper(_FakeBrain(ep), wm, Energy(cfg()), cfg(sleep_replay_batches=40))
    sl.energy.level = 0.1
    sl.run_full()
    assert wm.error_on(ep.z, np.zeros(600, int), ep.outcome) < 0.5 * before


# ---------------- عامل کامل (به رمزگذار نیاز داره) ----------------
def _agent(**kw):
    from experiments.run_stage1 import load_cfg
    from sim.action_world import ActionWorld
    from sim.object_generator import ObjectWorld
    try:
        from ciel.agent import Agent
    except ModuleNotFoundError as err:
        pytest.skip(f"رمزگذار در دسترس نیست: {err}")
    c = load_cfg()
    c.update(kw.pop("cfg", {}))
    world = ActionWorld(8, c["input_dim"], seed=3)
    ag = Agent(c, world.n_actions, world.out_dim, seed=3, **kw)
    ag.pretrain(ObjectWorld(10, c["input_dim"], seed=1).batch(1500)[0])
    return world, ag


def test_agent_sleeps_by_itself_and_ignores_input_while_asleep():
    world, ag = _agent(cfg=dict(energy_base_drain=0.002))
    calls, fell, woke, rng = [0], 0, 0, np.random.default_rng(0)

    def out(c):
        def f(a):
            calls[0] += 1
            return world.outcome(c, a)
        return f

    asleep_steps = 0
    for _ in range(1500):
        c = int(rng.integers(8))
        x, _ = world.sample(c)
        info = ag.step(x, out(c))
        fell += info.fell_asleep
        woke += info.woke
        asleep_steps += info.asleep
        if info.woke:
            assert ag.energy.level >= ag.energy.wake_thr
    assert fell >= 2 and woke >= 1 and asleep_steps > 0
    assert calls[0] == ag.awake_steps                       # در خواب هیچ کاری انجام نشد
    assert len(ag.brain.episodic) <= ag.brain.episodic.capacity


def test_frustration_rescues_surprise_greedy_agent_from_noise():
    from sim.action_world import NOISE_ACTION

    def share(acts):
        world, ag = _agent(drive_mode="surprise", frustration_acts=acts, sleeps=False, energy_on=False)
        rng, noise = np.random.default_rng(0), 0
        for _ in range(2500):
            c = int(rng.integers(8))
            x, _ = world.sample(c)
            noise += ag.step(x, lambda a, c=c: world.outcome(c, a)).action == NOISE_ACTION
        return noise / 2500

    assert share(True) < share(False) - 0.1
