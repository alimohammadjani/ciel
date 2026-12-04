"""
آزمایش مرحله‌ی ۶: انرژی، احساس، خواب.

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage6

بخش الف) یک زندگی بلند: انرژی و احساس‌ها در طول زمان، تعداد خواب‌ها، پُری حافظه‌ی رویدادها.
         انتظار: کنجکاوی اول بالا و بعد پایین (همه‌چیز تسلط‌یافته)، رضایت بالا، انرژی دندانه‌اره‌ای،
         حافظه هیچ‌وقت از ظرفیتش بیشتر نمی‌شه.
بخش ب) ناامیدی: مغز «تعجب‌محور» توی نویز گیر می‌کنه (مرحله‌ی ۴). آیا ناامیدی نجاتش می‌ده؟
         سهم نویز = درصد گام‌هایی که صرف «تکون دادن» (نویز خالص) شد.
بخش ج) ارزش خواب، با زمان زندگی یکسان (تعداد گام‌ها، نه تعداد گام‌های بیدار):
         با خواب      انرژی + خواب (تحکیم، مرور، فراموشی)
         خسته‌ی بیدار  انرژی هست ولی هیچ‌وقت نمی‌خوابه؛ فقط هر ۲۰۰ گام تحکیم می‌شه
         بدون انرژی   خط پایه‌ی مرحله‌ی ۵ (نه خستگی، نه خواب؛ تحکیم هر ۲۰۰ گام)
         سنجه‌ها: توضیح‌شده روی دسته‌های آشنا (بعد از فاز ۱)، دوباره روی همون‌ها بعد از فاز ۲ که فقط
         دسته‌های تازه دیده می‌شن (فراموشی؛ حافظه‌ی مرور مدل دنیا عمداً کوچیکه)، دقت و تعداد مفهوم‌ها.
برچسب دسته‌ها فقط برای ارزیابی بیرونیه.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, cluster_accuracy               # noqa: E402
from experiments.run_stage4 import explained                                 # noqa: E402
from ciel.agent import Agent                                                 # noqa: E402
from sim.action_world import ActionWorld, NOISE_ACTION                       # noqa: E402
from sim.object_generator import ObjectWorld                                 # noqa: E402

SEEDS = (7, 8, 9)
LEVELS = [
    ("آسون",  1.5, 0.25, 0.60),
    ("متوسط", 1.0, 0.30, 0.80),
    ("نزدیک", 0.7, 0.40, 0.90),
]
SMALL_BUFFER = 1500     # حافظه‌ی مرور کوچیک مدل دنیا، تا فراموشی قابل‌دیدن بشه


def make(cfg, level, seed, **agent_kw):
    _, ps, smin, smax = level
    d = cfg["input_dim"]
    kw = dict(proto_scale=ps, spread_range=(smin, smax))
    Xc, _ = ObjectWorld(20, d, seed=1, **kw).batch(4000)
    world = ActionWorld(15, d, seed=seed, **kw)
    agent = Agent(cfg, world.n_actions, world.out_dim, seed=seed, **agent_kw)
    agent.pretrain(Xc)
    return world, agent


def live(agent, world, cats, n, rng, consolidate_every=None, log=None, log_every=500):
    """n گام زندگی (خواب هم یک گام حساب می‌شه). خروجی: سهم نویز بین گام‌های بیدار."""
    noise = awake = 0
    for i in range(1, n + 1):
        c = int(rng.choice(cats))
        x, _ = world.sample(c)
        info = agent.step(x, lambda a, c=c: world.outcome(c, a))
        if not info.asleep and info.action >= 0:
            awake += 1
            noise += (info.action == NOISE_ACTION)
        if consolidate_every and not info.asleep and agent.awake_steps % consolidate_every == 0:
            agent.brain.consolidate()
        if log is not None and i % log_every == 0:
            log.append((i, agent.snapshot()))
    return noise / max(awake, 1)


# ------------------------------------------------------------------ الف
def part_a(cfg):
    print("الف) یک زندگی بلند (سطح آسون، یک بذر)\n")
    world, ag = make(cfg, LEVELS[0], 7)
    rng = np.random.default_rng(7)
    log = []
    live(ag, world, list(range(8)), 8000, rng, log=log)
    print(f"{'گام':>6}{'انرژی':>7}{'حال':>11}{'کنجکاوی':>9}{'رضایت':>7}{'ناامیدی':>9}{'هیجان':>7}"
          f"{'مفهوم':>7}{'رویداد':>8}{'خواب‌ها':>9}")
    for i, s in log:
        print(f"{i:>6}{s['energy']:>7.2f}{s['mood']:>11}{s['curiosity']:>9.2f}{s['satisfaction']:>7.2f}"
              f"{s['frustration']:>9.2f}{s['arousal']:>7.2f}{s['concepts']:>7}{s['episodes']:>8}{s['sleeps']:>9}")
    s = ag.snapshot()
    print(f"\nجمع: {s['sleeps']} خواب، {s['ticks']} تیک خواب، {s['replayed']} رویداد مرورشده، "
          f"{s['forgotten']} رویداد فراموش‌شده، {s['merged']} مفهوم ادغام‌شده\n")


# ------------------------------------------------------------------ ب
def part_b(cfg):
    print("ب) ناامیدی: مغز تعجب‌محور با و بدون «دست کشیدن از ناامیدی» (۳۰۰۰ گام، میانگین بذرها)\n")
    print(f"{'سیاست':<12}{'ناامیدی فعال':<14}{'سهم نویز':>10}{'دست‌کشیدن‌ها':>14}")
    for mode, acts in (("surprise", False), ("surprise", True), ("progress", True)):
        nz, gu = [], []
        for seed in SEEDS:
            world, ag = make(cfg, LEVELS[0], seed, drive_mode=mode, frustration_acts=acts, sleeps=False,
                             energy_on=False)
            nz.append(live(ag, world, list(range(8)), 3000, np.random.default_rng(seed)))
            gu.append(ag.gave_up)
        print(f"{mode:<12}{'بله' if acts else 'نه':<14}{100 * np.mean(nz):>9.0f}%{np.mean(gu):>14.0f}")
    print()


# ------------------------------------------------------------------ ج
CONDS = [
    ("با خواب",      dict(sleeps=True, energy_on=True), None),
    ("خسته‌ی بیدار", dict(sleeps=False, energy_on=True), 200),
    ("بدون انرژی",   dict(sleeps=False, energy_on=False), 200),
]


def run_c(cfg, level, seed, kw, cons):
    world, ag = make(cfg, level, seed, wm_kw=dict(buffer_size=SMALL_BUFFER), **kw)
    rng = np.random.default_rng(seed)
    known, new = list(range(8)), list(range(8, 12))
    floor = world.out_noise ** 2
    live(ag, world, known, 4000, rng, consolidate_every=cons)
    e1 = explained(ag.wm, world, ag.brain, known, floor)
    X, y = world.batch(400, known)
    acc, k = cluster_accuracy(ag.brain, X, y), len(ag.brain.concepts)
    live(ag, world, new, 4000, rng, consolidate_every=cons)
    e2_old = explained(ag.wm, world, ag.brain, known, floor)
    e2_new = explained(ag.wm, world, ag.brain, new, floor)
    return dict(e1=e1, e2_old=e2_old, e2_new=e2_new, acc=acc, k=k, awake=ag.awake_steps,
                sleeps=ag.sleeper.total["sleeps"])


def part_c(cfg):
    print("ج) ارزش خواب (۸۰۰۰ گام زندگی: ۴۰۰۰ روی دسته‌های آشنا، بعد ۴۰۰۰ فقط روی دسته‌های تازه)\n")
    print(f"{'سطح':<8}{'حالت':<14}{'توضیح‌شده بعد فاز ۱':>20}{'همون‌ها بعد فاز ۲':>19}{'تازه‌ها':>9}"
          f"{'دقت':>6}{'مفهوم':>7}{'بیدار':>7}{'خواب':>6}")
    for level in LEVELS:
        for name, kw, cons in CONDS:
            rs = [run_c(cfg, level, s, kw, cons) for s in SEEDS]
            m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            print(f"{level[0]:<8}{name:<14}{100 * m['e1']:>19.0f}%{100 * m['e2_old']:>18.0f}%{100 * m['e2_new']:>8.0f}%"
                  f"{100 * m['acc']:>5.0f}%{m['k']:>7.0f}{m['awake']:>7.0f}{m['sleeps']:>6.1f}")
        print()
    print("(توضیح‌شده ۱۰۰٪ = تا کف نویز؛ افت بین دو ستون اول = فراموشی. تعداد مفهوم واقعی ۸ در فاز ۱ و ۱۲ در پایان.)")


def main():
    cfg = load_cfg()
    part_a(cfg)
    part_b(cfg)
    part_c(cfg)


if __name__ == "__main__":
    main()
