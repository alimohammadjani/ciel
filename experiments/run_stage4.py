"""
آزمایش مرحله‌ی ۴: کنجکاوی. مغز خودش کار انتخاب می‌کنه.

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage4

سه سیاست انتخاب کار با بودجه‌ی یکسان (همه از همون مغز و دنیای شروع می‌شن):
  random    تصادفی (خط پایه)
  surprise  همیشه کاری که بیشترین خطای پیش‌بینی (تعجب) رو داره
  progress  کنجکاوی: کاری که پیشرفت یادگیریش بیشتره (+ پاداش کوچک برای کارهای کم‌امتحان‌شده)

سنجه‌ها:
  سهم نویز      چند درصد گام‌ها صرف «تکون دادن» (نویز خالص) شد. (تصادفی ≈ ۲۵٪)
  توضیح‌شده ۱   بعد از فاز ۱ (فقط دسته‌های آشنا) روی اشیای تازه‌ی همون دسته‌ها. ۱۰۰٪ = تا کف نویز.
  توضیح‌شده ۲   بعد از فاز ۲ (دسته‌های تازه وارد می‌شن) روی دسته‌های تازه.
"""
import copy
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, stream                         # noqa: E402
from experiments.run_stage1_hard import separation                           # noqa: E402
from experiments.run_stage3 import collect, PRED_ACTIONS                     # noqa: E402
from ciel.brain import Brain                                                 # noqa: E402
from ciel.drives import CuriosityDrive                                       # noqa: E402
from ciel.world_model import WorldModel                                      # noqa: E402
from sim.action_world import ActionWorld, NOISE_ACTION                       # noqa: E402
from sim.object_generator import ObjectWorld                                 # noqa: E402

POLICIES = ("random", "surprise", "progress")
DRIVE_KW = {}      # تنظیمات اضافه‌ی کنجکاوی (مثلاً mastery=0.1)
SEEDS = (7, 8, 9)
PHASE1, PHASE2 = 3000, 1500
LEVELS = [
    ("آسون",  1.5, 0.25, 0.60),
    ("متوسط", 1.0, 0.30, 0.80),
    ("نزدیک", 0.7, 0.40, 0.90),
]


def explained(wm, world, brain, cats, floor):
    Z, A, Y, _ = collect(world, brain, cats, 300)
    err = np.mean([wm.error_on(Z[A == a], A[A == a], Y[A == a]) for a in PRED_ACTIONS])
    base = np.mean([((Y[A == a] - Y[A == a].mean(0)) ** 2).mean() for a in PRED_ACTIONS])
    return float(np.clip((base - err) / (base - floor), -1, 1))


def interact(brain, world, wm, drive, cats, steps, rng):
    noise = 0
    for _ in range(steps):
        c = int(rng.choice(cats))
        x, _ = world.sample(c)
        r = brain.perceive(x)
        a = drive.choose(r.concept_id)
        noise += (a == NOISE_ACTION)
        wm.observe(r.z, a, world.outcome(c, a), concept_id=r.concept_id)
    return noise / steps


def run_one(cfg, level, seed):
    name, ps, smin, smax = level
    d = cfg["input_dim"]
    kw = dict(proto_scale=ps, spread_range=(smin, smax))
    Xc, _ = ObjectWorld(20, d, seed=1, **kw).batch(4000)
    world0 = ActionWorld(15, d, seed=seed, **kw)
    known, new = list(range(0, 8)), list(range(8, 12))
    brain0 = Brain(cfg)
    brain0.pretrain(Xc)
    stream(brain0, world0, 3000, known)
    floor = world0.out_noise ** 2
    out = {"sep": separation(world0)}
    for pol in POLICIES:
        brain, world = copy.deepcopy(brain0), copy.deepcopy(world0)
        wm = WorldModel(cfg["concept_dim"], world.n_actions, world.out_dim, seed=seed)
        # بذر جدا از rng انتخاب شیء؛ بذر یکسان باعث می‌شد کار و دسته با هم همبسته بشن
        drive = CuriosityDrive(world.n_actions, wm.tracker, mode=pol, seed=seed + 1000,
                              **(DRIVE_KW if pol == "progress" else {}))
        rng = np.random.default_rng(seed)
        n1 = interact(brain, world, wm, drive, known, PHASE1, rng)
        e1 = explained(wm, world, brain, known, floor)
        n2 = interact(brain, world, wm, drive, known + new, PHASE2, rng)
        e2 = explained(wm, world, brain, new, floor)
        out[pol] = dict(noise=(n1 * PHASE1 + n2 * PHASE2) / (PHASE1 + PHASE2), e1=e1, e2=e2)
    return out


def main():
    cfg = load_cfg()
    print("سهم نویز = درصد گام‌هایی که صرف نویز خالص شد (تصادفی ≈ ۲۵٪). توضیح‌شده ۱۰۰٪ = تا کف نویز.\n")
    print(f"{'سطح':<8}{'سیاست':<10}{'سهم نویز':>10}{'توضیح‌شده ۱ (آشنا)':>20}{'توضیح‌شده ۲ (تازه)':>20}")
    for level in LEVELS:
        rs = [run_one(cfg, level, s) for s in SEEDS]
        for pol in POLICIES:
            m = {k: float(np.mean([r[pol][k] for r in rs])) for k in ("noise", "e1", "e2")}
            print(f"{level[0]:<8}{pol:<10}{100 * m['noise']:>9.0f}%{100 * m['e1']:>19.0f}%{100 * m['e2']:>19.0f}%")
        print()


if __name__ == "__main__":
    main()