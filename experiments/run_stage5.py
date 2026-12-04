"""
آزمایش مرحله‌ی ۵: مفهوم از روی رفتار + سرعت یادگیری.

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage5

بخش الف) دقت دسته‌بندی: مفهوم‌های ظاهری مرحله‌ی ۱ در برابر خوشه‌بندی رفتاری (refine.py)،
         با چند مقدار noise_mult. «خوشه» باید حدود ۸ باشه (۸ دسته‌ی واقعی)؛ خیلی بیشتر یعنی
         ریزتر از لازم (ولی اگه دقت ۱۰۰٪ باشه، خالصه و بعداً می‌شه ادغامش کرد).
بخش ب) سرعت یادگیری: بعد از چند گام تعامل، مدل دنیا اشیای تازه رو تا ۹۰٪ «توضیح‌شده» پیش‌بینی می‌کنه؟
         (کنجکاوی در برابر تصادفی؛ زمان واقعی دیواره هم چاپ می‌شه.)
برچسب دسته فقط برای ارزیابی بیرونیه.
"""
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, stream, cluster_accuracy      # noqa: E402
from experiments.run_stage3 import collect, PRED_ACTIONS                    # noqa: E402
from experiments.run_stage4 import explained, interact                      # noqa: E402
from experiments.run_stage1_hard import separation                          # noqa: E402
from ciel.brain import Brain                                                # noqa: E402
from ciel.drives import CuriosityDrive                                      # noqa: E402
from ciel.refine import behavior_profile, noise_scale, cluster_behavior     # noqa: E402
from ciel.world_model import WorldModel                                     # noqa: E402
from sim.action_world import ActionWorld                                    # noqa: E402
from sim.object_generator import ObjectWorld                                # noqa: E402

SEEDS = (7, 8, 9)
MULTS = (0.8, 1.2, 1.8, 2.4)
STEPS, CHUNK = 4000, 500
LEVELS = [
    ("آسون",    1.5, 0.25, 0.60),
    ("متوسط",   1.0, 0.30, 0.80),
    ("نزدیک",   0.7, 0.40, 0.90),
    ("همپوشان", 0.5, 0.40, 1.00),
]


def purity_accuracy(labels, y):
    m = {c: Counter(y[labels == c].tolist()).most_common(1)[0][0] for c in set(labels.tolist())}
    return float(np.mean([m[c] == t for c, t in zip(labels, y)]))


def run_one(cfg, level, seed, policy):
    name, ps, smin, smax = level
    d = cfg["input_dim"]
    kw = dict(proto_scale=ps, spread_range=(smin, smax))
    Xc, _ = ObjectWorld(20, d, seed=1, **kw).batch(4000)
    world = ActionWorld(15, d, seed=seed, **kw)
    known = list(range(8))
    brain = Brain(cfg)
    brain.pretrain(Xc)
    stream(brain, world, 3000, known)
    wm = WorldModel(cfg["concept_dim"], world.n_actions, world.out_dim, seed=seed)
    drive = CuriosityDrive(world.n_actions, wm.tracker, mode=policy, seed=seed + 1000)
    rng = np.random.default_rng(seed)
    floor = world.out_noise ** 2
    first90, t0 = None, time.perf_counter()
    for i in range(STEPS // CHUNK):
        interact(brain, world, wm, drive, known, CHUNK, rng)
        if first90 is None and explained(wm, world, brain, known, floor) >= 0.9:
            first90 = (i + 1) * CHUNK
    wall = time.perf_counter() - t0
    res = {"first90": first90 if first90 is not None else STEPS * 2, "wall": wall}
    if policy == "progress":
        X, y = world.batch(400, known)
        Z = brain.encoder.encode(X)
        res["appearance_acc"] = cluster_accuracy(brain, X, y)
        res["appearance_k"] = len(brain.concepts)
        Zc, Ac, Yc, _ = collect(world, brain, known, 200)
        scale = noise_scale(wm, Zc, Ac, Yc, PRED_ACTIONS)
        E = behavior_profile(wm, Z, PRED_ACTIONS)
        for m in MULTS:
            lab, k = cluster_behavior(E, scale, noise_mult=m)
            res[f"acc{m}"], res[f"k{m}"] = purity_accuracy(lab, y), k
    return res


def main():
    cfg = load_cfg()
    print("الف) دقت دسته‌بندی (۸ دسته‌ی واقعی). ظاهری = مفهوم‌های مرحله‌ی ۱؛ رفتاری = refine.py\n")
    print(f"{'سطح':<9}{'sep':>6}{'ظاهری':>12}" + "".join(f"{'رفتاری m=' + str(m):>16}" for m in MULTS))
    speed = {}
    for level in LEVELS:
        rs = [run_one(cfg, level, s, "progress") for s in SEEDS]
        rr = [run_one(cfg, level, s, "random") for s in SEEDS]
        sep = separation(ActionWorld(15, cfg["input_dim"], seed=7, proto_scale=level[1],
                                     spread_range=(level[2], level[3])))
        avg = lambda k, rs=rs: float(np.mean([r[k] for r in rs]))
        line = f"{level[0]:<9}{sep:>6.2f}{100 * avg('appearance_acc'):>6.0f}%/{avg('appearance_k'):>2.0f}  "
        for m in MULTS:
            line += f"{100 * avg(f'acc{m}'):>8.0f}%/{avg(f'k{m}'):>2.0f}     "
        print(line)
        speed[level[0]] = (np.mean([r["first90"] for r in rs]), np.mean([r["first90"] for r in rr]),
                           np.mean([r["wall"] for r in rs]))
    print("\n(فرمت: دقت/تعداد خوشه)")
    print("\nب) سرعت یادگیری: گام‌های لازم تا ۹۰٪ توضیح‌شده (عدد ≥ " + str(STEPS * 2) +
          " یعنی تا پایان به ۹۰٪ نرسید)\n")
    print(f"{'سطح':<9}{'کنجکاوی':>10}{'تصادفی':>10}{'زمان دیواره (ثانیه)':>22}")
    for name, (a, b, w) in speed.items():
        print(f"{name:<9}{a:>10.0f}{b:>10.0f}{w:>22.1f}")


if __name__ == "__main__":
    main()
