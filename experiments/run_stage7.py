"""
آزمایش مرحله‌ی ۷: جداسازی مفهوم + مرور هوشمند در خواب (حذف‌آزمایی).

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage7

همون آزمایش «ج» مرحله‌ی ۶ (۴۰۰۰ گام روی دسته‌های آشنا، بعد ۴۰۰۰ گام فقط روی دسته‌های تازه)، ولی با چهار حالت:
  پایه        مثل مرحله‌ی ۶ (ادغام یک‌طرفه، مرور فقط از رویدادهای واقعی)
  +جداسازی    جداسازی مفهوم در خواب + جلوگیری از ادغام مفهوم‌های با رفتار متفاوت
  +مرور       نمونه‌ی مصنوعی از دانش مفهوم‌ها در خواب
  هر دو       هر دو با هم
سنجه‌ها مثل مرحله‌ی ۶: توضیح‌شده بعد فاز ۱، همون‌ها بعد فاز ۲ (افت = فراموشی)، تازه‌ها، دقت و تعداد مفهوم.
دو ستون تازه: تعداد جداسازی‌ها و تعداد نمونه‌ی مصنوعی مرورشده.
برچسب دسته‌ها فقط برای ارزیابی بیرونیه.

بخش ب) «نویز جداسازی رو خراب نمی‌کنه؟»: مفهوم‌های آسون بعد از زندگی طولانی نباید خرد بشن
         (تعداد مفهوم در سطح آسون با و بدون جداسازی).
"""
import copy
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, cluster_accuracy               # noqa: E402
from experiments.run_stage4 import explained                                 # noqa: E402
from experiments.run_stage6 import LEVELS, SEEDS, SMALL_BUFFER, make, live   # noqa: E402

MODES = [
    ("پایه",      dict(split_enabled=False, merge_behavior_ratio=0.0, pseudo_batches=0, merge_loose_threshold=0.0)),
    ("+جداسازی",  dict(pseudo_batches=0, merge_loose_threshold=0.0)),          # بقیه‌ی تنظیمات از فایل config
    ("+مرور",     dict(split_enabled=False, merge_behavior_ratio=0.0, merge_loose_threshold=0.0)),
    ("هر دو",     dict(merge_loose_threshold=0.0)),
    ("+ادغام رفتارمحور", dict(split_enabled=False, merge_behavior_ratio=0.0, pseudo_batches=0)),
    ("همه",       dict()),                                                      # جداسازی + مرور + ادغام رفتارمحور
]


def run(cfg, level, seed, over):
    c = copy.deepcopy(cfg)
    c.update(over)
    world, ag = make(c, level, seed, wm_kw=dict(buffer_size=SMALL_BUFFER))
    rng = np.random.default_rng(seed)
    known, new = list(range(8)), list(range(8, 12))
    floor = world.out_noise ** 2
    live(ag, world, known, 4000, rng)
    e1 = explained(ag.wm, world, ag.brain, known, floor)
    X, y = world.batch(400, known)
    acc, k = cluster_accuracy(ag.brain, X, y), len(ag.brain.concepts)
    live(ag, world, new, 4000, rng)
    e2_old = explained(ag.wm, world, ag.brain, known, floor)
    e2_new = explained(ag.wm, world, ag.brain, new, floor)
    X, y = world.batch(600, known + new)
    return dict(e1=e1, e2_old=e2_old, e2_new=e2_new, acc=acc, k=k,
                acc_end=cluster_accuracy(ag.brain, X, y), k_end=len(ag.brain.concepts),
                split=ag.sleeper.total["split"], pseudo=ag.sleeper.total["pseudo"])


def part_a(cfg, seeds=SEEDS):
    print("الف) حذف‌آزمایی (۸۰۰۰ گام؛ ۴۰۰۰ دسته‌های آشنا، بعد ۴۰۰۰ دسته‌های تازه)؛ میانگین بذرها\n")
    print(f"{'سطح':<8}{'حالت':<18}{'توضیح‌شده ۱':>12}{'همون‌ها بعد ۲':>15}{'تازه‌ها':>9}"
          f"{'دقت ۱':>7}{'مفهوم ۱':>9}{'دقت آخر':>9}{'مفهوم آخر':>11}{'جداسازی':>9}{'مصنوعی':>8}")
    for level in LEVELS:
        for name, over in MODES:
            rs = [run(cfg, level, s, over) for s in seeds]
            m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            print(f"{level[0]:<8}{name:<18}{100 * m['e1']:>11.0f}%{100 * m['e2_old']:>14.0f}%{100 * m['e2_new']:>8.0f}%"
                  f"{100 * m['acc']:>6.0f}%{m['k']:>9.1f}{100 * m['acc_end']:>8.0f}%{m['k_end']:>11.1f}"
                  f"{m['split']:>9.1f}{m['pseudo']:>8.0f}")
        print()
    print("(توضیح‌شده ۱۰۰٪ = تا کف نویز؛ افت بین «توضیح‌شده ۱» و «همون‌ها بعد ۲» = فراموشی.\n"
          " تعداد مفهوم واقعی: ۸ بعد از فاز ۱ و ۱۲ در پایان.)\n")


def part_b(cfg, seeds=SEEDS):
    print("ب) جداسازی مفهوم‌های سالم رو خرد نمی‌کنه؟ (سطح آسون، ۸۰۰۰ گام روی ۸ دسته، تعداد واقعی = ۸)\n")
    print(f"{'حالت':<18}{'مفهوم':>8}{'جداسازی':>9}")
    for name, over in (MODES[0], MODES[3], MODES[5]):
        ks, sp = [], []
        for seed in seeds:
            c = copy.deepcopy(cfg)
            c.update(over)
            world, ag = make(c, LEVELS[0], seed)
            live(ag, world, list(range(8)), 8000, np.random.default_rng(seed))
            ks.append(len(ag.brain.concepts))
            sp.append(ag.sleeper.total["split"])
        print(f"{name:<18}{np.mean(ks):>8.1f}{np.mean(sp):>9.1f}")
    print()


def main():
    cfg = load_cfg()
    part_a(cfg)
    part_b(cfg)


if __name__ == "__main__":
    main()
