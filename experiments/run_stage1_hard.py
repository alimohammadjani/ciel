"""
آزمایش سخت (قدم ۱ و ۲ از نقشه‌ی راه).

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage1_hard

قدم ۱: دنیا رو قدم‌به‌قدم سخت می‌کنه (دسته‌ها نزدیک‌تر و پراکنده‌تر) و می‌بینه کجا خراب می‌شه.
قدم ۲: برای هر سطح سختی، یادگیری از ۱، ۲، ۳ و ۵ نمونه رو می‌سنجه و تشخیص می‌ده
       مشکل از «میانگین بد» بوده یا «پراکندگی بد».

«سختی» = نسبت فاصله‌ی دسته‌ها به پراکندگی داخل دسته (sep). هرچی کمتر، سخت‌تر.
خروجی هم چاپ می‌شه و هم در results/hard_sweep.csv ذخیره می‌شه.
"""
import copy
import csv
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import (load_cfg, stream, cluster_accuracy,   # noqa: E402
                                    familiar_rate)
from ciel.brain import Brain                                              # noqa: E402
from ciel.interfaces import FAMILIAR                                      # noqa: E402
from sim.object_generator import ObjectWorld                              # noqa: E402

# هر سطر: (اسم، proto_scale, spread_min, spread_max). از آسون به سخت.
LEVELS = [
    ("آسون (فعلی)", 1.5, 0.25, 0.60),
    ("متوسط",        1.0, 0.30, 0.80),
    ("نزدیک",        0.7, 0.40, 0.90),
    ("خیلی نزدیک",   0.5, 0.40, 1.00),
    ("همپوشان",      0.4, 0.50, 1.20),
]
SEEDS = (7, 8, 9)      # چند دنیای مختلف؛ تا نتیجه فقط شانسی نباشه
KS = (1, 2, 3, 5)


def separation(world):
    """میانگین فاصله‌ی نزدیک‌ترین دو دسته تقسیم بر اندازه‌ی نویز معمول داخل دسته."""
    P = world.protos
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    np.fill_diagonal(D, np.inf)
    nn = D.min(axis=1).mean()
    noise = np.sqrt(world.input_dim) * world.sigmas.mean()
    return float(nn / noise)


def few_shot(brain, world, cats, others, k):
    """خروجی: (درصد شناسایی، هشدار اشتباه، نسبت پراکندگی تخمینی به واقعی)."""
    hits, falses, ratios = [], [], []
    for c in cats:
        b = copy.deepcopy(brain)
        shown = [world.sample(c)[0] for _ in range(k)]
        for x in shown:
            b.perceive(x)
        b.consolidate()
        cid = b.probe(shown[0]).concept_id
        fresh, _ = world.batch(100, [c])
        hits.append(np.mean([(r := b.probe(x)).mode == FAMILIAR and r.concept_id == cid
                             for x in fresh]))
        falses.append(np.mean([(r := b.probe(x)).mode == FAMILIAR and r.concept_id == cid
                               for x in others]))
        # تشخیص علت: پراکندگی تخمینی مفهوم نسبت به پراکندگی واقعی نمونه‌های تازه
        if cid in b.concepts.concepts:
            Z = b.encoder.encode(fresh)
            true_sp = float(np.sqrt(np.mean(
                np.sum((Z - Z.mean(0)) ** 2, axis=1))))
            ratios.append(b.concepts.spread(cid) / true_sp)
    return (float(np.mean(hits)), float(np.mean(falses)),
            float(np.mean(ratios)) if ratios else float("nan"))


def run_one(cfg, level, seed):
    name, ps, smin, smax = level
    d = cfg["input_dim"]
    kw = dict(proto_scale=ps, spread_range=(smin, smax))
    childhood = ObjectWorld(20, d, seed=1, **kw)
    Xc, _ = childhood.batch(4000)
    world = ObjectWorld(15, d, seed=seed, **kw)
    known, new, few = list(range(0, 8)), list(range(8, 12)), list(range(12, 15))

    brain = Brain(cfg)
    brain.pretrain(Xc)
    X_known, y_known = world.batch(400, known)
    X_new, y_new = world.batch(400, new)

    stream(brain, world, 3000, known)
    r = {"sep": separation(world), "n_concepts": len(brain.concepts)}
    r["acc"] = cluster_accuracy(brain, X_known, y_known)
    # «نمی‌دونم»: آشنا رو آشنا، ناآشنا رو ناآشنا بدونه
    X_unseen, _ = world.batch(300, new)
    r["known_ok"] = familiar_rate(brain, X_known)
    r["unseen_ok"] = 1.0 - familiar_rate(brain, X_unseen)
    # سرعت (چند درصد مسیر سریع) روی یک جریان تازه از دسته‌های آشنا
    probe_known, _ = world.batch(300, known)
    r["fast"] = familiar_rate(brain, probe_known)
    # فراموشی
    stream(brain, world, 1500, new)
    brain.consolidate()
    r["acc_old_after"] = cluster_accuracy(brain, X_known, y_known)
    r["acc_new"] = cluster_accuracy(brain, X_new, y_new)
    r["concepts_after"] = len(brain.concepts)
    # چند نمونه
    others, _ = world.batch(300, known + new)
    for k in KS:
        h, f, ratio = few_shot(brain, world, few, others, k)
        r[f"hit{k}"], r[f"fa{k}"], r[f"spr{k}"] = h, f, ratio
    return r


def main():
    cfg = load_cfg()
    rows = []
    print("سختی ← کم شدن sep یعنی دسته‌ها به هم نزدیک‌تر نسبت به نویزشون.\n")
    hdr = (f"{'سطح':<12}{'sep':>6}{'مفهوم':>7}{'دقت':>6}{'آشنا✓':>7}{'ناآشنا✓':>9}"
           f"{'فراموشی':>9}{'دقت تازه':>10}{'مفهوم نهایی':>12}")
    print(hdr)
    for level in LEVELS:
        res = [run_one(cfg, level, s) for s in SEEDS]
        avg = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
        rows.append((level[0], avg))
        print(f"{level[0]:<12}{avg['sep']:>6.2f}{avg['n_concepts']:>7.1f}"
              f"{100 * avg['acc']:>5.0f}%{100 * avg['known_ok']:>6.0f}%"
              f"{100 * avg['unseen_ok']:>8.0f}%{100 * avg['acc_old_after']:>8.0f}%"
              f"{100 * avg['acc_new']:>9.0f}%{avg['concepts_after']:>12.1f}")

    print("\n=== یادگیری از چند نمونه (قدم ۲) ===")
    print("hit = شناسایی درست؛ fa = هشدار اشتباه؛ spr = پراکندگی تخمینی ÷ واقعی (۱ یعنی عالی)")
    print(f"{'سطح':<12}" + "".join(f"{'k=' + str(k):>22}" for k in KS))
    for name, a in rows:
        print(f"{name:<12}" + "".join(
            f"  hit{100 * a[f'hit{k}']:>3.0f}% fa{100 * a[f'fa{k}']:>3.0f}% spr{a[f'spr{k}']:>4.2f}"
            for k in KS))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", "hard_sweep.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        keys = list(rows[0][1].keys())
        w.writerow(["level"] + keys)
        for name, a in rows:
            w.writerow([name] + [f"{a[k]:.4f}" for k in keys])
    print(f"\nنتیجه‌ها در {path} ذخیره شد.")


if __name__ == "__main__":
    main()
