"""
تشخیص مرحله‌ی ۹: مشکل از رمزگذاره یا از ساخت مفهوم؟

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.diag_stage9

بخش الف) سقف رمزگذار: نزدیک‌ترین «میانگین دسته» توی فضای مفهوم (با برچسب واقعی، فقط برای سنجش).
         مقایسه با همون روش روی پیکسل خام و روی ۳۲ مؤلفه‌ی PCA (یه کدگذاری خطی هم‌اندازه).
         اگه رمزگذار از PCA خیلی بدتره، مشکل از رمزگذاره؛ اگه نزدیکه، مشکل از ساخت مفهومه.
بخش ب) بعد از ۸۰۰۰ گام زندگی (هر ۱۰ دسته، بذر ۷): جدول مفهوم‌ها (بزرگ‌ترین‌ها اول):
         اندازه، پراکندگی، خلوص (چند درصد عضوها از دسته‌ی اصلی‌ان) و دسته‌ی اصلی و دومی.
         و اینکه عکس‌های آزمون چند درصدشون «آشنا / نیمه‌آشنا / ناآشنا» تحلیل می‌شن.
"""
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg                           # noqa: E402
from experiments.run_stage8 import life, P_SAY                        # noqa: E402
from experiments.run_stage9 import OVER, make                         # noqa: E402
from sim.real_world import load_fashion_mnist, NAMES                  # noqa: E402
from sim.teacher import Teacher                                       # noqa: E402

SEED = 7
CLASSES = list(range(10))


def class_mean_acc(Ftr, ytr, Fte, yte):
    means = np.stack([Ftr[ytr == c].mean(0) for c in CLASSES])
    d = ((Fte[:, None, :] - means[None]) ** 2).sum(2)
    return float((d.argmin(1) == yte).mean())


def part_a(cfg, data):
    Xtr, ytr, Xte, yte = data
    world, test, ag = make(cfg, data, CLASSES, "all", SEED)
    Xl, yl = Xtr[10000:16000], ytr[10000:16000]
    Xt, yt = Xte[:2000], yte[:2000]
    Zl, Zt = ag.brain.encoder.encode(Xl), ag.brain.encoder.encode(Xt)
    pre = Xtr[:6000]
    mu = pre.mean(0)
    _, _, vt = np.linalg.svd(pre - mu, full_matrices=False)
    P = vt[:cfg["concept_dim"]].T
    print("الف) سقف رمزگذار (نزدیک‌ترین میانگین دسته با برچسب واقعی، روی عکس‌های آزمون)\n")
    print(f"  پیکسل خام (۷۸۴)            {100 * class_mean_acc(Xl, yl, Xt, yt):>4.0f}%")
    print(f"  PCA به {cfg['concept_dim']} بُعد            {100 * class_mean_acc((Xl - mu) @ P, yl, (Xt - mu) @ P, yt):>4.0f}%")
    print(f"  رمزگذار Ciel ({cfg['concept_dim']} بُعد)      {100 * class_mean_acc(Zl, yl, Zt, yt):>4.0f}%\n")
    return world, test, ag


def part_b(cfg, data, world, test, ag):
    teacher = Teacher(len(CLASSES), seed=SEED, **P_SAY)
    life(ag, world, teacher, CLASSES, 8000, np.random.default_rng(SEED))
    X, y = test.batch(1000)
    res = [ag.brain.probe(x) for x in X]
    ids = np.array([r.concept_id for r in res])
    modes = Counter(r.mode for r in res)
    cm = ag.brain.concepts.concepts
    print(f"ب) بعد از ۸۰۰۰ گام: {len(cm)} مفهوم (واقعی: ۱۰)، {len(ag.brain.pending)} مورد معلق\n")
    print(f"  عکس‌های آزمون: " + "، ".join(f"{k} {v / 10:.0f}%" for k, v in modes.most_common()) + "\n")
    print(f"{'مفهوم':>6}{'n':>7}{'پراکندگی':>10}{'آزمون':>7}{'خلوص':>7}   اصلی / دومی")
    rows = []
    for cid, c in cm.items():
        m = ids == cid
        if m.sum() == 0:
            rows.append((c.n, cid, c.ssq / max(c.n, 1), 0, 0.0, "-", "-"))
            continue
        cnt = Counter(y[m].tolist()).most_common(2)
        second = NAMES[cnt[1][0]] if len(cnt) > 1 else "-"
        rows.append((c.n, cid, c.ssq / max(c.n, 1), int(m.sum()), cnt[0][1] / m.sum(), NAMES[cnt[0][0]], second))
    for n, cid, sp, tn, pur, main, second in sorted(rows, reverse=True):
        print(f"{cid:>6}{n:>7}{sp:>10.2f}{tn:>7}{100 * pur:>6.0f}%   {main} / {second}")
    print("\n(تعداد زیاد مفهوم‌های کوچیک = ریزشدن بیش‌ازحد؛ چند مفهوم بزرگ با خلوص پایین = مفهوم‌های درهم.)")


def main():
    cfg = load_cfg()
    cfg.update(OVER)
    data = load_fashion_mnist(os.path.join(ROOT, "data", "fashion_mnist"))
    world, test, ag = part_a(cfg, data)
    part_b(cfg, data, world, test, ag)


if __name__ == "__main__":
    main()
