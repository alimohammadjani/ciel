"""
آزمایش مرحله‌ی ۱: آیا حافظه و تحلیل‌گر سریع واقعاً کار می‌کنن؟

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage1

چهار معیار:
  ۱) سرعت: با تجربه‌ی بیشتر، هزینه‌ی میانگین تحلیل کم می‌شه؟
  ۲) «نمی‌دونم» گفتن: شیء ناآشنا رو از آشنا تشخیص می‌ده؟
  ۳) فراموشی: بعد از یاد گرفتن دسته‌های تازه، دسته‌های قبلی رو هنوز درست می‌شناسه؟
  ۴) یادگیری از چند نمونه: بعد از دیدن ۱ یا ۲ یا ۵ نمونه، نوع تازه رو می‌شناسه؟

برچسب دسته‌ها فقط برای ارزیابی استفاده می‌شه و هرگز به مغز داده نمی‌شه.
"""
import copy
import os
import sys
from collections import Counter

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ciel.brain import Brain                    # noqa: E402
from ciel.interfaces import FAMILIAR            # noqa: E402
from sim.object_generator import ObjectWorld    # noqa: E402


def load_cfg(profile=None):
    """تنظیمات از config/default.yaml. profile (مثلاً "real_images") فایل config/<profile>.yaml رو روش سوار می‌کنه."""
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")
    with open(os.path.join(root, "default.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if profile:
        with open(os.path.join(root, f"{profile}.yaml"), encoding="utf-8") as f:
            cfg.update(yaml.safe_load(f) or {})
    return cfg


def stream(brain, world, n, cats, consolidate_every=200, window=300):
    """n شیء از دسته‌های داده‌شده به مغز نشون می‌ده. خروجی: هزینه‌ی میانگین و درصد مسیر سریع در هر پنجره."""
    costs, fast, rows = [], [], []
    for i in range(1, n + 1):
        x, _ = world.sample(int(world.rng.choice(cats)))
        res = brain.perceive(x)
        costs.append(res.cost)
        fast.append(res.mode == FAMILIAR)
        if i % consolidate_every == 0:
            brain.consolidate()
        if i % window == 0:
            rows.append((brain.t, float(np.mean(costs[-window:])), float(np.mean(fast[-window:]))))
    return rows


def cluster_accuracy(brain, X, y):
    """
    هر مفهوم رو به دسته‌ای نسبت می‌دیم که بیشتر نمونه‌هاش از اونه، بعد درصد درست رو حساب می‌کنیم.
    (فقط برای ارزیابی بیرونی؛ مغز از این نگاشت خبر نداره.)
    """
    ids = np.array([brain.probe(x).concept_id for x in X])
    mapping = {}
    for cid in set(ids.tolist()):
        mapping[cid] = Counter(y[ids == cid].tolist()).most_common(1)[0][0]
    return float(np.mean([mapping[c] == t for c, t in zip(ids, y)]))


def familiar_rate(brain, X):
    return float(np.mean([brain.probe(x).mode == FAMILIAR for x in X]))


def main():
    cfg = load_cfg()
    d = cfg["input_dim"]

    # --- دنیای «کودکی»: اشیای عمومی برای پیش‌آموزش رمزگذار (جدا از دنیای آزمایش) ---
    kw = dict(proto_scale=cfg.get("world_proto_scale", 1.5),
              spread_range=(cfg.get("world_spread_min", 0.25), cfg.get("world_spread_max", 0.6)))
    childhood = ObjectWorld(20, d, seed=1, **kw)
    Xc, _ = childhood.batch(4000)

    # --- دنیای آزمایش: ۸ دسته‌ی اولیه، ۴ دسته‌ی تازه، ۳ دسته برای آزمون چندنمونه‌ای ---
    world = ObjectWorld(15, d, seed=7, **kw)
    known, new, few = list(range(0, 8)), list(range(8, 12)), list(range(12, 15))

    brain = Brain(cfg)
    loss = brain.pretrain(Xc)
    print(f"پیش‌آموزش رمزگذار تموم شد. خطای بازسازی: {loss:.4f}\n")

    X_known, y_known = world.batch(400, known)
    X_new, y_new = world.batch(400, new)

    # ===== معیار ۱: سرعت =====
    print("=== معیار ۱: سرعت (هزینه‌ی میانگین هر شیء؛ تحلیل کامل = %.0f) ===" % cfg["cost_novel"])
    rows = stream(brain, world, 3000, known)
    print(f"{'گام':>6} {'هزینه‌ی میانگین':>16} {'درصد مسیر سریع':>16}")
    for t, c, f in rows:
        print(f"{t:>6} {c:>16.2f} {100 * f:>15.0f}%")
    print(f"تعداد مفهوم‌ها: {len(brain.concepts)} (دسته‌های واقعی: {len(known)})")
    print(f"دقت دسته‌بندی بعد از یادگیری: {100 * cluster_accuracy(brain, X_known, y_known):.0f}%")
    print("(هشدار: هزینه‌ی کم بدون دقت بالا یعنی فروپاشی؛ مغز همه چیز رو «آشنا» می‌دونه ولی همه رو قاطی کرده.)\n")

    # ===== معیار ۲: نمی‌دونم گفتن =====
    print("=== معیار ۲: تشخیص آشنا از ناآشنا ===")
    X_unseen, _ = world.batch(300, new)
    ok_known = familiar_rate(brain, X_known)
    ok_unseen = 1.0 - familiar_rate(brain, X_unseen)
    print(f"اشیای آشنا که «آشنا» تشخیص داده شدن: {100 * ok_known:.0f}%")
    print(f"اشیای ناآشنا که «آشنا نیست» تشخیص داده شدن: {100 * ok_unseen:.0f}%\n")

    # ===== معیار ۳: فراموشی =====
    print("=== معیار ۳: فراموشی ===")
    acc_old_before = cluster_accuracy(brain, X_known, y_known)
    rows2 = stream(brain, world, 1500, new)   # بدترین حالت: فقط دسته‌های تازه دیده می‌شن
    brain.consolidate()
    acc_old_after = cluster_accuracy(brain, X_known, y_known)
    acc_new = cluster_accuracy(brain, X_new, y_new)
    print(f"دقت روی دسته‌های قدیمی، قبل از یادگیری تازه‌ها: {100 * acc_old_before:.0f}%")
    print(f"دقت روی دسته‌های قدیمی، بعد از یادگیری تازه‌ها: {100 * acc_old_after:.0f}%")
    print(f"دقت روی دسته‌های تازه: {100 * acc_new:.0f}%")
    print(f"تعداد مفهوم‌ها: {len(brain.concepts)} (دسته‌های واقعی: {len(known) + len(new)})")
    print("(توجه: رمزگذار منجمده، پس فراموشی اینجا آسونه. آزمون سخت وقتیه که رمزگذار هم یاد بگیره.)\n")

    # ===== معیار ۴: یادگیری از چند نمونه =====
    print("=== معیار ۴: یادگیری از چند نمونه ===")
    others, _ = world.batch(300, known + new)
    print(f"{'تعداد نمونه':>12} {'شناسایی درست':>14} {'هشدار اشتباه':>14}")
    for k in (1, 2, 5):
        hits, falses = [], []
        for c in few:
            b = copy.deepcopy(brain)
            shown = [world.sample(c)[0] for _ in range(k)]
            for x in shown:
                b.perceive(x)
            b.consolidate()
            cid = b.probe(shown[0]).concept_id
            fresh, _ = world.batch(100, [c])
            hits.append(np.mean([(r := b.probe(x)).mode == FAMILIAR and r.concept_id == cid for x in fresh]))
            falses.append(np.mean([(r := b.probe(x)).mode == FAMILIAR and r.concept_id == cid for x in others]))
        print(f"{k:>12} {100 * np.mean(hits):>13.0f}% {100 * np.mean(falses):>13.0f}%")

    print("\nآمار نهایی:", brain.stats())


if __name__ == "__main__":
    main()