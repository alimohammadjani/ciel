"""
جاروب مرحله‌ی ۹: کدوم تنظیم، مفهوم‌های عکس واقعی رو درست‌تر می‌کنه؟

اجرا (از پوشه‌ی اصلی پروژه):
    python -m experiments.sweep_stage9            # همه‌ی ردیف‌ها، هر کدوم توی یک پروسه‌ی جدا (حافظه جمع نشه)
    python -m experiments.sweep_stage9 --one 3    # فقط ردیف ۳ (از ۰)

هر ردیف یک زندگی ۸۰۰۰ گامی با بذر ۷ روی هر ۱۰ دسته‌ست، یک بار با نتیجه‌ی متمایز برای هر دسته («م») و یک بار با نتیجه‌ی نزدیک
برای دسته‌های شبیه («ش»). همه‌ی ردیف‌ها سقف پراکندگی و پاک‌سازی ریزها رو دارن؛ فرقشون تقسیم چندتایی، محافظ مفهوم درهم و ادغام بازه.

ستون‌ها:
  دقت        مثل قبل (هر مفهوم ← دسته‌ی اکثر اعضاش). با مفهوم‌های ریز زیاد، بالا می‌ره بدون اینکه واقعاً بهتر باشه.
  دقت جدی    فقط مفهوم‌های «جدی» (حداقل ۳۰ عضو) حساب می‌شن؛ عکسی که به مفهوم ریز برسه غلط حساب می‌شه. منصفانه‌تره.
  مفهوم      تعداد همه‌ی مفهوم‌ها / مفهوم‌های جدی (باید نزدیک ۱۰ باشه)
  بزرگ‌ترین  سهم عکس‌های آزمون که به بزرگ‌ترین مفهوم می‌رسن و خلوصش
  تقسیم/ادغام/پاک/چندتایی   چند بار در خواب مفهومی شکسته شد / ادغام شد (ادغام باز هم اینجاست) / ریز پاک شد / که چندبار از شکستن‌ها چندتایی بود
  تقسیم‌پذیری  «تجربه‌ی کامل بزرگ‌ترین مفهوم / کاهش خطای نتیجه با تقسیمش»؛ تقسیم وقتی انجام می‌شه که این ≥ ۰٫۲۵ باشه
  گفتن، غلط، فهمیدن   مثل مرحله‌ی ۸
"""
import copy
import os
import subprocess
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, cluster_accuracy        # noqa: E402
from experiments.run_stage8 import life, evaluate, P_SAY             # noqa: E402
from experiments.run_stage9 import OVER, make                         # noqa: E402
from ciel.split import _holdout_gain                                  # noqa: E402
from sim.real_world import load_fashion_mnist                         # noqa: E402
from sim.teacher import Teacher                                       # noqa: E402

SEED = 7
CLASSES = list(range(10))
NO_LOOSE = dict(merge_loose_threshold=0)
BASE = dict(spread_cap=1.5, junk_n=4, junk_age=1000)
MULTI = dict(split_multiway=True)
GUARD = dict(mixed_guard_ratio=8.0)
VARIANTS = [
    ("قبل (سقف+پاک‌سازی)", BASE),
    ("+ تقسیم چندتایی", {**BASE, **MULTI}),
    ("+ محافظ", {**BASE, **GUARD}),
    ("+ هر دو", {**BASE, **MULTI, **GUARD}),
    ("هر دو، بدون ادغام باز", {**BASE, **MULTI, **GUARD, **NO_LOOSE}),
]
MODES = [("م", False), ("ش", True)]      # نتیجه‌ی متمایز / شبیه‌ها نتیجه‌ی نزدیک
JOBS = [(f"{name} [{tag}]", over, similar) for tag, similar in MODES for name, over in VARIANTS]
HEADER = (f"{'تنظیم':<30}{'دقت':>6}{'دقت جدی':>9}{'مفهوم':>10}{'بزرگ‌ترین':>14}"
          f"{'تقسیم/ادغام/پاک/چندتایی':>26}{'تقسیم‌پذیری':>14}{'گفتن':>7}{'غلط':>6}{'فهمیدن':>9}")


def run(base_cfg, data, over, similar=False, steps=8000):
    cfg = copy.deepcopy(base_cfg)
    cfg.update(over)
    world, test, ag = make(cfg, data, CLASSES, "all", SEED, similar)
    teacher = Teacher(len(CLASSES), seed=SEED, **P_SAY)
    life(ag, world, teacher, CLASSES, steps, np.random.default_rng(SEED))
    r = evaluate(ag, test, teacher, CLASSES)
    X, y = test.batch(1000)
    ids = np.array([ag.brain.probe(x).concept_id for x in X])
    cm = ag.brain.concepts.concepts
    big_id, big_cnt = Counter(ids.tolist()).most_common(1)[0]
    purity = Counter(y[ids == big_id].tolist()).most_common(1)[0][1] / big_cnt
    serious = {cid for cid, c in cm.items() if c.n >= 30}
    maj = {cid: Counter(y[ids == cid].tolist()).most_common(1)[0][0] for cid in set(ids.tolist())}
    acc_serious = float(np.mean([(i in serious) and maj[i] == t for i, t in zip(ids, y)]))
    # بزرگ‌ترین مفهوم (بر اساس تعداد عضو واقعی) چقدر قابل تقسیم به نظر می‌رسه؟
    ep = ag.brain.episodic
    top = max(cm, key=lambda c: cm[c].n)
    idx = np.flatnonzero(ep.used & (ep.concept == top) & ep.has_exp)
    gain = None
    if len(idx) >= 24:
        gain = _holdout_gain(np.asarray(ep.z[idx], np.float64), ep.action[idx],
                             np.asarray(ep.outcome[idx], np.float64), ag.brain.concepts.n_actions,
                             np.random.default_rng(0), 12)
    r.update(acc=cluster_accuracy(ag.brain, X, y), acc_serious=acc_serious, k=len(cm), k_real=len(serious),
             big_share=big_cnt / len(X), big_purity=purity, n_exp=len(idx), gain=gain,
             split=ag.sleeper.total["split"], merged=ag.sleeper.total["merged"], pruned=ag.brain.pruned,
             multiway=ag.brain.multiway)
    return r


def row(name, r):
    g = f"{r['n_exp']}/" + ("-" if r["gain"] is None else f"{r['gain']:.2f}")
    return (f"{name:<30}{100 * r['acc']:>5.0f}%{100 * r['acc_serious']:>8.0f}%{r['k']:>6}/{r['k_real']:<3}"
            f"{100 * r['big_share']:>8.0f}% ({100 * r['big_purity']:.0f}%)"
            f"{r['split']:>6}/{r['merged']}/{r['pruned']}/{r['multiway']:<4}{g:>12}"
            f"{100 * r['correct']:>7.0f}%{100 * r['wrong']:>5.0f}%{100 * r['understand']:>8.0f}%")


def main():
    if "--one" in sys.argv:
        i = int(sys.argv[sys.argv.index("--one") + 1])
        cfg = load_cfg()
        cfg.update(OVER)
        data = load_fashion_mnist(os.path.join(ROOT, "data", "fashion_mnist"))
        name, over, similar = JOBS[i]
        t0 = time.time()
        r = run(cfg, data, over, similar)
        print(row(name, r) + f"   ({time.time() - t0:.0f} ثانیه)", flush=True)
        return
    print(HEADER, flush=True)
    for i in range(len(JOBS)):
        subprocess.run([sys.executable, "-m", "experiments.sweep_stage9", "--one", str(i)], cwd=ROOT)
    print("\n(هدف: دقت جدی بالاتر، مفهوم جدی نزدیک ۱۰، بزرگ‌ترین مفهوم کوچک‌تر و خالص‌تر.)")


if __name__ == "__main__":
    main()
