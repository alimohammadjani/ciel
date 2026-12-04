"""
آزمایش مرحله‌ی ۹: عکس واقعی (Fashion-MNIST) به‌جای بردار ساختگی.

اجرا (از پوشه‌ی اصلی پروژه):
    python -m experiments.run_stage9           # کامل (۳ بذر، ۸۰۰۰ گام)، با تقسیم چندتایی و محافظ مفهوم درهم
    python -m experiments.run_stage9 --quick   # سریع (۱ بذر، ۳۰۰۰ گام) برای اولین امتحان
    python -m experiments.run_stage9 --old     # بدون تقسیم چندتایی و محافظ (برای مقایسه‌ی قبل و بعد)

بار اول عکس‌ها رو توی data/fashion_mnist دانلود می‌کنه (حدود ۳۰ مگ).

سؤال اصلی: مفهوم‌ها با عکس واقعی هم درست ساخته می‌شن؟ مغز هیچ برچسبی نمی‌بینه؛
فقط معلمِ کم‌حرف اسم می‌گه (مثل مرحله‌ی ۸). ارزیابی روی عکس‌های مجموعه‌ی آزمون انجام می‌شه که مغز هیچ‌وقت ندیده.

چهار حالت:
  ۶ دسته‌ی متمایز، رمزگذار اون دسته‌ها رو هیچ‌وقت ندیده   (پیش‌آموزش فقط روی ۴ دسته‌ی دیگه؛ سخت‌ترین و واقعی‌ترین)
  ۶ دسته‌ی متمایز، رمزگذار همه رو دیده                      (پیش‌آموزش روی عکس‌های بدون برچسب از همه‌ی دسته‌ها)
  هر ۱۰ دسته                                                 (شامل تی‌شرت/پیراهن/پلیور/کت که حتی برای آدم هم شبیه‌ان)
  هر ۱۰ دسته، شبیه‌ها نتیجه‌ی نزدیک                          (تی‌شرت/پلیور/کت/پیراهن و صندل/کفش‌ورزشی/بوت نتیجه‌های تقریباً یکسان
                                                              دارن؛ در حالت عادی جدول نتیجه برای هر دسته منحصربه‌فرده و عملاً برچسب پنهانه)

سنجه‌ها:
  دقت       هر مفهوم به دسته‌ای نسبت داده می‌شه که بیشتر عضوهاش از اونه؛ درصد درست (روی عکس‌های آزمون)
  جدی       مثل دقت، ولی فقط مفهوم‌های «جدی» (حداقل ۳۰ عضو) حساب می‌شن؛ عکسی که به مفهوم ریز برسه غلط حساب می‌شه
  مرجع      دقت نزدیک‌ترین «میانگین دسته» روی پیکسل خام، با برچسب‌های واقعی (فقط برای مقایسه؛ مغز اینو نداره)
  مفهوم     تعداد همه‌ی مفهوم‌ها / مفهوم‌های جدی (تعداد واقعی = تعداد دسته‌ها)
  تقسیم     چند بار مفهومی در خواب شکسته شد / که چندبار از اون‌ها تقسیم چندتایی بود
  گفتن / ساکت / غلط / فهمیدن / پرسید   مثل مرحله‌ی ۸
"""
import copy
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, cluster_accuracy        # noqa: E402
from experiments.run_stage6 import SEEDS                              # noqa: E402
from experiments.run_stage8 import life, evaluate, P_SAY              # noqa: E402
from ciel.agent import Agent                                          # noqa: E402
from sim.real_world import RealWorld, load_fashion_mnist, NAMES, SIMILAR_GROUPS   # noqa: E402
from sim.teacher import Teacher                                       # noqa: E402

# عکس ۷۸۴ تاست، پس رمزگذار باید بزرگ‌تر از حالت ساختگی (۳۲ ورودی) باشه
OVER = dict(input_dim=784, concept_dim=32, encoder_hidden=256, encoder_epochs=40)
# قابلیت‌های تازه (مرحله‌ی ۹ و ۱۰): تقسیم چندتایی بر اساس رفتار + محافظ مفهوم درهم + پخش اسم‌ها بر اساس شاهد موقع تقسیم. با --old خاموش می‌شن.
NEW = dict(split_multiway=True, mixed_guard_ratio=8.0, split_words="evidence")
N_PRETRAIN = 10000          # عکس‌های بدون برچسبِ «کودکی» (جدا از عکس‌های زندگی و آزمون)
N_PRETRAIN_USED = 6000
SETS = [   # (اسم، دسته‌ها، پیش‌آموزش، شبیه‌ها نتیجه‌ی نزدیک؟)
    ("۶ متمایز، رمزگذار ندیده", [0, 1, 3, 5, 8, 9], "others", False),
    ("۶ متمایز، رمزگذار دیده",  [0, 1, 3, 5, 8, 9], "all", False),
    ("هر ۱۰ دسته",              list(range(10)),    "all", False),
    ("هر ۱۰، شبیه‌ها نزدیک",     list(range(10)),    "all", True),
]


def make(cfg, data, classes, mode, seed, similar=False, pre_only=None):
    """pre_only: اگه داده بشه، پیش‌آموزش فقط روی عکس‌های بدون برچسبِ همین دسته‌ها انجام می‌شه (برای مرحله‌ی ۱۰)."""
    Xtr, ytr, Xte, yte = data
    pre_X, pre_y = Xtr[:N_PRETRAIN], ytr[:N_PRETRAIN]
    if pre_only is not None:
        pre_X = pre_X[np.isin(pre_y, pre_only)]
    elif mode == "others":        # برچسب فقط برای کنار گذاشتن این دسته‌ها از پیش‌آموزشه (چیدمان آزمایش)
        pre_X = pre_X[~np.isin(pre_y, classes)]
    pre_X = pre_X[:N_PRETRAIN_USED]
    world = RealWorld(Xtr[N_PRETRAIN:], ytr[N_PRETRAIN:], classes, seed=seed,
                      similar_groups=SIMILAR_GROUPS if similar else None)
    test = world.view(Xte, yte)
    agent = Agent(cfg, world.n_actions, world.out_dim, seed=seed)
    agent.pretrain(pre_X)
    return world, test, agent


def pixel_reference(world, test, n=1000):
    """نزدیک‌ترین میانگین دسته روی پیکسل خام (با برچسب واقعی). فقط برای مقایسه."""
    means = np.stack([world.class_images(c).mean(0) for c in range(world.n_categories)])
    X, y = test.batch(n)
    d = ((X[:, None, :] - means[None]) ** 2).sum(2)
    return float((d.argmin(1) == y).mean())


def serious_accuracy(ag, X, y, min_n=30):
    """دقت فقط با مفهوم‌های جدی: عکسی که به مفهوم ریز (کم‌تر از min_n عضو) برسه غلط حساب می‌شه."""
    cm = ag.brain.concepts.concepts
    ids = np.array([ag.brain.probe(x).concept_id for x in X])
    serious = {cid for cid, c in cm.items() if c.n >= min_n}
    maj = {cid: Counter(y[ids == cid].tolist()).most_common(1)[0][0] for cid in set(ids.tolist())}
    return float(np.mean([(i in serious) and maj[i] == t for i, t in zip(ids, y)])), len(serious)


def per_class(ag, X, y, classes):
    """برای هر دسته: دقت و اینکه بیشتر با کدوم دسته قاطی می‌شه."""
    ids = np.array([ag.brain.probe(x).concept_id for x in X])
    maj = {cid: Counter(y[ids == cid].tolist()).most_common(1)[0][0] for cid in set(ids.tolist())}
    pred = np.array([maj[i] for i in ids])
    rows = []
    for c in range(len(classes)):
        m = y == c
        wrong = Counter(pred[m & (pred != c)].tolist()).most_common(1)
        rows.append((NAMES[classes[c]], float((pred[m] == c).mean()),
                     NAMES[classes[wrong[0][0]]] if wrong else "-"))
    return rows


def run(cfg, data, classes, mode, similar, seed, steps):
    world, test, ag = make(cfg, data, classes, mode, seed, similar)
    teacher = Teacher(len(classes), seed=seed, **P_SAY)
    cats = list(range(len(classes)))
    life(ag, world, teacher, cats, steps, np.random.default_rng(seed))
    r = evaluate(ag, test, teacher, cats)
    X, y = test.batch(600)
    acc_s, k_real = serious_accuracy(ag, X, y)
    r.update(acc=cluster_accuracy(ag.brain, X, y), acc_serious=acc_s, k=len(ag.brain.concepts), k_real=k_real,
             ref=pixel_reference(world, test), asked=ag.asked,
             split=ag.sleeper.total["split"], multiway=ag.brain.multiway)
    r["detail"] = per_class(ag, X, y, classes)
    return r


def main():
    quick, old = "--quick" in sys.argv, "--old" in sys.argv
    seeds, steps = (SEEDS[:1], 3000) if quick else (SEEDS, 8000)
    cfg = load_cfg()
    cfg.update(OVER)
    if not old:
        cfg.update(NEW)
    data = load_fashion_mnist(os.path.join(ROOT, "data", "fashion_mnist"))
    print(f"ورودی واقعی: Fashion-MNIST ({steps} گام، {len(seeds)} بذر) "
          + ("[بدون تقسیم چندتایی و محافظ]" if old else "[با تقسیم چندتایی و محافظ]") + "\n")
    print(f"{'حالت':<26}{'دقت':>6}{'جدی':>6}{'مرجع':>7}{'مفهوم':>10}{'تقسیم':>9}{'گفتن':>7}{'ساکت':>7}{'غلط':>6}{'فهمیدن':>9}{'پرسید':>7}")
    details = {}
    for name, classes, mode, similar in SETS:
        rs = [run(copy.deepcopy(cfg), data, classes, mode, similar, s, steps) for s in seeds]
        m = {k: float(np.mean([r[k] for r in rs])) for k in ("acc", "acc_serious", "ref", "k", "k_real", "split",
                                                             "multiway", "correct", "silent", "wrong",
                                                             "understand", "asked")}
        details[name] = rs[0]["detail"]
        print(f"{name:<26}{100 * m['acc']:>5.0f}%{100 * m['acc_serious']:>5.0f}%{100 * m['ref']:>6.0f}%"
              f"{m['k']:>6.1f}/{m['k_real']:<3.0f}{m['split']:>6.1f}/{m['multiway']:<3.0f}{100 * m['correct']:>6.0f}%"
              f"{100 * m['silent']:>6.0f}%{100 * m['wrong']:>5.0f}%{100 * m['understand']:>8.0f}%{m['asked']:>7.0f}")
    print("\n(تعداد مفهوم واقعی: ۶ یا ۱۰. «مرجع» سقف تقریبیه چون برچسب واقعی داره. k-means با ۱۰ تا ۱۴ خوشه روی همین عکس‌ها ≈ ۵۸ تا ۶۴٪ گرفته.)\n")
    for name in (SETS[-2][0], SETS[-1][0]):
        print(f"جزئیات «{name}» (بذر اول): هر دسته چقدر درست شناخته می‌شه و با کی قاطی می‌شه\n")
        print(f"{'دسته':<14}{'دقت':>6}   بیشتر قاطی با")
        for cls, acc, other in details[name]:
            print(f"{cls:<14}{100 * acc:>5.0f}%   {other if acc < 1 else '-'}")
        print()


if __name__ == "__main__":
    main()
