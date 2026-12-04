"""
آزمایش مرحله‌ی ۳: مدل دنیا («مفهوم + کار ← نتیجه»).

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage3

مغز مرحله‌ی ۱ دست‌نخورده می‌مونه؛ مدل دنیا فقط از بردار مفهومی که رمزگذار می‌ده استفاده می‌کنه.
مغز به‌طور تصادفی کار انتخاب می‌کنه (انتخاب هوشمند کار مرحله‌ی کنجکاویه).

سنجه‌ها برای هر سطح سختی دنیا:
  ۱) یادگیری: خطای پیش‌بینی روی کارهای قابل‌پیش‌بینی (نگاه، لمس، گاز) روی اشیای تازه‌ی همون دسته‌ها
     در برابر «بدون مدل» (میانگین نتیجه‌ی هر کار) و «کف نویز» (بهترین حالت ممکنه).
     «توضیح‌شده» = ۱۰۰٪ یعنی تا کف نویز یاد گرفته، ۰٪ یعنی از میانگین ساده بهتر نیست.
  ۲) تعجب: روی دسته‌ی کاملاً تازه، خطا چند برابر دسته‌های آشناست؟ و بعد از یادگیری چقدر میاد پایین؟
  ۳) نویز: کار «تکون دادن» هیچ‌وقت قابل‌پیش‌بینی نمی‌شه. خطاش باید حدود ۱ بمونه (نه اینکه مدل
     الگو بسازه). و پیشرفت یادگیریش باید صفر باشه، برخلاف کارهای قابل‌پیش‌بینی (پیش‌نمایش کنجکاوی).
  ۴) سطح «دوقلوها»: دسته‌هایی که شکل یکسان و نتیجه‌ی متفاوت دارن. مدل بدون دیدن برچسب چقدر جداشون می‌کنه؟

برچسب دسته و جدول نتیجه‌ها فقط برای ارزیابی بیرونیه.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg, stream, cluster_accuracy      # noqa: E402
from experiments.run_stage1_hard import separation                          # noqa: E402
from ciel.brain import Brain                                                # noqa: E402
from ciel.world_model import WorldModel                                     # noqa: E402
from sim.action_world import ActionWorld, NOISE_ACTION                      # noqa: E402
from sim.object_generator import ObjectWorld                                # noqa: E402

PRED_ACTIONS = (0, 1, 2)
SEEDS = (7, 8, 9)
TRAIN_STEPS = 6000
NEW_STEPS = 1500

# (اسم، proto_scale، spread_min، spread_max، twin_gap)
LEVELS = [
    ("آسون",      1.5, 0.25, 0.60, None),
    ("متوسط",     1.0, 0.30, 0.80, None),
    ("نزدیک",     0.7, 0.40, 0.90, None),
    ("دوقلوها",   1.5, 0.25, 0.60, 0.10),
]


def collect(world, brain, cats, n):
    """n شیء از این دسته‌ها با همه‌ی کارها؛ خروجی: (Z, A, Y, دسته)."""
    Z, A, Y, C = [], [], [], []
    for _ in range(n):
        c = int(world.rng.choice(cats))
        x, _ = world.sample(c)
        z = brain.encoder.encode(x)
        for a in range(world.n_actions):
            Z.append(z); A.append(a); Y.append(world.outcome(c, a)); C.append(c)
    return np.array(Z, np.float32), np.array(A), np.array(Y, np.float32), np.array(C)


def err_by_action(wm, Z, A, Y):
    return {a: wm.error_on(Z[A == a], A[A == a], Y[A == a]) for a in range(len(set(A.tolist())))}


def run_one(cfg, level, seed):
    name, ps, smin, smax, twin = level
    d = cfg["input_dim"]
    kw = dict(proto_scale=ps, spread_range=(smin, smax))
    Xc, _ = ObjectWorld(20, d, seed=1, **kw).batch(4000)
    world = ActionWorld(15, d, seed=seed, twin_gap=twin, **kw)
    known, new = list(range(0, 8)), list(range(8, 12))

    brain = Brain(cfg)
    brain.pretrain(Xc)
    stream(brain, world, 3000, known)                 # مغز مفهوم‌های اولیه رو می‌سازه
    Xk, yk = world.batch(400, known)
    res = {"sep": separation(world), "concepts": len(brain.concepts),
           "acc": cluster_accuracy(brain, Xk, yk)}

    wm = WorldModel(cfg["concept_dim"], world.n_actions, world.out_dim, seed=seed)
    rng = np.random.default_rng(seed)
    snap = {}
    win = {a: [] for a in range(world.n_actions)}
    for t in range(1, TRAIN_STEPS + 1):
        c = int(rng.choice(known))
        x, _ = world.sample(c)
        r = brain.perceive(x)
        a = int(rng.integers(world.n_actions))
        s = wm.observe(r.z, a, world.outcome(c, a), concept_id=r.concept_id)
        win[a].append(s)
        if t in (1000, 4000):      # عکس فوری از «پیشرفت یادگیری»: اوایل و بعد از یادگیری
            keys = list(wm.tracker.count)
            pr = [wm.tracker.progress(k) for k in keys if k[1] in PRED_ACTIONS]
            pn = [wm.tracker.progress(k) for k in keys if k[1] == NOISE_ACTION]
            snap[t] = (float(np.mean(pr)), float(np.mean(pn)))
    res["progress_pred"], res["progress_noise"] = snap[1000]
    res["progress_pred_late"], res["progress_noise_late"] = snap[4000]

    # ۱) یادگیری روی اشیای تازه‌ی دسته‌های آشنا
    Z, A, Y, C = collect(world, brain, known, 300)
    e = err_by_action(wm, Z, A, Y)
    mask = np.isin(A, PRED_ACTIONS)
    model_err = float(np.mean([e[a] for a in PRED_ACTIONS]))
    # «بدون مدل»: میانگین نتیجه‌ی هر کار روی همه‌ی دسته‌های آشنا
    base = np.mean([((Y[A == a] - Y[A == a].mean(0)) ** 2).mean() for a in PRED_ACTIONS])
    floor = world.out_noise ** 2
    res["model_err"], res["baseline_err"], res["floor"] = model_err, float(base), floor
    res["explained"] = float(np.clip((base - model_err) / (base - floor), -1, 1))
    res["noise_err"] = e[NOISE_ACTION]

    # ۲) تعجب روی دسته‌ی تازه
    Zn, An, Yn, _ = collect(world, brain, new, 100)
    m = np.isin(An, PRED_ACTIONS)
    new_before = wm.error_on(Zn[m], An[m], Yn[m])
    res["surprise_ratio"] = new_before / max(model_err, 1e-9)
    for _ in range(NEW_STEPS):
        c = int(rng.choice(known + new))
        x, _ = world.sample(c)
        r = brain.perceive(x)
        a = int(rng.integers(world.n_actions))
        wm.observe(r.z, a, world.outcome(c, a), concept_id=r.concept_id)
    Zn, An, Yn, _ = collect(world, brain, new, 100)
    m = np.isin(An, PRED_ACTIONS)
    res["new_after"] = wm.error_on(Zn[m], An[m], Yn[m])
    return res


def main():
    cfg = load_cfg()
    rows = []
    print("خطا = میانگین مربع خطای پیش‌بینی نتیجه (کارهای قابل‌پیش‌بینی). «توضیح‌شده» ۱۰۰٪ = تا کف نویز.\n")
    print(f"{'سطح':<10}{'sep':>6}{'مفهوم':>7}{'دقت مفهوم':>10}{'بدون مدل':>10}{'مدل':>8}"
          f"{'کف':>7}{'توضیح‌شده':>11}{'تعجب تازه':>10}{'بعد یادگیری':>12}{'خطای نویز':>10}")
    for level in LEVELS:
        rs = [run_one(cfg, level, s) for s in SEEDS]
        a = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        rows.append((level[0], a))
        print(f"{level[0]:<10}{a['sep']:>6.2f}{a['concepts']:>7.1f}{100 * a['acc']:>9.0f}%"
              f"{a['baseline_err']:>10.2f}{a['model_err']:>8.3f}{a['floor']:>7.3f}"
              f"{100 * a['explained']:>10.0f}%{a['surprise_ratio']:>9.1f}x{a['new_after']:>12.3f}"
              f"{a['noise_err']:>10.2f}")
    print("\n=== پیش‌نمایش کنجکاوی: پیشرفت یادگیری (میانگین روی مفهوم‌ها) ===")
    print(f"{'سطح':<10}{'گام ۱۰۰۰: قابل‌پیش‌بینی':>26}{'نویزی':>8}{'گام ۴۰۰۰: قابل‌پیش‌بینی':>26}{'نویزی':>8}")
    for name, a in rows:
        print(f"{name:<10}{a['progress_pred']:>26.3f}{a['progress_noise']:>8.3f}"
              f"{a['progress_pred_late']:>26.3f}{a['progress_noise_late']:>8.3f}")
    print("\n(پیشرفت مثبت = خطا داره کم می‌شه. انتظار: برای نویز نزدیک صفر بمونه.)")


if __name__ == "__main__":
    main()
