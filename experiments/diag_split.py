"""
تشخیص دوم: چرا مفهوم‌های «درهم» (چند دسته‌ی هم‌گروه توی یک مفهوم) تقسیم نمی‌شن؟

لاگ قبلی نشون داد: رمزگذار و ادغام مقصر نیستن؛ مفهوم‌ها دسته‌های هم‌گروه رو قاطی می‌کنن (۲٫۴ دسته به ازای هر مفهوم) و
تقسیم بعد از گام ۲۴٬۰۰۰ دیگه اتفاق نمی‌افته. اینجا برای هر مفهوم درهم می‌سنجیم:
  تجربه  : چند رویداد «کار + نتیجه» توی حافظه داره؟ (آزمون تقسیم حداقل split_min_n می‌خواد)
  شکل    : اگه برچسب واقعی رو می‌دونستیم، شکل (بردار مفهوم) دسته‌ها رو چقدر از هم جدا می‌کنه؟
  رفتار  : تقسیم بر اساس برچسب واقعی چقدر خطای پیش‌بینی نتیجه رو کم می‌کنه؟ (سقف «سود تقسیم»)
  آزمون  : سودی که خودِ آزمون مغز (داده‌ی کنار گذاشته) می‌بینه، در برابر آستانه‌ی split_min_gain
برچسب واقعی فقط برای این تشخیص نگه داشته می‌شه و وارد مغز نمی‌شه.

اجرا:
    python -m experiments.diag_split | tee logs/diag_split.log
    python -m experiments.diag_split --quick
"""
import sys

import numpy as np

from ciel.split import _holdout_gain
from experiments.run_stage1 import load_cfg
from experiments.run_stage11 import BASE, known_groups, parse_args
from sim.hierarchical_world import HierarchicalWorld


def behavior_gain(A, Y, labels, na):
    """سقف سود: خطای پیش‌بینی نتیجه با «میانگین هر (کار)» در برابر «میانگین هر (کار، دسته‌ی واقعی)» (روی خود داده)."""
    before = after = 0.0
    for a in range(na):
        m = A == a
        if m.sum() < 2:
            continue
        before += float(((Y[m] - Y[m].mean(axis=0)) ** 2).sum())
        for c in np.unique(labels[m]):
            mc = m & (labels == c)
            after += float(((Y[mc] - Y[mc].mean(axis=0)) ** 2).sum())
    return 1.0 - after / max(before, 1e-9)


def shape_accuracy(Z, labels):
    cls = np.unique(labels)
    M = np.stack([Z[labels == c].mean(axis=0) for c in cls])
    return float((cls[((Z[:, None, :] - M[None]) ** 2).sum(axis=2).argmin(axis=1)] == labels).mean())


def main():
    argv = sys.argv[1:]
    a = parse_args(argv + ["--hard"])
    seed = a["seeds"][0] if "--seeds" in argv else 7
    cfg = load_cfg()
    cfg.update(BASE)
    cfg.update(a["over"])
    from ciel.agent import Agent
    mk = lambda: HierarchicalWorld(a["groups"], a["per"], cfg["input_dim"], seed=seed, **a["world"])   # noqa: E731
    world, prew = mk(), mk()
    ag = Agent(cfg, world.n_actions, world.out_dim, seed=seed)
    ag.pretrain(prew.batch(6000)[0])
    b, ep, cm = ag.brain, ag.brain.episodic, ag.brain.concepts
    rng, truth = np.random.default_rng(seed), np.full(ep.capacity, -1)
    for step in range(a["steps"]):
        known = [c for g in range(known_groups(step, a["steps"], a["waves"], a["groups"])) for c in world.classes_in_group(g)]
        c = known[int(rng.integers(len(known)))]
        x, _ = world.sample(c)
        info = ag.step(x, lambda act, c=c: world.outcome(c, act))
        if not info.asleep and b.last[0] >= 0:
            truth[b.last[0]] = c
    min_n, min_gain, min_side = cfg.get("split_min_n", 60), cfg.get("split_min_gain", 0.25), cfg.get("split_min_side", 12)
    print(f"بذر {seed} | پایان زندگی: {len(cm)} مفهوم، {b.splits} تقسیم، حافظه‌ی رویدادها {len(ep)}/{ep.capacity} "
          f"| آستانه‌ها: حداقل تجربه {min_n}، حداقل سود {min_gain}، حداقل هر طرف {min_side}\n")
    print("   مفهوم   n  رویداد  تجربه  دسته‌ها  شکل(برچسب)  سقف‌سود‌رفتار  سود‌آزمون  آخرین‌آزمون")
    rows, null, hrng = [], [], np.random.default_rng(0)
    for cid in sorted(cm.concepts, key=lambda c: -cm.concepts[c].n):
        idx = np.flatnonzero(ep.used & (ep.concept == cid) & (truth >= 0))
        if len(idx) < 8:
            continue
        lab = truth[idx]
        cls, cnt = np.unique(lab, return_counts=True)
        big = cls[cnt >= 0.15 * len(idx)]
        exp = idx[ep.has_exp[idx]]
        if len(big) < 2:                                   # مفهوم تک‌دسته: «سود آزمون» اینجا باید نزدیک صفر باشه (مرجع نویز)
            if len(exp) >= min_n:
                null.append(_holdout_gain(ep.z[exp], ep.action[exp], ep.outcome[exp], cm.n_actions, hrng, min_side))
            continue
        keep = np.isin(truth[exp], big)
        e2 = exp[keep]
        shape = shape_accuracy(ep.z[idx][np.isin(lab, big)], lab[np.isin(lab, big)])
        bg = behavior_gain(ep.action[e2], ep.outcome[e2], truth[e2], cm.n_actions) if len(e2) >= 8 else float("nan")
        hg = _holdout_gain(ep.z[exp], ep.action[exp], ep.outcome[exp], cm.n_actions, hrng, min_side) if len(exp) >= min_n else float("nan")
        rows.append((cid, cm.concepts[cid].n, len(idx), len(exp), len(big), shape, bg, hg, b.split_checked.get(cid, 0)))
    for r in rows[:30]:
        print(f"{r[0]:8d} {r[1]:4d} {r[2]:7d} {r[3]:6d} {r[4]:7d}  {r[5]:9.0%}  {r[6]:11.2f}  {r[7]:9.2f}  {r[8]:9d}")
    few = sum(1 for r in rows if r[3] < min_n)
    ok = [r for r in rows if r[3] >= min_n]
    blocked = sum(1 for r in ok if not np.isnan(r[7]) and r[7] < min_gain)
    waiting = sum(1 for r in ok if not np.isnan(r[7]) and r[7] >= min_gain)
    print(f"\nمفهوم‌های درهم: {len(rows)}")
    print(f"  ۱) تجربه‌ی کم (کم‌تر از {min_n} رویداد کار+نتیجه): {few}")
    print(f"  ۲) تجربه کافی ولی سودِ دیده‌شده‌ی آزمون زیر {min_gain}: {blocked}")
    print(f"  ۳) تجربه و سود کافی (باید تقسیم می‌شد؛ شاید منتظر دوباره‌آزمونیه): {waiting}")
    if null:
        print(f"  مرجع نویز (مفهوم‌های تک‌دسته، {len(null)} تا): سود آزمون میانه {np.median(null):.2f}، بیشینه {max(null):.2f}")
    if rows:
        hg = [r[7] for r in rows if not np.isnan(r[7])]
        if hg:
            print(f"  سود آزمون روی مفهوم‌های درهم: میانه {np.median(hg):.2f}، بیشینه {max(hg):.2f}")
        print(f"  میانه‌ی سقف سود رفتار با برچسب واقعی: {np.nanmedian([r[6] for r in rows]):.2f}  |  "
              f"میانه‌ی دقت جدایی شکل با برچسب: {np.median([r[5] for r in rows]):.0%}")


if __name__ == "__main__":
    main()