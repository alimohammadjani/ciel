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

from ciel.split import _holdout_gain, _holdout_gain_k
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


def oracle_holdout(Z, A, Y, labels, na, rng, shrink=2.0):
    """سود روی داده‌ی دیده‌نشده اگه برچسب واقعی رو برای آموزش داشتیم ولی هنگام آزمون فقط شکل رو ببینیم (سقف واقعی‌بینانه‌ی آزمون)."""
    n = len(Z)
    perm = rng.permutation(n)
    halves = (perm[: n // 2], perm[n // 2:])
    out = []
    for tr, te in (halves, halves[::-1]):
        cls = np.unique(labels[tr])
        if len(cls) < 2:
            return float("nan")
        zm = np.stack([Z[tr][labels[tr] == c].mean(axis=0) for c in cls])
        gm = np.zeros((na, Y.shape[1]))
        mu = np.zeros((len(cls), na, Y.shape[1]))
        for a in range(na):
            m = A[tr] == a
            if m.any():
                gm[a] = Y[tr][m].mean(axis=0)
            for k, c in enumerate(cls):
                mk = m & (labels[tr] == c)
                mu[k, a] = (Y[tr][mk].sum(axis=0) + shrink * gm[a]) / (mk.sum() + shrink)
        pred = ((Z[te][:, None, :] - zm[None]) ** 2).sum(axis=2).argmin(axis=1)
        before = float(((Y[te] - gm[A[te]]) ** 2).sum())
        after = float(((Y[te] - mu[pred, A[te]]) ** 2).sum())
        out.append(1.0 - after / max(before, 1e-9))
    return float(np.mean(out))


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
    print("   مفهوم   n  تجربه  دسته‌ها | سقف‌درون‌نمونه  سود‌با‌برچسب‌دیده‌نشده | سود‌دوتایی  سود‌چندتایی(K)")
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
        mg, mk = float("nan"), 0
        if len(exp) >= min_n:
            for k in (3, 4, 6):
                if k * min_side <= len(exp) // 2:
                    g = _holdout_gain_k(ep.z[exp], ep.action[exp], ep.outcome[exp], cm.n_actions, k, hrng, min_side)
                    if np.isnan(mg) or g > mg:
                        mg, mk = g, k
        og = oracle_holdout(ep.z[e2], ep.action[e2], ep.outcome[e2], truth[e2], cm.n_actions, hrng) if len(e2) >= 24 else float("nan")
        rows.append((cid, cm.concepts[cid].n, len(idx), len(exp), len(big), shape, bg, hg, mg, mk, og))
    for r in rows[:30]:
        print(f"{r[0]:8d} {r[1]:4d} {r[3]:6d} {r[4]:7d} | {r[6]:12.2f} {r[10]:18.2f}      | {r[7]:9.2f} {r[8]:11.2f} ({r[9]})")
    few = sum(1 for r in rows if r[3] < min_n)
    ok = [r for r in rows if r[3] >= min_n]
    blocked = sum(1 for r in ok if not np.isnan(r[7]) and r[7] < min_gain)
    waiting = sum(1 for r in ok if not np.isnan(r[7]) and r[7] >= min_gain)
    mw_min = cfg.get("split_multiway_min_gain", 0.12)
    multi_ok = sum(1 for r in ok if not np.isnan(r[8]) and r[8] >= mw_min)
    print(f"\nمفهوم‌های درهم: {len(rows)}")
    print(f"  ۱) تجربه‌ی کم (کم‌تر از {min_n} رویداد کار+نتیجه): {few}")
    print(f"  ۲) تجربه کافی ولی سودِ دیده‌شده‌ی آزمون زیر {min_gain}: {blocked}")
    print(f"  ۳) تجربه و سود کافی (باید تقسیم می‌شد؛ شاید منتظر دوباره‌آزمونیه): {waiting}")
    print(f"  تقسیم چندتایی (K=3,4,6) با سود ≥ {mw_min}: {multi_ok} از {len(ok)} (اینا الان باید تقسیم می‌شدن)")
    if null:
        print(f"  مرجع نویز (مفهوم‌های تک‌دسته، {len(null)} تا): سود آزمون میانه {np.median(null):.2f}، بیشینه {max(null):.2f}")
    if rows:
        hg = [r[7] for r in rows if not np.isnan(r[7])]
        if hg:
            print(f"  سود آزمون روی مفهوم‌های درهم: میانه {np.median(hg):.2f}، بیشینه {max(hg):.2f}")
        og = [r[10] for r in rows if not np.isnan(r[10])]
        if og:
            print(f"  سود با برچسب واقعی روی داده‌ی دیده‌نشده (فقط شکل موقع آزمون): میانه {np.median(og):.2f}، "
                  f"بیشینه {max(og):.2f}، {sum(g >= mw_min for g in og)} از {len(og)} مفهوم ≥ {mw_min}")
        print(f"  میانه‌ی سقف سود رفتار با برچسب واقعی: {np.nanmedian([r[6] for r in rows]):.2f}  |  "
              f"میانه‌ی دقت جدایی شکل با برچسب: {np.median([r[5] for r in rows]):.0%}")


if __name__ == "__main__":
    main()