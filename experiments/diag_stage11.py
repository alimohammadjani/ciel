"""
تشخیص: چرا توی آزمایش سخت ۱۲۰ دسته توی ~۵۰ مفهوم جا می‌شن و دقت ۳۳ تا ۳۹٪ می‌مونه؟

سه مظنون:
  ۱) رمزگذار: دسته‌های هم‌گروه توی فضای مفهوم یکی می‌شن (سقف دقت توی فضای مفهوم پایینه).
  ۲) ادغام: مفهوم‌هایی که جدا ساخته شدن توی خواب یکی می‌شن (شمارنده‌ی ادغام بالاست).
  ۳) ساخت: از اول مفهوم کم ساخته می‌شه (دسته‌های شبیه هم توی یک مفهوم می‌رن، بدون ادغام).
هر چک‌پوینت چاپ می‌کنه: سقف دقت روی ورودی خام و روی فضای مفهوم، دقت مغز، تعداد مفهوم، شمارنده‌های ادغام و تقسیم،
«دسته به ازای هر مفهوم» و «خلوص گروهی» (چند درصد اعضای هر مفهوم هم‌گروه‌ان). فقط مغز تخت، یک بذر.

اجرا:
    python -m experiments.diag_stage11 | tee logs/diag_stage11.log
    python -m experiments.diag_stage11 --quick
"""
import sys
import time

import numpy as np

from experiments.run_stage1 import load_cfg
from experiments.run_stage11 import BASE, accuracy, known_groups, parse_args
from sim.hierarchical_world import HierarchicalWorld


def diagnose(ag, world, classes, n_cal=15, n_test=8):
    """سقف فضای مفهوم + ساختار مفهوم‌ها (روی نمونه‌های تازه، با برچسب فقط برای ارزیابی)."""
    cm = ag.brain.concepts.concepts
    Xc, yc = world.batch(n_cal * len(classes), classes)
    Xt, yt = world.batch(n_test * len(classes), classes)
    Zc = np.stack([ag.brain.encoder.encode(x) for x in Xc])
    Zt = np.stack([ag.brain.encoder.encode(x) for x in Xt])
    cls = np.array(sorted(set(yc.tolist())))
    means = np.stack([Zc[yc == c].mean(axis=0) for c in cls])
    pred = cls[((Zt[:, None, :] - means[None]) ** 2).sum(axis=2).argmin(axis=1)]
    ceil_c = float((pred == yt).mean())
    ceil_g = float((world.group_of[pred] == world.group_of[yt]).mean())
    ids = np.array([ag.brain.probe(x).concept_id for x in Xt])
    novel = float(np.mean([i not in cm for i in ids]))
    used = [i for i in set(ids.tolist()) if i in cm]
    per_concept = len(classes) / max(len(used), 1)
    pur = []
    for i in used:
        g = world.group_of[yt[ids == i]]
        pur.append(np.bincount(g).max() / len(g) * len(g))
    group_purity = float(np.sum(pur) / max(sum((ids == i).sum() for i in used), 1))
    return ceil_c, ceil_g, per_concept, group_purity, novel


def main():
    argv = sys.argv[1:]
    a = parse_args(argv + ["--hard"])
    seed = a["seeds"][0] if "--seeds" in argv else 7
    cfg = load_cfg()
    cfg.update(BASE)
    cfg.update(a["over"])
    from ciel.agent import Agent
    mk = lambda: HierarchicalWorld(a["groups"], a["per"], cfg["input_dim"], seed=seed, **a["world"])   # noqa: E731
    world, evalw, prew = mk(), mk(), mk()
    ag = Agent(cfg, world.n_actions, world.out_dim, seed=seed)
    ag.pretrain(prew.batch(6000)[0])
    b, rng = ag.brain, np.random.default_rng(seed)
    X, y = world.batch(3000)
    raw = (((X[:, None, :] - world.protos[None]) ** 2).sum(axis=2)).argmin(axis=1)
    print(f"بذر {seed}، {a['groups'] * a['per']} دسته | سقف روی ورودی خام: دسته {float((raw == y).mean()):.0%}، "
          f"گروه {float((world.group_of[raw] == world.group_of[y]).mean()):.0%}")
    print("   گام  دسته  مفهوم  ادغام  تقسیم  پاک  |  دقت مغز  سقف‌فضای‌مفهوم(دسته/گروه)  دسته‌به‌ازای‌مفهوم  خلوص‌گروهی  ناآشنا")
    for step in range(0, a["steps"], a["chunk"]):
        known = [c for g in range(known_groups(step, a["steps"], a["waves"], a["groups"])) for c in world.classes_in_group(g)]
        for _ in range(a["chunk"]):
            c = known[int(rng.integers(len(known)))]
            x, _ = world.sample(c)
            ag.step(x, lambda act, c=c: world.outcome(c, act))
        cc, cg, pc, gp, nv = diagnose(ag, evalw, known)
        print(f"{step + a['chunk']:6d} {len(known):5d} {len(b.concepts):6d} {ag.sleeper.total['merged']:6d} "
              f"{b.splits:6d} {b.pruned:4d}  |  {accuracy(ag, evalw, known):7.0%}  {cc:9.0%}/{cg:<4.0%}"
              f"            {pc:7.1f}           {gp:6.0%}   {nv:6.0%}", flush=True)


if __name__ == "__main__":
    main()
