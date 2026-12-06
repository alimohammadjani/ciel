"""
مرحله‌ی ۲ از ساختار خوشه‌ای: «تخت» در برابر «درخت» وقتی مفهوم‌ها زیاد می‌شن.

دنیا: ۴۰ گروه × ۳ دسته = ۱۲۰ دسته‌ی ساختگی که توی ۴ موج معرفی می‌شن (گروه به گروه). دو مغز یکسان (همان بذر، همان جریان):
  تخت  : برای هر دیدن، فاصله تا همه‌ی مفهوم‌ها حساب می‌شه (مثل همیشه)
  درخت : فقط چند شاخه‌ی نزدیک (cfg tree = true)
چیزی که اندازه گرفته می‌شه: کار جستجو به ازای هر دیدن، زمان واقعی nearest2، دقت (همه‌ی دسته‌ها و ۳۰ دسته‌ی موج اول)،
و توافق انتخاب درخت با جستجوی دقیق. دقت و فراموشی نباید بدتر بشن؛ کار و زمان جستجو باید کمتر بشن.

اجرا:
    python -m experiments.run_stage11                      # بذرهای ۷ و ۸ و ۹، ۴۸ هزار گام (حدود ربع تا نیم ساعت)
    python -m experiments.run_stage11 --seeds 7            # فقط یک بذر
    python -m experiments.run_stage11 --quick              # نسخه‌ی کوچیک برای دیدن اینکه همه‌چی کار می‌کنه
    python -m experiments.run_stage11 --hard               # نسخه‌ی سخت: دسته‌های هم‌گروه خیلی شبیه و نویز زیاد (دقت اشباع نمی‌شه)
    python -m experiments.run_stage11 --beam 2 --set tree_leaf_max=8
"""
import sys
import time

import numpy as np
import yaml

from experiments.run_stage1 import load_cfg
from sim.hierarchical_world import HierarchicalWorld

BASE = dict(input_dim=64, concept_dim=32, encoder_hidden=128, encoder_epochs=30)
HARD = dict(within_scale=0.2, spread_range=(0.6, 1.0))     # دسته‌های هم‌گروه نزدیک‌تر، نویز بیشتر


def parse_args(argv):
    a = dict(seeds=[7, 8, 9], steps=48000, groups=40, per=3, waves=4, chunk=6000, beam=3, over={}, world={})
    if "--quick" in argv:
        a.update(seeds=[7], steps=6000, groups=10, per=3, waves=2, chunk=1500)
    if "--hard" in argv:
        a["world"] = dict(HARD)
    if "--seeds" in argv:
        i = argv.index("--seeds") + 1
        a["seeds"] = []
        while i < len(argv) and not argv[i].startswith("--"):
            a["seeds"].append(int(argv[i]))
            i += 1
    for flag, key in (("--steps", "steps"), ("--beam", "beam")):
        if flag in argv:
            a[key] = int(argv[argv.index(flag) + 1])
    for i, t in enumerate(argv):
        if t == "--set":
            k, v = argv[i + 1].split("=", 1)
            a["over"][k] = yaml.safe_load(v)
    return a


def timed(cm):
    """زمان و تعداد صدا زدن nearest2 رو جمع می‌کنه (فقط برای سنجش)."""
    orig, box = cm.nearest2, dict(t=0.0, n=0)

    def f(z):
        t0 = time.perf_counter()
        r = orig(z)
        box["t"] += time.perf_counter() - t0
        box["n"] += 1
        return r
    cm.nearest2 = f
    return box


def known_groups(step, total, waves, groups):
    wave = min(step * waves // total, waves - 1)
    return int(np.ceil(groups * (wave + 1) / waves))


def accuracy(ag, world, classes, per_class_calib=15, per_class_test=8, min_n=30):
    """مفهوم هر عکس ← کلاس اکثریت (از نمونه‌های کالیبراسیون)؛ مفهوم ریز (کم‌تر از min_n عضو) غلط حساب می‌شه."""
    cm = ag.brain.concepts.concepts
    Xc, yc = world.batch(per_class_calib * len(classes), classes)
    Xt, yt = world.batch(per_class_test * len(classes), classes)
    ids_c = np.array([ag.brain.probe(x).concept_id for x in Xc])
    ids_t = np.array([ag.brain.probe(x).concept_id for x in Xt])
    maj = {}
    for cid in set(ids_c.tolist()):
        vals, cnt = np.unique(yc[ids_c == cid], return_counts=True)
        maj[cid] = int(vals[cnt.argmax()])
    ok = [(cid in cm and cm[cid].n >= min_n and maj.get(cid) == y) for cid, y in zip(ids_t, yt)]
    return float(np.mean(ok))


def agreement(ag, world, classes, n=500):
    """چند درصد وقت‌ها انتخاب درخت با جستجوی کامل یکیه (برای مغز تخت همیشه ۱۰۰٪)."""
    cm = ag.brain.concepts
    if cm.tree is None:
        return 1.0
    X, _ = world.batch(n, classes)
    Z = [ag.brain.encoder.encode(x) for x in X]
    tree_ids = [cm.nearest2(z)[0] for z in Z]
    t, cm.tree = cm.tree, None
    flat_ids = [cm.nearest2(z)[0] for z in Z]
    cm.tree = t
    return float(np.mean([a == b for a, b in zip(tree_ids, flat_ids)]))


def reference(a, cfg, seed, n=3000):
    """سقف دقت: نزدیک‌ترین نمونه‌ی مرکزی واقعی (با برچسب) روی ورودی خام. مغز نباید انتظار بیشتر از این رو داشته باشه."""
    w = HierarchicalWorld(a["groups"], a["per"], cfg["input_dim"], seed=seed, **a["world"])
    X, y = w.batch(n)
    pred = (((X[:, None, :] - w.protos[None]) ** 2).sum(axis=2)).argmin(axis=1)
    return float((pred == y).mean()), float((w.group_of[pred] == w.group_of[y]).mean())


def run_arm(cfg, seed, a, tree_on):
    from ciel.agent import Agent
    cfg = dict(cfg, tree=tree_on)
    world = HierarchicalWorld(a["groups"], a["per"], cfg["input_dim"], seed=seed, **a["world"])       # جریان زندگی
    evalw = HierarchicalWorld(a["groups"], a["per"], cfg["input_dim"], seed=seed, **a["world"])       # همان دسته‌ها، مولد تصادفی جدا
    prew = HierarchicalWorld(a["groups"], a["per"], cfg["input_dim"], seed=seed, **a["world"])
    ag = Agent(cfg, world.n_actions, world.out_dim, seed=seed)
    ag.pretrain(prew.batch(6000)[0])
    cm, box = ag.brain.concepts, timed(ag.brain.concepts)
    rng = np.random.default_rng(seed)
    first = [c for g in range(int(np.ceil(a["groups"] / a["waves"]))) for c in world.classes_in_group(g)]
    rows = []
    for step in range(0, a["steps"], a["chunk"]):
        g_known = known_groups(step, a["steps"], a["waves"], a["groups"])
        known = [c for g in range(g_known) for c in world.classes_in_group(g)]
        w0, t0, n0, b0, wall0 = cm.work, box["t"], box["n"], ag.brain.t, time.perf_counter()
        for _ in range(a["chunk"]):
            c = known[int(rng.integers(len(known)))]
            x, _ = world.sample(c)
            ag.step(x, lambda act, c=c: world.outcome(c, act))
        wall = time.perf_counter() - wall0
        seen = max(ag.brain.t - b0, 1)
        rows.append(dict(
            step=step + a["chunk"], classes=len(known), concepts=len(cm),
            work=(cm.work - w0) / max(box["n"] - n0, 1), us=1e6 * (box["t"] - t0) / max(box["n"] - n0, 1),
            sec=1000 * wall / a["chunk"], acc=accuracy(ag, evalw, known), acc_first=accuracy(ag, evalw, first),
            agree=agreement(ag, evalw, known), depth=0 if cm.tree is None else cm.tree.depth(), seen=seen))
        r = rows[-1]
        print(f"  {r['step']:6d} {r['classes']:5d} {r['concepts']:6d}  {r['work']:6.0f} {r['us']:6.0f}  {r['sec']:5.1f}  "
              f"{r['acc']:4.0%} {r['acc_first']:5.0%}  {r['agree']:5.0%}  {r['depth']:3d}", flush=True)
    return rows


def verdict(flat, tree):
    f, t = flat[-1], tree[-1]
    return [
        ("کار جستجو به ازای هر دیدن", t["work"] <= 0.6 * f["work"],
         f"درخت {t['work']:.0f} در برابر تخت {f['work']:.0f}  ({t['work'] / max(f['work'], 1e-9):.2f}×، حد 0.6×)"),
        ("زمان nearest2", t["us"] <= 0.7 * f["us"],
         f"درخت {t['us']:.0f}µs در برابر تخت {f['us']:.0f}µs  ({t['us'] / max(f['us'], 1e-9):.2f}×، حد 0.7×)"),
        ("دقت همه‌ی دسته‌ها", t["acc"] >= f["acc"] - 0.03, f"درخت {t['acc']:.0%} در برابر تخت {f['acc']:.0%} (افت مجاز ۳ امتیاز)"),
        ("فراموشی (دسته‌های موج اول)", t["acc_first"] >= f["acc_first"] - 0.03,
         f"درخت {t['acc_first']:.0%} در برابر تخت {f['acc_first']:.0%} (افت مجاز ۳ امتیاز)"),
        ("توافق با جستجوی دقیق", min(r["agree"] for r in tree if r["concepts"] >= 30) >= 0.95 if any(r["concepts"] >= 30 for r in tree) else True,
         f"کم‌ترین توافق وقتی درخت فعاله: {min([r['agree'] for r in tree if r['concepts'] >= 30] or [1.0]):.0%} (حد ۹۵٪)"),
    ]


def main():
    a = parse_args(sys.argv[1:])
    cfg = load_cfg()
    cfg.update(BASE)
    cfg.update(tree_beam=a["beam"], tree_min_concepts=30)
    cfg.update(a["over"])
    print(f"آزمایش مقیاس: {a['groups']}×{a['per']} = {a['groups'] * a['per']} دسته، {a['waves']} موج، {a['steps']} گام، "
          f"پرتو {a['beam']}، بذرها {a['seeds']}" + (" [حالت سخت]" if a["world"] else ""))
    head = "   گام  دسته  مفهوم    کار   µs/ن2  ث/هزار  دقت  اولیه  توافق  عمق"
    allv = []
    for seed in a["seeds"]:
        ref_c, ref_g = reference(a, cfg, seed)
        print(f"\nبذر {seed}  |  سقف (نزدیک‌ترین مرکز واقعی روی ورودی خام): دسته {ref_c:.0%}، گروه {ref_g:.0%}\n تخت:\n{head}")
        flat = run_arm(cfg, seed, a, False)
        print(f" درخت:\n{head}")
        tree = run_arm(cfg, seed, a, True)
        v = verdict(flat, tree)
        allv.append(v)
        print(f"\nنتیجه‌ی بذر {seed} (آستانه‌ها حدسی‌ان؛ بالای تابع verdict توی همین فایل):")
        for name, ok, msg in v:
            print(f"  {'✓' if ok else '✗'} {name}: {msg}")
        print(f"  زمان کل هر هزار گام: تخت {flat[-1]['sec']:.1f}s، درخت {tree[-1]['sec']:.1f}s (شامل کارهای بقیه‌ی مغز)")
    if len(allv) > 1:
        print("\nخلاصه روی همه‌ی بذرها:")
        for i, name in enumerate(n for n, _, _ in allv[0]):
            print(f"  {name}: {sum(v[i][1] for v in allv)} از {len(allv)} بذر قبول")


if __name__ == "__main__":
    main()