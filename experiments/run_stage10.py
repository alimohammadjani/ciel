"""
آزمایش مرحله‌ی ۱۰: یک عمر طولانی (۵۰ هزار گام) روی عکس واقعی، با دسته‌های تازه‌ای که وسط راه می‌رسن.

اجرا (از پوشه‌ی اصلی پروژه):
    python -m experiments.run_stage10                   # ۵۰ هزار گام، بذر ۷ (حدود چند دقیقه)
    python -m experiments.run_stage10 --seed 8          # بذر دیگه
    python -m experiments.run_stage10 --encoder-first   # سخت‌تر: رمزگذار فقط عکس‌های دسته‌های اول رو دیده
    python -m experiments.run_stage10 --old-words       # اسم‌ها موقع تقسیم مثل قبل به همه‌ی تکه‌ها کپی بشن (برای مقایسه)
    python -m experiments.run_stage10 --save saves/s10.npz            # هر ۵۰۰۰ گام (و هر خواب) ذخیره می‌کنه
    python -m experiments.run_stage10 --save saves/s10.npz --resume   # از آخرین ذخیره ادامه می‌ده (فایل نباشه از صفر شروع می‌کنه)
    python -m experiments.run_stage10 --set mixed_guard_ratio=20      # هر تنظیم config رو موقع اجرا عوض کن (چندبار قابل تکرار)
    python -m experiments.run_stage10 --set mixed_floor=pairs25 --set mixed_guard_ratio=8   # محافظ مثل اجرای قبلی

برنامه‌ی زندگی (Fashion-MNIST، همه‌ی تنظیم‌های جدید مرحله‌ی ۹ روشن):
    گام ۰        ۴ دسته: شلوار، صندل، کیف، پیراهن‌زنانه
    گام ۱۰٬۰۰۰   + تی‌شرت، کفش‌ورزشی
    گام ۲۰٬۰۰۰   + بوت، پلیور
    گام ۳۰٬۰۰۰   + کت، پیراهن          (از اینجا تا ۵۰٬۰۰۰ هر ۱۰ دسته)
مغز هیچ برچسبی نمی‌بینه؛ معلم کم‌حرف فقط اسم می‌گه (مثل مرحله‌ی ۸). ارزیابی روی عکس‌های آزمون.

در هر ۵۰۰۰ گام اینا رو می‌سنجیم:
  مفهوم        تعداد همه‌ی مفهوم‌ها / مفهوم‌های جدی (حداقل ۳۰ عضو)
  معلق، حافظه  تعداد موارد نیمه‌آشنای معلق، و درصد پُری حافظه‌ی رویدادها
  ثانیه/هزار   زمان واقعی هر هزار گام (افتادن سرعت)
  MB           بیشترین حافظه‌ی مصرفی پروسه (فقط روی لینوکس)
  دقت          دقت جدی روی همه‌ی دسته‌های دیده‌شده؛ «اولیه» = ۴ دسته‌ی اول (فراموشی)؛ «تازه» = دسته‌های آخرین موج
  تصحیح       چند شیء بعد از دیدن نتیجه‌ی کار به مفهوم درست منتقل شدن / چند شیء نیمه‌آشنا عضو مفهومی شدن (behavior_fix)
  مسیریاب     دقت مسیریاب روی داده‌ی کنار گذاشته‌شده‌ی خودش (روی برچسب‌های خود مغز) / چند بار مفهوم شیء رو عوض کرد (router)
  گفتن/غلط/فهمیدن   مثل مرحله‌ی ۸
آخرش با آستانه‌هایی که خودم گذاشتم (توی کد، بالای تابع verdict) قبول/رد می‌کنه؛ آستانه‌ها حدسی‌ان و قابل تغییر.
"""
import copy
import os
import sys
import time
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg                                   # noqa: E402
from experiments.run_stage8 import life, evaluate, P_SAY                      # noqa: E402
from experiments.run_stage9 import make                            # noqa: E402
from sim.real_world import load_fashion_mnist, NAMES                          # noqa: E402
from sim.teacher import Teacher                                               # noqa: E402

# تنظیم‌های مخصوص عکس واقعی توی config/real_images.yaml هستن (load_cfg("real_images")).
# برای مقایسه با رفتار قبلی می‌شه با --set هر کدوم رو عوض کرد، مثلاً:
#   --set behavior_fix=false   --set router=false   --set mixed_floor=pairs25 --set mixed_guard_ratio=8
CHUNK = 5000
TOTAL = 50000
PHASES = [(0, [1, 5, 8, 3]), (10000, [0, 7]), (20000, [9, 2]), (30000, [4, 6])]   # (گام شروع، دسته‌های تازه)
N_ALL = 10

# آستانه‌های قبول/رد (حدسی)
MAX_RSS_GROWTH = 0.30      # رشد بیشترین حافظه از گام ۱۰٬۰۰۰ تا آخر
MAX_CONCEPT_RATIO = 4.0    # در هیچ نقطه تعداد کل مفهوم‌ها از ۴ برابر دسته‌های دیده‌شده بیشتر نشه
MAX_FINAL_CONCEPTS = 30    # و آخر کار از ۳۰ تا بیشتر نباشه
MAX_SLOWDOWN = 2.0         # زمان هر هزار گام آخر نسبت به گام ۱۰٬۰۰۰
MAX_FORGET = 0.10          # دقت دسته‌های اولیه آخر کار از بعد موج اول بیشتر از ۱۰ درصد‌امتیاز کم نشه
MIN_NEW_ACC = 0.40         # دقت جدی دسته‌های تازه (موج ۲ تا ۴) آخر کار حداقل ۴۰٪


def parse_overrides(argv):
    """--set کلید=مقدار (چندبار قابل تکرار): تنظیم‌ها رو بدون ویرایش فایل عوض می‌کنه. مثال: --set spread_cap=1.0 --set mixed_guard_ratio=3"""
    import yaml
    out = {}
    for i, a in enumerate(argv):
        if a == "--set" and i + 1 < len(argv):
            k, _, v = argv[i + 1].partition("=")
            out[k.strip()] = yaml.safe_load(v)
    return out


def known_at(step):
    """دسته‌های دیده‌شده تا این گام، و دسته‌های آخرین موجی که شروع شده."""
    known, last = [], []
    for start, cls in PHASES:
        if step >= start:
            known += cls
            last = cls
    return known, last


def group_accuracy(ag, test, known, groups, per_class=40, min_n=30):
    """
    دقت جدی (عکسی که به مفهوم ریز برسه غلط حساب می‌شه) روی همه‌ی دسته‌های دیده‌شده، و برای هر گروه از دسته‌ها جدا.
    groups: dict اسم ← فهرست شماره‌ی دسته‌ها (در دنیای ۱۰ دسته‌ای). هر مفهوم به دسته‌ی اکثر اعضاش نسبت داده می‌شه.
    """
    idx = {c: i for i, c in enumerate(range(N_ALL))}        # دنیا همه‌ی ۱۰ دسته رو داره؛ شماره‌ها همونن
    X, y = test.batch(per_class * len(known), known)
    ids = np.array([ag.brain.probe(x).concept_id for x in X])
    cm = ag.brain.concepts.concepts
    serious = {cid for cid, c in cm.items() if c.n >= min_n}
    maj = {cid: Counter(y[ids == cid].tolist()).most_common(1)[0][0] for cid in set(ids.tolist())}
    ok = np.array([(i in serious) and maj[i] == t for i, t in zip(ids, y)])
    out = {"all": float(ok.mean())}
    for name, cls in groups.items():
        m = np.isin(y, [idx[c] for c in cls])
        out[name] = float(ok[m].mean()) if m.any() else None
    return out, len(serious)


def reference_accuracy(world, test, groups, n=1500):
    """
    مرجع با برچسب واقعی (فقط برای قضاوت، مغز اینو نداره): نزدیک‌ترین «میانگین دسته» روی پیکسل خام، وقتی همه‌ی ۱۰ دسته هستن.
    برای هر گروه از دسته‌ها دقت روی عکس‌های آزمون همون گروه رو می‌ده. نشون می‌ده «افت» دقت دسته‌های اولیه چقدرش
    اجتناب‌ناپذیره، چون دسته‌های شبیهِ تازه‌رسیده (مثلاً پیراهن/کت/پلیور کنار پیراهن‌زنانه) هر روشی رو قاطی می‌کنن.
    """
    means = np.stack([world.class_images(c).mean(axis=0) for c in range(N_ALL)])
    out = {}
    for name, cls in groups.items():
        X, y = test.batch(n, cls)
        pred = ((X[:, None, :] - means[None]) ** 2).sum(axis=2).argmin(axis=1)
        out[name] = float((pred == y).mean())
    return out


def peak_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # لینوکس: کیلوبایت
    except Exception:
        return None


def verdict(rows):
    """rows: خروجی ایست‌های بازرسی. فهرست (اسم، قبول؟، توضیح)."""
    by = {r["step"]: r for r in rows}
    if 10000 not in by:                     # اجرای ادامه‌یافته (--resume) از بعد از گام ۱۰٬۰۰۰
        return [("توجه", True, "گام ۱۰٬۰۰۰ توی این اجرا نیست؛ مقایسه‌ها انجام نشد")]
    ref, last = by[10000], rows[-1]
    out = []
    if ref["mb"] and last["mb"]:
        g = last["mb"] / ref["mb"] - 1
        out.append(("حافظه‌ی پروسه", g <= MAX_RSS_GROWTH, f"رشد از گام ۱۰٬۰۰۰ تا آخر: {100 * g:.0f}٪ (حد {100 * MAX_RSS_GROWTH:.0f}٪)"))
    out.append(("حافظه‌ی رویدادها", all(r["fill"] <= 1.0 for r in rows), f"بیشترین پُری: {100 * max(r['fill'] for r in rows):.0f}٪"))
    worst = max(r["k"] / len(r["known"]) for r in rows)
    out.append(("تعداد مفهوم", worst <= MAX_CONCEPT_RATIO and last["k"] <= MAX_FINAL_CONCEPTS,
                f"بیشترین نسبت مفهوم/دسته: {worst:.1f} (حد {MAX_CONCEPT_RATIO:.0f})، آخر کار: {last['k']} (حد {MAX_FINAL_CONCEPTS})"))
    slow = last["sec"] / max(ref["sec"], 1e-9)
    out.append(("سرعت", slow <= MAX_SLOWDOWN, f"زمان هر هزار گام آخر نسبت به گام ۱۰٬۰۰۰: {slow:.1f}× (حد {MAX_SLOWDOWN:.0f}×)"))
    if ref["acc"]["first"] is not None and last["acc"]["first"] is not None:
        d = ref["acc"]["first"] - last["acc"]["first"]
        out.append(("فراموشی", d <= MAX_FORGET, f"دقت دسته‌های اولیه: {100 * ref['acc']['first']:.0f}٪ ← {100 * last['acc']['first']:.0f}٪ (افت مجاز {100 * MAX_FORGET:.0f} امتیاز)"))
    if last["acc"]["new"] is not None:
        out.append(("یادگیری دسته‌های تازه", last["acc"]["new"] >= MIN_NEW_ACC,
                    f"دقت دسته‌های موج ۲ تا ۴ آخر کار: {100 * last['acc']['new']:.0f}٪ (حداقل {100 * MIN_NEW_ACC:.0f}٪)"))
    return out


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
    harsh = "--encoder-first" in sys.argv
    cfg = load_cfg("real_images")
    if "--old-words" in sys.argv:
        cfg["split_words"] = "copy"
    cfg.update(parse_overrides(sys.argv))
    data = load_fashion_mnist(os.path.join(ROOT, "data", "fashion_mnist"))
    first = PHASES[0][1]
    later = [c for _, cls in PHASES[1:] for c in cls]
    world, test, ag = make(copy.deepcopy(cfg), data, list(range(N_ALL)), "all", seed,
                           pre_only=first if harsh else None)
    start, saver = 0, None
    if "--save" in sys.argv:
        from ciel.persistence import AutoSaver, load_agent
        save_path = sys.argv[sys.argv.index("--save") + 1]
        if "--resume" in sys.argv and os.path.exists(save_path):
            ag = load_agent(save_path, cfg=cfg)           # تنظیمات فرق کنه خطا می‌ده
            start = int(ag.extra.get("life_step", 0))
            print(f"ادامه از فایل ذخیره: گام {start}")
            if start >= TOTAL:
                print("این اجرا قبلاً تموم شده؛ چیزی برای ادامه نیست."); return
        saver = AutoSaver(save_path).attach(ag)
    teacher = Teacher(N_ALL, seed=seed, **P_SAY)
    rng = np.random.default_rng(seed)
    print(f"عمر طولانی: {TOTAL} گام، بذر {seed}، رمزگذار " + ("فقط دسته‌های اول رو دیده" if harsh else "همه‌ی دسته‌ها رو (بدون برچسب) دیده"))
    print("برنامه: " + " | ".join(f"گام {s}: +" + "،".join(NAMES[c] for c in cls) for s, cls in PHASES) + "\n")
    print(f"{'گام':>6}{'دسته':>6}{'مفهوم':>9}{'معلق':>6}{'حافظه':>7}{'ث/هزار':>8}{'MB':>6}{'دقت':>6}{'اولیه':>7}{'تازه':>6}"
          f"{'گفتن':>6}{'غلط':>6}{'فهمیدن':>8}{'خواب':>6}{'تقسیم':>7}{'تصحیح':>11}{'مسیریاب':>13}")
    rows = []
    for step in range(start, TOTAL, CHUNK):
        known, last_wave = known_at(step)
        t0 = time.perf_counter()
        life(ag, world, teacher, known, CHUNK, rng)
        sec = (time.perf_counter() - t0) / (CHUNK / 1000)
        end = step + CHUNK
        if saver is not None:
            ag.extra["life_step"] = end
            saver.save_now(ag)
        known, last_wave = known_at(end - 1)
        groups = {"first": first, "new": [c for c in known if c in later]}
        if end > PHASES[-1][0]:
            groups["new"] = later
        acc, k_real = group_accuracy(ag, test, known, groups)
        ev = evaluate(ag, test, teacher, known, n=30)
        ep = ag.brain.episodic
        r = dict(step=end, known=known, k=len(ag.brain.concepts), k_real=k_real, pending=len(ag.brain.pending),
                 fill=len(ep) / ep.capacity, sec=sec, mb=peak_mb(), acc=acc, ev=ev,
                 sleeps=ag.sleeper.total["sleeps"], split=ag.sleeper.total["split"],
                 fixed=ag.brain.fixed, adopted=ag.brain.adopted, routed=ag.brain.routed,
                 router=("-" if ag.brain.router is None or ag.brain.router.W is None else f"{100 * ag.brain.router.val_acc:.0f}%"))
        rows.append(r)
        new = "-" if acc["new"] is None else f"{100 * acc['new']:.0f}%"
        print(f"{end:>6}{len(known):>6}{r['k']:>5}/{k_real:<3}{r['pending']:>6}{100 * r['fill']:>6.0f}%{sec:>8.1f}"
              f"{(r['mb'] or 0):>6.0f}{100 * acc['all']:>5.0f}%{100 * acc['first']:>6.0f}%{new:>6}"
              f"{100 * ev['correct']:>5.0f}%{100 * ev['wrong']:>5.0f}%{100 * ev['understand']:>7.0f}%{r['sleeps']:>6}{r['split']:>7}{r['fixed']:>7}/{r['adopted']:<4}{r['router']:>8}/{r['routed']:<5}",
              flush=True)
    print("\nنتیجه (آستانه‌ها حدسی‌ان؛ بالای تابع verdict توی همین فایل):")
    for name, ok, why in verdict(rows):
        print(f"  {'✓' if ok else '✗'} {name}: {why}")
    ref = reference_accuracy(world, test, {"اولیه": first, "همه": list(range(N_ALL))})
    last = rows[-1]["acc"]
    print(f"\nمرجع با برچسب واقعی (نزدیک‌ترین میانگین روی پیکسل خام، همه‌ی ۱۰ دسته): ۴ دسته‌ی اولیه {100 * ref['اولیه']:.0f}٪، همه {100 * ref['همه']:.0f}٪"
          f" | مغز در پایان: اولیه {100 * last['first']:.0f}٪، همه {100 * last['all']:.0f}٪")
    print("(افت «فراموشی» فقط تا حدی فراموشیه؛ بخشش رو دسته‌های شبیهِ تازه‌رسیده می‌خورن. مرجع نشون می‌ده چقدرش اجتناب‌ناپذیره.)")


if __name__ == "__main__":
    main()