"""
تشخیص مرحله‌ی ۱۰: دقت دسته‌های اول (و اسم‌هاشون) چرا با گذر زمان افت می‌کنه؟

اجرا (از پوشه‌ی اصلی پروژه):
    python -m experiments.diag_stage10                  # همون زندگی ۵۰ هزار گامی run_stage10، بذر ۷
    python -m experiments.diag_stage10 --old-words      # اسم‌ها موقع تقسیم مثل قبل کپی بشن (مقایسه)
    python -m experiments.diag_stage10 --seed 8
    python -m experiments.diag_stage10 --set spread_cap=1.0     # هر تنظیم config رو موقع اجرا عوض کن

هر ۵۰۰۰ گام یک خط می‌ده و در گام‌های ۱۰٬۰۰۰، ۳۰٬۰۰۰، ۵۰٬۰۰۰ جدول هر دسته‌ی دیده‌شده رو چاپ می‌کنه:
  دقت        درصد عکس‌های آزمونِ این دسته که به مفهومی می‌رسن که (۱) جدیه (حداقل ۳۰ عضو) و (۲) اکثر اعضاش از همین دسته‌ن
  مفهوم      مفهومی که بیشترین عکس‌های این دسته به اونه: شماره، تعداد عضو، خلوص (٪ اعضای واقعاً از این دسته)
  سهم        چند درصد عکس‌های این دسته به همین مفهوم می‌رسن
  پوشش       چند مفهوم لازمه تا ۸۰٪ عکس‌های این دسته پوشش داده بشه (۱ = یکپارچه، زیاد = تکه‌تکه)
  نسبت       کمینه‌ی واریانس نتیجه‌ی مفهوم ÷ کف نویز (بالا = درهم؛ محافظ وقتی بیشتر از mixed_guard_ratio باشه مفهوم رو درهم می‌شناسه)
  درهم       آیا مفهوم توی فهرست «درهم» (محافظ) هست
  اسم        اسمی که مفهوم می‌گه: درست / غلط / ساکت
  قاطی با    بیشتر با کدوم دسته قاطی می‌شه

علت‌های ممکن فراموشی و نشونه‌شون:
  الف) مفهوم ناپدید یا ادغام شده:   «مفهوم» عوض می‌شه و n کم، یا «ادغام بین دسته‌های مختلف» غیرصفره
  ب) مفهوم درهم شده:               خلوص نسبت به گام ۱۰٬۰۰۰ کم می‌شه و «سهم» ثابته
  ج) تکه‌تکه شده:                   «پوشش» زیاد می‌شه و «سهم» کم می‌شه
در گام‌های بازرسی یک بخش «مفهوم غول» هم چاپ می‌شه: بزرگ‌ترین مفهوم از نظر تعداد عکس‌های آزمون، با علتِ اینکه چرا محافظ و تقسیم رو
نگرفتنش (نسبت واریانس نتیجه به کف نویز، و قابلیت تقسیم برای هر K).
در هر خط ستون‌های رویداد می‌گن در اون ۵۰۰۰ گام چند بار مفهومی که صاحبش دسته‌ی اولیه بود ادغام شد (با کی)،
حذف شد (تقسیم یا پاک‌سازی)، و چند تقسیم/پاک‌سازی کلی بود، و چند بار مسیریاب (router) مفهوم شیء رو عوض کرد («مسیر»)، و چند شیء با «تصحیح عضویت با رفتار» (behavior_fix) جابه‌جا شدن («تصحیح» = از مفهوم آشنای اشتباهی منتقل شد، «عضویت» = نیمه‌آشنا عضو مفهومی شد). «صاحب» مفهوم = دسته‌ی اکثر عکس‌های آزمونش در بازرسی قبلی.
"""
import copy
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg                                   # noqa: E402
from experiments.run_stage8 import life, evaluate, P_SAY                      # noqa: E402
from experiments.run_stage9 import make                            # noqa: E402
from experiments.run_stage10 import PHASES, CHUNK, TOTAL, N_ALL, known_at, parse_overrides   # noqa: E402
from ciel.split import _holdout_gain, _holdout_gain_k, _init_k                  # noqa: E402
from sim.real_world import load_fashion_mnist, NAMES                          # noqa: E402
from sim.teacher import Teacher                                               # noqa: E402

SNAPSHOTS = (10000, 30000, 50000)
MIN_SERIOUS = 30


def mix_ratio(ag, cid):
    """کمینه‌ی واریانس نتیجه‌ی مفهوم ÷ کف نویز (با همون روش کفِ محافظ). بالا = درهم. None اگه نمی‌شه حساب کرد."""
    cm = ag.brain.concepts
    c = cm.concepts.get(cid)
    floor = cm.mixed_floor(10, ag.brain.cfg.get("mixed_min_n", 100), ag.brain.cfg.get("mixed_floor", "pairs25"))
    if c is None or c.out_n is None or floor is None:
        return None, floor
    ok = c.out_n >= 10
    if ok.sum() < 2:
        return None, floor
    return float((c.out_ssq[ok] / (c.out_n[ok] * cm.out_dim)).min()) / floor, floor


def snapshot(ag, test, known, teacher, per_class=60):
    """برای هر دسته‌ی دیده‌شده یک ردیف وضعیت. خروجی: (ردیف‌ها، صاحب هر مفهوم)."""
    X, y = test.batch(per_class * len(known), known)
    ids = np.array([ag.brain.probe(x).concept_id for x in X])
    cm = ag.brain.concepts.concepts
    owner = {cid: Counter(y[ids == cid].tolist()).most_common(1)[0][0] for cid in set(ids.tolist())}
    rows = []
    for c in known:
        m = y == c
        cnt = Counter(ids[m].tolist())
        top, top_n = cnt.most_common(1)[0]
        acc_n = cover = 0
        for _, n_ in cnt.most_common():
            acc_n += n_
            cover += 1
            if acc_n >= 0.8 * m.sum():
                break
        at_top = ids == top
        word = ag.brain.language.say(top)
        ok = np.array([(i in cm and cm[i].n >= MIN_SERIOUS) and owner[i] == c for i in ids[m]])
        wrong_owner = Counter(owner[i] for i in ids[m] if owner[i] != c).most_common(1)
        rows.append(dict(cls=c, acc=float(ok.mean()), top=top, n=cm[top].n if top in cm else 0,
                         purity=float((y[at_top] == c).mean()), share=top_n / m.sum(), cover=cover,
                         mixed=top in ag.brain.mixed, ratio=mix_ratio(ag, top)[0],
                         word="ساکت" if word is None else ("درست" if word == teacher.vocab[c] else "غلط"),
                         partner=NAMES[wrong_owner[0][0]] if wrong_owner else "-"))
    return rows, owner, ids, y


class Events:
    """ادغام و حذفِ مفهوم‌هایی که صاحبشون دسته‌ی اولیه‌ست رو می‌شماره (بدون تغییر رفتار)."""

    def __init__(self, cm, first):
        self.cm, self.first, self.owner = cm, set(first), {}
        self.c = Counter()
        merge, delete = cm.merge, cm.delete

        def _merge(keep, drop, *a, **k):
            ko, do = self.owner.get(keep), self.owner.get(drop)
            if ko in self.first or do in self.first:
                self.c["merge_cross" if (ko is not None and do is not None and ko != do) else "merge_same"] += 1
            return merge(keep, drop, *a, **k)

        def _delete(cid, *a, **k):
            if self.owner.get(cid) in self.first:
                self.c["delete"] += 1
            return delete(cid, *a, **k)

        cm.merge, cm.delete = _merge, _delete

    def take(self):
        c, self.c = self.c, Counter()
        return c


def _outcome_gain(Ya, K, rng):
    """ساختار نتیجه‌ها بدون شکل: Ya رو نصف می‌کنه، روی یک نیمه K خوشه می‌سازه، کاهش خطا روی نیمه‌ی دیگه (۱ = کامل، ~۰٫۳ = نویز)."""
    perm = rng.permutation(len(Ya))
    tr, te = Ya[perm[: len(Ya) // 2]], Ya[perm[len(Ya) // 2:]]
    lab = _init_k(tr, K, rng, lloyd=10)
    C = np.stack([tr[lab == k].mean(axis=0) if (lab == k).any() else tr.mean(axis=0) for k in range(K)])
    near = ((te[:, None, :] - C[None]) ** 2).sum(axis=2).argmin(axis=1)
    return 1.0 - float(((te - C[near]) ** 2).sum()) / max(float(((te - te.mean(axis=0)) ** 2).sum()), 1e-9)


def giant_report(ag, step, ids, y, ks=(3, 4, 6, 8, 10)):
    """بزرگ‌ترین مفهوم (بیشترین عکس آزمون): چی توشه، و چرا محافظ و تقسیم نگرفتنش."""
    cm, ep = ag.brain.concepts, ag.brain.episodic
    gid, gcnt = Counter(ids.tolist()).most_common(1)[0]
    c = cm.concepts[gid]
    mix = Counter(y[ids == gid].tolist()).most_common(5)
    print(f"\n── گام {step}: مفهوم غول ──")
    print(f"مفهوم {gid}: n={c.n}، سهم عکس‌های آزمون {100 * gcnt / len(ids):.0f}٪، توش: "
          + "، ".join(f"{NAMES[k]} {100 * v / gcnt:.0f}٪" for k, v in mix))
    ratio, floor = mix_ratio(ag, gid)
    if c.out_n is not None and floor is not None and ratio is not None:
        ok = c.out_n >= 10
        var = c.out_ssq / np.maximum(c.out_n * cm.out_dim, 1)
        print("واریانس نتیجه‌ی هر کار: " + "، ".join(f"{v:.2f}" if o else "-" for v, o in zip(var, ok))
              + f" | کف نویز ({ag.brain.cfg.get('mixed_floor', 'pairs25')}) {floor:.3f} | کمینه/کف = {ratio:.1f}"
              f" | محافظ (حد {ag.brain.cfg.get('mixed_guard_ratio', 0)}): " + ("درهم" if gid in ag.brain.mixed else "درهم نمی‌شناسه"))
    idx = np.flatnonzero(ep.used & (ep.concept == gid) & ep.has_exp)
    print(f"تجربه‌ی کامل این مفهوم توی حافظه‌ی رویدادها: {len(idx)} رویداد")
    if len(idx) < 40:
        return
    Z, A, Y = np.asarray(ep.z[idx], np.float64), ep.action[idx], np.asarray(ep.outcome[idx], np.float64)
    rng, na = np.random.default_rng(0), cm.n_actions
    g = {"۲": _holdout_gain(Z, A, Y, na, rng, 12)}
    for k in ks:
        if k * 12 <= len(Z) // 2:
            g[str(k)] = _holdout_gain_k(Z, A, Y, na, k, rng, 12)
    print("قابلیت تقسیم با شکل (کاهش خطای نتیجه روی داده‌ی دیده‌نشده؛ آستانه ۰٫۲۵ دوتایی، ۰٫۱۲ چندتایی): "
          + "، ".join(f"K={k}: {v:.2f}" for k, v in g.items()))
    og = []
    for a in range(na):
        Ya = Y[A == a]
        og.append(f"کار{a}: {_outcome_gain(Ya, 6, rng):.2f}" if len(Ya) >= 40 else f"کار{a}: -")
    print("ساختار خودِ نتیجه‌ها بدون شکل (K=6؛ ≈۰٫۳ یعنی نویز، بالای ۰٫۶ یعنی چند گروه واقعی): " + "، ".join(og))
    print("(اگه نتیجه‌ها گروه‌بندی دارن ولی تقسیم با شکل پایینه: شکل نمی‌تونه دسته‌های توی غول رو از هم جدا کنه.)")


def print_table(step, rows):
    print(f"\n── گام {step}: وضعیت هر دسته ──")
    print(f"{'دسته':<14}{'دقت':>6}{'مفهوم':>7}{'n':>6}{'خلوص':>7}{'سهم':>6}{'پوشش':>6}{'نسبت':>7}{'درهم':>6}{'اسم':>6}   قاطی با")
    for r in rows:
        print(f"{NAMES[r['cls']]:<14}{100 * r['acc']:>5.0f}%{r['top']:>7}{r['n']:>6}{100 * r['purity']:>6.0f}%"
              f"{100 * r['share']:>5.0f}%{r['cover']:>6}{('-' if r['ratio'] is None else format(r['ratio'], '.1f')):>7}"
              f"{'بله' if r['mixed'] else '-':>6}{r['word']:>6}   {r['partner']}")


def main():
    seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 7
    cfg = load_cfg("real_images")
    if "--old-words" in sys.argv:
        cfg["split_words"] = "copy"
    cfg.update(parse_overrides(sys.argv))
    data = load_fashion_mnist(os.path.join(ROOT, "data", "fashion_mnist"))
    first = PHASES[0][1]
    world, test, ag = make(copy.deepcopy(cfg), data, list(range(N_ALL)), "all", seed)
    teacher = Teacher(N_ALL, seed=seed, **P_SAY)
    rng = np.random.default_rng(seed)
    ev = Events(ag.brain.concepts, first)
    print(f"تشخیص عمر طولانی: بذر {seed}، اسم‌ها موقع تقسیم: {cfg['split_words']}\n")
    print(f"{'گام':>6}{'دقت اولیه‌ها':>13}{'ادغام‌بین‌دسته':>15}{'ادغام‌هم‌دسته':>14}{'حذف':>6}{'تقسیم':>7}{'چندتایی':>8}{'پاک':>6}{'تصحیح':>8}{'عضویت':>7}{'مسیر':>7}   اسم اولیه‌ها (درست/ساکت/غلط)")
    prev = dict(split=0, multiway=0, pruned=0, fixed=0, adopted=0, routed=0)
    first_rows = {}
    for step in range(0, TOTAL, CHUNK):
        known, _ = known_at(step)
        life(ag, world, teacher, known, CHUNK, rng)
        end = step + CHUNK
        known, _ = known_at(end - 1)
        rows, owner, ids, y = snapshot(ag, test, known, teacher)
        ev.owner = owner           # «صاحب» مفهوم‌ها از همین بازرسی، برای شمردن رویدادهای ۵۰۰۰ گام بعدی
        e = ev.take()
        now = dict(split=ag.sleeper.total["split"], multiway=ag.brain.multiway, pruned=ag.brain.pruned,
                   fixed=ag.brain.fixed, adopted=ag.brain.adopted, routed=ag.brain.routed)
        fr = [r for r in rows if r["cls"] in first]
        words = Counter(r["word"] for r in fr)
        print(f"{end:>6}{100 * np.mean([r['acc'] for r in fr]):>12.0f}%{e['merge_cross']:>15}{e['merge_same']:>14}{e['delete']:>6}"
              f"{now['split'] - prev['split']:>7}{now['multiway'] - prev['multiway']:>8}{now['pruned'] - prev['pruned']:>6}{now['fixed'] - prev['fixed']:>8}{now['adopted'] - prev['adopted']:>7}{now['routed'] - prev['routed']:>7}"
              f"   {words['درست']}/{words['ساکت']}/{words['غلط']}", flush=True)
        prev = now
        if end in SNAPSHOTS:
            r = ag.brain.router
            print("\nمسیریاب: " + ("هنوز آموزش ندیده" if r is None or r.W is None else
                  f"{len(r.ids)} مفهوم، {r.n_train} رویداد آموزشی، دقت روی داده‌ی کنار گذاشته‌شده‌ی خودش {100 * r.val_acc:.0f}٪ (حد استفاده {ag.brain.cfg.get('router_min_acc', 0.6)})"))
            first_rows[end] = rows
            print_table(end, rows)
            giant_report(ag, end, ids, y)
            print()
    a, b = first_rows[SNAPSHOTS[0]], first_rows[SNAPSHOTS[-1]]
    print("\n── خلاصه: دسته‌های اولیه، گام %d ← %d ──" % (SNAPSHOTS[0], SNAPSHOTS[-1]))
    print(f"{'دسته':<14}{'دقت':>10}{'خلوص':>12}{'سهم':>12}{'پوشش':>8}   احتمالاً")
    for ra in a:
        rb = next(r for r in b if r["cls"] == ra["cls"])
        if ra["acc"] - rb["acc"] < 0.10:
            why = "-"
        elif rb["cover"] > ra["cover"] + 1 or rb["share"] < ra["share"] - 0.15:
            why = "تکه‌تکه شده (ج)"
        elif rb["purity"] < ra["purity"] - 0.15:
            why = "درهم شده (ب)"
        else:
            why = "مفهوم عوض شده/ادغام (الف) یا قاطی با دسته‌ی تازه"
        print(f"{NAMES[ra['cls']]:<14}{100 * ra['acc']:>4.0f}→{100 * rb['acc']:<4.0f}{100 * ra['purity']:>6.0f}→{100 * rb['purity']:<4.0f}"
              f"{100 * ra['share']:>6.0f}→{100 * rb['share']:<4.0f}{ra['cover']:>4}→{rb['cover']:<3}   {why}")
    print("\n(ستون «احتمالاً» قاعده‌ی ساده‌ست، نه حکم: ببین با جدول‌ها و ستون‌های رویداد جور درمیاد یا نه.)")


if __name__ == "__main__":
    main()  