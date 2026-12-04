"""
تشخیص دسته از روی «رفتار» (نتیجه‌ی کارها)، نه فقط شکل ظاهری.

ایده: وقتی دو دسته شبیه هم‌اند ولی با کارها جواب متفاوت می‌دن، مدل دنیا اون‌ها رو از هم جدا
می‌کنه (دقت پیش‌بینی ۷۹٪ تا ۹۶٪ حتی وقتی مفهوم‌های ظاهری فرو می‌پاشن). پس هر شیء رو با
«پروفایل رفتارش» نشون می‌دیم: پیش‌بینی نتیجه‌ی مدل دنیا برای هر کار قابل‌پیش‌بینی، پشت‌سرهم.
بعد اون پروفایل‌ها رو خوشه‌بندی می‌کنیم.

دو مرحله:
  ۱) خوشه‌بندی «رهبر»: هر نقطه یا به نزدیک‌ترین رهبر می‌چسبه یا رهبر جدیدی می‌شه. شعاع = چند برابر
     فاصله‌ی معمول نزدیک‌ترین همسایه (خوشه‌های خالص ولی ریزتر از لازم می‌سازه).
  ۲) ادغام: دو خوشه وقتی یکی می‌شن که فاصله‌ی میانگین پروفایل‌هاشون از «مقیاس نویز» کمتر باشه.
     مقیاس نویز از خطای پیش‌بینی خود مدل دنیا برآورد می‌شه: √(تعداد ابعاد × خطا).

noise_mult مهم‌ترین تنظیمه: کوچیک‌تر = خوشه‌های ریزتر و خالص‌تر، بزرگ‌تر = ادغام بیشتر.
هیچ برچسب بیرونی‌ای استفاده نمی‌شه.
"""
import numpy as np


def behavior_profile(wm, Z, actions):
    """برای هر بردار مفهوم، نتیجه‌ی پیش‌بینی‌شده‌ی همه‌ی کارهای قابل‌پیش‌بینی پشت‌سرهم."""
    Z = np.atleast_2d(Z)
    return np.hstack([np.stack([wm.predict(z, a) for z in Z]) for a in actions])


def noise_scale(wm, Z, A, Y, actions):
    """مقیاس نویز پروفایل‌ها = √(ابعاد پروفایل × میانگین خطای پیش‌بینی کارهای قابل‌پیش‌بینی)."""
    err = np.mean([wm.error_on(Z[A == a], A[A == a], Y[A == a]) for a in actions])
    return float(np.sqrt(len(actions) * wm.od * err))


def _leader(E, r):
    centers, labels = [], []
    for e in E:
        if centers:
            d = np.linalg.norm(np.array(centers) - e, axis=1)
            j = int(d.argmin())
            if d[j] <= r:
                labels.append(j)
                continue
        centers.append(e.copy())
        labels.append(len(centers) - 1)
    return np.array(labels), len(centers)


def cluster_behavior(E, scale, noise_mult=1.8, leader_mult=3.0):
    """خوشه‌بندی پروفایل‌ها. خروجی: (برچسب هر نقطه، تعداد خوشه)."""
    D = np.linalg.norm(E[:, None] - E[None], axis=2)
    np.fill_diagonal(D, np.inf)
    labels, k = _leader(E, leader_mult * float(np.median(D.min(axis=1))))
    groups = {c: list(np.flatnonzero(labels == c)) for c in range(k)}
    t = noise_mult * scale
    while len(groups) > 1:
        ids = list(groups)
        mus = {c: E[groups[c]].mean(axis=0) for c in ids}
        best = None
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                d = float(np.linalg.norm(mus[a] - mus[b]))
                if best is None or d < best[0]:
                    best = (d, a, b)
        if best[0] >= t:
            break
        groups[best[1]] += groups.pop(best[2])
    out = np.zeros(len(E), dtype=int)
    for new, idx in enumerate(groups.values()):
        out[idx] = new
    return out, len(groups)
