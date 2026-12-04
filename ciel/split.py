"""
جداسازی مفهوم (مکمل ادغام در خواب).

مشکل: ادغام یک‌طرفه‌ست. اگه دو دسته‌ی شبیه هم (دو سیب که فقط با گاز زدن فرقشون معلومه) یک بار تو یک
مفهوم ریخته بشن، هیچ راهی برای جداشدن دوباره‌شون نیست و «تعجب» اون مفهوم همیشه بالا می‌مونه.

ایده: یک مفهوم رو وقتی دو نیم می‌کنیم که «شکل ظاهری» به‌تنهایی بتونه رفتارش رو بهتر پیش‌بینی کنه.
  ۱) اعضای مفهوم رو (از حافظه‌ی رویدادها: بردار + کار + نتیجه) با یک خوشه‌بندی دوتایی که هم شکل و هم نتیجه
     رو می‌بینه نیم می‌کنیم (بیشینه‌سازی احتمال، مثل k-means ولی با نتیجه‌ی هر کار).
  ۲) آیا این تقسیم واقعیه یا نوسان تصادفی؟ نصف داده‌ها رو کنار می‌ذاریم و فقط با «شکل» (بدون دیدن نتیجه)
     اونا رو به دو طرف می‌فرستیم؛ بعد می‌سنجیم نتیجه‌ی واقعی‌شون چقدر بهتر از «یک میانگین برای همه» پیش‌بینی
     می‌شه (کاهش خطا، روی داده‌ی دیده‌نشده). نصفه‌ها جاشون رو هم عوض می‌کنن (دو دور).
  نویز خالص (کار «تکون دادن») هیچ‌وقت با شکل ربط نداره، پس کاهشش صفره و جلوی تقسیم رو نمی‌گیره، ولی خودش
  هم باعث تقسیم قلابی نمی‌شه؛ فقط وقتی تقسیم می‌کنیم که کارهای قابل‌پیش‌بینی بهتر بشن.

هیچ برچسب بیرونی‌ای استفاده نمی‌شه.
"""
import numpy as np


def _stats(Z, A, Y, L, na, shrink=2.0):
    """آمار هر نیم: میانگین شکل، پراکندگی شکل (مشترک)، میانگین نتیجه‌ی هر کار، پراکندگی نتیجه‌ی هر کار."""
    n, d = Z.shape
    zm = np.stack([Z[L == k].mean(axis=0) for k in (0, 1)])
    sz2 = float(((Z - zm[L]) ** 2).sum() / (n * d)) + 1e-9
    od = Y.shape[1]
    mu = np.zeros((2, na, od))
    s2 = np.ones(na)
    gm = np.zeros((na, od))
    for a in range(na):
        m = A == a
        if not m.any():
            continue
        ya, la = Y[m], L[m]
        gm[a] = ya.mean(axis=0)
        for k in (0, 1):
            mk = la == k
            mu[k, a] = (ya[mk].sum(axis=0) + shrink * gm[a]) / (mk.sum() + shrink)
        s2[a] = float(((ya - mu[la, a]) ** 2).mean()) + 1e-4
    return zm, sz2, mu, s2, gm


def _loglik(Z, A, Y, zm, sz2, mu, s2, na):
    ll = np.zeros((len(Z), 2))
    for k in (0, 1):
        ll[:, k] = -((Z - zm[k]) ** 2).sum(axis=1) / (2 * sz2)
        for a in range(na):
            m = A == a
            if m.any():
                ll[m, k] -= ((Y[m] - mu[k, a]) ** 2).sum(axis=1) / (2 * s2[a])
    return ll


def _em(Z, A, Y, na, L, min_side, iters=15):
    """خوشه‌بندی دوتایی شکل+نتیجه. خروجی: (برچسب‌ها، آمار، امتیاز) یا None اگه یک طرف خالی شد."""
    for _ in range(iters):
        if min(int((L == 0).sum()), int((L == 1).sum())) < min_side:
            return None
        st = _stats(Z, A, Y, L, na)
        ll = _loglik(Z, A, Y, *st[:4], na)
        newL = ll.argmax(axis=1)
        if (newL == L).all():
            break
        L = newL
    if min(int((L == 0).sum()), int((L == 1).sum())) < min_side:
        return None
    st = _stats(Z, A, Y, L, na)
    score = float(_loglik(Z, A, Y, *st[:4], na).max(axis=1).sum())
    return L, st, score


def _inits(Z, rng, n_random=3):
    """چند شروع: تقسیم روی مهم‌ترین جهت تغییرات + چند شروع تصادفی (نزدیک‌ترین به دو عضو تصادفی)."""
    Zc = Z - Z.mean(axis=0)
    v = np.linalg.svd(Zc, full_matrices=False)[2][0]
    p = Zc @ v
    yield (p > np.median(p)).astype(int)
    for _ in range(n_random):
        i, j = rng.choice(len(Z), 2, replace=False)
        yield (np.linalg.norm(Z - Z[j], axis=1) < np.linalg.norm(Z - Z[i], axis=1)).astype(int)


def _best_em(Z, A, Y, na, rng, min_side):
    best = None
    for L0 in _inits(Z, rng):
        r = _em(Z, A, Y, na, L0, min_side)
        if r is not None and (best is None or r[2] > best[2]):
            best = r
    return best


def shape_classifier(zm, sz2, counts):
    """طبقه‌بندی فقط با شکل (تفکیک‌گر خطی با پراکندگی مشترک). خروجی: تابع Z ← برچسب ۰/۱."""
    w = (zm[1] - zm[0]) / sz2
    b = -0.5 * float((zm[1] + zm[0]) @ w) + float(np.log((counts[1] + 1.0) / (counts[0] + 1.0)))
    return lambda Z: (np.atleast_2d(Z) @ w + b > 0).astype(int)


def _holdout_gain(Z, A, Y, na, rng, min_side):
    """دو دور: نصف اول آموزش و نصف دوم آزمون، بعد برعکس. خروجی: میانگین کاهش خطای نتیجه (۱ = کامل، ۰ = هیچ)."""
    n = len(Z)
    perm = rng.permutation(n)
    halves = (perm[: n // 2], perm[n // 2:])
    gains = []
    for tr, te in (halves, halves[::-1]):
        r = _best_em(Z[tr], A[tr], Y[tr], na, rng, min_side)
        if r is None:
            return 0.0
        L, (zm, sz2, mu, s2, gm), _ = r
        pred = shape_classifier(zm, sz2, np.bincount(L, minlength=2))(Z[te])
        if min(int((pred == 0).sum()), int((pred == 1).sum())) < max(3, min_side // 4):
            return 0.0
        before = float(((Y[te] - gm[A[te]]) ** 2).sum())
        after = float(((Y[te] - mu[pred, A[te]]) ** 2).sum())
        gains.append(1.0 - after / max(before, 1e-9))
    return float(np.mean(gains))


def find_split(Z, A, Y, n_actions, rng, min_n=60, min_gain=0.25, min_side=12):
    """
    Z (n×d) بردار اعضا، A (n) کار انجام‌شده، Y (n×out) نتیجه‌شون.
    خروجی: None اگه تقسیم لازم نیست؛ وگرنه دیکشنری:
        labels  برچسب ۰/۱ هر عضو (بر اساس شکل+نتیجه)
        classify  تابعی که فقط از روی شکل می‌گه عضو تازه به کدوم نیم می‌ره
        gain  کاهش خطای نتیجه روی داده‌ی دیده‌نشده
    """
    Z, Y = np.asarray(Z, np.float64), np.asarray(Y, np.float64)
    A = np.asarray(A)
    if len(Z) < min_n:
        return None
    gain = _holdout_gain(Z, A, Y, n_actions, rng, min_side)
    if gain < min_gain:
        return None
    r = _best_em(Z, A, Y, n_actions, rng, min_side)
    if r is None:
        return None
    L, (zm, sz2, *_), _ = r
    return dict(labels=L, classify=shape_classifier(zm, sz2, np.bincount(L, minlength=2)), gain=gain)


# =====================================================================
# تقسیم چندتایی (K نیم به‌جای دو نیم)
#
# چرا: تقسیم دوتایی برای مخلوط «دو دسته» ساخته شده. مفهومی که ده دسته توش قاطیه رو دو نیم کنی، هر نیم هنوز پنج
# دسته داره و خطای نتیجه تقریباً کم نمی‌شه، پس آزمون اعتبار هیچ‌وقت قبول نمی‌کنه (روی عکس واقعی: کاهش خطا ≈ ۰٫۰۵).
# راه‌حل: همون خوشه‌بندی «شکل + نتیجه» ولی با K خوشه. K رو آزمون اعتبار روی داده‌ی دیده‌نشده انتخاب می‌کنه:
# کوچیک‌ترین K که کاهش خطای نتیجه‌ش نزدیک بهترین باشه. هیچ برچسب بیرونی‌ای استفاده نمی‌شه.
# =====================================================================
def _stats_k(Z, A, Y, L, K, na, shrink=2.0):
    n, d = Z.shape
    zm = np.stack([Z[L == k].mean(axis=0) for k in range(K)])
    sz2 = float(((Z - zm[L]) ** 2).sum() / (n * d)) + 1e-9
    od = Y.shape[1]
    mu = np.zeros((K, na, od))
    s2 = np.ones(na)
    gm = np.zeros((na, od))
    for a in range(na):
        m = A == a
        if not m.any():
            continue
        ya, la = Y[m], L[m]
        gm[a] = ya.mean(axis=0)
        for k in range(K):
            mk = la == k
            mu[k, a] = (ya[mk].sum(axis=0) + shrink * gm[a]) / (mk.sum() + shrink)
        s2[a] = float(((ya - mu[la, a]) ** 2).mean()) + 1e-4
    return zm, sz2, mu, s2, gm


def _loglik_k(Z, A, Y, zm, sz2, mu, s2, na):
    ll = -((Z[:, None, :] - zm[None]) ** 2).sum(axis=2) / (2 * sz2)
    for a in range(na):
        m = A == a
        if m.any():
            ll[m] -= ((Y[m][:, None, :] - mu[:, a][None]) ** 2).sum(axis=2) / (2 * s2[a])
    return ll


def _em_k(Z, A, Y, na, K, L, min_side, iters=15):
    """خوشه‌بندی K‌تایی شکل+نتیجه. خروجی: (برچسب‌ها، آمار، امتیاز) یا None اگه خوشه‌ای از min_side کوچیک‌تر شد."""
    for _ in range(iters):
        if np.bincount(L, minlength=K).min() < min_side:
            return None
        st = _stats_k(Z, A, Y, L, K, na)
        newL = _loglik_k(Z, A, Y, *st[:4], na).argmax(axis=1)
        if (newL == L).all():
            break
        L = newL
    if np.bincount(L, minlength=K).min() < min_side:
        return None
    st = _stats_k(Z, A, Y, L, K, na)
    return L, st, float(_loglik_k(Z, A, Y, *st[:4], na).max(axis=1).sum())


def _init_k(Z, K, rng, lloyd=5):
    """شروع: k-means++ فقط روی شکل، با چند دور k-means."""
    C = [Z[int(rng.integers(len(Z)))]]
    for _ in range(K - 1):
        d = np.min(((Z[:, None, :] - np.array(C)[None]) ** 2).sum(axis=2), axis=1) + 1e-12
        C.append(Z[int(rng.choice(len(Z), p=d / d.sum()))])
    C = np.array(C)
    for _ in range(lloyd):
        L = ((Z[:, None, :] - C[None]) ** 2).sum(axis=2).argmin(axis=1)
        C = np.array([Z[L == k].mean(axis=0) if (L == k).any() else C[k] for k in range(K)])
    return ((Z[:, None, :] - C[None]) ** 2).sum(axis=2).argmin(axis=1)


def _best_em_k(Z, A, Y, na, K, rng, min_side, restarts=4):
    best = None
    for _ in range(restarts):
        r = _em_k(Z, A, Y, na, K, _init_k(Z, K, rng), min_side)
        if r is not None and (best is None or r[2] > best[2]):
            best = r
    return best


def shape_classifier_k(zm, sz2, counts):
    """طبقه‌بندی فقط با شکل: نزدیک‌ترین میانگین (پراکندگی مشترک) با کمی اثر فراوانی. خروجی: تابع Z ← برچسب ۰..K-1."""
    logp = np.log(np.asarray(counts, dtype=np.float64) + 1.0)

    def classify(Z):
        Z = np.atleast_2d(Z)
        return (-((Z[:, None, :] - zm[None]) ** 2).sum(axis=2) / (2 * sz2) + logp).argmax(axis=1)
    return classify


def _holdout_gain_k(Z, A, Y, na, K, rng, min_side):
    """مثل _holdout_gain ولی برای K خوشه: کاهش خطای نتیجه روی نیمه‌ی دیده‌نشده (۱ = کامل، ۰ = هیچ، منفی = بدتر)."""
    n = len(Z)
    perm = rng.permutation(n)
    halves = (perm[: n // 2], perm[n // 2:])
    gains = []
    for tr, te in (halves, halves[::-1]):
        r = _best_em_k(Z[tr], A[tr], Y[tr], na, K, rng, min_side)
        if r is None:
            return 0.0
        L, (zm, sz2, mu, s2, gm), _ = r
        pred = shape_classifier_k(zm, sz2, np.bincount(L, minlength=K))(Z[te])
        if len(np.unique(pred)) < 2:
            return 0.0
        before = float(((Y[te] - gm[A[te]]) ** 2).sum())
        after = float(((Y[te] - mu[pred, A[te]]) ** 2).sum())
        gains.append(1.0 - after / max(before, 1e-9))
    return float(np.mean(gains))


def find_multiway_split(Z, A, Y, n_actions, rng, min_n=60, min_gain=0.12, min_side=12, ks=(3, 4, 6, 8), tol=0.03):
    """
    تقسیم به K نیم. ورودی مثل find_split. خروجی: None یا دیکشنری:
        labels   برچسب ۰..K-1 هر عضو (شکل+نتیجه)
        classify تابعی که فقط از روی شکل می‌گه عضو تازه به کدوم نیم می‌ره
        gain     کاهش خطای نتیجه روی داده‌ی دیده‌نشده برای K انتخاب‌شده
        k        تعداد نیم‌ها
        gains    کاهش خطا برای هر K آزمون‌شده (برای تشخیص)
    آستانه‌ی min_gain از حالت دوتایی کم‌تره: وقتی K زیاده، هر عضوِ بد طبقه‌بندی‌شده خطا رو از «یک میانگین» هم بدتر می‌کنه،
    پس حتی تقسیم درست کاهش خطای کوچیک‌تری نشون می‌ده.
    """
    Z, Y, A = np.asarray(Z, np.float64), np.asarray(Y, np.float64), np.asarray(A)
    if len(Z) < min_n:
        return None
    cand = [k for k in ks if k * min_side <= len(Z) // 2]
    if not cand:
        return None
    gains = {k: _holdout_gain_k(Z, A, Y, n_actions, k, rng, min_side) for k in cand}
    best = max(gains.values())
    if best < min_gain:
        return None
    k = min(k for k, g in gains.items() if g >= best - tol)
    r = _best_em_k(Z, A, Y, n_actions, k, rng, min_side)
    if r is None:
        return None
    L, (zm, sz2, *_), _ = r
    return dict(labels=L, classify=shape_classifier_k(zm, sz2, np.bincount(L, minlength=k)),
                gain=gains[k], k=k, gains=gains)
