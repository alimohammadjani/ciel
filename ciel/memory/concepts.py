"""
حافظه‌ی مفاهیم (دانش خلاصه‌شده).

هر مفهوم (مثلاً «سیب») فقط چند عدد نگه می‌داره، نه همه‌ی نمونه‌ها:
  میانگین بردارها، مجموع مربع فاصله‌ها از میانگین (برای پراکندگی)، تعداد نمونه، و کلمه‌های وصل‌شده.
میانگین و پراکندگی به‌صورت تدریجی (نمونه به نمونه) به‌روز می‌شن، پس نیازی به نگه‌داشتن همه‌ی نمونه‌ها نیست.

مرحله‌ی ۷ (دو چیز تازه):
  ۱) پراکندگی هر بُعد جدا (m2) نگه‌داشته می‌شه، تا «نمونه‌ی مصنوعی» از مفهوم قدیمی بشه ساخت.
  ۲) هر مفهوم «رفتارش» رو هم نگه می‌داره: برای هر کار، میانگین و پراکندگی نتیجه («سیب + گاز ← شیرین»).
     این همون دانش خلاصه‌شده‌ی بخش ۴ طراحیه و دو کار می‌کنه:
       - مرور مصنوعی در خواب (بدون نیاز به خاطره‌ی خام)
       - جلوگیری از ادغام دو مفهومی که رفتارشون فرق داره
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Concept:
    id: int
    mean: np.ndarray
    ssq: float = 0.0                       # مجموع مربع فاصله‌ی اعضا از میانگین
    n: int = 1                             # تعداد نمونه‌های دیده‌شده
    born: int = 0                          # زمان ساخته شدن
    words: dict = field(default_factory=dict)  # کلمه ← وزن پیوند (برای مرحله‌ی بعد)
    m2: np.ndarray = None                  # مجموع مربع فاصله‌ی اعضا از میانگین، برای هر بُعد جدا
    out_n: np.ndarray = None               # برای هر کار: تعداد نتیجه‌های دیده‌شده
    out_mean: np.ndarray = None            # برای هر کار: میانگین نتیجه (کار × بُعد نتیجه)
    out_ssq: np.ndarray = None             # برای هر کار: مجموع مربع فاصله‌ی نتیجه‌ها از میانگینشون


class ConceptMemory:
    def __init__(self, dim, init_spread=2.0, prior_weight=3.0, spread_cap=0.0):
        self.dim = dim
        self.init_spread = init_spread
        self.prior_weight = prior_weight
        self.spread_cap = spread_cap     # ۰ = خاموش؛ وگرنه سقف پراکندگی هر مفهوم (ضریبی از پراکندگی مفهوم‌های پرتجربه)
        self.concepts = {}
        self._next_id = 0
        self.n_actions = 0
        self.out_dim = 0
        self.registry = None             # EntityRegistry اختیاری (ciel/entities.py)؛ None = رفتار قبلی، بدون شناسه‌ی موجودیت
        self.domain = "objects"          # نام حوزه‌ی این حافظه (کلید ثبت‌کننده)
        self.tree = None                 # ConceptTree اختیاری (ciel/tree.py)؛ None = جستجوی کامل مثل قبل
        self.tree_min = 30               # با کم‌تر از این تعداد مفهوم، درخت استفاده نمی‌شه
        self.work = 0                    # چند فاصله توی nearest2 حساب شد (برای سنجش سرعت)

    # ---------- رفتار (نتیجه‌ی کارها) ----------
    @property
    def out_enabled(self):
        return self.n_actions > 0

    def enable_outcomes(self, n_actions, out_dim):
        """ستون‌های «رفتار» رو باز می‌کنه؛ مفهوم‌های موجود هم صفر می‌گیرن."""
        self.n_actions, self.out_dim = n_actions, out_dim
        for c in self.concepts.values():
            self._init_out(c)

    def _init_out(self, c):
        if c.out_n is None:
            c.out_n = np.zeros(self.n_actions)
            c.out_mean = np.zeros((self.n_actions, self.out_dim))
            c.out_ssq = np.zeros(self.n_actions)

    def update_outcome(self, cid, a, y):
        """نتیجه‌ی کار a روی یک عضو این مفهوم (به‌روزرسانی تدریجی میانگین و پراکندگی)."""
        if not self.out_enabled or cid not in self.concepts:
            return
        c = self.concepts[cid]
        self._init_out(c)
        y = np.asarray(y, dtype=np.float64)
        c.out_n[a] += 1
        d = y - c.out_mean[a]
        c.out_mean[a] += d / c.out_n[a]
        c.out_ssq[a] += float(d @ (y - c.out_mean[a]))

    def out_var(self, cid):
        """پراکندگی نتیجه‌ی هر کار (میانگین واریانس هر بُعد). برای کاری که هنوز نتیجه‌ای نداره: بی‌نهایت."""
        c = self.concepts[cid]
        if c.out_n is None:
            return np.full(max(self.n_actions, 1), np.inf)
        return np.where(c.out_n > 0, c.out_ssq / (np.maximum(c.out_n, 1) * self.out_dim), np.inf)

    def behavior_gap(self, i, j, min_n=5):
        """
        دو مفهوم چقدر «رفتار» متفاوتی دارن؟ برای هر کاری که هر دو حداقل min_n نتیجه دارن:
        فاصله‌ی میانگین نتیجه‌ها نسبت به چیزی که فقط از نوسان تصادفی انتظار می‌ره (حدود ۱ = یکی‌ان).
        خروجی: بزرگ‌ترین نسبت روی کارها (۰ اگه هیچ کاری برای مقایسه نیست).
        نویز خالص هر دو طرفش نتیجه‌ی تصادفیه، پس نسبتش ≈ ۱ می‌مونه و دسته‌ی متفاوت حساب نمی‌شه.
        """
        a, b = self.concepts[i], self.concepts[j]
        if a.out_n is None or b.out_n is None:
            return 0.0
        worst = 0.0
        for k in range(self.n_actions):
            na, nb = a.out_n[k], b.out_n[k]
            if na < min_n or nb < min_n:
                continue
            var = (a.out_ssq[k] + b.out_ssq[k]) / ((na + nb) * self.out_dim) + 1e-6
            d2 = float(np.sum((a.out_mean[k] - b.out_mean[k]) ** 2))
            worst = max(worst, d2 / (self.out_dim * var * (1.0 / na + 1.0 / nb)))
        return worst

    def __len__(self):
        return len(self.concepts)

    # ---------- ساخت و به‌روزرسانی ----------
    def create(self, z, t=0, track=True):
        cid = self._next_id
        self._next_id += 1
        mean = np.array(z, dtype=np.float64)
        self.concepts[cid] = Concept(cid, mean, born=t, m2=np.zeros_like(mean))
        if track and self.registry is not None:
            self.registry.new(self.domain, cid)
        if self.tree is not None:
            self.tree.insert(cid, mean)
        if self.out_enabled:
            self._init_out(self.concepts[cid])
        return cid

    def create_from(self, Z, A=None, Y=None, t=0, track=True):
        """مفهوم تازه از یک دسته نمونه (Z) و در صورت وجود نتیجه‌هاشون (کار A، نتیجه Y). خروجی: شماره."""
        Z = np.asarray(Z, dtype=np.float64)
        cid = self.create(Z.mean(axis=0), t, track)
        c = self.concepts[cid]
        c.n = len(Z)
        c.m2 = ((Z - c.mean) ** 2).sum(axis=0)
        c.ssq = float(c.m2.sum())
        if A is not None and self.out_enabled:
            A, Y = np.asarray(A), np.asarray(Y, dtype=np.float64)
            for a in np.unique(A):
                Ya = Y[A == a]
                c.out_n[a] = len(Ya)
                c.out_mean[a] = Ya.mean(axis=0)
                c.out_ssq[a] = float(((Ya - c.out_mean[a]) ** 2).sum())
        return cid

    def delete(self, cid):
        del self.concepts[cid]
        if self.registry is not None:
            self.registry.delete(self.domain, cid)
        if self.tree is not None:
            self.tree.remove(cid)

    def update(self, cid, z):
        """نمونه‌ی تازه رو به مفهوم اضافه می‌کنه (به‌روزرسانی تدریجی میانگین و پراکندگی)."""
        c = self.concepts[cid]
        c.n += 1
        delta = z - c.mean
        c.mean = c.mean + delta / c.n
        c.ssq += float(delta @ (z - c.mean))
        if c.m2 is not None:
            c.m2 = c.m2 + delta * (z - c.mean)

    def remove(self, cid, z):
        """معکوسِ update: یک نمونه رو از آمار مفهوم برمی‌داره. اگه مفهوم کوچیکه (n ≤ ۲) کاری نمی‌کنه و False می‌ده."""
        c = self.concepts[cid]
        if c.n <= 2:
            return False
        z = np.asarray(z, dtype=np.float64)
        mean_after = c.mean
        mean_prev = (c.n * mean_after - z) / (c.n - 1)
        d = (z - mean_prev) * (z - mean_after)
        c.ssq = max(0.0, c.ssq - float(d.sum()))
        if c.m2 is not None:
            c.m2 = np.maximum(c.m2 - d, 0.0)
        c.mean, c.n = mean_prev, c.n - 1
        return True

    # ---------- پراکندگی ----------
    def _prior_spread2(self):
        """میانگین مربع پراکندگی مفهوم‌های باتجربه؛ باور قبلی برای مفهوم‌های کم‌تجربه."""
        vals = [c.ssq / c.n for c in self.concepts.values() if c.n >= 5]
        return float(np.mean(vals)) if vals else self.init_spread ** 2

    def _cap2(self):
        """
        سقف مربع پراکندگی (یا None اگه خاموشه). جلوی حلقه‌ی «پراکنده‌تر ← شعاع جذب بزرگ‌تر ← بلعیدن بیشتر ← پراکنده‌تر» رو می‌گیره:
        هیچ مفهومی شعاع جذبی بزرگ‌تر از spread_cap برابرِ میانه‌ی پراکندگی مفهوم‌های پرتجربه (حداقل ۳۰ عضو) نمی‌گیره.
        """
        if self.spread_cap <= 0:
            return None
        vals = [c.ssq / c.n for c in self.concepts.values() if c.n >= 30]
        if len(vals) < 3:
            return None
        return float(self.spread_cap ** 2 * np.median(vals))

    def spread(self, cid, prior2=None, cap2=None):
        """
        پراکندگی مؤثر مفهوم: ترکیب پراکندگی خودش با باور قبلی (هرچی تجربه‌ی کمتر، وزن باور قبلی بیشتر)،
        ضربدر ضریبی که می‌گه چون میانگین فقط از n نمونه تخمین زده شده، نمونه‌ی بعدی کمی دورتر هم میفته.
        """
        c = self.concepts[cid]
        own2 = c.ssq / c.n
        k = self.prior_weight
        if prior2 is None:
            prior2 = self._prior_spread2()
        s2 = (c.n * own2 + k * prior2) / (c.n + k)
        if cap2 is not None:
            s2 = min(s2, cap2)
        return float(np.sqrt(s2 * (1.0 + 1.0 / c.n)))

    # ---------- جستجو ----------
    def nearest(self, z):
        """
        نزدیک‌ترین مفهوم بر حسب فاصله‌ی نسبی (فاصله تقسیم بر پراکندگی خود مفهوم).
        خروجی: (شماره‌ی مفهوم، فاصله‌ی نسبی). اگه مفهومی نیست: (-1, بی‌نهایت).
        """
        best_id, best_nd = -1, np.inf
        prior2 = self._prior_spread2()   # یک بار حساب می‌شه، نه برای هر مفهوم
        cap2 = self._cap2()
        for cid, c in self.concepts.items():
            nd = float(np.linalg.norm(z - c.mean)) / self.spread(cid, prior2, cap2)
            if nd < best_nd:
                best_id, best_nd = cid, nd
        return best_id, best_nd

    def nearest2(self, z):
        """مثل nearest، ولی فاصله‌ی نسبی دومین مفهوم نزدیک رو هم می‌ده: (شماره، فاصله، فاصله‌ی دومی)."""
        best_id, best_nd, second = -1, np.inf, np.inf
        prior2 = self._prior_spread2()
        cap2 = self._cap2()
        items = None
        if self.tree is not None and len(self.concepts) >= self.tree_min:    # فقط چند شاخه‌ی نزدیک
            ids, cost = self.tree.candidates(z)
            self.work += cost
            items = [(c, self.concepts[c]) for c in ids if c in self.concepts]
            if len(items) < min(2, len(self.concepts)):
                items = None                                                  # نامزد کم بود: جستجوی کامل
        if items is None:
            self.work += len(self.concepts)
            items = self.concepts.items()
        else:
            self.work += len(items)
        for cid, c in items:
            nd = float(np.linalg.norm(z - c.mean)) / self.spread(cid, prior2, cap2)
            if nd < best_nd:
                best_id, best_nd, second = cid, nd, best_nd
            elif nd < second:
                second = nd
        return best_id, best_nd, second

    # ---------- ادغام ----------
    def merge(self, keep, drop):
        """مفهوم drop رو داخل keep می‌ریزه (ترکیب دقیق میانگین و پراکندگی)."""
        a, b = self.concepts[keep], self.concepts[drop]
        n = a.n + b.n
        delta = b.mean - a.mean
        a.ssq = a.ssq + b.ssq + (a.n * b.n / n) * float(delta @ delta)
        if a.m2 is not None and b.m2 is not None:
            a.m2 = a.m2 + b.m2 + (a.n * b.n / n) * delta ** 2
        if a.out_n is not None and b.out_n is not None:
            tot = a.out_n + b.out_n
            for k in range(self.n_actions):
                if b.out_n[k] == 0:
                    continue
                if a.out_n[k] == 0:
                    a.out_n[k], a.out_mean[k], a.out_ssq[k] = b.out_n[k], b.out_mean[k], b.out_ssq[k]
                    continue
                d = b.out_mean[k] - a.out_mean[k]
                a.out_ssq[k] += b.out_ssq[k] + (a.out_n[k] * b.out_n[k] / tot[k]) * float(d @ d)
                a.out_mean[k] = (a.out_n[k] * a.out_mean[k] + b.out_n[k] * b.out_mean[k]) / tot[k]
                a.out_n[k] = tot[k]
        a.mean = (a.n * a.mean + b.n * b.mean) / n
        a.n = n
        a.born = min(a.born, b.born)
        for w, v in b.words.items():
            a.words[w] = a.words.get(w, 0.0) + v
        if self.registry is not None:
            self.registry.merge(self.domain, keep, drop)
        if self.tree is not None:
            self.tree.remove(drop)
        del self.concepts[drop]

    def noise_floor(self, min_n=10):
        """کف نویز نتیجه‌ها از خود داده: چارک پایین واریانس نتیجه‌ی (مفهوم، کار)های پرتجربه (بدون برچسب بیرونی)."""
        v = [c.out_ssq[k] / (c.out_n[k] * self.out_dim)
             for c in self.concepts.values() if c.out_n is not None
             for k in range(self.n_actions) if c.out_n[k] >= min_n]
        return float(np.percentile(v, 25)) + 1e-6 if v else None

    def outcome_fit(self, cid, a, y, max_var, min_obs=15):
        """
        آیا نتیجه‌ی y برای کار a با رفتار شناخته‌شده‌ی مفهوم cid جور درمیاد؟
        خروجی: (قابل‌پیش‌بینی؟، فاصله‌ی نرمال‌شده)، یا (None, None) اگه شاهد کافی نیست.
        قابل‌پیش‌بینی = واریانس نتیجه‌ی این کار توی این مفهوم ≤ max_var. فاصله‌ی نرمال‌شده ≈ ۱ برای عضو واقعی و خیلی بزرگ‌تر برای غریبه.
        """
        c = self.concepts.get(cid)
        if c is None or c.out_n is None or c.out_n[a] < min_obs:
            return None, None
        var = max(float(c.out_ssq[a] / (c.out_n[a] * self.out_dim)), 1e-4)
        d = float(((np.asarray(y, dtype=np.float64) - c.out_mean[a]) ** 2).sum()) / (self.out_dim * var)
        return var <= max_var, d

    def behavior_candidate(self, a, y, z, max_var, min_obs=15, min_members=30, tau=4.0, margin=3.0, max_nd=4.0,
                           exclude=None):
        """
        مفهومی که رفتارش (نتیجه‌ی کار a) هم قابل‌پیش‌بینی‌ست و هم با y جور درمیاد، و از نظر شکل هم دور نیست (فاصله‌ی نرمال‌شده ≤ max_nd).
        اگه دو مفهوم تقریباً به یک اندازه جور باشن (دوقلو)، مبهمه و None برمی‌گردونه. خروجی: (شماره‌ی مفهوم، فاصله) یا None.
        """
        z = np.asarray(z, dtype=np.float64)
        prior2, cap2 = self._prior_spread2(), self._cap2()
        best, second = (np.inf, None), np.inf
        for cid, c in self.concepts.items():
            if cid == exclude or c.n < min_members:
                continue
            pred, d = self.outcome_fit(cid, a, y, max_var, min_obs)
            if not pred or d > tau:
                continue
            if float(np.linalg.norm(z - c.mean)) / self.spread(cid, prior2, cap2) > max_nd:
                continue
            if d < best[0]:
                second, best = best[0], (d, cid)
            elif d < second:
                second = d
        if best[1] is None or second < margin * max(best[0], 1.0):
            return None
        return best[1], best[0]

    def mixed_floor(self, min_obs=10, min_members=100, mode="pairs25", q=0.1):
        """
        «کف نویز» برای تشخیص مفهوم درهم؛ یعنی واریانس نتیجه‌ی قابل‌پیش‌بینی چقدره (None اگه مرجع کافی نیست).
          pairs25    چارک اول واریانس همه‌ی جفت‌های (مفهوم، کار) (همون noise_floor). اگه بیشتر مفهوم‌ها درهم باشن، کف بالا می‌ره
                     و هیچ مفهومی درهم شناخته نمی‌شه (مشاهده‌شده روی عکس واقعی در زندگی طولانی).
          concept10  برای هر مفهوم بزرگ «بهترین کارش» (کمترین واریانس) رو می‌گیره و صدک q (۱۰٪) بین مفهوم‌ها رو کف می‌گذاره:
                     یعنی «بهترین رفتار قابل‌پیش‌بینی که جایی دیده‌ایم». تا وقتی حتی چند مفهوم خالص هست، کف پایین می‌مونه.
        """
        if mode == "pairs25":
            return self.noise_floor(min_obs)
        mins = []
        for c in self.concepts.values():
            if c.out_n is None or c.n < min_members:
                continue
            ok = c.out_n >= min_obs
            if ok.sum() < 2:
                continue
            mins.append(float((c.out_ssq[ok] / (c.out_n[ok] * self.out_dim)).min()))
        if len(mins) < 3:
            return None
        return max(sorted(mins)[int(q * len(mins))], 1e-3)

    def mixed_concepts(self, ratio, min_obs=10, min_members=100, floor_mode="pairs25"):
        """
        مفهوم‌های «درهم» (چند دسته توشون قاطیه): نتیجه‌ی هیچ‌کدوم از کارهاشون قابل‌پیش‌بینی نیست.
        مفهوم خالص حداقل یه کار داره که نتیجه‌ش نزدیک کف نویزه؛ مفهوم درهم همه‌ی کارهاش بیشتر از ratio برابر کفه.
        بدون برچسب بیرونی. خروجی: مجموعه‌ی شماره‌ی مفهوم‌ها.
        """
        floor = self.mixed_floor(min_obs, min_members, floor_mode)
        out = set()
        if floor is None:
            return out
        for cid, c in self.concepts.items():
            if c.out_n is None or c.n < min_members:
                continue
            ok = c.out_n >= min_obs
            if ok.sum() < 2:
                continue
            v = c.out_ssq[ok] / (c.out_n[ok] * self.out_dim)
            if float(v.min()) > ratio * floor:
                out.add(cid)
        return out

    def behavior_match(self, i, j, min_obs=1, floor=None):
        """
        «رفتارشون یکیه؟» برای تکه‌های ریز (حتی یک نمونه) هم کار می‌کنه.
        نتیجه‌های مفهوم کوچک‌تر رو با میانگین و پراکندگیِ «مفهوم بزرگ‌تر» می‌سنجیم (برآورد اون پایداره).
        فقط کارهای قابل‌پیش‌بینی (نتیجه‌ی بزرگ‌تر کم‌پراکنده) شاهد حساب می‌شن؛ نویز خالص شاهد نیست.
        خروجی: میانگین مربع انحراف استاندارد شده‌ی هر نتیجه (≈۱ یعنی یکی‌ان، خیلی بیشتر یعنی فرق دارن)،
        یا None اگه کمتر از min_obs نتیجه‌ی قابل‌پیش‌بینی برای مقایسه هست.
        """
        a, b = self.concepts[i], self.concepts[j]
        if a.out_n is None or b.out_n is None:
            return None
        big, small = (a, b) if a.n >= b.n else (b, a)
        tot, obs = 0.0, 0.0
        for k in range(self.n_actions):
            ns, nb = small.out_n[k], big.out_n[k]
            if ns < 1 or nb < 3:
                continue
            var_big = big.out_ssq[k] / (nb * self.out_dim) + 1e-6
            if var_big > 0.5 * (float(np.sum(big.out_mean[k] ** 2)) / self.out_dim + 1e-6):
                continue                      # کار نویزی (نتیجه‌ی پراکنده): شاهد نیست
            if floor is not None:
                var_big = min(var_big, 4.0 * floor)   # مفهوم بزرگِ درهم‌ریخته پراکندگی‌ش رو پُف نمی‌ده؛ آزمون سخت‌تر می‌شه
            d2 = float(np.sum((small.out_mean[k] - big.out_mean[k]) ** 2)) / self.out_dim
            tot += ns * d2 / (var_big * (1.0 + 1.0 / nb))   # ns نتیجه با میانگین small: ns·d²/var
            obs += ns
        if obs < min_obs:
            return None
        return tot / obs

    def find_merge_pair(self, threshold, max_gap=0.0, loose_threshold=0.0, loose_ratio=0.0,
                        loose_min_obs=1):
        """
        نزدیک‌ترین جفت مفهوم که فاصله‌ی میانگینشون (بر حسب پراکندگی) کمتر از آستانه‌ست.
        max_gap > 0: جفتی که «رفتارشون» واقعاً فرق داره (behavior_gap بیشتر از max_gap) ادغام نمی‌شه،
        حتی اگه شکل ظاهریشون یکی باشه («دو سیب که فقط با گاز زدن فرقشون معلومه»).

        ادغام رفتارمحور (loose_threshold > 0): اگه جفت معمولی پیدا نشد، تکه‌های کوچک (که پراکندگی خودشون
        از باور قبلی پُف کرده و برای همین دیر ادغام می‌شن) با مفهوم بزرگ‌تری ادغام می‌شن که
        ۱) فاصله‌شون تا میانگین بزرگ‌تر کمتر از loose_threshold برابر «پراکندگی خودِ بزرگ‌تر» باشه، و
        ۲) نتیجه‌ی کارهای قابل‌پیش‌بینی‌شون با رفتار بزرگ‌تر جور باشه (behavior_match ≤ loose_ratio).
        بدون شاهد رفتاری ادغام نمی‌شه، پس دسته‌های هم‌شکلِ با رفتار متفاوت (سطح «نزدیک») دست‌نخورده می‌مونن.
        """
        ids = list(self.concepts)
        if len(ids) < 2:
            return None
        prior2 = self._prior_spread2()
        means = np.stack([self.concepts[i].mean for i in ids])
        cap2 = self._cap2()
        sp = np.array([self.spread(i, prior2, cap2) for i in ids])
        d = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=2)
        norm = d / (0.5 * (sp[:, None] + sp[None, :]))
        np.fill_diagonal(norm, np.inf)
        while True:
            a, b = np.unravel_index(np.argmin(norm), norm.shape)
            if not norm[a, b] < threshold:
                break
            if max_gap > 0 and self.behavior_gap(ids[a], ids[b]) > max_gap:
                norm[a, b] = norm[b, a] = np.inf
                continue
            return ids[a], ids[b]
        if loose_threshold <= 0 or loose_ratio <= 0:
            return None
        n = np.array([self.concepts[i].n for i in ids])
        # فاصله بر حسب پراکندگی «مفهوم بزرگ‌تر» (ستونِ بزرگ‌تر)؛ فقط از کوچک به بزرگ
        cand = []
        for x in range(len(ids)):
            for y in range(len(ids)):
                if x != y and n[x] < n[y] and d[x, y] / sp[y] < loose_threshold:
                    cand.append((d[x, y] / sp[y], x, y))
        floor = self.noise_floor()
        for _, x, y in sorted(cand):
            if max_gap > 0 and self.behavior_gap(ids[x], ids[y]) > max_gap:
                continue                       # قانون قبلی (رفتار خیلی متفاوت) برای ادغام بازتر هم برقراره
            m = self.behavior_match(ids[x], ids[y], loose_min_obs, floor)
            if m is not None and m <= loose_ratio:
                return ids[y], ids[x]          # (نگه‌دار، حذف‌شونده)
        return None