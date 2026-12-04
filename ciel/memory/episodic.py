"""
حافظه‌ی رویدادها: هر تجربه یک رکورد.

ورودی خام هم ذخیره می‌شه (نه فقط بردار مفهوم)؛ چون اگه رمزگذار بعداً تغییر کنه،
بردارهای قدیمی بی‌اعتبار می‌شن و باید از روی ورودی خام دوباره ساخته بشن.
وقتی حافظه پر می‌شه، کم‌اهمیت‌ترین رکورد (کمترین تعجب) جا رو خالی می‌کنه.
"""
import numpy as np


class EpisodicMemory:
    def __init__(self, capacity, input_dim, concept_dim):
        self.capacity = capacity
        self.raw = np.zeros((capacity, input_dim), dtype=np.float32)
        self.z = np.zeros((capacity, concept_dim), dtype=np.float32)
        self.t = np.full(capacity, -1, dtype=np.int64)          # زمان ثبت
        self.concept = np.full(capacity, -1, dtype=np.int64)    # مفهوم اختصاص‌یافته (-1: هنوز هیچ)
        self.importance = np.zeros(capacity, dtype=np.float32)  # اهمیت (اینجا: میزان تعجب)
        self.used = np.zeros(capacity, dtype=bool)
        # کلمه‌ای که همزمان با این رویداد شنیده شد (None: هیچ). برای اینکه وقتی مفهومی تقسیم می‌شه، اسم‌ها
        # به تکه‌ای برسن که شاهدش رو داره، نه به همه‌ی تکه‌ها.
        self.word = np.full(capacity, None, dtype=object)
        # تجربه‌ی کامل (کار، نتیجه، حس لحظه)؛ تا enable_experience صدا زده نشه خالیه
        self.action = np.full(capacity, -1, dtype=np.int64)
        self.has_exp = np.zeros(capacity, dtype=bool)
        self.outcome = None
        self.feeling = None
        # balanced=True: وقتی جا کم میاد از «شلوغ‌ترین مفهوم» پاک می‌کنه، نه از کم‌اهمیت‌ترین کل حافظه؛
        # وگرنه چیزهای قدیمیِ تسلط‌یافته (اهمیت کم) اول از همه فراموش می‌شن و مفهوم‌های قدیمی از حافظه محو می‌شن.
        self.balanced = False

    def __len__(self):
        return int(self.used.sum())

    def add(self, raw, z, t, concept_id, importance):
        """رکورد رو ثبت می‌کنه و شماره‌ی خونه‌اش رو برمی‌گردونه."""
        free = np.flatnonzero(~self.used)
        if len(free):
            i = int(free[0])
        else:
            # حافظه پره: کم‌اهمیت‌ترین رکورد (در تساوی، قدیمی‌تر) جا رو خالی می‌کنه
            imp = np.where(self.used, self.importance, np.inf)
            if self.balanced:
                counts = np.bincount(self.concept + 1)               # -1 (بدون مفهوم) می‌شه خونه‌ی ۰
                crowded = int(np.argmax(counts)) - 1
                imp = np.where(self.concept == crowded, imp, np.inf)
            i = int(np.argmin(imp))
        self.raw[i], self.z[i], self.t[i] = raw, z, t
        self.concept[i], self.importance[i], self.used[i] = concept_id, importance, True
        self.action[i], self.has_exp[i] = -1, False   # جای قبلی ممکنه تجربه‌ی کامل داشته
        self.word[i] = None
        return i

    def tag_word(self, i, t, word):
        """کلمه‌ی شنیده‌شده رو روی رکورد می‌گذاره. اگه جاش عوض شده باشه False."""
        if not self.valid(i, t):
            return False
        self.word[i] = word
        return True

    def search(self, z, k=5):
        """k نزدیک‌ترین رکورد به z. خروجی: (شماره‌ها، فاصله‌ها)."""
        idx = np.flatnonzero(self.used)
        if len(idx) == 0:
            return idx, np.array([])
        d = np.linalg.norm(self.z[idx] - z, axis=1)
        order = np.argsort(d)[:k]
        return idx[order], d[order]

    def valid(self, i, t):
        """آیا خونه‌ی i هنوز همون رکوردی هست که زمان t ثبت شده بود؟ (ممکنه جاش عوض شده باشه)"""
        return bool(self.used[i] and self.t[i] == t)

    def relabel(self, old_id, new_id):
        """وقتی دو مفهوم ادغام می‌شن، رکوردها هم به‌روز می‌شن."""
        self.concept[self.concept == old_id] = new_id

    # ---------- تجربه‌ی کامل: کار، نتیجه، حس لحظه ----------
    def enable_experience(self, out_dim, n_feel):
        """ستون‌های «نتیجه» و «حس لحظه» رو باز می‌کنه (برای خواب و مرور)."""
        self.outcome = np.zeros((self.capacity, out_dim), dtype=np.float32)
        self.feeling = np.zeros((self.capacity, n_feel), dtype=np.float32)

    def annotate(self, i, t, action, outcome, feeling, importance):
        """بعد از اینکه نتیجه‌ی کار معلوم شد، رکورد رو کامل می‌کنه. اگه جاش عوض شده باشه False."""
        if not self.valid(i, t):
            return False
        self.action[i] = action
        self.outcome[i] = outcome
        self.feeling[i] = feeling
        self.importance[i] = importance
        self.has_exp[i] = True
        return True

    def fill(self):
        """نسبت پُری حافظه (۰ تا ۱)."""
        return len(self) / self.capacity

    def sample(self, k, rng, power=1.0, balance=0.0):
        """
        k رکورد کامل برای مرور. خروجی: شماره‌ها.
        احتمال = (۱-balance) × «متناسب با اهمیت» + balance × «هر مفهوم به‌اندازه‌ی بقیه».
        balance=0.5 یعنی نیمی از مرور سراغ چیزهای مهمه و نیمی سراغ همه‌ی چیزهایی که بلده
        (تا چیزهای قدیمیِ تسلط‌یافته که اهمیتشون کمه فراموش نشن).
        """
        idx = np.flatnonzero(self.used & self.has_exp)
        if len(idx) == 0:
            return idx
        w = np.minimum(self.importance[idx].astype(np.float64), 1e6) ** power + 1e-6
        p = w / w.sum()
        if balance > 0:
            lab = self.concept[idx] + 1
            cnt = np.bincount(lab)
            q = 1.0 / (cnt[lab] * len(cnt[cnt > 0]))
            p = (1 - balance) * p + balance * q
        return rng.choice(idx, size=k, p=p / p.sum())

    def boost(self, idx, factor):
        self.importance[idx] = np.minimum(self.importance[idx] * factor, 1e6)

    def decay(self, factor):
        """همه‌ی اهمیت‌ها کمی کم می‌شن؛ چیزی که مرور نشه آروم‌آروم فراموش می‌شه."""
        self.importance[self.used] = np.minimum(self.importance[self.used], 1e6) * factor

    def forget(self, keep):
        """کم‌اهمیت‌ترین رکوردها رو پاک می‌کنه تا فقط keep رکورد بمونه. خروجی: تعداد پاک‌شده."""
        idx = np.flatnonzero(self.used)
        extra = len(idx) - int(keep)
        if extra <= 0:
            return 0
        imp = np.minimum(self.importance[idx], 1e6)
        order = np.lexsort((self.t[idx], imp))      # اول کم‌اهمیت، در تساوی قدیمی‌تر
        if not self.balanced:
            self.used[idx[order[:extra]]] = False
            return extra
        # متوازن: هر بار از شلوغ‌ترین مفهوم، کم‌اهمیت‌ترینش پاک می‌شه
        import heapq
        groups = {}
        for j in order:                               # هر گروه از کم‌اهمیت به پُراهمیت مرتب می‌مونه
            groups.setdefault(int(self.concept[idx[j]]), []).append(int(idx[j]))
        heap = [(-len(v), c) for c, v in groups.items()]
        heapq.heapify(heap)
        ptr = {c: 0 for c in groups}
        for _ in range(extra):
            neg, c = heapq.heappop(heap)
            self.used[groups[c][ptr[c]]] = False
            ptr[c] += 1
            if -neg - 1 > 0:
                heapq.heappush(heap, (neg + 1, c))
        return extra
