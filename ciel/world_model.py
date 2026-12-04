"""
مدل دنیا: «مفهوم + کار ← نتیجه‌ی احتمالی».

یک شبکه‌ی خیلی کوچک (یک لایه‌ی میانی) به‌صورت خالص نامپای؛ روی پردازنده می‌چرخه و به GPU نیازی نداره.
خطای پیش‌بینی همون «تعجب»ـه: هر بار که observe صدا زده می‌شه، اول پیش‌بینی می‌کنه، خطا رو حساب
می‌کنه و برمی‌گردونه، بعد از همون تجربه یاد می‌گیره.

LearningTracker «پیشرفت یادگیری» رو هر (مفهوم، کار) جدا نگه می‌داره: دو میانگین متحرک از خطا،
یکی کند و یکی سریع. اگه خطای کند از سریع بیشتر باشه یعنی داره بهتر می‌شه (پیشرفت مثبت).
نویز خالص هرگز پیشرفت نمی‌کنه، پس بعداً کنجکاوی رو به «پیشرفت» وصل می‌کنیم نه به «تعجب».
"""
import numpy as np


class LearningTracker:
    def __init__(self, fast=0.15, slow=0.03, min_count=8):
        # پنجره‌های بلندتر از نسخه‌ی قبل: خطای نویز پرنوسانه و پنجره‌ی کوتاه پیشرفت قلابی می‌ساخت
        self.fast_a, self.slow_a, self.min_count = fast, slow, min_count
        self.fast, self.slow, self.count, self.var = {}, {}, {}, {}

    def update(self, key, err):
        if key not in self.fast:
            self.fast[key] = self.slow[key] = err
            self.count[key] = 1
            self.var[key] = 0.0
            return
        self.count[key] += 1
        n = self.count[key]
        # پراکندگی خطا (برای تشخیص «پیشرفت واقعی» از نوسان تصادفی)
        self.var[key] += max(self.slow_a, 1.0 / n) * ((err - self.slow[key]) ** 2 - self.var[key])
        # در شروع، میانگین ساده (۱/n) تا مقدار اولِ تصادفی سوگیری قلابی نسازه؛ بعد میانگین متحرک
        self.fast[key] += max(self.fast_a, 1.0 / n) * (err - self.fast[key])
        self.slow[key] += max(self.slow_a, 1.0 / n) * (err - self.slow[key])

    def tries(self, key):
        return self.count.get(key, 0)

    def error(self, key):
        return self.slow.get(key, float("nan"))

    def progress(self, key, z=1.5):
        """
        پیشرفت یادگیری: خطای کند منهای خطای سریع، منهای «حاشیه‌ی نوسان تصادفی».
        مثبت = خطا واقعاً داره کم می‌شه. نوسان تصادفی نویز خالص (که هر لحظه یه عدد مثبت یا منفی می‌ده)
        از حاشیه‌ی z برابر انحراف معیار کمتره، پس صفر برمی‌گرده.
        کم‌تجربه: هنوز نمی‌شه گفت.
        """
        if self.count.get(key, 0) < self.min_count:
            return 0.0
        se = (self.var[key] * self.fast_a / (2.0 - self.fast_a)) ** 0.5
        return max(self.slow[key] - self.fast[key] - z * se, 0.0)


class WorldModel:
    def __init__(self, concept_dim, n_actions, out_dim, hidden=48, lr=0.01,
                 buffer_size=5000, batch=32, seed=0):
        self.d, self.na, self.od, self.h = concept_dim, n_actions, out_dim, hidden
        self.lr, self.batch = lr, batch
        self.lr_scale = 1.0    # ضریب سرعت یادگیری؛ خستگی اون رو کم می‌کنه (۱ = کامل)
        self.rng = np.random.default_rng(seed)
        n_in = concept_dim + n_actions
        self.p = {
            "W1": self.rng.normal(0, 1 / np.sqrt(n_in), (n_in, hidden)),
            "b1": np.zeros(hidden),
            "W2": self.rng.normal(0, 1 / np.sqrt(hidden), (hidden, out_dim)),
            "b2": np.zeros(out_dim),
        }
        self._m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self._step = 0
        # آمار نرمال‌سازی ورودی (به‌صورت تدریجی)
        self._n = 0
        self._mu = np.zeros(concept_dim)
        self._m2 = np.ones(concept_dim)
        # حافظه‌ی مرور
        self.cap = buffer_size
        self.Z = np.zeros((buffer_size, concept_dim), dtype=np.float32)
        self.A = np.zeros(buffer_size, dtype=np.int64)
        self.Y = np.zeros((buffer_size, out_dim), dtype=np.float32)
        self.size = 0
        self._ptr = 0
        self.tracker = LearningTracker()

    # ---------- ورودی ----------
    def _stats_update(self, z):
        self._n += 1
        d = z - self._mu
        self._mu = self._mu + d / self._n
        self._m2 = self._m2 + d * (z - self._mu)

    def _x(self, Z, A):
        sd = np.sqrt(self._m2 / max(self._n, 2)) + 1e-6
        Zn = (np.atleast_2d(Z) - self._mu) / sd
        oh = np.eye(self.na)[np.atleast_1d(A)]
        return np.hstack([Zn, oh])

    # ---------- پیش‌بینی و یادگیری ----------
    def _forward(self, X):
        H = np.tanh(X @ self.p["W1"] + self.p["b1"])
        return H, H @ self.p["W2"] + self.p["b2"]

    def predict(self, z, a):
        _, y = self._forward(self._x(z, a))
        return y[0]

    def _adam(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self._step += 1
        for k, g in grads.items():
            self._m[k] = b1 * self._m[k] + (1 - b1) * g
            self._v[k] = b2 * self._v[k] + (1 - b2) * g * g
            mh = self._m[k] / (1 - b1 ** self._step)
            vh = self._v[k] / (1 - b2 ** self._step)
            self.p[k] -= self.lr * self.lr_scale * mh / (np.sqrt(vh) + eps)

    def _train_batch(self, Z, A, Y):
        X = self._x(Z, A)
        H, P = self._forward(X)
        dP = 2 * (P - Y) / len(X)
        dH = (dP @ self.p["W2"].T) * (1 - H ** 2)
        self._adam({"W2": H.T @ dP, "b2": dP.sum(0), "W1": X.T @ dH, "b1": dH.sum(0)})

    def observe(self, z, a, outcome, concept_id=-1, learn=True):
        """
        یک تجربه. خروجی: «تعجب» = میانگین مربع خطای پیش‌بینی (قبل از یادگیری از همین تجربه).
        concept_id فقط برای ردیابی پیشرفت یادگیری به‌کار می‌ره.
        """
        z = np.asarray(z, dtype=np.float32)
        outcome = np.asarray(outcome, dtype=np.float32)
        surprise = float(np.mean((self.predict(z, a) - outcome) ** 2))
        self.tracker.update((concept_id, int(a)), surprise)
        if learn:
            self._stats_update(z)
            self.Z[self._ptr], self.A[self._ptr], self.Y[self._ptr] = z, a, outcome
            self._ptr = (self._ptr + 1) % self.cap
            self.size = min(self.size + 1, self.cap)
            self.replay(1)
        return surprise

    def replay(self, steps=1):
        """از حافظه‌ی مرور دسته‌ای برمی‌داره و یاد می‌گیره (بعداً کار «خواب» هم همین رو صدا می‌زنه)."""
        if self.size < 8:
            return
        for _ in range(steps):
            idx = self.rng.integers(0, self.size, min(self.batch, self.size))
            self._train_batch(self.Z[idx], self.A[idx], self.Y[idx])

    def train_on(self, Z, A, Y, steps=1):
        """یادگیری از داده‌ی بیرونی (مثلاً رویدادهای مرورشده در خواب)، بدون اضافه‌شدن به حافظه‌ی مرور."""
        for _ in range(steps):
            self._train_batch(np.asarray(Z, np.float32), np.asarray(A), np.asarray(Y, np.float32))

    def errors_on(self, Z, A, Y):
        """خطای هر ردیف جدا (میانگین مربع خطا روی بُعدهای نتیجه)، بدون یادگیری."""
        _, P = self._forward(self._x(Z, A))
        return np.mean((P - np.asarray(Y)) ** 2, axis=1)

    def error_on(self, Z, A, Y):
        """میانگین مربع خطا روی مجموعه‌ی داده (بدون یادگیری)."""
        _, P = self._forward(self._x(Z, A))
        return float(np.mean((P - Y) ** 2))
