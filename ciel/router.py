"""
مسیریاب (مرحله‌ی ۱۰): یک طبقه‌بند خطی کوچیک که «شکل خام شیء ← مفهوم» رو یاد می‌گیره.

چرا لازمه: بردار مفهوم (z) و «نزدیک‌ترین میانگین» همه‌ی دسته‌ها رو از هم جدا نمی‌کنه (مثلاً پلیور و کیف توی یک مفهوم غول می‌افتن،
حتی وقتی رفتارشون کاملاً فرق داره). ولی بعد از تصحیح عضویت با رفتار (Brain.behavior_fix)، برچسب مفهومِ رویدادهای حافظه
تمیز شده؛ یعنی عامل «از روی نتیجه‌ی کارهای خودش» می‌دونه هر رویداد عضو کدوم مفهومه. مسیریاب از همین برچسب‌ها یاد می‌گیره
که از روی خودِ عکس هم تشخیص بده، تا بدون انجام کار هم درست تشخیص بدیم.

هیچ برچسب بیرونی‌ای وارد نمی‌شه: برچسب‌ها شماره‌ی مفهوم‌هایی‌ان که خود مغز ساخته و با رفتار تصحیح کرده.
سبکه: رگرسیون softmax روی ورودی خام با numpy، در خواب آموزش می‌بینه (چند ثانیه).
"""
import numpy as np


class Router:
    def __init__(self, l2=1e-3, iters=150, lr=0.05, min_sd=0.05):
        self.l2, self.iters, self.lr, self.min_sd = l2, iters, lr, min_sd
        self.ids = []                  # شماره‌ی مفهومِ هر ستون
        self.W = self.b = self.mu = self.sd = None
        self.val_acc = 0.0             # دقت روی داده‌ی کنار گذاشته‌شده‌ی خودِ آموزش (روی برچسب‌های خود مغز، نه برچسب بیرونی)
        self.n_train = 0

    def usable(self, min_acc):
        return self.W is not None and self.val_acc >= min_acc

    def _scale(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mu) / self.sd

    def fit(self, X, y, rng, min_per_class=15, holdout=0.2):
        """X: ورودی‌های خام، y: شماره‌ی مفهوم هر کدوم. False اگه داده‌ی کافی نیست (کم‌تر از دو مفهوم با min_per_class نمونه)."""
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
        classes, counts = np.unique(y, return_counts=True)
        keep = classes[counts >= min_per_class]
        if len(keep) < 2:
            self.W = None
            return False
        m = np.isin(y, keep)
        X, y = X[m], y[m]
        perm = rng.permutation(len(X))
        nv = max(int(holdout * len(X)), 1)
        va, tr = perm[:nv], perm[nv:]
        self.mu = X[tr].mean(axis=0)
        self.sd = np.maximum(X[tr].std(axis=0), self.min_sd)
        idx = {int(c): i for i, c in enumerate(keep)}
        Y = np.array([idx[int(v)] for v in y])
        Xs = self._scale(X)
        K, d = len(keep), X.shape[1]
        cnt = np.bincount(Y[tr], minlength=K).astype(np.float64)
        w = (len(tr) / (K * np.maximum(cnt, 1.0)))[Y[tr]]            # وزن برابر برای هر مفهوم
        W, b = np.zeros((d, K)), np.zeros(K)
        mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
        Xt, Yt = Xs[tr], Y[tr]
        onehot = np.eye(K)[Yt]
        for it in range(1, self.iters + 1):                            # Adam، تمام دسته
            Z = Xt @ W + b
            Z -= Z.max(axis=1, keepdims=True)
            P = np.exp(Z)
            P /= P.sum(axis=1, keepdims=True)
            G = (P - onehot) * (w / len(tr))[:, None]
            gW, gb = Xt.T @ G + self.l2 * W, G.sum(axis=0)
            for p, g, m1, m2 in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m1 *= 0.9
                m1 += 0.1 * g
                m2 *= 0.999
                m2 += 0.001 * g * g
                p -= self.lr * (m1 / (1 - 0.9 ** it)) / (np.sqrt(m2 / (1 - 0.999 ** it)) + 1e-8)
        self.W, self.b = W, b
        self.ids = [int(c) for c in keep]
        self.n_train = len(tr)
        pred = (Xs[va] @ W + b).argmax(axis=1)
        self.val_acc = float((pred == Y[va]).mean())
        return True

    def predict(self, X):
        """خروجی: (شماره‌ی مفهوم، احتمالِ همون) برای هر ردیف."""
        Z = self._scale(np.atleast_2d(X)) @ self.W + self.b
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        k = P.argmax(axis=1)
        return np.array([self.ids[i] for i in k]), P[np.arange(len(k)), k]

    def predict_one(self, x):
        ids, p = self.predict(np.asarray(x)[None])
        return int(ids[0]), float(p[0])
