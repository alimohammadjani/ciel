"""
دنیای واقعی: عکس‌های Fashion-MNIST (۲۸×۲۸، ۱۰ نوع لباس و کفش) به‌جای بردار ساختگی.

رابطش با مغز دقیقاً مثل ActionWorld ه (sample / batch / outcome / n_actions / out_dim / out_noise)،
پس Agent و آزمایش‌های قبلی بدون تغییر کار می‌کنن. فقط «شیء» حالا یه عکسه (۷۸۴ عدد بین ۰ و ۱).

«نتیجه‌ی کارها» هنوز ساختگیه: هر نوع (مثلاً کیف) به هر کار یه نتیجه‌ی ثابت می‌ده،
با همون روش ActionWorld. فقط ظاهر شیء واقعی شده، نه نتیجه‌ش. (بعداً با بدن واقعی عوض می‌شه.)

برچسب دسته فقط برای ارزیابی بیرونیه و هرگز نباید وارد مغز بشه.

حالت «شبیه‌ها نتیجه‌ی نزدیک» (similar_groups): جدول نتیجه‌ی ساختگیِ منحصربه‌فرد برای هر دسته عملاً برچسبِ پنهانه و جدا کردن مفهوم‌ها
بر اساس رفتار رو بیش‌ازحد آسون می‌کنه. با similar_groups، دسته‌های هم‌گروه (مثلاً تی‌شرت، پلیور، کت، پیراهن) نتیجه‌هایی تقریباً
یکسان با اختلاف کوچیک (similar_spread) می‌گیرن، مثل دنیای واقعی که اشیای شبیه رفتار شبیه دارن.
"""
import copy
import gzip
import os
import urllib.request

import numpy as np

from .action_world import ACTIONS, NOISE_ACTION

SIMILAR_GROUPS = [[0, 2, 4, 6], [5, 7, 9]]    # بالاتنه‌ها (تی‌شرت، پلیور، کت، پیراهن) و کفش‌ها (صندل، کفش‌ورزشی، بوت)
NAMES = ["تی‌شرت", "شلوار", "پلیور", "پیراهن‌زنانه", "کت", "صندل", "پیراهن", "کفش‌ورزشی", "کیف", "بوت"]

_URLS = [
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
]
_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
          "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def _fetch(root, name):
    path = os.path.join(root, name)
    if os.path.exists(path):
        return path
    os.makedirs(root, exist_ok=True)
    for base in _URLS:
        try:
            urllib.request.urlretrieve(base + name, path)
            return path
        except Exception:
            if os.path.exists(path):
                os.remove(path)
    raise RuntimeError(
        f"دانلود {name} نشد. این ۴ فایل رو دستی توی {root} بذار:\n  " + "\n  ".join(_FILES))


def _read(path, header):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8)[header:]


def load_fashion_mnist(root):
    """خروجی: (Xtrain، ytrain، Xtest، ytest). عکس‌ها float32 بین ۰ و ۱ و تخت‌شده (۷۸۴)."""
    p = [_fetch(root, n) for n in _FILES]
    Xtr = _read(p[0], 16).reshape(-1, 784).astype(np.float32) / 255.0
    ytr = _read(p[1], 8).astype(np.int64)
    Xte = _read(p[2], 16).reshape(-1, 784).astype(np.float32) / 255.0
    yte = _read(p[3], 8).astype(np.int64)
    return Xtr, ytr, Xte, yte


class RealWorld:
    def __init__(self, X, y, classes, seed=0, out_dim=4, out_noise=0.1, similar_groups=None, similar_spread=0.35):
        """X, y: عکس‌ها و برچسب‌های اصلی (۰ تا ۹). classes: کدوم نوع‌ها توی این دنیا هستن.
        similar_groups: فهرست گروه‌هایی از شماره‌ی دسته‌های اصلی که نتیجه‌هاشون نزدیک هم باشه (None = همه متمایز)."""
        self.classes = list(classes)
        self.n_categories = len(self.classes)
        self.input_dim = X.shape[1]
        self.seed = seed
        self.rng = np.random.default_rng(seed + 1000)
        self._build(X, y)
        # نتیجه‌ی ثابت هر (دسته، کار): همون روش ActionWorld
        rng = np.random.default_rng(seed + 5000)
        self.n_actions = len(ACTIONS)
        self.out_dim = out_dim
        self.out_noise = out_noise
        self.outcome_proto = rng.normal(0, 1.0, (self.n_categories, self.n_actions, out_dim))
        for g in similar_groups or []:
            idx = [self.classes.index(c) for c in g if c in self.classes]
            if len(idx) < 2:
                continue
            base = self.outcome_proto[idx[0]].copy()      # نتیجه‌ی مشترک گروه + اختلاف کوچیک برای هر عضو
            for i in idx:
                self.outcome_proto[i] = base + rng.normal(0, similar_spread, base.shape)
        self.out_rng = np.random.default_rng(seed + 9000)

    def _build(self, X, y):
        self._pools = [X[y == c] for c in self.classes]
        if any(len(p) == 0 for p in self._pools):
            raise ValueError("برای یکی از دسته‌ها عکسی نیست.")

    def view(self, X, y):
        """همین دنیا (همون نتیجه‌ها)، ولی با عکس‌های دیگه (مثلاً مجموعه‌ی آزمون که مغز هیچ‌وقت ندیده)."""
        w = copy.copy(self)
        w._build(X, y)
        w.rng = np.random.default_rng(self.seed + 4242)
        return w

    def class_images(self, category):
        return self._pools[category]

    def sample(self, category=None):
        """یک عکس از این دسته. خروجی: (بردار ۷۸۴تایی، شماره‌ی دسته برای ارزیابی)."""
        if category is None:
            category = int(self.rng.integers(self.n_categories))
        pool = self._pools[category]
        return pool[int(self.rng.integers(len(pool)))], category

    def batch(self, n, categories=None):
        cats = list(range(self.n_categories)) if categories is None else list(categories)
        xs, ys = [], []
        for _ in range(n):
            c = int(self.rng.choice(cats))
            x, y = self.sample(c)
            xs.append(x)
            ys.append(y)
        return np.stack(xs), np.array(ys)

    def outcome(self, category, action):
        if action == NOISE_ACTION:
            return self.out_rng.normal(0, 1.0, self.out_dim).astype(np.float32)
        base = self.outcome_proto[category, action]
        return (base + self.out_rng.normal(0, self.out_noise, self.out_dim)).astype(np.float32)

    def oracle_table(self):
        t = self.outcome_proto.copy()
        t[:, NOISE_ACTION] = 0.0
        return t
