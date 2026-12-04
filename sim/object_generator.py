"""
تولیدکننده‌ی اشیای ساختگی.

هر «دسته» (مثلاً سیب) یک نمونه‌ی مرکزی داره و هر شیء یک نسخه‌ی کمی متفاوت و نویزدار از اونه.
هر دسته چند «زیرنوع» هم داره (مثلاً سیب سبز و سیب قرمز) و پراکندگی هر دسته با بقیه فرق می‌کنه.
برچسب دسته فقط برای ارزیابی بیرونی برگردونده می‌شه و هرگز نباید وارد مغز بشه.
"""
import numpy as np


class ObjectWorld:
    def __init__(self, n_categories, input_dim, seed=0,
                 proto_scale=1.5, spread_range=(0.25, 0.6),
                 n_subtypes=2, subtype_scale=0.25):
        rng = np.random.default_rng(seed)
        self.n_categories = n_categories
        self.input_dim = input_dim
        self.rng = np.random.default_rng(seed + 1000)
        self.protos = rng.normal(0, proto_scale, (n_categories, input_dim))
        self.sigmas = rng.uniform(*spread_range, n_categories)
        self.subtype_offsets = rng.normal(
            0, subtype_scale, (n_categories, n_subtypes, input_dim))
        self.n_subtypes = n_subtypes

    def sample(self, category=None):
        """یک شیء می‌سازه. خروجی: (بردار ویژگی، شماره‌ی دسته برای ارزیابی)."""
        if category is None:
            category = int(self.rng.integers(self.n_categories))
        sub = int(self.rng.integers(self.n_subtypes))
        x = (self.protos[category] + self.subtype_offsets[category, sub]
             + self.rng.normal(0, self.sigmas[category], self.input_dim))
        return x.astype(np.float32), category

    def batch(self, n, categories=None):
        """n شیء از بین دسته‌های داده‌شده (یا همه). خروجی: (X, y)."""
        cats = list(range(self.n_categories)) if categories is None else list(categories)
        xs, ys = [], []
        for _ in range(n):
            c = int(self.rng.choice(cats))
            x, y = self.sample(c)
            xs.append(x)
            ys.append(y)
        return np.stack(xs), np.array(ys)
