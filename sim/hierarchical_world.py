"""
دنیای ساختگی با ده‌ها دسته که توی «گروه»های شبیه به هم جمع شدن (مثلاً ۴۰ گروه × ۳ دسته = ۱۲۰ دسته).

دسته‌های هم‌گروه از نظر شکل به هم نزدیک‌ترن و رفتارشون هم تا حدی شبیه هم‌ه؛ مثل «انواع کفش» در برابر «انواع لباس».
برای آزمودن درخت مفهوم‌ها در مقیاس بزرگ (مرحله‌ی ۲) ساخته شده؛ بقیه‌ی رفتارش مثل ActionWorld ـه.
برچسب دسته و گروه فقط برای ارزیابی بیرونیه و هرگز نباید وارد مغز بشه.
"""
import numpy as np

from .action_world import ActionWorld


class HierarchicalWorld(ActionWorld):
    def __init__(self, n_groups, per_group, input_dim, seed=0, group_scale=1.5, within_scale=0.6,
                 shared_behavior=0.5, **kw):
        super().__init__(n_groups * per_group, input_dim, seed=seed, **kw)
        rng = np.random.default_rng(seed + 7000)
        self.n_groups, self.per_group = n_groups, per_group
        self.group_of = np.repeat(np.arange(n_groups), per_group)
        centers = rng.normal(0, group_scale, (n_groups, input_dim))
        self.protos = centers[self.group_of] + rng.normal(0, within_scale, (self.n_categories, input_dim))
        # رفتار: بخشی بین هم‌گروه‌ها مشترکه، بخشی مخصوص هر دسته
        g_out = rng.normal(0, 1.0, (n_groups, self.n_actions, self.out_dim))
        own = rng.normal(0, 1.0, (self.n_categories, self.n_actions, self.out_dim))
        self.outcome_proto = shared_behavior * g_out[self.group_of] + (1 - shared_behavior) * own

    def classes_in_group(self, g):
        return [int(c) for c in np.flatnonzero(self.group_of == g)]
