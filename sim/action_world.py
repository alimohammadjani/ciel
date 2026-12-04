"""
دنیای ساختگی با «کار و نتیجه» (برای مدل دنیا).

هر دسته‌ی شیء (مثلاً سیب) به هر کار، نتیجه‌ی مخصوص خودش رو می‌ده («سیب + گاز زدن ← شیرین»).
اشیا همون اشیای ObjectWorld ان؛ فقط حالا می‌شه روشون کار کرد.

کارها:
  0 نگاه کردن   1 لمس کردن   2 گاز زدن   (نتیجه‌ی ثابت و قابل‌پیش‌بینی + کمی نویز)
  3 تکون دادن   «تلویزیون نویز»: نتیجه‌ش هر بار کاملاً تصادفیه و هیچ‌وقت قابل‌پیش‌بینی نمی‌شه
                (برای آزمودن کنجکاوی در مرحله‌ی بعد: نباید مغز رو برای همیشه جذب کنه)

twin_gap: اگه عدد بدی، دسته‌های (۱،۲)، (۳،۴)، ... شکل ظاهری تقریباً یکسان می‌گیرن
          ولی نتیجه‌هاشون مستقل از هم می‌مونه («دو سیب که فقط با گاز زدن فرقشون معلوم می‌شه»).
برچسب دسته و جدول نتیجه‌ها فقط برای ارزیابی بیرونیه و هرگز نباید وارد مغز بشه.
"""
import numpy as np

from .object_generator import ObjectWorld

ACTIONS = ("look", "touch", "bite", "shake")
NOISE_ACTION = 3


class ActionWorld(ObjectWorld):
    def __init__(self, n_categories, input_dim, seed=0, out_dim=4, out_noise=0.1,
                 twin_gap=None, **kw):
        super().__init__(n_categories, input_dim, seed=seed, **kw)
        rng = np.random.default_rng(seed + 5000)
        self.n_actions = len(ACTIONS)
        self.out_dim = out_dim
        self.out_noise = out_noise
        if twin_gap is not None:
            scale = float(np.std(self.protos))
            for c in range(1, n_categories - 1, 2):
                self.protos[c + 1] = self.protos[c] + rng.normal(0, twin_gap * scale, input_dim)
        # نتیجه‌ی ثابت هر (دسته، کار)
        self.outcome_proto = rng.normal(0, 1.0, (n_categories, self.n_actions, out_dim))
        self.out_rng = np.random.default_rng(seed + 9000)

    def outcome(self, category, action):
        """نتیجه‌ی کار روی یک شیء از این دسته. خروجی: بردار نتیجه."""
        if action == NOISE_ACTION:
            return self.out_rng.normal(0, 1.0, self.out_dim).astype(np.float32)
        base = self.outcome_proto[category, action]
        return (base + self.out_rng.normal(0, self.out_noise, self.out_dim)).astype(np.float32)

    def oracle_table(self):
        """میانگین واقعی نتیجه‌ها (فقط برای ارزیابی)."""
        t = self.outcome_proto.copy()
        t[:, NOISE_ACTION] = 0.0
        return t
