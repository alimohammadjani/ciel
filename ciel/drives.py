"""
انگیزه: کنجکاوی (پیشرفت یادگیری).

CuriosityDrive برای هر مفهومی که الان جلوشه، بین کارها انتخاب می‌کنه:
  ارزش کار = پیشرفت یادگیری (فقط مثبتش) + یک پاداش کوچک برای کارهای کم‌امتحان‌شده (۱/تعداد)
  و با احتمال کم eps کاملاً تصادفی.
چرا «پیشرفت» و نه «تعجب»؟ نویز خالص همیشه تعجب‌آوره ولی هیچ‌وقت چیزی ازش یاد گرفته نمی‌شه؛
اگه تعجب پاداش باشه مغز برای همیشه به نویز خیره می‌مونه. حالت surprise فقط برای مقایسه‌ست
(تا نشون بدیم این اتفاق واقعاً می‌افته) و حالت random خط پایه‌ست.

تسلط: به ارزش هر کار یه امتیاز کوچک (mastery) برای «پیش‌بینی‌هام درست درمیان» اضافه می‌شه؛ این چیزیه که
کار تسلط‌یافته رو از نویزی بی‌امید جدا می‌کنه (هر دو پیشرفت صفر دارن). انرژی و بردار احساس هنوز نیستن.
"""
import numpy as np


class CuriosityDrive:
    MODES = ("progress", "surprise", "random")

    def __init__(self, n_actions, tracker, mode="progress", eps=0.05, bonus=0.3, mastery=0.05, err_ref=0.5, temp=0.05, seed=0):
        assert mode in self.MODES
        self.na, self.tracker, self.mode = n_actions, tracker, mode
        self.eps, self.bonus = eps, bonus
        self.mastery, self.err_ref, self.temp = mastery, err_ref, temp
        self.rng = np.random.default_rng(seed)

    def values(self, concept_id):
        v = np.zeros(self.na)
        for a in range(self.na):
            key = (concept_id, a)
            n = self.tracker.tries(key)
            if self.mode == "surprise":
                # ارزش = خطای اخیر (کار امتحان‌نشده: خیلی جذاب)
                v[a] = self.tracker.error(key) if n else 10.0
            else:
                v[a] = max(self.tracker.progress(key), 0.0) + self.bonus / (n + 1.0)
                if n >= self.tracker.min_count:
                    v[a] += self.mastery * self.satisfaction(key)
        return v

    def satisfaction(self, key):
        """
        تسلط: رضایت از درست بودن پیش‌بینی‌ها. ۱ = خطا نزدیک صفر، ۰ = خطا از err_ref بیشتره
        (نویز خالص هیچ‌وقت رضایت نمی‌ده؛ کار تسلط‌یافته همیشه می‌ده).
        """
        return float(max(0.0, 1.0 - self.tracker.error(key) / self.err_ref))

    def choose(self, concept_id, banned=()):
        """banned: کارهایی که فعلاً کنار گذاشته شدن (مثلاً از سر ناامیدی). اگه همه banned باشن نادیده گرفته می‌شن."""
        allowed = [a for a in range(self.na) if a not in banned] or list(range(self.na))
        if self.mode == "random" or self.rng.random() < self.eps:
            return int(self.rng.choice(allowed))
        v = self.values(concept_id)
        mask = np.full(self.na, -np.inf)
        mask[allowed] = 0.0
        v = v + mask
        if self.mode == "progress" and self.temp > 0:
            # انتخاب نرم (softmax): اختلاف کوچیک ارزش‌ها یعنی احتمال‌های نزدیک، نه «همیشه یکی»؛
            # وگرنه یه کار تسلط‌یافته همه‌ی گام‌ها رو می‌گرفت و بقیه‌ی کارها گرسنه می‌موندن.
            p = np.exp((v - v.max()) / self.temp)
            return int(self.rng.choice(self.na, p=p / p.sum()))
        best = np.flatnonzero(v >= v.max() - 1e-12)
        return int(self.rng.choice(best))