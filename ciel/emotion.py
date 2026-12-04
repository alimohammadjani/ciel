"""
احساس: یک بردار ۵ تایی که از سیگنال‌های داخلی حساب می‌شه (هیچ‌چیز دستی تنظیم نمی‌شه).

  کنجکاوی   جذابیت: پیشرفت یادگیری (نسبت به خطا) یا تازگی (شیء ناآشنا / کار امتحان‌نشده).
            وقتی همه‌چیز تسلط‌یافته‌ست پایین میاد («حوصله‌ام سر رفته»).
  رضایت     تسلط: پیش‌بینی‌ها درست درمیان (۱ - خطا/err_ref).
  ناامیدی   گیر کردن: روی یه کار بارها امتحان کرده، خطا هنوز بالاست و پیشرفتی نیست
            (مثل «تلویزیون نویز»). آهسته بالا میاد، چون یه شکست تنها ناامیدی نیست.
  خستگی     مستقیم از انرژی: ۱ - انرژی.
  هیجان     تعجبِ ناگهانی: خطا خیلی بیشتر از معمولِ همون کار (z-score). سریع میاد و می‌ره.
            کارش: خاطره‌ی پرهیجان مهم‌تر ثبت می‌شه.

اثرها روی رفتار:
  ناامیدی زیاد ← از اون کار دست می‌کشه    (Agent)
  خستگی زیاد   ← می‌خوابه                  (Agent)
  رضایت + کنجکاوی کم ← حوصله‌اش سر رفته، باید دنبال چیز تازه بره (mood)
"""
import numpy as np

from .interfaces import FAMILIAR, NOVEL

FEELINGS = ("curiosity", "satisfaction", "frustration", "fatigue", "arousal")
_IDX = {n: i for i, n in enumerate(FEELINGS)}


class Emotion:
    def __init__(self, tracker, cfg):
        self.tracker = tracker
        self.err_ref = cfg.get("err_ref", 0.5)
        self.a_main = cfg.get("emotion_rate", 0.05)
        self.a_frus = cfg.get("frustration_rate", 0.04)
        self.a_arou = cfg.get("arousal_rate", 0.3)
        self.v = np.array([0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float32)

    def __getitem__(self, name):
        return float(self.v[_IDX[name]])

    # ---------- گیر کردن ----------
    def stuck(self, key):
        """بارها امتحان شده، خطا هنوز بالاست، و خطا کم نمی‌شه (نویز خالص یا بیش‌ازحد سخت)."""
        tr = self.tracker
        return bool(tr.tries(key) >= tr.min_count and tr.progress(key) == 0.0
                    and tr.error(key) >= self.err_ref)

    # ---------- به‌روزرسانی ----------
    def update(self, key, surprise, mode, energy_level):
        tr = self.tracker
        n = tr.tries(key)
        # کنجکاوی: بیشترِ (پیشرفت نسبی، تازگی، کار امتحان‌نشده)
        rel = tr.progress(key) / max(tr.error(key), 1e-3)
        novelty = 0.9 if mode == NOVEL else (0.0 if mode == FAMILIAR else 0.5)
        untried = 0.6 if n < tr.min_count else 0.0
        cur = max(min(1.0, 3.0 * rel), novelty, untried)
        sat = float(np.clip(1.0 - surprise / self.err_ref, 0.0, 1.0))
        fru = 1.0 if self.stuck(key) else 0.0
        aro = 0.0
        if n >= tr.min_count:
            z = (surprise - tr.slow[key]) / np.sqrt(tr.var[key] + 1e-6)
            aro = float(np.clip(z / 4.0, 0.0, 1.0))
        v = self.v
        v[0] += self.a_main * (cur - v[0])
        v[1] += self.a_main * (sat - v[1])
        v[2] += self.a_frus * (fru - v[2])
        v[3] = 1.0 - energy_level
        v[4] += self.a_arou * (aro - v[4])
        return v.copy()

    def relieve(self, factor=0.5):
        """دست کشیدن از کار گیرکرده، ناامیدی رو کم می‌کنه."""
        self.v[2] *= factor

    # ---------- خواندن ----------
    def mood(self):
        """نام حال غالب (برای نمایش، یا بعداً انیمیشن چهره‌ی بدن)."""
        c, s, f, t, a = (float(x) for x in self.v)
        if t > 0.8:
            return "exhausted"
        if f > 0.3:
            return "frustrated"
        if t > 0.6:
            return "tired"
        if s > 0.7 and c < 0.25:
            return "bored"
        if s > 0.7:
            return "content"
        if c > 0.45:
            return "curious"
        return "neutral"
