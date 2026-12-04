"""
تصمیم (بخش ۸ طراحی): کار بعدی چی باشه؟

چهار انتخاب، همه‌شون با یه «ارزش» عددی مقایسه می‌شن و بین‌شون یه انتخاب نرم (softmax) انجام می‌شه
(مثل CuriosityDrive: اختلاف کوچیک ارزش = احتمال‌های نزدیک، نه «همیشه یکی»):

  examine  بررسی بیشتر همین شیء   ارزش = بهترین ارزش کنجکاوی روی این مفهوم (هنوز پیشرفت هست؟)
  switch   رفتن سراغ شیء دیگه      ارزش = پایه + ناامیدی + «حوصله‌ام سر رفته» (رضایت بالا، کنجکاوی کم)
  ask      پرسیدن اسمش            ارزش = ask_gain × (اسمش رو چقدر نمی‌دونم)؛ فقط برای مفهومِ جاافتاده
                                  (کم‌نمونه‌ها اسم نمی‌گیرن) و بعد از هر پرسیدن مدتی ساکت می‌مونه
                                  (اگه کسی جواب نداد، بیشتر)
  rest     استراحتِ بیدار          ارزش = وزن × (خستگی - آستانه)؛ خوابیدنِ واقعی کار Agent ـه

این کلاس فقط ارزش‌ها رو حساب می‌کنه و چیزی رو تغییر نمی‌ده؛ پس جدا از بقیه‌ی مغز قابل آزمونه.
هیچ برچسب بیرونی‌ای استفاده نمی‌شه.
"""
from dataclasses import dataclass, field

import numpy as np

EXAMINE, SWITCH, ASK, REST = "examine", "switch", "ask", "rest"
KINDS = (EXAMINE, SWITCH, ASK, REST)


@dataclass
class Move:
    kind: str
    values: dict = field(default_factory=dict)


class Decider:
    def __init__(self, cfg, seed=0):
        self.switch_base = cfg.get("switch_base", 0.05)
        self.switch_frustration = cfg.get("switch_frustration", 0.5)
        self.switch_bored = cfg.get("switch_bored", 0.4)
        self.ask_gain = cfg.get("ask_gain", 0.3)               # ۰ = هیچ‌وقت نمی‌پرسه
        self.ask_min_n = cfg.get("ask_min_n", 8)               # مفهوم باید حداقل این‌قدر عضو داشته باشه
        self.ask_cooldown = cfg.get("ask_cooldown", 15)        # بعد از هر پرسیدن چند گامِ بیدار ساکت
        self.ask_fail_cooldown = cfg.get("ask_fail_cooldown", 80)   # اگه جوابی نیومد
        self.rest_weight = cfg.get("rest_weight", 0.6)
        self.rest_from = cfg.get("rest_from", 0.4)             # از این خستگی به بعد استراحت ارزش پیدا می‌کنه
        self.temp = cfg.get("decision_temp", 0.05)
        self.rng = np.random.default_rng(seed)

    def values(self, examine_value, word_conf, concept_n, mode_known, feelings, ask_blocked=False):
        """
        examine_value  بهترین ارزش کنجکاوی روی مفهوم فعلی (CuriosityDrive.values().max())
        word_conf      اطمینان از اسم این مفهوم (۰ = اسمی نمی‌دونه)
        concept_n      تعداد اعضای مفهوم
        mode_known     False اگه شیء «نیمه‌آشنا»ست (عضو هیچ مفهومی نیست؛ اسم نمی‌پرسه)
        feelings       دیکشنری: curiosity, satisfaction, frustration, fatigue
        ask_blocked    True وقتی تازه پرسیده یا کسی جواب نداده
        """
        c, s, f, t = (feelings[k] for k in ("curiosity", "satisfaction", "frustration", "fatigue"))
        v = {
            EXAMINE: float(examine_value),
            SWITCH: self.switch_base + self.switch_frustration * f + self.switch_bored * max(0.0, s - c),
        }
        # گزینه‌ی غیرممکن یا بی‌معنی اصلاً وارد انتخاب نمی‌شه (ارزش صفر هم توی softmax شانس داره)
        if self.ask_gain > 0 and mode_known and not ask_blocked and concept_n >= self.ask_min_n:
            v[ASK] = self.ask_gain * (1.0 - float(word_conf))
        if t > self.rest_from:
            v[REST] = self.rest_weight * (t - self.rest_from)
        return v

    def choose(self, values):
        ks = list(values)
        v = np.array([values[k] for k in ks])
        p = np.exp((v - v.max()) / self.temp)
        return Move(ks[int(self.rng.choice(len(ks), p=p / p.sum()))], dict(values))
