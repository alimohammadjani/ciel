"""
عامل: مغز + مدل دنیا + کنجکاوی + انرژی + احساس + خواب، در یک حلقه.

بدن بعداً فقط همین کلاس رو صدا می‌زنه:

    info = agent.step(raw_features, outcome_fn)

  raw_features    بردار ویژگیِ چیزی که الان جلوشه
  outcome_fn(a)   تابعی که «کار a رو روی این چیز انجام بده و نتیجه رو برگردون» (دنیا/بدن می‌دهد)

اگه سیل خوابیده باشه، step ورودی رو نادیده می‌گیره (outcome_fn صدا زده نمی‌شه) و info.asleep=True
برمی‌گرده؛ بدن باید انیمیشن خواب نشون بده. خوابیدن و بیدار شدن خودکاره.

آنچه به هم وصل شده:
  انرژی ← هر گام به‌اندازه‌ی هزینه‌ی تحلیل مصرف می‌شه؛ کم که بشه بازده یادگیری (lr_scale) پایین میاد
  احساس ← از تعجب و پیشرفت یادگیری حساب می‌شه؛ در حافظه‌ی رویدادها کنار هر تجربه ثبت می‌شه
  ناامیدی ← از یه کار گیرکرده برای مدتی دست می‌کشه (کنار گذاشتن موقت)
  خستگی ← می‌خوابه (یا وقتی حافظه‌ی رویدادها تقریباً پُره)
  اهمیت رویداد ← تعجب + تازگی + هیجان، ولی کار گیرکرده (نویز) اهمیت کم می‌گیره
"""
from dataclasses import dataclass, field

import numpy as np

from .brain import Brain
from .decision import Decider, Move, EXAMINE, SWITCH, ASK, REST
from .drives import CuriosityDrive
from .emotion import Emotion, FEELINGS
from .energy import Energy
from .interfaces import PARTIAL
from .sleep import Sleeper
from .world_model import WorldModel


@dataclass
class StepInfo:
    asleep: bool
    action: int = -1
    surprise: float = 0.0
    mode: str = ""
    concept_id: int = -1
    energy: float = 1.0
    feelings: np.ndarray = field(default_factory=lambda: np.zeros(len(FEELINGS), np.float32))
    fell_asleep: bool = False
    woke: bool = False
    gave_up: bool = False


class Agent:
    def __init__(self, cfg, n_actions, out_dim, seed=0, drive_mode="progress",
                 sleeps=True, energy_on=True, frustration_acts=True, wm_kw=None, drive_kw=None):
        self.cfg = cfg
        self.sleeps, self.energy_on, self.frustration_acts = sleeps, energy_on, frustration_acts
        self.brain = Brain(cfg)
        self.wm = WorldModel(cfg["concept_dim"], n_actions, out_dim, seed=seed, **(wm_kw or {}))
        self.drive = CuriosityDrive(n_actions, self.wm.tracker, mode=drive_mode,
                                    seed=seed + 1000, **(drive_kw or {}))
        self.energy = Energy(cfg)
        self.decider = Decider(cfg, seed=seed + 3000)
        self.emotion = Emotion(self.wm.tracker, cfg)
        self.sleeper = Sleeper(self.brain, self.wm, self.energy, cfg, seed=seed + 2000)
        self.brain.episodic.enable_experience(out_dim, len(FEELINGS))
        self.brain.episodic.balanced = True
        self.brain.concepts.enable_outcomes(n_actions, out_dim)    # هر مفهوم رفتارش رو هم یاد می‌گیره
        self.err_ref = cfg.get("err_ref", 0.5)
        self.mem_fill = cfg.get("memory_sleep_fill", 0.9)
        self.fr_limit = cfg.get("frustration_limit", 0.35)
        self.fr_ban = cfg.get("frustration_ban_steps", 60)
        self.asleep = False
        self.awake_steps = 0
        self.bans = {}          # (مفهوم، کار) ← تا کدام گامِ بیداری کنار گذاشته شده
        self.give_ups = {}      # (مفهوم، کار) ← چند بار ازش دست کشیده (هر بار طولانی‌تر کنار می‌ذاره)
        self.gave_up = 0        # چند بار از ناامیدی دست کشید
        self.last_cid, self.last_mode = -1, None     # مفهوم و حالت تحلیلِ آخرین شیءِ دیده‌شده
        self.ask_until = 0      # تا کدام گامِ بیدار نمی‌پرسه
        self.asked = self.answered = 0
        self.autosaver = None   # AutoSaver اختیاری (ciel/persistence.py)؛ بعد از هر step صدا زده می‌شه
        self.extra = {}         # هر چیز کوچیک و JSONـیِ بیرونی (مثلاً شماره‌ی گام زندگی)؛ همراه ذخیره می‌شه

    def pretrain(self, X):
        return self.brain.pretrain(X)

    # ---------- کمکی‌ها ----------
    def _wants_sleep(self):
        if not self.sleeps:
            return False
        if self.energy.tired:
            return True
        return self.brain.episodic.fill() >= self.mem_fill and self.energy.level < 0.6

    def _banned(self, cid):
        t = self.awake_steps
        self.bans = {k: u for k, u in self.bans.items() if u > t}
        return [a for (c, a) in self.bans if c == cid]

    def _importance(self, res, surprise, key, feelings):
        imp = (0.6 * min(surprise / self.err_ref, 3.0) / 3.0
               + 0.25 * min(res.norm_dist / 3.0, 1.0)
               + 0.15 * float(feelings[FEELINGS.index("arousal")]))
        if self.emotion.stuck(key):
            imp *= 0.2          # نویز: تعجب‌آوره ولی چیزی ازش یاد گرفته نمی‌شه
        return imp

    # ---------- یک گام ----------
    def step(self, raw, outcome_fn, word=None):
        info = self._step(raw, outcome_fn, word)
        if self.autosaver is not None:
            self.autosaver.after_step(self, info)
        return info

    def _step(self, raw, outcome_fn, word=None):
        if self.asleep:
            done = self.sleeper.tick()
            info = StepInfo(asleep=not done, energy=self.energy.level, feelings=self.emotion.v.copy())
            if done:
                self.asleep = False
                self.emotion.relieve(0.3)       # خواب آرومش می‌کنه
                self.emotion.v[4] = 0.0
                info.woke = True
            self.emotion.v[3] = self.energy.fatigue
            return info
        if self._wants_sleep():
            self.asleep = True
            self.sleeper.begin()
            return StepInfo(asleep=True, fell_asleep=True, energy=self.energy.level,
                            feelings=self.emotion.v.copy())

        self.awake_steps += 1
        res = self.brain.perceive(raw)
        slot, t = self.brain.last
        cid = res.concept_id
        a = self.drive.choose(cid, banned=self._banned(cid) if self.frustration_acts else ())
        y = outcome_fn(a)
        if self.brain.behavior_fix(res, slot, t, a, y):    # نتیجه‌ی کار نشون داد شیء عضو مفهوم دیگه‌ایه
            cid = res.concept_id
        self.last_cid, self.last_mode = cid, res.mode
        if word is not None and res.mode != PARTIAL:      # کلمه‌ای که همزمان با دیدن شیء شنیده شد
            self.brain.language.hear(cid, word)
            self.brain.episodic.tag_word(slot, t, word)
        key = (cid, a)
        if res.mode != PARTIAL:           # نیمه‌آشنا عضو مفهومی نیست؛ نتیجه‌ش به حساب هیچ مفهومی نمیاد
            self.brain.concepts.update_outcome(cid, a, y)

        self.wm.lr_scale = self.energy.efficiency() if self.energy_on else 1.0
        s = self.wm.observe(res.z, a, y, concept_id=cid)
        if self.energy_on:
            self.energy.spend(res.cost)
        feel = self.emotion.update(key, s, res.mode, self.energy.level)
        self.brain.episodic.annotate(slot, t, a, y, feel, self._importance(res, s, key, feel))

        gave_up = False
        if self.frustration_acts and self.emotion["frustration"] > self.fr_limit:
            n = self.give_ups[key] = self.give_ups.get(key, 0) + 1
            self.bans[key] = self.awake_steps + self.fr_ban * 2 ** min(n - 1, 4)
            self.emotion.relieve(0.5)
            self.gave_up += 1
            gave_up = True
        return StepInfo(asleep=False, action=a, surprise=s, mode=res.mode, concept_id=cid,
                        energy=self.energy.level, feelings=feel, gave_up=gave_up)

    # ---------- کلمه و تصمیم (بخش ۸) ----------
    def say(self, raw):
        """اسم شیئی که جلوشه (بدون تغییر دادن هیچ چیز). اگه مطمئن نیست: None."""
        return self.brain.language.say(self.brain.probe(raw).concept_id)

    def understand(self, word):
        """کلمه ← مفهوم (یا -1 اگه کلمه رو نمی‌شناسه)."""
        return self.brain.language.understand(word)

    def imagine(self, word, action):
        """کلمه ← مفهوم ← نتیجه‌ی پیش‌بینی‌شده‌ی یک کار («سیب» + گاز زدن ← ؟). None اگه کلمه ناشناخته‌ست."""
        cid = self.understand(word)
        if cid < 0:
            return None
        return self.wm.predict(self.brain.concepts.concepts[cid].mean.astype(np.float32), action)

    def next_move(self):
        """
        بعد از هر step صدا زده می‌شه: کار بعدی (examine / switch / ask / rest) بر اساس احساس،
        پیشرفت یادگیری و اینکه اسم این مفهوم رو چقدر می‌دونه. اجراش (انتخاب شیء بعدی) با بدنه.
        """
        cid = self.last_cid
        known = self.last_mode is not None and self.last_mode != PARTIAL and cid in self.brain.concepts.concepts
        ex = float(self.drive.values(cid).max()) if known else 0.0
        conf = self.brain.language.confidence(cid)[1] if known else 0.0
        n = self.brain.concepts.concepts[cid].n if known else 0
        feel = {name: self.emotion[name] for name in FEELINGS}
        vals = self.decider.values(ex, conf, n, known, feel, ask_blocked=self.awake_steps < self.ask_until)
        return self.decider.choose(vals)

    def carry_out(self, move, word_fn=None):
        """
        کارهایی که خودِ Agent انجام می‌ده: ask (word_fn() اسم رو می‌ده یا None اگه کسی جواب نداد)
        و rest (استراحتِ بیدار). switch و examine رو بدنه اجرا می‌کنه. خروجی: کلمه‌ی شنیده‌شده یا None.
        """
        if move.kind == REST:
            self.energy.rest()
        elif move.kind == ASK and word_fn is not None:
            self.asked += 1
            word = word_fn()
            if word is None:
                self.ask_until = self.awake_steps + self.decider.ask_fail_cooldown
                return None
            self.answered += 1
            self.ask_until = self.awake_steps + self.decider.ask_cooldown
            self.brain.language.hear(self.last_cid, word)
            slot, t = self.brain.last
            if slot >= 0:
                self.brain.episodic.tag_word(slot, t, word)      # شاهدِ اسم برای وقتی که مفهوم تقسیم می‌شه
            return word
        return None

    # ---------- گزارش ----------
    def snapshot(self):
        ep = self.brain.episodic
        return dict(energy=self.energy.level, mood=self.emotion.mood(),
                    **{n: self.emotion[n] for n in FEELINGS},
                    concepts=len(self.brain.concepts), episodes=len(ep), fill=ep.fill(),
                    pending=len(self.brain.pending), gave_up=self.gave_up, **self.sleeper.total)