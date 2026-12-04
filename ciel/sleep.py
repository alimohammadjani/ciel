"""
خواب: مرور، تثبیت، ادغام مفهوم‌های تکراری و پاک‌کردن خاطره‌های کم‌اهمیت.

خواب یک «فرآیند چندتیکی»ه، نه یک تابع یک‌لحظه‌ای؛ چون بدن بعداً باید بتونه نشون بده که سیل خوابیده
(انیمیشن خواب، بی‌توجهی به ورودی). هر تیک هم کمی انرژی برمی‌گردونه و هم یه تکه از کار رو انجام می‌ده:

  تیک اول          تحکیم مفهوم‌ها: موارد معلق، مفهوم تازه از خوشه‌ها، ادغام تکراری‌ها (brain.consolidate)
                   و بعدش جداسازی مفهوم‌های درهم‌ریخته (brain.split_concepts؛ مرحله‌ی ۷)
  تیک‌های میانی     مرور: از حافظه‌ی رویدادها «با احتمال متناسب با اهمیت» دسته برمی‌داره و دوباره به
                   مدل دنیا یاد می‌ده. رویداد مهم‌تر بیشتر مرور می‌شه و ماندگارتر می‌شه. این همون چیزیه که
                   جلوی فراموشیِ چیزهای قبلی هنگام یادگیری چیزهای جدید رو می‌گیره.
  تیک آخر (انرژی پُر) همه‌ی اهمیت‌ها کمی کم می‌شن (چیزی که مرور نشه محو می‌شه)، و اگه حافظه پُره
                   کم‌اهمیت‌ترین رویدادها پاک می‌شن.

مرور هوشمند (مرحله‌ی ۷): علاوه بر رویدادهای واقعی، از «دانش» هر مفهوم هم نمونه‌ی مصنوعی ساخته می‌شه
(شکل = میانگین و پراکندگی مفهوم، نتیجه = میانگین نتیجه‌ی هر کار). فایده‌ش اینه که حتی وقتی رویدادهای خامِ یک
مفهوم قدیمی پاک شدن یا اهمیتشون محو شده، دانشش مرور می‌شه. وزن مرور بین «همه‌ی مفهوم‌ها یکسان» و
«چیزی که مدل دنیا الان بیشتر ازش فراموش کرده» تقسیم می‌شه. (مفهوم، کار)ی که نتیجه‌ش خیلی پراکنده‌ست،
مثل نویز خالص یا یک مفهوم درهم، کم‌وزن می‌شه تا نتیجه‌ی تار یاد داده نشه.

خاطره‌ی «نویز خالص» اهمیت کمی داره (Agent اهمیت رو با «قابل‌یادگرفتن بودن» وزن می‌کنه)، پس اول از همه پاک می‌شه.
"""
import numpy as np


class Sleeper:
    def __init__(self, brain, wm, energy, cfg, seed=0):
        self.brain, self.wm, self.energy = brain, wm, energy
        self.batches = cfg.get("sleep_replay_batches", 6)
        self.size = cfg.get("sleep_replay_size", 32)
        self.boost = cfg.get("sleep_boost", 1.05)
        self.decay = cfg.get("sleep_decay", 0.9)
        self.trigger = cfg.get("forget_trigger", 0.8)
        self.keep = cfg.get("forget_keep", 0.6)
        self.balance = cfg.get("sleep_balance", 0.5)
        self.pseudo_batches = cfg.get("pseudo_batches", 0)
        self.pseudo_size = cfg.get("pseudo_size", 32)
        self.pseudo_min_n = cfg.get("pseudo_min_n", 8)
        self.pseudo_k = cfg.get("pseudo_coherence_k", 4.0)
        self.pseudo_mix = cfg.get("pseudo_forget_mix", 0.5)
        self.rng = np.random.default_rng(seed)
        self.ticks = 0
        self.total = dict(sleeps=0, ticks=0, replayed=0, forgotten=0, merged=0, split=0, pseudo=0, words_forgotten=0)

    def _pseudo_table(self):
        """جدول (مفهوم، کار) برای نمونه‌سازی مصنوعی: میانگین شکل، پراکندگی شکل، نتیجه، پراکندگی نتیجه، وزن."""
        cm = self.brain.concepts
        if not getattr(cm, "out_enabled", False) or len(cm) == 0:
            return None
        rows = []
        for cid, c in cm.concepts.items():
            if c.out_n is None or c.m2 is None:
                continue
            var = cm.out_var(cid)
            sd = np.sqrt(c.m2 / max(c.n, 1))
            sd = np.maximum(sd, 0.3 * cm.init_spread / np.sqrt(cm.dim))
            for a in np.flatnonzero(c.out_n >= self.pseudo_min_n):
                rows.append((cid, a, c.mean, sd, c.out_mean[a], var[a]))
        if not rows:
            return None
        cid = np.array([r[0] for r in rows])
        A = np.array([r[1] for r in rows])
        Zm, SD = np.stack([r[2] for r in rows]), np.stack([r[3] for r in rows])
        Ym, V = np.stack([r[4] for r in rows]), np.array([r[5] for r in rows])
        # تک‌رنگ بودن: نتیجه‌ی پراکنده (نویز یا مفهوم درهم) وزن کم می‌گیره؛ مقیاس از میانه‌ی خود داده‌ها
        coh = np.exp(-V / (self.pseudo_k * max(float(np.median(V)), 1e-6)))
        inv = np.unique(cid, return_inverse=True)[1]
        coh = coh / np.bincount(inv)[inv]          # هر مفهوم به‌اندازه‌ی بقیه‌ی مفهوم‌ها شانس مرور داره
        return cid, A, Zm, SD, Ym, V, coh

    def _pseudo_batch(self, tab):
        cid, A, Zm, SD, Ym, V, coh = tab
        err = self.wm.errors_on(Zm.astype(np.float32), A, Ym.astype(np.float32))
        forget = err / max(float(err.mean()), 1e-9)
        w = coh * ((1 - self.pseudo_mix) + self.pseudo_mix * forget)
        if w.sum() <= 0:
            return None
        pick = self.rng.choice(len(A), size=self.pseudo_size, p=w / w.sum())
        Z = Zm[pick] + SD[pick] * self.rng.standard_normal((len(pick), Zm.shape[1]))
        Y = Ym[pick] + np.sqrt(np.minimum(V[pick], 10.0))[:, None] * self.rng.standard_normal((len(pick), Ym.shape[1]))
        return Z.astype(np.float32), A[pick], Y.astype(np.float32)

    def begin(self):
        self.ticks = 0
        self.total["sleeps"] += 1

    def tick(self):
        """یک تیک خواب. خروجی: True وقتی خواب تموم شد (انرژی پُر و کارهای آخر انجام شد)."""
        b, ep = self.brain, self.brain.episodic
        self.wm.lr_scale = 1.0                       # در خواب خسته نیست
        if self.ticks == 0:
            before = len(b.concepts)
            b.consolidate()
            self.total["merged"] += max(0, before - len(b.concepts))
            if hasattr(b, "split_concepts"):
                self.total["split"] += b.split_concepts(self.rng)
            if hasattr(b, "fit_router"):
                b.fit_router(self.rng)
        else:
            for _ in range(self.batches):
                idx = ep.sample(self.size, self.rng, balance=self.balance)
                if len(idx) == 0:
                    break
                self.wm.train_on(ep.z[idx], ep.action[idx], ep.outcome[idx])
                ep.boost(np.unique(idx), self.boost)
                self.total["replayed"] += len(idx)
            tab = self._pseudo_table() if self.pseudo_batches else None
            for _ in range(self.pseudo_batches if tab is not None else 0):
                batch = self._pseudo_batch(tab)
                if batch is None:
                    break
                self.wm.train_on(*batch)
                self.total["pseudo"] += len(batch[1])
        self.energy.sleep_tick()
        self.ticks += 1
        self.total["ticks"] += 1
        if not self.energy.rested:
            return False
        if hasattr(b, "language"):
            self.total["words_forgotten"] += b.language.consolidate()
        ep.decay(self.decay)
        if ep.fill() > self.trigger:
            self.total["forgotten"] += ep.forget(int(self.keep * ep.capacity))
        return True

    def run_full(self):
        """تا بیدار شدن کامل می‌خوابه (برای آزمون)."""
        self.begin()
        while not self.tick():
            pass