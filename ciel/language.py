"""
لایه‌ی کلمه (بخش ۸ طراحی): پیوند کلمه و مفهوم، و تبدیل مفهوم به کلمه.

هر وقت یه کلمه و یه شیء با هم پیش بیان، پیوندشون قوی‌تر می‌شه. پیوندها توی خودِ مفهوم نگه داشته می‌شن
(Concept.words: کلمه ← وزن)، پس وقتی دو مفهوم ادغام می‌شن کلمه‌هاشون هم خودکار با هم جمع می‌شن.
نتیجه یه جدول «کلمه ↔ مفهوم» با وزنه (وزن = تقریباً تعداد دفعاتی که کلمه کنار این مفهوم شنیده شده).

  گفتن   (مفهوم ← کلمه):  کلمه‌ای که بیشترین سهم از شنیده‌های این مفهوم رو داره. اگه مطمئن نیست
                           (کم شنیده، یا چند کلمه‌ی رقیب داره) ساکت می‌مونه و حدس نمی‌زنه.
  فهمیدن (کلمه ← مفهوم):  مفهومی که این کلمه بیشتر از همه کنارش شنیده شده.
  فراموشی: در هر خواب همه‌ی وزن‌ها کمی کم می‌شن و وزن‌های خیلی کوچیک پاک می‌شن؛ کلمه‌ی اشتباهِ تک‌افتاده
           (معلم گاهی اشتباه می‌گه) از بین می‌ره و کلمه‌ی درست که مدام تکرار شده می‌مونه.

اطمینان (confidence) مفهوم c برای کلمه‌ی w:  وزن(c,w) / (جمع وزن‌های c + k)
  k یه باور قبلیه تا یک بار شنیدن (۱/(۱+۱) = ۰٫۵) هنوز «مطمئن» حساب نشه؛ برای گفتن حداقل دو بار شنیدن لازمه (۲/۳ ≥ ۰٫۶).
"""


class Language:
    def __init__(self, concepts, cfg):
        self.cm = concepts
        self.k = cfg.get("word_prior", 1.0)
        self.min_conf = cfg.get("say_min_conf", 0.6)      # کمتر از این اطمینان: ساکت می‌مونه
        self.decay = cfg.get("word_decay", 0.97)          # ضریب فراموشی در هر خواب
        self.prune = cfg.get("word_prune", 0.2)           # وزن کمتر از این پاک می‌شه
        self.heard = 0

    # ---------- یادگیری ----------
    def hear(self, cid, word, strength=1.0):
        """کلمه‌ی word همزمان با شیئی از مفهوم cid شنیده شد."""
        if cid not in self.cm.concepts or word is None:
            return
        w = self.cm.concepts[cid].words
        w[word] = w.get(word, 0.0) + strength
        self.heard += 1

    # ---------- خواندن ----------
    def confidence(self, cid):
        """(بهترین کلمه‌ی این مفهوم، اطمینان). اگه هیچ کلمه‌ای نداره: (None, 0)."""
        c = self.cm.concepts.get(cid)
        if c is None or not c.words:
            return None, 0.0
        word, best = max(c.words.items(), key=lambda kv: kv[1])
        return word, best / (sum(c.words.values()) + self.k)

    def say(self, cid):
        """مفهوم ← کلمه، یا None اگه مطمئن نیست."""
        word, conf = self.confidence(cid)
        return word if conf >= self.min_conf else None

    def understand(self, word):
        """کلمه ← مفهومی که بیشترین وزن رو داره (و اگه کلمه ناشناخته‌ست: -1)."""
        best, bw = -1, 0.0
        for cid, c in self.cm.concepts.items():
            w = c.words.get(word, 0.0)
            if w > bw:
                best, bw = cid, w
        return best

    def vocabulary(self):
        """کلمه‌هایی که الان می‌دونه: کلمه ← شماره‌ی مفهومش."""
        words = {w for c in self.cm.concepts.values() for w in c.words}
        return {w: self.understand(w) for w in words if self.understand(w) >= 0}

    # ---------- خواب ----------
    def consolidate(self):
        """فراموشی آروم: وزن‌ها کم می‌شن، کلمه‌ی خیلی کم‌وزن پاک می‌شه. خروجی: تعداد پیوندهای پاک‌شده."""
        gone = 0
        for c in self.cm.concepts.values():
            for w in list(c.words):
                c.words[w] *= self.decay
                if c.words[w] < self.prune:
                    del c.words[w]
                    gone += 1
        return gone
