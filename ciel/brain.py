"""
مغز اصلی (مرحله‌ی ۱): رمزگذار + حافظه‌ها + تحلیل‌گر سریع.

چرخه‌ی دیدن یک شیء (perceive):
  ورودی خام ← بردار مفهوم ← تحلیل ← ثبت در حافظه‌ی رویدادها و کوتاه‌مدت ← یادگیری
  آشنا      : مفهوم نزدیک به‌روز می‌شه
  نیمه‌آشنا  : به مفهومی اضافه نمی‌شه؛ در لیست «معلق» می‌مونه تا در تحکیم تصمیم‌گیری بشه
  ناآشنا    : مفهوم تازه ساخته می‌شه

تحکیم (consolidate) نسخه‌ی اولیه‌ی «خواب» است: موارد معلق رو دوباره بررسی می‌کنه و مفهوم‌های تکراری رو ادغام می‌کنه.
probe فقط تحلیل می‌کنه و چیزی رو تغییر نمی‌ده؛ برای آزمودن مغز بدون دستکاری اون.
"""
import numpy as np

from .analyzer import FastAnalyzer
from .domain import Domain
from .encoder import Encoder
from .entities import EntityRegistry
from .interfaces import FAMILIAR, PARTIAL, NOVEL
from .language import Language
from .memory.concepts import ConceptMemory
from .memory.episodic import EpisodicMemory
from .memory.working import WorkingMemory
from .router import Router
from .split import find_split, find_multiway_split
from .tree import ConceptTree


def _domain_attr(name):
    """brain.<name> اسم مستعار همان جزء توی حوزه‌ی پیش‌فرضه. (مغز دست‌ساز بدون حوزه‌ها، مثل توی آزمون‌ها، مستقیم نگه می‌داره.)"""
    def get(self):
        d = self.__dict__.get("domains")
        if d:
            return getattr(d[self.default_domain], name)
        try:
            return self.__dict__["_" + name]
        except KeyError:
            raise AttributeError(name) from None

    def put(self, value):
        d = self.__dict__.get("domains")
        if d:
            setattr(d[self.default_domain], name, value)
        else:
            self.__dict__["_" + name] = value
    return property(get, put)


class Brain:
    concepts = _domain_attr("concepts")
    analyzer = _domain_attr("analyzer")
    language = _domain_attr("language")

    def __init__(self, cfg):
        self.cfg = cfg
        self.encoder = Encoder(cfg["input_dim"], cfg["concept_dim"], cfg["encoder_hidden"],
                               cfg["encoder_lr"], cfg["encoder_noise"], cfg["seed"])
        self.working = WorkingMemory(cfg["working_memory_size"])
        self.episodic = EpisodicMemory(cfg["episodic_capacity"], cfg["input_dim"], cfg["concept_dim"])
        self.registry = EntityRegistry()      # شناسه‌ی ثابت موجودیت‌ها (ciel/entities.py)
        cm = ConceptMemory(cfg["concept_dim"], cfg["init_spread"], cfg["prior_weight"],
                           spread_cap=cfg.get("spread_cap", 0.0))
        cm.registry, cm.domain = self.registry, "objects"
        if cfg.get("tree", False):            # درخت جستجو (خاموش = رفتار قبلی)
            cm.tree = ConceptTree(cfg.get("tree_branch", 6), cfg.get("tree_leaf_max", 10), cfg.get("tree_beam", 3) or None)
            cm.tree_min = cfg.get("tree_min_concepts", 30)
        self.default_domain = "objects"
        self.domains = {"objects": Domain("objects", cm, FastAnalyzer(cm, cfg), Language(cm, cfg))}
        self.t = 0
        self.total_cost = 0.0
        self.pending = []   # فهرست (خونه‌ی حافظه، زمان) برای موارد نیمه‌آشنا
        self.last = (-1, -1)   # (خونه، زمان) آخرین رکوردی که perceive ثبت کرد
        self.split_checked = {}   # مفهوم ← تعداد اعضایی که موقع آخرین آزمون تقسیم داشت (آزمون بی‌خودی تکرار نشه)
        self.splits = 0
        self.pruned = 0       # چند مفهوم ریز بی‌مصرف پاک شد
        self.multiway = 0     # چند بار مفهومی به بیش از دو نیم شکسته شد
        self.fixed = 0        # چند شیء بعد از دیدن نتیجه‌ی کار، از مفهوم اشتباهی به مفهوم درست رفتن (behavior_fix)
        self.adopted = 0      # چند شیء نیمه‌آشنا بعد از دیدن نتیجه‌ی کار، عضو مفهومی شدن
        self.router = None    # مسیریاب (خام ← مفهوم)، در خواب از برچسب‌های تصحیح‌شده‌ی خود مغز آموزش می‌بینه (cfg router)
        self.routed = 0       # چند بار مسیریاب مفهوم شیء رو عوض کرد
        self.mixed = set()    # مفهوم‌های «درهم» که عضو تازه نمی‌پذیرن تا تقسیم بشن (mixed_guard_ratio)

    # ---------- آماده‌سازی ----------
    def pretrain(self, X, epochs=None):
        """رمزگذار رو روی نمونه‌های بدون برچسب آموزش می‌ده و بعد منجمدش می‌کنه."""
        loss = self.encoder.fit(X, epochs or self.cfg["encoder_epochs"])
        self.encoder.freeze()
        self._calibrate_scale(X)
        return loss

    def _calibrate_scale(self, X, n=1500):
        """
        مقیاس بردار مفهوم رو از خود داده یاد می‌گیره، نه از یک عدد ثابت.
        پراکندگی اولیه‌ی هر مفهوم = ضریبی از «فاصله‌ی معمول هر شیء تا نزدیک‌ترین همسایه‌اش».
        (بدون این، با عوض شدن رمزگذار، مقیاس بردارها عوض می‌شد و تحلیل‌گر فرو می‌پاشید.)
        """
        Z = self.encoder.encode(np.asarray(X[:n], dtype=np.float32))
        D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
        np.fill_diagonal(D, np.inf)
        self.nn_scale = float(np.median(D.min(axis=1)))
        self.concepts.init_spread = self.cfg.get("init_spread_ratio", 1.25) * self.nn_scale

    # ---------- دیدن ----------
    def probe(self, raw):
        """فقط تحلیل؛ هیچ چیز تغییر نمی‌کنه."""
        z = self.encoder.encode(raw)
        res = self.analyzer.analyze(z, loose=True)
        self._route(res, raw, z, count=False)
        return res

    def _route(self, res, raw, z, count=True):
        """
        مسیریاب (اگه آموزش دیده و روی داده‌ی کنار گذاشته‌شده‌ی خودش به‌اندازه‌ی کافی دقیقه): فقط برای شیء «آشنا»، یعنی وقتی شکل می‌گه
        عضو یک مفهومه ولی ممکنه با مفهوم نزدیک دیگه‌ای قاطی شده باشه. اگه مسیریاب مطمئنه که عضو مفهوم دیگه‌ایه که از نظر شکل هم دور
        نیست (route_max_nd)، مفهوم رو عوض می‌کنه.
        «نیمه‌آشنا» و «ناآشنا» رو دست نمی‌زنه: مسیریاب فقط مفهوم‌های موجود رو می‌شناسه و گزینه‌ی «هیچ‌کدوم» نداره؛
        اگه اجازه داشت چیزهای تازه رو به نزدیک‌ترین مفهوم قدیمی بفرسته، دسته‌های تازه هیچ‌وقت مفهوم خودشون رو نمی‌ساختن
        (مشاهده‌شده در اجرای ۵۰ هزار گامی: ۳ دسته‌ی کفش توی یک مفهوم افتادن). به مفهوم «درهم» هم مسیر نمی‌ده.
        """
        r = getattr(self, "router", None)
        if r is None or res.mode != FAMILIAR or not r.usable(self.cfg.get("router_min_acc", 0.6)):
            return
        cid, p = r.predict_one(raw)
        cm = self.concepts
        if (p < self.cfg.get("router_conf", 0.6) or cid == res.concept_id
                or cid not in cm.concepts or cid in self.mixed):
            return
        nd = float(np.linalg.norm(np.asarray(z, dtype=np.float64) - cm.concepts[cid].mean)) \
            / cm.spread(cid, cm._prior_spread2(), cm._cap2())
        if nd > self.cfg.get("route_max_nd", 2.5):
            return
        res.concept_id = cid
        if count:
            self.routed += 1

    def fit_router(self, rng):
        """آموزش مسیریاب از رویدادهای حافظه با برچسب مفهومِ خود مغز (بعد از تصحیح با رفتار). router=False خاموشه."""
        if not self.cfg.get("router", False):
            return False
        ep, cm = self.episodic, self.concepts
        ok = np.array([c in cm.concepts and cm.concepts[c].n >= self.cfg.get("router_min_n", 30)
                       for c in range(max(int(ep.concept.max()), 0) + 1)] + [False])
        idx = np.flatnonzero(ep.used & (ep.concept >= 0) & ok[np.minimum(ep.concept, len(ok) - 1)])
        if len(idx) < 50:
            return False
        r = Router(self.cfg.get("router_l2", 1e-3), self.cfg.get("router_iters", 150))
        if not r.fit(ep.raw[idx], ep.concept[idx], rng, self.cfg.get("router_min_per_class", 15)):
            return False
        self.router = r
        return True

    def perceive(self, raw):
        z = self.encoder.encode(raw)
        if self.t % self.cfg.get("mixed_refresh", 200) == 0:
            self._refresh_mixed()
        res = self.analyzer.analyze(z)
        self._route(res, raw, z)
        if res.mode == FAMILIAR and res.concept_id in self.mixed:
            # مفهوم درهم (چند دسته قاطیه) عضو تازه نمی‌پذیره؛ شیء «نیمه‌آشنا» می‌مونه و یا مفهوم خودش رو می‌سازه یا تقسیم کمک می‌کنه
            res.mode, res.cost = PARTIAL, self.analyzer.costs[PARTIAL]
        slot_concept = res.concept_id
        if res.mode == FAMILIAR:
            self.concepts.update(res.concept_id, z)
        elif res.mode == NOVEL:
            res.concept_id = self.concepts.create(z, self.t)
            slot_concept = res.concept_id
        else:  # نیمه‌آشنا
            slot_concept = -1
        slot = self.episodic.add(raw, z, self.t, slot_concept, importance=res.norm_dist)
        self.last = (slot, self.t)
        if res.mode == PARTIAL:
            self.pending.append((slot, self.t))
        self.working.push(res)
        self.total_cost += res.cost
        self.t += 1
        return res

    # ---------- تحکیم (نسخه‌ی اولیه‌ی خواب) ----------
    def consolidate(self):
        ep = self.episodic
        # ۱) موارد معلق رو دوباره بررسی کن؛ شاید حالا آشنا شده باشن
        still = []
        for slot, t in self.pending:
            if not ep.valid(slot, t):
                continue
            res = self.analyzer.analyze(ep.z[slot])
            if res.mode == FAMILIAR and res.concept_id not in self.mixed:
                self.concepts.update(res.concept_id, ep.z[slot])
                if ep.has_exp[slot]:
                    self.concepts.update_outcome(res.concept_id, ep.action[slot], ep.outcome[slot])
                ep.concept[slot] = res.concept_id
            else:
                still.append((slot, t))
        # ۲) از بین موارد معلق، گروه‌های به‌هم‌نزدیک رو به مفهوم تازه تبدیل کن
        still = still[-self.cfg.get("max_pending", 500):]   # لیست معلق‌ها بی‌نهایت بزرگ نمی‌شه
        taken = np.zeros(len(still), dtype=bool)
        if still:
            Z = ep.z[[s for s, _ in still]]
            radius = self.cfg["familiar_threshold"] * np.sqrt(self.concepts._prior_spread2())
            D = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
            for i in range(len(still)):
                if taken[i]:
                    continue
                members = np.flatnonzero((D[i] <= radius) & ~taken)
                if len(members) >= self.cfg["min_cluster"]:
                    slots = [still[m][0] for m in members]
                    cid = self.concepts.create_from(Z[members], t=self.t)
                    for sl in slots:
                        ep.concept[sl] = cid
                        if ep.has_exp[sl]:
                            self.concepts.update_outcome(cid, ep.action[sl], ep.outcome[sl])
                    taken[members] = True
        self.pending = [p for p, tk in zip(still, taken) if not tk]
        # ۳) مفهوم‌های تکراری رو ادغام کن
        while True:
            pair = self.concepts.find_merge_pair(
                self.cfg["merge_threshold"], self.cfg.get("merge_behavior_ratio", 0.0),
                loose_threshold=self.cfg.get("merge_loose_threshold", 0.0),
                loose_ratio=self.cfg.get("merge_loose_ratio", 0.0),
                loose_min_obs=self.cfg.get("merge_loose_min_obs", 1))
            if pair is None:
                break
            keep, drop = pair
            self.concepts.merge(keep, drop)
            ep.relabel(drop, keep)
        # ۴) مفهوم‌های ریز و بی‌مصرف رو پاک کن
        self._prune_junk()
        self._refresh_mixed()
        self._refresh_index()

    def _refresh_index(self):
        """درخت جستجو رو از روی مفهوم‌های فعلی دوباره می‌سازه (توی خواب). مرکزهای گره‌ها تازه می‌شن و عمق با حجم دانش هماهنگ می‌شه."""
        t = self.concepts.tree
        if t is not None:
            t.rebuild({cid: c.mean for cid, c in self.concepts.concepts.items()})

    def behavior_fix(self, res, slot, t, a, y):
        """
        تصحیح عضویت با «رفتار»: شکل تنها گاهی گولمون می‌زنه (مثلاً صندلی که شبیه کیفه)، ولی نتیجه‌ی کار دروغ نمی‌گه.
        بعد از اینکه نتیجه‌ی کار a (y) معلوم شد: اگه مفهومی هست که رفتارش قابل‌پیش‌بینیه، با y جور درمیاد، از نظر شکل هم دور نیست،
        و مفهوم فعلی شیء این نتیجه رو توضیح نمی‌ده (چون درهمه یا نتیجه‌ش فرق داره)، شیء به اون مفهوم منتقل می‌شه:
          - شیء «آشنا» بود: از آمار مفهوم قبلی برداشته می‌شه و به مفهوم درست اضافه می‌شه.
          - شیء «نیمه‌آشنا» بود (مثلاً چون مفهوم درهم عضو نمی‌پذیره): عضو مفهوم درست می‌شه.
        رویداد هم به مفهوم درست برچسب می‌خوره. هیچ برچسب بیرونی‌ای دخیل نیست؛ فقط نتیجه‌ای که خود عامل دیده.
        behavior_fix = False خاموشه. خروجی: آیا شیء منتقل شد (res.concept_id و res.mode عوض می‌شن).
        """
        cfg, cm = self.cfg, self.concepts
        if not cfg.get("behavior_fix", False) or not cm.out_enabled or res.mode == NOVEL:
            return False
        floor = cm.mixed_floor(10, cfg.get("mixed_min_n", 100), cfg.get("mixed_floor", "pairs25"))
        if floor is None:
            return False
        max_var = cfg.get("fix_var_ratio", 10.0) * floor
        min_obs, tau = cfg.get("fix_min_obs", 15), cfg.get("fix_tau", 4.0)
        cur = res.concept_id
        if res.mode == FAMILIAR:
            pred, d = cm.outcome_fit(cur, a, y, max_var, min_obs)
            if pred and d <= tau:
                return False                       # مفهوم فعلی خودش نتیجه رو توضیح می‌ده
        cand = cm.behavior_candidate(a, y, res.z, max_var, min_obs, cfg.get("fix_min_members", 30), tau,
                                     cfg.get("fix_margin", 3.0), cfg.get("fix_max_nd", 4.0), exclude=cur)
        if cand is None:
            return False
        new = cand[0]
        if res.mode == FAMILIAR:
            if cur not in cm.concepts or not cm.remove(cur, res.z):
                return False
            self.fixed += 1
        else:                                       # نیمه‌آشنا ← عضو مفهوم
            try:
                self.pending.remove((slot, t))
            except ValueError:
                pass
            res.mode = FAMILIAR
            self.adopted += 1
        cm.update(new, res.z)
        if self.episodic.valid(slot, t):
            self.episodic.concept[slot] = new
        res.concept_id = new
        return True

    def _split_words(self, parent, pieces, idx, side):
        """
        وقتی مفهومی تکه‌تکه می‌شه، اسم‌هاش (Concept.words) باید بین تکه‌ها پخش بشه. pieces: {برچسب تکه ← شماره‌ی مفهوم جدید}.
          split_words = "copy"      همه‌ی اسم‌ها با همون وزن به همه‌ی تکه‌ها کپی می‌شه (رفتار قدیمی؛ با تقسیم چندتایی، بیشتر تکه‌ها اسم اشتباه می‌گیرن).
          split_words = "evidence"  هر اسم به تکه‌ای می‌ره که رویدادهای همراه اون اسم توش افتاده (ep.word).
                                    سهم تکه k:  (شاهدهای k + a) / (کل شاهدها + a·K)  که وزن کل اسم حفظ می‌شه.
                                    اگه شاهد کم‌تر از split_word_min_tagged مونده (رویدادها فراموش شدن)، وزن‌ها با ضریب
                                    split_word_unsure کم می‌شن تا تکه‌ها ساکت بمونن و دوباره یاد بگیرن؛ ساکت‌بودن بهتر از غلط‌گفتنه.
        """
        cm, ep = self.concepts, self.episodic
        if self.cfg.get("split_words", "copy") == "copy":
            for nid in pieces.values():
                cm.concepts[nid].words = dict(parent.words)
            return
        a = self.cfg.get("split_word_prior", 0.5)
        min_tagged = self.cfg.get("split_word_min_tagged", 3)
        unsure = self.cfg.get("split_word_unsure", 0.3)
        prune = self.cfg.get("word_prune", 0.2)
        tags = ep.word[idx]
        K = len(pieces)
        for w, W in parent.words.items():
            hit = np.array([t == w for t in tags], dtype=bool)
            T = int(hit.sum())
            scale = 1.0 if T >= min_tagged else unsure
            for k, nid in pieces.items():
                share = (int((hit & (side == k)).sum()) + a) / (T + a * K)
                v = W * share * scale
                if v >= prune:
                    cm.concepts[nid].words[w] = v

    def _refresh_mixed(self):
        """فهرست مفهوم‌های درهم رو از آمار نتیجه‌ی کارها دوباره حساب می‌کنه (mixed_guard_ratio = ۰ یعنی خاموش)."""
        ratio = self.cfg.get("mixed_guard_ratio", 0.0)
        if ratio <= 0 or not self.concepts.out_enabled:
            self.mixed = set()
            return
        self.mixed = self.concepts.mixed_concepts(ratio, min_members=self.cfg.get("mixed_min_n", 100),
                                                  floor_mode=self.cfg.get("mixed_floor", "pairs25"))

    def _prune_junk(self):
        """
        مفهومی که بعد از junk_age گام هنوز حداکثر junk_n عضو داره، دانش نیست؛ یه تصویر عجیب بوده که مفهوم تازه گرفته.
        پاک می‌شه و رویدادهاش «بدون مفهوم» می‌شن. junk_n = ۰ یعنی خاموش. همه‌ی مفهوم‌ها رو هیچ‌وقت پاک نمی‌کنه.
        """
        n_max = self.cfg.get("junk_n", 0)
        if n_max <= 0:
            return 0
        age = self.cfg.get("junk_age", 1000)
        cm = self.concepts
        junk = [cid for cid, c in cm.concepts.items() if c.n <= n_max and self.t - c.born >= age]
        if len(junk) >= len(cm):
            return 0
        for cid in junk:
            cm.delete(cid)
            self.episodic.relabel(cid, -1)
            self.split_checked.pop(cid, None)
        self.pruned += len(junk)
        return len(junk)

    # ---------- جداسازی (مکمل ادغام، در خواب) ----------
    def split_concepts(self, rng, max_splits=None):
        """
        مفهوم‌هایی که شکل ظاهریشون رفتارشون رو بهتر از «یک میانگین» پیش‌بینی می‌کنه دو نیم می‌شن
        (جزئیات و آزمون اعتبار در split.py). خروجی: تعداد تقسیم‌ها.
        فقط وقتی کار می‌کنه که حافظه‌ی رویدادها تجربه‌ی کامل (کار+نتیجه) داشته باشه.
        """
        ep, cm = self.episodic, self.concepts
        if ep.outcome is None or not cm.out_enabled or not self.cfg.get("split_enabled", True):
            return 0
        min_n = self.cfg.get("split_min_n", 60)
        max_splits = max_splits if max_splits is not None else self.cfg.get("split_max_per_sleep", 4)
        done = 0
        # چند دور: نیمه‌های تازه هم دوباره آزمون می‌شن (مفهومی که از سه دسته ساخته شده، دو بار تقسیم می‌شه)
        for _ in range(self.cfg.get("split_passes", 2)):
            n = self._split_pass(rng, min_n, max_splits - done)
            done += n
            if n == 0 or done >= max_splits:
                break
        self.splits += done
        return done

    def _split_pass(self, rng, min_n, budget):
        ep, cm = self.episodic, self.concepts
        done = 0
        # بزرگ‌ترین مفهوم‌ها اول (مفهوم‌های درهم‌ریخته معمولاً بزرگن)
        order = sorted(cm.concepts, key=lambda c: -cm.concepts[c].n)
        for cid in order:
            if done >= budget:
                break
            if cid not in cm.concepts:
                continue
            idx = np.flatnonzero(ep.used & (ep.concept == cid))
            exp = idx[ep.has_exp[idx]]
            # ملاک دوباره‌آزمایی: پیش‌فرض تعداد رویداد توی حافظه (مثل قبل)؛ با split_retest_by_n تعداد کل نمونه‌های دیده‌شده‌ی مفهوم (n).
            # رویدادهای حافظه با زیاد شدن مفهوم‌ها کم می‌شن و دیگه به ۱٫۵ برابر آخرین آزمون نمی‌رسن؛ n همیشه رشد می‌کنه.
            size = cm.concepts[cid].n if self.cfg.get("split_retest_by_n", False) else len(exp)
            if len(exp) < min_n or size < self.cfg.get("split_retest_growth", 1.5) * self.split_checked.get(cid, 0):
                continue                       # کم‌نمونه، یا از آخرین آزمون خیلی بزرگ‌تر نشده
            self.split_checked[cid] = size
            r = find_split(ep.z[exp], ep.action[exp], ep.outcome[exp], cm.n_actions, rng,
                           min_n=min_n, min_gain=self.cfg.get("split_min_gain", 0.25),
                           min_side=self.cfg.get("split_min_side", 12))
            multi = False
            if r is None and self.cfg.get("split_multiway", False):
                r = find_multiway_split(ep.z[exp], ep.action[exp], ep.outcome[exp], cm.n_actions, rng,
                                        min_n=min_n, min_gain=self.cfg.get("split_multiway_min_gain", 0.12),
                                        min_side=self.cfg.get("split_min_side", 12),
                                        ks=tuple(self.cfg.get("split_multiway_ks", (3, 4, 6, 8, 10))))
                multi = r is not None
            if r is None:
                continue
            side = np.zeros(len(idx), dtype=int)       # همه‌ی اعضا: با شکل (اعضای بدون تجربه) یا شکل+نتیجه
            side[:] = r["classify"](ep.z[idx])
            side[np.isin(idx, exp)] = r["labels"]
            new_ids, sizes = {}, {}
            for k in range(r.get("k", 2)):
                mem = idx[side == k]
                if len(mem) == 0:
                    continue
                e = mem[ep.has_exp[mem]]
                nid = cm.create_from(ep.z[mem], ep.action[e], ep.outcome[e], t=self.t, track=False)
                sizes[nid] = len(mem)
                ep.concept[mem] = nid
                new_ids[k] = nid
            born = cm.concepts[cid].born
            for nid in new_ids.values():
                cm.concepts[nid].born = born
            self._split_words(cm.concepts[cid], new_ids, idx, side)
            if cm.registry is not None:
                cm.registry.split(cm.domain, cid, sizes)     # تکه‌ی بزرگ‌تر شناسه‌ی موجودیت پدر رو نگه می‌داره
            cm.delete(cid)
            self.split_checked.pop(cid, None)
            self.multiway += int(multi)
            done += 1
        return done

    # ---------- آمار ----------
    def stats(self):
        return {
            "t": self.t,
            "concepts": len(self.concepts),
            "episodes": len(self.episodic),
            "pending": len(self.pending),
            "total_cost": self.total_cost,
        }