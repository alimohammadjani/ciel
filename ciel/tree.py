"""
درخت اندیس مفهوم‌ها (مرحله‌ی ۲ از ساختار خوشه‌ای).

مفهوم‌ها (برگ‌ها) تنها منبع دانش‌ان؛ درخت فقط یک «فهرست راهنماست» که جستجوی نزدیک‌ترین مفهوم رو از «همه رو نگاه کن» به
«چند شاخه‌ی نزدیک رو نگاه کن» تبدیل می‌کنه. چیزی که توی درخته (مرکزها) هیچ دانشی نیست و هر وقت بخوایم از روی مفهوم‌ها
دوباره ساخته می‌شه؛ پس هیچ دانشی با درخت از دست نمی‌ره.

ساخت: خوشه‌بندی بازگشتی (k-میانگین قطعی). هر گره بیشتر از leaf_max مفهوم داشته باشه، به حداکثر branch شاخه شکسته می‌شه؛
پس عمق درخت با تعداد مفهوم‌ها بالا میره (مفهوم کم = یک سطل، مفهوم زیاد = چند سطح).
بین دو خواب: مفهوم تازه به نزدیک‌ترین سطل اضافه می‌شه و مفهوم پاک‌شده برداشته می‌شه؛ مرکزها تا خواب بعد قدیمی می‌مونن.
جستجو: در هر سطح فقط beam گره‌ی نزدیک‌تر نگه داشته می‌شن. beam = None یعنی همه‌ی شاخه‌ها (جستجوی دقیق، مثل قبل).
"""
import numpy as np


class _Node:
    __slots__ = ("center", "kids", "ids")

    def __init__(self, center, kids=None, ids=None):
        self.center, self.kids, self.ids = center, kids, ids


class ConceptTree:
    def __init__(self, branch=6, leaf_max=10, beam=3):
        self.branch, self.leaf_max, self.beam = branch, leaf_max, beam
        self.root = None
        self._where = {}          # شماره‌ی مفهوم ← سطلی که توشه
        self.dirty = False        # یک سطل خیلی بزرگ شده؛ خواب بعد باید دوباره ساخته بشه
        self.rebuilds = 0

    # ---------- ساخت ----------
    def rebuild(self, means):
        """means: {شماره‌ی مفهوم ← بردار میانگین}. از صفر می‌سازه (قطعی)."""
        self._where = {}
        self.dirty = False
        self.rebuilds += 1
        if not means:
            self.root = None
            return
        ids = sorted(means)
        X = np.stack([np.asarray(means[c], dtype=np.float64) for c in ids])
        self.root = self._build(np.arange(len(ids)), X, ids)

    def _build(self, pos, X, ids):
        center = X[pos].mean(axis=0)
        if len(pos) <= self.leaf_max:
            node = _Node(center, ids=[int(ids[p]) for p in pos])
            for c in node.ids:
                self._where[c] = node
            return node
        return _Node(center, kids=[self._build(g, X, ids) for g in self._cluster(X[pos], pos)])

    def _cluster(self, pts, pos):
        """
        تا branch گروه: همیشه بزرگ‌ترین گروه رو به دو نیم می‌کنه (k-میانگین دوتایی)؛ پس گروه‌ها متعادل می‌مونن
        و درخت کشیده و عمیق نمی‌شه. قطعی و همیشه حداقل دو گروه می‌ده.
        """
        groups = [np.arange(len(pts))]
        while len(groups) < min(self.branch, len(pts)):
            i = max(range(len(groups)), key=lambda j: len(groups[j]))
            if len(groups[i]) < 2:
                break
            groups[i:i + 1] = self._bisect(pts, groups[i])
        return [pos[g] for g in groups]

    @staticmethod
    def _bisect(pts, idx):
        P = pts[idx]
        a = int(np.argmax(((P - P.mean(axis=0)) ** 2).sum(axis=1)))
        b = int(np.argmax(((P - P[a]) ** 2).sum(axis=1)))
        C = np.stack([P[a], P[b]])
        for _ in range(10):
            lab = ((P[:, None, :] - C[None]) ** 2).sum(axis=2).argmin(axis=1)
            if lab.min() == lab.max():
                break
            C = np.stack([P[lab == 0].mean(axis=0), P[lab == 1].mean(axis=0)])
        lab = ((P[:, None, :] - C[None]) ** 2).sum(axis=2).argmin(axis=1)
        if lab.min() == lab.max():             # همه‌ی نقطه‌ها یکی‌ان: مساوی نصف کن
            half = len(idx) // 2
            return [idx[:half], idx[half:]]
        return [idx[lab == 0], idx[lab == 1]]

    # ---------- نگه‌داری بین دو خواب ----------
    def insert(self, cid, z):
        z = np.asarray(z, dtype=np.float64)
        if self.root is None:
            self.root = _Node(z.copy(), ids=[int(cid)])
            self._where[int(cid)] = self.root
            return
        node = self.root
        while node.kids:
            node = min(node.kids, key=lambda ch: float(((ch.center - z) ** 2).sum()))
        node.ids.append(int(cid))
        self._where[int(cid)] = node
        if len(node.ids) > 2 * self.leaf_max:
            self.dirty = True

    def remove(self, cid):
        node = self._where.pop(int(cid), None)
        if node is not None:
            node.ids.remove(int(cid))

    # ---------- جستجو ----------
    def candidates(self, z):
        """خروجی: (شماره‌ی مفهوم‌های نامزد به ترتیب صعودی، تعداد فاصله‌ی مرکزی که حساب شد)."""
        if self.root is None:
            return [], 0
        if self.root.kids is None:
            return sorted(self.root.ids), 0
        z = np.asarray(z, dtype=np.float64)
        buckets, frontier, cost = [], [self.root], 0
        while frontier:
            cand = [ch for n in frontier for ch in n.kids]
            cost += len(cand)
            d = np.array([float(((ch.center - z) ** 2).sum()) for ch in cand])
            order = np.argsort(d, kind="stable")
            if self.beam is not None:
                order = order[:self.beam]
            frontier = []
            for i in order:
                (frontier if cand[i].kids else buckets).append(cand[i])
        return sorted(c for b in buckets for c in b.ids), cost

    # ---------- اطلاعات ----------
    def depth(self):
        def d(n):
            return 1 if n.kids is None else 1 + max(d(k) for k in n.kids)
        return 0 if self.root is None else d(self.root)

    def __len__(self):
        return len(self._where)

    # ---------- ذخیره ----------
    def to_state(self):
        def enc(n):
            return {"c": n.center.tolist(), "i": list(n.ids)} if n.kids is None else \
                {"c": n.center.tolist(), "k": [enc(k) for k in n.kids]}
        return dict(branch=self.branch, leaf_max=self.leaf_max, beam=self.beam, dirty=self.dirty,
                    rebuilds=self.rebuilds, root=None if self.root is None else enc(self.root))

    @classmethod
    def from_state(cls, st):
        t = cls(st["branch"], st["leaf_max"], st["beam"])
        t.dirty, t.rebuilds = st["dirty"], st["rebuilds"]

        def dec(s):
            c = np.array(s["c"], dtype=np.float64)
            if "k" in s:
                return _Node(c, kids=[dec(k) for k in s["k"]])
            node = _Node(c, ids=[int(i) for i in s["i"]])
            for i in node.ids:
                t._where[i] = node
            return node
        t.root = None if st["root"] is None else dec(st["root"])
        return t
