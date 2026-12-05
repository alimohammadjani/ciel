"""
شناسه‌ی ثابت «موجودیت» (مثلاً «سیب»).

شماره‌ی مفهوم توی هر حوزه ثابت نیست: تقسیم، پدر رو پاک می‌کنه و شماره‌ی تازه می‌سازه، ادغام یکی رو حذف می‌کنه.
موجودیت لایه‌ی بالاتره: هر مفهوم (حوزه، شماره) به یک موجودیت وصله و شناسه‌ی موجودیت عوض نمی‌شه.

قاعده‌ها:
  new     مفهوم تازه ← موجودیت تازه.
  split   تکه‌ی بزرگ‌تر شناسه‌ی پدر رو نگه می‌داره (برابر بودن: شماره‌ی کوچک‌تر)؛ بقیه موجودیت تازه می‌گیرن
          و ثبت می‌شه که از کدوم موجودیت جدا شدن (origin).
  merge   مفهوم نگه‌داشته‌شده موجودیتش رو نگه می‌داره؛ موجودیت حذف‌شده «هم‌نام» (alias) اون می‌شه،
          پس هر پیوندی که به شناسه‌ی قدیمی بود هنوز درست حل می‌شه.
  rename  مفهوم به شماره‌ی دیگه‌ای رفت (مثلاً بین زیرخوشه‌ها)؛ موجودیت همون می‌مونه.
  delete  مفهوم پاک شد؛ شناسه‌ی موجودیت هیچ‌وقت دوباره استفاده نمی‌شه.
"""


class EntityRegistry:
    def __init__(self):
        self._next = 0
        self._of = {}        # (حوزه، شماره‌ی مفهوم) ← موجودیت
        self._alias = {}     # موجودیتِ ادغام‌شده ← موجودیتی که توش رفت
        self._origin = {}    # موجودیتِ جداشده ← موجودیتی که ازش جدا شد

    # ---------- پرسش ----------
    def resolve(self, eid):
        """شناسه‌ی نهایی (هم‌نام‌ها دنبال می‌شن)."""
        while eid in self._alias:
            eid = self._alias[eid]
        return eid

    def entity(self, domain, cid):
        """موجودیتِ مفهوم، یا None اگه ثبت نشده."""
        eid = self._of.get((domain, cid))
        return None if eid is None else self.resolve(eid)

    def concepts_of(self, eid):
        """همه‌ی (حوزه، شماره) هایی که الان به این موجودیت وصلن."""
        eid = self.resolve(eid)
        return sorted(k for k, e in self._of.items() if self.resolve(e) == eid)

    def origin(self, eid):
        return self._origin.get(eid)

    def __len__(self):
        return len(self._of)

    # ---------- تغییر ----------
    def new(self, domain, cid):
        eid = self._next
        self._next += 1
        self._of[(domain, cid)] = eid
        return eid

    def split(self, domain, old_cid, sizes):
        """sizes: {شماره‌ی مفهوم تازه ← تعداد اعضا}. خروجی: {شماره‌ی مفهوم تازه ← موجودیت}."""
        parent = self._of.pop((domain, old_cid), None)
        if parent is None or not sizes:
            return {cid: self.new(domain, cid) for cid in sizes}
        keeper = min(sizes, key=lambda c: (-sizes[c], c))
        out = {}
        for cid in sizes:
            if cid == keeper:
                eid = parent
            else:
                eid = self._next
                self._next += 1
                self._origin[eid] = self.resolve(parent)
            self._of[(domain, cid)] = eid
            out[cid] = eid
        return out

    def merge(self, domain, keep_cid, drop_cid):
        drop = self._of.pop((domain, drop_cid), None)
        keep = self._of.get((domain, keep_cid))
        if keep is None:
            if drop is not None:
                self._of[(domain, keep_cid)] = drop
            return
        if drop is not None and self.resolve(drop) != self.resolve(keep):
            self._alias[self.resolve(drop)] = self.resolve(keep)

    def rename(self, domain, old_cid, new_cid):
        eid = self._of.pop((domain, old_cid), None)
        if eid is not None:
            self._of[(domain, new_cid)] = eid

    def delete(self, domain, cid):
        self._of.pop((domain, cid), None)

    # ---------- ذخیره ----------
    def to_state(self):
        return dict(next=self._next,
                    of=[[d, int(c), int(e)] for (d, c), e in sorted(self._of.items())],
                    alias=[[int(a), int(b)] for a, b in sorted(self._alias.items())],
                    origin=[[int(a), int(b)] for a, b in sorted(self._origin.items())])

    @classmethod
    def from_state(cls, st):
        r = cls()
        r._next = st["next"]
        r._of = {(d, c): e for d, c, e in st["of"]}
        r._alias = {a: b for a, b in st["alias"]}
        r._origin = {a: b for a, b in st["origin"]}
        return r
