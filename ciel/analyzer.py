"""
تحلیل‌گر سریع: تصمیم می‌گیره شیء آشناست، نیمه‌آشناست یا ناآشنا.

این کلاس فقط «تحلیل» می‌کنه و هیچ چیزی رو تغییر نمی‌ده (بدون عارضه‌ی جانبی)؛
یادگیری و ثبت در حافظه کار مغز اصلیه. به همین دلیل می‌شه بدون دست‌زدن به حافظه آزمودش.

هزینه‌ها قراردادی‌ان: تحلیل واقعی (دیدن، لمس، بوییدن) بعداً با بدن میاد؛
فعلاً فقط می‌خوایم بسنجیم که با تجربه‌ی بیشتر، چند درصد موارد از مسیر ارزان حل می‌شن.
"""
from .interfaces import AnalysisResult, FAMILIAR, PARTIAL, NOVEL


class FastAnalyzer:
    def __init__(self, concepts, cfg):
        self.concepts = concepts
        self.familiar_thr = cfg["familiar_threshold"]
        self.novel_thr = cfg["novel_threshold"]
        # آستانه‌ی وابسته به تجربه: مفهومی که کم نمونه دیده، آستانه‌ی بازتری داره
        # آستانه(n) = پایه + اضافه / √n   (اضافه = ۰ یعنی رفتار قبلی)
        self.fam_extra = cfg.get("familiar_extra", 0.0)
        self.nov_extra = cfg.get("novel_extra", 0.0)
        # قانون حاشیه: اگه دومین مفهوم تقریباً به‌اندازه‌ی اولی نزدیکه، «آشنا» نمی‌گیم
        self.margin = cfg.get("margin_ratio", 0.0)
        self.costs = {
            FAMILIAR: cfg["cost_familiar"],
            PARTIAL: cfg["cost_partial"],
            NOVEL: cfg["cost_novel"],
        }

    def analyze(self, z, loose=False):
        cid, nd, second = self.concepts.nearest2(z)
        if cid == -1:
            mode = NOVEL
        else:
            n = self.concepts.concepts[cid].n
            fam = self.familiar_thr + (self.fam_extra / n ** 0.5 if loose else 0.0)
            nov = self.novel_thr + (self.nov_extra / n ** 0.5 if loose else 0.0)
            if nd > nov:
                mode = NOVEL
            elif nd <= fam:
                mode = FAMILIAR
                if second < nd * self.margin:   # مبهمه: بین دو مفهوم
                    mode = PARTIAL
            else:
                mode = PARTIAL
        # تفاوت با میانگین مفهوم: تنها چیزی که برای شیء آشنا لازمه بررسی بشه
        diff = None if cid == -1 else (z - self.concepts.concepts[cid].mean)
        return AnalysisResult(mode=mode, concept_id=cid, norm_dist=nd,
                              cost=self.costs[mode], z=z, diff=diff)
