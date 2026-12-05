"""
حوزه: بسته‌ای از اجزایی که مخصوص یک نوع دانش‌ان (مرحله‌ی ۱ از ساختار خوشه‌ای).

هسته‌ی مشترک (رمزگذار، حافظه‌ی کاری، حافظه‌ی رویدادها، انرژی و احساس) بیرون از حوزه می‌مونه؛ هر حوزه حافظه‌ی مفهومی،
تحلیل‌گر و زبان خودش رو داره. فعلاً فقط یک حوزه‌ی «objects» هست و رفتار مغز مثل قبله؛ brain.concepts، brain.analyzer و
brain.language اسم مستعار اجزای همین حوزه‌ن. مدل دنیا و کنجکاوی هنوز توی Agent هستن و با حوزه‌ی دوم می‌رن توی حوزه.
"""


class Domain:
    def __init__(self, name, concepts, analyzer, language):
        self.name = name
        self.concepts = concepts
        self.analyzer = analyzer
        self.language = language

    def __len__(self):
        return len(self.concepts)
