"""حافظه‌ی کوتاه‌مدت: چند رویداد آخر با ظرفیت ثابت (زمینه‌ی لحظه‌ی فعلی)."""
from collections import deque


class WorkingMemory:
    def __init__(self, size):
        self.items = deque(maxlen=size)

    def push(self, result):
        self.items.append(result)

    def recent_concepts(self, n=None):
        """شماره‌ی مفهوم‌های اخیر، از قدیمی به جدید."""
        ids = [r.concept_id for r in self.items]
        return ids if n is None else ids[-n:]

    def mean_cost(self):
        """میانگین هزینه‌ی تحلیل‌های اخیر؛ نشانه‌ی ساده‌ی «چقدر اوضاع آشنا بوده»."""
        if not self.items:
            return 0.0
        return sum(r.cost for r in self.items) / len(self.items)

    def __len__(self):
        return len(self.items)
