"""
انرژی: نیاز پایه.

با فعالیت کم می‌شه و با استراحت (کم) و خواب (زیاد) بالا میاد.
هزینه‌ی هر گام به «هزینه‌ی تحلیل» وصله: دیدن چیز ناآشنا (تحلیل کامل، هزینه‌ی ۲۰) خیلی بیشتر
از دیدن چیز آشنا (هزینه‌ی ۱) خسته می‌کنه. پس در شروع زندگی که همه‌چیز تازه‌ست زودتر خوابش میاد.

بازده (efficiency): ضریب سرعت یادگیری. تا نصف انرژی کامله (۱٫۰)، بعدش خطی تا min_efficiency کم می‌شه.
یعنی خسته که بشه کندتر یاد می‌گیره؛ این دلیل عملیِ اینه که خوابیدن به نفعشه.
"""


class Energy:
    def __init__(self, cfg):
        self.level = 1.0
        self.base = cfg.get("energy_base_drain", 0.0002)
        self.per_cost = cfg.get("energy_cost_drain", 0.00015)
        self.rest_gain = cfg.get("energy_rest_gain", 0.002)
        self.sleep_gain = cfg.get("energy_sleep_gain", 0.02)
        self.tired_thr = cfg.get("tired_threshold", 0.2)
        self.wake_thr = cfg.get("wake_threshold", 0.95)
        self.min_eff = cfg.get("min_efficiency", 0.35)

    def spend(self, analysis_cost):
        self.level = max(0.0, self.level - (self.base + self.per_cost * analysis_cost))

    def rest(self):
        """یک گام استراحتِ بیدار (بدون خواب)."""
        self.level = min(1.0, self.level + self.rest_gain)

    def sleep_tick(self):
        self.level = min(1.0, self.level + self.sleep_gain)

    @property
    def fatigue(self):
        return 1.0 - self.level

    @property
    def tired(self):
        return self.level < self.tired_thr

    @property
    def rested(self):
        return self.level >= self.wake_thr

    def efficiency(self):
        if self.level >= 0.5:
            return 1.0
        return self.min_eff + (1.0 - self.min_eff) * (self.level / 0.5)
