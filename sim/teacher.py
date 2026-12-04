"""
معلم ساختگی: اسم دسته‌ها رو می‌گه (فقط برای شبیه‌سازی؛ بدن واقعی بعداً صدا/متن می‌ده).

  spontaneous(c)  گاهی خودش اسم چیزی رو که جلوته می‌گه (مثل پدر و مادر)، با احتمال p_say
  answer(c)       وقتی Ciel می‌پرسه «اسمش چیه؟»: با احتمال p_answer جواب می‌ده، وگرنه None
  error_rate      احتمال اینکه اسم اشتباه بگه (یکی از اسم‌های دسته‌ی دیگه)
اسم هر دسته فقط برای ارزیابی بیرونیه (Teacher.vocab) و هرگز وارد مغز نمی‌شه، جز از راه «شنیدن».
"""
import numpy as np


class Teacher:
    def __init__(self, n_categories, seed=0, p_say=0.03, p_answer=0.8, error_rate=0.05):
        self.vocab = [f"word{c}" for c in range(n_categories)]
        self.p_say, self.p_answer, self.error_rate = p_say, p_answer, error_rate
        self.rng = np.random.default_rng(seed + 7000)

    def _name(self, c):
        if self.rng.random() < self.error_rate:
            return self.vocab[int(self.rng.integers(len(self.vocab)))]
        return self.vocab[c]

    def spontaneous(self, c):
        return self._name(c) if self.rng.random() < self.p_say else None

    def answer(self, c):
        return self._name(c) if self.rng.random() < self.p_answer else None
