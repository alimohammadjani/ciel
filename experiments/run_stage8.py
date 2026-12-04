"""
آزمایش مرحله‌ی ۸: لایه‌ی کلمه و تصمیم.

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.run_stage8

Ciel حالا خودش تصمیم می‌گیره کار بعدی چیه (بررسی بیشتر، رفتن سراغ شیء دیگه، پرسیدن اسم، استراحت)،
و یه معلم ساختگی گاهی اسم شیء رو می‌گه یا به پرسیدنش جواب می‌ده. برچسب و اسم دسته‌ها فقط برای ارزیابیه.

بخش الف) اسم یاد می‌گیره؟ ۸ دسته‌ی آشنا، ۸۰۰۰ گام، میانگین بذرها. سه حالت:
         فقط می‌شنوه  معلم گاهی خودش اسم می‌گه؛ Ciel هیچ‌وقت نمی‌پرسه (ask_gain=۰)
         می‌پرسه      مثل بالا، ولی خودش هم اسم می‌پرسه (تصمیم)
         معلم خراب    می‌پرسه، ولی معلم ۳۰٪ اشتباه می‌گه
         سنجه‌ها: «گفتن» = از روی شیء اسمش رو درست بگه؛ «ساکت» = نگفت (حدس نزد)؛ «غلط» = اسم اشتباه گفت؛
                  «فهمیدن» = از روی اسم مفهوم درست رو پیدا کنه؛ «پرسید» = تعداد پرسیدن‌ها.
بخش ب) رفتار تصمیم در طول زندگی (یک بذر): تعداد هر کار در هر ۱۰۰۰ گام. انتظار: پرسیدن اول زیاد و بعد کم
         (اسم‌ها جا می‌افتن)، و رفتن سراغ شیء دیگه وقتی حوصله‌اش سر رفته.
"""
import copy
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg                      # noqa: E402
from experiments.run_stage6 import LEVELS, SEEDS, make           # noqa: E402
from ciel.decision import ASK, EXAMINE, REST, SWITCH             # noqa: E402
from sim.teacher import Teacher                                  # noqa: E402

N_CATS = 8
P_SAY = dict(p_say=0.004)     # معلم کم‌حرفه (تقریباً ۳۲ اسم‌گفتن در ۸۰۰۰ گام)، تا پرسیدن فرق بسازه
MODES = [
    ("فقط می‌شنوه", dict(ask_gain=0.0), dict()),
    ("می‌پرسه",     dict(), dict()),
    ("معلم خراب",   dict(), dict(error_rate=0.3)),
]


def life(agent, world, teacher, cats, n, rng, log=None, log_every=1000):
    """n گام زندگی با تصمیم‌گیری. خروجی: شمارنده‌ی کارها. (در خواب ورودی نادیده گرفته می‌شه.)"""
    c = int(rng.choice(cats))
    moves, window = Counter(), Counter()
    for i in range(1, n + 1):
        x, _ = world.sample(c)
        info = agent.step(x, lambda a, c=c: world.outcome(c, a), word=teacher.spontaneous(c))
        if not info.asleep and info.action >= 0:
            mv = agent.next_move()
            moves[mv.kind] += 1
            window[mv.kind] += 1
            if mv.kind == ASK:
                agent.carry_out(mv, lambda c=c: teacher.answer(c))
            elif mv.kind == REST:
                agent.carry_out(mv)
            elif mv.kind == SWITCH:
                c = int(rng.choice([k for k in cats if k != c] or cats))
        if log is not None and i % log_every == 0:
            log.append((i, dict(window), len(agent.brain.language.vocabulary()), agent.asked, agent.answered))
            window = Counter()
    return moves


def evaluate(agent, world, teacher, cats, n=40):
    """گفتن، ساکت‌بودن، غلط‌گفتن و فهمیدن (٪). فقط ارزیابیه و چیزی تغییر نمی‌ده."""
    probes = {c: [world.sample(c)[0] for _ in range(n)] for c in cats}
    said = wrong = total = 0
    votes = {}
    for c, xs in probes.items():
        for x in xs:
            total += 1
            w = agent.say(x)
            if w is None:
                continue
            said += 1
            wrong += (w != teacher.vocab[c])
            cid = agent.brain.probe(x).concept_id
            votes.setdefault(cid, Counter())[c] += 1
    cmap = {cid: v.most_common(1)[0][0] for cid, v in votes.items()}
    understood = sum(cmap.get(agent.understand(teacher.vocab[c])) == c for c in cats)
    return dict(correct=(said - wrong) / total, silent=(total - said) / total, wrong=wrong / total,
                understand=understood / len(cats))


def run(cfg, level, seed, over, tkw, n=8000):
    c = copy.deepcopy(cfg)
    c.update(over)
    world, ag = make(c, level, seed)
    teacher = Teacher(N_CATS, seed=seed, **dict(P_SAY, **tkw))
    cats = list(range(N_CATS))
    life(ag, world, teacher, cats, n, np.random.default_rng(seed))
    r = evaluate(ag, world, teacher, cats)
    r.update(asked=ag.asked, answered=ag.answered, k=len(ag.brain.concepts))
    return r


def part_a(cfg, seeds=SEEDS):
    print("الف) اسم یاد می‌گیره؟ (۸ دسته، ۸۰۰۰ گام؛ میانگین بذرها)\n")
    print(f"{'سطح':<8}{'حالت':<14}{'گفتن':>7}{'ساکت':>7}{'غلط':>7}{'فهمیدن':>9}{'پرسید':>8}{'مفهوم':>7}")
    for level in LEVELS[:2]:
        for name, over, tkw in MODES:
            rs = [run(cfg, level, s, over, tkw) for s in seeds]
            m = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            print(f"{level[0]:<8}{name:<14}{100 * m['correct']:>6.0f}%{100 * m['silent']:>6.0f}%{100 * m['wrong']:>6.0f}%"
                  f"{100 * m['understand']:>8.0f}%{m['asked']:>8.0f}{m['k']:>7.1f}")
        print()
    print("(گفتن + ساکت + غلط = ۱۰۰٪. ساکت‌بودن بهتر از غلط‌گفتنه: حدس نمی‌زنه.)\n")


def part_b(cfg, seed=SEEDS[0]):
    print("ب) رفتار تصمیم در طول زندگی (سطح آسون، یک بذر): تعداد هر کار در هر ۱۰۰۰ گام\n")
    world, ag = make(cfg, LEVELS[0], seed)
    teacher = Teacher(N_CATS, seed=seed, **P_SAY)
    log = []
    life(ag, world, teacher, list(range(N_CATS)), 8000, np.random.default_rng(seed), log=log)
    print(f"{'گام':>6}{'بررسی':>8}{'شیء دیگه':>10}{'پرسیدن':>8}{'استراحت':>9}{'کلمه‌ی بلد':>12}{'جواب گرفته':>12}")
    for i, w, vocab, asked, answered in log:
        print(f"{i:>6}{w.get(EXAMINE, 0):>8}{w.get(SWITCH, 0):>10}{w.get(ASK, 0):>8}{w.get(REST, 0):>9}{vocab:>12}{answered:>12}")
    print()


def main():
    cfg = load_cfg()
    part_a(cfg)
    part_b(cfg)


if __name__ == "__main__":
    main()
