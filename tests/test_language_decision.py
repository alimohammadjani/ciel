"""آزمون لایه‌ی کلمه و تصمیم (مرحله‌ی ۸). آزمون‌های «Agent» به رمزگذار (torch) نیاز دارن؛ اگه نصب نباشه رد می‌شن."""
import numpy as np

from ciel.decision import ASK, EXAMINE, REST, SWITCH, Decider
from ciel.language import Language
from ciel.memory.concepts import ConceptMemory
from tests.test_energy_emotion_sleep import cfg, _agent


def _lang(n=3, **over):
    cm = ConceptMemory(dim=4)
    ids = [cm.create(np.full(4, float(i) * 5)) for i in range(n)]
    return cm, Language(cm, cfg(**over)), ids


# ---------------- کلمه ----------------
def test_word_links_strengthen_and_say_understand_roundtrip():
    cm, lang, (a, b, _) = _lang()
    assert lang.say(a) is None and lang.understand("سیب") == -1       # هنوز هیچی نمی‌دونه
    for _ in range(4):
        lang.hear(a, "سیب")
        lang.hear(b, "توپ")
    assert lang.say(a) == "سیب" and lang.say(b) == "توپ"
    assert lang.understand("سیب") == a and lang.understand("توپ") == b
    assert lang.vocabulary() == {"سیب": a, "توپ": b}


def test_one_hearing_is_not_enough_to_speak_and_conflict_keeps_silent():
    cm, lang, (a, b, _) = _lang()
    lang.hear(a, "سیب")
    assert lang.say(a) is None                                          # یک بار شنیدن = ۵۰٪ ولی نه بیشتر
    lang.hear(a, "سیب")
    assert lang.say(a) == "سیب"
    for _ in range(3):
        lang.hear(b, "x"); lang.hear(b, "y")                            # دو کلمه‌ی هم‌وزن: مطمئن نیست
    assert lang.say(b) is None


def test_majority_word_wins_over_teacher_mistakes():
    cm, lang, (a, *_) = _lang()
    for w in ["سیب"] * 9 + ["توپ"]:
        lang.hear(a, w)
    assert lang.say(a) == "سیب"


def test_merge_combines_words():
    cm, lang, (a, b, _) = _lang()
    for _ in range(3):
        lang.hear(a, "سیب"); lang.hear(b, "سیب")
    cm.merge(a, b)
    assert cm.concepts[a].words["سیب"] == 6 and lang.understand("سیب") == a


def test_forgetting_removes_stray_wrong_word_but_keeps_repeated_one():
    cm, lang, (a, *_) = _lang()
    lang.hear(a, "اشتباه")
    for _ in range(10):
        lang.hear(a, "سیب")
    for _ in range(60):
        lang.consolidate()
        lang.hear(a, "سیب")             # کلمه‌ی درست مدام تکرار می‌شه
    assert "اشتباه" not in cm.concepts[a].words and lang.say(a) == "سیب"


# ---------------- تصمیم ----------------
FEEL = dict(curiosity=0.5, satisfaction=0.5, frustration=0.0, fatigue=0.0)


def test_ask_only_for_stable_unnamed_concept():
    d = Decider(cfg(), seed=0)
    assert ASK in d.values(0.1, 0.0, 50, True, FEEL)
    assert ASK not in d.values(0.1, 0.0, 3, True, FEEL)                 # مفهوم کم‌نمونه
    assert ASK not in d.values(0.1, 0.0, 50, False, FEEL)               # نیمه‌آشنا
    assert ASK not in d.values(0.1, 0.0, 50, True, FEEL, ask_blocked=True)
    assert d.values(0.1, 0.9, 50, True, FEEL)[ASK] < d.values(0.1, 0.0, 50, True, FEEL)[ASK]   # اسم رو بلده: کمتر
    assert ASK not in Decider(cfg(ask_gain=0.0)).values(0.1, 0.0, 50, True, FEEL)


def test_rest_only_when_tired_and_frustration_pushes_to_switch():
    d = Decider(cfg(), seed=0)
    assert REST not in d.values(0.1, 1.0, 50, True, FEEL)
    assert REST in d.values(0.1, 1.0, 50, True, dict(FEEL, fatigue=0.7))
    calm = d.values(0.1, 1.0, 50, True, FEEL)[SWITCH]
    assert d.values(0.1, 1.0, 50, True, dict(FEEL, frustration=0.6))[SWITCH] > calm
    assert d.values(0.1, 1.0, 50, True, dict(FEEL, satisfaction=0.95, curiosity=0.05))[SWITCH] > calm


def test_learning_progress_keeps_it_on_the_same_object():
    d = Decider(cfg(), seed=1)
    picks = [d.choose(d.values(0.6, 1.0, 50, True, FEEL)).kind for _ in range(200)]
    assert picks.count(EXAMINE) > 0.8 * 200                             # هنوز داره یاد می‌گیره: بررسی ادامه پیدا می‌کنه
    picks = [d.choose(d.values(0.0, 1.0, 50, True, dict(FEEL, satisfaction=0.9, curiosity=0.1))).kind for _ in range(200)]
    assert picks.count(SWITCH) > 0.6 * 200                              # همه‌چیز تسلط‌یافته و حوصله‌اش سر رفته: شیء دیگه


# ---------------- عامل کامل ----------------
def test_agent_learns_name_from_hearing_and_asking():
    world, ag = _agent()
    rng = np.random.default_rng(0)
    for _ in range(300):
        x, _ = world.sample(2)
        ag.step(x, lambda a: world.outcome(2, a), word="سیب")
    x, _ = world.sample(2)
    assert ag.say(x) == "سیب"
    cid = ag.understand("سیب")
    assert cid == ag.brain.probe(x).concept_id
    assert ag.imagine("سیب", 0).shape == (world.out_dim,) and ag.imagine("ناشناخته", 0) is None

    info = ag.step(x, lambda a: world.outcome(2, a))
    move = ag.next_move()
    assert move.kind in (EXAMINE, SWITCH, ASK, REST)
    ag.ask_until = 0
    ag.last_cid = cid
    got = ag.carry_out(type(move)(ASK), lambda: "سیب")
    assert got == "سیب" and ag.asked == 1 and ag.answered == 1
    assert ag.carry_out(type(move)(ASK), lambda: None) is None and ag.ask_until > ag.awake_steps
