"""آزمون مدل دنیا (بدون نیاز به پایتورچ)."""
import numpy as np

from ciel.world_model import WorldModel, LearningTracker
from sim.action_world import ActionWorld, NOISE_ACTION


def test_model_learns_deterministic_outcomes():
    rng = np.random.default_rng(0)
    protos = rng.normal(0, 2, (3, 8))
    table = rng.normal(0, 1, (3, 3, 2))          # دسته × کار × نتیجه
    wm = WorldModel(8, 3, 2, seed=0)
    errs = []
    for _ in range(3000):
        c, a = int(rng.integers(3)), int(rng.integers(3))
        z = protos[c] + rng.normal(0, 0.2, 8)
        errs.append(wm.observe(z, a, table[c, a] + rng.normal(0, 0.05, 2)))
    assert np.mean(errs[-300:]) < 0.25 * np.mean(errs[:100])


def test_noise_action_never_gets_predictable():
    w = ActionWorld(4, 8, seed=1)
    ys = np.stack([w.outcome(0, NOISE_ACTION) for _ in range(500)])
    assert abs(ys.mean()) < 0.2 and 0.8 < ys.std() < 1.2


def test_progress_positive_when_error_falls_zero_for_flat_noise():
    tr_a, tr_b = LearningTracker(), LearningTracker()
    rng = np.random.default_rng(0)
    for i in range(200):
        tr_a.update("a", 1.0 * np.exp(-i / 30) + 0.05)
        tr_b.update("b", 1.0 + rng.normal(0, 0.05))
    # a در میانه‌ی یادگیریه؛ b نویز خالصه
    tr_a2 = LearningTracker()
    for i in range(60):
        tr_a2.update("a", 1.0 * np.exp(-i / 30) + 0.05)
    assert tr_a2.progress("a") > 0.05
    assert abs(tr_b.progress("b")) < 0.1


def test_curiosity_avoids_noise_but_surprise_greed_does_not():
    """
    کارهای ۰ تا ۲ با سرعت‌های متفاوت یاد گرفته می‌شن (خطا کم می‌شه)، کار ۳ نویز خالصه.
    انتظار: کنجکاوی (پیشرفت) نویز رو کنار می‌ذاره و وقت رو سمت کار کندآموز می‌بره؛
    «تعجب‌محور» توی نویز گیر می‌کنه؛ تصادفی بینابینه.
    """
    from ciel.drives import CuriosityDrive
    taus = [15, 60, 250]

    def run(mode, seed, steps=1500):
        tr = LearningTracker()
        drive = CuriosityDrive(4, tr, mode=mode, seed=seed)
        rng = np.random.default_rng(seed + 1)
        n = np.zeros(3)
        noise = 0
        for _ in range(steps):
            a = drive.choose(0)
            if a == 3:
                err = rng.chisquare(4) / 4          # خطای نویز خالص
                noise += 1
            else:
                n[a] += 1
                err = np.exp(-n[a] / taus[a]) + 0.01
            tr.update((0, a), err)
        final = np.mean([np.exp(-n[a] / taus[a]) + 0.01 for a in range(3)])
        return noise / steps, final

    res = {m: np.mean([run(m, s) for s in range(6)], axis=0) for m in ("progress", "surprise", "random")}
    assert res["progress"][0] < res["random"][0]      # از نویز بیشتر از تصادفی دوری می‌کنه
    assert res["progress"][0] < 0.2
    assert res["surprise"][0] > 0.5                   # تعجب‌محور تو نویز گیر می‌کنه
    assert res["progress"][1] < res["surprise"][1]    # و یادگیری کنجکاوی از تعجب‌محور بهتره