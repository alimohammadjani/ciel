"""
اثر انگشت رفتار مغز (مرحله‌ی ۱ از ساختار حوزه‌ها).

قبل از دست‌زدن به ساختار مغز، یک «زندگی کوتاه و قطعی» رو اجرا می‌کنه و رفتارش رو ذخیره می‌کنه
(tests/golden_stage1.json). tests/test_equivalence.py همین زندگی رو با کد جدید اجرا می‌کنه و باید
دقیقاً همون نتیجه رو بگیره. داده‌ی ساختگی استفاده می‌شه، پس به دیتای عکس واقعی نیاز نداره.

اجرا (یک بار، قبل از هر تغییر توی کد):
    python -m experiments.make_golden
"""
import json
import os
from unittest import mock

import numpy as np

from experiments.run_stage1 import load_cfg
from sim.action_world import ActionWorld
from sim.object_generator import ObjectWorld

GOLDEN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "golden_stage1.json")
STEPS = 3000


def _r(x, n=6):
    return round(float(x), n)


def build_fingerprint(steps=STEPS, cfg_over=None):
    """زندگی قطعی کوتاه (فقط CPU) و اثر انگشت رفتار. فقط از اجزای عمومی مغز می‌خونه."""
    with mock.patch("torch.cuda.is_available", return_value=False):
        from ciel.agent import Agent
        cfg = load_cfg("real_images")
        cfg.update(encoder_epochs=6, energy_base_drain=0.002)
        cfg.update(cfg_over or {})
        world = ActionWorld(6, cfg["input_dim"], seed=3, twin_gap=0.3)
        ag = Agent(cfg, world.n_actions, world.out_dim, seed=3)
        ag.pretrain(ObjectWorld(6, cfg["input_dim"], seed=1).batch(1200)[0])
        rng = np.random.default_rng(0)
        trace = []
        for _ in range(steps):
            c = int(rng.integers(6))
            x, _ = world.sample(c)
            word = f"w{c}" if rng.random() < 0.5 else None
            info = ag.step(x, lambda a, c=c: world.outcome(c, a), word=word)
            trace.append([bool(info.asleep), int(info.action), _r(info.surprise), int(info.concept_id),
                          str(info.mode), _r(info.energy)])
        b, wm = ag.brain, ag.wm
        cm = b.concepts
        final = dict(
            t=b.t, n_episodes=len(b.episodic), fill=_r(b.episodic.fill()), pending=len(b.pending),
            counters=dict(splits=b.splits, pruned=b.pruned, multiway=b.multiway, fixed=b.fixed,
                          adopted=b.adopted, routed=b.routed),
            mixed=sorted(int(x) for x in b.mixed),
            concepts=[[int(cid), int(c.n), _r(c.ssq), sorted([str(w), _r(v)] for w, v in c.words.items())]
                      for cid, c in sorted(cm.concepts.items())],
            router=None if b.router is None else dict(ids=[int(i) for i in b.router.ids], n_train=int(b.router.n_train),
                                                      val_acc=_r(b.router.val_acc)),
            sleeper={k: int(v) for k, v in ag.sleeper.total.items()},
            awake_steps=ag.awake_steps, energy=_r(ag.energy.level),
            emotion=[_r(v) for v in ag.emotion.v],
            bans=sorted([int(c), int(a), int(u)] for (c, a), u in ag.bans.items()),
            give_ups=sorted([int(c), int(a), int(n)] for (c, a), n in ag.give_ups.items()),
            tracker=sorted([int(k[0]), int(k[1]), int(v)] for k, v in wm.tracker.count.items()),
            wm_checksum=_r(sum(float(np.abs(v).sum()) for v in wm.p.values()), 4),
            say=[ag.say(world.sample(c)[0]) for c in range(6)],
        )
    return dict(steps=steps, trace=trace, final=final)


def main():
    fp = build_fingerprint()
    os.makedirs(os.path.dirname(GOLDEN), exist_ok=True)
    with open(GOLDEN, "w", encoding="utf-8") as f:
        json.dump(fp, f, ensure_ascii=False)
    fc = fp["final"]
    print(f"ذخیره شد: {GOLDEN}")
    print(f"  گام {fc['t']} | مفهوم {len(fc['concepts'])} | خواب {fc['sleeper']['sleeps']} | "
          f"تقسیم {fc['counters']['splits']} | تصحیح {fc['counters']['fixed']} | "
          f"مسیریاب {'دارد' if fc['router'] else 'ندارد'} ({fc['counters']['routed']})")


if __name__ == "__main__":
    main()