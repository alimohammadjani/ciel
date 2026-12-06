"""آزمون ذخیره و بارگذاری: بعد از بارگذاری، عامل باید دقیقاً همون ادامه‌ای رو بره که بدون قطع شدن می‌رفت."""
import os

import numpy as np
import pytest

from ciel.persistence import ConfigMismatch, FormatError, load_agent, read_meta, save_agent


def _agent(**cfg_over):
    from experiments.run_stage1 import load_cfg
    from sim.action_world import ActionWorld
    from sim.object_generator import ObjectWorld
    try:
        from ciel.agent import Agent
    except ModuleNotFoundError as err:
        pytest.skip(f"رمزگذار در دسترس نیست: {err}")
    c = load_cfg()
    c.update(energy_base_drain=0.002, **cfg_over)       # زود می‌خوابه، تا خواب هم توی آزمون باشه
    world = ActionWorld(8, c["input_dim"], seed=3)
    ag = Agent(c, world.n_actions, world.out_dim, seed=3)
    ag.pretrain(ObjectWorld(10, c["input_dim"], seed=1).batch(1500)[0])
    return world, ag


def _life(ag, world, n, seed, say=True):
    """n گام زندگی با ورودی قطعی (همیشه با همین seed همون رشته). خروجی: رد رفتار."""
    rng = np.random.default_rng(seed)
    trace = []
    for _ in range(n):
        c = int(rng.integers(8))
        x, _ = world.sample(c)
        info = ag.step(x, lambda a, c=c: world.outcome(c, a), word=f"w{c}" if say and rng.random() < 0.5 else None)
        trace.append((info.asleep, info.action, round(info.surprise, 6), info.concept_id, round(info.energy, 6)))
    return trace


def test_roundtrip_continues_identically(tmp_path):
    world, ag = _agent()
    _life(ag, world, 1200, seed=0)
    assert ag.sleeper.total["sleeps"] >= 1                      # خواب هم اتفاق افتاده
    p = tmp_path / "ciel.npz"
    save_agent(ag, p)
    ag2 = load_agent(p)
    # وضعیت‌های کلیدی برابر
    b1, b2 = ag.brain, ag2.brain
    assert (b1.t, len(b1.concepts), len(b1.episodic), b1.pending) == (b2.t, len(b2.concepts), len(b2.episodic), b2.pending)
    assert ag.awake_steps == ag2.awake_steps and ag.bans == ag2.bans and ag.give_ups == ag2.give_ups
    assert ag.brain.episodic.word.tolist() == ag2.brain.episodic.word.tolist()
    assert {c: dict(v.words) for c, v in b1.concepts.concepts.items()} == {c: dict(v.words) for c, v in b2.concepts.concepts.items()}
    assert ag.wm.tracker.count == ag2.wm.tracker.count
    # ادامه‌ی زندگی: عامل اصلی و بارگذاری‌شده باید دقیقاً یکی بروند (رد رفتار + اسم‌ها)
    w2 = type(world)(8, world.input_dim, seed=3)               # دنیای هم‌حالت: همون بذر و همون وضعیت مولد
    w2.rng.bit_generator.state = world.rng.bit_generator.state
    w2.out_rng.bit_generator.state = world.out_rng.bit_generator.state
    assert _life(ag, world, 600, seed=9) == _life(ag2, w2, 600, seed=9)
    x, _ = world.sample(2)
    assert ag.say(x) == ag2.say(x)


def test_config_mismatch_gives_clear_error(tmp_path):
    world, ag = _agent()
    _life(ag, world, 100, seed=0)
    p = tmp_path / "ciel.npz"
    save_agent(ag, p)
    other = dict(ag.cfg, familiar_threshold=9.9)
    with pytest.raises(ConfigMismatch, match="familiar_threshold"):
        load_agent(p, cfg=other)
    load_agent(p, cfg=ag.cfg)                                    # تنظیمات یکسان: مشکلی نیست
    assert read_meta(p)["format_version"] == 2


def test_save_is_atomic_and_bad_file_is_detected(tmp_path):
    world, ag = _agent()
    _life(ag, world, 100, seed=0)
    p = tmp_path / "sub" / "ciel.npz"
    save_agent(ag, p)
    save_agent(ag, p)                                            # دوباره روی همون فایل
    assert sorted(os.listdir(p.parent)) == ["ciel.npz"]          # فایل موقت جا نمی‌مونه
    bad = tmp_path / "bad.npz"
    bad.write_bytes(open(p, "rb").read()[:200])                  # فایل نصفه
    with pytest.raises(FormatError):
        load_agent(bad)


# ---------------- ذخیره‌ی خودکار ----------------
def test_autosaver_saves_on_wake_and_every_n_steps_and_keeps_extra(tmp_path):
    from ciel.persistence import AutoSaver
    world, ag = _agent()
    p = tmp_path / "auto.npz"
    saver = AutoSaver(p, every_steps=300).attach(ag)
    _life(ag, world, 1500, seed=0)
    assert saver.saves >= 2 and p.exists() and saver.last_error is None
    assert sorted(os.listdir(tmp_path)) == ["auto.npz"]
    ag.extra["life_step"] = 1234
    assert saver.save_now(ag)
    assert load_agent(p).extra == {"life_step": 1234}


def test_autosaver_failure_does_not_crash_the_run(tmp_path):
    from ciel.persistence import AutoSaver
    world, ag = _agent()
    blocker = tmp_path / "file"
    blocker.write_text("x")                                      # «پوشه» در واقع فایله ← نوشتن شکست می‌خوره
    saver = AutoSaver(blocker / "x.npz", every_steps=50).attach(ag)
    _life(ag, world, 200, seed=0)                                # نباید خطا بده
    assert saver.saves == 0 and saver.last_error is not None
# ---------------- نسخه‌ی ۲: حوزه‌ها و موجودیت‌ها ----------------
def test_entities_survive_save_and_load(tmp_path):
    world, ag = _agent()
    _life(ag, world, 800, seed=0)
    p = tmp_path / "ciel.npz"
    save_agent(ag, p)
    ag2 = load_agent(p)
    assert ag2.brain.registry.to_state() == ag.brain.registry.to_state()
    assert ag2.brain.concepts.registry is ag2.brain.registry
    for cid in ag.brain.concepts.concepts:
        assert ag2.brain.registry.entity("objects", cid) == ag.brain.registry.entity("objects", cid) is not None


def test_version1_file_still_loads(tmp_path):
    world, ag = _agent()
    _life(ag, world, 400, seed=0)
    p = tmp_path / "v2.npz"
    save_agent(ag, p)
    with np.load(p, allow_pickle=False) as z:                  # فایل نسخه‌ی ۱ رو شبیه‌سازی کن: بدون domains و entities
        arrays = {k: z[k] for k in z.files}
    import json
    meta = json.loads(str(arrays["meta"]))
    meta["format_version"] = 1
    del meta["domains"], meta["entities"]
    arrays["meta"] = np.array(json.dumps(meta))
    old = tmp_path / "v1.npz"
    with open(old, "wb") as f:
        np.savez_compressed(f, **arrays)
    ag2 = load_agent(old)
    assert set(ag2.brain.concepts.concepts) == set(ag.brain.concepts.concepts)
    assert all(ag2.brain.registry.entity("objects", c) is not None for c in ag2.brain.concepts.concepts)
    _life(ag2, world, 100, seed=1)                             # و بعد از بارگذاری ادامه می‌ده


def test_file_saved_before_new_config_keys_still_loads_with_current_cfg(tmp_path):
    world, ag = _agent()
    _life(ag, world, 100, seed=0)
    p = tmp_path / "ciel.npz"
    save_agent(ag, p)
    load_agent(p, cfg=dict(ag.cfg, some_new_switch=False))        # کلیدی که موقع ذخیره وجود نداشت
    with pytest.raises(ConfigMismatch, match="familiar_threshold"):
        load_agent(p, cfg=dict(ag.cfg, some_new_switch=False, familiar_threshold=9.9))


def test_tree_survives_save_and_load_and_continues_identically(tmp_path):
    world, ag = _agent(tree=True, tree_beam=2, tree_min_concepts=0)
    _life(ag, world, 800, seed=0)
    assert ag.brain.concepts.tree.rebuilds >= 1
    p = tmp_path / "ciel.npz"
    save_agent(ag, p)
    ag2 = load_agent(p)
    assert ag2.brain.concepts.tree.to_state() == ag.brain.concepts.tree.to_state()
    w2 = type(world)(8, world.input_dim, seed=3)
    w2.rng.bit_generator.state = world.rng.bit_generator.state
    w2.out_rng.bit_generator.state = world.out_rng.bit_generator.state
    assert _life(ag, world, 300, seed=9) == _life(ag2, w2, 300, seed=9)