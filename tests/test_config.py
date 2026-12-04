"""آزمون تنظیمات: پروفایل «عکس واقعی» روی پیش‌فرض سوار می‌شه و پیش‌فرض رفتار مراحل ۱ تا ۸ رو نگه می‌داره."""
from experiments.run_stage1 import load_cfg


def test_default_keeps_new_features_off_for_synthetic_stages():
    cfg = load_cfg()
    assert cfg["behavior_fix"] is False and cfg["router"] is False
    assert cfg["split_words"] == "copy" and cfg["mixed_floor"] == "pairs25"
    assert (cfg["input_dim"], cfg["concept_dim"]) == (32, 16)


def test_real_images_profile_overlays_default():
    cfg, base = load_cfg("real_images"), load_cfg()
    assert (cfg["input_dim"], cfg["concept_dim"], cfg["encoder_hidden"]) == (784, 32, 256)
    assert cfg["behavior_fix"] is True and cfg["router"] is True
    assert cfg["split_words"] == "evidence" and cfg["mixed_floor"] == "concept10" and cfg["mixed_guard_ratio"] == 50.0
    for k in ("familiar_threshold", "episodic_capacity", "say_min_conf"):      # چیزی که پروفایل نگفته از پیش‌فرض میاد
        assert cfg[k] == base[k]
    assert base["input_dim"] == 32                                              # پیش‌فرض دست‌نخورده می‌مونه
