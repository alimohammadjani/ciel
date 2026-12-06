"""
بازسازی ساختار مغز (حوزه‌ها، موجودیت‌ها) نباید رفتار رو عوض کنه.
tests/golden_stage1.json قبل از بازسازی با `python -m experiments.make_golden` ساخته شده؛ این آزمون همون
زندگی قطعی رو با کد فعلی اجرا می‌کنه و باید دقیقاً همون رد و همون وضعیت نهایی رو بگیره.
"""
import json
import os

import pytest

from experiments.make_golden import GOLDEN, build_fingerprint


@pytest.fixture(scope="module")
def pair():
    if not os.path.exists(GOLDEN):
        pytest.skip("tests/golden_stage1.json نیست؛ اول: python -m experiments.make_golden")
    with open(GOLDEN, encoding="utf-8") as f:
        golden = json.load(f)
    now = json.loads(json.dumps(build_fingerprint(golden["steps"])))    # همون مسیر JSON برای مقایسه‌ی عادلانه
    return golden, now


def test_trace_is_identical(pair):
    golden, now = pair
    for i, (g, n) in enumerate(zip(golden["trace"], now["trace"])):
        assert g == n, f"اولین تفاوت توی گام {i}: قبل={g} الان={n}"
    assert len(golden["trace"]) == len(now["trace"])


def test_final_state_is_identical(pair):
    golden, now = pair
    for k in golden["final"]:
        assert golden["final"][k] == now["final"][k], f"وضعیت نهایی «{k}» فرق داره"


def test_tree_with_exact_search_is_identical(pair):
    """درخت روشن ولی با پرتوی بی‌نهایت (و بدون حداقل تعداد مفهوم) باید همون رد رو بده: درخت فقط یک فهرست راهنماست."""
    golden, _ = pair
    now = json.loads(json.dumps(build_fingerprint(golden["steps"], dict(tree=True, tree_beam=0, tree_min_concepts=0))))
    for i, (g, n) in enumerate(zip(golden["trace"], now["trace"])):
        assert g == n, f"اولین تفاوت توی گام {i}: قبل={g} الان={n}"
    assert golden["final"] == now["final"]