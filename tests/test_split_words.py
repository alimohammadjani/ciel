"""آزمون پخش اسم‌ها موقع تقسیم مفهوم (مرحله‌ی ۱۰). نیاز به پایتورچ برای ساختن Brain."""
from collections import Counter

import numpy as np
import pytest

from tests.test_multiway import _brain, NA


def _setup(mode, seed=11, C=5, tagged=8):
    rng = np.random.default_rng(seed)
    b, cid, y = _brain(rng, C=C)
    from ciel.language import Language
    b.cfg["split_words"] = mode
    b.language = Language(b.concepts, b.cfg)
    # اسم‌های مفهوم درهم: هر دسته اسم خودش رو چند بار شنیده؛ چند رویداد هم اسمشون روشون ثبت شده (بقیه‌ی رویدادها فراموش شدن)
    parent = b.concepts.concepts[cid]
    parent.words = {f"w{c}": 12.0 for c in range(C)}
    for c in range(C):
        for i in np.flatnonzero(y == c)[:tagged]:
            b.episodic.word[i] = f"w{c}"
    return rng, b, cid, y


def _pieces(b, y):
    ep = b.episodic
    out = {}
    for nid in b.concepts.concepts:
        mem = np.flatnonzero(ep.used & (ep.concept == nid))
        if len(mem):
            out[nid] = Counter(y[mem].tolist()).most_common(1)[0][0]
    return out


def test_copy_mode_gives_every_piece_the_same_names():
    rng, b, cid, y = _setup("copy")
    b.split_concepts(rng)
    ws = [dict(c.words) for c in b.concepts.concepts.values()]
    assert len(ws) >= 4 and all(w == ws[0] for w in ws)


def test_evidence_mode_sends_names_to_the_piece_with_evidence():
    rng, b, cid, y = _setup("evidence")
    b.split_concepts(rng)
    owner = _pieces(b, y)
    assert len(owner) >= 4
    spoke = right = 0
    for nid, cls in owner.items():
        word = b.language.say(nid)
        if word is not None:
            spoke += 1
            right += word == f"w{cls}"
    assert spoke >= 3 and right == spoke        # حرف می‌زنن و هیچ‌کدوم غلط نمی‌گن


def test_evidence_mode_without_evidence_stays_quiet():
    rng, b, cid, y = _setup("evidence", tagged=0)      # هیچ رویدادی اسمش یادش نیست
    b.split_concepts(rng)
    assert all(b.language.say(nid) is None for nid in b.concepts.concepts)
