"""آزمون ثبت‌کننده‌ی شناسه‌ی موجودیت (ciel/entities.py)."""
import json

from ciel.entities import EntityRegistry


def test_split_biggest_piece_keeps_the_entity():
    r = EntityRegistry()
    e = r.new("obj", 1)
    out = r.split("obj", 1, {5: 30, 6: 70, 7: 10})
    assert out[6] == e and r.entity("obj", 6) == e          # تکه‌ی بزرگ‌تر شناسه رو نگه می‌داره
    assert len({out[5], out[6], out[7]}) == 3               # بقیه شناسه‌ی تازه می‌گیرن
    assert r.origin(out[5]) == e and r.origin(out[7]) == e  # و ثبت می‌شه از کجا اومدن
    assert r.entity("obj", 1) is None                       # مفهوم پدر دیگه نیست


def test_split_tie_goes_to_smaller_concept_id():
    r = EntityRegistry()
    e = r.new("obj", 1)
    out = r.split("obj", 1, {9: 50, 4: 50})
    assert out[4] == e


def test_merge_makes_alias_and_old_links_still_resolve():
    r = EntityRegistry()
    a, b = r.new("obj", 1), r.new("obj", 2)
    r.merge("obj", 1, 2)
    assert r.entity("obj", 1) == a and r.entity("obj", 2) is None
    assert r.resolve(b) == a                                # لینک قدیمی به شناسه‌ی b هنوز درسته
    c = r.new("obj", 3)
    r.merge("obj", 3, 1)                                    # زنجیره‌ی ادغام
    assert r.resolve(a) == c and r.resolve(b) == c


def test_rename_keeps_entity_and_delete_never_reuses_ids():
    r = EntityRegistry()
    e = r.new("obj", 1)
    r.rename("obj", 1, 40)
    assert r.entity("obj", 40) == e and r.entity("obj", 1) is None
    r.delete("obj", 40)
    assert r.entity("obj", 40) is None
    assert r.new("obj", 2) != e                             # شناسه‌ی پاک‌شده دوباره استفاده نمی‌شه


def test_domains_are_separate_and_concepts_of_lists_all_views():
    r = EntityRegistry()
    e = r.new("obj", 1)
    r._of[("digits", 7)] = e                                # دو نمای یک موجودیت (آینده: پل بین حوزه‌ها)
    assert r.concepts_of(e) == [("digits", 7), ("obj", 1)]
    assert r.entity("obj", 7) is None                       # شماره‌ی ۷ توی حوزه‌ی دیگه چیز دیگه‌ست


def test_state_roundtrip_through_json():
    r = EntityRegistry()
    a, b = r.new("obj", 1), r.new("obj", 2)
    r.split("obj", 1, {5: 10, 6: 20})
    r.merge("obj", 2, 6)
    r2 = EntityRegistry.from_state(json.loads(json.dumps(r.to_state())))
    assert r2.to_state() == r.to_state()
    assert r2.resolve(a) == r.resolve(a) and r2.entity("obj", 2) == r.entity("obj", 2)
    assert r2.new("obj", 99) == r.new("obj", 99)            # شمارنده هم ادامه پیدا می‌کنه
