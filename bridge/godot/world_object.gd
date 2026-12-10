# یک شیء توی دنیای سیل (سیب، سنگ، توپ، ...). بدون فیزیک؛ فقط شکل ظاهری و «نتیجهٔ کارها».
# سیل هیچ‌وقت اسم نوع شیء رو نمی‌بینه؛ فقط بردار ویژگی (features) رو می‌گیره.
extends Node3D
class_name WorldObject

const FEATURE_DIM := 12
const OUT_DIM := 4
# کارها: 0 نگاه کردن، 1 لمس کردن، 2 گاز زدن، 3 تکون دادن

# رنگ، اندازه (متر)، جرم (کیلوگرم)، گردی، ناهمواری، براقی، شکل،
# و نتیجهٔ هر کار: نگاه=[براقی، اندازه، رنگ‌روشنی، 0]  لمس=[سفتی، دما، زبری، 0]
# گاز=[شیرینی، تلخی، ترد بودن، درد]  تکون=[صدا، سنگینی، تو خالی بودن، 0]
const KINDS := {
	"apple":  {"color": Color(0.8, 0.1, 0.1), "size": Vector3(0.08, 0.08, 0.08), "mass": 0.18, "round": 0.9, "bump": 0.1, "shine": 0.7, "shape": "sphere",
		"out": {0: [0.7, 0.3, 0.4, 0.0], 1: [0.6, 0.3, 0.1, 0.0], 2: [0.8, 0.1, 0.9, 0.0], 3: [0.1, 0.2, 0.0, 0.0]}},
	"lemon":  {"color": Color(0.95, 0.9, 0.2), "size": Vector3(0.07, 0.06, 0.06), "mass": 0.12, "round": 0.7, "bump": 0.3, "shine": 0.5, "shape": "sphere",
		"out": {0: [0.5, 0.25, 0.8, 0.0], 1: [0.5, 0.3, 0.3, 0.0], 2: [0.0, 0.9, 0.5, 0.2], 3: [0.1, 0.15, 0.0, 0.0]}},
	"rock":   {"color": Color(0.4, 0.4, 0.42), "size": Vector3(0.15, 0.1, 0.12), "mass": 1.5, "round": 0.4, "bump": 0.8, "shine": 0.1, "shape": "box",
		"out": {0: [0.1, 0.4, 0.3, 0.0], 1: [1.0, 0.2, 0.8, 0.0], 2: [0.0, 0.0, 0.0, 1.0], 3: [0.0, 0.9, 0.0, 0.0]}},
	"ball":   {"color": Color(0.1, 0.3, 0.9), "size": Vector3(0.2, 0.2, 0.2), "mass": 0.4, "round": 1.0, "bump": 0.0, "shine": 0.4, "shape": "sphere",
		"out": {0: [0.4, 0.6, 0.3, 0.0], 1: [0.3, 0.3, 0.1, 0.0], 2: [0.0, 0.3, 0.1, 0.3], 3: [0.4, 0.4, 0.9, 0.0]}},
	"wood":   {"color": Color(0.6, 0.4, 0.2), "size": Vector3(0.12, 0.12, 0.12), "mass": 0.5, "round": 0.1, "bump": 0.4, "shine": 0.2, "shape": "box",
		"out": {0: [0.2, 0.4, 0.4, 0.0], 1: [0.8, 0.3, 0.6, 0.0], 2: [0.1, 0.4, 0.2, 0.4], 3: [0.3, 0.5, 0.1, 0.0]}},
	"bottle": {"color": Color(0.3, 0.8, 0.6), "size": Vector3(0.07, 0.25, 0.07), "mass": 0.3, "round": 0.8, "bump": 0.0, "shine": 0.95, "shape": "capsule",
		"out": {0: [0.95, 0.5, 0.5, 0.0], 1: [0.9, 0.1, 0.0, 0.0], 2: [0.0, 0.1, 0.0, 0.8], 3: [0.7, 0.4, 0.9, 0.0]}},
	"pumpkin": {"color": Color(0.95, 0.5, 0.1), "size": Vector3(0.3, 0.25, 0.3), "mass": 3.0, "round": 0.6, "bump": 0.5, "shine": 0.3, "shape": "sphere",
		"out": {0: [0.3, 0.8, 0.6, 0.0], 1: [0.7, 0.3, 0.5, 0.0], 2: [0.3, 0.3, 0.3, 0.4], 3: [0.2, 0.9, 0.7, 0.0]}},
	"sponge": {"color": Color(0.95, 0.85, 0.3), "size": Vector3(0.1, 0.04, 0.07), "mass": 0.02, "round": 0.1, "bump": 0.6, "shine": 0.05, "shape": "box",
		"out": {0: [0.05, 0.2, 0.8, 0.0], 1: [0.05, 0.3, 0.7, 0.0], 2: [0.0, 0.3, 0.0, 0.1], 3: [0.0, 0.05, 0.1, 0.0]}},
}

var kind: String = ""
var _rng := RandomNumberGenerator.new()
var _color := Color.WHITE
var _size := Vector3.ONE * 0.1
var _mass := 1.0
var _round := 0.0
var _bump := 0.0
var _shine := 0.0


static func random_kind(rng: RandomNumberGenerator) -> String:
	var names := KINDS.keys()
	return names[rng.randi() % names.size()]


func setup(kind_name: String, seed_value: int) -> void:
	kind = kind_name
	_rng.seed = seed_value
	var k: Dictionary = KINDS[kind]
	# هر شیء یک نسخهٔ کمی متفاوت از نوعشه (مثل سیب‌های واقعی)
	var j := func(v: float, rel: float) -> float: return v * (1.0 + _rng.randf_range(-rel, rel))
	var c: Color = k["color"]
	_color = Color(clampf(c.r + _rng.randf_range(-0.08, 0.08), 0, 1),
			clampf(c.g + _rng.randf_range(-0.08, 0.08), 0, 1),
			clampf(c.b + _rng.randf_range(-0.08, 0.08), 0, 1))
	var s: Vector3 = k["size"]
	var f: float = j.call(1.0, 0.15)
	_size = s * f
	_mass = j.call(float(k["mass"]), 0.2)
	_round = clampf(j.call(float(k["round"]), 0.1), 0, 1)
	_bump = clampf(j.call(float(k["bump"]), 0.2), 0, 1)
	_shine = clampf(j.call(float(k["shine"]), 0.15), 0, 1)
	_build_mesh(String(k["shape"]))


func _build_mesh(shape: String) -> void:
	for ch in get_children():
		ch.queue_free()
	var mi := MeshInstance3D.new()
	var mesh: Mesh
	match shape:
		"sphere":
			var m := SphereMesh.new()
			m.radius = 0.5
			m.height = 1.0
			mesh = m
		"capsule":
			var m := CapsuleMesh.new()
			m.radius = 0.5
			m.height = 2.2
			mesh = m
		_:
			var m := BoxMesh.new()
			m.size = Vector3.ONE
			mesh = m
	mi.mesh = mesh
	mi.scale = _size
	var mat := StandardMaterial3D.new()
	mat.albedo_color = _color
	mat.roughness = 1.0 - _shine
	mi.material_override = mat
	add_child(mi)


# بردار ویژگی (۱۲ عدد): چیزی که «چشم و دست» سیل می‌بینه. هیچ برچسب نوعی توش نیست.
func features() -> Array:
	var vol := _size.x * _size.y * _size.z
	return [
		_color.r, _color.g, _color.b,
		_size.x * 5.0, _size.y * 5.0, _size.z * 5.0,
		clampf(log(_mass * 10.0 + 1.0) / 3.0, 0.0, 1.5),
		_round, _bump, _shine,
		clampf(_size.y / maxf(_size.x, 0.001) / 3.0, 0.0, 1.5),
		clampf(vol * 100.0, 0.0, 2.0),
	]


# نتیجهٔ انجام یک کار روی این شیء (با کمی نویز).
func outcome(action: int) -> Array:
	var base: Array = KINDS[kind]["out"][action]
	var y := []
	for v in base:
		y.append(float(v) + _rng.randfn(0.0, 0.05))
	return y
