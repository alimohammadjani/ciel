# صحنهٔ اصلی دنیای سیل. روی یک گره Node3D بذارش (ریشهٔ world.tscn).
# بعد از گرفتن ویژگی‌ها، مغز تصمیم می‌گیره چه کاری (نگاه، لمس، گاز، تکون) روی شیء بکنه.
extends Node3D

@export var ciel_scene: PackedScene              # ciel.tscn رو اینجا بکش
@export var collect_count: int = 1500            # چند شیء برای پیش‌آموزش جمع بشه
@export var object_spot := Vector3(0.0, 1.0, 1.0)  # جای شیء جلوی سیل (نسبت به دنیا)
@export var step_pause := 0.25                   # مکث بین گام‌ها (ثانیه)
@export var port: int = 9001

var _rng := RandomNumberGenerator.new()
var _ciel: Node3D
var _obj: WorldObject
var _label: Label
var _step_count := 0

const ACTION_NAMES := ["نگاه کردن", "لمس کردن", "گاز زدن", "تکون دادن"]


func _ready() -> void:
	_rng.randomize()
	_build_scene()
	_run()


func _build_scene() -> void:
	# زمین
	var floor_body := StaticBody3D.new()
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(50, 1, 50)
	col.shape = box
	floor_body.add_child(col)
	floor_body.position = Vector3(0, -0.5, 0)
	var fm := MeshInstance3D.new()
	var pm := PlaneMesh.new()
	pm.size = Vector2(50, 50)
	fm.mesh = pm
	fm.position = Vector3(0, 0.5, 0)
	var fmat := StandardMaterial3D.new()
	fmat.albedo_color = Color(0.25, 0.27, 0.3)
	fm.material_override = fmat
	floor_body.add_child(fm)
	add_child(floor_body)
	# نور
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-50, 30, 0)
	add_child(sun)
	# دوربین
	var cam := Camera3D.new()
	cam.position = Vector3(2.5, 1.7, 3.5)
	add_child(cam)
	cam.look_at(Vector3(0, 1.0, 0.3))
	# سیل
	if ciel_scene:
		_ciel = ciel_scene.instantiate()
		add_child(_ciel)
	# نوشتهٔ وضعیت
	var layer := CanvasLayer.new()
	_label = Label.new()
	_label.position = Vector2(16, 12)
	layer.add_child(_label)
	add_child(layer)


func _say(t: String) -> void:
	_label.text = t


func _spawn_object(kind_name: String) -> void:
	if _obj:
		_obj.queue_free()
	_obj = WorldObject.new()
	add_child(_obj)
	_obj.position = object_spot
	_obj.setup(kind_name, _rng.randi())


func _run() -> void:
	_say("در حال وصل شدن به مغز...")
	CielLink.connect_to_brain("127.0.0.1", port)
	await CielLink.connected_ok

	var hello: Dictionary = await CielLink.ask({"cmd": "hello"})
	if int(hello.get("feature_dim", -1)) != WorldObject.FEATURE_DIM:
		_say("اندازهٔ ویژگی با مغز نمی‌خونه! مغز: %s" % str(hello.get("feature_dim")))
		return

	if not hello.get("pretrained", false):
		await _collect_and_pretrain()

	# حلقهٔ زندگی
	while true:
		_spawn_object(WorldObject.random_kind(_rng))
		await _see_and_act()
		await get_tree().create_timer(step_pause).timeout


func _collect_and_pretrain() -> void:
	_say("جمع کردن نمونه برای پیش‌آموزش...")
	var batch := []
	for i in collect_count:
		var o := WorldObject.new()
		o.setup(WorldObject.random_kind(_rng), _rng.randi())
		batch.append(o.features())
		o.free()
		if batch.size() >= 250:
			await CielLink.ask({"cmd": "collect", "batch": batch})
			batch = []
	if batch.size() > 0:
		await CielLink.ask({"cmd": "collect", "batch": batch})
	_say("سیل داره چشم‌هاش رو آموزش می‌ده (چند ثانیه)...")
	var r: Dictionary = await CielLink.ask({"cmd": "pretrain"})
	if r.get("event") == "error":
		_say("خطا: %s" % r.get("error"))
		await get_tree().create_timer(5.0).timeout


# یک «دیدن و کار کردن»: ویژگی می‌فرسته؛ اگه مغز کاری خواست، انجامش می‌ده و نتیجه رو برمی‌گردونه.
func _see_and_act() -> void:
	CielLink.send({"cmd": "step", "features": _obj.features(), "word": null})
	var m: Dictionary = await CielLink.message
	if m.get("event") == "act":
		var a := int(m["action"])
		_say("گام %d — کار: %s" % [_step_count, ACTION_NAMES[a]])
		await _perform(a)
		CielLink.send({"cmd": "outcome", "y": _obj.outcome(a)})
		m = await CielLink.message
	if m.get("event") == "error":
		_say("خطای مغز: %s" % m.get("error"))
		return
	_step_count += 1
	if m.get("asleep", false):
		_say("گام %d — سیل خوابه" % _step_count)
	else:
		_say("گام %d — مفهوم %s | حالت %s | تعجب %.2f | انرژی %.2f | بعدی: %s" % [
			_step_count, str(m.get("concept_id")), str(m.get("mode")),
			float(m.get("surprise", 0.0)), float(m.get("energy", 1.0)), str(m.get("move", ""))])


# اجرای کار توی دنیا. فعلاً فقط یک حرکت ساده روی شیء؛ بعداً با دست و انیمیشن مدل جایگزین می‌شه.
func _perform(action: int) -> void:
	var tw := create_tween()
	match action:
		0:
			tw.tween_property(_obj, "rotation:y", TAU, 0.6)
		1:
			tw.tween_property(_obj, "position:y", object_spot.y + 0.03, 0.15)
			tw.tween_property(_obj, "position:y", object_spot.y, 0.15)
		2:
			tw.tween_property(_obj, "scale", Vector3.ONE * 0.9, 0.2)
			tw.tween_property(_obj, "scale", Vector3.ONE, 0.2)
		3:
			for i in 4:
				tw.tween_property(_obj, "position:x", object_spot.x + 0.05, 0.07)
				tw.tween_property(_obj, "position:x", object_spot.x - 0.05, 0.07)
			tw.tween_property(_obj, "position:x", object_spot.x, 0.05)
	await tw.finished


func _notification(what: int) -> void:
	if what == NOTIFICATION_WM_CLOSE_REQUEST:
		CielLink.send({"cmd": "save"})
