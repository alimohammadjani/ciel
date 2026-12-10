# اتصال گودوت به مغز سیل (پایتون) با سوکت تی‌سی‌پی.
# این فایل رو در «پروژه ← تنظیمات پروژه ← خودکار بارگذاری» با اسم CielLink اضافه کن.
extends Node

signal connected_ok
signal message(data: Dictionary)

var _tcp := StreamPeerTCP.new()
var _buf := ""
var is_connected_to_brain := false
var _was_connected := false


func connect_to_brain(host: String = "127.0.0.1", port: int = 9001) -> void:
	_tcp = StreamPeerTCP.new()
	_buf = ""
	_was_connected = false
	var err := _tcp.connect_to_host(host, port)
	if err != OK:
		push_error("اتصال به مغز شروع نشد: %d" % err)


func _process(_delta: float) -> void:
	_tcp.poll()
	var st := _tcp.get_status()
	if st == StreamPeerTCP.STATUS_CONNECTED:
		if not _was_connected:
			_was_connected = true
			is_connected_to_brain = true
			connected_ok.emit()
		var n := _tcp.get_available_bytes()
		if n > 0:
			_buf += _tcp.get_utf8_string(n)
			_extract_lines()
	elif _was_connected:
		_was_connected = false
		is_connected_to_brain = false
		push_warning("ارتباط با مغز قطع شد.")


func _extract_lines() -> void:
	while true:
		var i := _buf.find("\n")
		if i < 0:
			return
		var line := _buf.substr(0, i)
		_buf = _buf.substr(i + 1)
		var parsed = JSON.parse_string(line)
		if parsed is Dictionary:
			message.emit(parsed)


func send(d: Dictionary) -> void:
	if not is_connected_to_brain:
		return
	_tcp.put_data((JSON.stringify(d) + "\n").to_utf8_buffer())


# می‌فرسته و منتظر اولین پیام برگشتی می‌مونه (برای دستورهایی که یک جواب دارن).
func ask(d: Dictionary) -> Dictionary:
	send(d)
	return await message
