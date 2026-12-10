"""گودوت ساختگی (فقط پایتون) برای امتحان پروتکل، بدون باز کردن گودوت."""
import json, socket, sys
import numpy as np

port = int(sys.argv[1]) if len(sys.argv) > 1 else 9001
s = socket.create_connection(("127.0.0.1", port))
rf = s.makefile("r", encoding="utf-8")
def send(o): s.sendall((json.dumps(o) + "\n").encode())
def recv(): return json.loads(rf.readline())

rng = np.random.default_rng(1)
send({"cmd": "hello"}); print(recv())
send({"cmd": "collect", "batch": rng.normal(size=(300, 12)).tolist()}); print(recv())
send({"cmd": "pretrain"}); print(recv())
for i in range(3):
    send({"cmd": "step", "features": rng.normal(size=12).tolist(), "word": None})
    m = recv()
    while m["event"] == "act":
        send({"cmd": "outcome", "y": rng.normal(size=4).tolist()})
        m = recv()
    print(m["event"], m["asleep"], m["action"], m.get("move"))
send({"cmd": "step", "features": [1.0] * 5}); print(recv())          # ویژگی با اندازهٔ غلط
send({"cmd": "bogus"}); print(recv())
send({"cmd": "save"}); print(recv())
s.close()
