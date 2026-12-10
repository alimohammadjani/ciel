"""
پل بین مغز سیل (پایتون) و گودوت.

اجرا (از پوشهٔ اصلی پروژه، یعنی کنار پوشهٔ ciel):
    python -m bridge.bridge_server                 # مغز واقعی
    python -m bridge.bridge_server --fake          # مغز الکی، فقط برای امتحان کردن سمت گودوت

ارتباط: سوکت تی‌سی‌پی روی 127.0.0.1، هر پیام یک خط جیسون (آخرش \\n).

گودوت ← پایتون                                   پایتون ← گودوت
 {"cmd":"hello"}                                  {"event":"hello", ...}
 {"cmd":"collect","batch":[[...],[...]]}          {"event":"collected","n":...}
 {"cmd":"pretrain"}                               {"event":"pretrained","loss":...}
 {"cmd":"step","features":[...],"word":null}      {"event":"act","action":2}      (اگه بیدار بود)
 {"cmd":"outcome","y":[...]}                      {"event":"info", ...}           (نتیجهٔ گام)
 {"cmd":"say","features":[...]}                   {"event":"said","word":"..."|null}
 {"cmd":"teach","word":"سیب"}                    {"event":"taught"}
 {"cmd":"save"}                                   {"event":"saved"}

نکته: وقتی گودوت «step» می‌فرسته، پایتون اول «act» برمی‌گردونه، بعد منتظر «outcome» می‌مونه
و آخرش «info» رو می‌فرسته. اگه سیل خواب باشه، «act» نمی‌آد و مستقیم «info» (با asleep=true) می‌آد.
"""
import argparse
import json
import os
import socket
import sys
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

HOST = "127.0.0.1"
N_ACTIONS = 4        # نگاه کردن، لمس کردن، گاز زدن، تکون دادن (باید با گودوت یکی باشه)
OUT_DIM = 4          # اندازهٔ بردار نتیجه (باید با گودوت یکی باشه)


class ProtocolError(Exception):
    pass


# ---------------------------------------------------------------- مغز الکی (فقط برای امتحان سمت گودوت)
class _FakeInfo:
    def __init__(self, asleep, action=-1, surprise=0.0, mode="novel", cid=-1, energy=1.0):
        self.asleep, self.action, self.surprise, self.mode = asleep, action, surprise, mode
        self.concept_id, self.energy = cid, energy
        self.feelings = np.zeros(5, np.float32)
        self.fell_asleep = self.woke = self.gave_up = False


class FakeAgent:
    """بدون تورچ و بدون یادگیری؛ فقط یه کار تصادفی انتخاب می‌کنه تا ارتباط گودوت امتحان بشه."""
    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.t = 0
        self.pretrained = False

    def pretrain(self, X):
        self.pretrained = True
        return 0.0

    def step(self, raw, outcome_fn, word=None):
        self.t += 1
        a = int(self.rng.integers(N_ACTIONS))
        y = outcome_fn(a)
        return _FakeInfo(False, a, float(np.abs(y).mean()), cid=self.t % 3, energy=max(0.0, 1 - self.t * 0.001))

    def next_move(self):
        class M:
            kind = "switch"
        return M()

    def carry_out(self, move, word_fn=None):
        return None

    def say(self, raw):
        return None


# ---------------------------------------------------------------- ساختن یا بارگذاری مغز واقعی
def build_agent(args):
    from ciel.persistence import load_agent, AutoSaver
    from experiments.run_stage1 import load_cfg
    from ciel.agent import Agent

    if os.path.exists(args.save):
        agent = load_agent(args.save)
        print(f"[پل] سیل از فایل {args.save} بارگذاری شد.")
    else:
        cfg = load_cfg()
        cfg.update(input_dim=args.feature_dim, concept_dim=16, encoder_hidden=64, encoder_epochs=60)
        agent = Agent(cfg, n_actions=N_ACTIONS, out_dim=OUT_DIM, seed=cfg.get("seed", 42))
        print("[پل] سیل تازه ساخته شد (هنوز پیش‌آموزش ندیده).")
    os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
    AutoSaver(args.save, every_steps=args.autosave).attach(agent)
    return agent


def is_pretrained(agent):
    if isinstance(agent, FakeAgent):
        return agent.pretrained
    return bool(agent.brain.encoder.frozen)


# ---------------------------------------------------------------- یک ارتباط با گودوت
class Session:
    def __init__(self, conn, agent, args):
        self.conn, self.agent, self.args = conn, agent, args
        self.rf = conn.makefile("r", encoding="utf-8", newline="\n")
        self.samples = []

    def send(self, obj):
        self.conn.sendall((json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8"))

    def recv(self):
        line = self.rf.readline()
        if not line:
            raise ConnectionError("گودوت قطع شد")
        return json.loads(line)

    # ---- دستورها
    def run(self):
        while True:
            msg = self.recv()
            cmd = msg.get("cmd")
            fn = getattr(self, "cmd_" + str(cmd), None)
            if fn is None:
                self.send({"event": "error", "error": f"دستور ناشناخته: {cmd}"})
                continue
            try:
                fn(msg)
            except ConnectionError:
                raise
            except Exception as e:                      # خطای مغز نباید پل رو بکشه
                traceback.print_exc()
                self.send({"event": "error", "error": str(e)})

    def _features(self, msg):
        x = np.asarray(msg["features"], np.float32)
        if x.shape != (self.args.feature_dim,):
            raise ProtocolError(f"اندازهٔ ویژگی {x.shape} است، باید ({self.args.feature_dim},) باشد")
        if not np.all(np.isfinite(x)):
            raise ProtocolError("ویژگی شامل عدد نامعتبر (نان یا بی‌نهایت) است")
        return x

    def cmd_hello(self, msg):
        self.send({"event": "hello", "n_actions": N_ACTIONS, "out_dim": OUT_DIM,
                   "feature_dim": self.args.feature_dim, "pretrained": is_pretrained(self.agent)})

    def cmd_collect(self, msg):
        for f in msg["batch"]:
            x = np.asarray(f, np.float32)
            if x.shape == (self.args.feature_dim,) and np.all(np.isfinite(x)):
                self.samples.append(x)
        self.send({"event": "collected", "n": len(self.samples)})

    def cmd_pretrain(self, msg):
        if is_pretrained(self.agent):
            self.send({"event": "pretrained", "loss": None, "note": "از قبل پیش‌آموزش دیده"})
            return
        if len(self.samples) < 200:
            raise ProtocolError(f"نمونه کمه ({len(self.samples)}). حداقل ۲۰۰ تا بفرست.")
        X = np.stack(self.samples)
        loss = self.agent.pretrain(X)
        self.send({"event": "pretrained", "loss": float(loss)})

    def cmd_step(self, msg):
        if not is_pretrained(self.agent):
            raise ProtocolError("سیل هنوز پیش‌آموزش ندیده؛ اول collect و pretrain")
        raw = self._features(msg)

        def outcome_fn(a):
            self.send({"event": "act", "action": int(a)})
            m = self.recv()
            if m.get("cmd") != "outcome":
                raise ProtocolError(f"منتظر outcome بودم، رسید: {m.get('cmd')}")
            y = np.asarray(m["y"], np.float32)
            if y.shape != (OUT_DIM,) or not np.all(np.isfinite(y)):
                raise ProtocolError(f"بردار نتیجه باید {OUT_DIM} عدد معتبر باشه")
            return y

        info = self.agent.step(raw, outcome_fn, word=msg.get("word"))
        out = {"event": "info", "asleep": bool(info.asleep), "action": int(info.action),
               "surprise": float(info.surprise), "mode": info.mode, "concept_id": int(info.concept_id),
               "energy": float(info.energy), "fell_asleep": bool(info.fell_asleep),
               "woke": bool(info.woke), "gave_up": bool(info.gave_up),
               "feelings": [float(v) for v in info.feelings]}
        if not info.asleep:
            mv = self.agent.next_move()
            if mv.kind == "rest":
                self.agent.carry_out(mv)
            out["move"] = mv.kind          # examine / switch / ask / rest
        self.send(out)

    def cmd_say(self, msg):
        self.send({"event": "said", "word": self.agent.say(self._features(msg))})

    def cmd_teach(self, msg):
        if not isinstance(self.agent, FakeAgent):
            self.agent.carry_out(type("M", (), {"kind": "ask"})(), word_fn=lambda: msg["word"])
        self.send({"event": "taught"})

    def cmd_save(self, msg):
        if not isinstance(self.agent, FakeAgent):
            self.agent.autosaver.save_now(self.agent)
        self.send({"event": "saved"})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=9001)
    p.add_argument("--feature-dim", type=int, default=12, help="باید با گودوت یکی باشه")
    p.add_argument("--save", default="saves/ciel_godot.npz")
    p.add_argument("--autosave", type=int, default=2000, help="هر چند گام یک بار ذخیره")
    p.add_argument("--fake", action="store_true", help="مغز الکی برای امتحان ارتباط")
    p.add_argument("--once", action="store_true", help="بعد از یک ارتباط بسته بشه (برای آزمون)")
    args = p.parse_args(argv)

    agent = FakeAgent() if args.fake else build_agent(args)
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, args.port))
    srv.listen(1)
    print(f"[پل] منتظر گودوت روی {HOST}:{args.port} ...")
    while True:
        conn, _ = srv.accept()
        print("[پل] گودوت وصل شد.")
        try:
            Session(conn, agent, args).run()
        except ConnectionError as e:
            print(f"[پل] ارتباط بسته شد: {e}")
        finally:
            conn.close()
            if not args.fake and getattr(agent, "autosaver", None):
                agent.autosaver.save_now(agent)       # موقع بسته شدن گودوت هم ذخیره کن
        if args.once:
            break


if __name__ == "__main__":
    main()
