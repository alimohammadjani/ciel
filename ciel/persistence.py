"""
ذخیره و بارگذاری سیل (مرحله‌ی ۱۱).

    from ciel.persistence import save_agent, load_agent
    save_agent(ag, "saves/ciel.npz")
    ag = load_agent("saves/ciel.npz")                 # با تنظیمات خودِ فایل
    ag = load_agent("saves/ciel.npz", cfg=my_cfg)     # اگه تنظیمات فرق کنه، ConfigMismatch می‌ده

فرمت: یک فایل .npz (آرایه‌های نامپای) + یک متن JSON برای ساختار. pickle استفاده نمی‌شه، پس بارگذاری فایل
دست‌کاری‌شده کد اجرا نمی‌کنه.

چی ذخیره می‌شه (هر چیزی که اگه گم بشه، رفتار بعد از بارگذاری عوض می‌شه):
  رمزگذار            وزن‌ها، mu و sd، منجمد بودن
  حافظه‌ی رویدادها    همه‌ی ستون‌ها، از جمله «کلمه‌ی شنیده‌شده» (ep.word)
  مفهوم‌ها            میانگین، پراکندگی، رفتار (نتیجه‌ی کارها)، کلمه‌ها
  مغز                 t، موارد معلق، split_checked، شمارنده‌ها (fixed، splits، ...)، مفهوم‌های «درهم»، nn_scale
  مسیریاب             W، b، mu، sd، شماره‌ی مفهوم هر ستون، دقت
  مدل دنیا            وزن‌ها، حالت Adam، حافظه‌ی مرور، آمار نرمال‌سازی، ردیاب پیشرفت یادگیری (کنجکاوی)
  عامل                bans، give_ups، ask_until، شمارنده‌ها، خواب بودن یا نبودن (حتی وسط خواب)
  انرژی و احساس
  مولدهای تصادفی      تا بعد از بارگذاری، دقیقاً همون ادامه‌ای رو بره که بدون قطع شدن می‌رفت
  تنظیمات (cfg) و شماره‌ی نسخه

چی ذخیره نمی‌شه: حافظه‌ی کوتاه‌مدت (چند رویداد آخر؛ بعد از بارگذاری خالیه و خودش دوباره پُر می‌شه)
و حالت Adam رمزگذار (رمزگذار منجمده و یادگیری نداره).

نوشتن اتمیه: اول توی فایل موقت، بعد جابه‌جا (os.replace)؛ قطع شدن وسط نوشتن فایل قبلی رو خراب نمی‌کنه.
"""
import json
import os

import numpy as np

FORMAT_VERSION = 2      # ۲: حوزه‌ها و شناسه‌ی موجودیت‌ها اضافه شد (فایل‌های نسخه‌ی ۱ هنوز بارگذاری می‌شن)


class ConfigMismatch(ValueError):
    """تنظیمات فایل با تنظیماتی که الان داده شده فرق داره."""


class FormatError(ValueError):
    """فایل خراب یا از نسخه‌ی ناشناخته‌ست."""


# ---------------------------------------------------------------- کمکی‌ها
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"قابل ذخیره نیست: {type(o)}")


def _dumps(obj):
    return json.dumps(obj, default=_json_default, ensure_ascii=False)


def _norm_cfg(cfg):
    """تنظیمات رو از مسیر JSON رد می‌کنه (tuple ← list و ...) تا مقایسه عادلانه باشه."""
    return json.loads(_dumps(cfg))


def _cfg_diff(saved, given):
    out = []
    for k in sorted(set(saved) | set(given)):
        a, b = saved.get(k, "<نیست>"), given.get(k, "<نیست>")
        if a != b:
            out.append(f"{k}: فایل={a!r}  الان={b!r}")
    return out


def _rng_state(rng):
    return rng.bit_generator.state


def _set_rng_state(rng, state):
    rng.bit_generator.state = state


def _tensors_to_np(module):
    return {k: v.detach().cpu().numpy() for k, v in module.state_dict().items()}


# ---------------------------------------------------------------- ذخیره
def save_agent(agent, path):
    """کل وضعیت agent رو اتمیک توی path (فایل .npz) می‌نویسه."""
    A = {}                                   # آرایه‌ها
    b, wm, cm, ep = agent.brain, agent.wm, agent.brain.concepts, agent.brain.episodic

    # --- رمزگذار ---
    for k, v in _tensors_to_np(b.encoder.enc).items():
        A[f"enc__enc__{k}"] = v
    for k, v in _tensors_to_np(b.encoder.dec).items():
        A[f"enc__dec__{k}"] = v
    A["enc__mu"], A["enc__sd"] = b.encoder.mu, b.encoder.sd

    # --- حافظه‌ی رویدادها ---
    for name in ("raw", "z", "t", "concept", "importance", "used", "action", "has_exp"):
        A[f"ep__{name}"] = getattr(ep, name)
    if ep.outcome is not None:
        A["ep__outcome"], A["ep__feeling"] = ep.outcome, ep.feeling

    # --- مفهوم‌ها ---
    concepts = []
    for cid, c in cm.concepts.items():
        concepts.append(dict(id=int(c.id), ssq=float(c.ssq), n=int(c.n), born=int(c.born),
                             words=[[w, float(x)] for w, x in c.words.items()]))
        for name in ("mean", "m2", "out_n", "out_mean", "out_ssq"):
            v = getattr(c, name)
            if v is not None:
                A[f"c{cid}__{name}"] = np.asarray(v)

    # --- مسیریاب ---
    r = b.router
    router = None
    if r is not None and r.W is not None:
        router = dict(l2=r.l2, iters=r.iters, lr=r.lr, min_sd=r.min_sd, ids=r.ids,
                      val_acc=r.val_acc, n_train=r.n_train)
        A["router__W"], A["router__b"], A["router__mu"], A["router__sd"] = r.W, r.b, r.mu, r.sd

    # --- مدل دنیا ---
    for k in wm.p:
        A[f"wm__p__{k}"], A[f"wm__m__{k}"], A[f"wm__v__{k}"] = wm.p[k], wm._m[k], wm._v[k]
    A["wm__mu"], A["wm__m2"] = wm._mu, wm._m2
    A["wm__Z"], A["wm__A"], A["wm__Y"] = wm.Z, wm.A, wm.Y
    tr = wm.tracker
    tracker = [[int(k[0]), int(k[1]), float(tr.fast[k]), float(tr.slow[k]), int(tr.count[k]), float(tr.var[k])]
               for k in tr.fast]

    d = agent.drive
    meta = dict(
        format_version=FORMAT_VERSION,
        cfg=_norm_cfg(agent.cfg),
        domains=list(b.domains),
        tree=None if cm.tree is None else cm.tree.to_state(),
        entities=b.registry.to_state(),
        build=dict(n_actions=int(cm.n_actions), out_dim=int(cm.out_dim), drive_mode=d.mode,
                   sleeps=agent.sleeps, energy_on=agent.energy_on, frustration_acts=agent.frustration_acts,
                   wm_kw=dict(hidden=wm.h, lr=wm.lr, buffer_size=wm.cap, batch=wm.batch),
                   drive_kw=dict(eps=d.eps, bonus=d.bonus, mastery=d.mastery, err_ref=d.err_ref, temp=d.temp)),
        encoder=dict(frozen=b.encoder.frozen),
        episodic=dict(capacity=ep.capacity, balanced=ep.balanced,
                      word=[None if w is None else w for w in ep.word.tolist()]),
        concepts=dict(list=concepts, next_id=cm._next_id, init_spread=cm.init_spread),
        brain=dict(t=b.t, total_cost=b.total_cost, pending=[[int(s), int(t)] for s, t in b.pending],
                   last=[int(b.last[0]), int(b.last[1])],
                   split_checked=[[int(k), int(v)] for k, v in b.split_checked.items()],
                   splits=b.splits, pruned=b.pruned, multiway=b.multiway, fixed=b.fixed,
                   adopted=b.adopted, routed=b.routed, mixed=sorted(int(x) for x in b.mixed),
                   nn_scale=getattr(b, "nn_scale", None), language_heard=b.language.heard),
        router=router,
        wm=dict(step=wm._step, n=wm._n, size=wm.size, ptr=wm._ptr, lr_scale=wm.lr_scale, tracker=tracker),
        agent=dict(asleep=agent.asleep, awake_steps=agent.awake_steps, gave_up=agent.gave_up,
                   last_cid=int(agent.last_cid), last_mode=agent.last_mode, ask_until=agent.ask_until,
                   asked=agent.asked, answered=agent.answered,
                   bans=[[int(c), int(a), int(u)] for (c, a), u in agent.bans.items()],
                   give_ups=[[int(c), int(a), int(n)] for (c, a), n in agent.give_ups.items()]),
        extra=agent.extra,
        energy=dict(level=agent.energy.level),
        emotion=dict(v=agent.emotion.v.tolist()),
        sleeper=dict(ticks=agent.sleeper.ticks, total=agent.sleeper.total),
        rng=dict(wm=_rng_state(wm.rng), drive=_rng_state(d.rng), decider=_rng_state(agent.decider.rng),
                 sleeper=_rng_state(agent.sleeper.rng)),
    )
    A["meta"] = np.array(_dumps(meta))

    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **A)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)                    # اتمیک: یا فایل قدیمی می‌مونه یا فایل کامل جدید


# ---------------------------------------------------------------- بارگذاری
def read_meta(path):
    """فقط اطلاعات ساختاری فایل (بدون ساختن عامل). برای بررسی نسخه و تنظیمات."""
    try:
        with np.load(os.fspath(path), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
    except Exception as e:                    # فایل ناقص، zip خراب، meta نبودن
        raise FormatError(f"فایل ذخیره خراب یا ناشناخته‌ست: {path} ({e})") from e
    if meta.get("format_version", 0) > FORMAT_VERSION:
        raise FormatError(f"فایل با نسخه‌ی {meta['format_version']} ذخیره شده ولی این کد فقط تا نسخه‌ی "
                          f"{FORMAT_VERSION} رو می‌فهمه")
    return meta


def load_agent(path, cfg=None):
    """
    Agent رو از فایل برمی‌گردونه. cfg=None یعنی با تنظیمات خودِ فایل.
    اگه cfg داده بشه و با تنظیمات فایل فرق کنه، ConfigMismatch با فهرست تفاوت‌ها (نه رفتار عجیب).
    """
    import torch
    from .agent import Agent

    meta = read_meta(path)
    saved_cfg = meta["cfg"]
    if cfg is not None:
        given = _norm_cfg(cfg)
        newer = {k: v for k, v in given.items() if k not in saved_cfg}     # کلیدهایی که بعد از ذخیره‌ی فایل به تنظیمات اضافه شدن
        diff = _cfg_diff({**saved_cfg, **newer}, given)
        if diff:
            more = f"\n... و {len(diff) - 10} مورد دیگه" if len(diff) > 10 else ""
            raise ConfigMismatch("تنظیمات این فایل با تنظیمات فعلی فرق داره:\n  " + "\n  ".join(diff[:10]) + more)
    z = np.load(os.fspath(path), allow_pickle=False)
    bd = meta["build"]
    ag = Agent(saved_cfg, bd["n_actions"], bd["out_dim"], seed=0, drive_mode=bd["drive_mode"],
               sleeps=bd["sleeps"], energy_on=bd["energy_on"], frustration_acts=bd["frustration_acts"],
               wm_kw=bd["wm_kw"], drive_kw=bd["drive_kw"])
    b, wm, cm, ep = ag.brain, ag.wm, ag.brain.concepts, ag.brain.episodic

    # --- رمزگذار ---
    for part, mod in (("enc", b.encoder.enc), ("dec", b.encoder.dec)):
        pre = f"enc__{part}__"
        mod.load_state_dict({k[len(pre):]: torch.from_numpy(z[k]) for k in z.files if k.startswith(pre)})
    b.encoder.mu, b.encoder.sd = z["enc__mu"], z["enc__sd"]
    if meta["encoder"]["frozen"]:
        b.encoder.freeze()

    # --- حافظه‌ی رویدادها ---
    if meta["episodic"]["capacity"] != ep.capacity:
        raise FormatError("ظرفیت حافظه‌ی رویدادها با فایل نمی‌خونه")
    for name in ("raw", "z", "t", "concept", "importance", "used", "action", "has_exp"):
        setattr(ep, name, z[f"ep__{name}"].copy())
    if "ep__outcome" in z.files:
        ep.outcome, ep.feeling = z["ep__outcome"].copy(), z["ep__feeling"].copy()
    words = np.empty(ep.capacity, dtype=object)
    words[:] = meta["episodic"]["word"]
    ep.word = words
    ep.balanced = meta["episodic"]["balanced"]

    # --- مفهوم‌ها ---
    from .memory.concepts import Concept
    cm.concepts = {}
    for cd in meta["concepts"]["list"]:
        cid = cd["id"]
        g = lambda name: z[f"c{cid}__{name}"].copy() if f"c{cid}__{name}" in z.files else None   # noqa: E731
        cm.concepts[cid] = Concept(id=cid, mean=g("mean"), ssq=cd["ssq"], n=cd["n"], born=cd["born"],
                                   words={w: x for w, x in cd["words"]}, m2=g("m2"),
                                   out_n=g("out_n"), out_mean=g("out_mean"), out_ssq=g("out_ssq"))
    cm._next_id = meta["concepts"]["next_id"]
    cm.init_spread = meta["concepts"]["init_spread"]
    if meta.get("domains", ["objects"]) != list(b.domains):
        raise FormatError(f"حوزه‌های فایل {meta['domains']} با مغز ({list(b.domains)}) نمی‌خونه")
    from .entities import EntityRegistry
    if "entities" in meta:
        b.registry = EntityRegistry.from_state(meta["entities"])
    else:                                    # فایل نسخه‌ی ۱: هر مفهوم یک موجودیت تازه می‌گیره
        b.registry = EntityRegistry()
        for cid in cm.concepts:
            b.registry.new(cm.domain, cid)
    cm.registry = b.registry
    if cm.tree is not None:
        if meta.get("tree") is not None:
            from .tree import ConceptTree
            cm.tree = ConceptTree.from_state(meta["tree"])
        else:
            cm.tree.rebuild({cid: c.mean for cid, c in cm.concepts.items()})

    # --- مغز ---
    bm = meta["brain"]
    b.t, b.total_cost = bm["t"], bm["total_cost"]
    b.pending = [(s, t) for s, t in bm["pending"]]
    b.last = tuple(bm["last"])
    b.split_checked = {k: v for k, v in bm["split_checked"]}
    b.splits, b.pruned, b.multiway = bm["splits"], bm["pruned"], bm["multiway"]
    b.fixed, b.adopted, b.routed = bm["fixed"], bm["adopted"], bm["routed"]
    b.mixed = set(bm["mixed"])
    if bm["nn_scale"] is not None:
        b.nn_scale = bm["nn_scale"]
    b.language.heard = bm["language_heard"]

    # --- مسیریاب ---
    if meta["router"] is not None:
        from .router import Router
        rm = meta["router"]
        r = Router(rm["l2"], rm["iters"], rm["lr"], rm["min_sd"])
        r.W, r.b, r.mu, r.sd = z["router__W"].copy(), z["router__b"].copy(), z["router__mu"].copy(), z["router__sd"].copy()
        r.ids, r.val_acc, r.n_train = rm["ids"], rm["val_acc"], rm["n_train"]
        b.router = r

    # --- مدل دنیا ---
    for k in wm.p:
        wm.p[k], wm._m[k], wm._v[k] = z[f"wm__p__{k}"].copy(), z[f"wm__m__{k}"].copy(), z[f"wm__v__{k}"].copy()
    wm._mu, wm._m2 = z["wm__mu"].copy(), z["wm__m2"].copy()
    wm.Z, wm.A, wm.Y = z["wm__Z"].copy(), z["wm__A"].copy(), z["wm__Y"].copy()
    wmm = meta["wm"]
    wm._step, wm._n, wm.size, wm._ptr, wm.lr_scale = wmm["step"], wmm["n"], wmm["size"], wmm["ptr"], wmm["lr_scale"]
    tr = wm.tracker
    tr.fast, tr.slow, tr.count, tr.var = {}, {}, {}, {}
    for cid, a, fast, slow, count, var in wmm["tracker"]:
        k = (cid, a)
        tr.fast[k], tr.slow[k], tr.count[k], tr.var[k] = fast, slow, count, var

    # --- عامل، انرژی، احساس، خواب ---
    am = meta["agent"]
    ag.asleep, ag.awake_steps, ag.gave_up = am["asleep"], am["awake_steps"], am["gave_up"]
    ag.last_cid, ag.last_mode, ag.ask_until = am["last_cid"], am["last_mode"], am["ask_until"]
    ag.asked, ag.answered = am["asked"], am["answered"]
    ag.bans = {(c, a): u for c, a, u in am["bans"]}
    ag.give_ups = {(c, a): n for c, a, n in am["give_ups"]}
    ag.extra = meta.get("extra", {})
    ag.energy.level = meta["energy"]["level"]
    ag.emotion.v[:] = np.asarray(meta["emotion"]["v"], dtype=np.float32)
    ag.sleeper.ticks = meta["sleeper"]["ticks"]
    ag.sleeper.total.update(meta["sleeper"]["total"])

    # --- مولدهای تصادفی ---
    rs = meta["rng"]
    _set_rng_state(wm.rng, rs["wm"])
    _set_rng_state(ag.drive.rng, rs["drive"])
    _set_rng_state(ag.decider.rng, rs["decider"])
    _set_rng_state(ag.sleeper.rng, rs["sleeper"])
    z.close()
    return ag


# ---------------------------------------------------------------- ذخیره‌ی خودکار
class AutoSaver:
    """
    ذخیره‌ی خودکار: بعد از هر خواب (لحظه‌ی بیدار شدن) و هر every_steps گامِ بیدار.
    (سیل ممکنه ساعت‌ها بدون خواب بمونه، برای همین فقط «هر خواب» کافی نیست.)
    وصل می‌شه به agent و بعد از هر agent.step خودش صدا زده می‌شه:

        saver = AutoSaver("saves/ciel.npz", every_steps=5000).attach(ag)
        ...
        saver.save_now(ag)        # موقع بستن بازی/برنامه (توی Godot: وقتی پنجره بسته می‌شه)

    اگه نوشتن شکست بخوره (دیسک پُر و ...) برنامه نمی‌میره؛ خطا توی saver.last_error می‌مونه و دفعه‌ی بعد دوباره تلاش می‌شه.
    """

    def __init__(self, path, every_steps=5000, on_wake=True):
        self.path, self.every, self.on_wake = os.fspath(path), every_steps, on_wake
        self.last_saved_step = 0
        self.saves = 0
        self.last_error = None

    def attach(self, agent):
        agent.autosaver = self
        self.last_saved_step = agent.awake_steps
        return self

    def after_step(self, agent, info):
        if agent.asleep:                       # وسط خواب نه؛ فقط وقتی بیدار شد
            return
        if (self.on_wake and info.woke) or agent.awake_steps - self.last_saved_step >= self.every:
            self.save_now(agent)

    def save_now(self, agent):
        try:
            save_agent(agent, self.path)
        except OSError as e:
            self.last_error = e
            return False
        self.last_saved_step = agent.awake_steps
        self.saves += 1
        self.last_error = None
        return True