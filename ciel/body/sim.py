"""
بدن فیزیکی Ciel روی MuJoCo.

ورودی: زاویه‌ی هدف هر مفصل (رادیان) — موتورها خودشون مفصل رو به اون زاویه می‌برن.
خروجی (حس‌ها): زاویه‌ها، سرعت مفصل‌ها، کج شدن بدن، ارتفاع، تماس پاها با زمین، سرعت رو به جلو.
مغز هیچ‌وقت مستقیم به MuJoCo دست نمی‌زنه؛ فقط همین بردار حس رو می‌بینه.
"""
from pathlib import Path

import mujoco
import numpy as np

XML = Path(__file__).with_name("biped.xml")


class Body:
    def __init__(self, xml=XML, frame_skip=10, seed=0):
        self.m = mujoco.MjModel.from_xml_path(str(xml))
        self.d = mujoco.MjData(self.m)
        self.frame_skip = frame_skip            # ۱۰ × ۲ میلی‌ثانیه = هر گام ۲۰ms (۵۰ بار در ثانیه)
        self.rng = np.random.default_rng(seed)
        self.n_act = self.m.nu
        jid = self.m.actuator_trnid[:, 0]
        self.names = [self.m.actuator(i).name for i in range(self.n_act)]
        self.qadr = self.m.jnt_qposadr[jid]
        self.vadr = self.m.jnt_dofadr[jid]
        self.lo, self.hi = self.m.actuator_ctrlrange.T.copy()
        self.torso = self.m.body("torso").id
        self.floor = self.m.geom("floor").id
        self.feet = [self.m.geom("L_foot").id, self.m.geom("R_foot").id]
        self.t = 0

    @property
    def sense_dim(self):
        return 2 * self.n_act + 6

    def reset(self, noise=0.01):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] += self.rng.normal(0, noise, self.n_act)
        self.d.ctrl[:] = 0.0
        mujoco.mj_forward(self.m, self.d)
        self.t = 0
        return self.sense()

    def step(self, targets):
        self.d.ctrl[:] = np.clip(targets, self.lo, self.hi)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.m, self.d)
        self.t += 1
        return self.sense()

    # ---- حس‌ها ----
    def contacts(self):
        c = np.zeros(2, np.float32)
        for i in range(self.d.ncon):
            g = (self.d.contact[i].geom1, self.d.contact[i].geom2)
            if self.floor in g:
                for k, f in enumerate(self.feet):
                    if f in g:
                        c[k] = 1.0
        return c

    def tilt(self):
        """کج شدن بدن: [جلو/عقب، چپ/راست]؛ صفر یعنی صاف ایستاده."""
        up = self.d.xmat[self.torso].reshape(3, 3)[:, 2]
        return np.array([up[0], up[1]], np.float32)

    def height(self):
        return float(self.d.xpos[self.torso][2])

    def forward_vel(self):
        return float(self.d.qvel[0])

    def position(self):
        return self.d.xpos[self.torso].copy()

    def sense(self):
        return np.concatenate([
            self.d.qpos[self.qadr],
            self.d.qvel[self.vadr] * 0.1,
            self.tilt(),
            [self.height()],
            self.contacts(),
            [self.forward_vel()],
        ]).astype(np.float32)

    def fell(self):
        return self.height() < 0.55 or float(np.hypot(*self.tilt())) > 0.7
