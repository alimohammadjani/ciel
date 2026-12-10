"""
مرحله‌ی ۱ بدن: فقط چک می‌کنه بدن ساخته می‌شه و حس‌ها درست کار می‌کنن.
هنوز نه ریتم داره نه تعادل؛ پس طبیعیه که بعد از چند ثانیه بیفته.

اجرا:      python -m experiments.body_check
با نمایش:  python -m experiments.body_check --view      (روی مک: mjpython -m experiments.body_check --view)
"""
import argparse
import time

import numpy as np

from ciel.body.sim import Body


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args()

    body = Body(seed=0)
    s = body.reset()
    print("joints:", body.names)
    print("sense_dim:", body.sense_dim, "| first sense ok:", s.shape == (body.sense_dim,))

    viewer = None
    if a.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(body.m, body.d)

    steps = int(a.seconds * 50)
    stand = np.zeros(body.n_act)
    fell_at = None
    t0 = time.perf_counter()
    for i in range(steps):
        s = body.step(stand)
        if viewer is not None:
            viewer.sync()
            time.sleep(0.02)
        if i % 50 == 0:
            print(f"t={i/50:4.1f}s  height={body.height():.3f}  tilt={np.round(body.tilt(),3)}  feet={body.contacts()}")
        if fell_at is None and body.fell():
            fell_at = i / 50
    dt = time.perf_counter() - t0
    print("fell at:", fell_at if fell_at is not None else "did not fall")
    if not a.view:
        print(f"speed: {steps/dt:.0f} steps/s ({steps/dt/50:.0f}x real time)")


if __name__ == "__main__":
    main()
