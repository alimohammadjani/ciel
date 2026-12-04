"""
خط پایه‌ی مرحله‌ی ۹: یک خوشه‌بندی معمولی (k-means) روی همین عکس‌ها چقدر دقت می‌گیره؟

اجرا (از پوشه‌ی اصلی پروژه):  python -m experiments.baseline_stage9

چرا لازمه: «دقت جدی» مغز حدود ۵۵٪ مونده، ولی «مرجع ۶۷٪» و «سقف رمزگذار ۷۲٪» با برچسب واقعی حساب شدن
(میانگین هر دسته رو از روی برچسب می‌دونن). هر روش بدون برچسب، مثل مغز، سقف کم‌تری داره.
این آزمایش نشون می‌ده سقف واقعیِ «خوشه‌بندی بدون برچسب» روی همین ورودی‌ها کجاست، تا بدونیم مغز واقعاً عقبه یا نه.

سه فضا (پیکسل خام، PCA با ۳۲ بُعد، بردار مفهوم رمزگذار) × سه تعداد خوشه (۱۰، ۱۴، ۳۵).
دقت مثل بقیه: هر خوشه به دسته‌ی اکثر اعضاش نسبت داده می‌شه، روی عکس‌های آزمون.
(خوشه‌ی بیشتر = دقت بالاتر بدون اینکه فهم واقعاً بهتر بشه؛ برای همین ۱۰ ردیف اصلیه.)
"""
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from experiments.run_stage1 import load_cfg                           # noqa: E402
from experiments.run_stage9 import OVER, make                          # noqa: E402
from sim.real_world import load_fashion_mnist                          # noqa: E402

SEED = 7
CLASSES = list(range(10))


def kmeans(Z, k, rng, iters=60, restarts=3):
    best = None
    for _ in range(restarts):
        C = [Z[int(rng.integers(len(Z)))]]
        for _ in range(k - 1):                     # k-means++
            d = np.min(((Z[:, None, :] - np.array(C)[None]) ** 2).sum(2), axis=1)
            C.append(Z[int(rng.choice(len(Z), p=d / d.sum()))])
        C = np.array(C)
        for _ in range(iters):
            lab = ((Z[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
            newC = np.array([Z[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        inertia = float(((Z - C[lab]) ** 2).sum())
        if best is None or inertia < best[0]:
            best = (inertia, C)
    return best[1]


def cluster_acc(C, Z_test, y):
    lab = ((Z_test[:, None, :] - C[None]) ** 2).sum(2).argmin(1)
    maj = {j: Counter(y[lab == j].tolist()).most_common(1)[0][0] for j in set(lab.tolist())}
    return float(np.mean([maj[j] == t for j, t in zip(lab, y)]))


def main():
    cfg = load_cfg()
    cfg.update(OVER)
    data = load_fashion_mnist(os.path.join(ROOT, "data", "fashion_mnist"))
    world, test, ag = make(cfg, data, CLASSES, "all", SEED)
    rng = np.random.default_rng(SEED)
    Xl, _ = world.batch(4000)
    Xt, yt = test.batch(2000)
    mu = Xl.mean(0)
    _, _, vt = np.linalg.svd(Xl - mu, full_matrices=False)
    P = vt[:cfg["concept_dim"]].T
    spaces = {
        "پیکسل خام (۷۸۴)": (Xl, Xt),
        f"PCA ({cfg['concept_dim']})": ((Xl - mu) @ P, (Xt - mu) @ P),
        f"رمزگذار Ciel ({cfg['concept_dim']})": (ag.brain.encoder.encode(Xl), ag.brain.encoder.encode(Xt)),
    }
    ks = (10, 14, 35)
    print(f"{'فضا':<24}" + "".join(f"{'k=' + str(k):>9}" for k in ks))
    for name, (Zl, Zt) in spaces.items():
        accs = [cluster_acc(kmeans(Zl, k, rng), Zt, yt) for k in ks]
        print(f"{name:<24}" + "".join(f"{100 * a:>8.0f}%" for a in accs))
    print("\n(برای مقایسه: «دقت جدی» مغز ≈ ۵۵٪ با ≈ ۱۴ مفهوم جدی؛ سقف با برچسب واقعی ≈ ۷۲٪.)")


if __name__ == "__main__":
    main()
