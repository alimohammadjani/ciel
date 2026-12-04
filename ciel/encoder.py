"""
رمزگذار: ورودی خام ← بردار مفهوم.

یک خودرمزگذار نویززدا: ورودی رو با کمی نویز می‌گیره و باید نسخه‌ی تمیز رو بازسازی کنه.
بدون برچسب آموزش می‌بینه و نتیجه‌ش اینه که اشیای شبیه هم، بردارهای نزدیک می‌گیرن.
فقط همین بخش از کارت گرافیک استفاده می‌کنه (اگه باشه)؛ بقیه‌ی مغز روی پردازنده می‌چرخه.

نکته‌ی مهم: اگه رمزگذار بعد از ساخت مفهوم‌ها تغییر کنه، میانگین مفهوم‌های قبلی بی‌اعتبار می‌شن.
پس در مرحله‌ی ۱ بعد از پیش‌آموزش «منجمد» می‌شه. تغییر دادنش بعداً کار خواب خواهد بود
(بازسازی بردارها از روی ورودی خام ذخیره‌شده در حافظه‌ی رویدادها).
"""
import numpy as np
import torch
import torch.nn as nn


class Encoder:
    def __init__(self, input_dim, concept_dim, hidden=64, lr=1e-3, noise=0.1, seed=0, device=None):
        torch.manual_seed(seed)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.noise = noise
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.Tanh(), nn.Linear(hidden, concept_dim)
        ).to(self.device)
        self.dec = nn.Sequential(
            nn.Linear(concept_dim, hidden), nn.Tanh(), nn.Linear(hidden, input_dim)
        ).to(self.device)
        self.opt = torch.optim.Adam(
            list(self.enc.parameters()) + list(self.dec.parameters()), lr=lr)
        # آمار نرمال‌سازی ورودی (در پیش‌آموزش حساب می‌شه)
        self.mu = np.zeros(input_dim, dtype=np.float32)
        self.sd = np.ones(input_dim, dtype=np.float32)
        self.frozen = False

    def fit(self, X, epochs=60, batch_size=128):
        """پیش‌آموزش روی نمونه‌های بدون برچسب. خروجی: خطای بازسازی آخرین دوره."""
        if self.frozen:
            raise RuntimeError("رمزگذار منجمده؛ اول unfreeze رو صدا بزن.")
        X = np.asarray(X, dtype=np.float32)
        self.mu = X.mean(axis=0)
        self.sd = np.maximum(X.std(axis=0), 0.05)
        Xn = torch.from_numpy((X - self.mu) / self.sd).to(self.device)
        last = 0.0
        for _ in range(epochs):
            perm = torch.randperm(len(Xn), device=self.device)
            total = 0.0
            for i in range(0, len(Xn), batch_size):
                b = Xn[perm[i:i + batch_size]]
                noisy = b + self.noise * torch.randn_like(b)
                loss = ((self.dec(self.enc(noisy)) - b) ** 2).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                total += loss.item() * len(b)
            last = total / len(Xn)
        return last

    def freeze(self):
        self.frozen = True
        for p in list(self.enc.parameters()) + list(self.dec.parameters()):
            p.requires_grad_(False)

    def unfreeze(self):
        self.frozen = False
        for p in list(self.enc.parameters()) + list(self.dec.parameters()):
            p.requires_grad_(True)

    @torch.no_grad()
    def encode(self, x):
        """یک بردار یا دسته‌ای از بردارها ← بردار(های) مفهوم (آرایه‌ی نامپای)."""
        x = np.asarray(x, dtype=np.float32)
        single = x.ndim == 1
        xn = torch.from_numpy((np.atleast_2d(x) - self.mu) / self.sd).to(self.device)
        z = self.enc(xn).cpu().numpy()
        return z[0] if single else z
