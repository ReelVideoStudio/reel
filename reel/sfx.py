"""Procedural sound effects (numpy synthesis, no samples needed)."""
from __future__ import annotations

import numpy as np

from .util import SR, ReelError, cache_dir, save_wav, sha

rng_global = np.random.default_rng


def _t(d):
    return np.arange(int(d * SR)) / SR


def _env(n, a=0.005, r=None, shape=4.0):
    """attack then exponential-ish decay over n samples"""
    t = np.linspace(0, 1, n)
    att = np.clip(np.arange(n) / max(1, a * SR), 0, 1)
    dec = (1 - t) ** shape if r is None else np.exp(-np.arange(n) / (r * SR))
    return att * dec


def _sweep(f0, f1, d, curve="exp"):
    n = int(d * SR)
    if curve == "exp":
        f = f0 * (f1 / f0) ** np.linspace(0, 1, n)
    else:
        f = np.linspace(f0, f1, n)
    return np.sin(2 * np.pi * np.cumsum(f) / SR), f


def _fft_filter(x, lo=None, hi=None):
    """Static band filter in the frequency domain."""
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    g = np.ones_like(f)
    if lo:
        g *= 1 / np.sqrt(1 + (lo / np.maximum(f, 1)) ** 4)
    if hi:
        g *= 1 / np.sqrt(1 + (f / hi) ** 4)
    return np.fft.irfft(X * g, len(x))


def _svf_sweep(x, fc, q=2.0):
    """Time-varying state-variable bandpass (fc array, Hz)."""
    lp = bp = 0.0
    out = np.empty_like(x)
    damp = 1.0 / q
    for i in range(len(x)):
        f = 2 * np.sin(np.pi * min(fc[i], SR / 6) / SR)
        hp = x[i] - lp - damp * bp
        bp += f * hp
        lp += f * bp
        out[i] = bp
    return out


def _norm(x, peak=0.9):
    m = np.max(np.abs(x)) or 1
    return (x / m * peak).astype(np.float32)


def pop(pitch=1.0, rng=None):
    s, _ = _sweep(1100 * pitch, 260 * pitch, 0.09)
    return _norm(s * _env(len(s), 0.001, shape=3) + 0.3 * np.random.default_rng(1).standard_normal(len(s)) * _env(len(s), 0.0005, shape=40))


def click(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(2)
    n = int(0.012 * SR)
    x = _fft_filter(rng.standard_normal(n), lo=2000 * pitch)
    return _norm(x * _env(n, 0.0002, shape=6), 0.7)


def tick(pitch=1.0, rng=None):
    t = _t(0.05)
    x = np.sin(2 * np.pi * 2400 * pitch * t) * np.exp(-t * 120) + 0.5 * np.sin(2 * np.pi * 5100 * pitch * t) * np.exp(-t * 200)
    return _norm(x, 0.7)


def whoosh(pitch=1.0, dur=0.6, rng=None):
    rng = rng or np.random.default_rng(3)
    n = int(dur * SR)
    noise = rng.standard_normal(n)
    u = np.linspace(0, 1, n)
    fc = (300 + 2600 * np.sin(np.pi * u) ** 1.5) * pitch
    x = _svf_sweep(noise, fc, q=1.2)
    amp = np.sin(np.pi * u) ** 2
    return _norm(x * amp, 0.8)


def swoosh(pitch=1.0, rng=None):
    return whoosh(pitch * 1.4, 0.32, rng)


def swipe(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(4)
    n = int(0.22 * SR)
    u = np.linspace(0, 1, n)
    x = _svf_sweep(rng.standard_normal(n), (1500 + 5000 * u) * pitch, q=2)
    return _norm(x * np.sin(np.pi * u) ** 1.5, 0.7)


def _bell(f, d, partials=((1, 1), (2.76, 0.5), (5.4, 0.25), (8.93, 0.12)), decay=3.0):
    t = _t(d)
    x = sum(a * np.sin(2 * np.pi * f * r * t) * np.exp(-t * decay * (1 + r * 0.6)) for r, a in partials)
    return x * np.clip(t / 0.002, 0, 1)


def ding(pitch=1.0, rng=None):
    return _norm(_bell(1318 * pitch, 1.6), 0.8)


def correct(pitch=1.0, rng=None):
    a = _bell(1046.5 * pitch, 0.9, decay=4)
    b = _bell(1568 * pitch, 1.3, decay=3)
    out = np.zeros(int(1.45 * SR))
    out[:len(a)] += a
    off = int(0.13 * SR)
    out[off:off + len(b)] += b[:len(out) - off]
    return _norm(out, 0.8)


def wrong(pitch=1.0, rng=None):
    t = _t(0.55)
    sq = lambda f: np.sign(np.sin(2 * np.pi * f * t))
    x = (sq(140 * pitch) + sq(147 * pitch)) * 0.5
    x = _fft_filter(x, hi=2500)
    return _norm(x * np.clip((0.55 - t) / 0.08, 0, 1) * np.clip(t / 0.01, 0, 1), 0.6)


def buzzer(pitch=1.0, rng=None):
    return wrong(pitch * 0.8)


def boom(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(5)
    d = 1.8
    s, _ = _sweep(110 * pitch, 32 * pitch, d)
    body = s * np.exp(-_t(d) * 2.2)
    n = len(s)
    hit = _fft_filter(rng.standard_normal(n), hi=900) * np.exp(-_t(d) * 18)
    x = np.tanh((body * 1.0 + hit * 0.6) * 2.2)
    return _norm(x, 0.95)


def thud(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(6)
    d = 0.35
    s, _ = _sweep(140 * pitch, 50 * pitch, d)
    x = s * np.exp(-_t(d) * 14) + 0.4 * _fft_filter(rng.standard_normal(len(s)), hi=600) * np.exp(-_t(d) * 40)
    return _norm(np.tanh(x * 2), 0.9)


def riser(pitch=1.0, dur=2.0, rng=None):
    rng = rng or np.random.default_rng(7)
    n = int(dur * SR)
    u = np.linspace(0, 1, n)
    noise = _svf_sweep(rng.standard_normal(n), (400 + 6000 * u ** 2) * pitch, q=1.5)
    tone, _ = _sweep(180 * pitch, 1400 * pitch, dur)
    x = (noise * 0.7 + tone * 0.35) * u ** 2.2
    x[-int(0.02 * SR):] *= np.linspace(1, 0, int(0.02 * SR))
    return _norm(x, 0.85)


def laser(pitch=1.0, rng=None):
    d = 0.35
    t = _t(d)
    f = (2400 * np.exp(-t * 9) + 180) * pitch * (1 + 0.05 * np.sin(2 * np.pi * 40 * t))
    x = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.6 + np.sin(2 * np.pi * np.cumsum(f) / SR)
    return _norm(_fft_filter(x, hi=6000) * np.exp(-t * 6), 0.6)


def boing(pitch=1.0, rng=None):
    d = 0.7
    t = _t(d)
    f = (220 + 260 * (1 - np.exp(-t * 6)) + 40 * np.sin(2 * np.pi * 14 * t) * np.exp(-t * 3)) * pitch
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 4)
    return _norm(x, 0.8)


def sparkle(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(8)
    out = np.zeros(int(1.3 * SR))
    notes = [2093, 2637, 3136, 3520, 4186, 3136, 4699]
    for i, f in enumerate(notes):
        b = _bell(f * pitch * (1 + rng.uniform(-0.01, 0.01)), 0.7, decay=7) * (0.9 - i * 0.07)
        off = int(i * 0.07 * SR)
        out[off:off + len(b)] += b[:len(out) - off]
    return _norm(out, 0.6)


def glitch(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(9)
    n = int(0.45 * SR)
    out = np.zeros(n)
    i = 0
    while i < n:
        L = int(rng.uniform(0.01, 0.05) * SR)
        kind = rng.integers(0, 3)
        t = np.arange(L) / SR
        if kind == 0:
            seg = np.sign(np.sin(2 * np.pi * rng.uniform(200, 2000) * pitch * t))
        elif kind == 1:
            seg = rng.standard_normal(L)
        else:
            seg = np.zeros(L)
        out[i:i + L] = seg[:n - i] * 0.6
        i += L
    return _norm(out, 0.55)


def notify(pitch=1.0, rng=None):
    a = _bell(1760 * pitch, 0.5, partials=((1, 1), (2, 0.2)), decay=6)
    b = _bell(2349 * pitch, 0.7, partials=((1, 1), (2, 0.2)), decay=5)
    out = np.zeros(int(0.85 * SR))
    out[:len(a)] += a
    off = int(0.1 * SR)
    out[off:off + len(b)] += b[:len(out) - off]
    return _norm(out, 0.7)


def typing(pitch=1.0, dur=1.2, rng=None):
    rng = rng or np.random.default_rng(10)
    out = np.zeros(int(dur * SR))
    t = 0.0
    while t < dur - 0.05:
        c = click(pitch * rng.uniform(0.7, 1.3), rng) * rng.uniform(0.4, 1)
        i = int(t * SR)
        out[i:i + len(c)] += c[:len(out) - i]
        t += rng.uniform(0.05, 0.16)
    return _norm(out, 0.6)


def camera(pitch=1.0, rng=None):
    rng = rng or np.random.default_rng(11)
    a = click(pitch * 0.6, rng)
    b = _fft_filter(rng.standard_normal(int(0.09 * SR)), lo=1500, hi=9000) * _env(int(0.09 * SR), 0.001, shape=3)
    out = np.zeros(int(0.25 * SR))
    out[:len(a)] += a
    off = int(0.08 * SR)
    out[off:off + len(b)] += b * 0.6
    return _norm(out, 0.7)


def drumroll(pitch=1.0, dur=1.5, rng=None):
    rng = rng or np.random.default_rng(12)
    out = np.zeros(int((dur + 0.6) * SR))
    t = 0.0
    while t < dur:
        hit = _fft_filter(rng.standard_normal(int(0.08 * SR)), lo=180, hi=5000) * _env(int(0.08 * SR), 0.0005, shape=8)
        i = int(t * SR)
        out[i:i + len(hit)] += hit * (0.3 + 0.7 * t / dur)
        t += 0.045
    crash = _fft_filter(rng.standard_normal(int(0.6 * SR)), lo=3000) * _env(int(0.6 * SR), 0.001, shape=3)
    s, _ = _sweep(120 * pitch, 50, 0.4)
    i = int(dur * SR)
    out[i:i + len(crash)] += crash * 0.9
    out[i:i + len(s)] += s * np.exp(-_t(0.4) * 10) * 1.2
    return _norm(out, 0.9)


def heartbeat(pitch=1.0, rng=None):
    out = np.zeros(int(0.9 * SR))
    for off, g in ((0.0, 1.0), (0.22, 0.75)):
        s, _ = _sweep(70 * pitch, 40 * pitch, 0.18)
        i = int(off * SR)
        out[i:i + len(s)] += s * np.exp(-_t(0.18) * 22) * g
    return _norm(np.tanh(out * 2), 0.95)


SFX = {
    "pop": pop, "click": click, "tick": tick, "whoosh": whoosh, "swoosh": swoosh, "swipe": swipe,
    "ding": ding, "correct": correct, "wrong": wrong, "buzzer": buzzer, "boom": boom, "thud": thud,
    "riser": riser, "laser": laser, "boing": boing, "sparkle": sparkle, "glitch": glitch,
    "notify": notify, "typing": typing, "camera": camera, "drumroll": drumroll, "heartbeat": heartbeat,
}
SFX_NOTES = {
    "pop": "bubbly pop (text/emoji appearing)", "click": "UI click", "tick": "clock tick",
    "whoosh": "airy whoosh (transitions)", "swoosh": "fast whoosh", "swipe": "quick upward swipe",
    "ding": "bell ding", "correct": "two-note success chime", "wrong": "wrong-answer buzz",
    "buzzer": "low buzzer", "boom": "deep cinematic boom / bass drop", "thud": "short punchy impact",
    "riser": "2s tension riser (dur param)", "laser": "zap", "boing": "cartoon spring",
    "sparkle": "magic twinkle", "glitch": "digital glitch", "notify": "phone notification",
    "typing": "keyboard typing (dur param)", "camera": "camera shutter",
    "drumroll": "drum roll + crash (dur param)", "heartbeat": "lub-dub heartbeat",
}


def make(name: str, pitch=1.0, dur=None, seed=0) -> "Path":
    if name not in SFX:
        raise ReelError(f"unknown sfx {name!r}. Options: {', '.join(SFX)}")
    key = sha("sfx2", name, round(float(pitch), 3), dur, seed)
    out = cache_dir("sfx") / f"{name}-{key}.wav"
    if out.exists():
        return out
    fn = SFX[name]
    kw = {"pitch": float(pitch), "rng": np.random.default_rng(seed + sum(map(ord, name)))}
    if dur is not None and "dur" in fn.__code__.co_varnames:
        kw["dur"] = float(dur)
    x = fn(**kw)
    save_wav(out, x, SR)
    return out
